//! Zero-replay partial-acceptance state slicing for hybrid speculative verify.
//!
//! When a hybrid decoder (e.g. Qwen4 GDN + PLE + QSA) exports bounded step-state
//! traces on `2 <= S <= MAX_VERIFY_TRAJECTORY_STEPS`, a partial acceptance of
//! `accepted` (`1 <= accepted < S`) tokens commits every recurrent/conv/tail
//! state directly to step `accepted - 1` without re-running target forwards.

use std::collections::HashMap;

use anyhow::{Context, bail};
use onnx_runtime_ir::DataType;
use onnx_runtime_session::Tensor;

use crate::TokenId;

pub(super) const VERIFY_GDN_TRAJECTORY_PREFIX: &str = "verify_gdn_trajectory.";
pub(super) const VERIFY_GDN_CONV_IN_PREFIX: &str = "verify_gdn_conv_in.";
pub(super) const VERIFY_PLE_CONV_IN_PREFIX: &str = "verify_ple_conv_in.";
pub(super) const VERIFY_QSA_TAIL_IN_PREFIX: &str = "verify_qsa_tail_in.";
pub(super) const MTP_HIDDEN_OUTPUT: &str = "mtp_hidden_state";
pub(super) const HIDDEN_TAP_FEATURES_OUTPUT: &str = "hidden_tap_features";

pub(super) fn parse_verify_layer(name: &str, prefix: &str) -> Option<usize> {
    name.strip_prefix(prefix)?.parse::<usize>().ok()
}

pub(super) fn is_verify_trace_output(name: &str) -> bool {
    parse_verify_layer(name, VERIFY_GDN_TRAJECTORY_PREFIX).is_some()
        || parse_verify_layer(name, VERIFY_GDN_CONV_IN_PREFIX).is_some()
        || parse_verify_layer(name, VERIFY_PLE_CONV_IN_PREFIX).is_some()
        || parse_verify_layer(name, VERIFY_QSA_TAIL_IN_PREFIX).is_some()
}

/// Captured per-step verify traces from the most recent multi-token (`2 <= S <= 12`)
/// verify forward. Cleared on any `S == 1`, prefill, or reset call.
pub(super) struct VerifyStepTraces {
    pub(super) base_len: usize,
    pub(super) rows: usize,
    pub(super) gdn_trajectories: HashMap<usize, Tensor>,
    pub(super) gdn_conv_ins: HashMap<usize, Tensor>,
    pub(super) ple_conv_ins: HashMap<usize, Tensor>,
    pub(super) qsa_tail_ins: HashMap<usize, Tensor>,
    pub(super) mtp_hidden: Option<Tensor>,
    pub(super) tap_features: Option<Tensor>,
}

/// Parse a hybrid state port name such as `"past_state.12.gdn_recurrent"` into
/// `(12, "gdn_recurrent")`.
pub(super) fn parse_hybrid_past_state(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("past_state.")?;
    let (idx_str, suffix) = rest.split_once('.')?;
    Some((idx_str.parse::<usize>().ok()?, suffix))
}

/// Slice step `step_idx` (`0..S`) from a `[1, S, H, K, V]` F32 trajectory
/// directly into an existing `[1, H, K, V]` F32 destination buffer in place
/// (zero Metal UMA reallocation / zero page-fault churn).
pub(super) fn copy_gdn_trajectory_step_into(
    traj: &Tensor,
    step_idx: usize,
    dst: &mut Tensor,
) -> anyhow::Result<()> {
    let &[1, s, h, k, v] = traj.shape.as_slice() else {
        bail!(
            "verify_gdn_trajectory expected [1, S, H, K, V], got {:?}",
            traj.shape
        );
    };
    if traj.dtype != DataType::Float32 || dst.dtype != DataType::Float32 {
        bail!(
            "verify_gdn_trajectory expected Float32, got {:?} -> {:?}",
            traj.dtype,
            dst.dtype
        );
    }
    if dst.shape != [1, h, k, v] || step_idx >= s {
        bail!(
            "verify_gdn_trajectory step {step_idx} out of bounds for S={s} or dst shape {:?} != [1,{h},{k},{v}]",
            dst.shape
        );
    }
    let bytes = traj
        .try_as_host_bytes()
        .context("read verify_gdn_trajectory host bytes")?;
    let step_elems = h
        .checked_mul(k)
        .and_then(|n| n.checked_mul(v))
        .context("verify_gdn_trajectory step elements overflow")?;
    let step_bytes = step_elems
        .checked_mul(4)
        .context("verify_gdn_trajectory step byte size overflow")?;
    let start = step_idx
        .checked_mul(step_bytes)
        .context("verify_gdn_trajectory offset overflow")?;
    let end = start
        .checked_add(step_bytes)
        .context("verify_gdn_trajectory end offset overflow")?;
    if end > bytes.len() {
        bail!(
            "verify_gdn_trajectory host buffer too short ({} < {end})",
            bytes.len()
        );
    }
    let dst_bytes = dst
        .unique_host_bytes_mut()
        .context("mutably borrow destination gdn_recurrent buffer")?;
    if dst_bytes.len() != step_bytes {
        bail!(
            "destination gdn_recurrent buffer len {} != {step_bytes}",
            dst_bytes.len()
        );
    }
    dst_bytes.copy_from_slice(&bytes[start..end]);
    Ok(())
}

/// Zero uncommitted completed groups `[floor((base+accepted)/G) .. ceil((base+rows)/G)]`
/// directly inside an existing `[1, cap_groups, D]` pooled tensor in place.
pub(super) fn zero_qsa_pooled_tail_in_place(
    pooled: &mut Tensor,
    base_len: usize,
    accepted_steps: usize,
    verify_rows: usize,
    group_size: usize,
) -> anyhow::Result<()> {
    let &[1, cap_groups, width] = pooled.shape.as_slice() else {
        bail!("qsa pooled expected [1, P, D], got {:?}", pooled.shape);
    };
    if group_size == 0 {
        bail!("qsa group_size must be positive");
    }
    let keep_groups = (base_len + accepted_steps) / group_size;
    let clear_end = (base_len + verify_rows)
        .div_ceil(group_size)
        .min(cap_groups);
    if clear_end > keep_groups {
        let row_bytes = width * pooled.dtype.byte_size();
        let bytes = pooled
            .unique_host_bytes_mut()
            .context("mutably borrow qsa pooled buffer")?;
        let start = keep_groups * row_bytes;
        let end = clear_end * row_bytes;
        bytes[start..end].fill(0);
    }
    Ok(())
}

/// Slice step `step_idx` (`0..S`) from a `[1, S, H, K, V]` F32 trajectory into
/// a contiguous `[1, H, K, V]` F32 state tensor.
#[cfg(test)]
pub(super) fn slice_gdn_trajectory_step(traj: &Tensor, step_idx: usize) -> anyhow::Result<Tensor> {
    let &[1, s, h, k, v] = traj.shape.as_slice() else {
        bail!(
            "verify_gdn_trajectory expected [1, S, H, K, V], got {:?}",
            traj.shape
        );
    };
    if traj.dtype != DataType::Float32 {
        bail!(
            "verify_gdn_trajectory expected Float32, got {:?}",
            traj.dtype
        );
    }
    if step_idx >= s {
        bail!("verify_gdn_trajectory step {step_idx} out of bounds for S={s}");
    }
    let bytes = traj
        .try_as_host_bytes()
        .context("read verify_gdn_trajectory host bytes")?;
    let step_elems = h
        .checked_mul(k)
        .and_then(|n| n.checked_mul(v))
        .context("verify_gdn_trajectory step elements overflow")?;
    let step_bytes = step_elems
        .checked_mul(4)
        .context("verify_gdn_trajectory step byte size overflow")?;
    let start = step_idx
        .checked_mul(step_bytes)
        .context("verify_gdn_trajectory offset overflow")?;
    let end = start
        .checked_add(step_bytes)
        .context("verify_gdn_trajectory end offset overflow")?;
    if end > bytes.len() {
        bail!(
            "verify_gdn_trajectory host buffer too short ({} < {end})",
            bytes.len()
        );
    }
    Ok(Tensor::from_raw(
        DataType::Float32,
        vec![1, h, k, v],
        &bytes[start..end],
    )?)
}

/// Reconstruct the causal conv rolling history `[1, C, hist]` after committing
/// `accepted_steps` (`1..=S`) tokens from `base_conv [1, C, hist]` and
/// token-major `conv_in [1, S, C]`.
pub(super) fn slice_conv_history(
    base_conv: &Tensor,
    conv_in: &Tensor,
    accepted_steps: usize,
) -> anyhow::Result<Tensor> {
    let &[1, channels, hist] = base_conv.shape.as_slice() else {
        bail!("conv history expected [1, C, H], got {:?}", base_conv.shape);
    };
    let &[1, s, in_channels] = conv_in.shape.as_slice() else {
        bail!("verify conv_in expected [1, S, C], got {:?}", conv_in.shape);
    };
    if base_conv.dtype != DataType::Float32 || conv_in.dtype != DataType::Float32 {
        bail!(
            "verify conv history requires Float32, got {:?} / {:?}",
            base_conv.dtype,
            conv_in.dtype
        );
    }
    if channels != in_channels || accepted_steps == 0 || accepted_steps > s {
        bail!(
            "verify conv slice mismatch: base_c={channels}, in_c={in_channels}, accepted={accepted_steps}, S={s}"
        );
    }
    let base_bytes = base_conv
        .try_as_host_bytes()
        .context("read base conv history bytes")?;
    let in_bytes = conv_in
        .try_as_host_bytes()
        .context("read verify conv_in bytes")?;
    let mut out = vec![0u8; channels * hist * 4];
    // For each channel c, the concatenated stream of length `hist + accepted_steps`
    // is `[base[c, 0..hist], conv_in[0..accepted_steps, c]]`, and we keep the
    // trailing `hist` elements `[accepted_steps .. accepted_steps + hist]`.
    let keep_from_base = hist.saturating_sub(accepted_steps);
    let base_start_col = accepted_steps.min(hist);
    let first_in_step = accepted_steps.saturating_sub(hist);
    let take_from_in = accepted_steps - first_in_step;
    debug_assert_eq!(keep_from_base + take_from_in, hist);

    if keep_from_base > 0 {
        let keep_bytes = keep_from_base * 4;
        for c in 0..channels {
            let src = (c * hist + base_start_col) * 4;
            let dst = c * hist * 4;
            out[dst..dst + keep_bytes].copy_from_slice(&base_bytes[src..src + keep_bytes]);
        }
    }
    for (local_col, step) in (first_in_step..accepted_steps).enumerate() {
        let dst_col = keep_from_base + local_col;
        let step_base = step * channels * 4;
        for c in 0..channels {
            let src = step_base + c * 4;
            let dst = (c * hist + dst_col) * 4;
            out[dst..dst + 4].copy_from_slice(&in_bytes[src..src + 4]);
        }
    }
    Ok(Tensor::from_raw(
        DataType::Float32,
        vec![1, channels, hist],
        &out,
    )?)
}

/// Shift PLE token history `[1, H]` INT64 forward by `accepted_tokens`.
pub(super) fn shift_ple_token_history(
    base_tokens: &Tensor,
    accepted_tokens: &[TokenId],
) -> anyhow::Result<Tensor> {
    let &[1, hist] = base_tokens.shape.as_slice() else {
        bail!("ple_tokens expected [1, H], got {:?}", base_tokens.shape);
    };
    if base_tokens.dtype != DataType::Int64 {
        bail!("ple_tokens expected Int64, got {:?}", base_tokens.dtype);
    }
    let base_bytes = base_tokens
        .try_as_host_bytes()
        .context("read base ple_tokens bytes")?;
    let mut combined = Vec::with_capacity(hist + accepted_tokens.len());
    for chunk in base_bytes.chunks_exact(8) {
        combined.push(i64::from_le_bytes(chunk.try_into().unwrap()));
    }
    for &tok in accepted_tokens {
        combined.push(i64::from(tok));
    }
    let tail = &combined[combined.len() - hist..];
    let mut out = Vec::with_capacity(hist * 8);
    for &val in tail {
        out.extend_from_slice(&val.to_le_bytes());
    }
    Ok(Tensor::from_raw(DataType::Int64, vec![1, hist], &out)?)
}

/// Reconstruct the QSA CompressionGroups unfinished tail `[1, G, D]` F32 at
/// `base_len + accepted_steps` from `base_tail [1, G, D]` and `tail_in [1, S, D]`.
pub(super) fn slice_qsa_tail(
    base_tail: &Tensor,
    tail_in: &Tensor,
    base_len: usize,
    accepted_steps: usize,
) -> anyhow::Result<Tensor> {
    let &[1, group_size, width] = base_tail.shape.as_slice() else {
        bail!("qsa tail expected [1, G, D], got {:?}", base_tail.shape);
    };
    let &[1, s, in_width] = tail_in.shape.as_slice() else {
        bail!(
            "verify qsa_tail_in expected [1, S, D], got {:?}",
            tail_in.shape
        );
    };
    if base_tail.dtype != DataType::Float32 || tail_in.dtype != DataType::Float32 {
        bail!(
            "verify qsa tail requires Float32, got {:?} / {:?}",
            base_tail.dtype,
            tail_in.dtype
        );
    }
    if width != in_width || group_size == 0 || accepted_steps > s {
        bail!(
            "verify qsa tail mismatch: width={width}/{in_width}, G={group_size}, accepted={accepted_steps}, S={s}"
        );
    }
    let base_bytes = base_tail
        .try_as_host_bytes()
        .context("read base qsa tail bytes")?;
    let in_bytes = tail_in
        .try_as_host_bytes()
        .context("read verify qsa_tail_in bytes")?;
    let row_bytes = width * 4;
    let mut out = vec![0u8; group_size * row_bytes];
    let new_len = base_len + accepted_steps;
    let new_rem = new_len % group_size;
    if new_rem == 0 {
        return Ok(Tensor::from_raw(
            DataType::Float32,
            vec![1, group_size, width],
            &out,
        )?);
    }
    let base_rem = base_len % group_size;
    // Total buffered rows before taking the trailing `new_rem`:
    // `[base_tail[0..base_rem], tail_in[0..accepted_steps]]`.
    let total_rows = base_rem + accepted_steps;
    let start_row = total_rows - new_rem;
    for dst_row in 0..new_rem {
        let src_logical = start_row + dst_row;
        let dst_off = dst_row * row_bytes;
        if src_logical < base_rem {
            let src_off = src_logical * row_bytes;
            out[dst_off..dst_off + row_bytes]
                .copy_from_slice(&base_bytes[src_off..src_off + row_bytes]);
        } else {
            let in_idx = src_logical - base_rem;
            let src_off = in_idx * row_bytes;
            out[dst_off..dst_off + row_bytes]
                .copy_from_slice(&in_bytes[src_off..src_off + row_bytes]);
        }
    }
    Ok(Tensor::from_raw(
        DataType::Float32,
        vec![1, group_size, width],
        &out,
    )?)
}

/// Clone a verify `pooled` tensor `[1, capacity_groups, D]` while zeroing all
/// uncommitted groups in `[floor((base+accepted)/G) .. ceil((base+rows)/G)]`.
#[allow(dead_code)]
pub(super) fn trim_qsa_pooled(
    verify_pooled: &Tensor,
    base_len: usize,
    accepted_steps: usize,
    verify_rows: usize,
    group_size: usize,
) -> anyhow::Result<Tensor> {
    let &[1, cap_groups, width] = verify_pooled.shape.as_slice() else {
        bail!(
            "qsa pooled expected [1, P, D], got {:?}",
            verify_pooled.shape
        );
    };
    if group_size == 0 {
        bail!("qsa group_size must be positive");
    }
    let mut trimmed = verify_pooled
        .try_clone()
        .context("clone verify qsa pooled tensor for partial commit")?;
    let keep_groups = (base_len + accepted_steps) / group_size;
    let clear_end = (base_len + verify_rows)
        .div_ceil(group_size)
        .min(cap_groups);
    if clear_end > keep_groups {
        let row_bytes = width * trimmed.dtype.byte_size();
        let bytes = trimmed
            .unique_host_bytes_mut()
            .context("mutably borrow trimmed qsa pooled bytes")?;
        let start = keep_groups * row_bytes;
        let end = clear_end * row_bytes;
        bytes[start..end].fill(0);
    }
    Ok(trimmed)
}

/// Extract row `row_idx` (`0..S`) from a `[1, S, W]` F32 hidden/tap tensor.
pub(super) fn extract_row_f32(tensor: &Tensor, row_idx: usize) -> anyhow::Result<Vec<f32>> {
    let &[1, s, w] = tensor.shape.as_slice() else {
        bail!("expected [1, S, W] F32 tensor, got {:?}", tensor.shape);
    };
    if tensor.dtype != DataType::Float32 || row_idx >= s {
        bail!(
            "extract_row_f32 invalid dtype={:?} or row {row_idx} >= {s}",
            tensor.dtype
        );
    }
    let bytes = tensor.try_as_host_bytes()?;
    let start = row_idx * w * 4;
    let end = start + w * 4;
    Ok(bytes[start..end]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Extract the leading `count` rows (`0..count`) from a `[1, S, W]` F32 tensor.
pub(super) fn extract_prefix_rows_f32(
    tensor: &Tensor,
    count: usize,
) -> anyhow::Result<(usize, Vec<f32>)> {
    let &[1, s, w] = tensor.shape.as_slice() else {
        bail!("expected [1, S, W] F32 tensor, got {:?}", tensor.shape);
    };
    if tensor.dtype != DataType::Float32 || count > s {
        bail!(
            "extract_prefix_rows_f32 invalid dtype={:?} or count {count} > {s}",
            tensor.dtype
        );
    }
    let bytes = tensor.try_as_host_bytes()?;
    let end = count * w * 4;
    let vals = bytes[..end]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Ok((count, vals))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_tensor(shape: Vec<usize>, vals: &[f32]) -> Tensor {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        Tensor::from_raw(DataType::Float32, shape, &bytes).unwrap()
    }

    fn read_f32(t: &Tensor) -> Vec<f32> {
        t.try_as_host_bytes()
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn conv_history_slice_handles_short_and_long_accept() {
        // C=2, hist=3: base = [[1, 2, 3], [10, 20, 30]]
        let base = f32_tensor(vec![1, 2, 3], &[1.0, 2.0, 3.0, 10.0, 20.0, 30.0]);
        // S=4, C=2: step 0=[4,40], step 1=[5,50], step 2=[6,60], step 3=[7,70]
        let conv_in = f32_tensor(vec![1, 4, 2], &[4.0, 40.0, 5.0, 50.0, 6.0, 60.0, 7.0, 70.0]);
        // accepted = 1 (< hist): [[2,3,4], [20,30,40]]
        assert_eq!(
            read_f32(&slice_conv_history(&base, &conv_in, 1).unwrap()),
            vec![2.0, 3.0, 4.0, 20.0, 30.0, 40.0]
        );
        // accepted = 2 (< hist): [[3,4,5], [30,40,50]]
        assert_eq!(
            read_f32(&slice_conv_history(&base, &conv_in, 2).unwrap()),
            vec![3.0, 4.0, 5.0, 30.0, 40.0, 50.0]
        );
        // accepted = 4 (>= hist): [[5,6,7], [50,60,70]]
        assert_eq!(
            read_f32(&slice_conv_history(&base, &conv_in, 4).unwrap()),
            vec![5.0, 6.0, 7.0, 50.0, 60.0, 70.0]
        );
    }

    #[test]
    fn qsa_tail_slice_matches_group_modulo_boundaries() {
        // G=4, D=2, base_len=2 (base_rem=2): base_tail has 2 filled rows + 2 zero rows.
        let base = f32_tensor(vec![1, 4, 2], &[1.0, 1.5, 2.0, 2.5, 0.0, 0.0, 0.0, 0.0]);
        // S=5 new rows: r0=[3,3.5], r1=[4,4.5], r2=[5,5.5], r3=[6,6.5], r4=[7,7.5]
        let tail_in = f32_tensor(
            vec![1, 5, 2],
            &[3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5],
        );
        // accepted=1 -> new_len=3 (rem=3): [1,1.5, 2,2.5, 3,3.5, 0,0]
        assert_eq!(
            read_f32(&slice_qsa_tail(&base, &tail_in, 2, 1).unwrap()),
            vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 0.0, 0.0]
        );
        // accepted=2 -> new_len=4 (rem=0): all zeros
        assert_eq!(
            read_f32(&slice_qsa_tail(&base, &tail_in, 2, 2).unwrap()),
            vec![0.0; 8]
        );
        // accepted=3 -> new_len=5 (rem=1): [5,5.5, 0,0, 0,0, 0,0]
        assert_eq!(
            read_f32(&slice_qsa_tail(&base, &tail_in, 2, 3).unwrap()),
            vec![5.0, 5.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn gdn_trajectory_step_slices_exact_plane() {
        // [1, S=3, H=2, K=1, V=2] -> step_elems = 4
        let vals: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let traj = f32_tensor(vec![1, 3, 2, 1, 2], &vals);
        let step1 = slice_gdn_trajectory_step(&traj, 1).unwrap();
        assert_eq!(step1.shape, vec![1, 2, 1, 2]);
        assert_eq!(read_f32(&step1), vec![4.0, 5.0, 6.0, 7.0]);
    }
}
