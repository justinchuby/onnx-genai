//! `com.microsoft::LinearAttention` — gated delta-rule linear attention
//! (Gated DeltaNet, as used by Qwen3-Next / Qwen3.5) with a per-head recurrent
//! state matrix.
//!
//! Faithful CPU port of ONNX Runtime's contrib kernel
//! (`contrib_ops/cpu/bert/linear_attention.cc`), verified to fp32 epsilon
//! against ORT 1.26 (see `tests/qwen35_ort_parity.rs`).
//!
//! ## Contract
//!
//! Inputs (packed, channels-last):
//!
//! * `query` — `[B, T, H_q · d_k]` (already L2-normalized and scaled by the
//!   producer for Qwen3.5).
//! * `key` — `[B, T, n_k · d_k]` (already L2-normalized).
//! * `value` — `[B, T, H_kv · d_v]`.
//! * `past_state` — optional `[B, H_kv, d_k, d_v]`; zeros when absent.
//! * `decay` — optional log-decay gate `g`, `[B, T, H_kv]` (per head) or
//!   `[B, T, H_kv · d_k]` (per key dim). The step decay is `exp(g)`.
//! * `beta` — optional gate, `[B, T, H_kv]` (per head) or `[B, T, 1]`.
//!
//! Outputs:
//!
//! * `output` — `[B, T, max(H_q, H_kv) · d_v]`.
//! * `present_state` — `[B, H_kv, d_k, d_v]`.
//!
//! `update_rule` selects which gates participate:
//!
//! | rule          | decay | delta (retrieval + beta) |
//! |---------------|:-----:|:------------------------:|
//! | `linear`      |   —   |            —             |
//! | `gated`       |   ✓   |            —             |
//! | `delta`       |   —   |            ✓             |
//! | `gated_delta` |   ✓   |            ✓             |
//!
//! Per timestep `t`, per kv-head `h` (state `S` is `[d_k, d_v]`, row-major
//! `S[i·d_v + j]`):
//!
//! ```text
//! decay:      S        *= exp(g_t)                       (gated / gated_delta)
//! retrieval:  r[j]      = Σ_i S[i, j] · k_t[i]           (delta / gated_delta)
//! delta:      d[j]      = beta_t · (v_t[j] − r[j])
//!             S[i, j]  += k_t[i] · d[j]
//! linear:     S[i, j]  += k_t[i] · v_t[j]                (linear / gated)
//! readout:    o_t[j]    = scale · Σ_i q_t[i] · S[i, j]   (uses the updated S)
//! ```
//!
//! `scale` defaults to `1 / sqrt(d_k)` when the attribute is `0`. GQA is
//! supported in both directions: when `H_q ≥ H_kv` several query heads share a
//! kv state (`heads_per_group = H_q / H_kv`); when `H_q < H_kv` (inverse GQA)
//! several kv states map to one query head. `n_k` (key head count) may be
//! smaller than `H_kv`, in which case several kv heads share a key head.
//!
//! Compute is in `f32` (ORT's CPU kernel is `float`-only); `f16`/`bf16` inputs
//! are widened and outputs narrowed so the kernel stays dtype-parameterized
//! (RULES.md §2) without changing the arithmetic.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::linear_attention::{Heads, has_trajectory};
use onnx_runtime_ir::{DataType, Node};

use super::check_arity;
use crate::dtype::{
    output_direct_write_eligible, slice_byte_range, to_dense_f32_widen, write_dense_f32_narrow,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum UpdateRule {
    Linear,
    Gated,
    Delta,
    GatedDelta,
}

impl UpdateRule {
    fn name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Gated => "gated",
            Self::Delta => "delta",
            Self::GatedDelta => "gated_delta",
        }
    }

    fn needs_decay(self) -> bool {
        matches!(self, UpdateRule::Gated | UpdateRule::GatedDelta)
    }
    fn needs_delta(self) -> bool {
        matches!(self, UpdateRule::Delta | UpdateRule::GatedDelta)
    }
}

pub struct LinearAttentionKernel {
    standard: bool,
    trajectory: bool,
    heads: Heads,
    update_rule: UpdateRule,
    /// `None` => resolve to `1 / sqrt(d_k)` at execute time.
    scale: Option<f32>,
}

pub struct LinearAttentionFactory;

impl KernelFactory for LinearAttentionFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let opset =
            matches!(node.domain(), "" | "ai.onnx").then(|| node.local_opset().unwrap_or(27));
        let heads = Heads::from_node(node, opset)
            .map_err(|detail| EpError::KernelFailed(format!("LinearAttention: {detail}")))?;

        let update_rule = match node.attr("update_rule").and_then(|a| a.as_str()) {
            Some("linear") => UpdateRule::Linear,
            Some("gated") => UpdateRule::Gated,
            Some("delta") => UpdateRule::Delta,
            None | Some("gated_delta") => UpdateRule::GatedDelta,
            Some(other) => {
                return Err(EpError::KernelFailed(format!(
                    "LinearAttention: update_rule must be one of linear, gated, delta, \
                     gated_delta; got {other:?}"
                )));
            }
        };

        // ORT resolves a `0` (or missing) scale attribute to `1 / sqrt(d_k)`.
        let scale = match node.attr("scale").and_then(|a| a.as_float()) {
            Some(s) if s != 0.0 => Some(s),
            _ => None,
        };

        Ok(Box::new(LinearAttentionKernel {
            standard: opset.is_some(),
            trajectory: opset.is_some_and(has_trajectory),
            heads,
            update_rule,
            scale,
        }))
    }
}

impl Kernel for LinearAttentionKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        // query, key, value required; past_state, decay, beta optional.
        check_arity("LinearAttention", inputs, outputs, 3, 6, 1)?;
        let optional = |index| inputs.get(index).filter(|v: &&TensorView| !v.is_absent());
        let past_state = optional(3);
        let decay = optional(4);
        let beta = optional(5);
        if self.standard {
            let dtype = inputs[0].dtype;
            let state_dtype = past_state.map_or(dtype, |state| state.dtype);
            let supported = |d| {
                matches!(
                    d,
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16
                )
            };
            if !(2..=if self.trajectory { 3 } else { 2 }).contains(&outputs.len())
                || outputs[0].is_absent()
                || outputs[1].is_absent()
            {
                return Err(EpError::KernelFailed(
                    "LinearAttention: expected output and present_state, plus optional states in opset 29+".into(),
                ));
            }
            if !supported(dtype)
                || !supported(state_dtype)
                || inputs[..3]
                    .iter()
                    .chain(decay)
                    .chain(beta)
                    .any(|v| v.dtype != dtype)
                || outputs[0].dtype != dtype
                || outputs[1].dtype != state_dtype
                || outputs
                    .get(2)
                    .is_some_and(|s| !s.is_absent() && s.dtype != state_dtype)
            {
                return Err(EpError::KernelFailed(format!(
                    "LinearAttention: activations must all use {dtype:?} and state {state_dtype:?}; supported types are Float32, Float16 and BFloat16"
                )));
            }
        }

        let q_shape = inputs[0].shape;
        let k_shape = inputs[1].shape;
        let v_shape = inputs[2].shape;
        if q_shape.len() != 3 || k_shape.len() != 3 || v_shape.len() != 3 {
            return Err(EpError::KernelFailed(format!(
                "LinearAttention: query/key/value must be rank 3 [B, T, H·D], got {q_shape:?}, \
                 {k_shape:?}, {v_shape:?}"
            )));
        }
        let (batch, seq, q_hidden) = (q_shape[0], q_shape[1], q_shape[2]);
        if k_shape[0] != batch || v_shape[0] != batch || k_shape[1] != seq || v_shape[1] != seq {
            return Err(EpError::KernelFailed(format!(
                "LinearAttention: query/key/value batch and sequence dims must agree; got \
                 {q_shape:?}, {k_shape:?}, {v_shape:?}"
            )));
        }

        let q_num_heads = self.heads.query;
        let state_heads = self.heads.state;
        if !q_hidden.is_multiple_of(q_num_heads) {
            return Err(EpError::KernelFailed(format!(
                "LinearAttention: query hidden {q_hidden} not divisible by q_num_heads {q_num_heads}"
            )));
        }
        let d_k = q_hidden / q_num_heads;
        let n_k_heads = self
            .heads
            .packed_key_heads(k_shape[2], d_k, self.standard)
            .map_err(|detail| EpError::KernelFailed(format!("LinearAttention: {detail}")))?;
        if !v_shape[2].is_multiple_of(state_heads) || (self.trajectory && v_shape[2] == 0) {
            return Err(EpError::KernelFailed(format!(
                "LinearAttention: value hidden {} must be divisible by the state head count {state_heads} (and positive in opset 29+)",
                v_shape[2]
            )));
        }
        let d_v = v_shape[2] / state_heads;
        let heads_per_group = self.heads.queries_per_state;
        let kv_per_k_head = state_heads / n_k_heads;

        let scale = self.scale.unwrap_or_else(|| 1.0 / (d_k as f32).sqrt());

        let needs_decay = self.update_rule.needs_decay();
        let needs_delta = self.update_rule.needs_delta();

        if self.standard {
            if let Some(detail) = onnx_runtime_ir::linear_attention::gate_error(
                self.update_rule.name(),
                decay.is_some(),
                beta.is_some(),
            ) {
                return Err(EpError::KernelFailed(format!("LinearAttention: {detail}")));
            }
        } else if needs_decay && decay.is_none() {
            return Err(EpError::KernelFailed(
                "LinearAttention: decay input is required for update_rule=gated/gated_delta".into(),
            ));
        }
        if !self.standard && needs_delta && beta.is_none() {
            return Err(EpError::KernelFailed(
                "LinearAttention: beta input is required for update_rule=delta/gated_delta".into(),
            ));
        }

        // decay layout: per-head (last dim H_kv) or per-key-dim (H_kv · d_k).
        let (decay_data, decay_per_key_dim) = match decay {
            Some(view) if needs_decay => {
                let s = view.shape;
                if s.len() != 3 || s[0] != batch || s[1] != seq {
                    return Err(EpError::KernelFailed(format!(
                        "LinearAttention: decay must be [B={batch}, T={seq}, ...], got {s:?}"
                    )));
                }
                let per_key = if s[2] == state_heads {
                    false
                } else if state_heads.checked_mul(d_k) == Some(s[2]) {
                    true
                } else {
                    return Err(EpError::KernelFailed(format!(
                        "LinearAttention: decay last dim must be the state head count {state_heads} or \
                         that count times d_k={d_k}, got {}",
                        s[2]
                    )));
                };
                (Some(to_dense_f32_widen("LinearAttention", view)?), per_key)
            }
            _ => (None, false),
        };

        // beta layout: per-head (last dim H_kv) or shared (last dim 1).
        let (beta_data, beta_per_head) = match beta {
            Some(view) if needs_delta => {
                let s = view.shape;
                if s.len() != 3 || s[0] != batch || s[1] != seq {
                    return Err(EpError::KernelFailed(format!(
                        "LinearAttention: beta must be [B={batch}, T={seq}, ...], got {s:?}"
                    )));
                }
                let per_head = if s[2] == state_heads {
                    true
                } else if s[2] == 1 {
                    false
                } else {
                    return Err(EpError::KernelFailed(format!(
                        "LinearAttention: beta last dim must be the state head count {state_heads} or 1, got {}",
                        s[2]
                    )));
                };
                (Some(to_dense_f32_widen("LinearAttention", view)?), per_head)
            }
            _ => (None, false),
        };

        let q = to_dense_f32_widen("LinearAttention", &inputs[0])?;
        let k = to_dense_f32_widen("LinearAttention", &inputs[1])?;
        let v = to_dense_f32_widen("LinearAttention", &inputs[2])?;

        let state_per_head = d_k * d_v;
        let total_state = batch * state_heads * state_per_head;
        let present_shape = [batch, state_heads, d_k, d_v];
        let state_init = if let Some(view) = past_state {
            let s = view.shape;
            if s != present_shape {
                return Err(EpError::KernelFailed(format!(
                    "LinearAttention: past_state must have shape {present_shape:?}, got {s:?}"
                )));
            }
            Some(to_dense_f32_widen("LinearAttention", view)?)
        } else {
            None
        };

        let output_hidden = self.heads.output * d_v;
        let mut trajectory = None;
        if self.standard {
            let output_shape = [batch, seq, output_hidden];
            for (name, actual, expected) in [
                ("output", outputs[0].shape, output_shape.as_slice()),
                ("present_state", outputs[1].shape, present_shape.as_slice()),
            ] {
                if actual != expected {
                    return Err(EpError::KernelFailed(format!(
                        "LinearAttention: {name} must have shape {expected:?}, got {actual:?}"
                    )));
                }
            }
            if let Some(states) = outputs.get(2).filter(|s| !s.is_absent()) {
                let expected = [batch, seq, state_heads, d_k, d_v];
                if states.shape != expected {
                    return Err(EpError::KernelFailed(format!(
                        "LinearAttention: states must have shape {expected:?}, got {:?}",
                        states.shape
                    )));
                }
                trajectory = Some(vec![0.0; states.numel()]);
            }
        }
        let (primary_output, present_outputs) = outputs.split_at_mut(1);
        let output_len = batch * seq * output_hidden;

        // Empty outputs can have a byte-aligned dangling pointer. Use the
        // writeback path for them rather than forming a typed slice.
        // In-place-aliasing guard (see `dtype::output_direct_write_eligible`):
        // the present state and the primary output are written directly into
        // their executor buffers, but a persistent DeviceIoBinding may bind an
        // input (q/k/v/decay/beta/past_state) onto either one. `readout` reads q
        // and the live state while writing each output row, every timestep reads
        // k/v/decay/beta, and copying past_state into a present buffer that
        // aliases it is copy-`nonoverlapping` UB. So take a direct path only when
        // the target byte range is disjoint from every widened input; otherwise
        // compute into an owned buffer and copy out at the end. A `Cow::Owned`
        // widen is a fresh buffer that never overlaps.
        let input_ranges: Vec<_> = [
            Some(&*q),
            Some(&*k),
            Some(&*v),
            decay_data.as_deref(),
            beta_data.as_deref(),
            state_init.as_deref(),
        ]
        .into_iter()
        .flatten()
        .map(slice_byte_range)
        .collect();

        // Working recurrent state. When the present output is a non-aliasing
        // native contiguous f32 buffer, use it directly and copy the past state
        // in once, avoiding a per-layer ~1 MiB allocation plus a second
        // full-state copy on Qwen3.5. If it would alias an input (e.g. an
        // in-place present==past_state binding), fall back to an owned buffer so
        // the copy and the in-place updates stay sound.
        let in_rayon = crate::kernels::decoded_projection::in_explicit_rayon_pool();
        let has_parallel_workers = if in_rayon {
            rayon::current_num_threads() > 1
        } else {
            crate::task_runtime::can_parallelize()
        };
        let standard_fp_mode = crate::task_runtime::caller_has_standard_fp_mode();
        let parallel_single_step = batch * state_heads > 1
            && seq == 1
            && state_per_head > 0
            && d_v > 0
            && trajectory.is_none()
            && has_parallel_workers
            && standard_fp_mode;

        let mut owned_state;
        let (state, state_is_direct, deferred_init): (
            &mut [std::mem::MaybeUninit<f32>],
            bool,
            bool,
        ) = if present_outputs.first_mut().is_some_and(|present| {
            total_state != 0 && output_direct_write_eligible(present, total_state, &input_ranges)
        }) {
            let present = present_outputs.first_mut().unwrap();
            // SAFETY: the guard proved a host-accessible aligned contiguous
            // Float32 buffer of `total_state` elements disjoint from every
            // input. Using `&mut [MaybeUninit<f32>]` stays sound on
            // uninitialized `HostAllocator` outputs.
            let state_ptr = present.data_ptr_mut::<f32>();
            if parallel_single_step {
                // Defer initial state copy/zeroing into each parallel head worker
                // so it fuses with decay+retrieval without a single-threaded 63 MB memcpy.
                let state = unsafe {
                    std::slice::from_raw_parts_mut(
                        state_ptr.cast::<std::mem::MaybeUninit<f32>>(),
                        total_state,
                    )
                };
                (state, true, true)
            } else {
                if let Some(initial) = state_init.as_deref() {
                    // SAFETY: `initial` is disjoint from `state_ptr` and has `total_state` f32s.
                    unsafe {
                        std::ptr::copy_nonoverlapping(initial.as_ptr(), state_ptr, total_state);
                    }
                } else {
                    // SAFETY: all-zero bytes represent valid `0.0f32`.
                    unsafe {
                        std::ptr::write_bytes(state_ptr, 0, total_state);
                    }
                }
                let state = unsafe {
                    std::slice::from_raw_parts_mut(
                        state_ptr.cast::<std::mem::MaybeUninit<f32>>(),
                        total_state,
                    )
                };
                (state, true, false)
            }
        } else {
            owned_state = state_init
                .as_deref()
                .map(<[f32]>::to_vec)
                .unwrap_or_else(|| vec![0.0f32; total_state]);
            // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`.
            let slice = unsafe {
                std::slice::from_raw_parts_mut(
                    owned_state
                        .as_mut_ptr()
                        .cast::<std::mem::MaybeUninit<f32>>(),
                    total_state,
                )
            };
            (slice, false, false)
        };

        // The primary output must additionally not alias the working state,
        // which `readout` reads while each output row is written.
        let direct_output = {
            let mut ranges = input_ranges;
            let state_start = state.as_ptr() as usize;
            if let Some(state_end) = total_state
                .checked_mul(size_of::<f32>())
                .and_then(|bytes| state_start.checked_add(bytes))
            {
                ranges.push(state_start..state_end);
                output_len != 0
                    && output_direct_write_eligible(&primary_output[0], output_len, &ranges)
            } else {
                false
            }
        };
        let mut owned_output: Vec<f32> = Vec::new();
        let output: &mut [std::mem::MaybeUninit<f32>] = if direct_output {
            // SAFETY: the guard proved a host-accessible aligned contiguous
            // Float32 buffer of `output_len` elements disjoint from every input
            // and the working state.
            unsafe {
                std::slice::from_raw_parts_mut(
                    primary_output[0].data_ptr_mut::<std::mem::MaybeUninit<f32>>(),
                    output_len,
                )
            }
        } else {
            owned_output = vec![0.0f32; output_len];
            // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`.
            unsafe {
                std::slice::from_raw_parts_mut(
                    owned_output
                        .as_mut_ptr()
                        .cast::<std::mem::MaybeUninit<f32>>(),
                    output_len,
                )
            }
        };

        let params = HeadParams {
            seq,
            d_k,
            d_v,
            q_num_heads,
            state_heads,
            n_k_heads,
            heads_per_group,
            output_hidden,
            scale,
            needs_decay,
            decay_per_key_dim,
            needs_delta,
            beta_per_head,
        };

        if parallel_single_step {
            let out_per_kv_head = if heads_per_group > 0 {
                heads_per_group * d_v
            } else {
                d_v
            };
            let init_ref = deferred_init.then_some(state_init.as_deref());
            if !in_rayon {
                let state_base = crate::strided::SyncMutPtr(state.as_mut_ptr());
                let out_base = crate::strided::SyncMutPtr(output.as_mut_ptr());
                let q_ref = &q;
                let k_ref = &k;
                let v_ref = &v;
                let decay_ref = decay_data.as_deref();
                let beta_ref = beta_data.as_deref();
                crate::task_runtime::for_each_range(batch * state_heads, 1, |start, end| {
                    let mut stack_ret = [0.0f32; 256];
                    let mut heap_ret = Vec::new();
                    let retrieved: &mut [f32] = if d_v <= stack_ret.len() {
                        &mut stack_ret[..d_v]
                    } else {
                        heap_ret.resize(d_v, 0.0);
                        &mut heap_ret
                    };
                    for idx in start..end {
                        let b = idx / state_heads;
                        let h_kv = idx % state_heads;
                        let h_k = h_kv / kv_per_k_head;
                        let head_init = init_ref.map(|opt| {
                            opt.map(|s| &s[idx * state_per_head..(idx + 1) * state_per_head])
                        });
                        // SAFETY: disjoint slices per `idx < batch * state_heads`.
                        let (head_state, head_out) = unsafe {
                            (
                                std::slice::from_raw_parts_mut(
                                    state_base.as_ptr().add(idx * state_per_head),
                                    state_per_head,
                                ),
                                std::slice::from_raw_parts_mut(
                                    out_base.as_ptr().add(idx * out_per_kv_head),
                                    out_per_kv_head,
                                ),
                            )
                        };
                        process_head_single_step(
                            head_state, head_init, q_ref, k_ref, v_ref, decay_ref, beta_ref,
                            head_out, retrieved, b, h_kv, h_k, &params,
                        );
                    }
                });
            } else {
                use rayon::prelude::*;
                state
                    .par_chunks_mut(state_per_head)
                    .zip(output.par_chunks_mut(out_per_kv_head))
                    .enumerate()
                    .for_each(|(idx, (head_state, head_out))| {
                        let b = idx / state_heads;
                        let h_kv = idx % state_heads;
                        let h_k = h_kv / kv_per_k_head;
                        let mut stack_ret = [0.0f32; 256];
                        let mut heap_ret;
                        let retrieved: &mut [f32] = if d_v <= stack_ret.len() {
                            &mut stack_ret[..d_v]
                        } else {
                            heap_ret = vec![0.0f32; d_v];
                            &mut heap_ret
                        };
                        let head_init = init_ref.map(|opt| {
                            opt.map(|s| &s[idx * state_per_head..(idx + 1) * state_per_head])
                        });
                        process_head_single_step(
                            head_state,
                            head_init,
                            &q,
                            &k,
                            &v,
                            decay_data.as_deref(),
                            beta_data.as_deref(),
                            head_out,
                            retrieved,
                            b,
                            h_kv,
                            h_k,
                            &params,
                        );
                    });
            }
        } else if batch * state_heads > 1
            && has_parallel_workers
            && standard_fp_mode
            && batch * state_heads * seq * d_k * d_v >= 64 * 1024
        {
            // SAFETY: when `!parallel_single_step`, `state` was fully initialized above.
            let state_len = state.len();
            let state_init_slice = unsafe {
                std::slice::from_raw_parts_mut(state.as_mut_ptr().cast::<f32>(), state_len)
            };
            use rayon::prelude::*;
            let state_ptr = crate::strided::SyncMutPtr(state_init_slice.as_mut_ptr());
            let out_ptr = crate::strided::SyncMutPtr(output.as_mut_ptr());
            let out_len = output.len();
            let traj_ptr = trajectory
                .as_deref_mut()
                .map(|t| (crate::strided::SyncMutPtr(t.as_mut_ptr()), t.len()));
            let q_ref = &q;
            let k_ref = &k;
            let v_ref = &v;
            let decay_ref = decay_data.as_deref();
            let beta_ref = beta_data.as_deref();
            let run_head = |idx: usize| {
                let b = idx / state_heads;
                let h_kv = idx % state_heads;
                let h_k = h_kv / kv_per_k_head;
                let mut stack_ret = [0.0f32; 256];
                let mut heap_ret;
                let retrieved: &mut [f32] = if d_v <= stack_ret.len() {
                    &mut stack_ret[..d_v]
                } else {
                    heap_ret = vec![0.0f32; d_v];
                    &mut heap_ret
                };
                // SAFETY: each `idx` owns a disjoint `state_per_head` slice in
                // `state`, writes only its own head slot in `output`, and its
                // own `(row * state_heads + h_kv)` slice in `trajectory`.
                unsafe {
                    let head_state = std::slice::from_raw_parts_mut(
                        state_ptr.as_ptr().add(idx * state_per_head),
                        state_per_head,
                    );
                    process_head_raw(
                        head_state,
                        q_ref,
                        k_ref,
                        v_ref,
                        decay_ref,
                        beta_ref,
                        out_ptr.as_ptr(),
                        out_len,
                        traj_ptr.map(|(p, l)| (p.as_ptr(), l)),
                        retrieved,
                        b,
                        h_kv,
                        h_k,
                        &params,
                    );
                }
            };
            let total_heads = batch * state_heads;
            if in_rayon {
                (0..total_heads).into_par_iter().for_each(run_head);
            } else {
                crate::task_runtime::for_each_range(total_heads, 1, |start, end| {
                    for idx in start..end {
                        run_head(idx);
                    }
                });
            }
        } else {
            // SAFETY: when `!parallel_single_step`, `state` was fully initialized above.
            let state_len = state.len();
            let state_init_slice = unsafe {
                std::slice::from_raw_parts_mut(state.as_mut_ptr().cast::<f32>(), state_len)
            };
            let mut retrieved = vec![0.0f32; d_v];
            for b in 0..batch {
                for h_kv in 0..state_heads {
                    let h_k = h_kv / kv_per_k_head;
                    let s_off = (b * state_heads + h_kv) * state_per_head;
                    process_head(
                        &mut state_init_slice[s_off..s_off + state_per_head],
                        &q,
                        &k,
                        &v,
                        decay_data.as_deref(),
                        beta_data.as_deref(),
                        output,
                        trajectory.as_deref_mut(),
                        &mut retrieved,
                        b,
                        h_kv,
                        h_k,
                        &params,
                    );
                }
            }
        }

        if !direct_output {
            write_dense_f32_narrow("LinearAttention", &mut primary_output[0], &owned_output)?;
        }
        if !state_is_direct && let Some(present) = present_outputs.first_mut() {
            // SAFETY: every element of `state` (`owned_state`) was initialized above.
            let state_init =
                unsafe { std::slice::from_raw_parts(state.as_ptr().cast::<f32>(), state.len()) };
            write_dense_f32_narrow("LinearAttention", present, state_init)?;
        }
        if let Some(trajectory) = trajectory {
            write_dense_f32_narrow("LinearAttention", &mut present_outputs[1], &trajectory)?;
        }
        Ok(())
    }
}

/// Immutable per-invocation dimensions/flags shared by every head task.
struct HeadParams {
    seq: usize,
    d_k: usize,
    d_v: usize,
    q_num_heads: usize,
    state_heads: usize,
    n_k_heads: usize,
    heads_per_group: usize,
    output_hidden: usize,
    scale: f32,
    needs_decay: bool,
    decay_per_key_dim: bool,
    needs_delta: bool,
    beta_per_head: bool,
}

/// Single-step (`seq == 1`) head update writing directly to this head's
/// disjoint output slice, enabling safe parallel dispatch across all heads.
#[allow(clippy::too_many_arguments)]
fn process_head_single_step(
    state: &mut [std::mem::MaybeUninit<f32>],
    deferred_init: Option<Option<&[f32]>>,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: Option<&[f32]>,
    beta: Option<&[f32]>,
    head_out: &mut [std::mem::MaybeUninit<f32>],
    retrieved: &mut [f32],
    batch_idx: usize,
    h_kv: usize,
    h_k: usize,
    p: &HeadParams,
) {
    let d_k = p.d_k;
    let d_v = p.d_v;
    let row = batch_idx;
    let kt = &k[row * (p.n_k_heads * d_k) + h_k * d_k..][..d_k];
    let vt = &v[row * (p.state_heads * d_v) + h_kv * d_v..][..d_v];

    // Pass 1: Fuse deferred copy (or zeroing), decay scaling, and delta
    // retrieval into a single sequential sweep over the [d_k, d_v] head state.
    if p.needs_delta {
        retrieved.fill(0.0);
    }
    let decay_slice = p
        .needs_decay
        .then(|| decay.expect("decay presence validated"));
    let scalar_decay = decay_slice
        .filter(|_| !p.decay_per_key_dim)
        .map(|d| d[row * p.state_heads + h_kv].exp());
    let per_key_decay = decay_slice
        .filter(|_| p.decay_per_key_dim)
        .map(|d| &d[row * (p.state_heads * d_k) + h_kv * d_k..][..d_k]);

    let state: &mut [f32] = match deferred_init {
        Some(None) => {
            // Omitted initial state is semantically an all-zero tensor: only take
            // the zero-fill shortcut when all decay factors and (for delta mode)
            // key elements are finite so `0.0 * Inf`/`NaN` still propagates `NaN`.
            let decays_finite = if let Some(sd) = scalar_decay {
                sd.is_finite()
            } else if let Some(pk) = per_key_decay {
                pk.iter().all(|&d| d.exp().is_finite())
            } else {
                true
            };
            let keys_finite = !p.needs_delta || kt.iter().all(|&x| x.is_finite());
            if decays_finite && keys_finite {
                // SAFETY: all-zero bytes represent valid `0.0f32`.
                let state_len = state.len();
                unsafe {
                    let ptr = state.as_mut_ptr().cast::<f32>();
                    std::ptr::write_bytes(ptr, 0, state_len);
                    std::slice::from_raw_parts_mut(ptr, state_len)
                }
            } else {
                for i in 0..d_k {
                    let s_row = &mut state[i * d_v..(i + 1) * d_v];
                    let g = if let Some(sd) = scalar_decay {
                        sd
                    } else if let Some(pk) = per_key_decay {
                        pk[i].exp()
                    } else {
                        1.0
                    };
                    let val = if p.needs_decay { 0.0f32 * g } else { 0.0f32 };
                    if p.needs_delta {
                        let ki = kt[i];
                        for (s, r) in s_row.iter_mut().zip(retrieved.iter_mut()) {
                            s.write(val);
                            *r += val * ki;
                        }
                    } else {
                        for s in s_row.iter_mut() {
                            s.write(val);
                        }
                    }
                }
                let state_len = state.len();
                // SAFETY: every element of `state` was written in the loop above.
                unsafe {
                    std::slice::from_raw_parts_mut(state.as_mut_ptr().cast::<f32>(), state_len)
                }
            }
        }
        Some(Some(init)) => {
            for i in 0..d_k {
                let s_row = &mut state[i * d_v..(i + 1) * d_v];
                let i_row = &init[i * d_v..(i + 1) * d_v];
                let g = if let Some(sd) = scalar_decay {
                    sd
                } else if let Some(pk) = per_key_decay {
                    pk[i].exp()
                } else {
                    1.0
                };
                if p.needs_delta {
                    let ki = kt[i];
                    if p.needs_decay {
                        for ((s, &src), r) in s_row.iter_mut().zip(i_row).zip(retrieved.iter_mut())
                        {
                            let val = src * g;
                            s.write(val);
                            *r += val * ki;
                        }
                    } else {
                        for ((s, &src), r) in s_row.iter_mut().zip(i_row).zip(retrieved.iter_mut())
                        {
                            s.write(src);
                            *r += src * ki;
                        }
                    }
                } else if p.needs_decay {
                    for (s, &src) in s_row.iter_mut().zip(i_row) {
                        s.write(src * g);
                    }
                } else {
                    // SAFETY: `i_row` has `d_v` elements disjoint from `s_row`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            i_row.as_ptr(),
                            s_row.as_mut_ptr().cast::<f32>(),
                            d_v,
                        );
                    }
                }
            }
            // SAFETY: all `d_k * d_v == state.len()` elements were initialized above.
            let state_len = state.len();
            unsafe { std::slice::from_raw_parts_mut(state.as_mut_ptr().cast::<f32>(), state_len) }
        }
        None => {
            // SAFETY: caller pre-initialized `state` when `deferred_init` is `None`.
            let state_len = state.len();
            let state = unsafe {
                std::slice::from_raw_parts_mut(state.as_mut_ptr().cast::<f32>(), state_len)
            };
            for i in 0..d_k {
                let s_row = &mut state[i * d_v..(i + 1) * d_v];
                if p.needs_decay {
                    let g = if let Some(sd) = scalar_decay {
                        sd
                    } else {
                        per_key_decay.unwrap()[i].exp()
                    };
                    if p.needs_delta {
                        let ki = kt[i];
                        for (s, r) in s_row.iter_mut().zip(retrieved.iter_mut()) {
                            let val = *s * g;
                            *s = val;
                            *r += val * ki;
                        }
                    } else {
                        scale_slice(s_row, g);
                    }
                } else if p.needs_delta {
                    axpy_slice(retrieved, s_row, kt[i]);
                }
            }
            state
        }
    };

    let update_vec: &[f32] = if p.needs_delta {
        let bt = if p.beta_per_head {
            beta.expect("beta presence validated")[row * p.state_heads + h_kv]
        } else {
            beta.expect("beta presence validated")[row]
        };
        for (r, &vv) in retrieved.iter_mut().zip(vt.iter()) {
            *r = bt * (vv - *r);
        }
        retrieved
    } else {
        vt
    };

    // Pass 2: Fuse rank-1 state update with readout when there is 1 query head
    // per KV head (common decode path), keeping the [d_k, d_v] state in L1D.
    if p.heads_per_group == 1 {
        let h_q = h_kv;
        let qt = &q[row * (p.q_num_heads * d_k) + h_q * d_k..][..d_k];
        // SAFETY: zero-initialize `head_out[..d_v]` before accumulating into `&mut [f32]`.
        let ot = unsafe {
            let ptr = head_out.as_mut_ptr().cast::<f32>();
            std::ptr::write_bytes(ptr, 0, d_v);
            std::slice::from_raw_parts_mut(ptr, d_v)
        };
        for i in 0..d_k {
            let ki = kt[i];
            let qi = qt[i];
            let s_row = &mut state[i * d_v..(i + 1) * d_v];
            for ((s, &u), o) in s_row.iter_mut().zip(update_vec).zip(ot.iter_mut()) {
                let val = *s + ki * u;
                *s = val;
                *o += qi * val;
            }
        }
        if p.scale != 1.0 {
            for o in ot.iter_mut() {
                *o *= p.scale;
            }
        }
    } else {
        for (i, &ki) in kt.iter().enumerate() {
            axpy_slice(&mut state[i * d_v..(i + 1) * d_v], update_vec, ki);
        }
        if p.heads_per_group > 0 {
            for g in 0..p.heads_per_group {
                let h_q = h_kv * p.heads_per_group + g;
                let qt = &q[row * (p.q_num_heads * d_k) + h_q * d_k..][..d_k];
                let ot = &mut head_out[g * d_v..(g + 1) * d_v];
                readout_into_uninit(qt, state, ot, d_v, p.scale);
            }
        } else {
            let h_q = h_kv / (p.state_heads / p.q_num_heads);
            let qt = &q[row * (p.q_num_heads * d_k) + h_q * d_k..][..d_k];
            readout_into_uninit(qt, state, &mut head_out[..d_v], d_v, p.scale);
        }
    }
}

#[inline]
fn readout_into_uninit(
    qt: &[f32],
    state: &[f32],
    ot_uninit: &mut [std::mem::MaybeUninit<f32>],
    d_v: usize,
    scale: f32,
) {
    // SAFETY: zero-initialize all `d_v` elements before converting to `&mut [f32]`.
    let len = ot_uninit.len();
    let ot = unsafe {
        let ptr = ot_uninit.as_mut_ptr().cast::<f32>();
        std::ptr::write_bytes(ptr, 0, len);
        std::slice::from_raw_parts_mut(ptr, len)
    };
    for (i, &qi) in qt.iter().enumerate() {
        axpy_slice(ot, &state[i * d_v..(i + 1) * d_v], qi);
    }
    scale_slice(ot, scale);
}

#[inline]
fn scale_slice(dst: &mut [f32], factor: f32) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON detected; chunked bounds match slice length.
        unsafe {
            scale_slice_neon(dst, factor);
        }
        return;
    }
    for s in dst.iter_mut() {
        *s *= factor;
    }
}

#[inline]
fn axpy_slice(dst: &mut [f32], src: &[f32], alpha: f32) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON detected; equal-length bounds checked by min len.
        unsafe {
            axpy_slice_neon(dst, src, alpha);
        }
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn scale_slice_neon(dst: &mut [f32], factor: f32) {
    use std::arch::aarch64::*;
    let vf = vdupq_n_f32(factor);
    let n = dst.len();
    let ptr = dst.as_mut_ptr();
    let mut i = 0;
    unsafe {
        while i + 16 <= n {
            vst1q_f32(ptr.add(i), vmulq_f32(vld1q_f32(ptr.add(i)), vf));
            vst1q_f32(ptr.add(i + 4), vmulq_f32(vld1q_f32(ptr.add(i + 4)), vf));
            vst1q_f32(ptr.add(i + 8), vmulq_f32(vld1q_f32(ptr.add(i + 8)), vf));
            vst1q_f32(ptr.add(i + 12), vmulq_f32(vld1q_f32(ptr.add(i + 12)), vf));
            i += 16;
        }
        while i + 4 <= n {
            vst1q_f32(ptr.add(i), vmulq_f32(vld1q_f32(ptr.add(i)), vf));
            i += 4;
        }
        while i < n {
            *ptr.add(i) *= factor;
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn axpy_slice_neon(dst: &mut [f32], src: &[f32], alpha: f32) {
    use std::arch::aarch64::*;
    let va = vdupq_n_f32(alpha);
    let n = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0;
    unsafe {
        while i + 16 <= n {
            vst1q_f32(
                dp.add(i),
                vaddq_f32(vld1q_f32(dp.add(i)), vmulq_f32(vld1q_f32(sp.add(i)), va)),
            );
            vst1q_f32(
                dp.add(i + 4),
                vaddq_f32(
                    vld1q_f32(dp.add(i + 4)),
                    vmulq_f32(vld1q_f32(sp.add(i + 4)), va),
                ),
            );
            vst1q_f32(
                dp.add(i + 8),
                vaddq_f32(
                    vld1q_f32(dp.add(i + 8)),
                    vmulq_f32(vld1q_f32(sp.add(i + 8)), va),
                ),
            );
            vst1q_f32(
                dp.add(i + 12),
                vaddq_f32(
                    vld1q_f32(dp.add(i + 12)),
                    vmulq_f32(vld1q_f32(sp.add(i + 12)), va),
                ),
            );
            i += 16;
        }
        while i + 4 <= n {
            vst1q_f32(
                dp.add(i),
                vaddq_f32(vld1q_f32(dp.add(i)), vmulq_f32(vld1q_f32(sp.add(i)), va)),
            );
            i += 4;
        }
        while i < n {
            *dp.add(i) += alpha * *sp.add(i);
            i += 1;
        }
    }
}

/// Process one `(batch, kv_head)` pair across all timesteps, updating `state`
/// in place and writing the corresponding query-head output rows. The step
/// order (decay → retrieval → delta/linear update → readout) matches ORT so the
/// Multi-token head update writing only to this head's disjoint slices inside
/// `output_ptr` and `trajectory_ptr`, enabling Rayon parallelism across heads
/// without creating overlapping `&mut [f32]` references. Also fuses decay +
/// retrieval and delta-update + single-head readout sweeps over `state` to
/// halve L1/L2 state traffic during prefill.
///
/// # Safety
/// Every concurrent caller must hold a unique `(batch_idx, h_kv)` pair within
/// `0..batch * state_heads`, `output_ptr` must be valid for `output_len` f32s,
/// and any `trajectory_ptr` must be valid for its reported length.
#[allow(clippy::too_many_arguments)]
unsafe fn process_head_raw(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: Option<&[f32]>,
    beta: Option<&[f32]>,
    output_ptr: *mut std::mem::MaybeUninit<f32>,
    output_len: usize,
    trajectory: Option<(*mut f32, usize)>,
    retrieved: &mut [f32],
    batch_idx: usize,
    h_kv: usize,
    h_k: usize,
    p: &HeadParams,
) {
    let d_k = p.d_k;
    let d_v = p.d_v;
    let single_readout = p.heads_per_group <= 1;
    let inv_q_head = if p.heads_per_group == 0 {
        h_kv / (p.state_heads / p.q_num_heads)
    } else {
        h_kv * p.heads_per_group
    };
    let single_out_head = if p.heads_per_group > 0 {
        inv_q_head
    } else {
        h_kv
    };

    for t in 0..p.seq {
        let row = batch_idx * p.seq + t;
        let kt = &k[row * (p.n_k_heads * d_k) + h_k * d_k..][..d_k];
        let vt = &v[row * (p.state_heads * d_v) + h_kv * d_v..][..d_v];

        // Pass 1: Fused decay + retrieval (single sweep over [d_k, d_v] state).
        if p.needs_delta {
            retrieved.fill(0.0);
        }
        if p.needs_decay {
            let decay = decay.expect("decay presence validated");
            if p.decay_per_key_dim {
                let gt = &decay[row * (p.state_heads * d_k) + h_kv * d_k..][..d_k];
                for i in 0..d_k {
                    let exp_g = gt[i].exp();
                    let s_row = &mut state[i * d_v..(i + 1) * d_v];
                    if p.needs_delta {
                        let ki = kt[i];
                        for (s, r) in s_row.iter_mut().zip(retrieved.iter_mut()) {
                            let ns = *s * exp_g;
                            *s = ns;
                            *r += ns * ki;
                        }
                    } else {
                        for s in s_row.iter_mut() {
                            *s *= exp_g;
                        }
                    }
                }
            } else {
                let exp_g = decay[row * p.state_heads + h_kv].exp();
                if p.needs_delta {
                    for i in 0..d_k {
                        let ki = kt[i];
                        let s_row = &mut state[i * d_v..(i + 1) * d_v];
                        for (s, r) in s_row.iter_mut().zip(retrieved.iter_mut()) {
                            let ns = *s * exp_g;
                            *s = ns;
                            *r += ns * ki;
                        }
                    }
                } else {
                    for s in state.iter_mut() {
                        *s *= exp_g;
                    }
                }
            }
        } else if p.needs_delta {
            for (i, &ki) in kt.iter().enumerate() {
                let s_row = &state[i * d_v..(i + 1) * d_v];
                for (r, &s) in retrieved.iter_mut().zip(s_row) {
                    *r += s * ki;
                }
            }
        }

        if p.needs_delta {
            let bt = if p.beta_per_head {
                beta.expect("beta presence validated")[row * p.state_heads + h_kv]
            } else {
                beta.expect("beta presence validated")[row]
            };
            for (r, &vv) in retrieved.iter_mut().zip(vt.iter()) {
                *r = bt * (vv - *r);
            }
        }

        // Pass 2: Fused update + readout when there is 1 query head per state head.
        let update_vec: &[f32] = if p.needs_delta { retrieved } else { vt };
        if single_readout {
            let qt = &q[row * (p.q_num_heads * d_k) + inv_q_head * d_k..][..d_k];
            let out_off = row * p.output_hidden + single_out_head * d_v;
            debug_assert!(out_off + d_v <= output_len);
            // SAFETY: unique (row, single_out_head) slice owned by this head task;
            // zero-initialize before forming `&mut [f32]`.
            let ot = unsafe {
                let ptr = output_ptr.add(out_off).cast::<f32>();
                std::ptr::write_bytes(ptr, 0, d_v);
                std::slice::from_raw_parts_mut(ptr, d_v)
            };
            for i in 0..d_k {
                let ki = kt[i];
                let qi = qt[i];
                let s_row = &mut state[i * d_v..(i + 1) * d_v];
                for ((s, &u), o) in s_row.iter_mut().zip(update_vec).zip(ot.iter_mut()) {
                    let ns = *s + ki * u;
                    *s = ns;
                    *o += qi * ns;
                }
            }
            for o in ot.iter_mut() {
                *o *= p.scale;
            }
            if let Some((t_ptr, t_len)) = trajectory {
                let offset = (row * p.state_heads + h_kv) * state.len();
                debug_assert!(offset + state.len() <= t_len);
                // SAFETY: unique (row, h_kv) trajectory slice owned by this head task.
                let dst = unsafe { std::slice::from_raw_parts_mut(t_ptr.add(offset), state.len()) };
                dst.copy_from_slice(state);
            }
        } else {
            for i in 0..d_k {
                let ki = kt[i];
                let s_row = &mut state[i * d_v..(i + 1) * d_v];
                for (s, &u) in s_row.iter_mut().zip(update_vec) {
                    *s += ki * u;
                }
            }
            if let Some((t_ptr, t_len)) = trajectory {
                let offset = (row * p.state_heads + h_kv) * state.len();
                debug_assert!(offset + state.len() <= t_len);
                let dst = unsafe { std::slice::from_raw_parts_mut(t_ptr.add(offset), state.len()) };
                dst.copy_from_slice(state);
            }
            for g in 0..p.heads_per_group {
                let h_q = h_kv * p.heads_per_group + g;
                let qt = &q[row * (p.q_num_heads * d_k) + h_q * d_k..][..d_k];
                let out_off = row * p.output_hidden + h_q * d_v;
                debug_assert!(out_off + d_v <= output_len);
                // SAFETY: unique (row, h_q) slice owned by this head task;
                // zero-initialize before forming `&mut [f32]`.
                let ot = unsafe {
                    let ptr = output_ptr.add(out_off).cast::<f32>();
                    std::ptr::write_bytes(ptr, 0, d_v);
                    std::slice::from_raw_parts_mut(ptr, d_v)
                };
                for (i, &qi) in qt.iter().enumerate() {
                    let s_row = &state[i * d_v..(i + 1) * d_v];
                    for (o, &s) in ot.iter_mut().zip(s_row) {
                        *o += qi * s;
                    }
                }
                for o in ot.iter_mut() {
                    *o *= p.scale;
                }
            }
        }
    }
}

/// arithmetic is bit-comparable.
#[allow(clippy::too_many_arguments)]
fn process_head(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: Option<&[f32]>,
    beta: Option<&[f32]>,
    output: &mut [std::mem::MaybeUninit<f32>],
    mut trajectory: Option<&mut [f32]>,
    retrieved: &mut [f32],
    batch_idx: usize,
    h_kv: usize,
    h_k: usize,
    p: &HeadParams,
) {
    let d_k = p.d_k;
    let d_v = p.d_v;
    debug_assert_eq!(retrieved.len(), d_v);

    for t in 0..p.seq {
        let row = batch_idx * p.seq + t;
        let kt = &k[row * (p.n_k_heads * d_k) + h_k * d_k..][..d_k];
        let vt = &v[row * (p.state_heads * d_v) + h_kv * d_v..][..d_v];

        // ---- Step 1: decay S *= exp(g_t) ----
        if p.needs_decay {
            let decay = decay.expect("decay presence validated");
            if p.decay_per_key_dim {
                let gt = &decay[row * (p.state_heads * d_k) + h_kv * d_k..][..d_k];
                for (i, &g) in gt.iter().enumerate() {
                    let exp_g = g.exp();
                    let s_row = &mut state[i * d_v..i * d_v + d_v];
                    for s in s_row.iter_mut() {
                        *s *= exp_g;
                    }
                }
            } else {
                let exp_g = decay[row * p.state_heads + h_kv].exp();
                for s in state.iter_mut() {
                    *s *= exp_g;
                }
            }
        }

        if p.needs_delta {
            // ---- Step 2: retrieval r = Sᵀ k_t (over d_k) ----
            retrieved.fill(0.0);
            for (i, &ki) in kt.iter().enumerate() {
                let s_row = &state[i * d_v..(i + 1) * d_v];
                for (r, &s) in retrieved.iter_mut().zip(s_row) {
                    *r += s * ki;
                }
            }
            // ---- Step 3: delta update  S += k_t ⊗ (beta·(v_t − r)) ----
            let bt = if p.beta_per_head {
                beta.expect("beta presence validated")[row * p.state_heads + h_kv]
            } else {
                beta.expect("beta presence validated")[row]
            };
            for (r, &vv) in retrieved.iter_mut().zip(vt.iter()) {
                *r = bt * (vv - *r);
            }
            for i in 0..d_k {
                let ki = kt[i];
                let s_row = &mut state[i * d_v..i * d_v + d_v];
                for (s, &d) in s_row.iter_mut().zip(retrieved.iter()) {
                    *s += ki * d;
                }
            }
        } else {
            // ---- linear / gated: S += k_t ⊗ v_t ----
            for i in 0..d_k {
                let ki = kt[i];
                let s_row = &mut state[i * d_v..i * d_v + d_v];
                for (s, &vv) in s_row.iter_mut().zip(vt.iter()) {
                    *s += ki * vv;
                }
            }
        }

        if let Some(states) = trajectory.as_deref_mut() {
            let offset = (row * p.state_heads + h_kv) * state.len();
            states[offset..offset + state.len()].copy_from_slice(state);
        }

        // ---- Step 4: readout o_t = scale · q_tᵀ S (updated S) ----
        if p.heads_per_group > 0 {
            for g in 0..p.heads_per_group {
                let h_q = h_kv * p.heads_per_group + g;
                readout(q, output, state, row, h_q, h_kv, p);
            }
        } else {
            // Inverse GQA: this kv head's query head, output slot is h_kv.
            let h_q = h_kv / (p.state_heads / p.q_num_heads);
            readout(q, output, state, row, h_q, h_kv, p);
        }
    }
}

/// One query-head readout `o[j] = scale · Σ_i q[i]·S[i, j]`. `out_head` is the
/// output head slot: the query head for standard GQA, the kv head for inverse.
#[inline]
fn readout(
    q: &[f32],
    output: &mut [std::mem::MaybeUninit<f32>],
    state: &[f32],
    row: usize,
    h_q: usize,
    h_kv: usize,
    p: &HeadParams,
) {
    let d_k = p.d_k;
    let d_v = p.d_v;
    let out_head = if p.heads_per_group > 0 { h_q } else { h_kv };
    let qt = &q[row * (p.q_num_heads * d_k) + h_q * d_k..][..d_k];
    let ot_uninit = &mut output[row * p.output_hidden + out_head * d_v..][..d_v];
    // SAFETY: zero-initialize all `d_v` elements before converting to `&mut [f32]`.
    let ot = unsafe {
        let ptr = ot_uninit.as_mut_ptr().cast::<f32>();
        std::ptr::write_bytes(ptr, 0, d_v);
        std::slice::from_raw_parts_mut(ptr, d_v)
    };
    for (i, &qi) in qt.iter().enumerate() {
        let s_row = &state[i * d_v..(i + 1) * d_v];
        for (o, &s) in ot.iter_mut().zip(s_row) {
            *o += qi * s;
        }
    }
    for o in ot {
        *o *= p.scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ir::{Attribute, Node, NodeId};

    fn kernel(h: i64, scale: f32) -> Box<dyn Kernel> {
        let mut node = Node::new(NodeId(0), "LinearAttention", vec![], vec![]);
        node.set_domain("com.microsoft");
        node.attributes
            .insert("q_num_heads".to_string(), Attribute::Int(h));
        node.attributes
            .insert("kv_num_heads".to_string(), Attribute::Int(h));
        node.attributes.insert(
            "update_rule".to_string(),
            Attribute::String(b"gated_delta".to_vec()),
        );
        node.attributes
            .insert("scale".to_string(), Attribute::Float(scale));
        LinearAttentionFactory.create(&node, &[]).unwrap()
    }

    fn assert_close(got: &[f32], want: &[f32], tag: &str) {
        assert_eq!(got.len(), want.len(), "{tag} length");
        for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
            let diff = (a - b).abs();
            let rel = diff / b.abs().max(1e-6);
            assert!(
                diff <= 1e-4 || rel <= 1e-3,
                "{tag}[{i}]: got {a}, want {b} (abs {diff}, rel {rel})"
            );
        }
    }

    /// Independent hand-computed single-step, single-head gated-delta reference.
    #[test]
    fn hand_computed_single_step_recurrence() {
        // d_k = d_v = 2, one head, one timestep. state = [[1,0],[0,1]].
        let q = Owned::f32(&[1, 1, 2], &[1.0, 2.0]);
        let k = Owned::f32(&[1, 1, 2], &[0.5, -0.5]);
        let v = Owned::f32(&[1, 1, 2], &[3.0, 4.0]);
        let st = Owned::f32(&[1, 1, 2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let g_log = Owned::f32(&[1, 1, 1], &[-0.5]); // decay = exp(-0.5)
        let beta = Owned::f32(&[1, 1, 1], &[0.25]);
        let mut out = Owned::zeros_f32(&[1, 1, 2]);
        let mut present = Owned::zeros_f32(&[1, 1, 2, 2]);
        let ins = [
            q.view(),
            k.view(),
            v.view(),
            st.view(),
            g_log.view(),
            beta.view(),
        ];
        let mut outs = [out.view_mut(), present.view_mut()];
        kernel(1, 1.0).execute(&ins, &mut outs).unwrap();

        // Reference computed by hand:
        let decay = (-0.5f32).exp();
        // S after decay: [[decay,0],[0,decay]]
        let mut s = [[decay, 0.0f32], [0.0, decay]];
        let kk = [0.5f32, -0.5];
        let vv = [3.0f32, 4.0];
        // retrieval r[j] = sum_i S[i][j]*k[i]
        let r = [
            s[0][0] * kk[0] + s[1][0] * kk[1],
            s[0][1] * kk[0] + s[1][1] * kk[1],
        ];
        let bt = 0.25f32;
        let d = [bt * (vv[0] - r[0]), bt * (vv[1] - r[1])];
        for i in 0..2 {
            for j in 0..2 {
                s[i][j] += kk[i] * d[j];
            }
        }
        let qq = [1.0f32, 2.0];
        let o_ref = [
            qq[0] * s[0][0] + qq[1] * s[1][0],
            qq[0] * s[0][1] + qq[1] * s[1][1],
        ];
        let present_ref = [s[0][0], s[0][1], s[1][0], s[1][1]];
        assert_close(&out.to_f32(), &o_ref, "hand out");
        assert_close(&present.to_f32(), &present_ref, "hand present");
    }

    #[test]
    fn scale_zero_resolves_to_inv_sqrt_dk() {
        // scale attribute 0.0 -> 1/sqrt(d_k). Verify by comparing to explicit.
        let mut node = Node::new(NodeId(0), "LinearAttention", vec![], vec![]);
        node.set_domain("com.microsoft");
        node.attributes
            .insert("q_num_heads".to_string(), Attribute::Int(1));
        node.attributes
            .insert("kv_num_heads".to_string(), Attribute::Int(1));
        node.attributes.insert(
            "update_rule".to_string(),
            Attribute::String(b"gated_delta".to_vec()),
        );
        node.attributes
            .insert("scale".to_string(), Attribute::Float(0.0));
        let k0 = LinearAttentionFactory.create(&node, &[]).unwrap();

        let q = Owned::f32(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let k = Owned::f32(&[1, 1, 4], &[0.1, 0.2, 0.3, 0.4]);
        let v = Owned::f32(&[1, 1, 2], &[1.0, -1.0]);
        let st = Owned::f32(&[1, 1, 4, 2], &[0.0; 8]);
        let gd = Owned::f32(&[1, 1, 1], &[-0.1]);
        let bd = Owned::f32(&[1, 1, 1], &[0.5]);
        let mut o0 = Owned::zeros_f32(&[1, 1, 2]);
        let mut p0 = Owned::zeros_f32(&[1, 1, 4, 2]);
        let ins = [
            q.view(),
            k.view(),
            v.view(),
            st.view(),
            gd.view(),
            bd.view(),
        ];
        let mut outs = [o0.view_mut(), p0.view_mut()];
        k0.execute(&ins, &mut outs).unwrap();

        // Same with explicit scale = 1/sqrt(4) = 0.5.
        let mut oe = Owned::zeros_f32(&[1, 1, 2]);
        let mut pe = Owned::zeros_f32(&[1, 1, 4, 2]);
        let ins2 = [
            q.view(),
            k.view(),
            v.view(),
            st.view(),
            gd.view(),
            bd.view(),
        ];
        let mut outs2 = [oe.view_mut(), pe.view_mut()];
        kernel(1, 0.5).execute(&ins2, &mut outs2).unwrap();
        assert_close(&o0.to_f32(), &oe.to_f32(), "scale0 vs explicit");
    }

    #[test]
    fn rejects_missing_beta_for_gated_delta() {
        let k = kernel(1, 1.0);
        let q = Owned::f32(&[1, 1, 2], &[1.0, 2.0]);
        let kk = Owned::f32(&[1, 1, 2], &[0.5, -0.5]);
        let v = Owned::f32(&[1, 1, 2], &[3.0, 4.0]);
        let st = Owned::f32(&[1, 1, 2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let gd = Owned::f32(&[1, 1, 1], &[-0.5]);
        let mut out = Owned::zeros_f32(&[1, 1, 2]);
        let mut present = Owned::zeros_f32(&[1, 1, 2, 2]);
        // Only 5 inputs -> beta missing.
        let ins = [q.view(), kk.view(), v.view(), st.view(), gd.view()];
        let mut outs = [out.view_mut(), present.view_mut()];
        assert!(k.execute(&ins, &mut outs).is_err());
    }

    #[test]
    fn zero_tokens_preserve_state_with_empty_byte_backed_outputs() {
        use onnx_runtime_ep_api::DevicePtrMut;
        use onnx_runtime_ir::{DataType, DeviceId, compute_contiguous_strides};

        let shape = [1, 0, 2];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        let states_shape = [1, 0, 1, 2, 2];
        let states_strides = compute_contiguous_strides(&states_shape)
            .expect("fixture shape has representable contiguous strides");
        let empty = Owned::f32(&shape, &[]);
        let past = [1.0, -2.0, 3.0, -4.0];
        let past_state = Owned::f32(&[1, 1, 2, 2], &past);
        let inputs = [empty.view(), empty.view(), empty.view(), past_state.view()];

        for opset in [27, 29] {
            let mut node = Node::new(NodeId(0), "LinearAttention", vec![], vec![]);
            node.version = Some(opset);
            node.attributes
                .insert("q_num_heads".into(), Attribute::Int(1));
            node.attributes
                .insert("kv_num_heads".into(), Attribute::Int(1));
            node.attributes
                .insert("update_rule".into(), Attribute::String(b"linear".to_vec()));

            let mut output = Vec::<u8>::new();
            let mut states = Vec::<u8>::new();
            let mut present_state = Owned::zeros_f32(&[1, 1, 2, 2]);
            let mut outputs = vec![
                TensorMut::new(
                    DevicePtrMut(output.as_mut_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                ),
                present_state.view_mut(),
            ];
            if opset == 29 {
                outputs.push(TensorMut::new(
                    DevicePtrMut(states.as_mut_ptr().cast()),
                    DataType::Float32,
                    &states_shape,
                    &states_strides,
                    DeviceId::cpu(),
                ));
            }
            LinearAttentionFactory
                .create(&node, &[])
                .unwrap()
                .execute(&inputs, &mut outputs)
                .unwrap();
            assert_eq!(outputs[0].numel(), 0);
            if opset == 29 {
                assert_eq!(outputs[2].numel(), 0);
            }
            assert_eq!(present_state.to_f32(), past);
        }
    }

    #[test]
    fn omitted_state_matches_explicit_zero_state_with_infinite_exp_decay() {
        // Multi-head single-step (seq=1, kv_num_heads=2) enters the parallel single-step
        // path; log-decay 100.0 exponentiates to +Inf, so `0.0 * +Inf = NaN` must match
        // an explicit all-zero past_state tensor.
        let mut node = Node::new(NodeId(0), "LinearAttention", vec![], vec![]);
        node.version = Some(29);
        node.attributes
            .insert("q_num_heads".into(), Attribute::Int(2));
        node.attributes
            .insert("kv_num_heads".into(), Attribute::Int(2));
        node.attributes.insert(
            "update_rule".into(),
            Attribute::String(b"gated_delta".to_vec()),
        );
        let k_op = LinearAttentionFactory.create(&node, &[]).unwrap();

        let q = Owned::f32(&[1, 1, 4], &[0.5, -0.25, 0.25, 0.5]);
        let kk = Owned::f32(&[1, 1, 4], &[0.25, 0.5, -0.5, 0.25]);
        let v = Owned::f32(&[1, 1, 4], &[1.0, -1.0, 0.5, 2.0]);
        let zero_st = Owned::zeros_f32(&[1, 2, 2, 2]);
        let gd = Owned::f32(&[1, 1, 2], &[100.0, -0.5]); // head 0 exp(100) == +Inf
        let bd = Owned::f32(&[1, 1, 2], &[0.5, 0.75]);

        let mut out_omitted = Owned::zeros_f32(&[1, 1, 4]);
        let mut st_omitted = Owned::zeros_f32(&[1, 2, 2, 2]);
        k_op.execute(
            &[
                q.view(),
                kk.view(),
                v.view(),
                TensorView::absent(onnx_runtime_ir::DataType::Float32),
                gd.view(),
                bd.view(),
            ],
            &mut [out_omitted.view_mut(), st_omitted.view_mut()],
        )
        .unwrap();

        let mut out_zero = Owned::zeros_f32(&[1, 1, 4]);
        let mut st_zero = Owned::zeros_f32(&[1, 2, 2, 2]);
        k_op.execute(
            &[
                q.view(),
                kk.view(),
                v.view(),
                zero_st.view(),
                gd.view(),
                bd.view(),
            ],
            &mut [out_zero.view_mut(), st_zero.view_mut()],
        )
        .unwrap();

        for (i, (&got, &want)) in out_omitted
            .to_f32()
            .iter()
            .zip(out_zero.to_f32().iter())
            .enumerate()
        {
            assert!(
                (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
                "out[{i}]: omitted={got:?}, zero={want:?}"
            );
        }
        assert!(out_omitted.to_f32()[0].is_nan());
        for (i, (&got, &want)) in st_omitted
            .to_f32()
            .iter()
            .zip(st_zero.to_f32().iter())
            .enumerate()
        {
            assert!(
                (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
                "state[{i}]: omitted={got:?}, zero={want:?}"
            );
        }
    }

    /// Persistent DeviceIoBindings may alias an input buffer onto an output
    /// buffer. The direct-write decode path must stay correct when the primary
    /// output aliases `v` or when `present_state` aliases `past_state` (the
    /// latter would otherwise be copy-`nonoverlapping` UB). Both aliased runs
    /// must reproduce the disjoint-binding result (the owned-buffer fallback
    /// fires on the detected overlap).
    #[test]
    fn aliased_bindings_match_disjoint_result() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::{DataType, DeviceId, compute_contiguous_strides};

        // d_k = d_v = 2, one head, one decode step, non-zero incoming state.
        let q_vals = [1.0f32, 2.0];
        let k_vals = [0.5f32, -0.5];
        let v_vals = [3.0f32, 4.0];
        let st_vals = [1.0f32, 0.0, 0.0, 1.0];
        let g_vals = [-0.5f32];
        let beta_vals = [0.25f32];

        let owned_q = || Owned::f32(&[1, 1, 2], &q_vals);
        let owned_k = || Owned::f32(&[1, 1, 2], &k_vals);
        let owned_v = || Owned::f32(&[1, 1, 2], &v_vals);
        let owned_st = || Owned::f32(&[1, 1, 2, 2], &st_vals);
        let owned_g = || Owned::f32(&[1, 1, 1], &g_vals);
        let owned_beta = || Owned::f32(&[1, 1, 1], &beta_vals);

        // Disjoint reference.
        let (o_ref, present_ref) = {
            let (q, kk, v, st, gd, bd) = (
                owned_q(),
                owned_k(),
                owned_v(),
                owned_st(),
                owned_g(),
                owned_beta(),
            );
            let mut out = Owned::zeros_f32(&[1, 1, 2]);
            let mut present = Owned::zeros_f32(&[1, 1, 2, 2]);
            kernel(1, 1.0)
                .execute(
                    &[
                        q.view(),
                        kk.view(),
                        v.view(),
                        st.view(),
                        gd.view(),
                        bd.view(),
                    ],
                    &mut [out.view_mut(), present.view_mut()],
                )
                .unwrap();
            (out.to_f32(), present.to_f32())
        };

        let f32c = DataType::Float32;
        let cpu = DeviceId::cpu();

        // Alias 1: present_state output shares past_state input's buffer.
        {
            let mut shared_state = st_vals.to_vec();
            let state_ptr = shared_state.as_ptr() as *const std::ffi::c_void;
            let present_ptr = shared_state.as_mut_ptr() as *mut std::ffi::c_void;
            let sshape = [1usize, 1, 2, 2];
            let sstrides = compute_contiguous_strides(&sshape)
                .expect("fixture shape has representable contiguous strides");
            let (q, kk, v, gd, bd) = (owned_q(), owned_k(), owned_v(), owned_g(), owned_beta());
            let mut out = Owned::zeros_f32(&[1, 1, 2]);
            let state_view = TensorView::new(DevicePtr(state_ptr), f32c, &sshape, &sstrides, cpu);
            let present_mut =
                TensorMut::new(DevicePtrMut(present_ptr), f32c, &sshape, &sstrides, cpu);
            kernel(1, 1.0)
                .execute(
                    &[
                        q.view(),
                        kk.view(),
                        v.view(),
                        state_view,
                        gd.view(),
                        bd.view(),
                    ],
                    &mut [out.view_mut(), present_mut],
                )
                .unwrap();
            assert_close(&out.to_f32(), &o_ref, "present-aliases-state out");
            assert_close(&shared_state, &present_ref, "present-aliases-state present");
        }

        // Alias 2: primary output shares v input's buffer (same [1,1,2] shape).
        {
            let mut shared_v = v_vals.to_vec();
            let v_ptr = shared_v.as_ptr() as *const std::ffi::c_void;
            let out_ptr = shared_v.as_mut_ptr() as *mut std::ffi::c_void;
            let vshape = [1usize, 1, 2];
            let vstrides = compute_contiguous_strides(&vshape)
                .expect("fixture shape has representable contiguous strides");
            let (q, kk, st, gd, bd) = (owned_q(), owned_k(), owned_st(), owned_g(), owned_beta());
            let mut present = Owned::zeros_f32(&[1, 1, 2, 2]);
            let v_view = TensorView::new(DevicePtr(v_ptr), f32c, &vshape, &vstrides, cpu);
            let out_mut = TensorMut::new(DevicePtrMut(out_ptr), f32c, &vshape, &vstrides, cpu);
            kernel(1, 1.0)
                .execute(
                    &[q.view(), kk.view(), v_view, st.view(), gd.view(), bd.view()],
                    &mut [out_mut, present.view_mut()],
                )
                .unwrap();
            assert_close(&shared_v, &o_ref, "out-aliases-v out");
            assert_close(&present.to_f32(), &present_ref, "out-aliases-v present");
        }
    }

    #[test]
    fn linear_attention_accepts_uninitialized_output_and_present_state_buffers() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::{DeviceId, compute_contiguous_strides};
        use std::mem::MaybeUninit;

        let q_vals = [0.5f32, -0.25, 1.0, 0.75];
        let k_vals = [0.25f32, 0.5, -0.5, 0.25];
        let v_vals = [1.0f32, -1.5, 0.5, 2.0];
        let st_vals = [0.2f32, 0.3, -0.1, 0.4];
        let g_vals = [-0.25f32, -0.5];
        let b_vals = [0.5f32, 0.75];

        let qshape = [1usize, 2, 2];
        let sshape = [1usize, 1, 2, 2];
        let gshape = [1usize, 2, 1];
        let qst = compute_contiguous_strides(&qshape).unwrap();
        let sst = compute_contiguous_strides(&sshape).unwrap();
        let gst = compute_contiguous_strides(&gshape).unwrap();

        let qv = TensorView::new(
            DevicePtr(q_vals.as_ptr().cast()),
            DataType::Float32,
            &qshape,
            &qst,
            DeviceId::cpu(),
        );
        let kv = TensorView::new(
            DevicePtr(k_vals.as_ptr().cast()),
            DataType::Float32,
            &qshape,
            &qst,
            DeviceId::cpu(),
        );
        let vv = TensorView::new(
            DevicePtr(v_vals.as_ptr().cast()),
            DataType::Float32,
            &qshape,
            &qst,
            DeviceId::cpu(),
        );
        let sv = TensorView::new(
            DevicePtr(st_vals.as_ptr().cast()),
            DataType::Float32,
            &sshape,
            &sst,
            DeviceId::cpu(),
        );
        let gv = TensorView::new(
            DevicePtr(g_vals.as_ptr().cast()),
            DataType::Float32,
            &gshape,
            &gst,
            DeviceId::cpu(),
        );
        let bv = TensorView::new(
            DevicePtr(b_vals.as_ptr().cast()),
            DataType::Float32,
            &gshape,
            &gst,
            DeviceId::cpu(),
        );

        for with_past in [false, true] {
            let mut y_uninit = vec![MaybeUninit::<f32>::uninit(); 4];
            let mut p_uninit = vec![MaybeUninit::<f32>::uninit(); 4];
            let y_out = TensorMut::new(
                DevicePtrMut(y_uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &qshape,
                &qst,
                DeviceId::cpu(),
            );
            let p_out = TensorMut::new(
                DevicePtrMut(p_uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &sshape,
                &sst,
                DeviceId::cpu(),
            );
            let past = if with_past {
                sv
            } else {
                TensorView::absent(DataType::Float32)
            };
            kernel(1, 1.0)
                .execute(&[qv, kv, vv, past, gv, bv], &mut [y_out, p_out])
                .unwrap();
            let y_got: Vec<f32> = y_uninit
                .into_iter()
                .map(|s| unsafe { s.assume_init() })
                .collect();
            let p_got: Vec<f32> = p_uninit
                .into_iter()
                .map(|s| unsafe { s.assume_init() })
                .collect();
            assert!(y_got.iter().all(|v| v.is_finite()));
            assert!(p_got.iter().all(|v| v.is_finite()));
        }
    }
}
