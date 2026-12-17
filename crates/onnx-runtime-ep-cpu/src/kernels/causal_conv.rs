//! `com.microsoft::CausalConvWithState` — causal depthwise 1-D convolution with
//! a rolling state cache (Mamba / linear-attention "short conv").
//!
//! Faithful CPU port of ONNX Runtime's contrib kernel
//! (`contrib_ops/cpu/bert/causal_conv_with_state.cc`), verified to fp32 epsilon
//! against ORT 1.26 (see `tests/qwen35_ort_parity.rs`). The op keeps the trailing
//! `(K-1) * dilation` raw input frames from the previous step so that decode
//! (`seq == 1`) stays causal across autoregressive steps.
//!
//! ## Contract (`ndim = 1`)
//!
//! * `x` — `[B, C, L]` activations (channels-first).
//! * `weight` — `[C, 1, K]` depthwise filter (one filter per channel,
//!   `group == C`).
//! * `bias` — optional `[C]`.
//! * `past_state` — optional `[B, C, H]`; treated as zeros when absent.
//!
//! Outputs:
//!
//! * `y` — `[B, C, L]`.
//! * `present_state` — `[B, C, H]`.
//!
//! Let `H = (K-1) * dilation` and `seq = concat(past_state[b,c,:], x[b,c,:])`.
//!
//! ```text
//! y[b, c, t] = activation( bias[c] + Σ_{j=0..K-1} weight[c, 0, j] · seq[t + j*dilation] )
//! present_state[b, c, :] = seq[L:L+H]
//! ```
//!
//! `activation` is one of `none` (passthrough), `silu` or `swish` (both apply
//! `x·sigmoid(x)`; the op has no learnable Swish β, so they are identical). The
//! SiLU pass reuses the shared native [`silu_f32_slice`] and writes its result
//! directly to an eligible output buffer.
//!
//! Compute is in `f32` (ORT's CPU kernel is `float`-only); `f16`/`bf16`
//! activations are widened to `f32` and the results narrowed back so the kernel
//! stays dtype-parameterized (RULES.md §2) without changing the arithmetic.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::causal_conv_with_state::Dilation;
use onnx_runtime_ir::{DataType, Node};

use super::check_arity;
use crate::dtype::{
    output_direct_write_eligible, slice_byte_range, to_dense_f32_widen, write_dense_f32_narrow,
};
use crate::kernels::activations::silu_f32_slice;

/// Post-convolution activation. `Swish` with the op's implicit `β = 1` is
/// identical to `Silu`, so both map to the same SiLU pass.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ConvActivation {
    None,
    Silu,
}

pub struct CausalConvWithStateKernel {
    activation: ConvActivation,
    standard: bool,
    dilation: Dilation,
}

pub struct CausalConvWithStateFactory;

impl KernelFactory for CausalConvWithStateFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        _input_shapes: &[onnx_runtime_ir::Shape],
        _input_dtypes: &[DataType],
    ) -> Option<String> {
        Dilation::parse(node, node.local_opset().unwrap_or(opset))
            .err()
            .map(|detail| format!("CausalConvWithState: {detail}"))
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let ndim = node.attr("ndim").and_then(|a| a.as_int()).unwrap_or(1);
        if ndim != 1 {
            return Err(EpError::KernelFailed(format!(
                "CausalConvWithState: only ndim=1 (channels-first [B, C, L]) is supported by the \
                 CPU kernel, got ndim={ndim}"
            )));
        }
        let activation = match node.attr("activation").and_then(|a| a.as_str()) {
            None | Some("none") => ConvActivation::None,
            Some("silu") | Some("swish") => ConvActivation::Silu,
            Some(other) => {
                return Err(EpError::KernelFailed(format!(
                    "CausalConvWithState: activation must be one of none, silu, swish; got {other:?}"
                )));
            }
        };
        Ok(Box::new(CausalConvWithStateKernel {
            activation,
            standard: node.is_default_domain(),
            dilation: Dilation::parse(node, node.local_opset().unwrap_or(1)).map_err(|detail| {
                EpError::KernelFailed(format!("CausalConvWithState: {detail}"))
            })?,
        }))
    }
}

#[inline]
fn convolve_row<const DILATED: bool>(
    out: &mut [std::mem::MaybeUninit<f32>],
    x: &[f32],
    weights: &[f32],
    state: Option<&[f32]>,
    bias: f32,
    pad: usize,
    dilation: usize,
) {
    for (t, out_t) in out.iter_mut().enumerate() {
        let mut acc = bias;
        for (k, &w) in weights.iter().enumerate() {
            let pos = t + if DILATED { k * dilation } else { k };
            let val = if pos < pad {
                state.map_or(0.0, |s| s[pos])
            } else {
                x[pos - pad]
            };
            acc += w * val;
        }
        out_t.write(acc);
    }
}

impl Kernel for CausalConvWithStateKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        // x, weight required; bias and past_state optional.
        check_arity("CausalConvWithState", inputs, outputs, 2, 4, 1)?;

        let x_shape = inputs[0].shape;
        if x_shape.len() != 3 {
            return Err(EpError::KernelFailed(format!(
                "CausalConvWithState: input must be rank 3 [B, C, L] for ndim=1, got shape {x_shape:?}"
            )));
        }
        let (batch, channels, length) = (x_shape[0], x_shape[1], x_shape[2]);

        let w_shape = inputs[1].shape;
        if w_shape.len() != 3 || w_shape[0] != channels || w_shape[1] != 1 {
            return Err(EpError::KernelFailed(format!(
                "CausalConvWithState: weight must be depthwise [C, 1, K] with C={channels}, got \
                 shape {w_shape:?}"
            )));
        }
        let kernel_size = w_shape[2];
        let pad = self
            .dilation
            .history_usize(kernel_size)
            .map_err(|detail| EpError::KernelFailed(format!("CausalConvWithState: {detail}")))?;
        if length.checked_add(pad).is_none() {
            return Err(EpError::KernelFailed(format!(
                "CausalConvWithState: input length {length} plus history {pad} exceeds host index size; reduce chunk length or dilation"
            )));
        }
        let dilation = if kernel_size == 1 {
            1
        } else {
            // A nonzero history already fits usize and is >= dilation.
            self.dilation.value() as usize
        };

        // Optional inputs arrive positionally: an omitted one is a null-backed
        // placeholder in its own slot, not a shortened list. Testing arity
        // alone would read the placeholder for an omitted `bias` as the bias
        // whenever `past_state` follows it — which is exactly the standard
        // opset-27 decode form `(input, weight, "", past_state)`.
        let has_bias = inputs.len() >= 3 && !inputs[2].is_absent();
        let has_state = inputs.len() >= 4 && !inputs[3].is_absent();
        if self.standard {
            for (slot, name, present) in [
                (1, "weight", true),
                (2, "bias", has_bias),
                (3, "past_state", has_state),
            ] {
                if present && inputs[slot].dtype != inputs[0].dtype {
                    return Err(EpError::KernelFailed(format!(
                        "CausalConvWithState: {name} dtype {:?} must match input dtype {:?}; cast all inputs to the same float type",
                        inputs[slot].dtype, inputs[0].dtype
                    )));
                }
            }
        }
        let present_shape = [batch, channels, pad];
        for (name, output, shape) in [
            ("output", outputs.first(), x_shape),
            ("present_state", outputs.get(1), present_shape.as_slice()),
        ] {
            if let Some(output) = output
                && (output.shape != shape || (self.standard && output.dtype != inputs[0].dtype))
            {
                return Err(EpError::KernelFailed(format!(
                    "CausalConvWithState: {name} must match shape {shape:?} and, for ai.onnx, input dtype {:?}; got shape {:?}, dtype {:?}",
                    inputs[0].dtype, output.shape, output.dtype
                )));
            }
        }

        let x = to_dense_f32_widen("CausalConvWithState", &inputs[0])?;
        let weight = to_dense_f32_widen("CausalConvWithState", &inputs[1])?;
        let bias = if has_bias {
            if inputs[2].shape != [channels] {
                return Err(EpError::KernelFailed(format!(
                    "CausalConvWithState: bias must be [C={channels}], got {:?}",
                    inputs[2].shape
                )));
            }
            Some(to_dense_f32_widen("CausalConvWithState", &inputs[2])?)
        } else {
            None
        };
        let state = if has_state {
            let s_shape = inputs[3].shape;
            if s_shape != present_shape {
                return Err(EpError::KernelFailed(format!(
                    "CausalConvWithState: past_state must be [B={batch}, C={channels}, history={pad}], \
                     got shape {s_shape:?}"
                )));
            }
            Some(to_dense_f32_widen("CausalConvWithState", &inputs[3])?)
        } else {
            None
        };

        let (primary_output, present_outputs) = outputs.split_at_mut(1);
        let out_len = x.len();

        // In-place-aliasing guard: `y`/`present_state` are written directly into
        // their executor buffers, but a persistent DeviceIoBinding may bind an
        // input (`x`/`past_state`) onto one of them. The `y` and `present_state`
        // loops read `x`/`state` after (and interleaved with) their own writes,
        // so a direct write into an aliased input would corrupt data still being
        // read. Take the fast direct path only when the output byte range is
        // disjoint from every widened input we read; otherwise compute into an
        // owned buffer and copy out at the end. `weight`/`bias` are read too and
        // included defensively; a `Cow::Owned` widen never overlaps.
        let read_ranges = [Some(&*x), Some(&*weight), bias.as_deref(), state.as_deref()]
            .map(|input| input.map_or(0..0, slice_byte_range));

        let direct_out =
            out_len != 0 && output_direct_write_eligible(&primary_output[0], out_len, &read_ranges);
        let primary_out_range = if direct_out {
            let start = primary_output[0].data_ptr_mut::<f32>() as usize;
            start..start + out_len * size_of::<f32>()
        } else {
            0..0
        };
        let direct_output = if direct_out {
            // SAFETY: `output_direct_write_eligible` proved the buffer is a
            // host-accessible, aligned, contiguous Float32 tensor of exactly
            // `out_len` elements whose byte range does not alias any input we
            // read. Using `&mut [MaybeUninit<f32>]` stays sound on
            // uninitialized `HostAllocator` outputs.
            Some(unsafe {
                std::slice::from_raw_parts_mut(
                    primary_output[0].data_ptr_mut::<std::mem::MaybeUninit<f32>>(),
                    out_len,
                )
            })
        } else {
            None
        };
        let activate = self.activation == ConvActivation::Silu && out_len != 0;
        let mut owned_out: Vec<f32>;
        let (out, mut activation_destination): (
            &mut [std::mem::MaybeUninit<f32>],
            Option<&mut [std::mem::MaybeUninit<f32>]>,
        ) = match direct_output {
            Some(output) if !activate => (output, None),
            output => {
                // SiLU takes disjoint slices. Keep the preactivation in
                // scratch so SiLU can write the final result without a copy.
                owned_out = vec![0.0f32; out_len];
                // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`,
                // and every slot of `out` is overwritten with initialized `f32`.
                let slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        owned_out.as_mut_ptr().cast::<std::mem::MaybeUninit<f32>>(),
                        out_len,
                    )
                };
                (slice, output)
            }
        };

        let present_len = if !present_outputs.is_empty() && pad != 0 {
            batch
                .checked_mul(channels)
                .and_then(|rows| rows.checked_mul(pad))
                .ok_or_else(|| EpError::KernelFailed(format!(
                    "CausalConvWithState: present_state size [B={batch}, C={channels}, history={pad}] exceeds host index size; reduce batch, channels, or dilation"
                )))?
        } else {
            0
        };
        // Also guard against `outputs[1]` overlapping `outputs[0]` when
        // `direct_out` is active so we never create two simultaneous aliasing
        // `&mut` slices over the same bytes.
        let present_ranges = [
            read_ranges[0].clone(),
            read_ranges[1].clone(),
            read_ranges[2].clone(),
            read_ranges[3].clone(),
            primary_out_range,
        ];
        let direct_present = present_len != 0
            && present_outputs.first_mut().is_some_and(|present| {
                output_direct_write_eligible(present, present_len, &present_ranges)
            });
        let mut owned_present: Vec<f32> = Vec::new();
        let mut present: Option<&mut [std::mem::MaybeUninit<f32>]> =
            if let Some(output) = present_outputs.first_mut() {
                if direct_present {
                    // SAFETY: `output_direct_write_eligible` proved this buffer is a
                    // host-accessible, aligned, contiguous Float32 tensor of
                    // `present_len` elements disjoint from every input and from
                    // `primary_output[0]`.
                    Some(unsafe {
                        std::slice::from_raw_parts_mut(
                            output.data_ptr_mut::<std::mem::MaybeUninit<f32>>(),
                            present_len,
                        )
                    })
                } else {
                    owned_present = vec![0.0f32; present_len];
                    // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`.
                    Some(unsafe {
                        std::slice::from_raw_parts_mut(
                            owned_present
                                .as_mut_ptr()
                                .cast::<std::mem::MaybeUninit<f32>>(),
                            present_len,
                        )
                    })
                }
            } else {
                None
            };

        // Fast parallel decode path for single-step depthwise conv (`B=1, L=1,
        // dilation=1`): fuses conv + state shift + optional SiLU per chunk across
        // the shared `task_runtime` pool (avoiding cross-pool thread contention).
        if batch == 1
            && length == 1
            && dilation == 1
            && channels >= 256
            && (!self.standard || inputs[0].dtype == DataType::Float32)
            && !crate::kernels::decoded_projection::in_explicit_rayon_pool()
            && crate::task_runtime::can_parallelize()
            && crate::task_runtime::caller_has_standard_fp_mode()
        {
            // This path applies SiLU itself, so bypass the generic activation scratch.
            let out = activation_destination.unwrap_or(out);
            let present_base = present
                .as_deref_mut()
                .map(|p| crate::strided::SyncMutPtr(p.as_mut_ptr()));
            let x_ref: &[f32] = &x;
            let w_ref: &[f32] = &weight;
            let b_ref = bias.as_deref();
            let s_ref = state.as_deref();
            let apply_silu = self.activation == ConvActivation::Silu;
            crate::task_runtime::chunk_runs_mut(out, 1, 256, |start, out_chunk| {
                let mut stack_pre = [0.0f32; 256];
                let mut stack_post = [0.0f32; 256];
                let mut offset = 0usize;
                while offset < out_chunk.len() {
                    let take = (out_chunk.len() - offset).min(stack_pre.len());
                    for (i, dst_slot) in stack_pre[..take].iter_mut().enumerate() {
                        let c = start + offset + i;
                        let w_row = &w_ref[c * kernel_size..c * kernel_size + kernel_size];
                        let bias_c = b_ref.map_or(0.0, |bv| bv[c]);
                        let xc = x_ref[c];
                        let mut acc = bias_c;
                        if let Some(sv) = s_ref {
                            let s_row = &sv[c * pad..c * pad + pad];
                            for (&wk, &sk) in w_row[..pad].iter().zip(s_row) {
                                acc += wk * sk;
                            }
                            if let Some(pb) = present_base {
                                // SAFETY: disjoint `[c * pad .. (c + 1) * pad]` slice.
                                let p_row = unsafe {
                                    std::slice::from_raw_parts_mut(pb.as_ptr().add(c * pad), pad)
                                };
                                if pad > 1 {
                                    for (slot, &val) in
                                        p_row[..pad - 1].iter_mut().zip(&s_row[1..pad])
                                    {
                                        slot.write(val);
                                    }
                                }
                                if pad > 0 {
                                    p_row[pad - 1].write(xc);
                                }
                            }
                        } else {
                            // Omitted history is semantically an all-zero tensor: still
                            // multiply history taps by `0.0` so `Inf`/`NaN` weights produce `NaN`.
                            for &wk in &w_row[..pad] {
                                acc += wk * 0.0;
                            }
                            if let Some(pb) = present_base
                                && pad > 0
                            {
                                // SAFETY: disjoint `[c * pad .. (c + 1) * pad]` slice.
                                let p_row = unsafe {
                                    std::slice::from_raw_parts_mut(pb.as_ptr().add(c * pad), pad)
                                };
                                for slot in &mut p_row[..pad - 1] {
                                    slot.write(0.0);
                                }
                                p_row[pad - 1].write(xc);
                            }
                        }
                        acc += w_row[pad] * xc;
                        *dst_slot = acc;
                    }
                    let src_slice = if apply_silu {
                        crate::kernels::activations::silu_f32_chunk(
                            &stack_pre[..take],
                            &mut stack_post[..take],
                        );
                        &stack_post[..take]
                    } else {
                        &stack_pre[..take]
                    };
                    // SAFETY: `out_chunk[offset..offset + take]` is disjoint from stack buffers.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_slice.as_ptr(),
                            out_chunk[offset..offset + take].as_mut_ptr().cast::<f32>(),
                            take,
                        );
                    }
                    offset += take;
                }
            });

            if !direct_out {
                // SAFETY: every element of `out` (`owned_out`) was initialized above.
                let out_init =
                    unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<f32>(), out.len()) };
                write_dense_f32_narrow("CausalConvWithState", &mut primary_output[0], out_init)?;
            }
            if !direct_present && let Some(output) = present_outputs.first_mut() {
                write_dense_f32_narrow("CausalConvWithState", output, &owned_present)?;
            }
            return Ok(());
        }

        let new_history = pad.min(length);
        let retained_history = pad - new_history;
        // Depthwise: every (batch, channel) is fully independent. The window
        // slides over `[state | x]`; the accumulation order matches ORT's inner
        // `for k in 0..K` loop so the pre-activation values are bit-comparable.
        let total_rows = batch * channels;
        let in_rayon = crate::kernels::decoded_projection::in_explicit_rayon_pool();
        let has_parallel_workers = if in_rayon {
            rayon::current_num_threads() > 1
        } else {
            crate::task_runtime::can_parallelize()
        };
        let use_parallel_rows = total_rows > 1
            && length > 0
            && total_rows.saturating_mul(length) >= 16 * 1024
            && has_parallel_workers
            && crate::task_runtime::caller_has_standard_fp_mode();
        let apply_silu_fused = self.activation == ConvActivation::Silu
            && !out.is_empty()
            && !(self.standard
                && matches!(inputs[0].dtype, DataType::Float16 | DataType::BFloat16));
        if use_parallel_rows {
            use rayon::prelude::*;
            // When SiLU is fused directly into the parallel row loop, write into
            // the direct output buffer (if eligible) instead of leaving
            // `primary_output[0]` uninitialized in `activation_destination`.
            let parallel_out: &mut [std::mem::MaybeUninit<f32>] = if apply_silu_fused {
                activation_destination.as_deref_mut().unwrap_or(&mut *out)
            } else {
                &mut *out
            };
            let out_ptr = crate::strided::SyncMutPtr(parallel_out.as_mut_ptr());
            let present_ptr = present
                .as_deref_mut()
                .map(|p| crate::strided::SyncMutPtr(p.as_mut_ptr()));
            let x_ref = &x;
            let w_ref = &weight;
            let bias_ref = bias.as_deref();
            let state_ref = state.as_deref();
            let run_channel = |bc: usize| {
                let c = bc % channels;
                let x_row = &x_ref[bc * length..(bc + 1) * length];
                let w_row = &w_ref[c * kernel_size..(c + 1) * kernel_size];
                let bias_c = bias_ref.map_or(0.0, |bv| bv[c]);
                let state_row = state_ref.map(|sv| &sv[bc * pad..(bc + 1) * pad]);
                // SAFETY: disjoint `[bc * length .. (bc + 1) * length]` per `bc`.
                let out_row = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(bc * length), length)
                };
                if dilation == 1 && length == 1 {
                    let mut acc = bias_c;
                    for (k, &w) in w_row[..pad].iter().enumerate() {
                        acc += w * state_row.map_or(0.0, |s| s[k]);
                    }
                    acc += w_row[pad] * x_row[0];
                    out_row[0].write(acc);
                } else if dilation == 1 {
                    convolve_row::<false>(out_row, x_row, w_row, state_row, bias_c, pad, dilation);
                } else {
                    convolve_row::<true>(out_row, x_row, w_row, state_row, bias_c, pad, dilation);
                }
                if let Some(pp) = present_ptr
                    && pad > 0
                {
                    // SAFETY: disjoint `[bc * pad .. (bc + 1) * pad]` per `bc`.
                    let present_row =
                        unsafe { std::slice::from_raw_parts_mut(pp.as_ptr().add(bc * pad), pad) };
                    let (old, new) = present_row.split_at_mut(retained_history);
                    if let Some(state) = state_row {
                        for (slot, &val) in old.iter_mut().zip(&state[new_history..]) {
                            slot.write(val);
                        }
                    } else {
                        for slot in old.iter_mut() {
                            slot.write(0.0);
                        }
                    }
                    for (slot, &val) in new.iter_mut().zip(&x_row[length - new_history..]) {
                        slot.write(val);
                    }
                }
                if apply_silu_fused {
                    // SAFETY: `out_row` was completely initialized by `convolve_row` above.
                    let out_row_init = unsafe {
                        std::slice::from_raw_parts_mut(out_row.as_mut_ptr().cast::<f32>(), length)
                    };
                    let mut pre = [0.0f32; 256];
                    let mut off = 0usize;
                    while off < length {
                        let take = (length - off).min(pre.len());
                        pre[..take].copy_from_slice(&out_row_init[off..off + take]);
                        crate::kernels::activations::silu_f32_chunk(
                            &pre[..take],
                            &mut out_row_init[off..off + take],
                        );
                        off += take;
                    }
                }
            };
            if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
                (0..total_rows).into_par_iter().for_each(run_channel);
            } else {
                let grain = (16_384 / length.max(1)).max(1);
                crate::task_runtime::for_each_range(total_rows, grain, |start, end| {
                    for bc in start..end {
                        run_channel(bc);
                    }
                });
            }
            if apply_silu_fused {
                if !direct_out {
                    // SAFETY: every element of `out` (`owned_out`) was initialized above.
                    let out_init = unsafe {
                        std::slice::from_raw_parts(out.as_ptr().cast::<f32>(), out.len())
                    };
                    write_dense_f32_narrow(
                        "CausalConvWithState",
                        &mut primary_output[0],
                        out_init,
                    )?;
                }
                if !direct_present && let Some(output) = present_outputs.first_mut() {
                    write_dense_f32_narrow("CausalConvWithState", output, &owned_present)?;
                }
                return Ok(());
            }
        } else {
            for b in 0..batch {
                for c in 0..channels {
                    let x_row =
                        &x[(b * channels + c) * length..(b * channels + c) * length + length];
                    let w_row = &weight[c * kernel_size..c * kernel_size + kernel_size];
                    let bias_c = bias.as_ref().map_or(0.0, |bv| bv[c]);
                    let state_row = state
                        .as_ref()
                        .map(|sv| &sv[(b * channels + c) * pad..(b * channels + c) * pad + pad]);

                    let out_row =
                        &mut out[(b * channels + c) * length..(b * channels + c) * length + length];
                    if dilation == 1 && length == 1 {
                        let mut acc = bias_c;
                        for (k, &w) in w_row[..pad].iter().enumerate() {
                            acc += w * state_row.map_or(0.0, |s| s[k]);
                        }
                        acc += w_row[pad] * x_row[0];
                        out_row[0].write(acc);
                    } else if dilation == 1 {
                        convolve_row::<false>(
                            out_row, x_row, w_row, state_row, bias_c, pad, dilation,
                        );
                    } else {
                        convolve_row::<true>(
                            out_row, x_row, w_row, state_row, bias_c, pad, dilation,
                        );
                    }

                    // present_state = last `pad` frames of `[state | x]`.
                    if let Some(present) = present.as_deref_mut() {
                        let present_row =
                            &mut present[(b * channels + c) * pad..(b * channels + c) * pad + pad];
                        if length == 1 && pad > 0 {
                            for (slot, source) in present_row[..pad - 1].iter_mut().zip(1..pad) {
                                slot.write(state_row.map_or(0.0, |s| s[source]));
                            }
                            present_row[pad - 1].write(x_row[0]);
                        } else {
                            for (p, slot) in present_row.iter_mut().enumerate() {
                                // Global index into the virtual sequence of the p-th tail
                                // frame: (pad + L) - pad + p = L + p.
                                let pos = length + p;
                                slot.write(if pos < pad {
                                    state_row.map_or(0.0, |s| s[pos])
                                } else {
                                    x_row[pos - pad]
                                });
                            }
                        }
                    }
                }
            }
        }

        if activate {
            // SAFETY: every element of `out` (`owned_out`) was initialized above.
            let out_init = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<f32>(), out.len())
            };
            if self.standard {
                match inputs[0].dtype {
                    DataType::Float16 => out_init
                        .iter_mut()
                        .for_each(|v| *v = half::f16::from_f32(*v).to_f32()),
                    DataType::BFloat16 => out_init
                        .iter_mut()
                        .for_each(|v| *v = half::bf16::from_f32(*v).to_f32()),
                    _ => {}
                }
            }
            if let Some(output) = activation_destination {
                crate::kernels::simd_activations::write_f32_staged_uninit(
                    out_init,
                    output,
                    silu_f32_slice,
                );
            } else {
                let mut activated = vec![0.0f32; out_len];
                silu_f32_slice(out_init, &mut activated);
                write_dense_f32_narrow("CausalConvWithState", &mut primary_output[0], &activated)?;
            }
        } else if !direct_out {
            // SAFETY: every element of `out` (`owned_out`) was initialized above.
            let out_init =
                unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<f32>(), out.len()) };
            write_dense_f32_narrow("CausalConvWithState", &mut primary_output[0], out_init)?;
        }
        if !direct_present && let Some(output) = present_outputs.first_mut() {
            write_dense_f32_narrow("CausalConvWithState", output, &owned_present)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ir::{Attribute, DataType, Node, NodeId};

    fn kernel(silu: bool) -> Box<dyn Kernel> {
        let mut node = Node::new(NodeId(0), "CausalConvWithState", vec![], vec![]);
        node.set_domain("com.microsoft");
        node.attributes
            .insert("ndim".to_string(), Attribute::Int(1));
        node.attributes.insert(
            "activation".to_string(),
            Attribute::String(if silu {
                b"silu".to_vec()
            } else {
                b"none".to_vec()
            }),
        );
        CausalConvWithStateFactory.create(&node, &[]).unwrap()
    }

    fn assert_close(got: &[f32], want: &[f32], tag: &str) {
        assert_eq!(got.len(), want.len(), "{tag} length");
        for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
            let diff = (a - b).abs();
            let rel = diff / b.abs().max(1e-6);
            assert!(
                diff <= 1e-4 || rel <= 1e-4,
                "{tag}[{i}]: got {a}, want {b} (abs {diff}, rel {rel})"
            );
        }
    }

    #[test]
    fn optional_bias_and_state_default_to_zero() {
        // Without bias/state: a single-channel K=2 conv over [0, x] = pure taps.
        let mut node = Node::new(NodeId(0), "CausalConvWithState", vec![], vec![]);
        node.set_domain("com.microsoft");
        node.attributes
            .insert("ndim".to_string(), Attribute::Int(1));
        node.attributes.insert(
            "activation".to_string(),
            Attribute::String(b"none".to_vec()),
        );
        let kern = CausalConvWithStateFactory.create(&node, &[]).unwrap();
        // x = [c][t] = [[1, 2]], w = [w0, w1] = [3, 5]
        let x = Owned::f32(&[1, 1, 2], &[1.0, 2.0]);
        let w = Owned::f32(&[1, 1, 2], &[3.0, 5.0]);
        let mut y = Owned::zeros_f32(&[1, 1, 2]);
        let mut present = Owned::zeros_f32(&[1, 1, 1]);
        let ins = [x.view(), w.view()];
        let mut outs = [y.view_mut(), present.view_mut()];
        kern.execute(&ins, &mut outs).unwrap();
        // seq = [state(0), 1, 2]; y[0] = w0*0 + w1*1 = 5; y[1] = w0*1 + w1*2 = 13.
        assert_eq!(y.to_f32(), vec![5.0, 13.0]);
        // present = last 1 frame of [0, 1, 2] = 2.
        assert_eq!(present.to_f32(), vec![2.0]);
    }

    #[test]
    fn parallel_rows_fused_silu_writes_direct_output() {
        // 1024 * 17 = 17,408 >= 16,384 crosses the `use_parallel_rows` threshold
        // with `direct_out = true` and `apply_silu_fused = true`. Pre-fill `y`
        // with NaN to catch any regression that skips writing `primary_output[0]`.
        let mut node = Node::new(NodeId(0), "CausalConvWithState", vec![], vec![]);
        node.set_domain("com.microsoft");
        node.attributes.insert(
            "activation".to_string(),
            Attribute::String(b"silu".to_vec()),
        );
        let (channels, length, k, pad) = (1024usize, 17usize, 4usize, 3usize);
        let x_data: Vec<f32> = (0..channels * length)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let w_data: Vec<f32> = (0..channels * k)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
            .collect();
        let past_data = vec![0.0f32; channels * pad];

        // Force a 2-thread Rayon pool so `use_parallel_rows` is exercised even
        // when the test runner runs with `RAYON_NUM_THREADS=1`.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let got = pool.install(|| {
            let kern = CausalConvWithStateFactory.create(&node, &[]).unwrap();
            let x = Owned::f32(&[1, channels, length], &x_data);
            let w = Owned::f32(&[channels, 1, k], &w_data);
            let past = Owned::f32(&[1, channels, pad], &past_data);
            let mut y = Owned::f32(&[1, channels, length], &vec![f32::NAN; channels * length]);
            let mut present = Owned::f32(&[1, channels, pad], &vec![f32::NAN; channels * pad]);

            let ins = [
                x.view(),
                w.view(),
                TensorView::absent(DataType::Float32),
                past.view(),
            ];
            let mut outs = [y.view_mut(), present.view_mut()];
            kern.execute(&ins, &mut outs).unwrap();
            y.to_f32()
        });
        assert!(
            got.iter().all(|v| v.is_finite()),
            "parallel fused-SiLU direct output must overwrite every element"
        );
        // Spot-check channel 12, t = 1 (global pos 205) against exact formula:
        // seq = [past(0..3), x[c, 0..17]]; y[c, 1] = silu(w[c, 2]*x[c, 0] + w[c, 3]*x[c, 1]).
        let c = 12;
        let t = 1;
        let pre =
            w_data[c * k + 2] * x_data[c * length] + w_data[c * k + 3] * x_data[c * length + t];
        let want = pre / (1.0 + (-pre).exp());
        assert!(
            (got[c * length + t] - want).abs() <= 1e-6,
            "got={} want={want}",
            got[c * length + t]
        );
    }

    #[test]
    fn rejects_unknown_activation() {
        let mut node = Node::new(NodeId(0), "CausalConvWithState", vec![], vec![]);
        node.set_domain("com.microsoft");
        node.attributes.insert(
            "activation".to_string(),
            Attribute::String(b"gelu".to_vec()),
        );
        assert!(CausalConvWithStateFactory.create(&node, &[]).is_err());
    }

    #[test]
    #[ignore = "requires a fresh process with Rayon>1 and persistent decode workers"]
    fn single_step_spmd_writes_direct_output_and_present_state() {
        assert!(
            rayon::current_num_threads() > 1,
            "set RAYON_NUM_THREADS=2 before running this exact test"
        );
        let spmd = crate::decode_spmd::pools().expect(
            "set ONNX_GENAI_CPU_DECODE_THREADS=2 and ONNX_GENAI_CPU_DECODE_PERSISTENT_POOL=1",
        );
        struct StopPools;
        impl Drop for StopPools {
            fn drop(&mut self) {
                crate::decode_spmd::shutdown_pools();
            }
        }
        let _stop_pools = StopPools;
        let channels = 259;
        let x_values: Vec<_> = (0..channels).map(|c| 0.25 + c as f32 / 1024.0).collect();
        let x = Owned::f32(&[1, channels, 1], &x_values);
        let weight = Owned::f32(&[channels, 1, 3], &[0.1, 0.2, 0.3].repeat(channels));
        let bias = Owned::f32(&[channels], &vec![0.05; channels]);
        let state = Owned::f32(&[1, channels, 2], &[1.0, 2.0].repeat(channels));
        let preactivation: Vec<_> = x_values.iter().map(|&x| 0.55 + 0.3 * x).collect();
        let expected_present: Vec<_> = x_values.iter().flat_map(|&x| [2.0, x]).collect();
        for silu in [false, true] {
            let mut y = Owned::f32(&[1, channels, 1], &vec![f32::NAN; channels]);
            let mut present = Owned::f32(&[1, channels, 2], &vec![f32::NAN; channels * 2]);
            let before = spmd.counters().dispatches;
            kernel(silu)
                .execute(
                    &[x.view(), weight.view(), bias.view(), state.view()],
                    &mut [y.view_mut(), present.view_mut()],
                )
                .unwrap();
            assert!(
                spmd.counters().dispatches > before,
                "run this exact test alone with active persistent decode workers"
            );
            let mut expected = preactivation.clone();
            if silu {
                silu_f32_slice(&preactivation, &mut expected);
            }
            assert_close(&y.to_f32(), &expected, "SPMD direct output");
            assert_eq!(present.to_f32(), expected_present);
        }
    }

    #[test]
    fn omitted_history_matches_explicit_zero_state_with_infinite_history_tap() {
        let channels = 260;
        let x = Owned::f32(&[1, channels, 1], &vec![0.5f32; channels]);
        let mut w_vals = vec![0.25f32; channels * 3];
        // Put +Inf in a history tap on channel 7 (`0.0 * +Inf = NaN`).
        w_vals[7 * 3] = f32::INFINITY;
        let w = Owned::f32(&[channels, 1, 3], &w_vals);
        let bias = Owned::f32(&[channels], &vec![0.1f32; channels]);
        let zero_state = Owned::zeros_f32(&[1, channels, 2]);

        let mut y_omitted = Owned::zeros_f32(&[1, channels, 1]);
        let mut p_omitted = Owned::zeros_f32(&[1, channels, 2]);
        kernel(false)
            .execute(
                &[x.view(), w.view(), bias.view()],
                &mut [y_omitted.view_mut(), p_omitted.view_mut()],
            )
            .unwrap();

        let mut y_zero = Owned::zeros_f32(&[1, channels, 1]);
        let mut p_zero = Owned::zeros_f32(&[1, channels, 2]);
        kernel(false)
            .execute(
                &[x.view(), w.view(), bias.view(), zero_state.view()],
                &mut [y_zero.view_mut(), p_zero.view_mut()],
            )
            .unwrap();

        for (c, (&got, &want)) in y_omitted
            .to_f32()
            .iter()
            .zip(y_zero.to_f32().iter())
            .enumerate()
        {
            assert!(
                (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
                "channel {c}: omitted={got:?}, zero={want:?}"
            );
        }
        assert!(y_omitted.to_f32()[7].is_nan());
        assert_eq!(p_omitted.to_f32(), p_zero.to_f32());
    }

    /// Persistent DeviceIoBindings may bind an input buffer onto an output
    /// buffer, so the direct-write decode path must stay correct when `y`
    /// aliases `x` or `present_state` aliases `past_state`. Both aliased runs
    /// must reproduce the disjoint-binding result exactly (the owned-buffer
    /// fallback fires on the detected overlap).
    #[test]
    fn aliased_bindings_match_disjoint_result() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::{DeviceId, compute_contiguous_strides};

        // K=3 (pad=2), C=2, S=1 decode step with non-zero incoming state.
        let (batch, c, k, s) = (1usize, 2usize, 3usize, 1usize);
        let pad = k - 1;
        let x_vals = [0.5f32, -1.5];
        let w_vals = [0.1f32, 0.2, 0.3, -0.4, 0.5, -0.6];
        let b_vals = [0.05f32, -0.05];
        let st_vals = [1.0f32, 2.0, -3.0, 4.0];

        let owned_x = || Owned::f32(&[batch, c, s], &x_vals);
        let owned_w = || Owned::f32(&[c, 1, k], &w_vals);
        let owned_bias = || Owned::f32(&[c], &b_vals);
        let owned_state = || Owned::f32(&[batch, c, pad], &st_vals);

        // Disjoint reference.
        let (y_ref, present_ref) = {
            let (x, w, bias, state) = (owned_x(), owned_w(), owned_bias(), owned_state());
            let mut y = Owned::zeros_f32(&[batch, c, s]);
            let mut present = Owned::zeros_f32(&[batch, c, pad]);
            kernel(true)
                .execute(
                    &[x.view(), w.view(), bias.view(), state.view()],
                    &mut [y.view_mut(), present.view_mut()],
                )
                .unwrap();
            (y.to_f32(), present.to_f32())
        };
        assert_eq!(present_ref, [2.0, 0.5, 4.0, -1.5]);

        let f32c = DataType::Float32;
        let cpu = DeviceId::cpu();

        // Alias 1: present_state output shares past_state input's buffer.
        {
            let mut shared_state = st_vals.to_vec();
            let state_ptr = shared_state.as_ptr() as *const std::ffi::c_void;
            let present_ptr = shared_state.as_mut_ptr() as *mut std::ffi::c_void;
            let sshape = [batch, c, pad];
            let sstrides = compute_contiguous_strides(&sshape)
                .expect("fixture shape has representable contiguous strides");
            let (x, w, bias) = (owned_x(), owned_w(), owned_bias());
            let mut y = Owned::zeros_f32(&[batch, c, s]);
            let state_view = TensorView::new(DevicePtr(state_ptr), f32c, &sshape, &sstrides, cpu);
            let present_mut =
                TensorMut::new(DevicePtrMut(present_ptr), f32c, &sshape, &sstrides, cpu);
            kernel(true)
                .execute(
                    &[x.view(), w.view(), bias.view(), state_view],
                    &mut [y.view_mut(), present_mut],
                )
                .unwrap();
            assert_close(&y.to_f32(), &y_ref, "present-aliases-state y");
            assert_close(&shared_state, &present_ref, "present-aliases-state present");
        }

        // Alias 2: y output shares x input's buffer (same [B,C,1] shape).
        {
            let mut shared_x = x_vals.to_vec();
            let x_ptr = shared_x.as_ptr() as *const std::ffi::c_void;
            let y_ptr = shared_x.as_mut_ptr() as *mut std::ffi::c_void;
            let xshape = [batch, c, s];
            let xstrides = compute_contiguous_strides(&xshape)
                .expect("fixture shape has representable contiguous strides");
            let (w, bias, state) = (owned_w(), owned_bias(), owned_state());
            let mut present = Owned::zeros_f32(&[batch, c, pad]);
            let x_view = TensorView::new(DevicePtr(x_ptr), f32c, &xshape, &xstrides, cpu);
            let y_mut = TensorMut::new(DevicePtrMut(y_ptr), f32c, &xshape, &xstrides, cpu);
            kernel(true)
                .execute(
                    &[x_view, w.view(), bias.view(), state.view()],
                    &mut [y_mut, present.view_mut()],
                )
                .unwrap();
            assert_close(&shared_x, &y_ref, "y-aliases-x y");
            assert_close(&present.to_f32(), &present_ref, "y-aliases-x present");
        }
    }

    #[test]
    fn causal_conv_accepts_uninitialized_outputs_and_guards_output_to_output_aliasing() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::{DeviceId, compute_contiguous_strides};
        use std::mem::MaybeUninit;

        let (batch, c, s, k) = (1usize, 2usize, 2usize, 3usize);
        let pad = k - 1;
        let x_vals = [0.5f32, 1.0, -1.5, 2.0];
        let w_vals = [0.25f32, 0.5, 1.0, -0.5, 0.75, 0.25];
        let b_vals = [0.1f32, -0.2];
        let st_vals = [1.0f32, 2.0, 3.0, 4.0];

        let x_shape = [batch, c, s];
        let w_shape = [c, 1, k];
        let b_shape = [c];
        let s_shape = [batch, c, pad];
        let x_st = compute_contiguous_strides(&x_shape).unwrap();
        let w_st = compute_contiguous_strides(&w_shape).unwrap();
        let b_st = compute_contiguous_strides(&b_shape).unwrap();
        let s_st = compute_contiguous_strides(&s_shape).unwrap();

        let xv = TensorView::new(
            DevicePtr(x_vals.as_ptr().cast()),
            DataType::Float32,
            &x_shape,
            &x_st,
            DeviceId::cpu(),
        );
        let wv = TensorView::new(
            DevicePtr(w_vals.as_ptr().cast()),
            DataType::Float32,
            &w_shape,
            &w_st,
            DeviceId::cpu(),
        );
        let bv = TensorView::new(
            DevicePtr(b_vals.as_ptr().cast()),
            DataType::Float32,
            &b_shape,
            &b_st,
            DeviceId::cpu(),
        );
        let sv = TensorView::new(
            DevicePtr(st_vals.as_ptr().cast()),
            DataType::Float32,
            &s_shape,
            &s_st,
            DeviceId::cpu(),
        );

        for silu in [false, true] {
            let mut y_uninit = vec![MaybeUninit::<f32>::uninit(); batch * c * s];
            let mut p_uninit = vec![MaybeUninit::<f32>::uninit(); batch * c * pad];
            let y_out = TensorMut::new(
                DevicePtrMut(y_uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &x_shape,
                &x_st,
                DeviceId::cpu(),
            );
            let p_out = TensorMut::new(
                DevicePtrMut(p_uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &s_shape,
                &s_st,
                DeviceId::cpu(),
            );
            kernel(silu)
                .execute(&[xv, wv, bv, sv], &mut [y_out, p_out])
                .unwrap();
            let y_got: Vec<f32> = y_uninit
                .into_iter()
                .map(|s| unsafe { s.assume_init() })
                .collect();
            let p_got: Vec<f32> = p_uninit
                .into_iter()
                .map(|s| unsafe { s.assume_init() })
                .collect();

            // Output-to-output aliasing: `outputs[0]` and `outputs[1]` share the same buffer
            // (`[1, 2, 2]` == `[1, 2, 2]`). Must not form two aliasing `&mut` slices under Miri.
            let mut shared_out = vec![0.0f32; batch * c * s];
            let shared_ptr = shared_out.as_mut_ptr();
            let y_alias = TensorMut::new(
                DevicePtrMut(shared_ptr.cast()),
                DataType::Float32,
                &x_shape,
                &x_st,
                DeviceId::cpu(),
            );
            let p_alias = TensorMut::new(
                DevicePtrMut(shared_ptr.cast()),
                DataType::Float32,
                &s_shape,
                &s_st,
                DeviceId::cpu(),
            );
            kernel(silu)
                .execute(&[xv, wv, bv, sv], &mut [y_alias, p_alias])
                .unwrap();
            // `present_state` is written last via `write_dense_f32_narrow`, matching `p_got`.
            assert_eq!(shared_out, p_got);
            assert!(y_got.iter().all(|v| v.is_finite()));
        }
    }
}
