//! Native CPU kernels for `PackedGroupedSwiGLU` and `PackedExpertMlp`.
//!
//! These execute `pkg.gguf::MulMatIdSwiGLU` and `pkg.gguf::PackedExpertMlp`
//! directly over packed GGUF expert banks across all 28 `Format::ALL` block
//! formats and all `{Float32, Float16, BFloat16}` activation/output dtypes,
//! without materializing dequantized expert weights.

use super::RouteSource;
use crate::kernels::{
    activations::{silu_f32_chunk, silu_f32_slice},
    host_rows::{Rows, validate_float_host_storage},
    packed_bank,
};
use onnx_runtime_ep_api::{
    DevicePtr, EpError, Kernel, KernelFactory, Result, TensorMut, TensorView,
    packed_routed::packed_group_slot_layout,
};
use onnx_runtime_ir::{
    Attribute, DataType, Node,
    dequantize_packed::{Format, Metadata},
    gguf_functions::is_float_compute_dtype,
    packed_routed::Op,
    quantized_grouped::{PACKED_EXPERT_MLP_OP, PACKED_SWIGLU_OP, skips_negative_one},
};
use std::borrow::Cow;

/// Evaluate `silu(gate) * up` using the SIMD SiLU path while preserving IEEE
/// `-∞ * sigmoid(-∞) = NaN` parity with portable ONNX `Mul(Mul(gate, Sigmoid(gate)), up)`.
#[inline]
fn apply_swiglu_epilogue(gate: &[f32], up: &[f32], out: &mut [f32], allow_parallel: bool) {
    if allow_parallel {
        silu_f32_slice(gate, out);
    } else {
        silu_f32_chunk(gate, out);
    }
    for ((d, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
        *d = if g == f32::NEG_INFINITY {
            f32::NAN
        } else {
            *d * u
        };
    }
}

/// Partition `buf` (in units of `unit` elements) across worker runs, honoring an
/// explicit caller Rayon thread pool when active and using the native
/// `task_runtime` pool otherwise.
fn dispatch_runs_mut<F>(buf: &mut [f32], unit: usize, run: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
        let threads = rayon::current_num_threads();
        let total = buf.len() / unit;
        if threads <= 1 || total <= 1 {
            run(0, buf);
        } else {
            use rayon::prelude::*;
            let units_per_task = total.div_ceil(threads);
            buf.par_chunks_mut(units_per_task * unit)
                .enumerate()
                .for_each(|(chunk_idx, slice)| {
                    run(chunk_idx * units_per_task, slice);
                });
        }
    } else {
        crate::task_runtime::chunk_runs_mut(buf, unit, 1, run);
    }
}

fn borrow_or_copy_f32<'a>(
    op: &'static str,
    role: &'static str,
    view: &'a TensorView<'a>,
    rows_count: usize,
    row_width: usize,
) -> Result<Cow<'a, [f32]>> {
    let total = rows_count.checked_mul(row_width).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{op}: {role}: element count overflow ({rows_count} * {row_width})"
        ))
    })?;
    if total == 0 {
        validate_float_host_storage(op, role, view)?;
        return Ok(Cow::Borrowed(&[]));
    }
    if view.dtype == DataType::Float32
        && view.is_contiguous()
        && view.data_ptr::<u8>().cast::<f32>().is_aligned()
    {
        validate_float_host_storage(op, role, view)?;
        // SAFETY: validated Host Float32 contiguous aligned storage covering `total` elements.
        let slice = unsafe { std::slice::from_raw_parts(view.data_ptr::<f32>(), total) };
        return Ok(Cow::Borrowed(slice));
    }
    let rows = Rows::new(op, role, view)?;
    let mut owned = vec![0.0f32; total];
    let mut scratch = vec![0.0f32; rows.scratch_len()];
    for (r, dst) in owned.chunks_exact_mut(row_width).enumerate() {
        dst.copy_from_slice(rows.get(r, &mut scratch)?);
    }
    Ok(Cow::Owned(owned))
}

fn parse_format_attr(op: &str, node: &Node, name: &str) -> Result<Format> {
    let Some(raw) = node.attr(name).and_then(Attribute::as_str) else {
        return Err(EpError::KernelFailed(format!(
            "{op}: missing string attribute '{name}'; supply a supported packed block format"
        )));
    };
    Format::parse(raw).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{op}: attribute '{name}' has unsupported packed format {raw:?}"
        ))
    })
}

fn parse_shape_3d(op: &str, node: &Node, name: &str) -> Result<[usize; 3]> {
    let Some(dims) = node.attr(name).and_then(Attribute::as_ints) else {
        return Err(EpError::KernelFailed(format!(
            "{op}: missing ints attribute '{name}'; supply [experts, rows, cols]"
        )));
    };
    let [e, n, k] = dims else {
        return Err(EpError::KernelFailed(format!(
            "{op}: attribute '{name}' must have 3 elements [experts, rows, cols], got {dims:?}"
        )));
    };
    let conv = |v: i64| {
        usize::try_from(v).map_err(|_| {
            EpError::KernelFailed(format!(
                "{op}: attribute '{name}' dimension {v} must be >= 0"
            ))
        })
    };
    Ok([conv(*e)?, conv(*n)?, conv(*k)?])
}

fn metadata_for(
    op: &str,
    format: Format,
    shape: [usize; 3],
    output_dtype: DataType,
) -> Result<Metadata> {
    Metadata::from_parts(format, shape.to_vec(), output_dtype)
        .map_err(|detail| EpError::KernelFailed(format!("{op}: {detail}")))
}

fn validate_float32_arithmetic(op: &str, node: &Node) -> Result<()> {
    let arithmetic = onnx_runtime_ir::packed_arithmetic::ActivationArithmetic::from_node(node)
        .map_err(|detail| EpError::KernelFailed(format!("{op}: {detail}")))?;
    if arithmetic != onnx_runtime_ir::packed_arithmetic::ActivationArithmetic::Float32 {
        return Err(EpError::KernelFailed(format!(
            "{op}: activation_arithmetic='{}' is not implemented by CPU fused packed MoE kernels; \
             select 'float32' with block_layout_version=1 or run standalone PackedGroupedMatMul",
            arithmetic.name()
        )));
    }
    Ok(())
}

fn parse_output_dtype(op: &str, node: &Node) -> Result<DataType> {
    match node.attr("output_dtype") {
        None => Ok(DataType::Float32),
        Some(Attribute::Int(raw)) => {
            let dtype = i32::try_from(*raw)
                .ok()
                .and_then(DataType::from_onnx)
                .ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "{op}: output_dtype {raw} is not a valid ONNX dtype; use FLOAT, FLOAT16, or BFLOAT16"
                    ))
                })?;
            if !is_float_compute_dtype(dtype) {
                return Err(EpError::KernelFailed(format!(
                    "{op}: output_dtype {dtype:?} is unsupported; use FLOAT, FLOAT16, or BFLOAT16"
                )));
            }
            Ok(dtype)
        }
        Some(other) => Err(EpError::KernelFailed(format!(
            "{op}: attribute 'output_dtype' must be an INT ONNX dtype, got {other:?}"
        ))),
    }
}

fn validate_y_storage(op: &'static str, y: &TensorMut<'_>) -> Result<()> {
    let view = TensorView::new(
        DevicePtr(y.data.0.cast_const()),
        y.dtype,
        y.shape,
        y.strides,
        y.device,
    )
    .with_byte_offset(y.byte_offset);
    validate_float_host_storage(op, "Y", &view)
}

// ---------------------------------------------------------------------------
// PackedGroupedSwiGLU
// ---------------------------------------------------------------------------

pub(crate) struct PackedSwiGLUFactory;

impl KernelFactory for PackedSwiGLUFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        _: &[onnx_runtime_ir::Shape],
        _: &[DataType],
    ) -> Option<String> {
        PackedSwiGLU::from_node(node).err().map(|e| e.to_string())
    }

    fn weight_delivery(&self, node: &Node) -> onnx_runtime_ep_api::NodeWeightDelivery {
        if PackedSwiGLU::from_node(node).is_err() {
            return onnx_runtime_ep_api::NodeWeightDelivery::Resident;
        }
        onnx_runtime_ep_api::NodeWeightDelivery::Atomic(onnx_runtime_ep_api::AtomicWeightBank::new(
            vec![1, 3]
                .into_iter()
                .filter(|&slot| slot < node.inputs().len())
                .collect(),
            onnx_runtime_ep_api::LazyWeightDelivery::Resident,
        ))
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(PackedSwiGLU::from_node(node)?))
    }
}

struct PackedSwiGLU {
    gate: Metadata,
    up: Metadata,
    skip_minus_one: bool,
}

impl PackedSwiGLU {
    fn from_node(node: &Node) -> Result<Self> {
        validate_float32_arithmetic(PACKED_SWIGLU_OP, node)?;
        let gate_fmt = parse_format_attr(PACKED_SWIGLU_OP, node, "format")?;
        let up_fmt = parse_format_attr(PACKED_SWIGLU_OP, node, "up_format")?;
        let shape = parse_shape_3d(PACKED_SWIGLU_OP, node, "shape")?;
        let out_dtype = parse_output_dtype(PACKED_SWIGLU_OP, node)?;
        let gate = metadata_for(PACKED_SWIGLU_OP, gate_fmt, shape, out_dtype)?;
        let up = metadata_for(PACKED_SWIGLU_OP, up_fmt, shape, out_dtype)?;
        Ok(Self {
            gate,
            up,
            skip_minus_one: skips_negative_one(node),
        })
    }
}

impl Kernel for PackedSwiGLU {
    fn execute(&self, x: &[TensorView], y: &mut [TensorMut]) -> Result<()> {
        let [act, gate_w, idx, up_w] = x else {
            return Err(EpError::KernelFailed(format!(
                "{PACKED_SWIGLU_OP}: expected 4 inputs (X, W_gate, group_indices, W_up), got {}",
                x.len()
            )));
        };
        let l = packed_group_slot_layout(&self.gate, &[*act, *gate_w, *idx], y)?;
        let out = &mut y[0];
        self.up
            .validate_input(up_w.dtype, up_w.shape)
            .map_err(|d| EpError::KernelFailed(format!("{PACKED_SWIGLU_OP}: W_up: {d}")))?;
        if l.lanes == 0 {
            return Ok(());
        }
        validate_y_storage(PACKED_SWIGLU_OP, out)?;
        let gate_prepared =
            packed_bank::Prepared::new(PACKED_SWIGLU_OP, "W_gate", gate_w, &self.gate)?;
        let up_prepared = packed_bank::Prepared::new(PACKED_SWIGLU_OP, "W_up", up_w, &self.up)?;
        let route_source =
            RouteSource::new(Op::GroupedMatMul { transposed: true }, idx).map_err(|e| {
                EpError::KernelFailed(format!("{PACKED_SWIGLU_OP}: group_indices: {e}"))
            })?;
        let mut routes = vec![0usize; l.routes];
        route_source.copy_with_skip(l.groups, &mut routes, self.skip_minus_one)?;

        let slots = match act.shape {
            [_, s, _] => *s,
            _ => 1,
        };
        let tokens = l.routes / l.selections;
        let unique_rows = tokens * slots;

        // Borrow contiguous Float32 activations directly or widen f16/bf16/strided once.
        let acts = borrow_or_copy_f32(PACKED_SWIGLU_OP, "X", act, unique_rows, l.k)?;

        let gate_bank = gate_prepared.read();
        let up_bank = up_prepared.read();
        let mut staged = vec![0.0f32; l.lanes];

        if l.k == 0 {
            staged.fill(0.0);
        } else if l.routes == 1 {
            let expert = routes[0];
            if expert != usize::MAX {
                let a_row = &acts[..l.k];
                let mut gate_out = vec![0.0f32; l.n];
                let mut up_out = vec![0.0f32; l.n];
                gate_bank.project(expert * l.n, a_row, &mut gate_out);
                up_bank.project(expert * l.n, a_row, &mut up_out);
                apply_swiglu_epilogue(&gate_out, &up_out, &mut staged, true);
            }
        } else {
            dispatch_runs_mut(&mut staged, l.n, |first_route, run_dst| {
                let mut gate_out = vec![0.0f32; l.n];
                let mut up_out = vec![0.0f32; l.n];
                for (offset, dst) in run_dst.chunks_exact_mut(l.n).enumerate() {
                    let route = first_route + offset;
                    let expert = routes[route];
                    if expert == usize::MAX {
                        dst.fill(0.0);
                        continue;
                    }
                    let token = route / l.selections;
                    let slot = (route % l.selections) % slots;
                    let a_row =
                        &acts[(token * slots + slot) * l.k..(token * slots + slot + 1) * l.k];
                    gate_bank.project_serial(expert * l.n, a_row, &mut gate_out);
                    up_bank.project_serial(expert * l.n, a_row, &mut up_out);
                    apply_swiglu_epilogue(&gate_out, &up_out, dst, false);
                }
            });
        }

        crate::dtype::write_dense_f32_narrow(PACKED_SWIGLU_OP, out, &staged)
            .map_err(|e| EpError::KernelFailed(format!("{PACKED_SWIGLU_OP}: write Y: {e}")))
    }
}

// ---------------------------------------------------------------------------
// PackedExpertMlp
// ---------------------------------------------------------------------------

pub(crate) struct PackedExpertMlpFactory;

impl KernelFactory for PackedExpertMlpFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        _: &[onnx_runtime_ir::Shape],
        _: &[DataType],
    ) -> Option<String> {
        PackedExpertMlp::from_node(node)
            .err()
            .map(|e| e.to_string())
    }

    fn weight_delivery(&self, node: &Node) -> onnx_runtime_ep_api::NodeWeightDelivery {
        if PackedExpertMlp::from_node(node).is_err() {
            return onnx_runtime_ep_api::NodeWeightDelivery::Resident;
        }
        onnx_runtime_ep_api::NodeWeightDelivery::Atomic(onnx_runtime_ep_api::AtomicWeightBank::new(
            vec![1, 3, 4]
                .into_iter()
                .filter(|&slot| slot < node.inputs().len())
                .collect(),
            onnx_runtime_ep_api::LazyWeightDelivery::Resident,
        ))
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(PackedExpertMlp::from_node(node)?))
    }
}

struct PackedExpertMlp {
    gate: Metadata,
    up: Metadata,
    down: Metadata,
    experts: usize,
    hidden: usize,
    depth: usize,
    width: usize,
    selections: usize,
    skip_minus_one: bool,
}

impl PackedExpertMlp {
    fn from_node(node: &Node) -> Result<Self> {
        validate_float32_arithmetic(PACKED_EXPERT_MLP_OP, node)?;
        let gate_fmt = parse_format_attr(PACKED_EXPERT_MLP_OP, node, "format")?;
        let up_fmt = parse_format_attr(PACKED_EXPERT_MLP_OP, node, "up_format")?;
        let down_fmt = parse_format_attr(PACKED_EXPERT_MLP_OP, node, "down_format")?;
        let [experts, hidden, depth] = parse_shape_3d(PACKED_EXPERT_MLP_OP, node, "shape")?;
        let [down_experts, width, down_hidden] =
            parse_shape_3d(PACKED_EXPERT_MLP_OP, node, "down_shape")?;
        if down_experts != experts || down_hidden != hidden {
            return Err(EpError::KernelFailed(format!(
                "{PACKED_EXPERT_MLP_OP}: down_shape [{down_experts}, {width}, {down_hidden}] disagrees with shape [{experts}, {hidden}, {depth}]"
            )));
        }
        let selections = match node.attributes.get("mixture_selections") {
            Some(Attribute::Int(s)) if *s > 0 => *s as usize,
            other => {
                return Err(EpError::KernelFailed(format!(
                    "{PACKED_EXPERT_MLP_OP}: attribute 'mixture_selections' must be a positive INT, got {other:?}"
                )));
            }
        };
        let out_dtype = parse_output_dtype(PACKED_EXPERT_MLP_OP, node)?;
        let gate = metadata_for(
            PACKED_EXPERT_MLP_OP,
            gate_fmt,
            [experts, hidden, depth],
            out_dtype,
        )?;
        let up = metadata_for(
            PACKED_EXPERT_MLP_OP,
            up_fmt,
            [experts, hidden, depth],
            out_dtype,
        )?;
        let down = metadata_for(
            PACKED_EXPERT_MLP_OP,
            down_fmt,
            [experts, width, hidden],
            out_dtype,
        )?;
        Ok(Self {
            gate,
            up,
            down,
            experts,
            hidden,
            depth,
            width,
            selections,
            skip_minus_one: skips_negative_one(node),
        })
    }
}

impl Kernel for PackedExpertMlp {
    fn execute(&self, x: &[TensorView], y: &mut [TensorMut]) -> Result<()> {
        let [act, gate_w, idx, up_w, down_w, mix] = x else {
            return Err(EpError::KernelFailed(format!(
                "{PACKED_EXPERT_MLP_OP}: expected 6 inputs (X, W_gate, routes, W_up, W_down, mix), got {}",
                x.len()
            )));
        };
        let [out] = y else {
            return Err(EpError::KernelFailed(format!(
                "{PACKED_EXPERT_MLP_OP}: expected 1 output Y, got {}",
                y.len()
            )));
        };
        if !is_float_compute_dtype(act.dtype)
            || !is_float_compute_dtype(mix.dtype)
            || !is_float_compute_dtype(out.dtype)
        {
            return Err(EpError::KernelFailed(format!(
                "{PACKED_EXPERT_MLP_OP}: X ({:?}), mix ({:?}), and Y ({:?}) must be FLOAT, FLOAT16, or BFLOAT16",
                act.dtype, mix.dtype, out.dtype
            )));
        }
        let &[tokens, depth] = act.shape else {
            return Err(EpError::KernelFailed(format!(
                "{PACKED_EXPERT_MLP_OP}: X shape {:?} must be rank-2 [tokens, {}]",
                act.shape, self.depth
            )));
        };
        if depth != self.depth {
            return Err(EpError::KernelFailed(format!(
                "{PACKED_EXPERT_MLP_OP}: X depth {depth} does not match expected {}",
                self.depth
            )));
        }
        let (route_tokens, route_selections) = match idx.shape {
            &[t, s] => (t, s),
            &[t] => (t, 1),
            other => {
                return Err(EpError::KernelFailed(format!(
                    "{PACKED_EXPERT_MLP_OP}: routes shape {other:?} must be [tokens, selections] or [tokens]"
                )));
            }
        };
        if route_tokens != tokens || route_selections != self.selections {
            return Err(EpError::KernelFailed(format!(
                "{PACKED_EXPERT_MLP_OP}: routes shape {:?} must be [{tokens}, {}]",
                idx.shape, self.selections
            )));
        }
        if mix.shape != [tokens, self.selections] {
            return Err(EpError::KernelFailed(format!(
                "{PACKED_EXPERT_MLP_OP}: mix shape {:?} must be [{tokens}, {}]",
                mix.shape, self.selections
            )));
        }
        if out.shape != [tokens, self.width] {
            return Err(EpError::KernelFailed(format!(
                "{PACKED_EXPERT_MLP_OP}: Y shape {:?} must be [{tokens}, {}]",
                out.shape, self.width
            )));
        }
        self.gate
            .validate_input(gate_w.dtype, gate_w.shape)
            .map_err(|d| EpError::KernelFailed(format!("{PACKED_EXPERT_MLP_OP}: W_gate: {d}")))?;
        self.up
            .validate_input(up_w.dtype, up_w.shape)
            .map_err(|d| EpError::KernelFailed(format!("{PACKED_EXPERT_MLP_OP}: W_up: {d}")))?;
        self.down
            .validate_input(down_w.dtype, down_w.shape)
            .map_err(|d| EpError::KernelFailed(format!("{PACKED_EXPERT_MLP_OP}: W_down: {d}")))?;

        if tokens == 0 || self.width == 0 {
            return Ok(());
        }
        validate_y_storage(PACKED_EXPERT_MLP_OP, out)?;
        let gate_prepared =
            packed_bank::Prepared::new(PACKED_EXPERT_MLP_OP, "W_gate", gate_w, &self.gate)?;
        let up_prepared = packed_bank::Prepared::new(PACKED_EXPERT_MLP_OP, "W_up", up_w, &self.up)?;
        let down_prepared =
            packed_bank::Prepared::new(PACKED_EXPERT_MLP_OP, "W_down", down_w, &self.down)?;
        let route_source = RouteSource::new(Op::GroupedMatMul { transposed: true }, idx)
            .map_err(|e| EpError::KernelFailed(format!("{PACKED_EXPERT_MLP_OP}: routes: {e}")))?;
        let mut routes = vec![0usize; tokens * self.selections];
        route_source.copy_with_skip(self.experts, &mut routes, self.skip_minus_one)?;

        // Borrow contiguous Float32 X and mix directly or widen f16/bf16/strided once.
        let acts = borrow_or_copy_f32(PACKED_EXPERT_MLP_OP, "X", act, tokens, self.depth)?;
        let weights =
            borrow_or_copy_f32(PACKED_EXPERT_MLP_OP, "mix", mix, tokens, self.selections)?;

        let gate_bank = gate_prepared.read();
        let up_bank = up_prepared.read();
        let down_bank = down_prepared.read();
        let mut staged = vec![0.0f32; tokens * self.width];

        if self.depth == 0 || self.hidden == 0 {
            staged.fill(0.0);
        } else if tokens == 1 {
            let a_row = &acts[..self.depth];
            let mut gate_buf = vec![0.0f32; self.hidden];
            let mut up_buf = vec![0.0f32; self.hidden];
            let mut silu_buf = vec![0.0f32; self.hidden];
            let mut down_buf = vec![0.0f32; self.width];
            for s in 0..self.selections {
                let expert = routes[s];
                if expert == usize::MAX {
                    continue;
                }
                let weight = weights[s];
                gate_bank.project(expert * self.hidden, a_row, &mut gate_buf);
                up_bank.project(expert * self.hidden, a_row, &mut up_buf);
                apply_swiglu_epilogue(&gate_buf, &up_buf, &mut silu_buf, true);
                down_bank.project(expert * self.width, &silu_buf, &mut down_buf);
                for (acc, &v) in staged.iter_mut().zip(down_buf.iter()) {
                    *acc += v * weight;
                }
            }
        } else {
            dispatch_runs_mut(&mut staged, self.width, |first_tok, run_dst| {
                let mut gate_buf = vec![0.0f32; self.hidden];
                let mut up_buf = vec![0.0f32; self.hidden];
                let mut silu_buf = vec![0.0f32; self.hidden];
                let mut down_buf = vec![0.0f32; self.width];
                for (offset, out_row) in run_dst.chunks_exact_mut(self.width).enumerate() {
                    let token = first_tok + offset;
                    out_row.fill(0.0);
                    let a_row = &acts[token * self.depth..(token + 1) * self.depth];
                    for s in 0..self.selections {
                        let route = token * self.selections + s;
                        let expert = routes[route];
                        if expert == usize::MAX {
                            continue;
                        }
                        let weight = weights[route];
                        gate_bank.project_serial(expert * self.hidden, a_row, &mut gate_buf);
                        up_bank.project_serial(expert * self.hidden, a_row, &mut up_buf);
                        apply_swiglu_epilogue(&gate_buf, &up_buf, &mut silu_buf, false);
                        down_bank.project_serial(expert * self.width, &silu_buf, &mut down_buf);
                        for (acc, &v) in out_row.iter_mut().zip(down_buf.iter()) {
                            *acc += v * weight;
                        }
                    }
                }
            });
        }

        crate::dtype::write_dense_f32_narrow(PACKED_EXPERT_MLP_OP, out, &staged)
            .map_err(|e| EpError::KernelFailed(format!("{PACKED_EXPERT_MLP_OP}: write Y: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::{DeviceId, DevicePtrMut, TensorMut, TensorView};
    use onnx_runtime_ir::NodeId;

    fn encode_q8_0_constant_bank(
        experts: usize,
        rows: usize,
        k: usize,
        scale: f32,
        q: i8,
    ) -> Vec<u8> {
        let blocks = experts * rows * (k / 32);
        let d_bits = half::f16::from_f32(scale).to_le_bytes();
        let mut out = Vec::with_capacity(blocks * 34);
        for _ in 0..blocks {
            out.extend_from_slice(&d_bits);
            out.extend(std::iter::repeat_n(q as u8, 32));
        }
        out
    }

    fn make_swiglu_node(experts: i64, n: i64, k: i64) -> Node {
        let mut node = Node::new(NodeId(0), PACKED_SWIGLU_OP, vec![], vec![]);
        node.attributes.insert(
            "format".into(),
            Attribute::String(Format::Q8_0.name().as_bytes().to_vec()),
        );
        node.attributes.insert(
            "up_format".into(),
            Attribute::String(Format::Q8_0.name().as_bytes().to_vec()),
        );
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![experts, n, k]));
        node
    }

    fn make_expert_mlp_node(
        experts: i64,
        hidden: i64,
        depth: i64,
        width: i64,
        selections: i64,
    ) -> Node {
        let mut node = Node::new(NodeId(0), PACKED_EXPERT_MLP_OP, vec![], vec![]);
        for attr in ["format", "up_format", "down_format"] {
            node.attributes.insert(
                attr.into(),
                Attribute::String(Format::Q8_0.name().as_bytes().to_vec()),
            );
        }
        node.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![experts, hidden, depth]),
        );
        node.attributes.insert(
            "down_shape".into(),
            Attribute::Ints(vec![experts, width, hidden]),
        );
        node.attributes
            .insert("mixture_selections".into(), Attribute::Int(selections));
        node
    }

    #[test]
    fn packed_swiglu_and_expert_mlp_preserve_neg_inf_gate_nan_single_and_multi_route() {
        let gate_w = encode_q8_0_constant_bank(2, 4, 32, 1.0, -2);
        let up_w = encode_q8_0_constant_bank(2, 4, 32, 0.5, 1);
        let down_w = encode_q8_0_constant_bank(2, 4, 32, 1.0, 1);

        // 1. PackedGroupedSwiGLU: single-route (tokens=1, selections=1) and
        // multi-route (tokens=2, selections=1) with finite `f32::MAX` input so
        // gate overflows to -inf while up remains finite.
        let swiglu = PackedSwiGLU::from_node(&make_swiglu_node(2, 4, 32)).unwrap();
        for tokens in [1usize, 2usize] {
            // Put `f32::MAX` only in lane 0 so gate = -2.0 * f32::MAX = -inf
            // while up = 0.5 * f32::MAX remains finite (~1.70e38).
            let mut x = vec![0.0f32; tokens * 32];
            for t in 0..tokens {
                x[t * 32] = f32::MAX;
            }
            let routes: Vec<i64> = (0..tokens as i64).collect();
            let mut y = vec![0.0f32; tokens * 4];
            let x_shape = [tokens, 32];
            let x_strides = [32, 1];
            let w_shape = [gate_w.len()];
            let w_strides = [1];
            let r_shape = [tokens, 1];
            let r_strides = [1, 1];
            let y_shape = [tokens, 1, 4];
            let y_strides = [4, 4, 1];
            let inputs = [
                TensorView::new(
                    DevicePtr(x.as_ptr().cast()),
                    DataType::Float32,
                    &x_shape,
                    &x_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(gate_w.as_ptr().cast()),
                    DataType::Uint8,
                    &w_shape,
                    &w_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(routes.as_ptr().cast()),
                    DataType::Int64,
                    &r_shape,
                    &r_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(up_w.as_ptr().cast()),
                    DataType::Uint8,
                    &w_shape,
                    &w_strides,
                    DeviceId::cpu(),
                ),
            ];
            let mut outputs = [TensorMut::new(
                DevicePtrMut(y.as_mut_ptr().cast()),
                DataType::Float32,
                &y_shape,
                &y_strides,
                DeviceId::cpu(),
            )];
            swiglu.execute(&inputs, &mut outputs).unwrap();
            assert!(
                y.iter().all(|v| v.is_nan()),
                "PackedGroupedSwiGLU(tokens={tokens}) must preserve NaN for -inf gate overflow, got {y:?}"
            );
        }

        // 2. PackedExpertMlp: tokens=1 and tokens=2 with hidden=32 so down_w is Q8_0-valid.
        let gate_mlp_w = encode_q8_0_constant_bank(2, 32, 32, 1.0, -2);
        let up_mlp_w = encode_q8_0_constant_bank(2, 32, 32, 0.5, 1);
        let mlp = PackedExpertMlp::from_node(&make_expert_mlp_node(2, 32, 32, 4, 1)).unwrap();
        for tokens in [1usize, 2usize] {
            let mut x = vec![0.0f32; tokens * 32];
            for t in 0..tokens {
                x[t * 32] = f32::MAX;
            }
            let routes: Vec<i64> = (0..tokens as i64).collect();
            let mix = vec![1.0f32; tokens];
            let mut y = vec![0.0f32; tokens * 4];
            let x_shape = [tokens, 32];
            let x_strides = [32, 1];
            let w_shape = [gate_mlp_w.len()];
            let w_strides = [1];
            let dw_shape = [down_w.len()];
            let r_shape = [tokens, 1];
            let r_strides = [1, 1];
            let y_shape = [tokens, 4];
            let y_strides = [4, 1];
            let inputs = [
                TensorView::new(
                    DevicePtr(x.as_ptr().cast()),
                    DataType::Float32,
                    &x_shape,
                    &x_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(gate_mlp_w.as_ptr().cast()),
                    DataType::Uint8,
                    &w_shape,
                    &w_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(routes.as_ptr().cast()),
                    DataType::Int64,
                    &r_shape,
                    &r_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(up_mlp_w.as_ptr().cast()),
                    DataType::Uint8,
                    &w_shape,
                    &w_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(down_w.as_ptr().cast()),
                    DataType::Uint8,
                    &dw_shape,
                    &w_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(mix.as_ptr().cast()),
                    DataType::Float32,
                    &r_shape,
                    &r_strides,
                    DeviceId::cpu(),
                ),
            ];
            let mut outputs = [TensorMut::new(
                DevicePtrMut(y.as_mut_ptr().cast()),
                DataType::Float32,
                &y_shape,
                &y_strides,
                DeviceId::cpu(),
            )];
            mlp.execute(&inputs, &mut outputs).unwrap();
            assert!(
                y.iter().all(|v| v.is_nan()),
                "PackedExpertMlp(tokens={tokens}) must preserve NaN for -inf gate overflow, got {y:?}"
            );
        }
    }

    #[test]
    fn dispatch_runs_mut_honors_explicit_rayon_pool_without_native_fanout() {
        for num_threads in [1usize, 2usize] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build()
                .unwrap();
            let mut buf = vec![0.0f32; 16];
            pool.install(|| {
                dispatch_runs_mut(&mut buf, 4, |first, slice| {
                    assert!(
                        !crate::task_runtime::in_task(),
                        "explicit Rayon pool ({num_threads} threads) must not dispatch to native task_runtime"
                    );
                    for (i, chunk) in slice.chunks_exact_mut(4).enumerate() {
                        chunk.fill((first + i + 1) as f32);
                    }
                });
            });
            assert_eq!(
                buf,
                vec![
                    1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0
                ]
            );
        }
    }

    #[test]
    fn cpu_fused_packed_moe_rejects_declared_integer_arithmetic() {
        for (name, layout, ok) in [("float32", 1, true), ("q8_0", 2, false), ("q8_k", 3, false)] {
            let mut swiglu = make_swiglu_node(2, 4, 32);
            swiglu.attributes.insert(
                onnx_runtime_ir::packed_arithmetic::ATTRIBUTE.into(),
                Attribute::String(name.as_bytes().to_vec()),
            );
            swiglu.attributes.insert(
                onnx_runtime_ir::packed_arithmetic::LAYOUT_ATTRIBUTE.into(),
                Attribute::Int(layout),
            );
            assert_eq!(
                PackedSwiGLUFactory
                    .unsupported_reason(&swiglu, 1, &[], &[])
                    .is_none(),
                ok,
                "PackedSwiGLU({name})"
            );
            assert_eq!(PackedSwiGLU::from_node(&swiglu).is_ok(), ok);

            let mut mlp = make_expert_mlp_node(2, 32, 32, 4, 1);
            mlp.attributes.insert(
                onnx_runtime_ir::packed_arithmetic::ATTRIBUTE.into(),
                Attribute::String(name.as_bytes().to_vec()),
            );
            mlp.attributes.insert(
                onnx_runtime_ir::packed_arithmetic::LAYOUT_ATTRIBUTE.into(),
                Attribute::Int(layout),
            );
            assert_eq!(
                PackedExpertMlpFactory
                    .unsupported_reason(&mlp, 1, &[], &[])
                    .is_none(),
                ok,
                "PackedExpertMlp({name})"
            );
            assert_eq!(PackedExpertMlp::from_node(&mlp).is_ok(), ok);
        }
    }
}
