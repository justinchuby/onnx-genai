//! Native CPU kernels for `PackedGroupedSwiGLU` and `PackedExpertMlp`.
//!
//! These execute `pkg.gguf::MulMatIdSwiGLU` and `pkg.gguf::PackedExpertMlp`
//! directly over packed GGUF expert banks across all 28 `Format::ALL` block
//! formats and all `{Float32, Float16, BFloat16}` activation/output dtypes,
//! without materializing dequantized expert weights.

use super::RouteSource;
use crate::kernels::{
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
use rayon::prelude::*;

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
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

        // Snapshot all activation rows into f32 once before branching serial/parallel.
        let mut acts = vec![0.0f32; unique_rows * l.k];
        if l.k > 0 {
            let rows = Rows::new(PACKED_SWIGLU_OP, "X", act)?;
            let mut scratch = vec![0.0f32; rows.scratch_len()];
            for (r, dst) in acts.chunks_exact_mut(l.k).enumerate() {
                dst.copy_from_slice(rows.get(r, &mut scratch)?);
            }
        } else {
            validate_float_host_storage(PACKED_SWIGLU_OP, "X", act)?;
        }

        let gate_bank = gate_prepared.read();
        let up_bank = up_prepared.read();
        let mut staged = vec![0.0f32; l.lanes];

        let compute_route = |route: usize, dst: &mut [f32]| {
            let expert = routes[route];
            if expert == usize::MAX {
                dst.fill(0.0);
                return;
            }
            if l.k == 0 {
                dst.fill(0.0);
                return;
            }
            let token = route / l.selections;
            let slot = (route % l.selections) % slots;
            let a_row = &acts[(token * slots + slot) * l.k..(token * slots + slot + 1) * l.k];
            let mut gate_out = vec![0.0f32; l.n];
            let mut up_out = vec![0.0f32; l.n];
            gate_bank.project_serial(expert * l.n, a_row, &mut gate_out);
            up_bank.project_serial(expert * l.n, a_row, &mut up_out);
            for ((d, g), u) in dst.iter_mut().zip(gate_out.iter()).zip(up_out.iter()) {
                *d = silu(*g) * *u;
            }
        };

        if l.routes > 1 && rayon::current_num_threads() > 1 {
            staged
                .par_chunks_exact_mut(l.n)
                .enumerate()
                .for_each(|(route, dst)| compute_route(route, dst));
        } else {
            for (route, dst) in staged.chunks_exact_mut(l.n).enumerate() {
                compute_route(route, dst);
            }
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

        // Snapshot X and mix rows into f32 once before branching serial/parallel.
        let mut acts = vec![0.0f32; tokens * self.depth];
        if self.depth > 0 {
            let rows = Rows::new(PACKED_EXPERT_MLP_OP, "X", act)?;
            let mut scratch = vec![0.0f32; rows.scratch_len()];
            for (t, dst) in acts.chunks_exact_mut(self.depth).enumerate() {
                dst.copy_from_slice(rows.get(t, &mut scratch)?);
            }
        } else {
            validate_float_host_storage(PACKED_EXPERT_MLP_OP, "X", act)?;
        }
        let mut weights = vec![0.0f32; tokens * self.selections];
        {
            let mix_rows = Rows::new(PACKED_EXPERT_MLP_OP, "mix", mix)?;
            let mut scratch = vec![0.0f32; mix_rows.scratch_len()];
            for (t, dst) in weights.chunks_exact_mut(self.selections).enumerate() {
                dst.copy_from_slice(mix_rows.get(t, &mut scratch)?);
            }
        }

        let gate_bank = gate_prepared.read();
        let up_bank = up_prepared.read();
        let down_bank = down_prepared.read();
        let mut staged = vec![0.0f32; tokens * self.width];

        let compute_token = |token: usize, out_row: &mut [f32]| {
            out_row.fill(0.0);
            if self.depth == 0 || self.hidden == 0 {
                return;
            }
            let a_row = &acts[token * self.depth..(token + 1) * self.depth];
            let mut gate_buf = vec![0.0f32; self.hidden];
            let mut up_buf = vec![0.0f32; self.hidden];
            let mut down_buf = vec![0.0f32; self.width];
            for s in 0..self.selections {
                let route = token * self.selections + s;
                let expert = routes[route];
                if expert == usize::MAX {
                    continue;
                }
                let weight = weights[route];
                if tokens == 1 {
                    gate_bank.project(expert * self.hidden, a_row, &mut gate_buf);
                    up_bank.project(expert * self.hidden, a_row, &mut up_buf);
                } else {
                    gate_bank.project_serial(expert * self.hidden, a_row, &mut gate_buf);
                    up_bank.project_serial(expert * self.hidden, a_row, &mut up_buf);
                }
                for (g, u) in gate_buf.iter_mut().zip(up_buf.iter()) {
                    *g = silu(*g) * *u;
                }
                if tokens == 1 {
                    down_bank.project(expert * self.width, &gate_buf, &mut down_buf);
                } else {
                    down_bank.project_serial(expert * self.width, &gate_buf, &mut down_buf);
                }
                for (acc, v) in out_row.iter_mut().zip(down_buf.iter()) {
                    *acc += *v * weight;
                }
            }
        };

        if tokens > 1 && rayon::current_num_threads() > 1 {
            staged
                .par_chunks_exact_mut(self.width)
                .enumerate()
                .for_each(|(token, out_row)| compute_token(token, out_row));
        } else {
            for (token, out_row) in staged.chunks_exact_mut(self.width).enumerate() {
                compute_token(token, out_row);
            }
        }

        crate::dtype::write_dense_f32_narrow(PACKED_EXPERT_MLP_OP, out, &staged)
            .map_err(|e| EpError::KernelFailed(format!("{PACKED_EXPERT_MLP_OP}: write Y: {e}")))
    }
}
