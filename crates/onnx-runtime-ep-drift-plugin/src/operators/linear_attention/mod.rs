mod shader;

use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, RUNTIME_DOMAIN, Shape, as_static_shape, checked_numel,
    linear_attention::{Heads, READOUT_OP, gate_error, has_trajectory},
};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

const OP: &str = "LinearAttention";

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    is_readout(node, opset)
        || node.op_type == OP
            && ((node.domain == "com.microsoft" && opset >= 1)
                || (node.is_default_domain() && opset >= 27))
}

fn is_readout(node: &Node, opset: u64) -> bool {
    node.domain == RUNTIME_DOMAIN && node.op_type == READOUT_OP && opset == 1
}

#[derive(Clone, Copy)]
struct Readout {
    epsilon: f32,
    sigmoid: bool,
    head_group: i32,
    gate_input_group: Option<i32>,
}

#[derive(Clone, Copy)]
struct Projection {
    columns: usize,
    depth: usize,
    blocks: usize,
    block_bytes: usize,
    row_bytes: usize,
    bytes: usize,
}

impl Projection {
    fn parse(attr: &onnx_runtime_ir::Attribute) -> Result<Self> {
        let Some([columns, depth]) = attr.as_ints() else {
            return Err(error("readout_projection requires [columns, depth]"));
        };
        let extent = |n| {
            usize::try_from(n)
                .ok()
                .filter(|&n| n > 0 && n <= i32::MAX as usize)
        };
        let (Some(columns), Some(depth)) = (extent(*columns), extent(*depth)) else {
            return Err(error(
                "readout projection dimensions must be positive INT32 extents",
            ));
        };
        let (block_width, block_bytes) = onnx_runtime_ir::dequantize_packed::Format::Q8_0.block();
        if !depth.is_multiple_of(block_width) {
            return Err(error("readout Q8_0 projection depth must be block aligned"));
        }
        let blocks = depth / block_width;
        let row_bytes = blocks * block_bytes;
        let bytes = columns
            .checked_mul(row_bytes)
            .filter(|&n| n <= 32 * 1024 * 1024)
            .ok_or_else(|| error("readout Q8_0 projection exceeds the packed matrix tile limit"))?;
        Ok(Self {
            columns,
            depth,
            blocks,
            block_bytes,
            row_bytes,
            bytes,
        })
    }
}

fn error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {OP}: {detail}"))
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

#[derive(Clone, Copy)]
pub(super) struct Spec {
    standard: bool,
    heads: Heads,
    scale: Option<f32>,
    decay: bool,
    beta: bool,
    past: bool,
    present: bool,
    trajectory: bool,
    window: usize,
    readout: Option<Readout>,
    projection: Option<Projection>,
    input_l2: [Option<f32>; 2],
    gates: GateInputs,
    convolution_qkv: Option<[usize; 3]>,
    qkv_convolution: Option<QkvConvolution>,
    input_projections: Option<InputProjections>,
    stream: Option<StreamProjection>,
}

#[derive(Clone, Copy)]
struct GateInputs {
    groups: [i32; 3],
    beta_sigmoid: bool,
    decay_softplus: bool,
}

#[derive(Clone, Copy)]
struct QkvConvolution {
    taps: i32,
    dilation: i32,
    history: i32,
    silu: bool,
    token_major: bool,
}

impl QkvConvolution {
    fn parse(attr: &onnx_runtime_ir::Attribute) -> Result<Self> {
        let Some([taps, dilation, silu, token_major]) = attr.as_ints() else {
            return Err(error(
                "qkv_convolution requires tap count, dilation, activation and source layout",
            ));
        };
        let history = onnx_runtime_ir::causal_conv_with_state::Dilation::from_value(*dilation)
            .and_then(|d| d.history(*taps))
            .map_err(error)?;
        let int = |n| i32::try_from(n).map_err(|_| error("QKV convolution exceeds INT32 geometry"));
        if history == 0 || !matches!(silu, 0 | 1) || !matches!(token_major, 0 | 1) {
            return Err(error(
                "QKV convolution requires nonempty history and none/SiLU activation",
            ));
        }
        Ok(Self {
            taps: int(*taps)?,
            dilation: int(*dilation)?,
            history: int(history)?,
            silu: *silu == 1,
            token_major: *token_major == 1,
        })
    }
}

#[derive(Clone, Copy)]
struct InputProjections {
    qkv: Projection,
    gate_columns: usize,
    gate_dtype: DataType,
}

impl InputProjections {
    fn parse(attr: &onnx_runtime_ir::Attribute) -> Result<Self> {
        let Some([depth, qkv_columns, gate_columns, dtype]) = attr.as_ints() else {
            return Err(error(
                "attention input projections require depth, QKV width, gate width and gate dtype",
            ));
        };
        let qkv = Projection::parse(&onnx_runtime_ir::Attribute::Ints(vec![
            *qkv_columns,
            *depth,
        ]))?;
        let gate_columns = usize::try_from(*gate_columns)
            .ok()
            .filter(|&n| n > 0 && n.is_multiple_of(2) && n <= i32::MAX as usize)
            .ok_or_else(|| error("gate projection must have two nonempty, equal column groups"))?;
        let gate_dtype = match *dtype {
            value if value == DataType::Float16 as i64 => DataType::Float16,
            value if value == DataType::BFloat16 as i64 => DataType::BFloat16,
            _ => {
                return Err(error(
                    "gate projection requires FP16 or BF16 weight storage",
                ));
            }
        };
        if gate_columns
            .checked_mul(qkv.depth)
            .and_then(|n| n.checked_mul(2))
            .is_none_or(|n| n > 32 * 1024 * 1024)
        {
            return Err(error("gate projection exceeds the packed tile limit"));
        }
        Ok(Self {
            qkv,
            gate_columns,
            gate_dtype,
        })
    }
}

#[derive(Clone, Copy)]
struct StreamProjection {
    up: Projection,
    down: Projection,
    start: usize,
    groups: usize,
    divisor: f32,
}

impl StreamProjection {
    fn parse(node: &Node) -> Result<Option<Self>> {
        use onnx_runtime_ir::Attribute;
        let Some(geometry) = node.attr("stream_mix_projection") else {
            return Ok(None);
        };
        let Some([depth, columns, start, middle, width, groups]) = geometry.as_ints() else {
            return Err(error("stream mixing requires six projection extents"));
        };
        let up = Projection::parse(&Attribute::Ints(vec![*columns, *depth]))?;
        let down = Projection::parse(&Attribute::Ints(vec![*width, *middle]))?;
        let start =
            usize::try_from(*start).map_err(|_| error("invalid stream projection slice"))?;
        let groups = usize::try_from(*groups)
            .ok()
            .filter(|&n| n > 1 && down.columns.is_multiple_of(n))
            .ok_or_else(|| error("invalid stream projection group count"))?;
        let divisor = node
            .attr("stream_mix_divisor")
            .and_then(Attribute::as_float)
            .filter(|x| x.is_finite() && *x != 0.0)
            .ok_or_else(|| error("stream projection requires a nonzero finite divisor"))?;
        if start
            .checked_add(down.depth)
            .is_none_or(|end| end > up.columns)
            || down.columns != up.depth
            || (up.bytes + down.bytes) > 32 * 1024 * 1024
        {
            return Err(error(
                "stream projection banks exceed their source or staging extent",
            ));
        }
        Ok(Some(Self {
            up,
            down,
            start,
            groups,
            divisor,
        }))
    }

    fn sources(
        self,
        rows: i32,
        base: usize,
        subgroup: bool,
        consume: impl FnOnce(
            crate::region::builder::StreamPrelude<'_>,
        ) -> Result<crate::drift::HostExecutable>,
    ) -> Result<crate::drift::HostExecutable> {
        use crate::packed_matmul::parallel::{sigmoid_mean_shader, slice_swish_shader};
        use crate::packed_matmul::{
            BLOCKS_PER_PARTIAL, MAX_PARTIALS, projection_shader, q8_bank,
            short_subgroup_projection, subgroup_projection_mean,
        };
        use crate::region::builder::{PackedProjectionStage, ProjectionOutputs, StreamPrelude};
        use onnx_runtime_ir::packed_matmul::SliceSwish;

        let project = |p: Projection, offset| q8_bank(p.block_bytes, p.row_bytes, offset, "column");
        let partials = |blocks: usize| blocks.div_ceil(BLOCKS_PER_PARTIAL).min(MAX_PARTIALS);
        let up_partials = partials(self.up.blocks);
        let down_partials = partials(self.down.blocks);
        let subgroup = subgroup && rows == 1;
        let up_subgroup = subgroup && up_partials > 1;
        let up_source = projection_shader(
            self.up.columns,
            self.up.blocks,
            up_partials,
            up_subgroup,
            &project(self.up, base),
        );
        let dot = project(self.down, base + self.up.bytes);
        let down_subgroup = subgroup && self.down.blocks >= 4;
        let down_source = if down_subgroup && self.down.blocks <= 8 {
            short_subgroup_projection(self.down.columns, self.down.blocks, &dot)
        } else {
            projection_shader(
                self.down.columns,
                self.down.blocks,
                down_partials,
                down_subgroup,
                &dot,
            )
        };
        let width = self.down.columns / self.groups;
        let shape = [1, 1, rows, width as i32];
        let tail;
        let outputs = if down_subgroup && self.down.blocks <= 8 && self.groups <= 4 {
            tail = subgroup_projection_mean(width, self.down.blocks, self.groups, &dot);
            ProjectionOutputs::SeparateWithSubgroupTail {
                shape,
                shader: &tail,
            }
        } else {
            tail = sigmoid_mean_shader(width, self.groups);
            ProjectionOutputs::SeparateWithTail {
                shape,
                shader: &tail,
            }
        };
        let gate = slice_swish_shader(&SliceSwish {
            start: self.start,
            width: self.down.depth,
            divisor: self.divisor,
            down_width: self.down.columns,
            down_dtype: DataType::Uint8,
            mean_groups: self.groups,
        });
        consume(StreamPrelude {
            activation: [1, 1, rows, self.up.depth as i32],
            projection: (if up_subgroup { 0 } else { up_partials as i32 }, &up_source),
            stage: PackedProjectionStage {
                bank_output: [1, 1, rows, self.up.columns as i32],
                gate_output: [1, 1, rows, self.down.depth as i32],
                down_output: [1, 1, rows, self.down.columns as i32],
                gate_shader: &gate,
                down: (
                    if down_subgroup {
                        0
                    } else {
                        down_partials as i32
                    },
                    &down_source,
                ),
                outputs,
            },
        })
    }
}

#[derive(Clone, Copy)]
struct SharedProjectionWeights {
    rates_offset: usize,
    output_offset: usize,
    bytes: usize,
    stream_offset: usize,
}

impl SharedProjectionWeights {
    fn new(
        input: InputProjections,
        output: Projection,
        stream: Option<StreamProjection>,
    ) -> Option<Self> {
        let rates_offset = input.qkv.bytes;
        let rates_bytes = input
            .gate_columns
            .checked_mul(input.qkv.depth)?
            .checked_mul(2)?;
        let output_offset = rates_offset.checked_add(rates_bytes)?;
        // The half and Q8 shaders load complete vectors at each bank boundary.
        if !rates_offset.is_multiple_of(16) || !output_offset.is_multiple_of(16) {
            return None;
        }
        let stream_offset = output_offset.checked_add(output.bytes)?;
        if stream.is_some_and(|stream| {
            !stream_offset.is_multiple_of(16) || !stream.up.bytes.is_multiple_of(16)
        }) {
            return None;
        }
        let bytes = stream_offset
            .checked_add(stream.map_or(0, |stream| stream.up.bytes + stream.down.bytes))?;
        (bytes <= i32::MAX as usize).then_some(Self {
            stream_offset,
            rates_offset,
            output_offset,
            bytes,
        })
    }
}

struct Geometry {
    output: [usize; 3],
    state: [usize; 4],
    window: usize,
    activation: DataType,
    state_type: DataType,
    descriptor: [i32; 15],
}

impl Geometry {
    fn state_shape(&self) -> Vec<usize> {
        let mut shape = Vec::with_capacity(5);
        if self.window != 0 {
            shape.push(self.window);
        }
        shape.extend(self.state);
        shape
    }

    fn trajectory_shape(&self) -> [usize; 5] {
        let [batch, heads, dk, dv] = self.state;
        [batch, self.output[1], heads, dk, dv]
    }
}

/// Fused post-readout GatedRMS epilogue (`RMSNorm(out) * sigmoid(gate)`)
/// executed inside the single-step tiled `LinearAttention` shader.
pub(crate) struct FusedGatedRms {
    pub scale: crate::drift::builder::Value,
    pub gate: crate::drift::builder::Value,
    pub gate_read: String,
    pub epsilon: f32,
}

/// Fused pre-recurrence single-step `CausalConvWithState` + SiLU + Q/K L2 norm
/// executed as a 3-simdgroup threadgroup prelude inside tiled `LinearAttention + GatedRms`.
pub(crate) struct FusedConv {
    pub x: crate::drift::builder::Value,
    pub w: crate::drift::builder::Value,
    pub past: crate::drift::builder::Value,
    pub channel_weights: bool,
    pub q_eps_bits: u32,
    pub k_eps_bits: u32,
}

pub(crate) struct FusedRecurrentGates {
    pub(crate) decay_softplus: Option<(crate::drift::builder::Value, crate::drift::builder::Value)>,
    pub(crate) beta_sigmoid: bool,
    pub(crate) gate_offsets: [i32; 2],
}

impl Spec {
    pub(super) fn parse(node: &Node, opset: u64) -> Result<Self> {
        let fused = is_readout(node, opset);
        let opset = if fused { 29 } else { opset };
        let standard = fused || node.is_default_domain();
        let slot = |index| node.inputs.get(index).is_some_and(Option::is_some);
        let output = |index| node.outputs.get(index).is_some_and(Option::is_some);
        let present = output(1);
        let convolution_qkv = node
            .attr("convolution_qkv_widths")
            .map(|attr| {
                let Some([q, k, v]) = attr.as_ints() else {
                    return Err(error(
                        "convolution_qkv_widths requires three positive widths",
                    ));
                };
                let width = |value| {
                    usize::try_from(value)
                        .ok()
                        .filter(|&n| n > 0 && n <= i32::MAX as usize)
                        .ok_or_else(|| {
                            error("convolution QKV widths must be positive INT32 extents")
                        })
                };
                Ok([width(*q)?, width(*k)?, width(*v)?])
            })
            .transpose()?;
        let qkv_convolution = node
            .attr("qkv_convolution")
            .map(QkvConvolution::parse)
            .transpose()?;
        let input_projections = node
            .attr("attention_input_projections")
            .map(InputProjections::parse)
            .transpose()?;
        if input_projections.is_some() && !qkv_convolution.is_some_and(|conv| conv.token_major) {
            return Err(error(
                "input projections require token-major QKV convolution",
            ));
        }
        let stream = StreamProjection::parse(node)?;
        let trajectory = output(2) && (qkv_convolution.is_none() || output(3) && stream.is_none());
        let projected = node.attr("readout_projection").is_some();
        let decay_softplus = match node.attr("decay_softplus") {
            None => false,
            Some(value) if fused && slot(4) && value.as_int() == Some(1) => true,
            _ => {
                return Err(error(
                    "decay_softplus requires a log decay operand and value 1",
                ));
            }
        };
        if !(fused || matches(node, opset))
            || if fused {
                let arity = if input_projections.is_some() {
                    15
                } else if qkv_convolution.is_some() {
                    13
                } else if decay_softplus {
                    11
                } else {
                    8 + usize::from(projected)
                };
                node.inputs.len() != arity + 2 * usize::from(stream.is_some())
                    || !slot(6)
                    || !slot(7)
                    || slot(8) != projected
                    || (decay_softplus && !(slot(9) && slot(10)))
                    || (input_projections.is_some() && !(slot(13) && slot(14)))
                    || (qkv_convolution.is_some()
                        && (convolution_qkv.is_none() || !(slot(11) && slot(12) && output(2))))
            } else {
                node.inputs.len() > 6
            }
            || !(slot(0) && output(0))
            || slot(1) != convolution_qkv.is_none()
            || slot(2) != convolution_qkv.is_none()
            || node.outputs.len()
                > if qkv_convolution.is_some() {
                    4
                } else if standard && has_trajectory(opset) {
                    3
                } else {
                    2
                }
            || (standard && !present)
        {
            return Err(error(
                "bind query, key, and value, optional state/decay/beta, and valid output slots",
            ));
        }
        if let Some(stream) = stream {
            let (Some(input), Some(projection)) = (
                input_projections,
                node.attr("readout_projection")
                    .map(Projection::parse)
                    .transpose()?,
            ) else {
                return Err(error(
                    "stream mixing requires projected attention and readout",
                ));
            };
            if !fused
                || !slot(15)
                || !slot(16)
                || !output(3)
                || stream.down.columns / stream.groups != input.qkv.depth
                || SharedProjectionWeights::new(input, projection, Some(stream)).is_none()
            {
                return Err(error(
                    "stream projection does not fit the projected attention ports",
                ));
            }
        }
        for name in node.attributes.keys() {
            match name.as_str() {
                "q_num_heads" | "kv_num_heads" | "update_rule" | "scale" => {}
                "state_window" if !standard => {}
                "readout_epsilon"
                | "readout_gate"
                | "readout_head_group"
                | "readout_gate_input_group"
                | "readout_projection"
                | "query_l2_epsilon"
                | "key_l2_epsilon"
                | "gate_input_head_groups"
                | "beta_sigmoid"
                | "decay_softplus"
                | "convolution_qkv_widths"
                | "qkv_convolution"
                | "attention_input_projections"
                | "stream_mix_projection"
                | "stream_mix_divisor"
                    if fused => {}
                "v_num_heads" if standard && has_trajectory(opset) => {}
                _ => return Err(error(format_args!("unsupported attribute {name}"))),
            }
        }
        let rule = match node.attr("update_rule") {
            None => "gated_delta",
            Some(attr) => attr
                .as_str()
                .ok_or_else(|| error("update_rule must be a string"))?,
        };
        let (needs_decay, needs_beta) = match rule {
            "linear" => (false, false),
            "gated" => (true, false),
            "delta" => (false, true),
            "gated_delta" => (true, true),
            _ => return Err(error(format_args!("unsupported update_rule {rule:?}"))),
        };
        if standard {
            if let Some(detail) = gate_error(rule, slot(4), slot(5)) {
                return Err(error(detail));
            }
        } else if (needs_decay && !slot(4)) || (needs_beta && !slot(5)) {
            return Err(error(format_args!(
                "update_rule {rule:?} requires its decay/beta inputs"
            )));
        }
        let window = match node.attr("state_window") {
            None => 0,
            Some(attr) => attr
                .as_int()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| error("state_window must be a nonnegative integer"))?,
        };
        let scale = match node.attr("scale") {
            None => None,
            Some(attr) => {
                let value = attr
                    .as_float()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| error("scale must be finite FP32"))?;
                (value != 0.0).then_some(value)
            }
        };
        let heads = Heads::from_node(node, standard.then_some(opset)).map_err(error)?;
        let readout = if fused {
            let epsilon = node
                .attr("readout_epsilon")
                .and_then(|v| v.as_float())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| error("readout epsilon must be finite and nonnegative"))?;
            let sigmoid = match node.attr("readout_gate").and_then(|v| v.as_int()) {
                Some(0) => false,
                Some(1) => true,
                _ => return Err(error("readout gate must select Swish or Sigmoid")),
            };
            let head_group = match node.attr("readout_head_group") {
                None => 1,
                Some(value) => value
                    .as_int()
                    .and_then(|n| i32::try_from(n).ok())
                    .filter(|&n| n > 1 && heads.output.is_multiple_of(n as usize))
                    .ok_or_else(|| error("readout head group must divide the output head count"))?,
            };
            let gate_input_group = node
                .attr("readout_gate_input_group")
                .map(|value| {
                    value
                        .as_int()
                        .and_then(|n| i32::try_from(n).ok())
                        .filter(|&n| n > 0 && heads.output.is_multiple_of(n as usize))
                        .ok_or_else(|| error("gate input group must divide the readout head count"))
                })
                .transpose()?;
            Some(Readout {
                epsilon,
                sigmoid,
                head_group,
                gate_input_group,
            })
        } else {
            None
        };
        let input_l2 = ["query_l2_epsilon", "key_l2_epsilon"].map(|name| {
            node.attr(name)
                .map(|value| {
                    value
                        .as_float()
                        .filter(|epsilon| epsilon.is_finite() && *epsilon > 0.0)
                        .ok_or_else(|| error(format_args!("{name} must be finite and positive")))
                })
                .transpose()
        });
        let [query_l2, key_l2] = input_l2;
        let groups = match node.attr("gate_input_head_groups") {
            None => [1; 3],
            Some(attribute) => {
                let Some([value, decay, beta]) = attribute.as_ints() else {
                    return Err(error(
                        "gate_input_head_groups requires value, decay and beta factors",
                    ));
                };
                let group = |n| {
                    i32::try_from(n)
                        .ok()
                        .filter(|&n| n > 0 && heads.state.is_multiple_of(n as usize))
                        .ok_or_else(|| {
                            error("gate input head group must divide the state head count")
                        })
                };
                [group(*value)?, group(*decay)?, group(*beta)?]
            }
        };
        let beta_sigmoid = match node.attr("beta_sigmoid") {
            None => false,
            Some(attribute) if attribute.as_int() == Some(1) && slot(5) => true,
            _ => return Err(error("beta_sigmoid requires a beta operand and value 1")),
        };
        Ok(Self {
            standard,
            heads,
            scale,
            decay: needs_decay,
            beta: needs_beta,
            past: slot(3),
            present,
            trajectory,
            window,
            readout,
            input_l2: [query_l2?, key_l2?],
            convolution_qkv,
            input_projections,
            stream,
            qkv_convolution,
            gates: GateInputs {
                groups,
                beta_sigmoid,
                decay_softplus,
            },
            projection: node
                .attr("readout_projection")
                .map(Projection::parse)
                .transpose()?,
        })
    }

    pub(super) fn validate(&self, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
        let actuator = dtypes.first().copied().unwrap_or(DataType::Undefined);
        for (slot, rank, required) in [
            (0, 3, true),
            (1, 3, self.convolution_qkv.is_none()),
            (2, 3, self.convolution_qkv.is_none()),
            (3, if self.window > 0 { 5 } else { 4 }, self.past),
            (4, 3, self.decay),
            (5, 3, self.beta),
        ] {
            if required
                && (shapes.get(slot).is_none_or(|s| s.len() != rank)
                    || dtypes.get(slot).is_none_or(|&dtype| {
                        storage(dtype).is_none()
                            || (dtype != actuator && !(slot == 3 && self.standard))
                    }))
            {
                return Err(error(format_args!(
                    "input {slot} must have rank {rank} and a compatible float dtype"
                )));
            }
        }
        if let Some(readout) = self.readout
            && (actuator != DataType::Float32
                || shapes.get(6).is_none_or(|shape| shape.len() != 1)
                || shapes.get(7).is_none_or(|shape| {
                    shape.len()
                        != if readout.gate_input_group.is_some() {
                            3
                        } else {
                            4
                        }
                })
                || dtypes.get(6..8) != Some(&[DataType::Float32; 2]))
        {
            return Err(error(
                "readout requires FP32 attention, vector scale and rank-four gate",
            ));
        }
        if let Some(projection) = self.projection
            && (dtypes.get(8) != Some(&DataType::Uint8)
                || !matches!(shapes.get(8).map(|s| s.as_slice()), Some([dim]) if dim.as_static() == Some(projection.bytes)))
        {
            return Err(error(
                "readout projection needs a packed UINT8 weight vector",
            ));
        }
        if self.gates.decay_softplus
            && (dtypes.get(9..11) != Some(&[DataType::Float32; 2])
                || !matches!(shapes.get(9..11), Some([bias, multiplier])
                    if [bias, multiplier].iter().all(|shape| **shape == [onnx_runtime_ir::Dim::Static(self.heads.state)]))
                || (self.input_projections.is_none()
                    && !matches!(shapes.get(4).and_then(|shape| shape.last()), Some(dim)
                    if dim.as_static() == Some(self.heads.state))))
        {
            return Err(error(
                "Softplus decay requires FP32 bias and multiplier vectors matching the state heads",
            ));
        }
        if let Some(conv) = self.qkv_convolution {
            let channels = self
                .convolution_qkv
                .and_then(|widths| widths.into_iter().try_fold(0usize, usize::checked_add));
            if dtypes.get(11..13) != Some(&[DataType::Float32; 2])
                || !matches!(shapes.get(11).map(|shape| shape.as_slice()), Some([c, group @ .., taps])
                    if c.as_static() == channels
                        && matches!(group, [] | [onnx_runtime_ir::Dim::Static(1)])
                        && taps.as_static() == Some(conv.taps as usize))
                || !matches!(shapes.get(12).map(|shape| shape.as_slice()), Some([_, c, history])
                    if c.as_static() == channels && history.as_static() == Some(conv.history as usize))
            {
                return Err(error(
                    "QKV convolution weight or history shape differs from its source",
                ));
            }
        }
        if let Some(p) = self.input_projections {
            let dims = |slot| shapes.get(slot).map(|shape: &Shape| shape.as_slice());
            if shapes[0][2].as_static()
                != Some(self.stream.map_or(p.qkv.depth, |stream| stream.up.depth))
                || dtypes.get(13..15) != Some(&[DataType::Uint8, p.gate_dtype])
                || !matches!(dims(13), Some([bytes]) if bytes.as_static() == Some(p.qkv.bytes))
                || !matches!(dims(14), Some([n, k]) if n.as_static() == Some(p.gate_columns) && k.as_static() == Some(p.qkv.depth))
                || p.gate_columns / 2 != self.heads.state
            {
                return Err(error(
                    "attention input projection weights or head count disagree with metadata",
                ));
            }
        }
        if let Some(stream) = self.stream
            && (dtypes.get(15..17) != Some(&[DataType::Uint8; 2])
                || shapes.get(15).map(Vec::as_slice)
                    != Some(&[onnx_runtime_ir::Dim::Static(stream.up.bytes)])
                || shapes.get(16).map(Vec::as_slice)
                    != Some(&[onnx_runtime_ir::Dim::Static(stream.down.bytes)]))
        {
            return Err(error(
                "stream mixing requires two packed UINT8 weight banks",
            ));
        }
        let mut ranks: Vec<_> = shapes.iter().map(|shape| as_static_shape(shape)).collect();
        if let Some(widths) = self.convolution_qkv
            && let Some(raw) = ranks[0].take()
        {
            for (slot, shape) in qkv_shapes(
                &if self.input_projections.is_some() {
                    vec![raw[0], raw[1], widths.into_iter().sum()]
                } else {
                    raw
                },
                widths,
                self.qkv_convolution.is_some_and(|conv| conv.token_major),
            )?
            .into_iter()
            .enumerate()
            {
                ranks[slot] = Some(shape.to_vec());
            }
        }
        if self.input_projections.is_some()
            && let Some(q) = ranks[0].as_ref()
        {
            let gate_shape = vec![q[0], q[1], self.heads.state];
            ranks[4] = Some(gate_shape.clone());
            ranks[5] = Some(gate_shape);
        }
        let used: Vec<_> = (0..6)
            .map(|i| i < 3 || [self.past, self.decay, self.beta][i - 3])
            .collect();
        if used
            .iter()
            .enumerate()
            .all(|(i, required)| !required || ranks.get(i).is_some_and(Option::is_some))
        {
            let concrete = |slot| {
                ranks
                    .get(slot)
                    .and_then(|shape: &Option<Vec<usize>>| shape.as_deref())
            };
            let [Some(q), Some(k), Some(v)] = [concrete(0), concrete(1), concrete(2)] else {
                return Err(error("missing query/key/value shapes"));
            };
            let state_type = if self.past { dtypes[3] } else { actuator };
            self.geometry(
                q,
                k,
                v,
                concrete(3),
                concrete(4),
                concrete(5),
                actuator,
                state_type,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn geometry(
        &self,
        q: &[usize],
        k: &[usize],
        v: &[usize],
        past: Option<&[usize]>,
        decay: Option<&[usize]>,
        beta: Option<&[usize]>,
        activation: DataType,
        state_type: DataType,
    ) -> Result<Geometry> {
        let (&[batch, seq, q_hidden], &[kb, kt, k_hidden], &[vb, vt, v_hidden]) = (q, k, v) else {
            return Err(error(format_args!(
                "expected [B,T,hidden] for query/key/value, got {q:?}, {k:?}, {v:?}"
            )));
        };
        let heads = self.heads;
        if [kb, kt] != [batch, seq]
            || [vb, vt] != [batch, seq]
            || !q_hidden.is_multiple_of(heads.query)
            || !v_hidden.is_multiple_of(heads.state)
            || (self.trajectory && v_hidden == 0)
        {
            return Err(error(format_args!(
                "incompatible query/key/value dimensions {q:?}, {k:?}, {v:?} for {heads:?}"
            )));
        }
        let dk = q_hidden / heads.query;
        let dv = v_hidden / heads.state;
        let packed_keys = heads
            .packed_key_heads(k_hidden, dk, self.standard)
            .map_err(error)?;
        let output_hidden = heads
            .output
            .checked_mul(dv)
            .ok_or_else(|| error("output extent overflow"))?;
        let mut state = vec![batch, heads.state, dk, dv];
        if self.window != 0 {
            state.insert(0, self.window);
        }
        if self.past && past != Some(&state) {
            return Err(error(format_args!(
                "past_state must have shape {state:?}, got {past:?}"
            )));
        }
        let decay_mode = if self.decay {
            match decay {
                Some(&[b, t, width]) if [b, t] == [batch, seq] && width == heads.state => 1,
                Some(&[b, t, width])
                    if [b, t] == [batch, seq] && heads.state.checked_mul(dk) == Some(width) =>
                {
                    2
                }
                _ => {
                    return Err(error(format_args!(
                        "decay must have shape [B,T,Hstate] or [B,T,Hstate*Dk], got {decay:?}"
                    )));
                }
            }
        } else {
            0
        };
        let beta_mode = if self.beta {
            match beta {
                Some(&[b, t, 1]) if [b, t] == [batch, seq] => 1,
                Some(&[b, t, width]) if [b, t] == [batch, seq] && width == heads.state => 2,
                _ => {
                    return Err(error(format_args!(
                        "beta must have shape [B,T,1] or [B,T,Hstate], got {beta:?}"
                    )));
                }
            }
        } else {
            0
        };
        let cap = (i32::MAX - 3) as usize;
        let padded = |n: usize| n.checked_add(3).map(|p| p / 4 * 4).unwrap_or(usize::MAX);
        let state_batches = batch.saturating_mul(self.window.max(1));
        let products = [
            [batch, seq, heads.query, padded(dk)],
            [batch, seq, packed_keys, padded(dk)],
            [batch, seq, heads.state, padded(dv)],
            [batch, seq, heads.output, padded(dv)],
            [state_batches, heads.state, dk, padded(dv)],
            [
                batch,
                seq,
                heads.state,
                padded(if decay_mode == 2 { dk } else { 1 }),
            ],
            [batch, seq, if beta_mode == 2 { heads.state } else { 1 }, 4],
        ];
        if [
            batch,
            seq,
            heads.query,
            packed_keys,
            heads.state,
            dk,
            dv,
            self.window,
        ]
        .iter()
        .any(|&n| n > cap)
            || seq.checked_add(self.window).is_none_or(|n| n > cap)
            || products
                .iter()
                .any(|dims| checked_numel(dims).is_none_or(|n| n > cap))
            || (self.trajectory
                && checked_numel(&[batch, seq, heads.state, dk, padded(dv)])
                    .is_none_or(|n| n > cap))
        {
            return Err(error("tensor geometry exceeds the GPU indexing range"));
        }
        let activation_storage =
            storage(activation).ok_or_else(|| error("unsupported query dtype"))?;
        let state_storage =
            storage(state_type).ok_or_else(|| error("unsupported recurrent state dtype"))?;
        Ok(Geometry {
            output: [batch, seq, output_hidden],
            state: [batch, heads.state, dk, dv],
            window: self.window,
            activation,
            state_type,
            descriptor: [
                batch as i32,
                seq as i32,
                heads.query as i32,
                packed_keys as i32,
                heads.state as i32,
                dk as i32,
                dv as i32,
                decay_mode,
                beta_mode,
                i32::from(self.past),
                i32::from(self.present),
                i32::from(self.trajectory),
                self.window as i32,
                activation_storage,
                state_storage,
            ],
        })
    }

    /// Add the recurrent kernel and its state outputs to the enclosing graph.
    /// Dense FP32 bytes can be bound directly in this layout for both the
    /// single-token kernel and the `prefill_simd_sum` multi-token kernel
    /// (`key_width == 128`, `window == 0`, `!trajectory`), without a spatial
    /// reshape or host copy.
    pub(crate) fn supports_prefill_simd_sum(&self, state: &[usize]) -> bool {
        let &[_, _, key_width, value_width] = state else {
            return false;
        };
        let query_group = (self.heads.query / self.heads.state).max(1);
        query_group == 1
            && !self.trajectory
            && self.window == 0
            && self.decay
            && self.beta
            && key_width == 128
            && value_width > 0
            && value_width.is_multiple_of(4)
            && !state.contains(&0)
    }

    pub(crate) fn graph_state_wire(
        &self,
        query: &[usize],
        state: &[usize],
        subgroup: bool,
    ) -> Option<[i32; 4]> {
        let &[_, seq, _] = query else {
            return None;
        };
        let &[_, _, _, width] = state else {
            return None;
        };
        if self.window != 0 || !width.is_multiple_of(4) || state.contains(&0) {
            return None;
        }
        if seq != 1 && !(subgroup && seq > 1 && self.supports_prefill_simd_sum(state)) {
            return None;
        }
        let elements = onnx_runtime_ir::checked_numel(state)?;
        Some([1, 1, 1, i32::try_from(elements).ok()?])
    }

    pub(crate) fn admits_value_head_view(&self, groups: i32, channels: i32) -> bool {
        self.gates.groups[0] == 1
            && groups
                .checked_mul(channels)
                .and_then(|heads| usize::try_from(heads).ok())
                == Some(self.heads.state)
    }

    pub(crate) fn scalar_gate_heads(&self, slot: usize) -> Option<usize> {
        match slot {
            4 if self.decay => Some(self.heads.state),
            5 if self.beta && self.heads.state > 1 => Some(self.heads.state),
            _ => None,
        }
    }

    pub(crate) fn supports_valid_tokens_fusion(&self) -> bool {
        !self.trajectory && self.window == 0 && self.decay && self.beta
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_graph(
        &self,
        builder: &mut crate::drift::builder::Builder,
        inputs: &[Option<crate::drift::builder::Value>],
        shapes: &[Vec<usize>],
        outputs: &[(Vec<usize>, crate::drift::builder::Tensor)],
        gate_transposes: [Option<[i32; 2]>; 2],
        value_view: Option<([i32; 3], bool)>,
        fused_gates: Option<FusedRecurrentGates>,
        fused_gated_rms: Option<FusedGatedRms>,
        fused_conv: Option<FusedConv>,
        valid_tokens: Option<&crate::drift::builder::Value>,
        subgroup: bool,
    ) -> Result<Vec<crate::drift::builder::Value>> {
        use crate::drift::builder::{Scalar, Tensor};

        if self.readout.is_some()
            || self.convolution_qkv.is_some()
            || self.input_l2.iter().any(Option::is_some)
            || self.gates.decay_softplus
        {
            return Err(error(
                "whole-graph recurrence requires explicit Q, K, V and gate tensors",
            ));
        }
        let [q, k, v, ..] = shapes else {
            return Err(error(
                "whole-graph recurrence requires query, key and value shapes",
            ));
        };
        let shape = |slot| shapes.get(slot).map(Vec::as_slice);
        let geom = self.geometry(
            q,
            k,
            v,
            if self.past { shape(3) } else { None },
            if self.decay { shape(4) } else { None },
            if self.beta { shape(5) } else { None },
            DataType::Float32,
            DataType::Float32,
        )?;
        if geom.descriptor[..7].contains(&0) {
            return Err(error(
                "whole-graph recurrence requires positive input and state extents",
            ));
        }
        let mut expected = vec![geom.output.to_vec()];
        if self.present {
            expected.push(geom.state_shape());
        }
        if self.trajectory {
            expected.push(geom.trajectory_shape().to_vec());
        }
        if !expected.iter().eq(outputs.iter().map(|(shape, _)| shape)) {
            return Err(error(format!(
                "expected recurrent outputs with shapes {expected:?}"
            )));
        }
        let scale = self
            .scale
            .unwrap_or_else(|| 1.0 / (geom.state[2] as f32).sqrt());
        let [batch, sequence, _, _, heads, _, _, decay, beta, ..] = geom.descriptor;
        let gate_offsets = fused_gates.as_ref().map_or([0, 0], |f| f.gate_offsets);
        let gate_storage = |slot: usize, scalar_per_head: bool| -> Result<Option<_>> {
            let Some(value) = inputs
                .get(slot)
                .and_then(Option::as_ref)
                .filter(|_| scalar_per_head)
            else {
                return Ok(None);
            };
            let tokens = batch
                .checked_mul(sequence)
                .ok_or_else(|| error("gate row count overflows"))?;
            let transpose = gate_transposes[slot - 4];
            let channel_offset = gate_offsets[slot - 4];
            let stored = value.storage_view()?;
            let shape = stored.shape();
            if (transpose.is_some() || channel_offset != 0 || fused_gates.is_some())
                && shape[0] == 1
                && shape[1] == 1
                && shape[2] == tokens
                && shape[3] >= channel_offset + heads
            {
                return Ok(Some((
                    stored,
                    shader::GateStorage {
                        shape,
                        transpose,
                        tokens_in_width: true,
                        channel_offset,
                    },
                )));
            }
            if let [1, rows, groups, channels] = shape
                && rows == tokens
                && channels > 1
                && groups.checked_mul(channels) == Some(heads)
                && channel_offset == 0
            {
                return Ok(Some((
                    stored,
                    shader::GateStorage {
                        shape,
                        transpose,
                        tokens_in_width: false,
                        channel_offset: 0,
                    },
                )));
            }
            if transpose.is_some() || channel_offset != 0 {
                return Err(error(
                    "transposed or sliced scalar gate storage does not match recurrence geometry",
                ));
            }
            Ok(None)
        };
        let decay_storage = gate_storage(4, decay == 1)?;
        let beta_storage = gate_storage(5, beta == 2)?;
        let mut gates = self.gates;
        let decay_params = if let Some(fused) = fused_gates {
            gates.beta_sigmoid = fused.beta_sigmoid;
            if let Some((dt_bias, decay_mult)) = fused.decay_softplus {
                gates.decay_softplus = true;
                Some((dt_bias, decay_mult))
            } else {
                None
            }
        } else {
            None
        };
        let mut flat_value = false;
        if let Some(([groups, channels, width], flat)) = value_view {
            if batch != 1
                || sequence != 1
                || geom.descriptor[6] != width
                || groups.checked_mul(channels) != Some(heads)
                || gates.groups[0] != 1
            {
                return Err(error(
                    "recurrent value head view disagrees with attention geometry",
                ));
            }
            gates.groups[0] = groups;
            flat_value = flat;
        }
        let rms_shader = fused_gated_rms
            .as_ref()
            .map(|gr| shader::FusedGatedRmsShader {
                gate_shape: gr.gate.shape(),
                gate_read: gr.gate_read.clone(),
                epsilon: gr.epsilon,
            });
        let conv_shader = fused_conv.as_ref().map(|fc| shader::FusedConvShader {
            x_shape: fc.x.shape(),
            w_shape: fc.w.shape(),
            past_shape: fc.past.shape(),
            channel_weights: fc.channel_weights,
            q_eps_bits: fc.q_eps_bits,
            k_eps_bits: fc.k_eps_bits,
        });
        let wg_needed = if rms_shader.is_some() {
            512
        } else {
            shader::TILED_STATE_WORKGROUP
        };
        let valid_tokens_active = valid_tokens.is_some() && sequence > 1;
        let program = shader::recurrent_program_with_gate_storage(
            geom.descriptor,
            scale,
            gates,
            [&decay_storage, &beta_storage].map(|gate| gate.as_ref().map(|(_, storage)| *storage)),
            flat_value,
            subgroup && builder.supports_x_workgroup(wg_needed)?,
            rms_shader,
            conv_shader,
            valid_tokens_active,
        )?;
        let enabled = [true, true, true, self.past, self.decay, self.beta];
        let mut input_values: Vec<Result<&crate::drift::builder::Value>> = enabled
            .into_iter()
            .enumerate()
            .filter(|&(_, enabled)| enabled)
            .map(|(slot, _)| {
                if let Some(ref fc) = fused_conv {
                    match slot {
                        0 => return Ok(&fc.x),
                        1 => return Ok(&fc.w),
                        2 => return Ok(&fc.past),
                        _ => {}
                    }
                }
                let storage = match slot {
                    4 => decay_storage.as_ref().map(|(value, _)| value),
                    5 => beta_storage.as_ref().map(|(value, _)| value),
                    _ => None,
                };
                storage
                    .or_else(|| inputs.get(slot).and_then(Option::as_ref))
                    .ok_or_else(|| error(format!("missing recurrent input slot {slot}")))
            })
            .collect();
        if let Some((ref dt_bias, ref decay_mult)) = decay_params {
            input_values.push(Ok(dt_bias));
            input_values.push(Ok(decay_mult));
        }
        if let Some(ref gr) = fused_gated_rms {
            input_values.push(Ok(&gr.scale));
            input_values.push(Ok(&gr.gate));
        }
        if let Some(vt) = valid_tokens.filter(|_| valid_tokens_active) {
            input_values.push(Ok(vt));
        }
        let bindings = input_values
            .into_iter()
            .zip(&program.inputs)
            .map(|(value, port)| Ok((port.name, builder.reshape(value?, port.shape)?)))
            .collect::<Result<Vec<_>>>()?;
        let sources = bindings
            .iter()
            .map(|(name, value)| (*name, value))
            .collect::<Vec<_>>();
        let targets = program
            .outputs
            .iter()
            .map(|port| Ok((port.name, Tensor::new(port.shape, Scalar::F32)?)))
            .collect::<Result<Vec<_>>>()?;
        // SAFETY: geometry validates all recurrence dimensions and port extents.
        // A thread owns one batch/head and value slice for the full sequence.
        let values = unsafe {
            builder.shader(
                &program.source,
                &sources,
                &targets,
                Some(program.grid.map(|n| n as u32)),
                program.workgroup,
            )
        }?;
        let mut out: Vec<_> = values
            .iter()
            .zip(outputs)
            .map(|(value, (_, target))| builder.reshape(value, target.shape()))
            .collect::<Result<_>>()?;
        if fused_conv.is_some() {
            out.push(values.last().expect("fused conv present output").clone());
        }
        Ok(out)
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        let shared_weights = self.stream.and_then(|stream| {
            self.input_projections
                .zip(self.projection)
                .and_then(|(input, output)| {
                    SharedProjectionWeights::new(input, output, Some(stream))
                })
        });
        Box::new(LinearAttention {
            spec: self,
            backend,
            cache: Mutex::new([None, None]),
            immutable_weights: false,
            shared_weights,
        })
    }
}

fn qkv_shapes(source: &[usize], widths: [usize; 3], token_major: bool) -> Result<[[usize; 3]; 3]> {
    let &[batch, second, third] = source else {
        return Err(error(
            "convolution QKV requires shape [batch, channels, tokens]",
        ));
    };
    let (channels, tokens) = if token_major {
        (third, second)
    } else {
        (second, third)
    };
    if widths.into_iter().try_fold(0usize, usize::checked_add) != Some(channels) {
        return Err(error(
            "convolution source channels must equal packed QKV widths",
        ));
    }
    Ok(widths.map(|width| [batch, tokens, width]))
}

struct LinearAttention {
    spec: Spec,
    backend: Arc<Backend>,
    cache: Mutex<[Option<CompiledAttention>; 2]>,
    immutable_weights: bool,
    shared_weights: Option<SharedProjectionWeights>,
}

struct CompiledAttention {
    dimensions: [i32; 15],
    graph: DeviceGraph,
    resident_weights: Option<usize>,
}

impl Kernel for LinearAttention {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.immutable_weights = constants.get(8) == Some(&true);
        if self.spec.stream.is_some() {
            self.immutable_weights &= constants.get(13..17) == Some(&[true; 4]);
            return;
        }
        self.shared_weights = if self.immutable_weights
            && constants.get(13..15) == Some(&[true, true])
            && self.backend.supports_filled_run()
        {
            self.spec
                .input_projections
                .zip(self.spec.projection)
                .and_then(|(input, output)| SharedProjectionWeights::new(input, output, None))
        } else {
            None
        };
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [q, ..] = inputs else {
            return Err(error("bind query, key, and value"));
        };
        let input = |slot| {
            inputs
                .get(slot)
                .filter(|view: &&TensorView| !view.is_absent())
        };
        let unpacked_shapes;
        let (k, v) = (input(1), input(2));
        let [q_shape, k_shape, v_shape] = if let Some(widths) = self.spec.convolution_qkv {
            unpacked_shapes = qkv_shapes(
                &if let Some(projections) = self.spec.input_projections {
                    if !matches!(q.shape, [_, _, depth] if *depth == self.spec.stream.map_or(projections.qkv.depth, |stream| stream.up.depth))
                    {
                        return Err(error(
                            "input projection activation requires matching [B,T,K]",
                        ));
                    }
                    vec![q.shape[0], q.shape[1], widths.into_iter().sum()]
                } else {
                    q.shape.to_vec()
                },
                widths,
                self.spec
                    .qkv_convolution
                    .is_some_and(|conv| conv.token_major),
            )?;
            unpacked_shapes.each_ref().map(|shape| shape.as_slice())
        } else {
            let [Some(k), Some(v)] = [k, v] else {
                return Err(error("bind separate key and value inputs"));
            };
            [q.shape, k.shape, v.shape]
        };
        let (past, decay, beta) = (
            input(3),
            input(4).filter(|_| self.spec.decay),
            input(5).filter(|_| self.spec.beta),
        );
        let [y, state_outputs @ ..] = outputs else {
            return Err(error("bind output"));
        };
        let state_type = past.map_or(q.dtype, |view| view.dtype);
        if y.is_absent()
            || self.spec.past != past.is_some()
            || self.spec.present != state_outputs.first().is_some_and(|s| !s.is_absent())
            || (self.spec.qkv_convolution.is_none()
                && self.spec.trajectory != state_outputs.get(1).is_some_and(|s| !s.is_absent()))
            || (!self.spec.standard && q.dtype != state_type)
        {
            return Err(error(
                "runtime bindings disagree with recurrent state operands",
            ));
        }
        let projected_gate = [q_shape[0], q_shape[1], self.spec.heads.state];
        let gates_shape = self
            .spec
            .input_projections
            .map(|_| projected_gate.as_slice());
        let geom = self.spec.geometry(
            q_shape,
            k_shape,
            v_shape,
            past.map(|v| v.shape),
            gates_shape.or_else(|| decay.map(|v| v.shape)),
            gates_shape.or_else(|| beta.map(|v| v.shape)),
            q.dtype,
            state_type,
        )?;
        let readout_inputs = if let Some(readout) = self.spec.readout {
            let [Some(scale), Some(gate)] = [input(6), input(7)] else {
                return Err(error("readout is missing scale or gate"));
            };
            let [batch, seq, hidden] = geom.output;
            let width = geom.state[3];
            if q.dtype != DataType::Float32
                || scale.shape != [width]
                || self.spec.input_projections.is_none()
                    && if readout.gate_input_group.is_some() {
                        gate.shape != [batch, seq, hidden]
                    } else {
                        gate.shape != [batch, seq, self.spec.heads.output, width]
                    }
            {
                return Err(error(
                    "readout scale and gate do not match the computed output heads",
                ));
            }
            [Some(scale), Some(gate)]
        } else {
            [None, None]
        };
        let decay_inputs = if self.spec.gates.decay_softplus {
            let [Some(bias), Some(multiplier)] = [input(9), input(10)] else {
                return Err(error("bind Softplus decay bias and multiplier"));
            };
            if geom.descriptor[7] != 1
                || bias.shape != [self.spec.heads.state]
                || multiplier.shape != [self.spec.heads.state]
            {
                return Err(error(
                    "Softplus decay requires one bias and multiplier per state head",
                ));
            }
            [Some(bias), Some(multiplier)]
        } else {
            [None, None]
        };
        let convolution = if let Some(spec) = self.spec.qkv_convolution {
            let [Some(weight), Some(history)] = [input(11), input(12)] else {
                return Err(error("bind convolution weight and history"));
            };
            let [batch, channels, tokens] = [
                q.shape[0],
                self.spec
                    .convolution_qkv
                    .expect("convolution requires QKV widths")
                    .into_iter()
                    .sum(),
                q_shape[1],
            ];
            let history_shape = [batch, channels, spec.history as usize];
            let history_bytes = onnx_runtime_ir::checked_numel(&history_shape)
                .and_then(|elements| elements.checked_mul(4));
            if !matches!(weight.shape, [c, group @ .., taps] if *c == channels
                && matches!(group, [] | [1]) && *taps == spec.taps as usize)
                || history.shape != history_shape
                || history_bytes != Some(history.byte_size())
                || tokens
                    .checked_add(spec.history as usize)
                    .is_none_or(|total| total > i32::MAX as usize)
                || !(channels
                    .checked_mul(spec.taps as usize)
                    .is_some_and(|n| n <= i32::MAX as usize)
                    && history_bytes.is_some_and(|n| n / 4 <= i32::MAX as usize))
            {
                return Err(error(
                    "QKV convolution weight or history does not match the runtime input and GPU index bounds",
                ));
            }
            Some((weight, history, history_shape))
        } else {
            None
        };
        let input_banks = if let Some(p) = self.spec.input_projections {
            let [Some(qkv), Some(gates)] = [input(13), input(14)] else {
                return Err(error("bind QKV and beta/alpha projection weights"));
            };
            if qkv.dtype != DataType::Uint8
                || qkv.shape != [p.qkv.bytes]
                || gates.dtype != p.gate_dtype
                || gates.shape != [p.gate_columns, p.qkv.depth]
            {
                return Err(error(
                    "attention input projection weights differ from metadata",
                ));
            }
            [Some(qkv), Some(gates)]
        } else {
            [None, None]
        };
        let external_gates = self.spec.input_projections.is_none();
        let mut sources = Vec::with_capacity(10);
        let mut shared_bank_bytes = Vec::with_capacity(3);
        for view in [
            Some(q),
            input_banks[0],
            input_banks[1],
            convolution.map(|(weight, _, _)| weight),
            convolution.map(|(_, history, _)| history),
            k,
            v,
            past,
            decay.filter(|_| external_gates),
            beta.filter(|_| external_gates),
            decay_inputs[0],
            decay_inputs[1],
            readout_inputs[0],
            readout_inputs[1].filter(|_| external_gates),
        ]
        .into_iter()
        .flatten()
        {
            let expected = if input_banks[0].is_some_and(|bank| std::ptr::eq(bank, view)) {
                DataType::Uint8
            } else if input_banks[1].is_some_and(|bank| std::ptr::eq(bank, view)) {
                self.spec
                    .input_projections
                    .expect("gate projection is configured")
                    .gate_dtype
            } else if past.is_some_and(|p| std::ptr::eq(p, view)) {
                state_type
            } else {
                q.dtype
            };
            if view.dtype != expected
                || view.is_absent()
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
            {
                return Err(error(format_args!(
                    "bind a contiguous host input of type {expected:?}"
                )));
            }
            view.validate()?;
            // SAFETY: validated input spans the entire dense host byte range.
            let bytes =
                unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), view.byte_size()) };
            if self.shared_weights.is_some()
                && input_banks
                    .iter()
                    .flatten()
                    .any(|bank| std::ptr::eq(*bank, view))
            {
                shared_bank_bytes.push(bytes);
            } else {
                sources.push(WordInput::new(bytes));
            }
        }
        let weights = if let Some(projection) = self.spec.projection {
            let view = input(8).ok_or_else(|| error("bind readout projection weights"))?;
            if geom.output[2] != projection.depth
                || view.shape != [projection.bytes]
                || view.dtype != DataType::Uint8
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
            {
                return Err(error(
                    "readout output width or packed UINT8 projection weights disagree with metadata",
                ));
            }
            view.validate()?;
            // SAFETY: the validated host view spans the complete packed bank.
            Some(unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), view.byte_size()) })
        } else {
            None
        };
        if self.shared_weights.is_some()
            && let Some(output) = weights
        {
            shared_bank_bytes.push(output);
        }
        if let Some(stream) = self.spec.stream {
            for (slot, expected) in [(15, stream.up.bytes), (16, stream.down.bytes)] {
                let view = input(slot).ok_or_else(|| error("bind stream projection weights"))?;
                if view.dtype != DataType::Uint8
                    || view.shape != [expected]
                    || !view.is_contiguous()
                    || !view.device.is_host_accessible()
                {
                    return Err(error(
                        "stream projection bank differs from packed weight metadata",
                    ));
                }
                view.validate()?;
                // SAFETY: the dense validated bank spans the complete packed input.
                shared_bank_bytes
                    .push(unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), expected) });
            }
        }
        let mut output_shape = geom.output;
        if let Some(projection) = self.spec.projection {
            output_shape[2] = projection.columns;
        }
        let validate_output = |view: &TensorMut, dtype: DataType, shape: &[usize]| -> Result<()> {
            if view.dtype != dtype
                || view.shape != shape
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
            {
                return Err(error(format_args!(
                    "output requires contiguous host {dtype:?} and shape {shape:?}, got {:?} {:?}",
                    view.dtype, view.shape
                )));
            }
            view.validate()?;
            Ok(())
        };
        validate_output(y, geom.activation, &output_shape)?;
        if let Some(state) = state_outputs.first().filter(|s| !s.is_absent()) {
            validate_output(state, geom.state_type, &geom.state_shape())?;
        }
        if let Some(states) = state_outputs
            .get(1)
            .filter(|s| self.spec.trajectory && !s.is_absent())
        {
            validate_output(states, geom.state_type, &geom.trajectory_shape())?;
        }
        if let Some((_, history, shape)) = convolution {
            let present = state_outputs
                .get_mut(1 + usize::from(self.spec.trajectory))
                .ok_or_else(|| error("bind present convolution history"))?;
            validate_output(present, DataType::Float32, &shape)?;
            if self.spec.input_projections.is_none() || geom.output[1] == 0 {
                super::causal_conv::copy_history(
                    q,
                    Some(history),
                    present,
                    [shape[0], shape[1], q_shape[1], shape[2]],
                    self.spec
                        .qkv_convolution
                        .is_some_and(|conv| conv.token_major),
                );
            }
        }
        if let Some(stream) = self.spec.stream {
            let [batch, sequence, _] = geom.output;
            let injection = state_outputs
                .get(2)
                .ok_or_else(|| error("bind stream injection output"))?;
            validate_output(
                injection,
                DataType::Float32,
                &[batch, sequence, stream.up.columns],
            )?;
        }
        let [batch, seq, hidden] = geom.output;
        if batch == 0 || hidden == 0 {
            return Ok(());
        }
        if seq == 0 {
            if let Some(state) = state_outputs.first_mut().filter(|s| !s.is_absent()) {
                let dst = state.data_ptr_mut::<u8>();
                // SAFETY: the validated dense state bindings have identical extents.
                unsafe {
                    if let Some(initial) = past {
                        std::ptr::copy(initial.data_ptr::<u8>(), dst, state.byte_size());
                    } else {
                        std::ptr::write_bytes(dst, 0, state.byte_size());
                    }
                }
            }
            return Ok(());
        }
        let mut compiled = self
            .cache
            .lock()
            .map_err(|_| error("compiled graph lock is poisoned; recreate the session"))?;
        let compiled = &mut compiled
            [usize::from(seq == 1 && self.immutable_weights && self.backend.supports_filled_run())];
        let mut failure = [0; 1024];
        if compiled
            .as_ref()
            .is_none_or(|entry| entry.dimensions != geom.descriptor)
        {
            let scale = self
                .spec
                .scale
                .unwrap_or_else(|| 1.0 / (geom.state[2] as f32).sqrt());
            let handle = shader::compile(
                &self.backend.builder_api,
                geom.descriptor,
                scale,
                self.spec.readout,
                self.spec.projection,
                self.spec.input_l2,
                self.spec.gates,
                self.spec.convolution_qkv,
                self.spec.qkv_convolution,
                self.spec.input_projections,
                self.shared_weights,
                self.spec.stream,
            )?;
            *compiled = Some(CompiledAttention {
                dimensions: geom.descriptor,
                graph: DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
                resident_weights: None,
            });
        }
        let entry = compiled.as_mut().expect("attention graph was compiled");
        let graph = &entry.graph;
        let mut source_ptrs = sources
            .iter()
            .map(|src| src.as_ptr().cast())
            .collect::<Vec<_>>();
        let weight_port = if self.shared_weights.is_some() {
            source_ptrs.insert(1, std::ptr::null());
            1
        } else {
            let index = source_ptrs.len();
            if weights.is_some() {
                source_ptrs.push(std::ptr::null());
            }
            index
        };
        let banks = if self.shared_weights.is_some() {
            shared_bank_bytes.as_slice()
        } else {
            weights.as_slice()
        };
        let mut destinations = vec![(y.data_ptr_mut::<u8>(), y.byte_size())];
        destinations.extend(
            state_outputs
                .iter_mut()
                .take(
                    1 + usize::from(self.spec.trajectory)
                        + usize::from(self.spec.input_projections.is_some())
                        + usize::from(self.spec.stream.is_some()),
                )
                .filter(|s| !s.is_absent())
                .map(|s| (s.data_ptr_mut::<u8>(), s.byte_size())),
        );
        stage_outputs(
            &destinations,
            &mut Vec::with_capacity(destinations.len()),
            &mut |target| {
                let one_bank;
                let combined;
                if !banks.is_empty() {
                    if self.immutable_weights && self.backend.supports_filled_run() {
                        let mut fill = super::packed_matmul::FillWeights {
                            banks,
                            resident: &mut entry.resident_weights,
                        };
                        // SAFETY: pointers and callback borrow the live bindings for the synchronous run.
                        let status = unsafe {
                            graph.handle.run_filled(
                                &source_ptrs,
                                target,
                                weight_port,
                                Some(super::packed_matmul::fill_weights),
                                (&mut fill as *mut super::packed_matmul::FillWeights<'_>).cast(),
                                &mut failure,
                            )
                        };
                        match status {
                            0 => return Ok(()),
                            2 => {}
                            _ => return Err(diagnostic("run projected LinearAttention", &failure)),
                        }
                    }
                    if let [bank] = banks {
                        one_bank = WordInput::new(bank);
                        source_ptrs[weight_port] = one_bank.as_ptr().cast();
                    } else {
                        let bytes: usize = banks.iter().map(|bank| bank.len()).sum();
                        combined = {
                            let mut words = vec![0u32; bytes.div_ceil(4)];
                            // SAFETY: initialized words span the concatenation and any padding.
                            let target = unsafe {
                                std::slice::from_raw_parts_mut(
                                    words.as_mut_ptr().cast::<u8>(),
                                    words.len() * 4,
                                )
                            };
                            super::packed_matmul::copy_banks(banks, target);
                            words
                        };
                        source_ptrs[weight_port] = combined.as_ptr().cast();
                    }
                }
                // SAFETY: staged pointers cover the live ABI tensor ports and the call is synchronous.
                let code = unsafe { graph.handle.run(&source_ptrs, target, &mut failure) };
                if code == 0 {
                    Ok(())
                } else {
                    Err(diagnostic("run LinearAttention", &failure))
                }
            },
        )
    }
}

pub(super) fn stage_outputs(
    buffers: &[(*mut u8, usize)],
    pointers: &mut Vec<*mut c_void>,
    run: &mut impl FnMut(&[*mut c_void]) -> Result<()>,
) -> Result<()> {
    let Some((&(ptr, bytes), remaining)) = buffers.split_first() else {
        return run(pointers);
    };
    // SAFETY: the caller validated the writable host tensor and keeps its owner alive.
    unsafe {
        with_word_output(ptr, bytes, |word| {
            pointers.push(word.cast());
            let result = stage_outputs(remaining, pointers, run);
            pointers.pop();
            result
        })
    }
}
