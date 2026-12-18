//! Selected-expert MLP composition. Source binding and architecture selection
//! belong to the caller; every forward wires opaque values, never SSA names.
use super::{Activation, Linear, invalid, read_parameter};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use nxrt_ir::{Attribute, DataType};

#[derive(Clone, Copy, Debug)]
pub enum SelectedNormalization {
    None,
    Sum { floor: f32 },
}
#[derive(Clone, Copy, Debug)]
pub struct Routing {
    pub selected: usize,
    pub normalization: SelectedNormalization,
    pub output_scale: f32,
}
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub enum RouterScore {
    Softmax,
    Sigmoid,
    /// Select TopK from `logits + selection_bias` (logit space), then compute
    /// mixture weights via `sigmoid(logits)` at the selected expert IDs (Bienenelfe1 / Kolibri1).
    SigmoidLogitBias,
    /// Select TopK from raw logits (plus optional selection bias), then apply
    /// Softmax only over the selected K logits.
    TopKSoftmax,
}
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertGroupScoring {
    /// DeepSeek-V3 / R1 `noaux_tc` (sigmoid): sum top-2 scores per group.
    TopK2Sum,
    /// DeepSeek-V2 group-limited routing (softmax): max score per group.
    Max,
}
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertGroupRouting {
    pub groups: usize,
    pub selected_groups: usize,
    pub scoring: ExpertGroupScoring,
}
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertWeightPlacement {
    #[default]
    Output,
    Input,
}
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub enum ExpertActivation {
    Gated(Activation),
    Plain(Activation),
    /// `relu(limit * tanh(x / limit))^2`.
    PlainReluSquaredTanh {
        limit: f32,
    },
    /// Clamped SwiGLU (`gpt-oss`): `clip(gate, max=limit) * sigmoid(alpha * clip(gate, max=limit)) * (clip(up, -limit, limit) + up_offset)`.
    ClampedSwiglu {
        alpha: f32,
        limit: f32,
        up_offset: f32,
    },
    /// SwiGLU clamp (`maple`, `step35`):
    /// - `clamp_after_silu = false` (`ggml_swiglu_clamp`, Maple): `silu(min(gate, limit)) * clamp(up, -limit, limit)`
    /// - `clamp_after_silu = true` (Step3.5): `min(silu(gate), limit) * clamp(up, -limit, limit)`
    SwigluClamp {
        limit: f32,
        clamp_after_silu: bool,
    },
}
/// One original expert-major projection bank, with no gate/up concatenation.
#[derive(Clone)]
pub struct ExpertLinear {
    bank: Parameter,
    bias: Option<Parameter>,
    scale: Option<Parameter>,
}
impl ExpertLinear {
    pub fn new(bank: Parameter) -> Result<Self> {
        Self::with_bias_and_scale(bank, None, None)
    }
    pub fn with_bias(bank: Parameter, bias: Option<Parameter>) -> Result<Self> {
        Self::with_bias_and_scale(bank, bias, None)
    }
    pub(crate) fn with_bias_and_scale(
        bank: Parameter,
        bias: Option<Parameter>,
        scale: Option<Parameter>,
    ) -> Result<Self> {
        bank.validate_geometry()?;
        let t = bank.binding();
        if t.logical_shape.len() != 3
            || t.logical_shape.contains(&0)
            || t.logical_shape.iter().any(|&n| i64::try_from(n).is_err())
        {
            return Err(invalid(format!(
                "expert bank {:?} requires positive [experts,output,input] dimensions fitting INT64",
                t.name
            )));
        }
        if t.packed_format.is_some() {
            if t.storage_dtype != DataType::Uint8 {
                return Err(invalid(format!(
                    "packed expert bank {:?} must retain original UINT8 source storage",
                    t.name
                )));
            }
        } else if !matches!(
            t.storage_dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(invalid(format!(
                "expert bank {:?} has unsupported plain source dtype {:?}; supply a floating bank or declared packed format",
                t.name, t.storage_dtype
            )));
        }
        if let Some(bias) = &bias {
            bias.validate_geometry()?;
            let expected = [t.logical_shape[0], t.logical_shape[1]];
            if bias.binding().logical_shape != expected {
                return Err(invalid(format!(
                    "expert bias {:?} has shape {:?}, expected [experts,output] = {expected:?}",
                    bias.binding().name,
                    bias.binding().logical_shape
                )));
            }
        }
        if let Some(scale) = &scale {
            scale.validate_geometry()?;
            let experts = t.logical_shape[0];
            let s = scale.binding().logical_shape.as_slice();
            if s != [experts] && s != [experts, 1] && s != [1, experts] {
                return Err(invalid(format!(
                    "expert scale {:?} has shape {s:?}, expected [{experts}], [{experts}, 1], or [1, {experts}]",
                    scale.binding().name
                )));
            }
        }
        Ok(Self { bank, bias, scale })
    }
    pub fn experts(&self) -> usize {
        self.bank.binding().logical_shape[0]
    }
    pub fn input_width(&self) -> usize {
        self.bank.binding().logical_shape[2]
    }
    pub fn output_width(&self) -> usize {
        self.bank.binding().logical_shape[1]
    }
}
impl Module for ExpertLinear {
    type Inputs = (Value, Value);
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, (input, ids): Self::Inputs) -> Result<Value> {
        op.type_info(&input)?;
        op.type_info(&ids)?;
        // Declare model arithmetic with the canonical standard operators.
        // The EP optimizer owns packed selected-expert fusion eligibility.
        let bank = read_parameter(op, &self.bank, DataType::Float32)?;
        let mut out = op.onnx(
            "GroupedMatMul",
            &[(&input).into(), (&bank).into(), (&ids).into()],
            &[("transB", Attribute::Int(1))],
        )?;
        if let Some(scale) = &self.scale {
            let mut table = read_parameter(op, scale, DataType::Float32)?;
            if scale.binding().logical_shape.len() != 1 {
                table = op.reshape_to(&table, &[self.experts() as i64])?;
            }
            let gathered = op.onnx(
                "Gather",
                &[(&table).into(), (&ids).into()],
                &[("axis", Attribute::Int(0))],
            )?;
            let gathered = op.onnx("Unsqueeze", &[(&gathered).into(), Input::Ints(&[-1])], &[])?;
            out = op.mul(&out, &gathered)?;
        }
        match &self.bias {
            None => Ok(out),
            Some(bias) => {
                let table = read_parameter(op, bias, DataType::Float32)?;
                let gathered = op.onnx(
                    "Gather",
                    &[(&table).into(), (&ids).into()],
                    &[("axis", Attribute::Int(0))],
                )?;
                op.add(&out, &gathered)
            }
        }
    }
}

/// Gate/up projections retain original source geometry. Concatenation is split
/// after the selected-expert multiplication, never by repacking source bytes.
#[derive(Clone)]
pub struct ExpertGateUp {
    projections: GateUpKind,
}
#[derive(Clone)]
enum GateUpKind {
    Separate {
        gate: ExpertLinear,
        up: ExpertLinear,
    },
    Concatenated {
        bank: ExpertLinear,
        intermediate: usize,
    },
    Plain {
        up: ExpertLinear,
    },
}
pub struct GateUpValues {
    pub gate: Value,
    pub up: Value,
}
impl ExpertGateUp {
    pub fn separate(gate: ExpertLinear, up: ExpertLinear) -> Result<Self> {
        if (gate.experts(), gate.input_width(), gate.output_width())
            != (up.experts(), up.input_width(), up.output_width())
        {
            return Err(invalid(
                "separate expert gate/up banks require matching [experts,intermediate,input] geometry",
            ));
        }
        Ok(Self {
            projections: GateUpKind::Separate { gate, up },
        })
    }
    pub fn concatenated(bank: ExpertLinear, intermediate: usize) -> Result<Self> {
        if intermediate == 0 || intermediate.checked_mul(2) != Some(bank.output_width()) {
            return Err(invalid(
                "concatenated expert gate/up requires original [experts,2*intermediate,input] bank and positive intermediate",
            ));
        }
        Ok(Self {
            projections: GateUpKind::Concatenated { bank, intermediate },
        })
    }
    pub fn plain(up: ExpertLinear) -> Self {
        Self {
            projections: GateUpKind::Plain { up },
        }
    }
    fn is_plain(&self) -> bool {
        matches!(self.projections, GateUpKind::Plain { .. })
    }
    fn bank(&self) -> &ExpertLinear {
        match &self.projections {
            GateUpKind::Separate { gate, .. } => gate,
            GateUpKind::Concatenated { bank, .. } => bank,
            GateUpKind::Plain { up } => up,
        }
    }
    pub fn experts(&self) -> usize {
        self.bank().experts()
    }
    pub fn input_width(&self) -> usize {
        self.bank().input_width()
    }
    pub fn intermediate_width(&self) -> usize {
        match &self.projections {
            GateUpKind::Separate { gate, .. } => gate.output_width(),
            GateUpKind::Concatenated { intermediate, .. } => *intermediate,
            GateUpKind::Plain { up } => up.output_width(),
        }
    }
}
impl Module for ExpertGateUp {
    type Inputs = (Value, Value);
    type Outputs = GateUpValues;
    fn forward(&self, op: &mut OpBuilder<'_>, (input, ids): Self::Inputs) -> Result<Self::Outputs> {
        op.type_info(&input)?;
        op.type_info(&ids)?;
        match &self.projections {
            GateUpKind::Separate { gate, up } => Ok(GateUpValues {
                gate: gate.forward(op, (input.clone(), ids.clone()))?,
                up: up.forward(op, (input, ids))?,
            }),
            GateUpKind::Concatenated { bank, intermediate } => {
                let combined = bank.forward(op, (input, ids))?;
                let mut parts =
                    super::split_last(op, &combined, &[*intermediate, *intermediate])?.into_iter();
                Ok(GateUpValues {
                    gate: parts
                        .next()
                        .ok_or_else(|| invalid("missing expert gate activation slice"))?,
                    up: parts
                        .next()
                        .ok_or_else(|| invalid("missing expert up activation slice"))?,
                })
            }
            GateUpKind::Plain { up } => {
                let val = up.forward(op, (input, ids))?;
                Ok(GateUpValues {
                    gate: val.clone(),
                    up: val,
                })
            }
        }
    }
}

/// Full softmax → top-k → optional selected-probability renormalization, then
/// independent selected gate/up/down banks and a weighted sum. F32 computation
/// is explicit; source bank encoding and decoder KV precision are independent.
#[derive(Clone)]
pub struct RoutedMlp {
    router: Linear,
    gate_up: ExpertGateUp,
    down: ExpertLinear,
    activation: ExpertActivation,
    routing: Routing,
    score: RouterScore,
    selection_bias: Option<Parameter>,
    group_routing: Option<ExpertGroupRouting>,
    weight_placement: ExpertWeightPlacement,
    latent_down: Option<Linear>,
    latent_up: Option<Linear>,
    latent_output_norm: Option<(Parameter, f32)>,
}
impl RoutedMlp {
    /// Actual hidden width shared by router input and routed output.
    pub fn hidden_width(&self) -> usize {
        self.router.input_width()
    }
    pub fn new(
        router: Linear,
        gate_up: ExpertGateUp,
        down: ExpertLinear,
        activation: Activation,
        routing: Routing,
    ) -> Result<Self> {
        Self::with_selection(
            router,
            gate_up,
            down,
            activation,
            routing,
            RouterScore::Softmax,
            None,
        )
    }

    pub(crate) fn with_selection(
        router: Linear,
        gate_up: ExpertGateUp,
        down: ExpertLinear,
        activation: Activation,
        routing: Routing,
        score: RouterScore,
        selection_bias: Option<Parameter>,
    ) -> Result<Self> {
        let expert_act = if gate_up.is_plain() {
            ExpertActivation::Plain(activation)
        } else {
            ExpertActivation::Gated(activation)
        };
        Self::with_options(
            router,
            gate_up,
            down,
            expert_act,
            routing,
            score,
            selection_bias,
        )
    }

    pub(crate) fn with_options(
        router: Linear,
        gate_up: ExpertGateUp,
        down: ExpertLinear,
        activation: ExpertActivation,
        routing: Routing,
        score: RouterScore,
        selection_bias: Option<Parameter>,
    ) -> Result<Self> {
        Self::with_full_options(
            router,
            gate_up,
            down,
            activation,
            routing,
            score,
            selection_bias,
            None,
            ExpertWeightPlacement::Output,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_full_options(
        router: Linear,
        gate_up: ExpertGateUp,
        down: ExpertLinear,
        activation: ExpertActivation,
        routing: Routing,
        score: RouterScore,
        selection_bias: Option<Parameter>,
        group_routing: Option<ExpertGroupRouting>,
        weight_placement: ExpertWeightPlacement,
        latent_down: Option<Linear>,
        latent_up: Option<Linear>,
    ) -> Result<Self> {
        let experts = gate_up.experts();
        if let ExpertActivation::PlainReluSquaredTanh { limit } = activation
            && (!limit.is_finite() || limit <= 0.0 || !gate_up.is_plain())
        {
            return Err(invalid(
                "tanh-bounded squared ReLU needs a positive finite limit and an ungated expert up projection",
            ));
        }
        let latent_in_ok = match &latent_down {
            Some(ld) => {
                ld.dtype == DataType::Float32
                    && ld.input_width() == router.input_width()
                    && ld.output_width() == gate_up.input_width()
            }
            None => router.input_width() == gate_up.input_width(),
        };
        let latent_out_ok = match &latent_up {
            Some(lu) => {
                lu.dtype == DataType::Float32
                    && lu.input_width() == down.output_width()
                    && lu.output_width() == router.input_width()
            }
            None => down.output_width() == router.input_width(),
        };
        let latent_ok = latent_in_ok && latent_out_ok;
        if router.dtype != DataType::Float32
            || routing.selected == 0
            || routing.selected > experts
            || router.output_width() != experts
            || down.experts() != experts
            || down.input_width() != gate_up.intermediate_width()
            || !latent_ok
        {
            return Err(invalid(
                "routed MLP requires F32 router [experts,hidden], matching gate/up [experts,intermediate,expert_in], down [experts,expert_out,intermediate], matching optional latent down/up projections, and selected count in 1..=experts",
            ));
        }
        if !routing.output_scale.is_finite()
            || routing.output_scale <= 0.
            || matches!(routing.normalization,SelectedNormalization::Sum{floor} if !floor.is_finite() || floor<=0.)
        {
            return Err(invalid(
                "routed MLP output scale and selected normalization floor must be finite positive values",
            ));
        }
        if let Some(bias) = &selection_bias {
            bias.validate_geometry()?;
            if bias.binding().logical_shape != [experts] {
                return Err(invalid(format!(
                    "router selection bias {:?} must have one value per expert [{experts}], got {:?}; retain the original expert ordering",
                    bias.binding().name,
                    bias.binding().logical_shape,
                )));
            }
        }
        if let Some(gr) = group_routing {
            if gr.groups == 0
                || gr.selected_groups == 0
                || gr.selected_groups > gr.groups
                || !experts.is_multiple_of(gr.groups)
            {
                return Err(invalid(format!(
                    "expert group routing requires groups > 0 dividing expert count {experts} and 1 <= selected_groups <= groups, got {gr:?}"
                )));
            }
            let max_selectable = gr.selected_groups * (experts / gr.groups);
            if routing.selected > max_selectable {
                return Err(invalid(format!(
                    "selected expert count {} exceeds group-limited capacity {max_selectable} ({} groups * {} experts/group)",
                    routing.selected,
                    gr.selected_groups,
                    experts / gr.groups,
                )));
            }
        }
        Ok(Self {
            router,
            gate_up,
            down,
            activation,
            routing,
            score,
            selection_bias,
            group_routing,
            weight_placement,
            latent_down,
            latent_up,
            latent_output_norm: None,
        })
    }

    pub(crate) fn with_latent_output_norm(
        mut self,
        scale: Parameter,
        epsilon: f32,
    ) -> Result<Self> {
        scale.validate_geometry()?;
        if !epsilon.is_finite()
            || epsilon <= 0.0
            || scale.binding().logical_shape != [self.down.output_width()]
        {
            return Err(invalid(
                "routed latent output RMS scale must match expert-down width and epsilon must be positive",
            ));
        }
        self.latent_output_norm = Some((scale, epsilon));
        Ok(self)
    }

    fn apply_group_mask(&self, op: &mut OpBuilder<'_>, scores: Value) -> Result<Value> {
        let Some(gr) = self.group_routing else {
            return Ok(scores);
        };
        if gr.groups <= 1 || gr.selected_groups >= gr.groups {
            return Ok(scores);
        }
        let experts = self.gate_up.experts();
        let group_size = experts / gr.groups;
        let grouped = op.reshape_to(&scores, &[-1, gr.groups as i64, group_size as i64])?;
        let group_scores = match gr.scoring {
            ExpertGroupScoring::TopK2Sum if group_size >= 2 => {
                // DeepSeek-V3/R1 noaux_tc: sum top-2 scores per group.
                let top2 = op.onnx_multi(
                    "TopK",
                    2,
                    &[Input::Value(&grouped), Input::Ints(&[2])],
                    &[
                        ("axis", Attribute::Int(-1)),
                        ("largest", Attribute::Int(1)),
                        ("sorted", Attribute::Int(1)),
                    ],
                )?;
                let [top2_vals, _]: [Value; 2] = top2
                    .try_into()
                    .map_err(|_| invalid("canonical TopK must return values and IDs"))?;
                op.onnx(
                    "ReduceSum",
                    &[Input::Value(&top2_vals), Input::Ints(&[-1])],
                    &[("keepdims", Attribute::Int(0))],
                )?
            }
            ExpertGroupScoring::Max | ExpertGroupScoring::TopK2Sum => {
                // DeepSeek-V2 group-limited routing: max score per group.
                op.onnx(
                    "ReduceMax",
                    &[Input::Value(&grouped), Input::Ints(&[-1])],
                    &[("keepdims", Attribute::Int(0))],
                )?
            }
        };
        let top_groups = op.onnx_multi(
            "TopK",
            2,
            &[
                Input::Value(&group_scores),
                Input::Ints(&[gr.selected_groups as i64]),
            ],
            &[
                ("axis", Attribute::Int(-1)),
                ("largest", Attribute::Int(1)),
                ("sorted", Attribute::Int(1)),
            ],
        )?;
        let [top_group_vals, top_group_idx]: [Value; 2] = top_groups
            .try_into()
            .map_err(|_| invalid("canonical TopK must return values and IDs"))?;
        let zeros = op.onnx("Mul", &[Input::Value(&group_scores), Input::F32(0.0)], &[])?;
        let zero_updates = op.onnx(
            "Mul",
            &[Input::Value(&top_group_vals), Input::F32(0.0)],
            &[],
        )?;
        let ones = op.onnx("Add", &[Input::Value(&zero_updates), Input::F32(1.0)], &[])?;
        let mask = op.onnx(
            "ScatterElements",
            &[
                Input::Value(&zeros),
                Input::Value(&top_group_idx),
                Input::Value(&ones),
            ],
            &[("axis", Attribute::Int(1))],
        )?;
        let mask_3d = op.onnx("Unsqueeze", &[Input::Value(&mask), Input::Ints(&[-1])], &[])?;
        let keep = op.onnx("Greater", &[Input::Value(&mask_3d), Input::F32(0.5)], &[])?;
        let masked_3d = op.onnx(
            "Where",
            &[
                Input::Value(&keep),
                Input::Value(&grouped),
                Input::F32(f32::NEG_INFINITY),
            ],
            &[],
        )?;
        op.reshape_to(&masked_3d, &[-1, experts as i64])
    }
}
impl RoutedMlp {
    pub(crate) fn forward_with_router_input(
        &self,
        op: &mut OpBuilder<'_>,
        input: Value,
        router_input: Value,
    ) -> Result<Value> {
        if let Some(ty) = op.type_info(&input)?
            && (ty.dtype != DataType::Float32 || ty.shape.is_empty())
        {
            return Err(invalid(
                "routed MLP expects a non-scalar F32 input; explicitly cast its actual computation dtype before calling this module",
            ));
        }
        let original_shape = op.shape(&input)?;
        let flat = op.onnx(
            "Flatten",
            &[(&input).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        // A linear projection acts on the last axis, so preserve the input
        // edge for other projections and flatten only the routing scores.
        let logits = self.router.forward(op, router_input)?;
        let logits = op.onnx(
            "Flatten",
            &[(&logits).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let selected = i64::try_from(self.routing.selected)
            .map_err(|_| invalid("selected expert count exceeds INT64"))?;
        let has_group_mask = self
            .group_routing
            .is_some_and(|gr| gr.groups > 1 && gr.selected_groups < gr.groups);
        let (weights, ids) = match self.score {
            RouterScore::Softmax | RouterScore::Sigmoid => {
                let probabilities = match self.score {
                    RouterScore::Softmax => op.onnx(
                        "Softmax",
                        &[(&logits).into()],
                        &[("axis", Attribute::Int(-1))],
                    )?,
                    RouterScore::Sigmoid => op.unary("Sigmoid", &logits)?,
                    RouterScore::SigmoidLogitBias | RouterScore::TopKSoftmax => unreachable!(),
                };
                let scores = if let Some(bias) = &self.selection_bias {
                    let bias = read_parameter(op, bias, DataType::Float32)?;
                    op.add(&probabilities, &bias)?
                } else {
                    probabilities.clone()
                };
                let scores = self.apply_group_mask(op, scores)?;
                let top = op.onnx_multi(
                    "TopK",
                    2,
                    &[(&scores).into(), Input::Ints(&[selected])],
                    &[
                        ("axis", Attribute::Int(-1)),
                        ("largest", Attribute::Int(1)),
                        ("sorted", Attribute::Int(1)),
                    ],
                )?;
                let [weights, ids]: [Value; 2] = top.try_into().map_err(|_| {
                    invalid("canonical TopK must return values and IDs; correct its output-arity contract")
                })?;
                // Correction bias and group masks select IDs but must not alter mixture weights.
                let weights = if self.selection_bias.is_some() || has_group_mask {
                    op.onnx(
                        "GatherElements",
                        &[(&probabilities).into(), (&ids).into()],
                        &[("axis", Attribute::Int(1))],
                    )?
                } else {
                    weights
                };
                (weights, ids)
            }
            RouterScore::SigmoidLogitBias => {
                let probabilities = op.unary("Sigmoid", &logits)?;
                let scores = if let Some(bias) = &self.selection_bias {
                    let bias = read_parameter(op, bias, DataType::Float32)?;
                    op.add(&logits, &bias)?
                } else {
                    logits.clone()
                };
                let scores = self.apply_group_mask(op, scores)?;
                let top = op.onnx_multi(
                    "TopK",
                    2,
                    &[(&scores).into(), Input::Ints(&[selected])],
                    &[
                        ("axis", Attribute::Int(-1)),
                        ("largest", Attribute::Int(1)),
                        ("sorted", Attribute::Int(1)),
                    ],
                )?;
                let [_sel_scores, ids]: [Value; 2] = top.try_into().map_err(|_| {
                    invalid("canonical TopK must return values and IDs; correct its output-arity contract")
                })?;
                let weights = op.onnx(
                    "GatherElements",
                    &[(&probabilities).into(), (&ids).into()],
                    &[("axis", Attribute::Int(1))],
                )?;
                (weights, ids)
            }
            RouterScore::TopKSoftmax => {
                let scores = if let Some(bias) = &self.selection_bias {
                    let bias = read_parameter(op, bias, DataType::Float32)?;
                    op.add(&logits, &bias)?
                } else {
                    logits.clone()
                };
                let scores = self.apply_group_mask(op, scores)?;
                let top = op.onnx_multi(
                    "TopK",
                    2,
                    &[(&scores).into(), Input::Ints(&[selected])],
                    &[
                        ("axis", Attribute::Int(-1)),
                        ("largest", Attribute::Int(1)),
                        ("sorted", Attribute::Int(1)),
                    ],
                )?;
                let [top_logits, ids]: [Value; 2] = top.try_into().map_err(|_| {
                    invalid("canonical TopK must return values and IDs; correct its output-arity contract")
                })?;
                let top_logits = if self.selection_bias.is_some() || has_group_mask {
                    op.onnx(
                        "GatherElements",
                        &[(&logits).into(), (&ids).into()],
                        &[("axis", Attribute::Int(1))],
                    )?
                } else {
                    top_logits
                };
                let weights = op.onnx(
                    "Softmax",
                    &[(&top_logits).into()],
                    &[("axis", Attribute::Int(-1))],
                )?;
                (weights, ids)
            }
        };
        let weights = match self.routing.normalization {
            SelectedNormalization::None => weights,
            SelectedNormalization::Sum { floor } => {
                let sum = op.onnx(
                    "ReduceSum",
                    &[(&weights).into(), Input::Ints(&[1])],
                    &[("keepdims", Attribute::Int(1))],
                )?;
                let denominator = op.onnx("Clip", &[(&sum).into(), Input::F32(floor)], &[])?;
                op.div(&weights, &denominator)?
            }
        };
        let weights = if self.routing.output_scale != 1. {
            op.onnx(
                "Mul",
                &[(&weights).into(), Input::F32(self.routing.output_scale)],
                &[],
            )?
        } else {
            weights
        };
        let intermediate = i64::try_from(self.gate_up.intermediate_width())
            .map_err(|_| invalid("expert intermediate width exceeds INT64"))?;
        let expert_in = i64::try_from(self.gate_up.input_width())
            .map_err(|_| invalid("expert input width exceeds INT64"))?;
        let expert_out = i64::try_from(self.down.output_width())
            .map_err(|_| invalid("expert output width exceeds INT64"))?;
        let expert_flat = if let Some(latent_down) = &self.latent_down {
            latent_down.forward(op, flat)?
        } else {
            flat
        };
        let flat_ids = op.reshape_to(&ids, &[-1, 1])?;
        let pair = match self.weight_placement {
            ExpertWeightPlacement::Output => {
                self.gate_up.forward(op, (expert_flat, ids.clone()))?
            }
            ExpertWeightPlacement::Input => {
                // Llama 4 MoE multiplies each selected expert's input activation by its
                // routing weight before the nonlinear gate/up projection.
                let flat_3d = op.onnx(
                    "Unsqueeze",
                    &[Input::Value(&expert_flat), Input::Ints(&[1])],
                    &[],
                )?;
                let weights_3d = op.reshape_to(&weights, &[-1, selected, 1])?;
                let scaled_in = op.mul(&flat_3d, &weights_3d)?;
                let scaled_2d = op.reshape_to(&scaled_in, &[-1, expert_in])?;
                self.gate_up.forward(op, (scaled_2d, flat_ids.clone()))?
            }
        };
        let product = match self.activation {
            ExpertActivation::Gated(act) => {
                let gate = act.forward(op, pair.gate)?;
                op.mul(&gate, &pair.up)?
            }
            ExpertActivation::Plain(act) => act.forward(op, pair.up)?,
            ExpertActivation::PlainReluSquaredTanh { limit } => {
                super::tanh_bounded_relu_squared(op, pair.up, limit)?
            }
            ExpertActivation::ClampedSwiglu {
                alpha,
                limit,
                up_offset,
            } => {
                let gate = op.onnx(
                    "Clip",
                    &[Input::Value(&pair.gate), Input::Missing, Input::F32(limit)],
                    &[],
                )?;
                let gate_act = op.onnx(
                    "Swish",
                    &[Input::Value(&gate)],
                    &[("alpha", Attribute::Float(alpha))],
                )?;
                let up = op.onnx(
                    "Clip",
                    &[
                        Input::Value(&pair.up),
                        Input::F32(-limit),
                        Input::F32(limit),
                    ],
                    &[],
                )?;
                let up = op.onnx("Add", &[Input::Value(&up), Input::F32(up_offset)], &[])?;
                op.mul(&gate_act, &up)?
            }
            ExpertActivation::SwigluClamp {
                limit,
                clamp_after_silu,
            } => {
                let up = op.onnx(
                    "Clip",
                    &[
                        Input::Value(&pair.up),
                        Input::F32(-limit),
                        Input::F32(limit),
                    ],
                    &[],
                )?;
                let gate_act = if clamp_after_silu {
                    let act = Activation::Silu.forward(op, pair.gate)?;
                    op.onnx(
                        "Clip",
                        &[Input::Value(&act), Input::Missing, Input::F32(limit)],
                        &[],
                    )?
                } else {
                    let clamped = op.onnx(
                        "Clip",
                        &[Input::Value(&pair.gate), Input::Missing, Input::F32(limit)],
                        &[],
                    )?;
                    Activation::Silu.forward(op, clamped)?
                };
                op.mul(&gate_act, &up)?
            }
        };
        let product = op.reshape_to(&product, &[-1, intermediate])?;
        let down = self.down.forward(op, (product, flat_ids))?;
        let down = op.reshape_to(&down, &[-1, selected, expert_out])?;
        let combined = match self.weight_placement {
            ExpertWeightPlacement::Output => {
                let weights = op.reshape_to(&weights, &[-1, selected, 1])?;
                op.mul(&down, &weights)?
            }
            ExpertWeightPlacement::Input => down,
        };
        let output = op.onnx(
            "ReduceSum",
            &[(&combined).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let output = if let Some((scale, epsilon)) = &self.latent_output_norm {
            super::RmsNorm::new(scale.clone(), *epsilon, DataType::Float32)?.forward(op, output)?
        } else {
            output
        };
        let output = if let Some(latent_up) = &self.latent_up {
            latent_up.forward(op, output)?
        } else {
            output
        };
        op.reshape(&output, &original_shape)
    }
}
impl Module for RoutedMlp {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        self.forward_with_router_input(op, input.clone(), input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        builder::{GraphBuilder, Limits},
        component::TensorBinding,
    };
    fn parameter(name: &str, shape: &[usize], packed: bool) -> Parameter {
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: if packed {
                DataType::Uint8
            } else {
                DataType::Float32
            },
            storage_shape: if packed {
                vec![shape.iter().product::<usize>() / 32 * 18]
            } else {
                shape.into()
            },
            logical_shape: shape.into(),
            packed_format: packed.then(|| "gguf:q4_0".into()),
        })
    }
    fn module(packed: bool) -> Result<RoutedMlp> {
        RoutedMlp::new(
            Linear::new(
                parameter("router", &[4, 32], false),
                None,
                DataType::Float32,
            )?,
            ExpertGateUp::separate(
                ExpertLinear::new(parameter("gate", &[4, 64, 32], packed))?,
                ExpertLinear::new(parameter("up", &[4, 64, 32], packed))?,
            )?,
            ExpertLinear::new(parameter("down", &[4, 32, 64], packed))?,
            Activation::Silu,
            Routing {
                selected: 2,
                normalization: SelectedNormalization::Sum {
                    floor: 6.103_515_6e-5,
                },
                output_scale: 1.,
            },
        )
    }
    #[test]
    fn router_projects_the_original_activation_before_flattening_scores() -> Result<()> {
        let module = module(false)?;
        let mut task = GraphBuilder::new(Limits {
            max_nodes: 128,
            max_inline_bytes: 4096,
        });
        let batch = task.symbol("batch")?;
        let sequence = task.symbol("sequence")?;
        let x = task.input("x", DataType::Float32, vec![batch, sequence, 32.into()])?;
        let y = module.forward(&mut task.ops(), x)?;
        task.output("y", &y)?;
        let graph = task.finish()?;
        let softmax = graph
            .nodes()
            .values()
            .find(|node| node.op_type == "Softmax")
            .unwrap();
        let producer = |id| graph.node(graph.value(id).producer().unwrap());
        let flattened = producer(softmax.inputs()[0].unwrap());
        assert_eq!(flattened.op_type, "Flatten");
        let router = producer(flattened.inputs()[0].unwrap());
        assert_eq!(router.op_type, "Gemm");
        assert_eq!(router.attr("transB").and_then(Attribute::as_int), Some(1));
        assert_eq!(router.inputs()[0], Some(graph.inputs()[0]));
        assert_eq!(
            graph
                .value(flattened.outputs()[0].unwrap())
                .tensor_shape()
                .unwrap()
                .len(),
            2,
        );
        Ok(())
    }

    #[test]
    fn routed_module_reuses_original_parameters_across_calls_and_graphs() -> Result<()> {
        let module = module(false)?;
        for _ in 0..2 {
            let mut task = GraphBuilder::new(Limits {
                max_nodes: 128,
                max_inline_bytes: 4096,
            });
            let batch = task.symbol("batch")?;
            let seq = task.symbol("sequence")?;
            let x = task.input("x", DataType::Float32, vec![batch, seq, 32.into()])?;
            let y = module.forward(&mut task.ops(), x.clone())?;
            let z = module.forward(&mut task.ops(), x)?;
            task.output("y", &y)?;
            task.output("z", &z)?;
            let graph = task.finish()?;
            for &id in graph.outputs() {
                assert_eq!(
                    graph.value(id).tensor_shape(),
                    Some(&vec![batch, seq, 32.into()])
                );
            }
            assert_eq!(
                graph
                    .initializers()
                    .values()
                    .filter(|v| matches!(v, nxrt_ir::WeightRef::Unresolved { .. }))
                    .count(),
                4
            );
            assert_eq!(
                graph
                    .nodes()
                    .iter()
                    .filter(|(_, n)| n.op_type == "GroupedMatMul")
                    .count(),
                6
            );
        }
        Ok(())
    }
    #[test]
    fn packed_routed_module_declares_standard_decode_and_is_canonically_fusible() -> Result<()> {
        let mut task = GraphBuilder::new(Limits {
            max_nodes: 64,
            max_inline_bytes: 4096,
        });
        let x = task.input("x", DataType::Float32, vec![1.into(), 3.into(), 32.into()])?;
        let y = module(true)?.forward(&mut task.ops(), x)?;
        task.output("y", &y)?;
        let graph = task.finish()?;
        let projections = graph
            .nodes()
            .iter()
            .filter(|(_, node)| node.op_type == "GroupedMatMul")
            .collect::<Vec<_>>();
        assert_eq!(projections.len(), 3);
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, node)| node.op_type == "DequantizePacked")
                .count(),
            3
        );
        assert!(
            !graph
                .nodes()
                .iter()
                .any(|(_, node)| node.op_type == nxrt_ir::quantized_grouped::PACKED_OP),
            "modeling must not select a runtime fused kernel"
        );
        for (_, node) in projections {
            let (decoded_nodes, fused) = nxrt_ir::quantized_grouped::recognize_packed(&graph, node)
                .expect("canonical IR pattern admits the original packed projection");
            assert_eq!(decoded_nodes.len(), 1);
            assert_eq!(graph.node(decoded_nodes[0]).op_type, "DequantizePacked");
            let source = fused.inputs()[1].unwrap();
            assert_eq!(graph.value(source).tensor_dtype(), Some(DataType::Uint8));
            assert!(matches!(
                graph.initializers().get(&source),
                Some(nxrt_ir::WeightRef::Unresolved {
                    dtype: DataType::Uint8,
                    ..
                })
            ));
        }
        assert_eq!(
            graph.value(graph.outputs()[0]).tensor_shape(),
            Some(&vec![1.into(), 3.into(), 32.into()])
        );
        Ok(())
    }
    #[test]
    fn concatenated_packed_experts_keep_original_decode_shape_and_single_matmul() -> Result<()> {
        let module = ExpertGateUp::concatenated(
            ExpertLinear::new(parameter("gate_up", &[4, 128, 32], true))?,
            64,
        )?;
        let mut task = GraphBuilder::new(Limits {
            max_nodes: 32,
            max_inline_bytes: 4096,
        });
        let x = task.input("x", DataType::Float32, vec![2.into(), 32.into()])?;
        let ids = task.input("ids", DataType::Int64, vec![2.into(), 2.into()])?;
        let pair = module.forward(&mut task.ops(), (x, ids))?;
        task.output("gate", &pair.gate)?;
        task.output("up", &pair.up)?;
        let graph = task.finish()?;
        assert_eq!(
            graph
                .initializers()
                .values()
                .filter(|w| matches!(w, nxrt_ir::WeightRef::Unresolved { .. }))
                .count(),
            1
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "DequantizePacked")
                .count(),
            1
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "GroupedMatMul")
                .count(),
            1
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "Slice")
                .count(),
            2
        );
        let dq = graph
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == "DequantizePacked")
            .unwrap()
            .1;
        assert!(matches!(
            dq.attributes.get("shape"),
            Some(Attribute::Ints(shape)) if shape.as_slice() == [4, 128, 32]
        ));
        Ok(())
    }
}
