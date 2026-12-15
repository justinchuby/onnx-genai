//! Selected-expert MLP composition. Source binding and architecture selection
//! belong to the caller; every forward wires opaque values, never SSA names.
use super::{Activation, Linear, invalid, read_parameter};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use onnx_runtime_ir::{Attribute, DataType};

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
#[derive(Clone, Copy, Debug)]
pub(crate) enum RouterScore {
    Softmax,
    Sigmoid,
}
/// One original expert-major projection bank, with no gate/up concatenation.
#[derive(Clone)]
pub struct ExpertLinear {
    bank: Parameter,
}
impl ExpertLinear {
    pub fn new(bank: Parameter) -> Result<Self> {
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
        Ok(Self { bank })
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
        op.onnx(
            "GroupedMatMul",
            &[(&input).into(), (&bank).into(), (&ids).into()],
            &[("transB", Attribute::Int(1))],
        )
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
    fn bank(&self) -> &ExpertLinear {
        match &self.projections {
            GateUpKind::Separate { gate, .. } => gate,
            GateUpKind::Concatenated { bank, .. } => bank,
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
    activation: Activation,
    routing: Routing,
    score: RouterScore,
    selection_bias: Option<Parameter>,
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
        let experts = gate_up.experts();
        if router.dtype != DataType::Float32
            || routing.selected == 0
            || routing.selected > experts
            || router.output_width() != experts
            || down.experts() != experts
            || router.input_width() != gate_up.input_width()
            || down.input_width() != gate_up.intermediate_width()
            || down.output_width() != gate_up.input_width()
        {
            return Err(invalid(
                "routed MLP requires F32 router [experts,hidden], matching gate/up [experts,intermediate,hidden], down [experts,hidden,intermediate], and selected count in 1..=experts",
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
        Ok(Self {
            router,
            gate_up,
            down,
            activation,
            routing,
            score,
            selection_bias,
        })
    }
}
impl Module for RoutedMlp {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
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
        let logits = self.router.forward(op, input)?;
        let logits = op.onnx(
            "Flatten",
            &[(&logits).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let probabilities = match self.score {
            RouterScore::Softmax => op.onnx(
                "Softmax",
                &[(&logits).into()],
                &[("axis", Attribute::Int(-1))],
            )?,
            RouterScore::Sigmoid => op.unary("Sigmoid", &logits)?,
        };
        let scores = if let Some(bias) = &self.selection_bias {
            let bias = read_parameter(op, bias, DataType::Float32)?;
            op.add(&probabilities, &bias)?
        } else {
            probabilities.clone()
        };
        let selected = i64::try_from(self.routing.selected)
            .map_err(|_| invalid("selected expert count exceeds INT64"))?;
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
        // Correction bias selects IDs but must not change the mixture weights.
        let weights = if self.selection_bias.is_some() {
            op.onnx(
                "GatherElements",
                &[(&probabilities).into(), (&ids).into()],
                &[("axis", Attribute::Int(1))],
            )?
        } else {
            weights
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
        let pair = self.gate_up.forward(op, (flat, ids.clone()))?;
        let gate = self.activation.forward(op, pair.gate)?;
        let up = pair.up;
        let product = op.mul(&gate, &up)?;
        let intermediate = i64::try_from(self.gate_up.intermediate_width())
            .map_err(|_| invalid("expert intermediate width exceeds INT64"))?;
        let hidden = i64::try_from(self.down.output_width())
            .map_err(|_| invalid("expert output width exceeds INT64"))?;
        let product = op.reshape_to(&product, &[-1, intermediate])?;
        let flat_ids = op.reshape_to(&ids, &[-1, 1])?;
        let down = self.down.forward(op, (product, flat_ids))?;
        let down = op.reshape_to(&down, &[-1, selected, hidden])?;
        let weights = op.reshape_to(&weights, &[-1, selected, 1])?;
        let weighted = op.mul(&down, &weights)?;
        let output = op.onnx(
            "ReduceSum",
            &[(&weighted).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        op.reshape(&output, &original_shape)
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
                    .filter(|v| matches!(v, onnx_runtime_ir::WeightRef::Unresolved { .. }))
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
                .any(|(_, node)| node.op_type == onnx_runtime_ir::quantized_grouped::PACKED_OP),
            "modeling must not select a runtime fused kernel"
        );
        for (_, node) in projections {
            let (decoded_nodes, fused) =
                onnx_runtime_ir::quantized_grouped::recognize_packed(&graph, node)
                    .expect("canonical IR pattern admits the original packed projection");
            assert_eq!(decoded_nodes.len(), 1);
            assert_eq!(graph.node(decoded_nodes[0]).op_type, "DequantizePacked");
            let source = fused.inputs()[1].unwrap();
            assert_eq!(graph.value(source).tensor_dtype(), Some(DataType::Uint8));
            assert!(matches!(
                graph.initializers().get(&source),
                Some(onnx_runtime_ir::WeightRef::Unresolved {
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
                .filter(|w| matches!(w, onnx_runtime_ir::WeightRef::Unresolved { .. }))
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
