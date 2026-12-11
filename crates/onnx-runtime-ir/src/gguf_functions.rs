//! Portable ONNX model-local functions for GGUF-backed projections.

use crate::{
    Attribute, Node, RUNTIME_DOMAIN,
    dequantize_packed::Format,
    onnx::{AttributeProto, FunctionProto, NodeProto, OperatorSetIdProto, attribute_proto},
};

pub const DOMAIN: &str = "pkg.gguf";
pub const VERSION: i64 = 1;
pub const PACKED_MUL_MAT: &str = "MulMat";
pub const PACKED_MUL_MAT_TAG: u8 = 14;

/// Describe a projection whose fallback uses decoded FLOAT weights.
pub fn packed_mul_mat(format: Format, width: i64, depth: i64) -> Option<FunctionProto> {
    if width <= 0 || depth <= 0 || depth % format.block().0 as i64 != 0 {
        return None;
    }
    Some(FunctionProto {
        domain: DOMAIN.into(),
        name: PACKED_MUL_MAT.into(),
        overload: format!("{}__{width}__{depth}", format.name()),
        input: vec!["X".into(), "W".into()],
        output: vec!["Y".into()],
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 29,
        }],
        node: vec![
            NodeProto {
                op_type: "DequantizePacked".into(),
                input: vec!["W".into()],
                output: vec!["decoded".into()],
                attribute: vec![
                    AttributeProto {
                        name: "format".into(),
                        r#type: attribute_proto::AttributeType::String as i32,
                        s: format.name().as_bytes().to_vec(),
                        ..Default::default()
                    },
                    ints("shape", vec![width, depth]),
                ],
                ..Default::default()
            },
            NodeProto {
                op_type: "Transpose".into(),
                input: vec!["decoded".into()],
                output: vec!["transposed".into()],
                attribute: vec![ints("perm", vec![1, 0])],
                ..Default::default()
            },
            NodeProto {
                op_type: "MatMul".into(),
                input: vec!["X".into(), "transposed".into()],
                output: vec!["Y".into()],
                ..Default::default()
            },
        ],
        ..Default::default()
    })
}

fn ints(name: &str, values: Vec<i64>) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        r#type: attribute_proto::AttributeType::Ints as i32,
        ints: values,
        ..Default::default()
    }
}

fn geometry(overload: &str) -> Option<(Format, i64, i64)> {
    let (format, shape) = overload.split_once("__")?;
    let (width, depth) = shape.split_once("__")?;
    Some((
        Format::parse(format)?,
        width.parse().ok()?,
        depth.parse().ok()?,
    ))
}

/// Require the complete canonical declaration. A custom domain or name
/// alone never authorizes the runtime to substitute an implementation.
pub fn verifies_packed_mul_mat(function: &FunctionProto) -> bool {
    if function.domain != DOMAIN || function.name != PACKED_MUL_MAT {
        return false;
    }
    let Some((format, width, depth)) = geometry(&function.overload) else {
        return false;
    };
    packed_mul_mat(format, width, depth).is_some_and(|canonical| canonical == *function)
}

pub fn specialize_packed_mul_mat(node: &Node) -> Option<Node> {
    if node.domain != DOMAIN
        || node.op_type != PACKED_MUL_MAT
        || node.verified_function_specialization()?.get() != PACKED_MUL_MAT_TAG
        || !node.attributes.is_empty()
    {
        return None;
    }
    let (format, width, depth) = geometry(&node.overload)?;
    let mut lowered = node.clone();
    lowered.domain = RUNTIME_DOMAIN.into();
    lowered.op_type = crate::packed_matmul::OP.into();
    lowered.version = Some(1);
    lowered.overload.clear();
    lowered
        .attributes
        .insert("format".into(), Attribute::String(format.name().into()));
    lowered
        .attributes
        .insert("shape".into(), Attribute::Ints(vec![width, depth]));
    Some(lowered)
}

pub const PACKED_EXPERT_MLP: &str = "PackedExpertMlp";
pub const PACKED_EXPERT_MLP_TAG: u8 = 15;

/// Static bank geometry and route count for a weighted, shared-activation MLP.
#[derive(Clone, Copy)]
pub struct PackedExpertMlp {
    pub formats: [Format; 3],
    pub experts: i64,
    pub hidden: i64,
    pub depth: i64,
    pub width: i64,
    pub selections: i64,
}

impl PackedExpertMlp {
    pub fn function(self) -> Option<FunctionProto> {
        let Self {
            formats: [gate, up, down],
            experts,
            hidden,
            depth,
            width,
            selections,
        } = self;
        if [experts, hidden, depth, width, selections]
            .iter()
            .any(|&n| n <= 0)
            || depth % gate.block().0 as i64 != 0
            || depth % up.block().0 as i64 != 0
            || hidden % down.block().0 as i64 != 0
        {
            return None;
        }
        let mut nodes = Vec::new();
        let mut push = |op: &str, inputs: &[&str], output: &str, attribute| {
            nodes.push(NodeProto {
                op_type: op.into(),
                input: inputs.iter().map(|name| (*name).into()).collect(),
                output: vec![output.into()],
                attribute,
                ..Default::default()
            });
        };
        let int = |name: &str, value| AttributeProto {
            name: name.into(),
            r#type: attribute_proto::AttributeType::Int as i32,
            i: value,
            ..Default::default()
        };
        for (bank, output, format, shape) in [
            ("Gate", "gate_bank", gate, vec![experts, hidden, depth]),
            ("Up", "up_bank", up, vec![experts, hidden, depth]),
            ("Down", "down_bank", down, vec![experts, width, hidden]),
        ] {
            push(
                "DequantizePacked",
                &[bank],
                output,
                vec![
                    AttributeProto {
                        name: "format".into(),
                        r#type: attribute_proto::AttributeType::String as i32,
                        s: format.name().as_bytes().to_vec(),
                        ..Default::default()
                    },
                    ints("shape", shape),
                ],
            );
        }
        push("Cast", &["Ids"], "ids64", vec![int("to", 7)]);
        push("Constant", &[], "minus_one", vec![int("value_int", -1)]);
        push("Constant", &[], "zero_id", vec![int("value_int", 0)]);
        push("Equal", &["ids64", "minus_one"], "skipped", vec![]);
        push("Where", &["skipped", "zero_id", "ids64"], "routes", vec![]);
        push(
            "GroupedMatMul",
            &["X", "gate_bank", "routes"],
            "gate",
            vec![int("transB", 1)],
        );
        push(
            "GroupedMatMul",
            &["X", "up_bank", "routes"],
            "up",
            vec![int("transB", 1)],
        );
        push("SwiGLU", &["gate", "up"], "activated", vec![]);
        for (output, shape) in [
            ("activation_shape", vec![-1, hidden]),
            ("route_shape", vec![-1, 1]),
            ("projection_shape", vec![-1, selections, width]),
            ("axis_two", vec![2]),
            ("axis_one", vec![1]),
        ] {
            push("Constant", &[], output, vec![ints("value_ints", shape)]);
        }
        push(
            "Reshape",
            &["activated", "activation_shape"],
            "flat_activation",
            vec![],
        );
        push("Reshape", &["routes", "route_shape"], "flat_routes", vec![]);
        push(
            "GroupedMatMul",
            &["flat_activation", "down_bank", "flat_routes"],
            "flat_result",
            vec![int("transB", 1)],
        );
        push(
            "Reshape",
            &["flat_result", "projection_shape"],
            "projected",
            vec![],
        );
        push("Unsqueeze", &["skipped", "axis_two"], "skip_mask", vec![]);
        push(
            "Constant",
            &[],
            "zero",
            vec![AttributeProto {
                name: "value_float".into(),
                r#type: attribute_proto::AttributeType::Float as i32,
                f: 0.,
                ..Default::default()
            }],
        );
        push(
            "Where",
            &["skip_mask", "zero", "projected"],
            "selected",
            vec![],
        );
        push("Unsqueeze", &["Mix", "axis_two"], "weights", vec![]);
        push("Mul", &["selected", "weights"], "weighted", vec![]);
        push(
            "ReduceSum",
            &["weighted", "axis_one"],
            "Y",
            vec![int("keepdims", 0)],
        );
        Some(FunctionProto {
            name: PACKED_EXPERT_MLP.into(),
            domain: DOMAIN.into(),
            overload: format!(
                "{}__{}__{}__{experts}__{hidden}__{depth}__{width}__{selections}",
                gate.name(),
                up.name(),
                down.name()
            ),
            input: ["X", "Gate", "Ids", "Up", "Down", "Mix"]
                .map(str::to_owned)
                .to_vec(),
            output: vec!["Y".into()],
            node: nodes,
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 29,
            }],
            ..Default::default()
        })
    }

    fn parse(overload: &str) -> Option<Self> {
        let parts: Vec<_> = overload.split("__").collect();
        let [gate, up, down, experts, hidden, depth, width, selections] = parts.as_slice() else {
            return None;
        };
        Some(Self {
            formats: [
                Format::parse(gate)?,
                Format::parse(up)?,
                Format::parse(down)?,
            ],
            experts: experts.parse().ok()?,
            hidden: hidden.parse().ok()?,
            depth: depth.parse().ok()?,
            width: width.parse().ok()?,
            selections: selections.parse().ok()?,
        })
    }
}

pub fn verifies_packed_expert_mlp(function: &FunctionProto) -> bool {
    function.domain == DOMAIN
        && function.name == PACKED_EXPERT_MLP
        && PackedExpertMlp::parse(&function.overload)
            .and_then(PackedExpertMlp::function)
            .is_some_and(|mut canonical| {
                let mut actual = function.clone();
                // Independent nodes may be serialized in another topological order.
                canonical
                    .node
                    .sort_unstable_by(|a, b| a.output.cmp(&b.output));
                actual.node.sort_unstable_by(|a, b| a.output.cmp(&b.output));
                canonical == actual
            })
}

pub fn specialize_packed_expert_mlp(node: &Node) -> Option<Node> {
    if node.domain != DOMAIN
        || node.op_type != PACKED_EXPERT_MLP
        || node.verified_function_specialization()?.get() != PACKED_EXPERT_MLP_TAG
        || !node.attributes.is_empty()
    {
        return None;
    }
    let config = PackedExpertMlp::parse(&node.overload)?;
    let mut lowered = node.clone();
    lowered.domain = RUNTIME_DOMAIN.into();
    lowered.op_type = crate::quantized_grouped::PACKED_EXPERT_MLP_OP.into();
    lowered.version = Some(1);
    lowered.overload.clear();
    for (name, format) in ["format", "up_format", "down_format"]
        .into_iter()
        .zip(config.formats)
    {
        lowered
            .attributes
            .insert(name.into(), Attribute::String(format.name().into()));
    }
    lowered.attributes.extend([
        (
            "shape".into(),
            Attribute::Ints(vec![config.experts, config.hidden, config.depth]),
        ),
        (
            "down_shape".into(),
            Attribute::Ints(vec![config.experts, config.width, config.hidden]),
        ),
        (
            "mixture_selections".into(),
            Attribute::Int(config.selections),
        ),
        (
            crate::quantized_grouped::SKIP_MINUS_ONE.into(),
            Attribute::Int(1),
        ),
    ]);
    Some(lowered)
}

pub const PACKED_ROUTED_TAG: u8 = 16;

/// FLOAT grouped banks sharing a rank-two activation across their routes.
#[derive(Clone, Copy)]
pub struct PackedRouted {
    pub gate: Format,
    pub up: Option<Format>,
    pub shape: [i64; 3],
}

impl PackedRouted {
    pub fn function(self) -> Option<FunctionProto> {
        let [experts, width, depth] = self.shape;
        if self.shape.iter().any(|&n| n <= 0)
            || ![Some(self.gate), self.up]
                .into_iter()
                .flatten()
                .all(|fmt| depth % fmt.block().0 as i64 == 0)
        {
            return None;
        }
        let attr_int = |name: &str, i| AttributeProto {
            name: name.into(),
            r#type: attribute_proto::AttributeType::Int as i32,
            i,
            ..Default::default()
        };
        let mut nodes = Vec::new();
        let mut push = |op: &str, inputs: &[&str], output: &str, attribute| {
            nodes.push(NodeProto {
                op_type: op.into(),
                input: inputs.iter().map(|name| (*name).into()).collect(),
                output: vec![output.into()],
                attribute,
                ..Default::default()
            });
        };
        push("Cast", &["Ids"], "ids", vec![attr_int("to", 7)]);
        push(
            "Constant",
            &[],
            "minus_one",
            vec![attr_int("value_int", -1)],
        );
        push("Constant", &[], "zero_id", vec![attr_int("value_int", 0)]);
        push("Equal", &["ids", "minus_one"], "skipped", vec![]);
        push("Where", &["skipped", "zero_id", "ids"], "routes", vec![]);
        for (input, bank, result, format) in [
            ("W", "gate_bank", "gate", Some(self.gate)),
            ("Up", "up_bank", "up", self.up),
        ] {
            if let Some(format) = format {
                push(
                    "DequantizePacked",
                    &[input],
                    bank,
                    vec![
                        AttributeProto {
                            name: "format".into(),
                            r#type: attribute_proto::AttributeType::String as i32,
                            s: format.name().into(),
                            ..Default::default()
                        },
                        ints("shape", self.shape.to_vec()),
                    ],
                );
                push(
                    "GroupedMatMul",
                    &["X", bank, "routes"],
                    result,
                    vec![attr_int("transB", 1)],
                );
            }
        }
        let selected = if self.up.is_some() {
            push("SwiGLU", &["gate", "up"], "activated", vec![]);
            "activated"
        } else {
            "gate"
        };
        push("Constant", &[], "axis", vec![ints("value_ints", vec![-1])]);
        push("Unsqueeze", &["skipped", "axis"], "skip_mask", vec![]);
        push(
            "Constant",
            &[],
            "zero",
            vec![AttributeProto {
                name: "value_float".into(),
                r#type: attribute_proto::AttributeType::Float as i32,
                f: 0.,
                ..Default::default()
            }],
        );
        push("Where", &["skip_mask", "zero", selected], "Y", vec![]);
        let mut input = vec!["X".into(), "W".into(), "Ids".into()];
        if self.up.is_some() {
            input.push("Up".into());
        }
        Some(FunctionProto {
            name: if self.up.is_some() {
                crate::ai_ggml::MUL_MAT_ID_SWIGLU
            } else {
                crate::ai_ggml::MUL_MAT_ID
            }
            .into(),
            domain: DOMAIN.into(),
            overload: format!(
                "{}__{}__{experts}__{width}__{depth}",
                self.gate.name(),
                self.up.map_or("-", Format::name)
            ),
            input,
            output: vec!["Y".into()],
            node: nodes,
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 29,
            }],
            ..Default::default()
        })
    }

    fn parse(overload: &str) -> Option<Self> {
        let parts: Vec<_> = overload.split("__").collect();
        let [gate, up, experts, width, depth] = parts.as_slice() else {
            return None;
        };
        Some(Self {
            gate: Format::parse(gate)?,
            up: if *up == "-" {
                None
            } else {
                Some(Format::parse(up)?)
            },
            shape: [
                experts.parse().ok()?,
                width.parse().ok()?,
                depth.parse().ok()?,
            ],
        })
    }
}

pub fn verifies_packed_routed(function: &FunctionProto) -> bool {
    function.domain == DOMAIN
        && matches!(
            function.name.as_str(),
            crate::ai_ggml::MUL_MAT_ID | crate::ai_ggml::MUL_MAT_ID_SWIGLU
        )
        && PackedRouted::parse(&function.overload)
            .and_then(PackedRouted::function)
            .is_some_and(|mut canonical| {
                let mut actual = function.clone();
                canonical
                    .node
                    .sort_unstable_by(|a, b| a.output.cmp(&b.output));
                actual.node.sort_unstable_by(|a, b| a.output.cmp(&b.output));
                canonical == actual
            })
}

pub fn specialize_packed_routed(node: &Node) -> Option<Node> {
    if node.domain != DOMAIN
        || node.verified_function_specialization()?.get() != PACKED_ROUTED_TAG
        || !node.attributes.is_empty()
    {
        return None;
    }
    let config = PackedRouted::parse(&node.overload)?;
    let mut lowered = node.clone();
    lowered.domain = RUNTIME_DOMAIN.into();
    lowered.op_type = if let Some(up) = config.up {
        lowered
            .attributes
            .insert("up_format".into(), Attribute::String(up.name().into()));
        crate::quantized_grouped::PACKED_SWIGLU_OP
    } else {
        crate::quantized_grouped::PACKED_OP
    }
    .into();
    lowered.version = Some(1);
    lowered.overload.clear();
    lowered.attributes.extend([
        (
            "format".into(),
            Attribute::String(config.gate.name().into()),
        ),
        ("shape".into(), Attribute::Ints(config.shape.to_vec())),
        (
            crate::quantized_grouped::SKIP_MINUS_ONE.into(),
            Attribute::Int(1),
        ),
    ]);
    Some(lowered)
}
