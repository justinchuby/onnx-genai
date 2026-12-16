//! Portable ONNX model-local functions for GGUF-backed projections and lookups.

use std::num::NonZeroU8;

use crate::{
    DataType, Node,
    dequantize_packed::Format,
    onnx::{AttributeProto, FunctionProto, NodeProto, OperatorSetIdProto, attribute_proto},
};

pub const DOMAIN: &str = "pkg.gguf";
pub const VERSION: i64 = 1;
pub const PACKED_MUL_MAT: &str = "MulMat";
pub const PACKED_MUL_MAT_TAG: u8 = 14;
pub const PACKED_EXPERT_MLP: &str = "PackedExpertMlp";
pub const PACKED_EXPERT_MLP_TAG: u8 = 15;
pub const PACKED_ROUTED_TAG: u8 = 16;
pub const PACKED_GET_ROWS: &str = "GetRows";
pub const PACKED_GET_ROWS_TAG: u8 = 17;
pub const PACKED_DEQUANTIZE: &str = "Dequantize";
pub const PACKED_DEQUANTIZE_TAG: u8 = 18;
pub const HALF_MUL_MAT_TAG: u8 = 19;

pub const fn is_verified_tag(tag: u8) -> bool {
    matches!(
        tag,
        PACKED_MUL_MAT_TAG
            | PACKED_EXPERT_MLP_TAG
            | PACKED_ROUTED_TAG
            | PACKED_GET_ROWS_TAG
            | PACKED_DEQUANTIZE_TAG
            | HALF_MUL_MAT_TAG
    )
}

pub const fn is_float_compute_dtype(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    )
}

pub const fn is_dequantize_output_dtype(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Float64
    )
}

fn dtype_tag(dtype: DataType) -> Option<&'static str> {
    match dtype {
        DataType::Float32 => Some("f32"),
        DataType::Float16 => Some("f16"),
        DataType::BFloat16 => Some("bf16"),
        DataType::Float64 => Some("f64"),
        _ => None,
    }
}

fn parse_float_compute_tag(tag: &str) -> Option<DataType> {
    match tag {
        "f32" => Some(DataType::Float32),
        "f16" => Some(DataType::Float16),
        "bf16" => Some(DataType::BFloat16),
        _ => None,
    }
}

fn parse_dequantize_output_tag(tag: &str) -> Option<DataType> {
    match tag {
        "f32" => Some(DataType::Float32),
        "f16" => Some(DataType::Float16),
        "bf16" => Some(DataType::BFloat16),
        "f64" => Some(DataType::Float64),
        _ => None,
    }
}

fn int_attr(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        r#type: attribute_proto::AttributeType::Int as i32,
        i: value,
        ..Default::default()
    }
}

fn string_attr(name: &str, value: &str) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        r#type: attribute_proto::AttributeType::String as i32,
        s: value.as_bytes().to_vec(),
        ..Default::default()
    }
}

fn ints(name: &str, values: Vec<i64>) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        r#type: attribute_proto::AttributeType::Ints as i32,
        ints: values,
        ..Default::default()
    }
}

fn format_dims(shape: &[i64]) -> String {
    shape
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join("x")
}

fn parse_dims(raw: &str) -> Option<Vec<i64>> {
    if raw.is_empty() {
        return None;
    }
    raw.split('x')
        .map(|part| part.parse::<i64>().ok().filter(|&dim| dim > 0))
        .collect()
}

fn canonical_sorted_equal(mut canonical: FunctionProto, mut actual: FunctionProto) -> bool {
    canonical
        .node
        .sort_unstable_by(|a, b| a.output.cmp(&b.output));
    actual.node.sort_unstable_by(|a, b| a.output.cmp(&b.output));
    canonical == actual
}

/// Describe a projection whose fallback uses decoded FLOAT weights.
pub fn packed_mul_mat(format: Format, width: i64, depth: i64) -> Option<FunctionProto> {
    packed_mul_mat_typed(format, width, depth, DataType::Float32, DataType::Float32)
}

/// Describe a packed projection with explicit activation and output float dtypes.
pub fn packed_mul_mat_typed(
    format: Format,
    width: i64,
    depth: i64,
    activation_dtype: DataType,
    output_dtype: DataType,
) -> Option<FunctionProto> {
    if width <= 0
        || depth <= 0
        || depth % format.block().0 as i64 != 0
        || !is_float_compute_dtype(activation_dtype)
        || !is_float_compute_dtype(output_dtype)
    {
        return None;
    }
    let overload = if activation_dtype == DataType::Float32 && output_dtype == DataType::Float32 {
        format!("{}__{width}__{depth}", format.name())
    } else {
        format!(
            "{}__{width}__{depth}__{}__{}",
            format.name(),
            dtype_tag(activation_dtype)?,
            dtype_tag(output_dtype)?,
        )
    };
    let mut nodes = vec![
        NodeProto {
            op_type: "DequantizePacked".into(),
            input: vec!["W".into()],
            output: vec!["decoded".into()],
            attribute: vec![
                string_attr("format", format.name()),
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
    ];
    let x_name = if activation_dtype == DataType::Float32 {
        "X"
    } else {
        nodes.push(NodeProto {
            op_type: "Cast".into(),
            input: vec!["X".into()],
            output: vec!["x_f32".into()],
            attribute: vec![int_attr("to", i64::from(DataType::Float32.to_onnx()))],
            ..Default::default()
        });
        "x_f32"
    };
    let mm_out = if output_dtype == DataType::Float32 {
        "Y"
    } else {
        "y_f32"
    };
    nodes.push(NodeProto {
        op_type: "MatMul".into(),
        input: vec![x_name.into(), "transposed".into()],
        output: vec![mm_out.into()],
        ..Default::default()
    });
    if output_dtype != DataType::Float32 {
        nodes.push(NodeProto {
            op_type: "Cast".into(),
            input: vec!["y_f32".into()],
            output: vec!["Y".into()],
            attribute: vec![int_attr("to", i64::from(output_dtype.to_onnx()))],
            ..Default::default()
        });
    }
    Some(FunctionProto {
        domain: DOMAIN.into(),
        name: PACKED_MUL_MAT.into(),
        overload,
        input: vec!["X".into(), "W".into()],
        output: vec!["Y".into()],
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 29,
        }],
        node: nodes,
        ..Default::default()
    })
}

fn geometry(overload: &str) -> Option<(Format, i64, i64, DataType, DataType)> {
    let parts: Vec<_> = overload.split("__").collect();
    match parts.as_slice() {
        [format, width, depth] => Some((
            Format::parse(format)?,
            width.parse().ok()?,
            depth.parse().ok()?,
            DataType::Float32,
            DataType::Float32,
        )),
        [format, width, depth, act, out] => {
            let act = parse_float_compute_tag(act)?;
            let out = parse_float_compute_tag(out)?;
            if act == DataType::Float32 && out == DataType::Float32 {
                return None;
            }
            Some((
                Format::parse(format)?,
                width.parse().ok()?,
                depth.parse().ok()?,
                act,
                out,
            ))
        }
        _ => None,
    }
}

/// Require the complete canonical declaration. A custom domain or name
/// alone never authorizes the runtime to substitute an implementation.
pub fn verifies_packed_mul_mat(function: &FunctionProto) -> bool {
    if function.domain != DOMAIN || function.name != PACKED_MUL_MAT {
        return false;
    }
    let Some((format, width, depth, act, out)) = geometry(&function.overload) else {
        return false;
    };
    packed_mul_mat_typed(format, width, depth, act, out)
        .is_some_and(|canonical| canonical_sorted_equal(canonical, function.clone()))
}

/// Static contract parsed from a verified `pkg.gguf::MulMat` packed call node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedMulMatSpec {
    pub format: Format,
    pub width: i64,
    pub depth: i64,
    pub activation_dtype: DataType,
    pub output_dtype: DataType,
}

/// Static bank geometry and route count for a weighted, shared-activation MLP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
        self.function_typed(DataType::Float32, DataType::Float32)
    }

    pub fn function_typed(
        self,
        activation_dtype: DataType,
        output_dtype: DataType,
    ) -> Option<FunctionProto> {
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
            || !is_float_compute_dtype(activation_dtype)
            || !is_float_compute_dtype(output_dtype)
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
        for (bank, output, format, shape) in [
            ("Gate", "gate_bank", gate, vec![experts, hidden, depth]),
            ("Up", "up_bank", up, vec![experts, hidden, depth]),
            ("Down", "down_bank", down, vec![experts, width, hidden]),
        ] {
            push(
                "DequantizePacked",
                &[bank],
                output,
                vec![string_attr("format", format.name()), ints("shape", shape)],
            );
        }
        let (x_eff, mix_eff) = if activation_dtype == DataType::Float32 {
            ("X", "Mix")
        } else {
            push(
                "Cast",
                &["X"],
                "x_f32",
                vec![int_attr("to", i64::from(DataType::Float32.to_onnx()))],
            );
            push(
                "Cast",
                &["Mix"],
                "mix_f32",
                vec![int_attr("to", i64::from(DataType::Float32.to_onnx()))],
            );
            ("x_f32", "mix_f32")
        };
        push("Cast", &["Ids"], "ids64", vec![int_attr("to", 7)]);
        push(
            "Constant",
            &[],
            "minus_one",
            vec![int_attr("value_int", -1)],
        );
        push("Constant", &[], "zero_id", vec![int_attr("value_int", 0)]);
        push("Equal", &["ids64", "minus_one"], "skipped", vec![]);
        push("Where", &["skipped", "zero_id", "ids64"], "routes", vec![]);
        push(
            "GroupedMatMul",
            &[x_eff, "gate_bank", "routes"],
            "gate",
            vec![int_attr("transB", 1)],
        );
        push(
            "GroupedMatMul",
            &[x_eff, "up_bank", "routes"],
            "up",
            vec![int_attr("transB", 1)],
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
            vec![int_attr("transB", 1)],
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
        push("Unsqueeze", &[mix_eff, "axis_two"], "weights", vec![]);
        push("Mul", &["selected", "weights"], "weighted", vec![]);
        let sum_out = if output_dtype == DataType::Float32 {
            "Y"
        } else {
            "y_f32"
        };
        push(
            "ReduceSum",
            &["weighted", "axis_one"],
            sum_out,
            vec![int_attr("keepdims", 0)],
        );
        if output_dtype != DataType::Float32 {
            push(
                "Cast",
                &["y_f32"],
                "Y",
                vec![int_attr("to", i64::from(output_dtype.to_onnx()))],
            );
        }
        let overload = if activation_dtype == DataType::Float32 && output_dtype == DataType::Float32
        {
            format!(
                "{}__{}__{}__{experts}__{hidden}__{depth}__{width}__{selections}",
                gate.name(),
                up.name(),
                down.name()
            )
        } else {
            format!(
                "{}__{}__{}__{experts}__{hidden}__{depth}__{width}__{selections}__{}__{}",
                gate.name(),
                up.name(),
                down.name(),
                dtype_tag(activation_dtype)?,
                dtype_tag(output_dtype)?,
            )
        };
        Some(FunctionProto {
            name: PACKED_EXPERT_MLP.into(),
            domain: DOMAIN.into(),
            overload,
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

    fn parse_typed(overload: &str) -> Option<(Self, DataType, DataType)> {
        let parts: Vec<_> = overload.split("__").collect();
        let (base, act, out) = match parts.as_slice() {
            [a, b, c, d, e, f, g, h] => (
                [*a, *b, *c, *d, *e, *f, *g, *h],
                DataType::Float32,
                DataType::Float32,
            ),
            [a, b, c, d, e, f, g, h, act, out] => {
                let act = parse_float_compute_tag(act)?;
                let out = parse_float_compute_tag(out)?;
                if act == DataType::Float32 && out == DataType::Float32 {
                    return None;
                }
                ([*a, *b, *c, *d, *e, *f, *g, *h], act, out)
            }
            _ => return None,
        };
        let [gate, up, down, experts, hidden, depth, width, selections] = base;
        Some((
            Self {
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
            },
            act,
            out,
        ))
    }
}

pub fn verifies_packed_expert_mlp(function: &FunctionProto) -> bool {
    function.domain == DOMAIN
        && function.name == PACKED_EXPERT_MLP
        && PackedExpertMlp::parse_typed(&function.overload)
            .and_then(|(cfg, act, out)| cfg.function_typed(act, out))
            .is_some_and(|canonical| canonical_sorted_equal(canonical, function.clone()))
}

/// FLOAT-accumulated grouped banks sharing a rank-two activation across their routes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedRouted {
    pub gate: Format,
    pub up: Option<Format>,
    pub shape: [i64; 3],
    /// When `true`, route IDs equal to `-1` are masked and produce zero output
    /// (matching `ai.ggml::MulMatId` skip semantics). When `false`, route IDs
    /// pass directly to `GroupedMatMul` so negative routes keep standard ONNX
    /// out-of-bounds validation semantics.
    pub skip_minus_one: bool,
}

impl PackedRouted {
    pub fn function(self) -> Option<FunctionProto> {
        self.function_typed(DataType::Float32, DataType::Float32)
    }

    pub fn function_typed(
        self,
        activation_dtype: DataType,
        output_dtype: DataType,
    ) -> Option<FunctionProto> {
        let [experts, width, depth] = self.shape;
        if self.shape.iter().any(|&n| n <= 0)
            || !is_float_compute_dtype(activation_dtype)
            || !is_float_compute_dtype(output_dtype)
            || ![Some(self.gate), self.up]
                .into_iter()
                .flatten()
                .all(|fmt| depth % fmt.block().0 as i64 == 0)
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
        let x_eff = if activation_dtype == DataType::Float32 {
            "X"
        } else {
            push(
                "Cast",
                &["X"],
                "x_f32",
                vec![int_attr("to", i64::from(DataType::Float32.to_onnx()))],
            );
            "x_f32"
        };
        let routes_input = if self.skip_minus_one {
            push("Cast", &["Ids"], "ids", vec![int_attr("to", 7)]);
            push(
                "Constant",
                &[],
                "minus_one",
                vec![int_attr("value_int", -1)],
            );
            push("Constant", &[], "zero_id", vec![int_attr("value_int", 0)]);
            push("Equal", &["ids", "minus_one"], "skipped", vec![]);
            push("Where", &["skipped", "zero_id", "ids"], "routes", vec![]);
            "routes"
        } else {
            "Ids"
        };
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
                        string_attr("format", format.name()),
                        ints("shape", self.shape.to_vec()),
                    ],
                );
                let out_name = if !self.skip_minus_one
                    && self.up.is_none()
                    && output_dtype == DataType::Float32
                {
                    "Y"
                } else {
                    result
                };
                push(
                    "GroupedMatMul",
                    &[x_eff, bank, routes_input],
                    out_name,
                    vec![int_attr("transB", 1)],
                );
            }
        }
        if self.skip_minus_one {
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
            let where_out = if output_dtype == DataType::Float32 {
                "Y"
            } else {
                "y_f32"
            };
            push("Where", &["skip_mask", "zero", selected], where_out, vec![]);
            if output_dtype != DataType::Float32 {
                push(
                    "Cast",
                    &["y_f32"],
                    "Y",
                    vec![int_attr("to", i64::from(output_dtype.to_onnx()))],
                );
            }
        } else if self.up.is_some() {
            let out_name = if output_dtype == DataType::Float32 {
                "Y"
            } else {
                "activated"
            };
            push("SwiGLU", &["gate", "up"], out_name, vec![]);
            if output_dtype != DataType::Float32 {
                push(
                    "Cast",
                    &["activated"],
                    "Y",
                    vec![int_attr("to", i64::from(output_dtype.to_onnx()))],
                );
            }
        } else if output_dtype != DataType::Float32 {
            push(
                "Cast",
                &["gate"],
                "Y",
                vec![int_attr("to", i64::from(output_dtype.to_onnx()))],
            );
        }
        let mut input = vec!["X".into(), "W".into(), "Ids".into()];
        if self.up.is_some() {
            input.push("Up".into());
        }
        let base = format!(
            "{}__{}__{experts}__{width}__{depth}",
            self.gate.name(),
            self.up.map_or("-", Format::name)
        );
        let mode_suffix = if self.skip_minus_one { "" } else { "__strict" };
        let overload = if activation_dtype == DataType::Float32 && output_dtype == DataType::Float32
        {
            format!("{base}{mode_suffix}")
        } else {
            format!(
                "{base}{mode_suffix}__{}__{}",
                dtype_tag(activation_dtype)?,
                dtype_tag(output_dtype)?,
            )
        };
        Some(FunctionProto {
            name: if self.up.is_some() {
                crate::ai_ggml::MUL_MAT_ID_SWIGLU
            } else {
                crate::ai_ggml::MUL_MAT_ID
            }
            .into(),
            domain: DOMAIN.into(),
            overload,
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

    fn parse_typed(overload: &str) -> Option<(Self, DataType, DataType)> {
        let parts: Vec<_> = overload.split("__").collect();
        let ([gate, up, experts, width, depth], skip_minus_one, act, out) = match parts.as_slice() {
            [a, b, c, d, e] => (
                [*a, *b, *c, *d, *e],
                true,
                DataType::Float32,
                DataType::Float32,
            ),
            [a, b, c, d, e, "strict"] => (
                [*a, *b, *c, *d, *e],
                false,
                DataType::Float32,
                DataType::Float32,
            ),
            [a, b, c, d, e, act, out] => {
                let act = parse_float_compute_tag(act)?;
                let out = parse_float_compute_tag(out)?;
                if act == DataType::Float32 && out == DataType::Float32 {
                    return None;
                }
                ([*a, *b, *c, *d, *e], true, act, out)
            }
            [a, b, c, d, e, "strict", act, out] => {
                let act = parse_float_compute_tag(act)?;
                let out = parse_float_compute_tag(out)?;
                if act == DataType::Float32 && out == DataType::Float32 {
                    return None;
                }
                ([*a, *b, *c, *d, *e], false, act, out)
            }
            _ => return None,
        };
        Some((
            Self {
                gate: Format::parse(gate)?,
                up: if up == "-" {
                    None
                } else {
                    Some(Format::parse(up)?)
                },
                shape: [
                    experts.parse().ok()?,
                    width.parse().ok()?,
                    depth.parse().ok()?,
                ],
                skip_minus_one,
            },
            act,
            out,
        ))
    }
}

pub fn verifies_packed_routed(function: &FunctionProto) -> bool {
    function.domain == DOMAIN
        && matches!(
            function.name.as_str(),
            crate::ai_ggml::MUL_MAT_ID | crate::ai_ggml::MUL_MAT_ID_SWIGLU
        )
        && PackedRouted::parse_typed(&function.overload)
            .and_then(|(cfg, act, out)| cfg.function_typed(act, out))
            .is_some_and(|canonical| canonical_sorted_equal(canonical, function.clone()))
}

/// Packed GGUF embedding/row gather with a portable `DequantizePacked` + `Gather`/`GatherND` body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedGetRows {
    pub format: Format,
    pub shape: Vec<i64>,
    pub batch_dims: i64,
    pub output_dtype: DataType,
}

impl PackedGetRows {
    pub fn function(&self) -> Option<FunctionProto> {
        let &width = self.shape.last()?;
        if self.shape.len() < 2
            || self.shape.iter().any(|&dim| dim <= 0)
            || self.batch_dims < 0
            || self.batch_dims > 2
            || self.batch_dims as usize != self.shape.len() - 2
            || width % self.format.block().0 as i64 != 0
            || !is_dequantize_output_dtype(self.output_dtype)
        {
            return None;
        }
        let mut dq_attrs = vec![
            string_attr("format", self.format.name()),
            ints("shape", self.shape.clone()),
        ];
        if self.output_dtype != DataType::Float32 {
            dq_attrs.push(int_attr(
                "output_dtype",
                i64::from(self.output_dtype.to_onnx()),
            ));
        }
        let mut nodes = vec![NodeProto {
            op_type: "DequantizePacked".into(),
            input: vec!["W".into()],
            output: vec!["decoded".into()],
            attribute: dq_attrs,
            ..Default::default()
        }];
        if self.batch_dims == 0 {
            nodes.push(NodeProto {
                op_type: "Gather".into(),
                input: vec!["decoded".into(), "Ids".into()],
                output: vec!["Y".into()],
                attribute: vec![int_attr("axis", 0)],
                ..Default::default()
            });
        } else {
            nodes.push(NodeProto {
                op_type: "Cast".into(),
                input: vec!["Ids".into()],
                output: vec!["ids64".into()],
                attribute: vec![int_attr("to", i64::from(DataType::Int64.to_onnx()))],
                ..Default::default()
            });
            nodes.push(NodeProto {
                op_type: "Constant".into(),
                output: vec!["neg_one".into()],
                attribute: vec![ints("value_ints", vec![-1])],
                ..Default::default()
            });
            nodes.push(NodeProto {
                op_type: "Unsqueeze".into(),
                input: vec!["ids64".into(), "neg_one".into()],
                output: vec!["tuples".into()],
                ..Default::default()
            });
            nodes.push(NodeProto {
                op_type: "GatherND".into(),
                input: vec!["decoded".into(), "tuples".into()],
                output: vec!["Y".into()],
                attribute: vec![int_attr("batch_dims", self.batch_dims)],
                ..Default::default()
            });
        }
        Some(FunctionProto {
            domain: DOMAIN.into(),
            name: PACKED_GET_ROWS.into(),
            overload: format!(
                "{}__{}__b{}__{}",
                self.format.name(),
                format_dims(&self.shape),
                self.batch_dims,
                dtype_tag(self.output_dtype)?,
            ),
            input: vec!["W".into(), "Ids".into()],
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
        let [format, dims, batch, dtype] = parts.as_slice() else {
            return None;
        };
        let batch_dims = batch.strip_prefix('b')?.parse().ok()?;
        Some(Self {
            format: Format::parse(format)?,
            shape: parse_dims(dims)?,
            batch_dims,
            output_dtype: parse_dequantize_output_tag(dtype)?,
        })
    }
}

pub fn verifies_packed_get_rows(function: &FunctionProto) -> bool {
    function.domain == DOMAIN
        && function.name == PACKED_GET_ROWS
        && PackedGetRows::parse(&function.overload)
            .and_then(|cfg| cfg.function())
            .is_some_and(|canonical| canonical_sorted_equal(canonical, function.clone()))
}

/// Packed GGUF full tensor dequantization with a portable `DequantizePacked` body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedDequantize {
    pub format: Format,
    pub shape: Vec<i64>,
    pub output_dtype: DataType,
}

impl PackedDequantize {
    pub fn function(&self) -> Option<FunctionProto> {
        let &width = self.shape.last()?;
        if self.shape.iter().any(|&dim| dim <= 0)
            || width % self.format.block().0 as i64 != 0
            || !is_dequantize_output_dtype(self.output_dtype)
        {
            return None;
        }
        let mut dq_attrs = vec![
            string_attr("format", self.format.name()),
            ints("shape", self.shape.clone()),
        ];
        if self.output_dtype != DataType::Float32 {
            dq_attrs.push(int_attr(
                "output_dtype",
                i64::from(self.output_dtype.to_onnx()),
            ));
        }
        Some(FunctionProto {
            domain: DOMAIN.into(),
            name: PACKED_DEQUANTIZE.into(),
            overload: format!(
                "{}__{}__{}",
                self.format.name(),
                format_dims(&self.shape),
                dtype_tag(self.output_dtype)?,
            ),
            input: vec!["W".into()],
            output: vec!["Y".into()],
            node: vec![NodeProto {
                op_type: "DequantizePacked".into(),
                input: vec!["W".into()],
                output: vec!["Y".into()],
                attribute: dq_attrs,
                ..Default::default()
            }],
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 29,
            }],
            ..Default::default()
        })
    }

    fn parse(overload: &str) -> Option<Self> {
        let parts: Vec<_> = overload.split("__").collect();
        let [format, dims, dtype] = parts.as_slice() else {
            return None;
        };
        Some(Self {
            format: Format::parse(format)?,
            shape: parse_dims(dims)?,
            output_dtype: parse_dequantize_output_tag(dtype)?,
        })
    }
}

pub fn verifies_packed_dequantize(function: &FunctionProto) -> bool {
    function.domain == DOMAIN
        && function.name == PACKED_DEQUANTIZE
        && PackedDequantize::parse(&function.overload)
            .and_then(|cfg| cfg.function())
            .is_some_and(|canonical| canonical_sorted_equal(canonical, function.clone()))
}

/// Dense F16/BF16 weight projection `[width, depth]` with portable Cast+Transpose+MatMul body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HalfMulMat {
    pub weight_dtype: DataType,
    pub width: i64,
    pub depth: i64,
    pub activation_dtype: DataType,
    pub output_dtype: DataType,
}

impl HalfMulMat {
    pub fn function(self) -> Option<FunctionProto> {
        if !matches!(self.weight_dtype, DataType::Float16 | DataType::BFloat16)
            || !is_float_compute_dtype(self.activation_dtype)
            || !is_float_compute_dtype(self.output_dtype)
            || self.width <= 0
            || self.depth <= 0
        {
            return None;
        }
        let mut nodes = vec![
            NodeProto {
                op_type: "Cast".into(),
                input: vec!["W".into()],
                output: vec!["w_f32".into()],
                attribute: vec![int_attr("to", i64::from(DataType::Float32.to_onnx()))],
                ..Default::default()
            },
            NodeProto {
                op_type: "Transpose".into(),
                input: vec!["w_f32".into()],
                output: vec!["transposed".into()],
                attribute: vec![ints("perm", vec![1, 0])],
                ..Default::default()
            },
        ];
        let x_eff = if self.activation_dtype == DataType::Float32 {
            "X"
        } else {
            nodes.push(NodeProto {
                op_type: "Cast".into(),
                input: vec!["X".into()],
                output: vec!["x_f32".into()],
                attribute: vec![int_attr("to", i64::from(DataType::Float32.to_onnx()))],
                ..Default::default()
            });
            "x_f32"
        };
        let mm_out = if self.output_dtype == DataType::Float32 {
            "Y"
        } else {
            "y_f32"
        };
        nodes.push(NodeProto {
            op_type: "MatMul".into(),
            input: vec![x_eff.into(), "transposed".into()],
            output: vec![mm_out.into()],
            ..Default::default()
        });
        if self.output_dtype != DataType::Float32 {
            nodes.push(NodeProto {
                op_type: "Cast".into(),
                input: vec!["y_f32".into()],
                output: vec!["Y".into()],
                attribute: vec![int_attr("to", i64::from(self.output_dtype.to_onnx()))],
                ..Default::default()
            });
        }
        Some(FunctionProto {
            domain: DOMAIN.into(),
            name: PACKED_MUL_MAT.into(),
            overload: format!(
                "half__{}__{}__{}__{}__{}",
                dtype_tag(self.weight_dtype)?,
                self.width,
                self.depth,
                dtype_tag(self.activation_dtype)?,
                dtype_tag(self.output_dtype)?,
            ),
            input: vec!["X".into(), "W".into()],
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
        let ["half", weight, width, depth, act, out] = parts.as_slice() else {
            return None;
        };
        let weight_dtype = match *weight {
            "f16" => DataType::Float16,
            "bf16" => DataType::BFloat16,
            _ => return None,
        };
        Some(Self {
            weight_dtype,
            width: width.parse().ok()?,
            depth: depth.parse().ok()?,
            activation_dtype: parse_float_compute_tag(act)?,
            output_dtype: parse_float_compute_tag(out)?,
        })
    }
}

pub fn verifies_half_mul_mat(function: &FunctionProto) -> bool {
    function.domain == DOMAIN
        && function.name == PACKED_MUL_MAT
        && HalfMulMat::parse(&function.overload)
            .and_then(HalfMulMat::function)
            .is_some_and(|canonical| canonical_sorted_equal(canonical, function.clone()))
}

/// EP-agnostic parsed contract for any verified `pkg.gguf` model-local call node.
///
/// Kept free of any EP-private `pkg.nxrt._private` operator names so the core
/// IR, loader, shape inference, and session layers never construct private EP
/// nodes. Native execution providers lower [`VerifiedGgufOp`] into their own
/// private ops inside EP crates (via `onnx-runtime-ep-nxrt-ops`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifiedGgufOp {
    PackedMulMat(PackedMulMatSpec),
    HalfMulMat(HalfMulMat),
    PackedRouted {
        config: PackedRouted,
        activation_dtype: DataType,
        output_dtype: DataType,
    },
    PackedExpertMlp {
        config: PackedExpertMlp,
        activation_dtype: DataType,
        output_dtype: DataType,
    },
    PackedGetRows(PackedGetRows),
    PackedDequantize(PackedDequantize),
}

impl VerifiedGgufOp {
    pub const fn output_dtype(&self) -> DataType {
        match self {
            Self::PackedMulMat(spec) => spec.output_dtype,
            Self::HalfMulMat(spec) => spec.output_dtype,
            Self::PackedRouted { output_dtype, .. } => *output_dtype,
            Self::PackedExpertMlp { output_dtype, .. } => *output_dtype,
            Self::PackedGetRows(spec) => spec.output_dtype,
            Self::PackedDequantize(spec) => spec.output_dtype,
        }
    }
}

/// Verify any canonical `pkg.gguf` model-local function declaration and return its tag.
pub fn verify_tag(function: &FunctionProto) -> Option<u8> {
    if function.domain != DOMAIN {
        return None;
    }
    if verifies_packed_mul_mat(function) {
        return Some(PACKED_MUL_MAT_TAG);
    }
    if verifies_half_mul_mat(function) {
        return Some(HALF_MUL_MAT_TAG);
    }
    if verifies_packed_expert_mlp(function) {
        return Some(PACKED_EXPERT_MLP_TAG);
    }
    if verifies_packed_routed(function) {
        return Some(PACKED_ROUTED_TAG);
    }
    if verifies_packed_get_rows(function) {
        return Some(PACKED_GET_ROWS_TAG);
    }
    if verifies_packed_dequantize(function) {
        return Some(PACKED_DEQUANTIZE_TAG);
    }
    None
}

/// Parse a verified `pkg.gguf` call node into its EP-agnostic [`VerifiedGgufOp`].
pub fn parse_verified(node: &Node) -> Option<VerifiedGgufOp> {
    if node.domain != DOMAIN || !node.attributes.is_empty() {
        return None;
    }
    let tag = node.verified_function_specialization()?.get();
    match tag {
        PACKED_MUL_MAT_TAG if node.op_type == PACKED_MUL_MAT => {
            let (format, width, depth, activation_dtype, output_dtype) = geometry(&node.overload)?;
            Some(VerifiedGgufOp::PackedMulMat(PackedMulMatSpec {
                format,
                width,
                depth,
                activation_dtype,
                output_dtype,
            }))
        }
        HALF_MUL_MAT_TAG if node.op_type == PACKED_MUL_MAT => Some(VerifiedGgufOp::HalfMulMat(
            HalfMulMat::parse(&node.overload)?,
        )),
        PACKED_EXPERT_MLP_TAG if node.op_type == PACKED_EXPERT_MLP => {
            let (config, activation_dtype, output_dtype) =
                PackedExpertMlp::parse_typed(&node.overload)?;
            Some(VerifiedGgufOp::PackedExpertMlp {
                config,
                activation_dtype,
                output_dtype,
            })
        }
        PACKED_ROUTED_TAG => {
            let (config, activation_dtype, output_dtype) =
                PackedRouted::parse_typed(&node.overload)?;
            let expected_op = if config.up.is_some() {
                crate::ai_ggml::MUL_MAT_ID_SWIGLU
            } else {
                crate::ai_ggml::MUL_MAT_ID
            };
            if node.op_type != expected_op {
                return None;
            }
            Some(VerifiedGgufOp::PackedRouted {
                config,
                activation_dtype,
                output_dtype,
            })
        }
        PACKED_GET_ROWS_TAG if node.op_type == PACKED_GET_ROWS => Some(
            VerifiedGgufOp::PackedGetRows(PackedGetRows::parse(&node.overload)?),
        ),
        PACKED_DEQUANTIZE_TAG if node.op_type == PACKED_DEQUANTIZE => Some(
            VerifiedGgufOp::PackedDequantize(PackedDequantize::parse(&node.overload)?),
        ),
        _ => None,
    }
}

/// Verify `function` directly and parse `node` without mutating it.
pub fn parse_for_function(node: &Node, function: &FunctionProto) -> Option<VerifiedGgufOp> {
    let tag = verify_tag(function)?;
    let mut tagged = node.clone();
    tagged.set_verified_function_specialization(NonZeroU8::new(tag));
    parse_verified(&tagged)
}

/// Return the declared output dtype of a verified `pkg.gguf` call node.
pub fn verified_output_dtype(node: &Node) -> Option<DataType> {
    parse_verified(node).map(|op| op.output_dtype())
}

/// Stamp verified `pkg.gguf` specialization tags on every matching call node in
/// `graph` and its subgraphs based on `graph.model_functions`.
pub fn stamp_verified_in_graph(graph: &mut crate::Graph) {
    if graph.model_functions.is_empty() {
        return;
    }
    let verified: std::collections::HashMap<crate::ModelFunctionKey, NonZeroU8> = graph
        .model_functions
        .iter()
        .filter_map(|(key, func)| {
            verify_tag(&func.declaration)
                .and_then(NonZeroU8::new)
                .map(|tag| (key.clone(), tag))
        })
        .collect();
    if verified.is_empty() {
        return;
    }
    stamp_verified_recursive(graph, &verified);
}

fn stamp_verified_recursive(
    graph: &mut crate::Graph,
    verified: &std::collections::HashMap<crate::ModelFunctionKey, NonZeroU8>,
) {
    let matches: Vec<(crate::NodeId, NonZeroU8)> = graph
        .nodes()
        .iter()
        .filter_map(|(id, node)| {
            let key = crate::ModelFunctionKey::new(node.domain(), &node.op_type, &node.overload);
            verified.get(&key).copied().map(|tag| (id, tag))
        })
        .collect();
    for (id, tag) in matches {
        graph
            .node_mut(id)
            .set_verified_function_specialization(Some(tag));
    }
    let subgraph_keys: Vec<_> = graph.subgraphs().keys().cloned().collect();
    for (owner, attr) in subgraph_keys {
        if let Some(sub) = graph.subgraph_mut(owner, &attr) {
            stamp_verified_recursive(sub, verified);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_ggml::{DEQUANTIZE, GET_ROWS, MUL_MAT};
    use crate::{Node, NodeId, ValueId};

    const COMPUTE_DTYPES: [DataType; 3] =
        [DataType::Float32, DataType::Float16, DataType::BFloat16];
    const DEQUANT_DTYPES: [DataType; 4] = [
        DataType::Float32,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Float64,
    ];

    fn make_call(op_type: &str, overload: &str, inputs: usize, tag: u8) -> Node {
        let mut call = Node::new(
            NodeId(0),
            op_type,
            (0..inputs).map(|i| Some(ValueId(i as u32))).collect(),
            vec![ValueId(inputs as u32)],
        );
        call.domain = DOMAIN.into();
        call.overload = overload.into();
        call.set_verified_function_specialization(NonZeroU8::new(tag));
        call
    }

    #[test]
    fn canonical_functions_verify_and_parse_across_all_valid_dtypes() {
        for &fmt in Format::ALL {
            for act in COMPUTE_DTYPES {
                for out in COMPUTE_DTYPES {
                    let func = packed_mul_mat_typed(fmt, 64, 256, act, out)
                        .expect("packed_mul_mat_typed should succeed");
                    let tag = verify_tag(&func).expect("packed MulMat should verify");
                    assert_eq!(tag, PACKED_MUL_MAT_TAG);

                    let call = make_call(MUL_MAT, &func.overload, 2, tag);
                    assert_eq!(verified_output_dtype(&call), Some(out));

                    let parsed = parse_verified(&call).expect("MulMat should parse");
                    assert_eq!(
                        parsed,
                        VerifiedGgufOp::PackedMulMat(PackedMulMatSpec {
                            format: fmt,
                            width: 64,
                            depth: 256,
                            activation_dtype: act,
                            output_dtype: out,
                        })
                    );
                    assert_eq!(parse_for_function(&call, &func), Some(parsed));

                    // Tampering with body must fail verification.
                    let mut tampered = func.clone();
                    tampered.node[0].op_type = "Identity".into();
                    assert_eq!(verify_tag(&tampered), None);
                }
            }
        }

        // Dense F16/BF16 HalfMulMat across all 18 valid (W, X, Y) combinations.
        for weight in [DataType::Float16, DataType::BFloat16] {
            for act in COMPUTE_DTYPES {
                for out in COMPUTE_DTYPES {
                    let expected = HalfMulMat {
                        weight_dtype: weight,
                        width: 64,
                        depth: 128,
                        activation_dtype: act,
                        output_dtype: out,
                    };
                    let func = expected.function().expect("HalfMulMat should build");
                    let tag = verify_tag(&func).expect("HalfMulMat should verify");
                    assert_eq!(tag, HALF_MUL_MAT_TAG);

                    let call = make_call(MUL_MAT, &func.overload, 2, tag);
                    assert_eq!(verified_output_dtype(&call), Some(out));
                    assert_eq!(
                        parse_verified(&call),
                        Some(VerifiedGgufOp::HalfMulMat(expected))
                    );
                }
            }
        }

        let q4k = Format::Q4K;
        let q6k = Format::Q6K;
        let q8_0 = Format::Q8_0;

        // Routed MulMatId, MulMatIdSwiGLU, and PackedExpertMlp across all 9 (X, Y) combos
        // and both skip_minus_one modes.
        for act in COMPUTE_DTYPES {
            for out in COMPUTE_DTYPES {
                for skip_minus_one in [true, false] {
                    let routed_cfg = PackedRouted {
                        gate: q4k,
                        up: None,
                        shape: [4, 64, 256],
                        skip_minus_one,
                    };
                    let routed = routed_cfg
                        .function_typed(act, out)
                        .expect("MulMatId should build");
                    assert_eq!(verify_tag(&routed), Some(PACKED_ROUTED_TAG));
                    let call = make_call(
                        crate::ai_ggml::MUL_MAT_ID,
                        &routed.overload,
                        3,
                        PACKED_ROUTED_TAG,
                    );
                    assert_eq!(
                        parse_verified(&call),
                        Some(VerifiedGgufOp::PackedRouted {
                            config: routed_cfg,
                            activation_dtype: act,
                            output_dtype: out,
                        })
                    );

                    let swiglu_cfg = PackedRouted {
                        gate: q4k,
                        up: Some(q6k),
                        shape: [4, 64, 256],
                        skip_minus_one,
                    };
                    let swiglu = swiglu_cfg
                        .function_typed(act, out)
                        .expect("MulMatIdSwiGLU should build");
                    assert_eq!(verify_tag(&swiglu), Some(PACKED_ROUTED_TAG));
                    let call = make_call(
                        crate::ai_ggml::MUL_MAT_ID_SWIGLU,
                        &swiglu.overload,
                        4,
                        PACKED_ROUTED_TAG,
                    );
                    assert_eq!(
                        parse_verified(&call),
                        Some(VerifiedGgufOp::PackedRouted {
                            config: swiglu_cfg,
                            activation_dtype: act,
                            output_dtype: out,
                        })
                    );
                }

                let mlp_cfg = PackedExpertMlp {
                    formats: [q4k, q4k, q6k],
                    experts: 4,
                    hidden: 256,
                    depth: 256,
                    width: 64,
                    selections: 2,
                };
                let mlp = mlp_cfg
                    .function_typed(act, out)
                    .expect("PackedExpertMlp should build");
                assert_eq!(verify_tag(&mlp), Some(PACKED_EXPERT_MLP_TAG));
                let call = make_call(PACKED_EXPERT_MLP, &mlp.overload, 6, PACKED_EXPERT_MLP_TAG);
                assert_eq!(
                    parse_verified(&call),
                    Some(VerifiedGgufOp::PackedExpertMlp {
                        config: mlp_cfg,
                        activation_dtype: act,
                        output_dtype: out,
                    })
                );
            }
        }

        // GetRows and Dequantize across all 4 valid float output dtypes.
        for out in DEQUANT_DTYPES {
            let get_rows_cfg = PackedGetRows {
                format: q8_0,
                shape: vec![16, 64],
                batch_dims: 0,
                output_dtype: out,
            };
            let get_rows = get_rows_cfg
                .clone()
                .function()
                .expect("GetRows should build");
            let tag = verify_tag(&get_rows).expect("GetRows should verify");
            assert_eq!(tag, PACKED_GET_ROWS_TAG);
            let call = make_call(GET_ROWS, &get_rows.overload, 2, tag);
            assert_eq!(verified_output_dtype(&call), Some(out));
            assert_eq!(
                parse_verified(&call),
                Some(VerifiedGgufOp::PackedGetRows(get_rows_cfg))
            );

            let deq_cfg = PackedDequantize {
                format: q4k,
                shape: vec![8, 256],
                output_dtype: out,
            };
            let deq = deq_cfg.clone().function().expect("Dequantize should build");
            let tag = verify_tag(&deq).expect("Dequantize should verify");
            assert_eq!(tag, PACKED_DEQUANTIZE_TAG);
            let call = make_call(DEQUANTIZE, &deq.overload, 1, tag);
            assert_eq!(verified_output_dtype(&call), Some(out));
            assert_eq!(
                parse_verified(&call),
                Some(VerifiedGgufOp::PackedDequantize(deq_cfg))
            );
        }
    }
}
