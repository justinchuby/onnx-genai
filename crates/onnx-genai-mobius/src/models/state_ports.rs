//! Shared explicit state-port contracts; tasks alone choose public IO names.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Value},
};
use onnx_genai_metadata::{
    BatchLayout, DecoderStateGroup, DecoderStateInitializer, DecoderStatePort, LiteralValue,
    ScalarValue, ShapeRecurrence, StateAliasing, StateGroupCapabilities, StateKind, StatePortRole,
    StateReuse, StateUpdate, TensorContract, TensorDimension,
};
use onnx_runtime_ir::DataType;
use std::collections::BTreeSet;
fn invalid(s: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("causal state port: {s}"))
}
pub(crate) enum PortMode {
    Fixed(i64),
    Bounded {
        axis: usize,
        name: &'static str,
        max: usize,
    },
    Append {
        max: usize,
        role: StatePortRole,
    },
}
pub(crate) fn port(
    graph: &mut GraphBuilder,
    layer: usize,
    role: &str,
    shape: &[i64],
    dtype: DataType,
    mode: PortMode,
) -> Result<(Value, DecoderStatePort)> {
    let contract_dtype = match dtype {
        DataType::Int64 => "int64",
        DataType::Float8E4M3FN => "float8_e4m3fn",
        DataType::Float16 => "float16",
        DataType::BFloat16 => "bfloat16",
        DataType::Float32 => "float32",
        _ => return Err(invalid(format!("unsupported state storage type {dtype:?}"))),
    };
    let (variable, seed, append, kind) = match mode {
        PortMode::Fixed(seed) => (None, seed, false, None),
        PortMode::Bounded { axis, name, max } => (Some((axis, name, max)), 0, false, None),
        PortMode::Append { max, role } => (Some((2, "past_tokens", max)), 0, true, Some(role)),
    };
    let input = if append {
        format!("past_key_values.{layer}.{role}")
    } else {
        format!("past_state.{layer}.{role}")
    };
    let output = if append {
        format!("present.{layer}.{role}")
    } else {
        format!("present_state.{layer}.{role}")
    };
    let mut dims = Vec::new();
    let mut contract_shape = Vec::new();
    let mut initial = Vec::new();
    for (axis, &n) in shape.iter().enumerate() {
        if let Some((v, name, _)) = variable
            && axis == v
        {
            dims.push(graph.symbol(name)?);
            contract_shape.push(TensorDimension::Symbol(name.into()));
            initial.push(TensorDimension::Fixed(0));
        } else {
            dims.push(usize::try_from(n).map_err(|_| invalid(format!("state port {role:?} dimension {axis}={n} must be nonnegative and fit the platform")))?.into());
            contract_shape.push(TensorDimension::Fixed(n));
            initial.push(TensorDimension::Fixed(n));
        }
    }
    let tensor = graph.input(&input, dtype, dims)?;
    let contract = TensorContract {
        dtype: contract_dtype.into(),
        shape: contract_shape,
        optional: false,
        batch_layout: BatchLayout::RequestAligned { axis: 0 },
        padding: Vec::new(),
    };
    let initial = TensorContract {
        shape: initial,
        ..contract.clone()
    };
    let value = if dtype == DataType::Int64 {
        ScalarValue::Integer(seed)
    } else {
        ScalarValue::Float(seed as f64)
    };
    Ok((
        tensor,
        DecoderStatePort {
            contract,
            recurrence: variable.map_or(ShapeRecurrence::Invariant, |(axis, _, _)| {
                ShapeRecurrence::Bounded {
                    axis,
                    max: String::new(),
                }
            }),
            maximum_extent: variable.map(|(_, _, max)| max),
            initializer: Some(DecoderStateInitializer {
                origin: onnx_genai_metadata::DecoderStateInitializerOrigin::Literal,
                contract: initial,
                value: LiteralValue::Scalar(value),
            }),
            role: kind,
            layer: Some(layer),
            batch_axis: Some(0),
            input,
            output,
        },
    ))
}
pub(crate) fn group(name: String, ports: Vec<DecoderStatePort>, append: bool) -> DecoderStateGroup {
    DecoderStateGroup {
        name,
        kind: if append {
            StateKind::FullAttention
        } else {
            StateKind::Recurrent
        },
        properties: None,
        sequence_axis: append.then_some(2),
        layout: if append {
            "head_major_bnsh"
        } else {
            "explicit"
        }
        .into(),
        aliasing: StateAliasing::Forbidden,
        update: Some(if append {
            StateUpdate::Append
        } else {
            StateUpdate::Replace
        }),
        reuse: StateReuse {
            prefix_reusable: false,
            evictable_prefix: false,
        },
        capabilities: StateGroupCapabilities {
            rollback_positions: None,
            snapshot: true,
            fork: true,
            cascade: BTreeSet::new(),
        },
        quantization: None,
        ports,
    }
}

/// One actual Int32 coordinate sequence, carried by replacement rather than KV
/// append. Its empty initializer has no invented coordinate values.
pub(crate) fn position_history(
    graph: &mut GraphBuilder,
    batch: onnx_runtime_ir::Dim,
    past: onnx_runtime_ir::Dim,
    max: usize,
) -> Result<(Value, DecoderStateGroup)> {
    if max == 0 || i64::try_from(max).is_err() {
        return Err(invalid(format!(
            "position history capacity {max} must be positive and fit int64"
        )));
    }
    let input = "past_position_history";
    let output = "present_position_history";
    let value = graph.input(input, DataType::Int32, vec![batch, past])?;
    let contract = TensorContract {
        dtype: "int32".into(),
        shape: vec![
            TensorDimension::Symbol("batch".into()),
            TensorDimension::Symbol("past_tokens".into()),
        ],
        optional: false,
        batch_layout: BatchLayout::RequestAligned { axis: 0 },
        padding: Vec::new(),
    };
    let initializer = DecoderStateInitializer {
        origin: onnx_genai_metadata::DecoderStateInitializerOrigin::Literal,
        contract: TensorContract {
            shape: vec![
                TensorDimension::Symbol("batch".into()),
                TensorDimension::Fixed(0),
            ],
            ..contract.clone()
        },
        value: LiteralValue::Elements(Vec::new()),
    };
    let port = DecoderStatePort {
        input: input.into(),
        output: output.into(),
        role: None,
        layer: None,
        batch_axis: Some(0),
        contract,
        initializer: Some(initializer),
        recurrence: ShapeRecurrence::Bounded {
            axis: 1,
            max: String::new(),
        },
        maximum_extent: Some(max),
    };
    Ok((value, group("position_history".into(), vec![port], false)))
}
