//! Elementwise rules: unary activations, broadcasting binary/variadic ops, and
//! `Where`. Binary/variadic integer ops also propagate shape-data so arithmetic
//! *on* shape vectors (e.g. `Concat`-of-dims + 1) resolves symbolically.

use crate::context::InferenceContext;
use crate::dim_expr::DimExpr;
use crate::error::ShapeInferError;
use crate::infer::ANON_SYMBOL_FLOOR;
use crate::registry::InferenceRegistry;
use crate::shape_data::ShapeData;

/// Shape- and dtype-preserving unary op (`Relu`, `Gelu`, `Erf`, `Tanh`,
/// `Sigmoid`, `Sqrt`, …).
pub fn unary(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    if let Some(t) = ctx.input_type(0).cloned() {
        ctx.set_output_type(0, t);
    }
    Ok(())
}

fn bias_add(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    for (index, (name, rank)) in [("X", 3), ("bias", 1), ("skip", 3)].into_iter().enumerate() {
        if let Some(actual) = ctx.input_rank(index)
            && actual != rank
        {
            return Err(ShapeInferError::Invalid {
                op: "BiasAdd".into(),
                detail: format!("{name} must have rank {rank}, got {actual}"),
            });
        }
    }
    unary(ctx)
}

fn scaled_silu(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    if let Some(rank) = ctx.input_rank(1)
        && rank != 0
    {
        return Err(ShapeInferError::Invalid {
            op: "ScaledSiLU".into(),
            detail: format!("scale must be a scalar, got rank {rank}"),
        });
    }
    unary(ctx)
}

fn is_all_finite(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    ctx.set_output(0, onnx_runtime_ir::DataType::Bool, Vec::new());
    Ok(())
}

fn linear_attention_gate(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    unary(ctx)?;
    if ctx.node.outputs().get(1).is_some_and(Option::is_some) {
        if !ctx.has_input(3) {
            return Err(ShapeInferError::Invalid {
                op: "LinearAttentionGate".into(),
                detail: "input b is required when beta is requested".into(),
            });
        }
        if let Some(beta) = ctx.input_type(3).cloned() {
            ctx.set_output_type(1, beta);
        }
    }
    Ok(())
}

fn trig(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let node = ctx.node;
    let opset = ctx.opset(node.domain());
    if let Some(reason) = ctx.input_dtype(0).and_then(|dtype| {
        onnx_runtime_ir::trig::bf16_unsupported_reason(&node.op_type, node.domain(), opset, dtype)
    }) {
        return Err(ShapeInferError::Invalid {
            op: node.op_type.clone(),
            detail: reason,
        });
    }
    unary(ctx)
}

fn standard_math(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use onnx_runtime_ir::standard_math::{DTYPES, Math};

    let name = ctx.op().to_owned();
    let invalid = |detail| ShapeInferError::Invalid {
        op: name.clone(),
        detail,
    };
    let op = Math::from_node(ctx.node).map_err(invalid)?;
    if ctx.num_inputs() != op.input_count()
        || ctx.num_outputs() != 1
        || (0..op.input_count()).any(|i| !ctx.has_input(i))
    {
        return Err(invalid(format!(
            "expected {} input(s) and one output",
            op.input_count()
        )));
    }
    if let Some(rank) = ctx.input_rank(0) {
        op.axis(rank).map_err(invalid)?;
    }
    for i in 0..op.input_count() {
        if let Some(dtype) = ctx.input_dtype(i)
            && !DTYPES.contains(&dtype)
        {
            return Err(invalid(format!(
                "input {i} is {dtype:?}; expected f16, bf16, f32 or f64"
            )));
        }
    }
    if op.input_count() == 1 {
        return unary(ctx);
    }
    if let (Some(a), Some(b)) = (ctx.input_dtype(0), ctx.input_dtype(1))
        && a != b
    {
        return Err(invalid(format!(
            "A and B must have the same dtype, got {a:?} and {b:?}"
        )));
    }
    if let (Some(a), Some(b)) = (ctx.input_shape(0), ctx.input_shape(1)) {
        if a.len() != b.len()
            || a.iter()
                .zip(b)
                .any(|(x, y)| matches!((x.as_const(), y.as_const()), (Some(x), Some(y)) if x != y))
        {
            return Err(invalid(format!(
                "A and B must have identical shapes (no broadcasting), got {a:?} and {b:?}"
            )));
        }
        let shape = a
            .iter()
            .zip(b)
            .map(|(x, y)| {
                if y.as_const().is_some()
                    || (x.as_symbol().is_some_and(|s| s.0 >= ANON_SYMBOL_FLOOR)
                        && y.as_symbol().is_some_and(|s| s.0 < ANON_SYMBOL_FLOOR))
                {
                    y.clone()
                } else {
                    x.clone()
                }
            })
            .collect();
        if let Some(dtype) = ctx.input_dtype(0).or_else(|| ctx.input_dtype(1)) {
            ctx.set_output(0, dtype, shape);
        }
    } else if let Some(t) = ctx.input_type(0).or_else(|| ctx.input_type(1)).cloned() {
        ctx.set_output_type(0, t);
    }
    Ok(())
}

/// Broadcasting binary op (`Add`, `Sub`, `Mul`, `Div`, `Pow`, …).
pub fn binary(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let a = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let b = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    let dtype = ctx.input_dtype(0).or_else(|| ctx.input_dtype(1));
    if let (Some(a), Some(b), Some(dtype)) = (a, b, dtype) {
        let shape = ctx.broadcast(&a, &b)?;
        ctx.set_output(0, dtype, shape);
    }
    // Shape-data: arithmetic on small integer shape vectors.
    let op = ctx.op().to_owned();
    let a = ctx.input_shape_data(0).cloned();
    let b = ctx.input_shape_data(1).cloned();
    if let Some(sd) = binary_shape_data(&op, a.as_ref(), b.as_ref(), || ctx.fresh_dim()) {
        ctx.set_output_shape_data(0, sd);
    }
    Ok(())
}

/// Shape-preserving logical negation (`Not`): output is always boolean.
pub fn logical_not(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    if let Some(shape) = ctx.input_shape(0).map(<[DimExpr]>::to_vec) {
        ctx.set_output(0, onnx_runtime_ir::DataType::Bool, shape);
    }
    Ok(())
}

/// Shape-preserving unary predicate (`IsInf`, `IsNaN`): output is boolean.
pub fn unary_predicate(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    if let Some(shape) = ctx.input_shape(0).map(<[DimExpr]>::to_vec) {
        ctx.set_output(0, onnx_runtime_ir::DataType::Bool, shape);
    }
    Ok(())
}

/// Broadcasting comparison or binary logical op: output is always boolean.
pub fn boolean_binary(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let a = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let b = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    if let (Some(a), Some(b)) = (a, b) {
        let shape = ctx.broadcast(&a, &b)?;
        ctx.set_output(0, onnx_runtime_ir::DataType::Bool, shape);
    }
    Ok(())
}

/// Variadic broadcasting op (`Min`, `Max`, `Sum`, `Mean`).
pub fn variadic(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let n = ctx.num_inputs();
    let mut acc: Option<Vec<DimExpr>> = None;
    let mut dtype = None;
    for i in 0..n {
        if let Some(s) = ctx.input_shape(i).map(<[DimExpr]>::to_vec) {
            dtype = dtype.or_else(|| ctx.input_dtype(i));
            acc = Some(match acc {
                None => s,
                Some(prev) => ctx.broadcast(&prev, &s)?,
            });
        }
    }
    if let (Some(shape), Some(dtype)) = (acc, dtype) {
        ctx.set_output(0, dtype, shape);
    }
    // Shape-data for two-operand Min/Max on shape vectors.
    if n == 2 {
        let op = ctx.op().to_owned();
        let a = ctx.input_shape_data(0).cloned();
        let b = ctx.input_shape_data(1).cloned();
        if let Some(sd) = binary_shape_data(&op, a.as_ref(), b.as_ref(), || ctx.fresh_dim()) {
            ctx.set_output_shape_data(0, sd);
        }
    }
    Ok(())
}

/// `Where(cond, x, y)`: broadcast of all three; dtype from the branches.
pub fn where_op(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let cond = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let x = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    let y = ctx.input_shape(2).map(<[DimExpr]>::to_vec);
    let dtype = ctx.input_dtype(1).or_else(|| ctx.input_dtype(2));
    if let (Some(cond), Some(x), Some(y), Some(dtype)) = (cond, x, y, dtype) {
        let xy = ctx.broadcast(&x, &y)?;
        let shape = ctx.broadcast(&cond, &xy)?;
        ctx.set_output(0, dtype, shape);
    }
    Ok(())
}

/// Elementwise arithmetic on two shape-data operands, with scalar broadcasting.
/// Returns `None` unless both operands are present, integer, and the op yields
/// a representable value for every element. A valid non-polynomial symbolic
/// quotient gets an unknown element, retaining the other shape-vector facts.
fn binary_shape_data(
    op: &str,
    a: Option<&ShapeData>,
    b: Option<&ShapeData>,
    mut fresh: impl FnMut() -> DimExpr,
) -> Option<ShapeData> {
    let (a, b) = (a?, b?);
    if a.float_elems.is_some() || b.float_elems.is_some() {
        return None;
    }
    let mut apply = |x: &DimExpr, y: &DimExpr| -> Option<DimExpr> {
        match op {
            "Add" => Some(x.add(y)),
            "Sub" => Some(x.sub(y)),
            "Mul" => Some(x.mul(y)),
            "Div" => match (x.as_const(), y.as_const()) {
                // ONNX integer Div truncates toward zero; DimExpr::checked_div
                // intentionally requires an exact polynomial quotient instead.
                (Some(a), Some(b)) => a.checked_div(b).map(DimExpr::constant),
                (_, Some(0)) => None,
                _ => Some(x.checked_div(y).unwrap_or_else(&mut fresh)),
            },
            "Min" => Some(if x == y {
                x.clone()
            } else {
                const_binop(x, y, i64::min).unwrap_or_else(&mut fresh)
            }),
            "Max" => Some(if x == y {
                x.clone()
            } else {
                const_binop(x, y, i64::max).unwrap_or_else(&mut fresh)
            }),
            _ => None,
        }
    };
    let elems = match (a.is_scalar(), b.is_scalar()) {
        (false, false) => {
            if a.elems.len() != b.elems.len() {
                return None;
            }
            a.elems
                .iter()
                .zip(&b.elems)
                .map(|(x, y)| apply(x, y))
                .collect::<Option<Vec<_>>>()?
        }
        (false, true) => {
            let y = b.elems.first()?;
            a.elems
                .iter()
                .map(|x| apply(x, y))
                .collect::<Option<Vec<_>>>()?
        }
        (true, false) => {
            let x = a.elems.first()?;
            b.elems
                .iter()
                .map(|y| apply(x, y))
                .collect::<Option<Vec<_>>>()?
        }
        (true, true) => vec![apply(a.elems.first()?, b.elems.first()?)?],
    };
    let dims = if a.is_scalar() && b.is_scalar() {
        Vec::new()
    } else {
        vec![elems.len()]
    };
    // Carry the operands' integer dtype rather than assuming Int64 (a shape
    // chain may be Int32); the values are identical, only the label differs.
    Some(ShapeData {
        dtype: a.dtype,
        dims,
        elems,
        float_elems: None,
    })
}

/// Apply `f` only when both operands are concrete constants.
fn const_binop(x: &DimExpr, y: &DimExpr, f: fn(i64, i64) -> i64) -> Option<DimExpr> {
    match (x.as_const(), y.as_const()) {
        (Some(a), Some(b)) => Some(DimExpr::constant(f(a, b))),
        _ => None,
    }
}

/// Register the elementwise family.
pub fn register(reg: &mut InferenceRegistry) {
    for (name, since) in onnx_runtime_ir::standard_math::OPS {
        reg.register("", name, since, standard_math);
    }
    for op in [
        "Relu",
        "Erf",
        "Tanh",
        "Sigmoid",
        "Sqrt",
        "Exp",
        "Log",
        "Neg",
        "Abs",
        "Reciprocal",
        "Softplus",
        "Softsign",
        "Floor",
        "Ceil",
        "Round",
        "Sign",
    ] {
        reg.register("", op, 1, unary);
    }
    for &(op, since) in onnx_runtime_ir::trig::OPS {
        reg.register("", op, since, trig);
    }
    for op in ["Clip", "Elu", "HardSigmoid", "LeakyRelu"] {
        reg.register("", op, 1, unary);
    }
    reg.register("", "Selu", 6, unary);
    reg.register("", "ThresholdedRelu", 10, unary);
    // Additional shape- and dtype-preserving activations, gated at their
    // `since_version`: `Shrink` (9), `Celu` (12), `HardSwish` (14), `Mish` (18).
    reg.register("", "Shrink", 9, unary);
    reg.register("", "Celu", 12, unary);
    reg.register("", "HardSwish", 14, unary);
    reg.register("", "Mish", 18, unary);
    reg.register("", "Hardmax", 13, unary);
    reg.register("", "LpNormalization", 1, unary);
    reg.register("", "GroupNormalization", 18, unary);
    reg.register("", "GroupNormalization", 21, unary);
    // `ai.onnx::Gelu` (opset 20): same-shape elementwise activation. Registered
    // at its since_version so shape-inference membership agrees with the CPU
    // kernel (also opset 20); the contrib `com.microsoft::Gelu` is separate.
    reg.register("", "Gelu", 20, unary);
    // `ai.onnx::Swish` (opset 24): elementwise x·sigmoid(alpha·x), same-shape.
    reg.register("", "Swish", 24, unary);
    for op in ["Add", "Sub", "Mul", "Div", "Pow"] {
        reg.register("", op, 1, binary);
    }
    reg.register("", "Mod", 10, binary);
    reg.register("", "BitShift", 11, binary);
    for op in ["BitwiseAnd", "BitwiseOr", "BitwiseXor"] {
        reg.register("", op, 18, binary);
    }
    reg.register("", "PRelu", 16, binary);
    for op in ["Less", "Greater", "Equal", "And", "Or", "Xor"] {
        reg.register("", op, 1, boolean_binary);
    }
    for op in ["LessOrEqual", "GreaterOrEqual"] {
        reg.register("", op, 12, boolean_binary);
    }
    reg.register("", "Not", 1, logical_not);
    reg.register("", "BitwiseNot", 18, unary);
    reg.register("", "IsNaN", 9, unary_predicate);
    reg.register("", "IsInf", 10, unary_predicate);
    for op in ["Min", "Max", "Sum", "Mean"] {
        reg.register("", op, 1, variadic);
    }
    reg.register("", "Where", 1, where_op);

    // com.microsoft elementwise activations (shape-preserving).
    for op in [
        "Gelu",
        "FastGelu",
        "BiasGelu",
        "QuickGelu",
        "Silu",
        "GatedAdd",
        "GatedRMSNorm",
    ] {
        reg.register("com.microsoft", op, 1, unary);
    }
    reg.register("com.microsoft", "BiasAdd", 1, bias_add);
    reg.register("com.microsoft", "ScaledSiLU", 1, scaled_silu);
    reg.register("com.microsoft", "IsAllFinite", 1, is_all_finite);
    reg.register(
        "com.microsoft",
        "LinearAttentionGate",
        1,
        linear_attention_gate,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::DataType;

    #[test]
    fn integer_division_shape_data_truncates_and_keeps_symbolic_vector_members() {
        let mut next = 100;
        let mut fresh = || {
            let d = DimExpr::symbol(onnx_runtime_ir::SymbolId(next));
            next += 1;
            d
        };
        let denominator = ShapeData::scalar(DataType::Int64, DimExpr::constant(3));
        let numerator = ShapeData::vector(
            DataType::Int64,
            vec![
                DimExpr::constant(8),
                DimExpr::constant(-8),
                DimExpr::constant(9),
            ],
        );
        let result =
            binary_shape_data("Div", Some(&numerator), Some(&denominator), &mut fresh).unwrap();
        assert_eq!(
            result
                .elems
                .iter()
                .map(DimExpr::as_const)
                .collect::<Vec<_>>(),
            vec![Some(2), Some(-2), Some(3)]
        );
        let symbolic = ShapeData::vector(
            DataType::Int64,
            vec![
                DimExpr::constant(2),
                DimExpr::symbol(onnx_runtime_ir::SymbolId(1)).add(&DimExpr::constant(2)),
                DimExpr::constant(9),
            ],
        );
        let result =
            binary_shape_data("Div", Some(&symbolic), Some(&denominator), &mut fresh).unwrap();
        assert_eq!(result.elems[0].as_const(), Some(0));
        assert!(result.elems[1].as_const().is_none());
        assert_eq!(result.elems[2].as_const(), Some(3));
        for (a, b) in [(8, 0), (i64::MIN, -1)] {
            let a = ShapeData::scalar(DataType::Int64, DimExpr::constant(a));
            let b = ShapeData::scalar(DataType::Int64, DimExpr::constant(b));
            assert!(binary_shape_data("Div", Some(&a), Some(&b), &mut fresh).is_none());
        }
    }

    #[test]
    fn shape_data_arithmetic_ignores_float_side_channels() {
        let float = ShapeData::float_scalar(DataType::Float32, 1.0);
        let integer = ShapeData::scalar(DataType::Int64, DimExpr::constant(2));

        assert_eq!(
            binary_shape_data("Add", Some(&float), Some(&integer), || panic!(
                "float arithmetic must not mint shape facts"
            )),
            None
        );
        assert_eq!(
            binary_shape_data("Add", Some(&integer), Some(&float), || panic!(
                "float arithmetic must not mint shape facts"
            )),
            None
        );
    }
}
