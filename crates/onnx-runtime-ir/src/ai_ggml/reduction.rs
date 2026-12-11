//! Geometry shared by wire validation, shape inference, and Native CPU.

use crate::{DataType, Graph, Node, RUNTIME_DOMAIN, checked_numel};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    SumRows,
    Mean,
    CumSum,
    ArgMax,
    CountEqual,
}

impl Reduction {
    pub const ALL: [Self; 6] = [
        Self::Sum,
        Self::SumRows,
        Self::Mean,
        Self::CumSum,
        Self::ArgMax,
        Self::CountEqual,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Sum => "Sum",
            Self::SumRows => "SumRows",
            Self::Mean => "Mean",
            Self::CumSum => "CumSum",
            Self::ArgMax => "ArgMax",
            Self::CountEqual => "CountEqual",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.name() == name)
    }

    pub fn signature(
        self,
        dtype: DataType,
        dims: &[usize],
    ) -> Result<(DataType, Vec<usize>), String> {
        let rank = dims.len();
        if !(1..=4).contains(&rank)
            || dims.contains(&0)
            || checked_numel(dims).is_none_or(|n| n > i32::MAX as usize)
        {
            return Err(format!(
                "{} requires one through four positive static dimensions with an INT32 element count",
                self.name()
            ));
        }
        match self {
            Self::Sum
                if matches!(
                    dtype,
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16
                ) =>
            {
                Ok((dtype, vec![1]))
            }
            Self::CountEqual if dtype == DataType::Int32 => Ok((DataType::Int64, vec![1])),
            Self::ArgMax if dtype == DataType::Float32 && rank == 2 => {
                Ok((DataType::Int32, vec![dims[0]]))
            }
            Self::CumSum if dtype == DataType::Float32 => Ok((dtype, dims.to_vec())),
            Self::SumRows | Self::Mean if dtype == DataType::Float32 => {
                let mut out = dims.to_vec();
                out[rank - 1] = 1;
                Ok((dtype, out))
            }
            Self::Sum => Err("Sum requires FLOAT, FLOAT16 or BFLOAT16 X".into()),
            Self::CountEqual => Err("CountEqual requires INT32 A and B".into()),
            Self::ArgMax => Err("ArgMax requires rank-two FLOAT X [rows, columns]".into()),
            _ => Err(format!("{} requires FLOAT X", self.name())),
        }
    }
}

pub(super) fn lower(graph: &Graph, node: &Node, op: Reduction) -> Result<Node, String> {
    let (arity, inputs) = (
        if op == Reduction::CountEqual { 2 } else { 1 },
        &node.inputs,
    );
    let [Some(out)] = node.outputs.as_slice() else {
        return Err(format!("declare one {} output", op.name()));
    };
    if inputs.len() != arity || !node.attributes.is_empty() {
        return Err(format!(
            "provide {} {arity} inputs and no attributes",
            op.name()
        ));
    }
    let mut parsed = inputs.iter().map(|id| {
        let value = id
            .map(|id| graph.value(id))
            .ok_or_else(|| format!("bind every {} input", op.name()))?;
        let dims = value
            .tensor_shape()
            .and_then(|dims| {
                dims.iter()
                    .map(|d| d.as_static())
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| format!("declare static {} input dimensions", op.name()))?;
        Ok::<_, String>((value.dtype, dims))
    });
    let (dtype, dims) = parsed.next().ok_or("provide the first reduction input")??;
    if let Some(other) = parsed.next() {
        if other? != (dtype, dims.clone()) {
            return Err("CountEqual requires A and B with matching INT32 shapes".into());
        }
    }
    let (dtype, shape) = op.signature(dtype, &dims)?;
    super::arithmetic::validate_output(graph, *out, op.name(), dtype, &shape)?;
    let mut lowered = node.clone();
    lowered.domain = RUNTIME_DOMAIN.into();
    lowered.version = Some(1);
    Ok(lowered)
}

/// Parse the target geometry and validate exact right-aligned repeat factors.
pub fn repeat_back_shape(
    node: &Node,
    dtype: DataType,
    source: &[usize],
) -> Result<Vec<usize>, String> {
    if dtype != DataType::Float32 {
        return Err("RepeatBack requires FLOAT X".into());
    }
    let target = node
        .attr("shape")
        .and_then(crate::Attribute::as_ints)
        .filter(|_| node.attributes.len() == 1)
        .and_then(|shape| shape.iter().map(|&n| usize::try_from(n).ok()).collect())
        .ok_or("RepeatBack requires one integer list attribute shape")?;
    let target = super::arithmetic::validate_shape(target, "RepeatBack target shape")?;
    super::arithmetic::validate_shape(source.to_vec(), "RepeatBack X")?;
    if target.len() > source.len()
        || source
            .iter()
            .rev()
            .zip(target.iter().rev())
            .any(|(&s, &t)| s % t != 0)
    {
        return Err(format!(
            "RepeatBack X shape {source:?} must be whole multiples of right-aligned target {target:?}"
        ));
    }
    Ok(target)
}

pub(super) fn lower_repeat_back(graph: &Graph, node: &Node) -> Result<Node, String> {
    let ([Some(x)], [Some(out)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err("provide RepeatBack one input X and one output".into());
    };
    let dtype = graph.value(*x).dtype;
    let source = super::arithmetic::shape(graph, *x, "RepeatBack X")?;
    let target = repeat_back_shape(node, dtype, &source)?;
    super::arithmetic::validate_output(graph, *out, super::REPEAT_BACK, dtype, &target)?;
    let mut lowered = node.clone();
    lowered.domain = RUNTIME_DOMAIN.into();
    lowered.version = Some(1);
    Ok(lowered)
}

pub fn get_rows_back_shape(
    node: &Node,
    updates: &[usize],
    ids: &[usize],
) -> Result<[usize; 2], String> {
    let &[count, width] = updates else {
        return Err("GetRowsBack requires rank-two updates DY".into());
    };
    if ids != [count] {
        return Err(format!(
            "GetRowsBack requires one ID per update row, expected [{count}]"
        ));
    }
    let rows = node
        .attr("rows")
        .and_then(crate::Attribute::as_int)
        .filter(|_| node.attributes.len() == 1)
        .and_then(|rows| usize::try_from(rows).ok())
        .ok_or("GetRowsBack requires one positive integer attribute rows")?;
    super::arithmetic::validate_shape(updates.to_vec(), "GetRowsBack DY")?;
    super::arithmetic::validate_shape(vec![rows, width], "GetRowsBack output")?;
    Ok([rows, width])
}

pub(super) fn lower_get_rows_back(graph: &Graph, node: &Node) -> Result<Node, String> {
    let ([Some(dy), Some(ids)], [Some(out)]) = (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err("provide GetRowsBack inputs DY and IDs and one output".into());
    };
    if !matches!(
        graph.value(*dy).dtype,
        DataType::Float32 | DataType::Float16
    ) || graph.value(*ids).dtype != DataType::Int32
    {
        return Err("GetRowsBack requires FLOAT or FLOAT16 DY and INT32 IDs".into());
    }
    let updates = super::arithmetic::shape(graph, *dy, "GetRowsBack DY")?;
    let ids = super::arithmetic::shape(graph, *ids, "GetRowsBack IDs")?;
    let output = get_rows_back_shape(node, &updates, &ids)?;
    super::arithmetic::validate_output(
        graph,
        *out,
        super::GET_ROWS_BACK,
        DataType::Float32,
        &output,
    )?;
    let mut lowered = node.clone();
    lowered.domain = RUNTIME_DOMAIN.into();
    lowered.version = Some(1);
    Ok(lowered)
}
