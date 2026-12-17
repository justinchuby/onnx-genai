//! Wire contracts for explicit GGUF decoding and fused expert bodies.

use crate::{
    Attribute, DataType, Graph, Node, RUNTIME_DOMAIN, ValueId, dequantize_packed::Metadata,
    dequantize_packed_gather, packed_matmul, quantized_grouped,
};

pub const DEQUANTIZE: &str = "Dequantize";
pub const GET_ROWS: &str = "GetRows";
pub const MUL_MAT_ID_SWIGLU: &str = "MulMatIdSwiGLU";
pub const PARALLEL_MUL_MAT: &str = "ParallelMulMat";
pub const PACKED_EXPERT_MLP: &str = "PackedExpertMlp";

fn port(
    graph: &Graph,
    id: ValueId,
    label: &str,
    types: &[DataType],
    rank: Option<usize>,
) -> Result<(), String> {
    let value = graph.value(id);
    if value.dtype() != DataType::Undefined && !types.contains(&value.dtype()) {
        return Err(format!(
            "{label} has type {:?}; use {types:?}",
            value.dtype()
        ));
    }
    if let (Some(rank), Some(shape)) = (rank, value.tensor_shape())
        && shape.len() != rank
    {
        return Err(format!("{label} has rank {}; use rank {rank}", shape.len()));
    }
    Ok(())
}

fn dim(graph: &Graph, id: ValueId, axis: usize) -> Option<usize> {
    graph.value(id).tensor_shape()?.get(axis)?.as_static()
}

fn same(actual: Option<usize>, expected: Option<usize>, label: &str) -> Result<(), String> {
    if let (Some(actual), Some(expected)) = (actual, expected)
        && actual != expected
    {
        return Err(format!("{label} is {actual}; expected {expected}"));
    }
    Ok(())
}

fn bank(
    graph: &Graph,
    id: ValueId,
    node: &Node,
    format: &str,
    shape: &str,
) -> Result<Metadata, String> {
    port(graph, id, format, &[DataType::Uint8], Some(1))?;
    let mut descriptor = Node::new(node.id, DEQUANTIZE, vec![], vec![]);
    for (src, dest) in [(format, "format"), (shape, "shape")] {
        let value = node.attr(src).ok_or_else(|| format!("provide {src:?}"))?;
        descriptor.attributes.insert(dest.into(), value.clone());
    }
    if let Some(dtype) = node.attr("output_dtype") {
        descriptor
            .attributes
            .insert("output_dtype".into(), dtype.clone());
    }
    let meta = Metadata::from_node(&descriptor)?;
    same(dim(graph, id, 0), Some(meta.packed_bytes()), format)?;
    Ok(meta)
}

pub(super) fn lower(graph: &Graph, node: &Node) -> Result<Node, String> {
    if node.op_type == PARALLEL_MUL_MAT {
        return lower_parallel(graph, node);
    }
    let [Some(y)] = node.outputs.as_slice() else {
        return Err("provide one output".into());
    };
    let allowed: &[&str] = match node.op_type.as_str() {
        DEQUANTIZE | GET_ROWS => &["format", "shape", "output_dtype"],
        MUL_MAT_ID_SWIGLU => &["format", "shape", "up_format", "output_dtype"],
        PACKED_EXPERT_MLP => &[
            "format",
            "shape",
            "up_format",
            "down_format",
            "down_shape",
            "mixture_selections",
            "output_dtype",
        ],
        _ => unreachable!("ai.ggml dispatch selects the quantized wire operators"),
    };
    if let Some(key) = node
        .attributes
        .keys()
        .find(|key| !allowed.contains(&key.as_str()))
    {
        return Err(format!("remove unsupported attribute {key:?}"));
    }

    let mut lowered = node.clone();
    lowered.domain = RUNTIME_DOMAIN.into();
    lowered.version = Some(1);
    match (node.op_type.as_str(), node.inputs.as_slice()) {
        (DEQUANTIZE, [Some(w)]) => {
            let meta = bank(graph, *w, node, "format", "shape")?;
            port(
                graph,
                *y,
                "output",
                &[meta.dtype()],
                Some(meta.shape().len()),
            )?;
            for (axis, &extent) in meta.shape().iter().enumerate() {
                same(
                    dim(graph, *y, axis),
                    Some(extent),
                    "decoded output dimension",
                )?;
            }
            lowered.domain.clear();
            lowered.op_type = "DequantizePacked".into();
            lowered.version = Some(29);
        }
        (GET_ROWS, [Some(w), Some(ids)]) => {
            let meta = bank(graph, *w, node, "format", "shape")?;
            let [batch @ .., _, width] = meta.shape() else {
                return Err("GetRows requires bank shape [...,rows,width]".into());
            };
            if batch.len() > 2 {
                return Err("GetRows bank supports up to two batch axes".into());
            }
            port(
                graph,
                *ids,
                "indices",
                &[DataType::Int32, DataType::Int64],
                Some(batch.len() + 1),
            )?;
            port(graph, *y, "output", &[meta.dtype()], Some(batch.len() + 2))?;
            for (axis, &size) in batch.iter().enumerate() {
                same(dim(graph, *ids, axis), Some(size), "indices batch extent")?;
                same(dim(graph, *y, axis), Some(size), "output batch extent")?;
            }
            same(
                dim(graph, *y, batch.len()),
                dim(graph, *ids, batch.len()),
                "output rows",
            )?;
            same(
                dim(graph, *y, batch.len() + 1),
                Some(*width),
                "output width",
            )?;
            if !batch.is_empty() {
                lowered
                    .attributes
                    .insert("batch_dims".into(), Attribute::Int(batch.len() as i64));
            }
            lowered.op_type = dequantize_packed_gather::OP.into();
        }
        (
            MUL_MAT_ID_SWIGLU | PACKED_EXPERT_MLP,
            [Some(x), Some(gate), Some(ids), Some(up), rest @ ..],
        ) => {
            const FLOAT_DTYPES: &[DataType] =
                &[DataType::Float32, DataType::Float16, DataType::BFloat16];
            lowered.attributes.insert(
                quantized_grouped::SKIP_MINUS_ONE.into(),
                crate::Attribute::Int(1),
            );
            let rank = super::routed_activation_rank(graph, *x, *ids)?;
            port(graph, *x, "activation", FLOAT_DTYPES, Some(rank))?;
            port(
                graph,
                *ids,
                "expert IDs",
                &[DataType::Int32, DataType::Int64],
                Some(2),
            )?;
            let gate = bank(graph, *gate, node, "format", "shape")?;
            let &[groups, hidden, depth] = gate.shape() else {
                return Err("provide gate/up shape [experts,hidden,depth]".into());
            };
            if groups == 0 || hidden == 0 || depth == 0 {
                return Err("use positive gate/up dimensions".into());
            }
            bank(graph, *up, node, "up_format", "shape")?;
            same(dim(graph, *x, rank - 1), Some(depth), "activation width")?;
            same(
                dim(graph, *x, 0),
                dim(graph, *ids, 0),
                "activation/route rows",
            )?;
            let rows = dim(graph, *ids, 0);
            let selections = dim(graph, *ids, 1);
            let y_dtype = graph.value(*y).dtype();
            if y_dtype != DataType::Undefined
                && node.attr("output_dtype").is_none()
                && y_dtype != DataType::Float32
            {
                lowered.attributes.insert(
                    "output_dtype".into(),
                    crate::Attribute::Int(i64::from(y_dtype.to_onnx())),
                );
            }
            if node.op_type == MUL_MAT_ID_SWIGLU {
                if !rest.is_empty() {
                    return Err(
                        "MulMatIdSwiGLU requires exactly activation, gate, IDs, and up inputs"
                            .into(),
                    );
                }
                port(graph, *y, "output", FLOAT_DTYPES, Some(3))?;
                same(dim(graph, *y, 0), rows, "output rows")?;
                same(dim(graph, *y, 1), selections, "output selections")?;
                same(dim(graph, *y, 2), Some(hidden), "output width")?;
                lowered.op_type = quantized_grouped::PACKED_SWIGLU_OP.into();
            } else {
                let (down, mixture) = match rest {
                    [Some(down)] if node.attr("mixture_selections").is_none() => (*down, None),
                    [Some(down), Some(weights)] => {
                        let count = node
                            .attr("mixture_selections")
                            .and_then(crate::Attribute::as_int)
                            .and_then(|count| usize::try_from(count).ok())
                            .filter(|&count| count > 0)
                            .ok_or("provide positive mixture_selections with mixture weights")?;
                        same(selections, Some(count), "route count")?;
                        port(graph, *weights, "mixture weights", FLOAT_DTYPES, Some(2))?;
                        same(dim(graph, *weights, 0), rows, "mixture rows")?;
                        same(dim(graph, *weights, 1), Some(count), "mixture width")?;
                        (*down, Some(count))
                    }
                    _ => {
                        return Err(
                            "PackedExpertMlp requires down weights and an optional mixture input"
                                .into(),
                        );
                    }
                };
                let down = bank(graph, down, node, "down_format", "down_shape")?;
                let &[down_groups, width, inner] = down.shape() else {
                    return Err("provide down_shape [experts,width,hidden]".into());
                };
                if down_groups != groups || inner != hidden || width == 0 {
                    return Err("down bank must match gate expert count and hidden width, with positive output width".into());
                }
                if mixture.is_some() {
                    port(graph, *y, "mixture output", FLOAT_DTYPES, Some(2))?;
                    same(dim(graph, *y, 0), rows, "mixture output rows")?;
                    same(dim(graph, *y, 1), Some(width), "mixture output width")?;
                } else {
                    port(graph, *y, "expert output", FLOAT_DTYPES, Some(3))?;
                    let flattened = match (rows, selections) {
                        (Some(rows), Some(selections)) => Some(
                            rows.checked_mul(selections)
                                .ok_or("route extent overflows")?,
                        ),
                        _ => None,
                    };
                    same(dim(graph, *y, 0), flattened, "flattened output rows")?;
                    same(dim(graph, *y, 1), Some(1), "output slot dimension")?;
                    same(dim(graph, *y, 2), Some(width), "output width")?;
                }
                lowered.op_type = quantized_grouped::PACKED_EXPERT_MLP_OP.into();
            }
        }
        _ => return Err("provide the required inputs in the ai.ggml operator signature".into()),
    }
    Ok(lowered)
}

fn lower_parallel(graph: &Graph, node: &Node) -> Result<Node, String> {
    use packed_matmul::ProjectionStage;

    if let Some(key) = node.attributes.keys().find(|key| {
        !matches!(
            key.as_str(),
            "depth"
                | "widths"
                | "weight_dtypes"
                | "swiglu"
                | "slice_swish"
                | "divisor"
                | "sigmoid_mean_groups"
        )
    }) {
        return Err(format!(
            "remove unsupported ParallelMulMat attribute {key:?}"
        ));
    }
    let metadata = packed_matmul::parallel_metadata(node)?;
    if !matches!(metadata.stage, Some(ProjectionStage::SliceSwish(_)))
        && (node.attr("divisor").is_some() || node.attr("sigmoid_mean_groups").is_some())
    {
        return Err("divisor and sigmoid_mean_groups require a Slice-Swish stage".into());
    }

    // parallel_metadata validated every slot and the number of each kind of port.
    let mut inputs = node.inputs.iter().flatten().copied();
    let x = inputs.next().ok_or("provide the shared activation")?;
    port(graph, x, "activation", &[DataType::Float32], Some(2))?;
    same(dim(graph, x, 1), Some(metadata.depth), "activation width")?;
    let validate_weight = |id, width: usize, depth: usize, dtype| {
        if dtype == DataType::Uint8 {
            let (block, block_bytes) = crate::dequantize_packed::Format::Q8_0.block();
            if !depth.is_multiple_of(block) {
                return Err(format!(
                    "packed projection depth {depth} must be a multiple of {block}"
                ));
            }
            let bytes = width
                .checked_mul(depth / block)
                .and_then(|n| n.checked_mul(block_bytes))
                .ok_or("parallel packed weight size overflows")?;
            port(graph, id, "packed weights", &[dtype], Some(1))?;
            same(dim(graph, id, 0), Some(bytes), "packed weight bytes")
        } else {
            port(graph, id, "dense weights", &[dtype], Some(2))?;
            same(dim(graph, id, 0), Some(width), "weight width")?;
            same(dim(graph, id, 1), Some(depth), "weight depth")
        }
    };
    for (&(width, dtype), id) in metadata.banks.iter().zip(inputs.by_ref()) {
        validate_weight(id, width, metadata.depth, dtype)?;
    }
    if let Some(stage) = &metadata.stage {
        let depth = match stage {
            ProjectionStage::SwiGlu(stage) => metadata.banks[stage.gate].0,
            ProjectionStage::SliceSwish(stage) => stage.width,
        };
        validate_weight(
            inputs
                .next()
                .ok_or("provide the dependent projection weights")?,
            stage.down_width(),
            depth,
            stage.down_dtype(),
        )?;
    }
    for (id, width) in node
        .outputs
        .iter()
        .flatten()
        .copied()
        .zip(metadata.output_widths())
    {
        port(graph, id, "output", &[DataType::Float32], Some(2))?;
        same(dim(graph, id, 0), dim(graph, x, 0), "output rows")?;
        same(dim(graph, id, 1), Some(width), "projection width")?;
    }

    let mut lowered = node.clone();
    lowered.domain = RUNTIME_DOMAIN.into();
    lowered.op_type = packed_matmul::PARALLEL_OP.into();
    lowered.version = Some(1);
    Ok(lowered)
}
