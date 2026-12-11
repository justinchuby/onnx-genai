use super::{emit_float_node, emit_node, int64_vector};
use crate::{Attribute, DataType, Graph, Node, NodeId, ValueId};

struct Axis {
    input: i64,
    kernel: i64,
    stride: i64,
    padding: i64,
    dilation: i64,
    output: i64,
}

impl Axis {
    fn new(
        input: i64,
        kernel: i64,
        stride: i64,
        padding: i64,
        dilation: i64,
    ) -> Result<Self, String> {
        let effective = (kernel - 1) * dilation + 1;
        let valid = input + 2 * padding - effective;
        if valid < 0 {
            return Err(format!(
                "Im2Col kernel span {effective} exceeds input {input} with padding {padding}; reduce the kernel or dilation or increase padding"
            ));
        }
        Ok(Self {
            input,
            kernel,
            stride,
            padding,
            dilation,
            output: valid / stride + 1,
        })
    }

    fn source(&self, window: i64, tap: i64) -> Option<i64> {
        let coordinate = window * self.stride + tap * self.dilation - self.padding;
        (0..self.input).contains(&coordinate).then_some(coordinate)
    }
}

fn reshape(graph: &mut Graph, src: ValueId, shape: &[i64]) -> ValueId {
    let shape = int64_vector(graph, shape);
    emit_float_node(graph, "Reshape", 14, vec![Some(src), Some(shape)])
}

fn cast(graph: &mut Graph, src: ValueId, dtype: DataType) -> ValueId {
    emit_node(
        graph,
        "Cast",
        13,
        vec![Some(src)],
        dtype,
        [("to", Attribute::Int(i64::from(dtype.to_onnx())))],
    )
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(input)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err("provide Im2Col input X and one patch output".into());
    };
    let x = graph.value(*input);
    let input_type = x.dtype;
    let output_type = graph.value(*output).dtype;
    if !matches!(
        (input_type, output_type),
        (DataType::Float32, DataType::Float32 | DataType::Float16)
            | (DataType::Float16, DataType::Float16)
    ) {
        return Err(
            "Im2Col needs FLOAT input and FLOAT or FLOAT16 output, or FLOAT16 input and output"
                .into(),
        );
    }
    let dims = x
        .tensor_shape()
        .and_then(|shape| {
            shape
                .iter()
                .map(|dim| {
                    dim.as_static()
                        .and_then(|n| i32::try_from(n).ok())
                        .filter(|&n| n > 0)
                        .map(i64::from)
                })
                .collect::<Option<Vec<_>>>()
        })
        .ok_or("declare Im2Col X with positive static dimensions at most INT32")?;
    let (batch, channels, height, width, rank) = match dims.as_slice() {
        &[n, c, w] => (n, c, 1, w, 1),
        &[n, c, h, w] => (n, c, h, w, 2),
        _ => return Err("Im2Col X must have layout [N,C,W] or [N,C,H,W]".into()),
    };
    for name in node.attributes.keys() {
        if !matches!(
            name.as_str(),
            "kernel_shape" | "strides" | "pads" | "dilations"
        ) {
            return Err(format!("remove unsupported Im2Col attribute {name:?}"));
        }
    }
    let attribute = |name, default, min| match node.attr(name) {
        None if name != "kernel_shape" => Ok(vec![default; rank]),
        Some(Attribute::Ints(values))
            if values.len() == rank
                && values.iter().all(|&v| v >= min && i32::try_from(v).is_ok()) =>
        {
            Ok(values.clone())
        }
        _ => Err(format!(
            "declare Im2Col {name} with {rank} spatial INT32 values >= {min}"
        )),
    };
    let kernel = attribute("kernel_shape", 1, 1)?;
    let strides = attribute("strides", 1, 1)?;
    let pads = attribute("pads", 0, i64::from(i32::MIN))?;
    let dilations = attribute("dilations", 1, 1)?;
    let w = Axis::new(
        width,
        kernel[rank - 1],
        strides[rank - 1],
        pads[rank - 1],
        dilations[rank - 1],
    )?;
    let h = if rank == 2 {
        Axis::new(height, kernel[0], strides[0], pads[0], dilations[0])?
    } else {
        Axis::new(1, 1, 1, 0, 1)?
    };
    let product = |dims: &[i64]| {
        dims.iter()
            .try_fold(1i64, |size, &dim| size.checked_mul(dim))
            .filter(|&size| size <= (i64::from(i32::MAX) - 3))
            .ok_or("Im2Col tensor extent exceeds INT32; use smaller input or patch geometry")
    };
    let pixels = product(&[height, width])?;
    product(&[batch, channels, pixels + 1])?;
    let positions = product(&[h.output, w.output])?;
    let taps = product(&[h.kernel, w.kernel])?;
    let per_channel = product(&[positions, taps])?;
    let patch_size = product(&[channels, taps])?;
    product(&[batch, positions, patch_size])?;
    let output_shape = if rank == 2 {
        vec![batch, h.output, w.output, patch_size]
    } else {
        vec![batch, w.output, patch_size]
    };
    if graph.value(*output).tensor_shape().is_some_and(|shape| {
        shape.len() != output_shape.len()
            || shape.iter().zip(&output_shape).any(|(dim, &size)| {
                dim.as_static()
                    .is_some_and(|actual| actual != size as usize)
            })
    }) {
        return Err(format!(
            "declare Im2Col output with patch shape {output_shape:?}"
        ));
    }

    // One zero pixel per channel handles padding. The lookup table is shared
    // across all batches and channels and follows ggml's patch/tap order.
    let mut table = Vec::new();
    table
        .try_reserve_exact(per_channel as usize)
        .map_err(|_| "cannot allocate Im2Col lookup table; use smaller patch geometry")?;
    for oh in 0..h.output {
        for ow in 0..w.output {
            for kh in 0..h.kernel {
                for kw in 0..w.kernel {
                    let pixel = h
                        .source(oh, kh)
                        .zip(w.source(ow, kw))
                        .map_or(pixels, |(y, x)| y * width + x);
                    table.push(pixel);
                }
            }
        }
    }
    let src = if input_type == DataType::Float16 {
        cast(graph, *input, DataType::Float32)
    } else {
        *input
    };
    let flattened = reshape(graph, src, &[batch, channels, pixels]);
    let sentinel = int64_vector(graph, &[0, 0, 0, 0, 0, 1]);
    let padded = emit_float_node(graph, "Pad", 13, vec![Some(flattened), Some(sentinel)]);
    let indices = int64_vector(graph, &table);
    let patches = emit_node(
        graph,
        "Gather",
        13,
        vec![Some(padded), Some(indices)],
        DataType::Float32,
        [("axis", Attribute::Int(2))],
    );
    let patches = reshape(graph, patches, &[batch, channels, positions, taps]);
    let patches = emit_node(
        graph,
        "Transpose",
        13,
        vec![Some(patches)],
        DataType::Float32,
        [("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
    );
    let mut result = if output_type == DataType::Float16 {
        let patches = reshape(graph, patches, &output_shape);
        let mut cast = Node::new(node.id, "Cast", vec![Some(patches)], vec![*output]);
        cast.version = Some(13);
        cast.attributes.insert(
            "to".into(),
            Attribute::Int(i64::from(output_type.to_onnx())),
        );
        cast
    } else {
        let shape = int64_vector(graph, &output_shape);
        let mut reshape = Node::new(
            node.id,
            "Reshape",
            vec![Some(patches), Some(shape)],
            vec![*output],
        );
        reshape.version = Some(14);
        reshape
    };
    result.name.clone_from(&node.name);
    Ok(result)
}
