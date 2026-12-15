use super::{CONV_3D, IM2COL, emit_float_node, emit_node, int64_vector};
use crate::{Attribute, DataType, Graph, Node, ValueId};

#[derive(Clone, Copy)]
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

fn shape(graph: &Graph, id: ValueId) -> Result<Vec<i64>, String> {
    graph
        .value(id)
        .tensor_shape()
        .and_then(|dims| {
            dims.iter()
                .map(|dim| {
                    dim.as_static()
                        .and_then(|n| i32::try_from(n).ok())
                        .filter(|&n| n > 0)
                        .map(i64::from)
                })
                .collect()
        })
        .ok_or_else(|| {
            "declare patch input and weights with positive static INT32 dimensions".into()
        })
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let convolution = node.op_type == CONV_3D;
    let volume = node.op_type != IM2COL;
    let ([Some(output)], (input, weights)) = (
        node.outputs.as_slice(),
        match (convolution, node.inputs.as_slice()) {
            (true, [Some(weights), Some(input)]) => (*input, Some(*weights)),
            (false, [Some(input)]) => (*input, None),
            _ => {
                return Err(format!(
                    "provide {} X and one output, with weights before X for Conv3d",
                    node.op_type
                ));
            }
        },
    ) else {
        return Err(format!("provide {} one output", node.op_type));
    };
    let input_type = graph.value(input).dtype();
    let output_type = graph.value(*output).dtype();
    if volume {
        let output_allowed = output_type == DataType::Float32
            || (convolution && output_type == DataType::Undefined)
            || (!convolution && output_type == DataType::Float16);
        if input_type != DataType::Float32 || !output_allowed {
            return Err(format!(
                "{} requires FLOAT input and FLOAT output, or FLOAT16 output for Im2Col3d",
                node.op_type
            ));
        }
    } else if !matches!(
        (input_type, output_type),
        (DataType::Float32, DataType::Float32 | DataType::Float16)
            | (DataType::Float16, DataType::Float16)
    ) {
        return Err(
            "Im2Col needs FLOAT input and FLOAT or FLOAT16 output, or FLOAT16 input and output"
                .into(),
        );
    }
    let dims = shape(graph, input)?;
    let (batch, channels, depth, height, width, rank) = match (volume, dims.as_slice()) {
        (false, &[n, c, w]) => (n, c, 1, 1, w, 1),
        (false, &[n, c, h, w]) => (n, c, 1, h, w, 2),
        (true, &[n, c, d, h, w]) => (n, c, d, h, w, 3),
        _ => {
            return Err(format!(
                "{} expects [N,C,W] or [N,C,H,W] for Im2Col, or [N,C,D,H,W] for 3D operations",
                node.op_type
            ));
        }
    };
    let filters = if let Some(weights) = weights {
        let wdims = shape(graph, weights)?;
        let &[filters, wc, kd, kh, kw] = wdims.as_slice() else {
            return Err("Conv3d weights must have shape [O,C,KD,KH,KW]".into());
        };
        if wc != channels
            || !matches!(
                graph.value(weights).dtype(),
                DataType::Float32 | DataType::Float16
            )
        {
            return Err(
                "Conv3d requires FLOAT or FLOAT16 weights with the same input channel count as X"
                    .into(),
            );
        }
        Some((filters, [kd, kh, kw]))
    } else {
        None
    };
    for name in node.attributes.keys() {
        if !matches!(
            name.as_str(),
            "kernel_shape" | "strides" | "pads" | "dilations"
        ) {
            return Err(format!(
                "remove unsupported {} attribute {name:?}",
                node.op_type
            ));
        }
    }
    let kernel = if let Some((_, kernel)) = filters {
        if node.attr("kernel_shape").is_some() {
            return Err(
                "remove Conv3d kernel_shape; the weights specify the kernel geometry".into(),
            );
        }
        kernel.to_vec()
    } else {
        patch_attribute(node, rank, "kernel_shape", 1, 1)?
    };
    let strides = patch_attribute(node, rank, "strides", 1, 1)?;
    let pads = patch_attribute(node, rank, "pads", 0, i64::from(i32::MIN))?;
    let dilations = patch_attribute(node, rank, "dilations", 1, 1)?;
    let w = Axis::new(
        width,
        kernel[rank - 1],
        strides[rank - 1],
        pads[rank - 1],
        dilations[rank - 1],
    )?;
    let h = if rank >= 2 {
        let axis = rank - 2;
        Axis::new(
            height,
            kernel[axis],
            strides[axis],
            pads[axis],
            dilations[axis],
        )?
    } else {
        Axis::new(1, 1, 1, 0, 1)?
    };
    let d = if volume {
        Axis::new(depth, kernel[0], strides[0], pads[0], dilations[0])?
    } else {
        Axis::new(1, 1, 1, 0, 1)?
    };
    let product = |dims: &[i64]| {
        dims.iter()
            .try_fold(1i64, |size, &dim| size.checked_mul(dim))
            .filter(|&size| size <= (i64::from(i32::MAX) - 3))
            .ok_or("Im2Col tensor extent exceeds INT32; use smaller input or patch geometry")
    };
    let pixels = product(&[depth, height, width])?;
    product(&[batch, channels, pixels + 1])?;
    let positions = product(&[d.output, h.output, w.output])?;
    let taps = product(&[d.kernel, h.kernel, w.kernel])?;
    let per_channel = product(&[positions, taps])?;
    let patch_size = product(&[channels, taps])?;
    product(&[batch, positions, patch_size])?;
    let output_shape = if let Some((filters, _)) = filters {
        product(&[filters, patch_size])?;
        product(&[batch, filters, positions])?;
        vec![batch * filters, d.output, h.output, w.output]
    } else if volume {
        vec![batch * d.output, h.output, w.output, patch_size]
    } else if rank == 2 {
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
    for od in 0..d.output {
        for oh in 0..h.output {
            for ow in 0..w.output {
                for kd in 0..d.kernel {
                    for kh in 0..h.kernel {
                        for kw in 0..w.kernel {
                            let pixel = d
                                .source(od, kd)
                                .zip(h.source(oh, kh))
                                .zip(w.source(ow, kw))
                                .map_or(pixels, |((z, y), x)| (z * height + y) * width + x);
                            table.push(pixel);
                        }
                    }
                }
            }
        }
    }
    let src = if input_type == DataType::Float16 {
        cast(graph, input, DataType::Float32)
    } else {
        input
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
    let patches = if let (Some(weights), Some((filters, _))) = (weights, filters) {
        let weights = if graph.value(weights).dtype() == DataType::Float16 {
            cast(graph, weights, DataType::Float32)
        } else {
            weights
        };
        let weights = reshape(graph, weights, &[filters, patch_size]);
        let weights = emit_node(
            graph,
            "Transpose",
            13,
            vec![Some(weights)],
            DataType::Float32,
            [("perm", Attribute::Ints(vec![1, 0]))],
        );
        let input = reshape(graph, patches, &[batch * positions, patch_size]);
        let matrix = emit_float_node(graph, "MatMul", 13, vec![Some(input), Some(weights)]);
        let matrix = reshape(graph, matrix, &[batch, positions, filters]);
        emit_node(
            graph,
            "Transpose",
            13,
            vec![Some(matrix)],
            DataType::Float32,
            [("perm", Attribute::Ints(vec![0, 2, 1]))],
        )
    } else {
        patches
    };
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

fn patch_attribute(
    node: &Node,
    rank: usize,
    name: &str,
    default: i64,
    min: i64,
) -> Result<Vec<i64>, String> {
    match node.attr(name) {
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
    }
}

pub struct Backward {
    pub output: Vec<usize>,
    pub gradient: Vec<usize>,
    pub batch_channels: [usize; 2],
    pub height: BackwardAxis,
    pub width: BackwardAxis,
}

pub struct BackwardAxis(Axis);

impl BackwardAxis {
    pub fn input(&self) -> usize {
        self.0.input as usize
    }

    pub fn kernel(&self) -> usize {
        self.0.kernel as usize
    }

    pub fn output(&self) -> usize {
        self.0.output as usize
    }

    pub fn contributing_windows(&self, pixel: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let axis = self.0;
        (0..axis.kernel).filter_map(move |tap| {
            let coordinate = pixel as i64 + axis.padding - tap * axis.dilation;
            let window = coordinate / axis.stride;
            (coordinate % axis.stride == 0 && (0..axis.output).contains(&window))
                .then_some((tap as usize, window as usize))
        })
    }
}

impl Backward {
    pub fn from_node(node: &Node) -> Result<Self, String> {
        if node.attributes.keys().any(|key| {
            !matches!(
                key.as_str(),
                "shape" | "kernel_shape" | "strides" | "pads" | "dilations"
            )
        }) {
            return Err(
                "Im2ColBack supports shape, kernel_shape, strides, pads and dilations".into(),
            );
        }
        let shape = node
            .attr("shape")
            .and_then(Attribute::as_ints)
            .and_then(|dims| dims.iter().map(|&n| usize::try_from(n).ok()).collect())
            .ok_or("declare Im2ColBack shape as a positive integer list")?;
        let output = super::arithmetic::validate_shape(shape, "Im2ColBack output")?;
        let (n, c, h, w, rank) = match *output.as_slice() {
            [n, c, w] => (n, c, 1, w, 1),
            [n, c, h, w] => (n, c, h, w, 2),
            _ => return Err("Im2ColBack shape must be [N,C,W] or [N,C,H,W]".into()),
        };
        let kernel = patch_attribute(node, rank, "kernel_shape", 1, 1)?;
        let strides = patch_attribute(node, rank, "strides", 1, 1)?;
        let pads = patch_attribute(node, rank, "pads", 0, i64::from(i32::MIN))?;
        let dilations = patch_attribute(node, rank, "dilations", 1, 1)?;
        let axis = |extent: usize, i: usize| -> Result<Axis, String> {
            let axis = Axis::new(extent as i64, kernel[i], strides[i], pads[i], dilations[i])?;
            if axis.output > i64::from(i32::MAX) {
                return Err(
                    "Im2ColBack gradient axis exceeds INT32; reduce the padding or output shape"
                        .into(),
                );
            }
            Ok(axis)
        };
        let width = BackwardAxis(axis(w, rank - 1)?);
        let height = BackwardAxis(if rank == 2 {
            axis(h, 0)?
        } else {
            Axis::new(1, 1, 1, 0, 1)?
        });
        let patches = crate::checked_numel(&[c, height.kernel(), width.kernel()])
            .ok_or("Im2ColBack patch width overflows; reduce kernel size or channels")?;
        let gradient = if rank == 2 {
            vec![n, height.output(), width.output(), patches]
        } else {
            vec![n, width.output(), patches]
        };
        super::arithmetic::validate_shape(gradient.clone(), "Im2ColBack DY")?;
        Ok(Self {
            output,
            gradient,
            batch_channels: [n, c],
            height,
            width,
        })
    }
}

pub(super) fn lower_back(graph: &Graph, node: &Node) -> Result<Node, String> {
    let ([Some(dy)], [Some(dx)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err("provide Im2ColBack one DY input and one DX output".into());
    };
    let spec = Backward::from_node(node)?;
    if graph.value(*dy).dtype() != DataType::Float32
        || super::arithmetic::shape(graph, *dy, "Im2ColBack DY")? != spec.gradient
    {
        return Err(format!(
            "bind FLOAT Im2ColBack DY with shape {:?}",
            spec.gradient
        ));
    }
    super::arithmetic::validate_output(
        graph,
        *dx,
        super::IM2COL_BACK,
        DataType::Float32,
        &spec.output,
    )?;
    let mut result = node.clone();
    result.domain = crate::RUNTIME_DOMAIN.into();
    result.version = Some(1);
    Ok(result)
}

/// Reorder window-major GGML gradients into the standard Col2Im columns.
pub fn expand_portable_back(graph: &mut Graph, node: &Node) -> Option<Node> {
    use super::portable_body::Body;
    let ([Some(gradient)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return None;
    };
    let spec = Backward::from_node(node).ok()?;
    let [batch, _, spatial @ ..] = spec.output.as_slice() else {
        return None;
    };
    let rank = spatial.len();
    let kernel = patch_attribute(node, rank, "kernel_shape", 1, 1).ok()?;
    let strides = patch_attribute(node, rank, "strides", 1, 1).ok()?;
    let pads = patch_attribute(node, rank, "pads", 0, i64::from(i32::MIN)).ok()?;
    let dilations = patch_attribute(node, rank, "dilations", 1, 1).ok()?;
    let mut body = Body(graph);
    let patch = *spec.gradient.last()? as i64;
    let gradient = body.reshape(*gradient, &[*batch as i64, -1, patch], DataType::Float32);
    let columns = body.op(
        "Transpose",
        &[gradient],
        DataType::Float32,
        [("perm", Attribute::Ints(vec![0, 2, 1]))],
    );
    let output_pads = [0, 0]
        .into_iter()
        .chain(pads.iter().map(|&pad| (-pad).max(0)))
        .collect::<Vec<_>>();
    let crop = spatial
        .iter()
        .zip(&pads)
        .map(|(&size, &pad)| (size as i64).checked_add(2 * pad.min(0)).filter(|&n| n > 0))
        .collect::<Option<Vec<_>>>()?;
    let spatial_params = |values: Vec<i64>, singleton| {
        if rank == 1 {
            [vec![singleton], values].concat()
        } else {
            values
        }
    };
    let image = body.vector(&spatial_params(crop, 1));
    let block = body.vector(&spatial_params(kernel, 1));
    let pads = spatial_params(pads.into_iter().map(|pad| pad.max(0)).collect(), 0);
    let attrs = [
        ("dilations", Attribute::Ints(spatial_params(dilations, 1))),
        ("strides", Attribute::Ints(spatial_params(strides, 1))),
        (
            "pads",
            Attribute::Ints([pads.as_slice(), pads.as_slice()].concat()),
        ),
    ];
    let mut result = if rank == 1 || output_pads.iter().any(|&pad| pad > 0) {
        let mut folded = body.op("Col2Im", &[columns, image, block], DataType::Float32, attrs);
        if rank == 1 {
            let axis = body.vector(&[2]);
            folded = body.binary("Squeeze", folded, axis, DataType::Float32);
        }
        if output_pads.iter().any(|&pad| pad > 0) {
            let pads = body.vector(&[output_pads.as_slice(), output_pads.as_slice()].concat());
            Node::new(
                node.id,
                "Pad",
                vec![Some(folded), Some(pads)],
                vec![*output],
            )
        } else {
            Node::new(node.id, "Identity", vec![Some(folded)], vec![*output])
        }
    } else {
        let mut fold = Node::new(
            node.id,
            "Col2Im",
            vec![Some(columns), Some(image), Some(block)],
            vec![*output],
        );
        fold.attributes
            .extend(attrs.into_iter().map(|(name, attr)| (name.into(), attr)));
        fold
    };
    result.version = Some(29);
    Some(result)
}
