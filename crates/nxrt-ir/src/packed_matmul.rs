//! Recognize low-precision row-major weights feeding linear projections.

use std::collections::HashSet;

use crate::{Attribute, DataType, Dim, Graph, Node, NodeId, ValueId, as_static_shape};

pub const OP: &str = "PackedMatMul";
pub const HALF_OP: &str = "TransposedHalfMatMul";
pub const PARALLEL_OP: &str = "ParallelPackedMatMul";

/// Parallel projection bank layout and an optional dependent projection.
pub struct ParallelMetadata {
    pub depth: usize,
    pub banks: Vec<(usize, DataType)>,
    pub stage: Option<ProjectionStage>,
}

pub struct SwiGlu {
    pub gate: usize,
    pub up: usize,
    pub down_width: usize,
}

pub enum ProjectionStage {
    SwiGlu(SwiGlu),
    SliceSwish(SliceSwish),
}

pub struct SliceSwish {
    pub start: usize,
    pub width: usize,
    pub divisor: f32,
    pub down_width: usize,
    pub down_dtype: DataType,
    pub mean_groups: usize,
}

impl ProjectionStage {
    pub fn down_width(&self) -> usize {
        match self {
            Self::SwiGlu(stage) => stage.down_width,
            Self::SliceSwish(stage) => stage.down_width,
        }
    }

    fn output_width(&self) -> usize {
        match self {
            Self::SwiGlu(stage) => stage.down_width,
            Self::SliceSwish(stage) => stage.down_width / stage.mean_groups,
        }
    }

    pub fn down_dtype(&self) -> DataType {
        match self {
            Self::SwiGlu(_) => DataType::Uint8,
            Self::SliceSwish(stage) => stage.down_dtype,
        }
    }

    pub fn retains_bank(&self, index: usize) -> bool {
        !matches!(self, Self::SwiGlu(stage) if index == stage.gate || index == stage.up)
    }
}

impl ParallelMetadata {
    pub fn weight_count(&self) -> usize {
        self.banks.len() + usize::from(self.stage.is_some())
    }

    pub fn output_widths(&self) -> impl Iterator<Item = usize> + '_ {
        self.banks
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                self.stage
                    .as_ref()
                    .is_none_or(|stage| stage.retains_bank(*index))
            })
            .map(|(_, (width, _))| *width)
            .chain(self.stage.iter().map(ProjectionStage::output_width))
    }
}

/// Depth and output widths for projections sharing one activation.
pub fn parallel_metadata(node: &Node) -> Result<ParallelMetadata, &'static str> {
    let metadata = parse_parallel_metadata(|name| node.attr(name))?;
    let successor = parallel_successor(node, &metadata)?;
    let input_count =
        1 + metadata.weight_count() + successor.as_ref().map_or(0, ParallelMetadata::weight_count);
    let output_count = metadata.output_widths().count()
        + successor
            .as_ref()
            .map_or(0, |successor| successor.output_widths().count());
    if node.inputs.len() != input_count
        || node.outputs.len() != output_count
        || node.inputs.iter().chain(&node.outputs).any(Option::is_none)
    {
        return Err("parallel projection ports do not match its banks and dependent stages");
    }
    Ok(metadata)
}

/// The optional projection consuming the retained mean output of a Slice-Swish stage.
pub fn parallel_successor(
    node: &Node,
    producer: &ParallelMetadata,
) -> Result<Option<ParallelMetadata>, &'static str> {
    if node.attr("successor_depth").is_none() {
        return Ok(None);
    }
    let Some(ProjectionStage::SliceSwish(stage)) = &producer.stage else {
        return Err("a successor projection requires a Slice-Swish producer");
    };
    let successor = parse_parallel_metadata(|name| node.attr(&format!("successor_{name}")))?;
    if matches!(successor.stage, Some(ProjectionStage::SliceSwish(_))) {
        return Err("successor projection requires one joined output group");
    }
    if stage.mean_groups <= 1 || successor.depth != stage.down_width / stage.mean_groups {
        return Err("successor projection depth must match the Slice-Swish mean output");
    }
    Ok(Some(successor))
}

fn parse_parallel_metadata<'a>(
    attr: impl Fn(&str) -> Option<&'a Attribute>,
) -> Result<ParallelMetadata, &'static str> {
    let positive = |value: i64| usize::try_from(value).ok().filter(|&value| value != 0);
    let depth = attr("depth")
        .and_then(Attribute::as_int)
        .and_then(positive)
        .ok_or("parallel projection requires a positive depth")?;
    let widths = attr("widths")
        .and_then(Attribute::as_ints)
        .and_then(|values| {
            values
                .iter()
                .copied()
                .map(positive)
                .collect::<Option<Vec<_>>>()
        })
        .ok_or("parallel projection requires positive output widths")?;
    let stage = match (attr("swiglu"), attr("slice_swish")) {
        (None, None) => None,
        (Some(Attribute::Ints(values)), None) => {
            let [gate, up, down_width] = values.as_slice() else {
                return Err("expected SwiGLU gate index, up index and down width");
            };
            let gate = usize::try_from(*gate).map_err(|_| "invalid SwiGLU gate index")?;
            let up = usize::try_from(*up).map_err(|_| "invalid SwiGLU up index")?;
            let down_width = positive(*down_width).ok_or("invalid SwiGLU down width")?;
            if gate == up || gate >= widths.len() || widths.get(gate) != widths.get(up) {
                return Err("SwiGLU requires distinct input banks with matching widths");
            }
            Some(ProjectionStage::SwiGlu(SwiGlu {
                gate,
                up,
                down_width,
            }))
        }
        (None, Some(Attribute::Ints(values))) => {
            let [start, width, down_width, down_dtype] = values.as_slice() else {
                return Err(
                    "expected Slice-Swish start, width, second projection width and weight dtype",
                );
            };
            let start = usize::try_from(*start).map_err(|_| "invalid Slice-Swish start")?;
            let width = positive(*width).ok_or("invalid Slice-Swish width")?;
            let down_width = positive(*down_width).ok_or("invalid Slice-Swish down width")?;
            let down_dtype = match *down_dtype {
                value if value == DataType::Uint8 as i64 => DataType::Uint8,
                value if value == DataType::Float16 as i64 => DataType::Float16,
                value if value == DataType::BFloat16 as i64 => DataType::BFloat16,
                _ => return Err("Slice-Swish requires Q8, FLOAT16 or BFLOAT16 down weights"),
            };
            let Some(Attribute::Float(divisor)) = attr("divisor") else {
                return Err("Slice-Swish requires a floating-point divisor");
            };
            if !matches!(widths.as_slice(), [first] if start.checked_add(width).is_some_and(|end| end <= *first))
                || !divisor.is_finite()
                || *divisor <= 0.0
            {
                return Err(
                    "Slice-Swish requires a slice within one projection and a positive finite divisor",
                );
            }
            let mean_groups = match attr("sigmoid_mean_groups") {
                None => 1,
                Some(attr) => attr.as_int().and_then(positive)
                    .filter(|&n| n > 1 && down_width == depth && depth.is_multiple_of(n))
                    .ok_or("sigmoid product mean must divide the shared activation and projection width")?,
            };
            Some(ProjectionStage::SliceSwish(SliceSwish {
                start,
                width,
                divisor: *divisor,
                down_width,
                down_dtype,
                mean_groups,
            }))
        }
        _ => return Err("expected one supported projection stage and integer geometry"),
    };
    let minimum_banks = if matches!(stage, Some(ProjectionStage::SliceSwish(_))) {
        1
    } else {
        2
    };
    if widths.len() < minimum_banks {
        return Err("parallel projection has too few banks");
    }
    let dtypes = attr("weight_dtypes")
        .and_then(Attribute::as_ints)
        .ok_or("parallel projection requires one weight dtype per bank")?;
    if dtypes.len() != widths.len() {
        return Err("parallel projection weight dtype count differs from its bank count");
    }
    let banks = widths
        .into_iter()
        .zip(dtypes)
        .map(|(width, &dtype)| {
            let dtype = match dtype {
                value if value == DataType::Uint8 as i64 => DataType::Uint8,
                value if value == DataType::Float16 as i64 => DataType::Float16,
                value if value == DataType::BFloat16 as i64 => DataType::BFloat16,
                value if value == DataType::Float32 as i64 => DataType::Float32,
                _ => {
                    return Err(
                        "parallel projection weight must be UINT8, FLOAT16, BFLOAT16 or FLOAT32",
                    );
                }
            };
            Ok((width, dtype))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ParallelMetadata {
        depth,
        banks,
        stage,
    })
}

pub struct PackedMatMul {
    pub activation: ValueId,
    pub weight: ValueId,
    pub output: ValueId,
    pub removed: Vec<NodeId>,
    pub k: usize,
    pub n: usize,
    pub single_row: bool,
    pub format: String,
    pub packed_shape: [usize; 3],
    /// Activation arithmetic declared on the source decode, if any. Consumers
    /// must carry it to the lowered projection or decline the fusion.
    pub declared_arithmetic: Option<crate::packed_arithmetic::ActivationArithmetic>,
}

/// Verify and parse a `pkg.gguf::MulMat` packed-weight projection call against
/// the exact entry in `graph.model_functions` (checking declaration-key match,
/// canonical `FunctionProto`, absence of primitive shadowing, and exact by-name
/// executable IR `body` equivalence).
pub(crate) fn verified_packed_mul_mat(
    graph: &Graph,
    node: &Node,
) -> Option<crate::gguf_functions::PackedMulMatSpec> {
    if node.domain() != crate::gguf_functions::DOMAIN
        || node.op_type != crate::gguf_functions::PACKED_MUL_MAT
        || !node.attributes.is_empty()
    {
        return None;
    }
    let key = crate::ModelFunctionKey::from_node(node);
    let (func, _) =
        crate::gguf_functions::verify_model_function_in_catalog(&graph.model_functions, &key)?;
    match crate::gguf_functions::parse_for_function(node, &func.declaration)? {
        crate::gguf_functions::VerifiedGgufOp::PackedMulMat(spec) => Some(spec),
        _ => None,
    }
}

impl PackedMatMul {
    pub fn recognize(
        graph: &Graph,
        matmul: &Node,
        captured: &HashSet<ValueId>,
        block_layout: impl Fn(&str) -> Option<(usize, usize)>,
    ) -> Result<Self, &'static str> {
        Self::recognize_impl(graph, matmul, captured, block_layout, true)
    }

    /// Recognize the same closed region when the packed weight is a runtime input.
    pub fn recognize_dynamic(
        graph: &Graph,
        matmul: &Node,
        captured: &HashSet<ValueId>,
        block_layout: impl Fn(&str) -> Option<(usize, usize)>,
    ) -> Result<Self, &'static str> {
        Self::recognize_impl(graph, matmul, captured, block_layout, false)
    }

    /// Recognize a verified `pkg.gguf::MulMat` model-local function call backed
    /// by an immutable packed initializer and Float32 activation/output geometry.
    /// Kept distinct from [`Self::recognize_dynamic`] because the call replaces
    /// itself directly (`removed` is empty) with no separate `DequantizePacked`
    /// node in the outer graph.
    pub fn recognize_verified_gguf(
        graph: &Graph,
        matmul: &Node,
        block_layout: impl Fn(&str) -> Option<(usize, usize)>,
    ) -> Result<Self, &'static str> {
        Self::recognize_verified_gguf_call(graph, matmul, block_layout, true)
    }

    fn recognize_impl(
        graph: &Graph,
        matmul: &Node,
        captured: &HashSet<ValueId>,
        block_layout: impl Fn(&str) -> Option<(usize, usize)>,
        require_initializer: bool,
    ) -> Result<Self, &'static str> {
        let [Some(activation), Some(rhs)] = matmul.inputs.as_slice() else {
            return Err("MatMul requires two inputs");
        };
        let [Some(output)] = matmul.outputs.as_slice() else {
            return Err("MatMul requires one output");
        };
        let private =
            |value, consumer, input| private_fp32_producer(graph, value, consumer, input, captured);
        let strip_cast = |producer: &Node, removed: &mut Vec<NodeId>| {
            if producer.op_type != "Cast" {
                return Ok(producer.id);
            }
            let [Some(input)] = producer.inputs.as_slice() else {
                return Err("Cast requires one input");
            };
            if producer.attributes.len() != 1
                || producer.attr("to").and_then(Attribute::as_int) != Some(1)
            {
                return Err("packed GGUF fusion only removes identity Float32 casts");
            }
            removed.push(producer.id);
            Ok(private(*input, producer.id, 0)?.id)
        };
        let mut removed = Vec::new();
        let (decoded, consumer, slot) =
            projection_rhs(graph, matmul, *rhs, captured, &mut removed, strip_cast)?;
        let dq = graph.node(strip_cast(private(decoded, consumer, slot)?, &mut removed)?);
        if dq.op_type != "DequantizePacked"
            || graph.effective_opset(dq).unwrap_or(0) < 29
            || !dq.attributes.keys().all(|s| {
                matches!(s.as_str(), "format" | "shape" | "output_dtype")
                    || crate::packed_arithmetic::is_attribute(s)
            })
            || !matches!(dq.attr("output_dtype"), None | Some(Attribute::Int(1)))
        {
            return Err("expected standard DequantizePacked with Float32 output");
        }
        let declared_arithmetic = crate::packed_arithmetic::ActivationArithmetic::declared(dq)
            .map_err(|_| "invalid declared packed activation arithmetic")?;
        let [Some(weight)] = dq.inputs.as_slice() else {
            return Err("DequantizePacked requires one packed input");
        };
        let metadata = crate::dequantize_packed::Metadata::from_node(dq)
            .map_err(|_| "invalid DequantizePacked attributes")?;
        let [n, k] = *metadata.shape() else {
            return Err("packed GGUF weights must declare [N,K]");
        };
        if n == 0 || k == 0 || metadata.dtype() != DataType::Float32 {
            return Err("packed GGUF fuse requires nonempty Float32 [N,K]");
        }
        let rhs_shape = if is_transposed_gemm(graph, matmul) {
            [n, k]
        } else {
            [k, n]
        };
        if as_static_shape(graph.value(decoded).shape()).as_deref() != Some(&[n, k])
            || as_static_shape(graph.value(*rhs).shape()).as_deref() != Some(&rhs_shape)
        {
            return Err("decoded RHS must be a plain [N,K] to [K,N] transpose");
        }
        let format = metadata.format().name();
        let (width, bytes) =
            block_layout(format).ok_or("device cannot execute this packed GGUF layout")?;
        if (width, bytes) != metadata.format().block()
            || !k.is_multiple_of(width)
            || graph.value(*weight).dtype() != DataType::Uint8
            || as_static_shape(graph.value(*weight).shape()).as_deref()
                != Some(&[metadata.packed_bytes()])
            || require_initializer && !graph.is_constant_initializer(*weight)
        {
            return Err(
                "packed GGUF weights must be UINT8 with complete blocks along K and, when required, an immutable initializer",
            );
        }
        let a = graph.value(*activation);
        let y = graph.value(*output);
        if !graph.value_type_is_known(*activation)
            || !graph.value_type_is_known(*output)
            || a.dtype() != DataType::Float32
            || y.dtype() != DataType::Float32
        {
            return Err("packed GGUF MatMul requires Float32 activation and result");
        }
        let Some((Dim::Static(depth), leading)) = a.shape().split_last() else {
            return Err("activation must have known nonzero rank and K");
        };
        if *depth != k {
            return Err("activation K does not match packed RHS");
        }
        removed.push(dq.id);
        Ok(Self {
            activation: *activation,
            weight: *weight,
            output: *output,
            removed,
            k,
            n,
            single_row: leading.iter().all(|d| *d == Dim::Static(1)),
            format: format.to_owned(),
            packed_shape: [n, k / width, bytes],
            declared_arithmetic,
        })
    }

    fn recognize_verified_gguf_call(
        graph: &Graph,
        matmul: &Node,
        block_layout: impl Fn(&str) -> Option<(usize, usize)>,
        require_initializer: bool,
    ) -> Result<Self, &'static str> {
        let spec = verified_packed_mul_mat(graph, matmul)
            .ok_or("unverified pkg.gguf MulMat call cannot be fused or adapted")?;
        if spec.activation_dtype != DataType::Float32 || spec.output_dtype != DataType::Float32 {
            return Err("packed GGUF MatMul requires Float32 activation and result");
        }
        let [Some(activation), Some(weight)] = matmul.inputs.as_slice() else {
            return Err("pkg.gguf MulMat requires activation and packed weight inputs");
        };
        let [Some(output)] = matmul.outputs.as_slice() else {
            return Err("pkg.gguf MulMat requires one output");
        };
        let n = usize::try_from(spec.width)
            .ok()
            .filter(|&v| v > 0)
            .ok_or("packed GGUF weights must declare positive [N,K]")?;
        let k = usize::try_from(spec.depth)
            .ok()
            .filter(|&v| v > 0)
            .ok_or("packed GGUF weights must declare positive [N,K]")?;
        let format = spec.format.name();
        let (width, bytes) =
            block_layout(format).ok_or("device cannot execute this packed GGUF layout")?;
        if (width, bytes) != spec.format.block() || !k.is_multiple_of(width) {
            return Err("packed GGUF weights must have complete blocks along K");
        }
        let packed_bytes = n
            .checked_mul(k / width)
            .and_then(|v| v.checked_mul(bytes))
            .ok_or("packed GGUF byte extent overflows usize")?;
        if graph.value(*weight).dtype() != DataType::Uint8
            || as_static_shape(graph.value(*weight).shape()).as_deref() != Some(&[packed_bytes])
            || require_initializer && !graph.is_constant_initializer(*weight)
        {
            return Err(
                "packed GGUF weights must be UINT8 with complete blocks along K and, when required, an immutable initializer",
            );
        }
        let a = graph.value(*activation);
        let y = graph.value(*output);
        if !graph.value_type_is_known(*activation)
            || !graph.value_type_is_known(*output)
            || a.dtype() != DataType::Float32
            || y.dtype() != DataType::Float32
        {
            return Err("packed GGUF MatMul requires Float32 activation and result");
        }
        let Some((Dim::Static(depth), leading)) = a.shape().split_last() else {
            return Err("activation must have known nonzero rank and K");
        };
        if *depth != k {
            return Err("activation K does not match packed RHS");
        }
        // Reject concrete output-shape conflicts against activation leading dims and N.
        let Some((y_last, y_leading)) = y.shape().split_last() else {
            return Err("output must have known nonzero rank and N");
        };
        if y_leading.len() != leading.len()
            || *y_last != Dim::Static(n)
            || leading
                .iter()
                .zip(y_leading)
                .any(|(ad, yd)| matches!((ad, yd), (Dim::Static(x), Dim::Static(y)) if x != y))
        {
            return Err("packed GGUF output shape contradicts activation leading dims and N");
        }
        Ok(Self {
            activation: *activation,
            weight: *weight,
            output: *output,
            removed: Vec::new(),
            k,
            n,
            single_row: leading.iter().all(|d| *d == Dim::Static(1)),
            format: format.to_owned(),
            packed_shape: [n, k / width, bytes],
            declared_arithmetic: None,
        })
    }
}

fn private_fp32_producer<'a>(
    graph: &'a Graph,
    value: ValueId,
    consumer: NodeId,
    input: u32,
    captured: &HashSet<ValueId>,
) -> Result<&'a Node, &'static str> {
    let value_info = graph.value(value);
    if value_info.is_graph_output
        || captured.contains(&value)
        || graph.uses(value) != [(consumer, input)]
    {
        return Err("decoded weight escapes the MatMul chain");
    }
    if !graph.value_type_is_known(value) || value_info.dtype() != DataType::Float32 {
        return Err("fused MatMul requires a Float32 intermediate weight path");
    }
    let producer = value_info
        .producer
        .map(|id| graph.node(id))
        .ok_or("missing producer")?;
    if !producer.is_default_domain()
        || !producer.overload.is_empty()
        || producer.outputs.as_slice() != [Some(value)]
    {
        return Err("expected a standard single-output producer");
    }
    Ok(producer)
}

/// A bias-free projection with the right matrix supplied in [N,K] order.
pub fn is_transposed_gemm(graph: &Graph, node: &Node) -> bool {
    node.is_default_domain()
        && node.op_type == "Gemm"
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
        && matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        && matches!(node.outputs.as_slice(), [Some(_)])
        && node.attributes.len() == 1
        && node.attr("transB").and_then(Attribute::as_int) == Some(1)
        && graph
            .effective_opset(node)
            .is_some_and(|v| v >= crate::gemm::ND_GEMM_OPSET)
}

fn projection_rhs(
    graph: &Graph,
    node: &Node,
    rhs: ValueId,
    captured: &HashSet<ValueId>,
    removed: &mut Vec<NodeId>,
    strip_cast: impl FnOnce(&Node, &mut Vec<NodeId>) -> Result<NodeId, &'static str>,
) -> Result<(ValueId, NodeId, u32), &'static str> {
    if is_transposed_gemm(graph, node) {
        return Ok((rhs, node.id, 1));
    }
    if !node.is_default_domain()
        || node.op_type != "MatMul"
        || !node.overload.is_empty()
        || !node.attributes.is_empty()
    {
        return Err("expected standard MatMul or bias-free Gemm with transB=1");
    }
    let transpose = graph.node(strip_cast(
        private_fp32_producer(graph, rhs, node.id, 1, captured)?,
        removed,
    )?);
    if transpose.op_type != "Transpose"
        || !transpose
            .attributes
            .iter()
            .all(|(key, attr)| key == "perm" && matches!(attr, Attribute::Ints(p) if p == &[1, 0]))
    {
        return Err("expected a matrix transpose");
    }
    let [Some(weight)] = transpose.inputs.as_slice() else {
        return Err("Transpose requires one input");
    };
    removed.push(transpose.id);
    Ok((*weight, transpose.id, 0))
}

/// Recognize a projection over a private Float16 or BFloat16 widening cast.
pub fn recognize_half(
    graph: &Graph,
    matmul: &Node,
    captured: &HashSet<ValueId>,
) -> Result<(Vec<NodeId>, Node), &'static str> {
    let [Some(activation), Some(rhs)] = matmul.inputs.as_slice() else {
        return Err("MatMul requires two inputs");
    };
    let [Some(output)] = matmul.outputs.as_slice() else {
        return Err("MatMul requires one output");
    };
    let mut removed = Vec::new();
    let (cast_output, consumer, slot) =
        projection_rhs(graph, matmul, *rhs, captured, &mut removed, |node, _| {
            Ok(node.id)
        })?;
    let cast = private_fp32_producer(graph, cast_output, consumer, slot, captured)?;
    if cast.op_type != "Cast"
        || cast.attributes.len() != 1
        || cast.attr("to").and_then(Attribute::as_int) != Some(1)
    {
        return Err("expected a widening FP32 cast");
    }
    let [Some(weights)] = cast.inputs.as_slice() else {
        return Err("Cast requires one input");
    };
    let weights_value = graph.value(*weights);
    let Some([Dim::Static(n), Dim::Static(k)]) = weights_value.tensor_shape().map(Vec::as_slice)
    else {
        return Err("expected static [N,K] half weights");
    };
    let rhs_shape = if is_transposed_gemm(graph, matmul) {
        [*n, *k]
    } else {
        [*k, *n]
    };
    let dtype = weights_value.tensor_dtype().ok_or("unknown weight dtype")?;
    if !matches!(dtype, DataType::Float16 | DataType::BFloat16)
        || *n == 0
        || *k == 0
        || as_static_shape(graph.value(cast_output).shape()).as_deref() != Some(&[*n, *k])
        || as_static_shape(graph.value(*rhs).shape()).as_deref() != Some(&rhs_shape)
        || graph.value(*activation).tensor_dtype() != Some(DataType::Float32)
        || graph.value(*output).tensor_dtype() != Some(DataType::Float32)
        || graph
            .value(*activation)
            .tensor_shape()
            .and_then(|s| s.last())
            != Some(&Dim::Static(*k))
    {
        return Err("incompatible shape or dtype for transposed half projection");
    }
    let mut replacement = matmul.clone();
    replacement.domain = crate::RUNTIME_DOMAIN.into();
    replacement.op_type = HALF_OP.into();
    replacement.version = Some(1);
    replacement.attributes.clear();
    replacement.inputs = vec![Some(*activation), Some(*weights)];
    replacement.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![
            i64::try_from(*n).map_err(|_| "invalid N")?,
            i64::try_from(*k).map_err(|_| "invalid K")?,
        ]),
    );
    replacement
        .attributes
        .insert("weight_dtype".into(), Attribute::Int(dtype as i64));
    removed.push(cast.id);
    Ok((removed, replacement))
}

/// The private half projection carries its original [N,K] geometry and dtype.
pub fn half_metadata(node: &Node) -> Result<([usize; 2], DataType), &'static str> {
    let Some([n, k]) = node.attr("shape").and_then(Attribute::as_ints) else {
        return Err("expected half projection shape [N,K]");
    };
    let shape = [
        usize::try_from(*n).map_err(|_| "invalid N")?,
        usize::try_from(*k).map_err(|_| "invalid K")?,
    ];
    let dtype = match node.attr("weight_dtype").and_then(Attribute::as_int) {
        Some(value) if value == DataType::Float16 as i64 => DataType::Float16,
        Some(value) if value == DataType::BFloat16 as i64 => DataType::BFloat16,
        _ => return Err("expected FLOAT16 or BFLOAT16 weights"),
    };
    if shape.contains(&0) {
        return Err("half projection shape must be nonempty");
    }
    Ok((shape, dtype))
}

/// Optional output dtype declared on a private half-weight projection (defaults to Float32).
pub fn half_output_dtype(node: &Node) -> Result<DataType, &'static str> {
    match node.attr("output_dtype") {
        None => Ok(DataType::Float32),
        Some(Attribute::Int(code)) => i32::try_from(*code)
            .ok()
            .and_then(DataType::from_onnx)
            .filter(|dtype| *dtype != DataType::Undefined)
            .ok_or("half projection output_dtype must be a valid ONNX DataType"),
        Some(_) => Err("half projection output_dtype must be an INT attribute"),
    }
}
