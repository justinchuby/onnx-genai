//! Canonical no-routing expert programs from proved source contracts.
//! Runtime expert slices replace whole-bank initializers. Routing, activation
//! lane selection, weighting and final reduction remain with the source operator.
use super::{Attributes, BankEncoding};
use crate::{
    Attribute, DataType, Dim, Graph, Node, NodeId, ValueId, as_static_shape, static_shape,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceInputSlot(usize);
impl SourceInputSlot {
    pub fn get(self) -> usize {
        self.0
    }
}

/// A verified contiguous expert-major source operand. Runtime binders must
/// validate actual layout before using the per-expert byte stride.
pub struct ExpertOperand {
    source: SourceInputSlot,
    value: ValueId,
    source_shape: Vec<usize>,
    body_shape: Vec<usize>,
    body_strides: Vec<i64>,
    bytes: usize,
    dtype: DataType,
}
impl ExpertOperand {
    fn new(
        source: SourceInputSlot,
        value: ValueId,
        source_shape: Vec<usize>,
        body_shape: Vec<usize>,
        dtype: DataType,
        experts: usize,
    ) -> Result<Self, String> {
        let fail = |detail: &str| {
            format!(
                "expert operand source input {}: {detail}; preserve exact addressable expert-major storage (source {source_shape:?}, body {body_shape:?}, dtype {dtype:?}, experts {experts})",
                source.get(),
            )
        };
        if experts == 0 {
            return Err(fail("expert count must be positive"));
        }
        let storage = |shape: &[usize]| {
            shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .and_then(|elements| dtype.checked_storage_bytes(elements))
                .filter(|&bytes| bytes <= isize::MAX as usize)
        };
        let bytes = storage(&body_shape)
            .ok_or_else(|| fail("body storage overflows or is unaddressable"))?;
        let source_bytes = storage(&source_shape)
            .ok_or_else(|| fail("source storage overflows or is unaddressable"))?;
        if bytes.checked_mul(experts) != Some(source_bytes) {
            return Err(fail(
                "expert byte slices do not exactly partition source storage",
            ));
        }
        let body_strides = crate::compute_contiguous_strides(&body_shape)
            .map_err(|error| fail(&format!("canonical body layout is invalid: {error}")))?;
        Ok(Self {
            source,
            value,
            source_shape,
            body_shape,
            body_strides,
            bytes,
            dtype,
        })
    }

    pub fn source(&self) -> SourceInputSlot {
        self.source
    }
    pub fn value(&self) -> ValueId {
        self.value
    }
    pub fn source_shape(&self) -> &[usize] {
        &self.source_shape
    }
    pub fn body_shape(&self) -> &[usize] {
        &self.body_shape
    }
    pub fn body_strides(&self) -> &[i64] {
        &self.body_strides
    }
    pub fn expert_bytes(&self) -> usize {
        self.bytes
    }
    pub fn dtype(&self) -> DataType {
        self.dtype
    }
}

/// Prove the original independent projection boundary, without assuming a
/// concrete token/selection count or substituting a new routing authority.
fn check_projection_boundary(
    source: &Graph,
    node: &Node,
    values: [ValueId; 3],
    depth: usize,
    width: usize,
) -> Result<(), String> {
    let [x, routes, y] = values;
    let fail = |detail: &str| {
        format!(
            "{} node {:?} '{}': {detail}",
            node.op_type, node.id, node.name
        )
    };
    if source.value(x).dtype() != DataType::Float32 || source.value(y).dtype() != DataType::Float32
    {
        return Err(fail(
            "projection boundary requires FLOAT activation and output; preserve the original dtype",
        ));
    }
    if !matches!(
        source.value(routes).dtype(),
        DataType::Int32 | DataType::Int64
    ) {
        return Err(fail(
            "group_indices must retain INT32 or INT64 source routing; bind the original integer routes",
        ));
    }
    let xs = source.value(x).tensor_shape().ok_or_else(|| {
        fail("activation must have declared rank two and a concrete last dimension K")
    })?;
    if xs.len() != 2 || xs[1].as_static() != Some(depth) {
        return Err(fail(&format!(
            "activation must have rank two and last dimension equal to original bank K={depth}, got {xs:?}; preserve projection geometry"
        )));
    }
    let ys = source.value(y).tensor_shape().ok_or_else(|| {
        fail("projection output must declare rank three and its last dimension N")
    })?;
    if ys.last().and_then(|dim| dim.as_static()) != Some(width) {
        return Err(fail(&format!(
            "projection output last dimension must equal original bank N={width}, got {ys:?}; preserve projection geometry"
        )));
    }
    let rs = source.value(routes).tensor_shape().ok_or_else(|| {
        fail("group_indices must declare rank two [M,S]; supply the original route geometry")
    })?;
    if rs.len() != 2 || ys.len() != 3 {
        return Err(fail(&format!(
            "routes must have rank two [M,S] and output rank three [M,S,N], got {rs:?}/{ys:?}; declare complete projection ranks"
        )));
    }
    // Distinct symbols do not prove inequality. The source kernel still
    // validates the actual M/S geometry before invoking an expert body.
    let conflicting_static = |dims: &[Dim]| {
        let mut known = None;
        for value in dims.iter().filter_map(|dim| dim.as_static()) {
            if known.is_some_and(|previous| previous != value) {
                return true;
            }
            known = Some(value);
        }
        false
    };
    if conflicting_static(&[xs[0], rs[0], ys[0]]) || conflicting_static(&[rs[1], ys[1]]) {
        return Err(fail(&format!(
            "activation, routes and output have conflicting known static M or S dimensions, got {xs:?}/{rs:?}/{ys:?}; bind matching live projection geometry"
        )));
    }
    Ok(())
}

struct AffineProjection {
    experts: usize,
    width: usize,
    depth: usize,
    block: usize,
    zero: usize,
    slots: [usize; 3],
}

fn append_affine_projection(
    source: &Graph,
    node: &Node,
    graph: &mut Graph,
    operands: &mut Vec<ExpertOperand>,
    input: ValueId,
    geometry: AffineProjection,
) -> Result<ValueId, String> {
    let AffineProjection {
        experts,
        width,
        depth,
        block,
        zero,
        slots,
    } = geometry;
    let fail = |detail: &str| {
        format!(
            "{} node {:?} '{}': {detail}",
            node.op_type, node.id, node.name
        )
    };
    let rows = graph
        .value(input)
        .tensor_shape()
        .expect("created expert activation")[0];
    if block < 16 || !block.is_power_of_two() || !depth.is_multiple_of(block) {
        return Err(fail(
            "MatMulNBits conversion requires a power-of-two block >=16 dividing the full depth",
        ));
    }
    let blocks = depth / block;
    let has_zero = node.inputs.get(slots[2]).copied().flatten().is_some();
    if !has_zero && zero != 8 {
        return Err(fail(
            "omitted source zero points must equal MatMulNBits default 8; preserve explicit packed zero points for other defaults",
        ));
    }
    let mut inputs = vec![Some(input)];
    for (slot, dtype, source_dims, body_dims) in [
        (
            slots[0],
            DataType::Uint8,
            vec![experts, width, depth / 2],
            vec![width, blocks, block / 2],
        ),
        (
            slots[1],
            DataType::Float32,
            vec![experts, width, blocks],
            vec![width, blocks],
        ),
        (
            slots[2],
            DataType::Uint8,
            vec![experts, width, blocks.div_ceil(2)],
            vec![width, blocks.div_ceil(2)],
        ),
    ] {
        let Some(id) = node.inputs.get(slot).copied().flatten() else {
            inputs.push(None);
            continue;
        };
        if source.value(id).dtype() != dtype
            || source
                .value(id)
                .tensor_shape()
                .and_then(|shape| as_static_shape(shape))
                .ok_or_else(|| fail("source bank requires a concrete physical extent"))?
                != source_dims
        {
            return Err(fail(
                "source codes/scales/zero geometry is incompatible with the exact row/block/nibble layout",
            ));
        }
        let value = graph.create_named_value(
            format!("source_input_{slot}"),
            dtype,
            static_shape(body_dims.iter().copied()),
        );
        graph.add_input(value);
        operands.push(
            ExpertOperand::new(
                SourceInputSlot(slot),
                value,
                source_dims,
                body_dims,
                dtype,
                experts,
            )
            .map_err(|detail| fail(&detail))?,
        );
        inputs.push(Some(value));
    }
    let output = graph.create_value(DataType::Float32, vec![rows, Dim::Static(width)]);
    let mut projection = Node::new(NodeId(0), "MatMulNBits", inputs, vec![output]);
    projection.domain = "com.microsoft".into();
    projection.version = Some(1);
    for (name, value) in [
        ("K", depth),
        ("N", width),
        ("bits", 4),
        ("block_size", block),
        ("accuracy_level", 0),
    ] {
        projection.attributes.insert(
            name.into(),
            Attribute::Int(
                i64::try_from(value).map_err(|_| fail("projection attribute exceeds INT64"))?,
            ),
        );
    }
    graph.insert_node(projection);
    Ok(output)
}

/// Complete per-expert tensor program without routing or final reduction.
/// Operands identify exact original expert-major byte slices; providers decide
/// whether the standard decoding graph is supported on their target.
pub struct ExpertTensorProgram {
    graph: Graph,
    activation: ValueId,
    operands: Vec<ExpertOperand>,
    experts: usize,
}
impl ExpertTensorProgram {
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn activation(&self) -> ValueId {
        self.activation
    }
    pub fn operands(&self) -> &[ExpertOperand] {
        &self.operands
    }
    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Export a FLOAT source projection, retaining physical bank orientation
    /// and the separately rounded MatMul -> Add boundary for optional bias.
    pub fn from_dense_projection(source: &Graph, node: &Node) -> Result<Self, String> {
        let fail = |detail: &str| {
            format!(
                "{} node {:?} '{}': {detail}",
                node.op_type, node.id, node.name
            )
        };
        if node.op_type != "GroupedMatMul"
            || !crate::is_default_domain(&node.domain)
            || !node.overload.is_empty()
            || source.effective_opset(node) != Some(29)
            || node.attributes.keys().any(|key| key != "transB")
        {
            return Err(fail(
                "expected standard GroupedMatMul-29 with only transB; preserve the original projection contract",
            ));
        }
        let transposed = match node.attr("transB") {
            None => false,
            Some(Attribute::Int(value)) => *value != 0,
            _ => {
                return Err(fail(
                    "transB must be an INT; bind the original weight orientation",
                ));
            }
        };
        let (x, w, routes, bias) = match node.inputs.as_slice() {
            [Some(x), Some(w), Some(routes)] => (*x, *w, *routes, None),
            [Some(x), Some(w), Some(routes), bias] => (*x, *w, *routes, *bias),
            _ => {
                return Err(fail(
                    "expected activation, weights, routes and optional bias",
                ));
            }
        };
        let [Some(y)] = node.outputs.as_slice() else {
            return Err(fail("expected exactly one grouped output"));
        };
        for id in node.inputs.iter().flatten().chain(std::iter::once(y)) {
            if source.try_value(*id).is_none() {
                return Err(fail(
                    "source operand is not live; supply the complete graph",
                ));
            }
        }
        if std::iter::once(w)
            .chain(bias)
            .any(|id| source.value(id).dtype() != DataType::Float32)
        {
            return Err(fail(
                "projection bank and bias must be FLOAT; retain other dtypes on the native path",
            ));
        }
        let shape = |id| {
            source
                .value(id)
                .tensor_shape()
                .ok_or_else(|| fail("operand tensor rank must be declared; supply source geometry"))
        };
        let bank = as_static_shape(shape(w)?)
            .ok_or_else(|| fail("weight bank requires concrete expert-major geometry"))?;
        let [experts, a, b] = bank.as_slice() else {
            return Err(fail("weight bank must have rank three"));
        };
        let (depth, width) = if transposed { (*b, *a) } else { (*a, *b) };
        if *experts == 0 || depth == 0 || width == 0 {
            return Err(fail(
                "empty bank axes retain native zero-K and route validation; export a nonempty bank",
            ));
        }
        check_projection_boundary(source, node, [x, routes, *y], depth, width)?;
        if let Some(bias) = bias
            && as_static_shape(shape(bias)?).as_deref() != Some(&[*experts, width])
        {
            return Err(fail("bias must retain exact expert-major [E,N] geometry"));
        }
        let mut graph = Graph::new();
        graph.ir_version = source.ir_version;
        graph.model_metadata_props = source.model_metadata_props.clone();
        graph.set_opset_import(String::new(), 29);
        let rows = graph.intern_symbol("expert_rows");
        let activation = graph.create_named_value(
            "expert_input",
            DataType::Float32,
            vec![Dim::Symbolic(rows), Dim::Static(depth)],
        );
        graph.add_input(activation);
        let weight =
            graph.create_named_value("expert_weights", DataType::Float32, static_shape([*a, *b]));
        graph.add_input(weight);
        let mut operands = vec![
            ExpertOperand::new(
                SourceInputSlot(1),
                weight,
                bank.clone(),
                vec![*a, *b],
                DataType::Float32,
                *experts,
            )
            .map_err(|detail| fail(&detail))?,
        ];
        let matrix = if transposed {
            let matrix = graph.create_value(DataType::Float32, static_shape([depth, width]));
            let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(weight)], vec![matrix]);
            transpose
                .attributes
                .insert("perm".into(), Attribute::Ints(vec![1, 0]));
            graph.insert_node(transpose);
            matrix
        } else {
            weight
        };
        let output_shape = vec![Dim::Symbolic(rows), Dim::Static(width)];
        let product = graph.create_value(DataType::Float32, output_shape.clone());
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(activation), Some(matrix)],
            vec![product],
        ));
        let output = if bias.is_some() {
            let bias =
                graph.create_named_value("expert_bias", DataType::Float32, static_shape([width]));
            graph.add_input(bias);
            operands.push(
                ExpertOperand::new(
                    SourceInputSlot(3),
                    bias,
                    vec![*experts, width],
                    vec![width],
                    DataType::Float32,
                    *experts,
                )
                .map_err(|detail| fail(&detail))?,
            );
            let output = graph.create_value(DataType::Float32, output_shape);
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(product), Some(bias)],
                vec![output],
            ));
            output
        } else {
            product
        };
        graph.add_output(output);
        graph.validate().map_err(|errors| {
            fail(&format!(
                "generated dense expert graph is invalid: {errors:?}"
            ))
        })?;
        Ok(Self {
            graph,
            activation,
            operands,
            experts: *experts,
        })
    }

    /// Export one original affine projection without routing or reduction.
    /// Codes, scales and optional zero points remain exact expert-major slices.
    pub fn from_affine_projection(source: &Graph, node: &Node) -> Result<Self, String> {
        let fail = |detail: &str| {
            format!(
                "{} node {:?} '{}': {detail}",
                node.op_type, node.id, node.name
            )
        };
        if node.op_type != crate::quantized_grouped::OP
            || node.domain != crate::RUNTIME_DOMAIN
            || !node.overload.is_empty()
            || source.effective_opset(node) != Some(1)
            || node
                .attributes
                .keys()
                .any(|k| !matches!(k.as_str(), "depth" | "block_size" | "zero"))
        {
            return Err(fail(
                "expected AffineQuantizedGroupedMatMul-1 with only depth/block_size/zero attributes",
            ));
        }
        if !(4..=5).contains(&node.inputs.len()) || node.inputs[..4].iter().any(Option::is_none) {
            return Err(fail(
                "expected activation, codes, routes, scales and optional packed zero points",
            ));
        }
        let [Some(y)] = node.outputs.as_slice() else {
            return Err(fail("expected exactly one projection output"));
        };
        for id in node.inputs.iter().flatten().chain(std::iter::once(y)) {
            if source.try_value(*id).is_none() {
                return Err(fail("source operand is not live"));
            }
        }
        let integer = |name: &str| {
            node.attr(name)
                .and_then(Attribute::as_int)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| fail(&format!("{name} must be a nonnegative INT")))
        };
        let depth = integer("depth")?;
        let block = integer("block_size")?;
        let zero = integer("zero")?;
        if zero > 15 {
            return Err(fail("zero must be a four-bit value"));
        }
        let x = node.inputs[0].unwrap();
        let routes = node.inputs[2].unwrap();
        let bank = source
            .value(node.inputs[1].unwrap())
            .tensor_shape()
            .and_then(|shape| as_static_shape(shape))
            .ok_or_else(|| fail("codes require concrete [experts,N,packed K] geometry"))?;
        let [experts, width, _] = bank.as_slice() else {
            return Err(fail("codes require rank three"));
        };
        if *experts == 0 || *width == 0 || depth == 0 {
            return Err(fail("expert count, N and K must be positive"));
        }
        check_projection_boundary(source, node, [x, routes, *y], depth, *width)?;
        let mut graph = Graph::new();
        graph.ir_version = source.ir_version;
        graph.model_metadata_props = source.model_metadata_props.clone();
        graph.set_opset_import(String::new(), 29);
        graph.set_opset_import("com.microsoft", 1);
        let rows = graph.intern_symbol("expert_rows");
        let activation = graph.create_named_value(
            "expert_input",
            DataType::Float32,
            vec![Dim::Symbolic(rows), Dim::Static(depth)],
        );
        graph.add_input(activation);
        let mut operands = Vec::new();
        let output = append_affine_projection(
            source,
            node,
            &mut graph,
            &mut operands,
            activation,
            AffineProjection {
                experts: *experts,
                width: *width,
                depth,
                block,
                zero,
                slots: [1, 3, 4],
            },
        )?;
        graph.add_output(output);
        graph
            .validate()
            .map_err(|e| fail(&format!("expert projection graph is invalid: {e:?}")))?;
        Ok(Self {
            graph,
            activation,
            operands,
            experts: *experts,
        })
    }

    /// Export the exact decoded projection of one original packed expert.
    /// Expert slicing is legal when every expert ends on a complete encoded
    /// block boundary. Routing and activation lane selection stay with the
    /// source operator, so gate/up/down may be placed independently without
    /// regrouping activation functions or changing source reduction order.
    pub fn from_packed_projection(source: &Graph, node: &Node) -> Result<Self, String> {
        let fail = |detail: &str| {
            format!(
                "{} node {:?} '{}': {detail}",
                node.op_type, node.id, node.name
            )
        };
        if node.op_type != crate::quantized_grouped::PACKED_OP
            || node.domain != crate::RUNTIME_DOMAIN
            || !node.overload.is_empty()
            || source.effective_opset(node) != Some(1)
        {
            return Err(fail(
                "expert projection requires PackedGroupedMatMul-1 in pkg.nxrt._private",
            ));
        }
        if node.attr(crate::packed_arithmetic::ATTRIBUTE).is_some() {
            return Err(fail(
                "expert placement does not handle an explicit activation arithmetic mode",
            ));
        }
        if crate::quantized_grouped::skips_negative_one(node) {
            return Err(fail(
                "expert placement requires nonnegative routes; keep the packed projection to execute -1 skips",
            ));
        }
        let [Some(x), Some(w), Some(routes)] = node.inputs.as_slice() else {
            return Err(fail(
                "expected activation, original encoded bank and group_indices inputs",
            ));
        };
        let [Some(y)] = node.outputs.as_slice() else {
            return Err(fail("expected exactly one projection output"));
        };
        for &id in [x, w, routes, y] {
            if source.try_value(id).is_none() {
                return Err(fail(&format!(
                    "value {id:?} is not live; supply a complete source graph"
                )));
            }
        }
        let metadata = crate::dequantize_packed::Metadata::from_node(node)
            .map_err(|detail| fail(&format!("original bank metadata: {detail}")))?;
        let [experts, width, depth] = metadata.shape() else {
            return Err(fail(
                "encoded expert bank must describe logical [experts,N,K] geometry",
            ));
        };
        if *experts == 0 || *width == 0 || *depth == 0 {
            return Err(fail(&format!(
                "expert count, N and K must be positive, got {:?}; supply a nonempty expert-major bank",
                metadata.shape()
            )));
        }
        if metadata.dtype() != DataType::Float32 {
            return Err(fail(
                "decoded weights must be FLOAT; use a supported source projection output_dtype",
            ));
        }
        let source_shape = source
            .value(*w)
            .tensor_shape()
            .and_then(|shape| as_static_shape(shape))
            .ok_or_else(|| fail("original byte bank must have a concrete physical extent"))?;
        metadata
            .validate_input(source.value(*w).dtype(), &source_shape)
            .map_err(|detail| fail(&format!("original encoded bank input 1: {detail}")))?;
        check_projection_boundary(source, node, [*x, *routes, *y], *depth, *width)?;
        let mut graph = Graph::new();
        graph.ir_version = source.ir_version;
        graph.model_metadata_props = source.model_metadata_props.clone();
        graph.set_opset_import(String::new(), 29);
        let rows = graph.intern_symbol("expert_rows");
        let activation = graph.create_named_value(
            "expert_input",
            DataType::Float32,
            vec![Dim::Symbolic(rows), Dim::Static(*depth)],
        );
        graph.add_input(activation);
        let mut decode = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
        decode.attributes.insert(
            "format".into(),
            Attribute::String(metadata.format().name().as_bytes().to_vec()),
        );
        decode.attributes.insert(
            "shape".into(),
            Attribute::Ints(
                [*width, *depth]
                    .into_iter()
                    .map(|n| {
                        i64::try_from(n)
                            .map_err(|_| fail("expert projection dimension exceeds INT64"))
                    })
                    .collect::<Result<_, _>>()?,
            ),
        );
        decode.attributes.insert(
            "output_dtype".into(),
            Attribute::Int(i64::from(metadata.dtype().to_onnx())),
        );
        let expert_metadata = crate::dequantize_packed::Metadata::from_node(&decode)
            .map_err(|detail| fail(&format!("expert decoding metadata: {detail}")))?;
        let bytes = expert_metadata.packed_bytes();
        if bytes.checked_mul(*experts) != Some(metadata.packed_bytes()) {
            return Err(fail(
                "expert byte slices must exactly partition the complete original encoded bank",
            ));
        }
        let encoded =
            graph.create_named_value("source_input_1", DataType::Uint8, static_shape([bytes]));
        graph.add_input(encoded);
        let decoded = graph.create_value(metadata.dtype(), static_shape([*width, *depth]));
        decode.inputs = vec![Some(encoded)];
        decode.outputs = vec![Some(decoded)];
        graph.insert_node(decode);
        let transposed = graph.create_value(metadata.dtype(), static_shape([*depth, *width]));
        let mut transpose = Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(decoded)],
            vec![transposed],
        );
        transpose
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        graph.insert_node(transpose);
        let output = graph.create_value(
            metadata.dtype(),
            vec![Dim::Symbolic(rows), Dim::Static(*width)],
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(activation), Some(transposed)],
            vec![output],
        ));
        graph.add_output(output);
        graph.validate().map_err(|errors| {
            fail(&format!(
                "generated expert projection is invalid: {errors:?}"
            ))
        })?;
        Ok(Self {
            graph,
            activation,
            experts: *experts,
            operands: vec![
                ExpertOperand::new(
                    SourceInputSlot(1),
                    encoded,
                    source_shape,
                    vec![bytes],
                    DataType::Uint8,
                    *experts,
                )
                .map_err(|detail| fail(&detail))?,
            ],
        })
    }
}

pub struct SelectedExpertBody {
    program: ExpertTensorProgram,
    hidden: usize,
    intermediate: usize,
}
impl SelectedExpertBody {
    pub fn program(&self) -> &ExpertTensorProgram {
        &self.program
    }
    pub fn graph(&self) -> &Graph {
        self.program.graph()
    }
    pub fn activation(&self) -> ValueId {
        self.program.activation()
    }
    pub fn operands(&self) -> &[ExpertOperand] {
        self.program.operands()
    }
    pub fn experts(&self) -> usize {
        self.program.experts()
    }
    pub fn hidden(&self) -> usize {
        self.hidden
    }
    pub fn intermediate(&self) -> usize {
        self.intermediate
    }
    /// Preserve the selected source decoding program: affine banks use exact
    /// MatMulNBits-compatible layouts; Q4_0 banks use DequantizePacked-29.
    /// Other or mixed encodings decline instead of reinterpreting their bytes.
    pub fn from_source(source: &Graph, node: &Node) -> Result<Self, String> {
        if node.op_type != super::OP
            || node.domain != crate::RUNTIME_DOMAIN
            || !node.overload.is_empty()
            || source.effective_opset(node) != Some(1)
        {
            return Err("expert body requires the selected QuantizedRoutedMoE-1 contract in pkg.nxrt._private".into());
        }
        let attributes = Attributes::from_node(node)?;
        let affine = matches!(
            (&attributes.first, &attributes.down),
            (BankEncoding::Affine { .. }, BankEncoding::Affine { .. })
        );
        let q4 = matches!((&attributes.first, &attributes.down),
            (BankEncoding::Packed(first), BankEncoding::Packed(down))
                if first.format() == crate::dequantize_packed::Format::Q4_0
                    && down.format() == crate::dequantize_packed::Format::Q4_0
                    && first.dtype() == DataType::Float32 && down.dtype() == DataType::Float32);
        if !affine && !q4 {
            let describe = |encoding: &BankEncoding| match encoding {
                BankEncoding::Packed(metadata) => format!(
                    "{} {:?} {:?}",
                    metadata.format().name(),
                    metadata.dtype(),
                    metadata.shape()
                ),
                BankEncoding::Affine { block, zero } => {
                    format!("affine:u4 Uint8/FLOAT block={block} zero={zero}")
                }
            };
            return Err(format!(
                "{} node {:?} '{}': packed/GGUF expert placement rejected first={}, down={}; supports Q4_0 x Q4_0 FLOAT source bodies or existing affine x affine layouts; preserve the CPU path or select a supported source encoding",
                node.op_type,
                node.id,
                node.name,
                describe(&attributes.first),
                describe(&attributes.down)
            ));
        }
        if let Some(value) = node
            .input_values()
            .find(|&value| source.try_value(value).is_none())
        {
            return Err(format!(
                "expert body source input {value:?} is not live; supply a valid complete source graph"
            ));
        }
        let fail =
            |message: &str| format!("{} node {:?} expert body: {message}", super::OP, node.id);
        let [Some(x), Some(_), Some(first), _, _, Some(_), _, _] = node.inputs.as_slice() else {
            return Err(fail(
                "expected the complete activation/router and two positional bank signatures",
            ));
        };
        let shape = |slot: usize| {
            node.inputs
                .get(slot)
                .copied()
                .flatten()
                .and_then(|id| source.try_value(id))
                .and_then(|value| value.tensor_shape())
                .and_then(|shape| as_static_shape(shape))
                .ok_or_else(|| fail("expert bank shapes must be concrete"))
        };
        let first_shape = match &attributes.first {
            BankEncoding::Affine { .. } => shape(2)?,
            BankEncoding::Packed(metadata) => metadata.shape().to_vec(),
        };
        let [experts, first_rows, _] = first_shape.as_slice() else {
            return Err(fail("first codes must be rank three"));
        };
        let hidden = source
            .value(*x)
            .tensor_shape()
            .and_then(|s| s.last())
            .and_then(|dim| dim.as_static())
            .filter(|&v| v > 0)
            .ok_or_else(|| fail("activation hidden width must be positive and concrete"))?;
        if *experts == 0 || *first_rows == 0 || !first_rows.is_multiple_of(2) {
            return Err(fail(
                "expert count must be positive and first projection must have paired gate/up rows",
            ));
        }
        let intermediate = *first_rows / 2;
        if attributes.k.get() > *experts {
            return Err(fail("top-k exceeds expert count"));
        }
        if source.value(*first).dtype() != DataType::Uint8
            || source.value(*x).dtype() != DataType::Float32
        {
            return Err(fail(
                "body requires FLOAT activation and byte-encoded expert codes",
            ));
        }
        let mut graph = Graph::new();
        graph.ir_version = source.ir_version;
        graph.model_metadata_props = source.model_metadata_props.clone();
        graph.set_opset_import(String::new(), 29);
        graph.set_opset_import("com.microsoft", 1);
        let rows = graph.intern_symbol("expert_rows");
        let activation = graph.create_named_value(
            "expert_input",
            DataType::Float32,
            vec![Dim::Symbolic(rows), Dim::Static(hidden)],
        );
        graph.add_input(activation);
        let mut operands = Vec::new();
        let mut projection = |graph: &mut Graph,
                              input,
                              encoding: &BankEncoding,
                              start: usize,
                              width: usize,
                              depth: usize|
         -> Result<ValueId, String> {
            if let BankEncoding::Packed(metadata) = encoding {
                if metadata.format() != crate::dequantize_packed::Format::Q4_0
                    || metadata.dtype() != DataType::Float32
                    || metadata.shape() != [*experts, width, depth]
                    || node.inputs[start + 1].is_some()
                    || node.inputs[start + 2].is_some()
                {
                    return Err(fail(
                        "Q4_0 source bank must match the complete expert-major FLOAT logical shape and omit affine scale/zero inputs",
                    ));
                }
                let id = node.inputs[start].ok_or_else(|| fail("missing Q4_0 bank"))?;
                let source_dims = shape(start)?;
                metadata
                    .validate_input(source.value(id).dtype(), &source_dims)
                    .map_err(|reason| fail(&format!("Q4_0 source input {start}: {reason}")))?;
                let mut decode = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
                decode.attributes.insert(
                    "format".into(),
                    Attribute::String(metadata.format().name().as_bytes().to_vec()),
                );
                decode.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(
                        [width, depth]
                            .into_iter()
                            .map(|n| {
                                i64::try_from(n)
                                    .map_err(|_| fail("Q4_0 body dimension exceeds INT64"))
                            })
                            .collect::<Result<_, _>>()?,
                    ),
                );
                decode.attributes.insert(
                    "output_dtype".into(),
                    Attribute::Int(i64::from(DataType::Float32.to_onnx())),
                );
                let body_metadata = crate::dequantize_packed::Metadata::from_node(&decode)?;
                let bytes = body_metadata.packed_bytes();
                if bytes.checked_mul(*experts) != Some(metadata.packed_bytes()) {
                    return Err(fail(
                        "Q4_0 expert byte ranges do not exactly partition the original bank",
                    ));
                }
                let encoded = graph.create_named_value(
                    format!("source_input_{start}"),
                    DataType::Uint8,
                    static_shape([bytes]),
                );
                graph.add_input(encoded);
                operands.push(
                    ExpertOperand::new(
                        SourceInputSlot(start),
                        encoded,
                        source_dims,
                        vec![bytes],
                        DataType::Uint8,
                        *experts,
                    )
                    .map_err(|detail| fail(&detail))?,
                );
                let decoded = graph.create_value(DataType::Float32, static_shape([width, depth]));
                decode.inputs = vec![Some(encoded)];
                decode.outputs = vec![Some(decoded)];
                graph.insert_node(decode);
                let transposed =
                    graph.create_value(DataType::Float32, static_shape([depth, width]));
                let mut transpose = Node::new(
                    NodeId(0),
                    "Transpose",
                    vec![Some(decoded)],
                    vec![transposed],
                );
                transpose
                    .attributes
                    .insert("perm".into(), Attribute::Ints(vec![1, 0]));
                graph.insert_node(transpose);
                let output = graph.create_value(
                    DataType::Float32,
                    vec![Dim::Symbolic(rows), Dim::Static(width)],
                );
                graph.insert_node(Node::new(
                    NodeId(0),
                    "MatMul",
                    vec![Some(input), Some(transposed)],
                    vec![output],
                ));
                return Ok(output);
            }
            let BankEncoding::Affine { block, zero } = encoding else {
                unreachable!("every selected source encoding was handled above")
            };
            append_affine_projection(
                source,
                node,
                graph,
                &mut operands,
                input,
                AffineProjection {
                    experts: *experts,
                    width,
                    depth,
                    block: *block,
                    zero: usize::from(*zero),
                    slots: [start, start + 1, start + 2],
                },
            )
        };
        let first = projection(
            &mut graph,
            activation,
            &attributes.first,
            2,
            *first_rows,
            hidden,
        )?;
        let ints = |graph: &mut Graph, values: &[i64]| {
            let value = graph.create_value(DataType::Int64, static_shape([values.len()]));
            graph.set_initializer(
                value,
                crate::WeightRef::Inline(std::sync::Arc::new(crate::TensorData::from_raw(
                    DataType::Int64,
                    vec![values.len()],
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))),
            );
            value
        };
        let end = ints(
            &mut graph,
            &[i64::try_from(*first_rows).map_err(|_| fail("first width exceeds INT64"))?],
        );
        let axis = ints(&mut graph, &[1]);
        let step = ints(&mut graph, &[2]);
        let slice = |graph: &mut Graph, offset| {
            let start = ints(graph, &[offset]);
            let output = graph.create_value(
                DataType::Float32,
                vec![Dim::Symbolic(rows), Dim::Static(intermediate)],
            );
            graph.insert_node(Node::new(
                NodeId(0),
                "Slice",
                vec![Some(first), Some(start), Some(end), Some(axis), Some(step)],
                vec![output],
            ));
            output
        };
        let gate = slice(&mut graph, 0);
        let up = slice(&mut graph, 1);
        let scalar = |graph: &mut Graph, float: f32| {
            let value = graph.create_value(DataType::Float32, static_shape([]));
            graph.set_initializer(
                value,
                crate::WeightRef::Inline(std::sync::Arc::new(crate::TensorData::from_raw(
                    DataType::Float32,
                    vec![],
                    float.to_le_bytes().to_vec(),
                ))),
            );
            value
        };
        let limit = scalar(&mut graph, attributes.limit);
        let minimum = scalar(&mut graph, -attributes.limit);
        let beta = scalar(&mut graph, attributes.beta);
        let op = |graph: &mut Graph, name, inputs: Vec<_>| {
            let value = graph.create_value(
                DataType::Float32,
                vec![Dim::Symbolic(rows), Dim::Static(intermediate)],
            );
            graph.insert_node(Node::new(NodeId(0), name, inputs, vec![value]));
            value
        };
        let gate = op(&mut graph, "Min", vec![Some(gate), Some(limit)]);
        let up = op(
            &mut graph,
            "Clip",
            vec![Some(up), Some(minimum), Some(limit)],
        );
        let up = op(&mut graph, "Add", vec![Some(up), Some(beta)]);
        let activated = graph.create_value(
            DataType::Float32,
            vec![Dim::Symbolic(rows), Dim::Static(intermediate)],
        );
        let mut activation_node = Node::new(
            NodeId(0),
            "SwiGLU",
            vec![Some(gate), Some(up)],
            vec![activated],
        );
        activation_node
            .attributes
            .insert("alpha".into(), Attribute::Float(attributes.alpha));
        graph.insert_node(activation_node);
        let output = projection(
            &mut graph,
            activated,
            &attributes.down,
            5,
            hidden,
            intermediate,
        )?;
        graph.add_output(output);
        graph
            .validate()
            .map_err(|errors| fail(&format!("generated body graph is invalid: {errors:?}")))?;
        Ok(Self {
            program: ExpertTensorProgram {
                graph,
                activation,
                operands,
                experts: *experts,
            },
            hidden,
            intermediate,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expert_operand_rejects_inexact_partitions_and_unaddressable_storage() {
        let make = |source_shape, body_shape, dtype, experts| {
            ExpertOperand::new(
                SourceInputSlot(3),
                ValueId(0),
                source_shape,
                body_shape,
                dtype,
                experts,
            )
        };
        assert!(make(vec![3, 5, 3], vec![5, 2], DataType::Float32, 3).is_err());
        assert!(make(vec![3, 5, 3], vec![5, 3], DataType::Float32, 0).is_err());
        assert!(make(vec![usize::MAX], vec![usize::MAX], DataType::Float32, 1).is_err());
        assert!(make(vec![usize::MAX, 2], vec![1], DataType::Uint8, 1).is_err());
        let repaired = make(vec![3, 5, 3], vec![5, 3], DataType::Float32, 3).unwrap();
        assert_eq!(repaired.expert_bytes(), 60);
        assert_eq!(repaired.body_strides(), &[3, 1]);
        // Coordinates reach the last in-slice scalar, not the next expert.
        let last = 4 * repaired.body_strides()[0] + 2 * repaired.body_strides()[1];
        assert_eq!((last as usize + 1) * 4, repaired.expert_bytes());
    }

    fn dense_projection(
        transposed: bool,
        bias: bool,
        depth: usize,
        width: usize,
    ) -> (Graph, NodeId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let weights = if transposed {
            vec![3, width, depth]
        } else {
            vec![3, depth, width]
        };
        let mut inputs = Vec::new();
        for (dtype, dims) in [
            (DataType::Float32, vec![2, depth]),
            (DataType::Float32, weights),
            (DataType::Int32, vec![2, 2]),
        ] {
            let v = graph.create_value(dtype, static_shape(dims));
            graph.add_input(v);
            inputs.push(Some(v));
        }
        if bias {
            let b = graph.create_value(DataType::Float32, static_shape([3, width]));
            graph.add_input(b);
            inputs.push(Some(b));
        }
        let y = graph.create_value(DataType::Float32, static_shape([2, 2, width]));
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "GroupedMatMul", inputs, vec![y]);
        if transposed {
            node.attributes.insert("transB".into(), Attribute::Int(1));
        }
        let id = graph.insert_node(node);
        (graph, id)
    }

    #[test]
    fn dense_projection_preserves_physical_orientation_and_separate_bias_add() {
        for (depth, width) in [(1, 3), (5, 2)] {
            for transposed in [false, true] {
                for biased in [false, true] {
                    let (mut graph, id) = dense_projection(transposed, biased, depth, width);
                    // Both spellings of an omitted optional operand have the same body.
                    if !biased {
                        graph.push_input(id, None);
                    }
                    let program =
                        ExpertTensorProgram::from_dense_projection(&graph, graph.node(id)).unwrap();
                    assert_eq!(program.experts(), 3);
                    let operand = &program.operands()[0];
                    let physical = if transposed {
                        vec![width, depth]
                    } else {
                        vec![depth, width]
                    };
                    assert_eq!(operand.body_shape(), physical);
                    assert_eq!(operand.expert_bytes(), depth * width * 4);
                    assert_eq!(operand.body_strides(), &[physical[1] as i64, 1]);
                    assert_eq!(program.operands().len(), if biased { 2 } else { 1 });
                    let order = program.graph().topological_order().unwrap();
                    let ops = order
                        .iter()
                        .map(|&id| program.graph().node(id).op_type.as_str())
                        .collect::<Vec<_>>();
                    let mut expected = Vec::new();
                    if transposed {
                        expected.push("Transpose");
                    }
                    expected.push("MatMul");
                    if biased {
                        expected.push("Add");
                    }
                    assert_eq!(ops, expected);
                    assert!(program.graph().initializers().is_empty());
                    if biased {
                        let b = &program.operands()[1];
                        assert_eq!(b.source().get(), 3);
                        assert_eq!(b.body_shape(), &[width]);
                        assert_eq!(b.expert_bytes(), width * 4);
                    }
                    // Original expert-major storage versus the exported matrix's
                    // physical strides, with a separately applied bias boundary.
                    let weights = (0..3 * depth * width)
                        .map(|i| (i as f32 - 9.0) / 8.0)
                        .collect::<Vec<_>>();
                    for expert in 0..3 {
                        for column in 0..width {
                            let mut source = 0.0f32;
                            let mut body = 0.0f32;
                            for k in 0..depth {
                                let x = (k as f32 - 2.0) / 4.0;
                                let source_index = expert * depth * width
                                    + if transposed {
                                        column * depth + k
                                    } else {
                                        k * width + column
                                    };
                                source += x * weights[source_index];
                                let coordinates =
                                    if transposed { [column, k] } else { [k, column] };
                                let offset = coordinates
                                    .iter()
                                    .zip(operand.body_strides())
                                    .map(|(&v, &s)| v * s as usize)
                                    .sum::<usize>();
                                body += x * weights[expert * operand.expert_bytes() / 4 + offset];
                            }
                            let bias = if biased {
                                expert as f32 - column as f32
                            } else {
                                0.0
                            };
                            assert_eq!((source + bias).to_bits(), (body + bias).to_bits());
                        }
                    }
                }
            }
        }
        // A bias-seeded dot loses this bias to cancellation. The exported
        // graph must instead feed a completed MatMul into a separate Add.
        let dot = [1.0e20f32, -1.0e20]
            .into_iter()
            .fold(0.0f32, |sum, v| sum + v);
        assert_eq!(dot + 1.0, 1.0);
        assert_eq!(
            [1.0e20f32, -1.0e20]
                .into_iter()
                .fold(1.0f32, |sum, v| sum + v),
            0.0
        );
        let (graph, id) = dense_projection(false, true, 1, 1);
        let program = ExpertTensorProgram::from_dense_projection(&graph, graph.node(id)).unwrap();
        let order = program.graph().topological_order().unwrap();
        let add = program.graph().node(*order.last().unwrap());
        assert_eq!(add.op_type, "Add");
        assert_eq!(
            program.graph().value(add.inputs[0].unwrap()).producer,
            Some(order[0])
        );
    }

    #[test]
    fn dense_projection_rejects_unproved_contracts_and_recovers() {
        let (mut graph, id) = dense_projection(false, true, 5, 2);
        let original = graph.node(id).clone();
        for (name, value) in [
            ("transB", Attribute::String(b"1".to_vec())),
            ("extra", Attribute::Int(0)),
        ] {
            graph
                .node_mut(id)
                .attributes_mut()
                .insert(name.into(), value);
            assert!(ExpertTensorProgram::from_dense_projection(&graph, graph.node(id)).is_err());
            graph.replace_node(id, original.clone());
        }
        graph.node_mut(id).set_domain("custom");
        assert!(ExpertTensorProgram::from_dense_projection(&graph, graph.node(id)).is_err());
        graph.replace_node(id, original.clone());
        graph.replace_input(id, 2, None);
        assert!(ExpertTensorProgram::from_dense_projection(&graph, graph.node(id)).is_err());
        graph.replace_node(id, original.clone());
        let routes = original.inputs[2].unwrap();
        graph.value_mut(routes).set_shape(static_shape([3, 2]));
        assert!(ExpertTensorProgram::from_dense_projection(&graph, graph.node(id)).is_err());
        graph.value_mut(routes).set_shape(static_shape([2, 2]));
        let w = original.inputs[1].unwrap();
        graph.value_mut(w).set_dtype(DataType::Float64);
        assert!(ExpertTensorProgram::from_dense_projection(&graph, graph.node(id)).is_err());
        graph.value_mut(w).set_dtype(DataType::Float32);
        let bias = original.inputs[3].unwrap();
        graph.value_mut(bias).set_shape(static_shape([3, 1]));
        assert!(ExpertTensorProgram::from_dense_projection(&graph, graph.node(id)).is_err());
        graph.value_mut(bias).set_shape(static_shape([3, 2]));
        assert!(ExpertTensorProgram::from_dense_projection(&graph, graph.node(id)).is_ok());
        for (depth, width) in [(0, 2), (5, 0)] {
            let (graph, id) = dense_projection(false, true, depth, width);
            assert!(ExpertTensorProgram::from_dense_projection(&graph, graph.node(id)).is_err());
        }
    }

    fn affine_projection(explicit_zero: bool) -> (Graph, NodeId) {
        let mut graph = Graph::new();
        graph.set_opset_import(crate::RUNTIME_DOMAIN, 1);
        let mut inputs = Vec::new();
        for (dtype, dims) in [
            (DataType::Float32, vec![2, 48]),
            (DataType::Uint8, vec![3, 5, 24]),
            (DataType::Int64, vec![2, 2]),
            (DataType::Float32, vec![3, 5, 3]),
            (DataType::Uint8, vec![3, 5, 2]),
        ]
        .into_iter()
        .take(if explicit_zero { 5 } else { 4 })
        {
            let v = graph.create_value(dtype, static_shape(dims));
            graph.add_input(v);
            inputs.push(Some(v));
        }
        let y = graph.create_value(DataType::Float32, static_shape([2, 2, 5]));
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), crate::quantized_grouped::OP, inputs, vec![y]);
        node.domain = crate::RUNTIME_DOMAIN.into();
        for (name, value) in [("depth", 48), ("block_size", 16), ("zero", 8)] {
            node.attributes.insert(name.into(), Attribute::Int(value));
        }
        let id = graph.insert_node(node);
        (graph, id)
    }

    #[test]
    fn affine_projection_keeps_original_operand_slots_and_odd_block_zero_padding() {
        for explicit_zero in [false, true] {
            let (graph, id) = affine_projection(explicit_zero);
            let program =
                ExpertTensorProgram::from_affine_projection(&graph, graph.node(id)).unwrap();
            assert_eq!(program.experts(), 3);
            let expected = if explicit_zero {
                vec![(1, 120), (3, 60), (4, 10)]
            } else {
                vec![(1, 120), (3, 60)]
            };
            assert_eq!(
                program
                    .operands()
                    .iter()
                    .map(|v| (v.source().get(), v.expert_bytes()))
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(program.operands()[0].body_shape(), &[5, 3, 8]);
            assert_eq!(program.operands()[0].body_strides(), &[24, 8, 1]);
            assert_eq!(program.operands()[1].body_strides(), &[3, 1]);
            assert_eq!(program.operands()[1].body_shape(), &[5, 3]);
            if explicit_zero {
                assert_eq!(program.operands()[2].body_shape(), &[5, 2]);
                assert_eq!(program.operands()[2].body_strides(), &[2, 1]);
            }
            let order = program.graph().topological_order().unwrap();
            assert_eq!(order.len(), 1);
            let mm = program.graph().node(order[0]);
            assert_eq!(mm.op_type, "MatMulNBits");
            assert_eq!(mm.domain, "com.microsoft");
            assert_eq!(mm.attr("K").and_then(Attribute::as_int), Some(48));
            assert_eq!(mm.attr("N").and_then(Attribute::as_int), Some(5));
            assert_eq!(mm.inputs[3].is_some(), explicit_zero);
        }
    }

    #[test]
    fn affine_projection_expert_slices_preserve_nibble_scale_and_zero_math() {
        let (graph, id) = affine_projection(true);
        let program = ExpertTensorProgram::from_affine_projection(&graph, graph.node(id)).unwrap();
        // Three odd-block banks: unused high zero nibbles deliberately differ.
        let codes: Vec<u8> = (0..360).map(|i| ((i * 13 + 5) % 256) as u8).collect();
        let scales: Vec<f32> = (0..45).map(|i| (i + 1) as f32 / 128.0).collect();
        let zeros: Vec<u8> = (0..30).map(|i| ((i * 7 + 3) % 256) as u8).collect();
        for expert in 0..3 {
            let code_stride = program.operands()[0].expert_bytes();
            let scale_stride = program.operands()[1].expert_bytes() / 4;
            let zero_stride = program.operands()[2].expert_bytes();
            let body_codes = &codes[expert * code_stride..(expert + 1) * code_stride];
            let body_scales = &scales[expert * scale_stride..(expert + 1) * scale_stride];
            let body_zeros = &zeros[expert * zero_stride..(expert + 1) * zero_stride];
            for rows in [1, 2, 5] {
                for row in 0..rows {
                    for column in 0..5 {
                        let mut source_sum = 0.0f32;
                        let mut body_sum = 0.0f32;
                        // Source grouped projection: absolute expert-major addressing.
                        for k in 0..48 {
                            let byte = codes[(expert * 5 + column) * 24 + k / 2];
                            let q = (byte >> ((k % 2) * 4)) & 15;
                            let block = k / 16;
                            let zp = zeros[(expert * 5 + column) * 2 + block / 2];
                            let z = (zp >> ((block % 2) * 4)) & 15;
                            let x = ((row * 19 + k * 3) % 23) as f32 / 11.0 - 1.0;
                            source_sum += x
                                * (f32::from(q) - f32::from(z))
                                * scales[(expert * 5 + column) * 3 + block];
                        }
                        // MatMulNBits operand layout: N,block,packed-within-block.
                        for block in 0..3 {
                            let zp = (body_zeros[column * 2 + block / 2] >> ((block % 2) * 4)) & 15;
                            for within in 0..16 {
                                let byte = body_codes[(column * 3 + block) * 8 + within / 2];
                                let q = (byte >> ((within % 2) * 4)) & 15;
                                let k = block * 16 + within;
                                let x = ((row * 19 + k * 3) % 23) as f32 / 11.0 - 1.0;
                                body_sum += x
                                    * (f32::from(q) - f32::from(zp))
                                    * body_scales[column * 3 + block];
                            }
                        }
                        assert_eq!(source_sum, body_sum);
                        assert!(source_sum.is_finite());
                    }
                }
            }
        }
    }

    #[test]
    fn affine_projection_rejects_changed_contract_then_accepts_healthy_source() {
        let (mut graph, id) = affine_projection(false);
        let original = graph.node(id).clone();
        for (name, value) in [
            ("zero", 7),
            ("block_size", 32),
            ("depth", 64),
            ("unknown", 1),
        ] {
            graph
                .node_mut(id)
                .attributes_mut()
                .insert(name.into(), Attribute::Int(value));
            assert!(ExpertTensorProgram::from_affine_projection(&graph, graph.node(id)).is_err());
            graph.replace_node(id, original.clone());
        }
        let scales = original.inputs[3].unwrap();
        graph.value_mut(scales).set_dtype(DataType::Uint8);
        assert!(ExpertTensorProgram::from_affine_projection(&graph, graph.node(id)).is_err());
        graph.value_mut(scales).set_dtype(DataType::Float32);
        assert!(ExpertTensorProgram::from_affine_projection(&graph, graph.node(id)).is_ok());
        let (mut graph, id) = affine_projection(true);
        graph
            .node_mut(id)
            .attributes_mut()
            .insert("zero".into(), Attribute::Int(3));
        assert!(ExpertTensorProgram::from_affine_projection(&graph, graph.node(id)).is_ok());
    }

    fn packed_projection(
        format: crate::dequantize_packed::Format,
        selected_input: bool,
    ) -> (Graph, NodeId) {
        let mut graph = Graph::new();
        graph.set_opset_import(crate::RUNTIME_DOMAIN, 1);
        let depth = format.block().0 * 2;
        let width = 5;
        let experts = 3;
        let mut node = Node::new(
            NodeId(0),
            crate::quantized_grouped::PACKED_OP,
            vec![],
            vec![],
        );
        node.domain = crate::RUNTIME_DOMAIN.into();
        node.attributes.insert(
            "format".into(),
            Attribute::String(format.name().as_bytes().to_vec()),
        );
        node.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![experts, width, depth as i64]),
        );
        node.attributes
            .insert("output_dtype".into(), Attribute::Int(1));
        let metadata = crate::dequantize_packed::Metadata::from_node(&node).unwrap();
        let activation_shape = if selected_input {
            vec![2, 2, depth]
        } else {
            vec![2, depth]
        };
        let x = graph.create_value(DataType::Float32, static_shape(activation_shape));
        let w = graph.create_value(DataType::Uint8, static_shape([metadata.packed_bytes()]));
        let routes = graph.create_value(DataType::Int64, static_shape([2, 2]));
        let y = graph.create_value(DataType::Float32, static_shape([2, 2, width as usize]));
        for id in [x, w, routes] {
            graph.add_input(id);
        }
        graph.add_output(y);
        node.inputs = vec![Some(x), Some(w), Some(routes)];
        node.outputs = vec![Some(y)];
        let id = graph.insert_node(node);
        (graph, id)
    }

    #[test]
    fn independent_projection_boundaries_accept_runtime_validated_symbols_and_reject_static_conflicts()
     {
        use crate::dequantize_packed::Format;
        let fixtures = [
            dense_projection(false, true, 5, 2),
            affine_projection(true),
            packed_projection(Format::Q4_0, false),
        ];
        for (mut graph, id) in fixtures {
            let export = |graph: &Graph| match graph.node(id).op_type.as_str() {
                "GroupedMatMul" => {
                    ExpertTensorProgram::from_dense_projection(graph, graph.node(id))
                }
                crate::quantized_grouped::OP => {
                    ExpertTensorProgram::from_affine_projection(graph, graph.node(id))
                }
                _ => ExpertTensorProgram::from_packed_projection(graph, graph.node(id)),
            };
            let node = graph.node(id);
            let x = node.inputs[0].unwrap();
            let routes = node.inputs[2].unwrap();
            let y = node.outputs[0].unwrap();
            let m = Dim::Symbolic(graph.intern_symbol("shared_rows"));
            let other = Dim::Symbolic(graph.intern_symbol("different_rows"));
            let selections = Dim::Symbolic(graph.intern_symbol("shared_selections"));
            for value in [x, routes, y] {
                graph.value_mut(value).set_dim(0, m);
            }
            graph.value_mut(routes).set_dim(1, selections);
            graph.value_mut(y).set_dim(1, selections);
            assert!(export(&graph).is_ok());
            graph.value_mut(routes).set_dim(0, other);
            let output_rows = Dim::Symbolic(graph.intern_symbol("output_rows"));
            let output_selections = Dim::Symbolic(graph.intern_symbol("output_selections"));
            graph.value_mut(y).set_dim(0, output_rows);
            graph.value_mut(y).set_dim(1, output_selections);
            assert!(export(&graph).is_ok());
            // Check every pair of known M extents, including route versus
            // output when activation M remains symbolic.
            for known_pair in [[0, 1], [0, 2], [1, 2]] {
                for value in [x, routes, y] {
                    graph.value_mut(value).set_dim(0, m);
                }
                let values = [x, routes, y];
                graph
                    .value_mut(values[known_pair[0]])
                    .set_dim(0, Dim::Static(2));
                graph
                    .value_mut(values[known_pair[1]])
                    .set_dim(0, Dim::Static(3));
                assert!(export(&graph).is_err());
            }
            for value in [x, routes, y] {
                graph.value_mut(value).set_dim(0, m);
            }
            graph.value_mut(routes).set_dim(1, Dim::Static(2));
            graph.value_mut(y).set_dim(1, Dim::Static(3));
            assert!(export(&graph).is_err());
            graph.value_mut(routes).set_dim(1, selections);
            graph.value_mut(y).set_dim(1, Dim::Static(3));
            assert!(export(&graph).is_ok());
            let output_shape = graph.value(y).shape().to_vec();
            let mut short_output = output_shape.clone();
            short_output.remove(1);
            graph.value_mut(y).set_shape(short_output);
            assert!(export(&graph).is_err());
            graph.value_mut(y).set_shape(output_shape);
            let routes_shape = graph.value(routes).shape().to_vec();
            let mut long_routes = routes_shape.clone();
            long_routes.push(Dim::Static(1));
            graph.value_mut(routes).set_shape(long_routes);
            assert!(export(&graph).is_err());
            graph.value_mut(routes).set_shape(routes_shape);
            assert!(export(&graph).is_ok());
        }
    }

    #[test]
    fn packed_projection_preserves_all_source_formats_and_exact_expert_extents() {
        use crate::dequantize_packed::{Format, Metadata};
        for &format in Format::ALL {
            // Routed flattening remains in the source graph, before this
            // rank-two projection contract.
            let (graph, id) = packed_projection(format, false);
            let program =
                ExpertTensorProgram::from_packed_projection(&graph, graph.node(id)).unwrap();
            assert_eq!(program.experts(), 3);
            assert_eq!(program.graph().inputs().len(), 2);
            assert!(program.graph().initializers().is_empty());
            let operand = &program.operands()[0];
            assert_eq!(operand.source().get(), 1);
            let expert_bytes = 5 * 2 * format.block().1;
            assert_eq!(operand.expert_bytes(), expert_bytes);
            assert_eq!(operand.body_shape(), &[expert_bytes]);
            assert_eq!(operand.body_strides(), &[1]);
            assert_eq!(operand.source_shape(), &[3 * expert_bytes]);
            assert_eq!(operand.dtype(), DataType::Uint8);
            let order = program.graph().topological_order().unwrap();
            let ops: Vec<_> = order
                .iter()
                .map(|&id| program.graph().node(id).op_type.as_str())
                .collect();
            assert_eq!(ops, ["DequantizePacked", "Transpose", "MatMul"]);
            let decoded = Metadata::from_node(program.graph().node(order[0])).unwrap();
            assert_eq!(decoded.format(), format);
            assert_eq!(decoded.shape(), &[5, format.block().0 * 2]);
            assert_eq!(decoded.dtype(), DataType::Float32);
            assert_eq!(decoded.packed_bytes(), expert_bytes);
            program.graph().validate().unwrap();
        }
    }

    #[test]
    fn packed_projection_rejects_unproved_source_geometry_and_type_changes() {
        use crate::dequantize_packed::Format;
        for change in 0..7 {
            let (mut graph, id) = packed_projection(Format::Q4K, false);
            let node = graph.node(id).clone();
            let x = node.inputs[0].unwrap();
            let w = node.inputs[1].unwrap();
            let routes = node.inputs[2].unwrap();
            let y = node.outputs[0].unwrap();
            let expected = match change {
                0 => {
                    graph.value_mut(w).set_shape(static_shape([1]));
                    "encoded bank input 1"
                }
                1 => {
                    graph.value_mut(x).set_shape(static_shape([2, 256]));
                    "last dimension equal"
                }
                2 => {
                    graph.value_mut(y).set_dtype(DataType::Float16);
                    "requires FLOAT"
                }
                3 => {
                    graph.value_mut(routes).set_dtype(DataType::Float32);
                    "INT32 or INT64"
                }
                4 => {
                    graph.value_mut(y).set_shape(static_shape([2, 2, 7]));
                    "last dimension must equal"
                }
                5 => {
                    graph.value_mut(x).set_shape(static_shape([2, 2, 512]));
                    "rank two"
                }
                _ => {
                    graph
                        .node_mut(id)
                        .attributes_mut()
                        .insert("shape".into(), Attribute::Ints(vec![0, 5, 512]));
                    "must be positive"
                }
            };
            let error = match ExpertTensorProgram::from_packed_projection(&graph, graph.node(id)) {
                Ok(_) => panic!("malformed source must fail"),
                Err(error) => error,
            };
            assert!(error.contains(expected), "{error}");
            assert!(error.contains("PackedGroupedMatMul"), "{error}");
        }
    }

    fn source() -> (Graph, NodeId) {
        let mut graph = Graph::new();
        graph.set_opset_import(crate::RUNTIME_DOMAIN, 1);
        let mut inputs = Vec::new();
        for (dtype, shape) in [
            (DataType::Float32, vec![2, 16]),
            (DataType::Float32, vec![2, 3]),
            (DataType::Uint8, vec![3, 32, 8]),
            (DataType::Float32, vec![3, 32, 1]),
            (DataType::Uint8, vec![3, 32, 1]),
            (DataType::Uint8, vec![3, 16, 8]),
            (DataType::Float32, vec![3, 16, 1]),
            (DataType::Uint8, vec![3, 16, 1]),
        ] {
            let value = graph.create_value(dtype, static_shape(shape));
            graph.add_input(value);
            inputs.push(Some(value));
        }
        let y = graph.create_value(DataType::Float32, static_shape([2, 16]));
        let mut node = Node::new(NodeId(0), super::super::OP, inputs, vec![y]);
        node.domain = crate::RUNTIME_DOMAIN.into();
        node.attributes = [
            ("k", Attribute::Int(2)),
            ("alpha", Attribute::Float(1.7)),
            ("beta", Attribute::Float(0.125)),
            ("limit", Attribute::Float(0.75)),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v))
        .collect();
        for prefix in ["first", "down"] {
            BankEncoding::Affine { block: 16, zero: 8 }
                .write_attributes(&mut node, prefix)
                .unwrap();
        }
        let id = graph.insert_node(node);
        graph.add_output(y);
        (graph, id)
    }
    fn packed_source(
        first: crate::dequantize_packed::Format,
        down: crate::dequantize_packed::Format,
    ) -> (Graph, NodeId) {
        let mut graph = Graph::new();
        graph.set_opset_import(crate::RUNTIME_DOMAIN, 1);
        let x = graph.create_value(DataType::Float32, static_shape([2, 32]));
        let router = graph.create_value(DataType::Float32, static_shape([2, 3]));
        graph.add_input(x);
        graph.add_input(router);
        let mut inputs = vec![Some(x), Some(router)];
        let y = graph.create_value(DataType::Float32, static_shape([2, 32]));
        let mut node = Node::new(NodeId(0), super::super::OP, vec![], vec![y]);
        node.domain = crate::RUNTIME_DOMAIN.into();
        node.name = "packed_source_witness".into();
        node.attributes.insert("k".into(), Attribute::Int(2));
        node.attributes
            .insert("alpha".into(), Attribute::Float(1.7));
        node.attributes
            .insert("beta".into(), Attribute::Float(0.125));
        node.attributes
            .insert("limit".into(), Attribute::Float(0.75));
        for (prefix, format, dims) in [
            ("first", first, vec![3, 128, 32]),
            ("down", down, vec![3, 32, 64]),
        ] {
            let mut descriptor = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
            descriptor
                .attributes
                .insert("format".into(), Attribute::String(format.name().into()));
            descriptor
                .attributes
                .insert("shape".into(), Attribute::Ints(dims));
            let metadata = crate::dequantize_packed::Metadata::from_node(&descriptor).unwrap();
            let value =
                graph.create_value(DataType::Uint8, static_shape([metadata.packed_bytes()]));
            graph.add_input(value);
            inputs.extend([Some(value), None, None]);
            BankEncoding::Packed(metadata)
                .write_attributes(&mut node, prefix)
                .unwrap();
        }
        node.inputs = inputs;
        let id = graph.insert_node(node);
        graph.add_output(y);
        (graph, id)
    }

    #[test]
    fn q4_body_preserves_flat_expert_ranges_and_standard_decoding_before_transpose() {
        use crate::dequantize_packed::{Format, Metadata};
        let (graph, id) = packed_source(Format::Q4_0, Format::Q4_0);
        let body = SelectedExpertBody::from_source(&graph, graph.node(id)).unwrap();
        assert_eq!(
            (body.experts(), body.hidden(), body.intermediate()),
            (3, 32, 64)
        );
        assert_eq!(
            body.operands()
                .iter()
                .map(|o| (
                    o.source().get(),
                    o.source_shape().to_vec(),
                    o.body_shape().to_vec(),
                    o.expert_bytes()
                ))
                .collect::<Vec<_>>(),
            vec![
                (2, vec![6912], vec![2304], 2304),
                (5, vec![3456], vec![1152], 1152)
            ]
        );
        let mut decoded = Vec::new();
        for node in body
            .graph()
            .nodes()
            .values()
            .filter(|n| n.op_type == "DequantizePacked")
        {
            let metadata = Metadata::from_node(node).unwrap();
            assert_eq!(metadata.format(), Format::Q4_0);
            assert_eq!(metadata.dtype(), DataType::Float32);
            decoded.push(metadata.shape().to_vec());
        }
        decoded.sort();
        assert_eq!(decoded, vec![vec![32, 64], vec![128, 32]]);
        assert_eq!(
            body.graph()
                .nodes()
                .values()
                .filter(|n| n.op_type == "MatMul")
                .count(),
            2
        );
        assert_eq!(
            body.graph()
                .nodes()
                .values()
                .filter(|n| n.op_type == "Transpose"
                    && n.attr("perm").and_then(Attribute::as_ints) == Some(&[1, 0][..]))
                .count(),
            2
        );
        assert!(
            body.graph()
                .nodes()
                .values()
                .all(|n| !matches!(n.op_type.as_str(), "MatMulNBits" | "TopK" | "Softmax"))
        );
        assert!(
            body.graph()
                .initializers()
                .values()
                .all(|weight| weight.dtype() != DataType::Uint8),
            "encoded weights remain runtime views, never embedded or persistent decoded banks"
        );
        body.graph().validate().unwrap();
    }

    #[test]
    fn q4_export_declines_other_or_mixed_formats_and_incorrect_physical_extents() {
        use crate::dequantize_packed::Format;
        for (first, down) in [(Format::Q4_0, Format::Q8_0), (Format::Q8_0, Format::Q4_0)] {
            let (graph, id) = packed_source(first, down);
            let error = SelectedExpertBody::from_source(&graph, graph.node(id))
                .err()
                .unwrap();
            assert!(
                error.contains("node NodeId")
                    && error.contains(first.name())
                    && error.contains(down.name())
                    && error.contains("Float32"),
                "{error}"
            );
        }
        let (mut graph, id) = packed_source(Format::Q4_0, Format::Q4_0);
        let value = graph.node(id).inputs[2].unwrap();
        graph.value_mut(value).set_shape(static_shape([6911]));
        let error = SelectedExpertBody::from_source(&graph, graph.node(id))
            .err()
            .unwrap();
        assert!(error.contains("source input 2"), "{error}");
        graph.value_mut(value).set_shape(static_shape([6912]));
        assert!(SelectedExpertBody::from_source(&graph, graph.node(id)).is_ok());
    }

    #[test]
    fn body_has_complete_interleaved_math_runtime_slices_and_no_routing() {
        let (graph, node) = source();
        let body = SelectedExpertBody::from_source(&graph, graph.node(node)).unwrap();
        assert_eq!(
            (body.program.experts, body.hidden, body.intermediate),
            (3, 16, 16)
        );
        assert_eq!(
            body.program.graph.initializers().len(),
            8,
            "only fixed source literals are initializers"
        );
        assert!(
            body.program.graph.inputs().iter().all(|id| !body
                .program
                .graph
                .initializers()
                .contains_key(id)),
            "activation and every expert bank slice stay runtime operands"
        );
        assert_eq!(body.program.graph.inputs().len(), 7);
        assert_eq!(
            body.program
                .operands
                .iter()
                .map(|x| x.source().get())
                .collect::<Vec<_>>(),
            [2, 3, 4, 5, 6, 7]
        );
        assert_eq!(body.program.operands[0].body_shape(), [32, 1, 8]);
        assert_eq!(body.program.operands[0].source_shape(), [3, 32, 8]);
        assert_eq!(body.program.operands[0].expert_bytes(), 256);
        let nodes: Vec<_> = body.program.graph.nodes().values().collect();
        assert_eq!(
            nodes.iter().filter(|x| x.op_type == "MatMulNBits").count(),
            2
        );
        assert!(nodes.iter().all(|x| !matches!(
            x.op_type.as_str(),
            "TopK" | "Softmax" | "Where" | "ReduceSum"
        )));
        assert_eq!(
            nodes
                .iter()
                .find(|x| x.op_type == "SwiGLU")
                .unwrap()
                .attr("alpha")
                .and_then(Attribute::as_float),
            Some(1.7)
        );
        body.program.graph.validate().unwrap();
    }
    #[test]
    fn conversion_declines_incompatible_block_and_implicit_zero_without_changing_math() {
        let (mut graph, node) = source();
        graph.replace_input(node, 4, None);
        graph
            .node_mut(node)
            .attributes_mut()
            .insert("first_zero".into(), Attribute::Int(7));
        let reason = SelectedExpertBody::from_source(&graph, graph.node(node))
            .err()
            .unwrap();
        assert!(reason.contains("default 8"), "{reason}");
        graph
            .node_mut(node)
            .attributes_mut()
            .insert("first_zero".into(), Attribute::Int(8));
        assert!(SelectedExpertBody::from_source(&graph, graph.node(node)).is_ok());
        graph
            .node_mut(node)
            .attributes_mut()
            .insert("first_block".into(), Attribute::Int(8));
        let reason = SelectedExpertBody::from_source(&graph, graph.node(node))
            .err()
            .unwrap();
        assert!(reason.contains("power-of-two block >=16"), "{reason}");
    }
}
