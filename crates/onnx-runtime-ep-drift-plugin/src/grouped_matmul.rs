//! Routed GPU projections over the original group weight bank.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::atomic::{AtomicUsize, Ordering},
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView,
    packed_routed::{GroupLayout, fail, group_layout, packed_group_layout, validate},
};
use onnx_runtime_ir::{
    DataType, Node, RUNTIME_DOMAIN, Shape,
    dequantize_packed::{Format, Metadata},
    packed_routed::Op,
    quantized_grouped,
};

use super::{
    Backend, DeviceGraph, diagnostic, packed_codecs,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile = unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void;

static PACKED_GROUPED_RUNS: AtomicUsize = AtomicUsize::new(0);

/// Number of successfully executed packed grouped GPU projections.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_drift_packed_grouped_runs() -> usize {
    PACKED_GROUPED_RUNS.load(Ordering::Relaxed)
}

pub(super) fn accepts_packed_rewrite(node: &Node) -> bool {
    matches_packed(node)
        && Metadata::from_node(node)
            .ok()
            .is_some_and(|metadata| packed_metadata_supported(&metadata))
}

fn packed_metadata_supported(metadata: &Metadata) -> bool {
    packed_codecs::supports_format(metadata.format())
        && metadata.dtype() == DataType::Float32
        && metadata.elements() <= MAX_ELEMENTS
        && metadata.packed_bytes() <= MAX_ELEMENTS
        && matches!(metadata.shape(), [groups, n, k] if *groups > 0 && *n > 0 && *k > 0)
}

pub(super) fn matches_packed(node: &Node) -> bool {
    node.domain == RUNTIME_DOMAIN
        && node.op_type == quantized_grouped::PACKED_OP
        && node.version == Some(1)
}

pub(super) fn admit_packed(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let metadata = Metadata::from_node(node).map_err(EpError::KernelFailed)?;
    if !matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || !packed_metadata_supported(&metadata)
        || shapes.len() != 3
        || shapes[0].len() != 2
        || shapes[1].len() != 1
        || shapes[2].len() != 2
        || dtypes.len() != 3
        || dtypes[0] != DataType::Float32
        || dtypes[1] != DataType::Uint8
        || !matches!(dtypes[2], DataType::Int32 | DataType::Int64)
    {
        return Err(EpError::KernelFailed(
            "ML Drift PackedGroupedMatMul requires FLOAT [M,K], a supported packed [groups,N,K] bank, and INT32 or INT64 [M,S] routes".into(),
        ));
    }
    Ok(())
}

pub(super) fn prepare_packed(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let metadata = Metadata::from_node(node).map_err(EpError::KernelFailed)?;
    if !packed_metadata_supported(&metadata) {
        return Err(EpError::KernelFailed(
            "ML Drift PackedGroupedMatMul cannot execute this packed format or geometry; use a supported quantized projection".into(),
        ));
    }
    Ok(Box::new(PackedGroupedMatMul {
        projection: PackedProjection::new(metadata.format(), backend),
        metadata,
    }))
}

pub(super) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "GroupedMatMul"
}

fn operation(node: &Node, opset: u64) -> Result<Op> {
    if opset < 29
        || !matches!(
            node.inputs.as_slice(),
            [Some(_), Some(_), Some(_)] | [Some(_), Some(_), Some(_), _]
        )
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || node.attributes.keys().any(|key| key != "transB")
    {
        return Err(EpError::KernelFailed(
            "ML Drift GroupedMatMul: use opset 29 or later, with X, weights, group_indices, optional bias and one output".into()
        ));
    }
    Op::from_node(node).map_err(EpError::KernelFailed)
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) fn admit(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let op = operation(node, opset)?;
    op.validate_dtypes(dtypes).map_err(EpError::KernelFailed)?;
    if dtypes.first().copied().and_then(storage).is_none() {
        return Err(fail(
            op,
            "bind FP32, FP16 or BF16 inputs for the Drift GPU projection",
        ));
    }
    for (index, (name, rank)) in [("X", 2), ("weights", 3), ("group_indices", 2), ("bias", 2)]
        .into_iter()
        .enumerate()
    {
        if node.inputs.get(index).is_some_and(Option::is_some)
            && shapes.get(index).is_none_or(|shape| shape.len() != rank)
        {
            return Err(fail(op, format_args!("{name} must have rank {rank}")));
        }
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(GroupedMatMul {
        op: operation(node, opset)?,
        backend,
        compiled: Mutex::new(None),
    }))
}

pub(super) const MAX_ELEMENTS: usize = (i32::MAX - 3) as usize;

struct GroupedMatMul {
    op: Op,
    backend: Arc<Backend>,
    compiled: Mutex<Option<([i32; 8], DeviceGraph)>>,
}

fn input_bytes<'a>(op: Op, input: &'a TensorView, name: &str) -> Result<&'a [u8]> {
    if !input.is_contiguous() || !input.device.is_host_accessible() {
        return Err(fail(
            op,
            format_args!("bind {name} as a dense host-accessible tensor"),
        ));
    }
    let count = input.validate()?;
    if count == 0 {
        return Ok(&[]);
    }
    if count > MAX_ELEMENTS || input.byte_size() > isize::MAX as usize {
        return Err(fail(
            op,
            format_args!("{name} exceeds signed GPU indexing limits"),
        ));
    }
    // SAFETY: tensor validation and the dense host layout cover all the borrowed bytes.
    Ok(unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) })
}

fn routes(op: Op, input: &TensorView, layout: GroupLayout) -> Result<Vec<i32>> {
    let bytes = input_bytes(op, input, "group_indices")?;
    let mut routes = Vec::new();
    if layout.lanes != 0 {
        routes.try_reserve_exact(layout.routes).map_err(|error| {
            fail(
                op,
                format_args!("cannot allocate group index buffer: {error}"),
            )
        })?;
    }
    for (index, word) in bytes.chunks_exact(input.dtype.byte_size()).enumerate() {
        let route = match input.dtype {
            DataType::Int32 => i64::from(i32::from_ne_bytes(word.try_into().expect("one INT32"))),
            DataType::Int64 => i64::from_ne_bytes(word.try_into().expect("one INT64")),
            _ => return Err(fail(op, "group_indices must be INT32 or INT64")),
        };
        let valid = usize::try_from(route)
            .ok()
            .filter(|&route| route < layout.groups)
            .ok_or_else(|| {
                fail(
                    op,
                    format_args!(
                        "group_indices[{index}] is {route}; select a group in [0, {})",
                        layout.groups,
                    ),
                )
            })?;
        if layout.lanes != 0 {
            // The descriptor checks that all admissible groups fit i32.
            routes.push(valid as i32);
        }
    }
    Ok(routes)
}

impl GroupedMatMul {
    fn geometry(&self, layout: GroupLayout, storage: i32) -> Result<[i32; 8]> {
        let geometry = [
            layout.k,
            layout.n,
            layout.groups,
            layout.selections,
            layout.routes,
        ];
        if layout.lanes > MAX_ELEMENTS || geometry.iter().any(|&dim| dim > MAX_ELEMENTS) {
            return Err(fail(
                self.op,
                "projection dimensions exceed signed GPU indexing limits",
            ));
        }
        Ok([
            layout.k as i32,
            layout.n as i32,
            layout.groups as i32,
            layout.selections as i32,
            layout.routes as i32,
            i32::from(layout.transposed),
            i32::from(layout.bias),
            storage,
        ])
    }
}

impl Kernel for GroupedMatMul {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        validate(self.op, inputs, outputs)?;
        let [output] = outputs else {
            return Err(fail(self.op, "bind one output"));
        };
        let layout = group_layout(self.op, inputs, output)?;
        if layout.lanes == 0 {
            // Even an empty projection can have nonempty routing indices.
            routes(self.op, &inputs[2], layout)?;
            return Ok(());
        }
        let storage = storage(inputs[0].dtype)
            .ok_or_else(|| fail(self.op, "use FP32, FP16 or BF16 for Drift GPU execution"))?;
        let descriptor = self.geometry(layout, storage)?;
        let routes = routes(self.op, &inputs[2], layout)?;
        if !output.is_contiguous() || !output.device.is_host_accessible() {
            return Err(fail(self.op, "bind a dense host-accessible output"));
        }
        output.validate()?;
        let mut sources = Vec::with_capacity(3);
        if layout.k != 0 {
            sources.push(WordInput::new(input_bytes(self.op, &inputs[0], "X")?));
            sources.push(WordInput::new(input_bytes(self.op, &inputs[1], "weights")?));
        }
        if layout.bias {
            sources.push(WordInput::new(input_bytes(self.op, &inputs[3], "bias")?));
        }

        let pointers: Vec<_> = std::iter::once(routes.as_ptr().cast())
            .chain(sources.iter().map(|input| input.as_ptr().cast()))
            .collect();
        let mut error = [0; 1024];
        let mut cache = self.compiled.lock().map_err(|_| {
            fail(
                self.op,
                "compiled GPU graph lock is poisoned; recreate the Session",
            )
        })?;
        let graph = match cache.as_ref() {
            Some((key, graph)) if *key == descriptor => graph,
            _ => {
                // SAFETY: descriptor and diagnostics remain valid through native compilation.
                let handle = unsafe {
                    (self.backend.compile_grouped_matmul)(
                        descriptor.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        descriptor,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile GroupedMatMul", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: source buffers span the compiled ports and output is exclusively writable.
        unsafe {
            with_word_output(
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |destination| {
                    let status = (graph.backend.run)(
                        graph.handle.as_ptr(),
                        pointers.as_ptr(),
                        [destination.cast()].as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    );
                    if status != 0 {
                        return Err(diagnostic("execute GroupedMatMul", &error));
                    }
                    Ok(())
                },
            )
        }
    }
}

struct PackedGroupedMatMul {
    metadata: Metadata,
    projection: PackedProjection,
}

pub(super) struct PackedProjection {
    format: Format,
    backend: Arc<Backend>,
    compiled: Mutex<Option<([i32; 8], DeviceGraph)>>,
}

impl PackedProjection {
    pub(super) fn new(format: Format, backend: Arc<Backend>) -> Self {
        Self {
            format,
            backend,
            compiled: Mutex::new(None),
        }
    }

    pub(super) fn run(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        output: &mut TensorMut,
        layout: GroupLayout,
        routes: &[i32],
    ) -> Result<()> {
        let op = Op::GroupedMatMul { transposed: true };
        if !output.is_contiguous() || !output.device.is_host_accessible() {
            return Err(fail(op, "bind a dense host-accessible output"));
        }
        let dimensions = [
            layout.k,
            layout.n,
            layout.groups,
            layout.selections,
            layout.routes,
            layout.lanes,
        ];
        if dimensions.iter().any(|&value| value > MAX_ELEMENTS)
            || (layout.routes / layout.selections)
                .checked_mul(layout.k)
                .is_none_or(|value| value > MAX_ELEMENTS)
        {
            return Err(fail(
                op,
                "packed projection exceeds signed GPU indexing limits",
            ));
        }
        let (block, bytes) = self.format.block();
        let descriptor = [
            layout.k as i32,
            layout.n as i32,
            layout.groups as i32,
            layout.selections as i32,
            layout.routes as i32,
            self.format as i32,
            block as i32,
            bytes as i32,
        ];
        let activation = WordInput::new(input_bytes(op, activation, "X")?);
        let packed = input_bytes(op, packed, "packed weights")?;
        if packed.len() > 64 * 1024
            && (!packed.len().is_multiple_of(4) || !packed.as_ptr().cast::<u32>().is_aligned())
        {
            return Err(fail(
                op,
                "packed weight bank cannot be word-bound without a full host copy; use a 4-byte-aligned, word-sized tensor",
            ));
        }
        let weights = WordInput::new(packed);
        let pointers = [
            routes.as_ptr().cast(),
            activation.as_ptr().cast(),
            weights.as_ptr().cast(),
        ];
        let mut error = [0; 1024];
        let mut cache = self.compiled.lock().map_err(|_| {
            fail(
                op,
                "compiled GPU graph lock is poisoned; recreate the Session",
            )
        })?;
        let graph = match cache.as_ref() {
            Some((key, graph)) if *key == descriptor => graph,
            _ => {
                // SAFETY: the geometry and diagnostics outlive compilation.
                let handle = unsafe {
                    (self.backend.compile_packed_grouped_matmul)(
                        descriptor.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        descriptor,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile PackedGroupedMatMul", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: all source buffers and the exclusive output span the compiled ports.
        unsafe {
            with_word_output(
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |destination| {
                    let status = (graph.backend.run)(
                        graph.handle.as_ptr(),
                        pointers.as_ptr(),
                        [destination.cast()].as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    );
                    if status != 0 {
                        return Err(diagnostic("execute PackedGroupedMatMul", &error));
                    }
                    Ok(())
                },
            )?;
        }
        PACKED_GROUPED_RUNS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl Kernel for PackedGroupedMatMul {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let layout = packed_group_layout(&self.metadata, inputs, outputs)?;
        let op = Op::GroupedMatMul { transposed: true };
        let routes = routes(op, &inputs[2], layout)?;
        if layout.lanes == 0 {
            return Ok(());
        }
        let [output] = outputs else {
            unreachable!("packed_group_layout validates the output count")
        };
        self.projection
            .run(&inputs[0], &inputs[1], output, layout, &routes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{
        Attribute, Dim, Graph, NodeId,
        dequantize_packed::Format,
        graph_rewrite::{OptimizationPass, PassContext},
    };
    use onnx_runtime_optimizer::quantized_grouped::QuantizedGroupedFusion;

    fn projection(expose_decoded: bool, extra_consumer: bool, format: &str) -> Graph {
        let shape = |dims: &[usize]| dims.iter().copied().map(Dim::Static).collect();
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 29);
        let (block, bytes) = Format::parse(format).unwrap().block();
        let x = graph.create_named_value("x", DataType::Float32, shape(&[1, 256]));
        let packed =
            graph.create_named_value("packed", DataType::Uint8, shape(&[2 * 256 / block * bytes]));
        let indices = graph.create_named_value("indices", DataType::Int32, shape(&[1, 2]));
        let decoded = graph.create_named_value("decoded", DataType::Float32, shape(&[2, 1, 256]));
        let output = graph.create_named_value("output", DataType::Float32, shape(&[1, 2, 1]));
        for value in [x, packed, indices] {
            graph.add_input(value);
        }
        graph.add_output(output);
        if expose_decoded {
            graph.add_output(decoded);
        }
        if extra_consumer {
            let other = graph.create_value(DataType::Float32, shape(&[2, 1, 256]));
            graph.add_output(other);
            graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(decoded)],
                vec![other],
            ));
        }
        let mut decode = Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(packed)],
            vec![decoded],
        );
        decode.attributes.insert(
            "format".into(),
            Attribute::String(format.as_bytes().to_vec()),
        );
        decode
            .attributes
            .insert("shape".into(), Attribute::Ints(vec![2, 1, 256]));
        graph.insert_node(decode);
        let mut grouped = Node::new(
            NodeId(0),
            "GroupedMatMul",
            vec![Some(x), Some(decoded), Some(indices)],
            vec![output],
        );
        grouped
            .attributes
            .insert("transB".into(), Attribute::Int(1));
        graph.insert_node(grouped);
        graph
    }

    #[test]
    fn packed_fusion_removes_only_a_private_supported_bank() {
        let mut graph = projection(false, false, "gguf:q2_k");
        let boundary = (graph.inputs.clone(), graph.outputs.clone());
        QuantizedGroupedFusion::selecting(accepts_packed_rewrite)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!((graph.inputs.clone(), graph.outputs.clone()), boundary);
        assert_eq!(graph.nodes.len(), 1);
        assert!(matches_packed(graph.nodes.values().next().unwrap()));
        graph.validate().unwrap();

        for (exposed, extra, format) in [
            (true, false, "gguf:q2_k"),
            (false, true, "gguf:q2_k"),
            (false, false, "gguf:q8_k"),
        ] {
            let mut graph = projection(exposed, extra, format);
            if format == "gguf:q8_k" {
                let grouped = graph
                    .nodes
                    .values()
                    .find(|node| node.op_type == "GroupedMatMul")
                    .unwrap();
                assert!(quantized_grouped::recognize_packed(&graph, grouped).is_ok());
            }
            QuantizedGroupedFusion::selecting(accepts_packed_rewrite)
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert!(
                graph
                    .nodes
                    .values()
                    .any(|node| node.op_type == "DequantizePacked")
            );
            assert!(!graph.nodes.values().any(matches_packed));
        }

        for op in ["DequantizePacked", "GroupedMatMul"] {
            let mut graph = projection(false, false, "gguf:q2_k");
            let id = graph
                .nodes
                .iter()
                .find_map(|(id, node)| (node.op_type == op).then_some(id))
                .unwrap();
            graph.node_mut(id).set_runtime_artifact(Arc::new(()));
            QuantizedGroupedFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert!(!graph.nodes.values().any(matches_packed));
        }
    }
}
