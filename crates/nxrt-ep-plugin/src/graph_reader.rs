//! `OutboundGraphReader` — reads ORT's `OrtGraph*` through the ORT C API.
//!
//! This is the inverse of `abi/host.rs` which projects our IR as a fake
//! `OrtGraph*`. Here we read a REAL `OrtGraph*` from upstream ORT and build
//! a nxrt `Graph` for capability discovery.

use std::collections::{HashMap, HashSet};
use std::ffi::CStr;
use std::ptr;
use std::sync::Arc;

use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, Shape, ValueId};
use nxrt_ort_sys as ort;

pub(crate) struct BorrowedWeight<'a> {
    pub id: ValueId,
    pub dtype: DataType,
    pub dims: Vec<usize>,
    pub bytes: &'a [u8],
}

// A cold-path optimization budget, not a restriction on executable tensors.
const MAX_METADATA_BYTES: usize = 512;
const MAX_METADATA_RANK: usize = 64;
#[derive(Debug, PartialEq, Eq)]
struct MetadataLayout {
    dtype: DataType,
    dims: Vec<usize>,
    bytes: usize,
}
fn metadata_element_type(dtype: ort::ONNXTensorElementDataType) -> Option<DataType> {
    DataType::from_onnx(dtype as _).filter(|dtype| dtype.bit_size() != 0)
}

fn metadata_layout(dtype: ort::ONNXTensorElementDataType, dims: &[i64]) -> Option<MetadataLayout> {
    let dtype = metadata_element_type(dtype)?;
    let dims = dims
        .iter()
        .map(|&dim| usize::try_from(dim).ok())
        .collect::<Option<Vec<_>>>()?;
    bounded_metadata_layout(dtype, dims)
}

fn bounded_metadata_layout(dtype: DataType, dims: Vec<usize>) -> Option<MetadataLayout> {
    if dims.len() > MAX_METADATA_RANK || dtype.bit_size() == 0 {
        return None;
    }
    // Every fixed-width scalar is bounded control/attribute data. Non-scalar
    // metadata retains the existing shape/numeric vector contract; do not copy
    // small packed banks or boolean masks merely because their byte count fits.
    if !dims.is_empty() && !matches!(dtype, DataType::Int64 | DataType::Float32) {
        return None;
    }
    let bytes = nxrt_ir::checked_expected_bytes(dtype, &dims)?;
    (bytes <= MAX_METADATA_BYTES).then_some(MetadataLayout { dtype, dims, bytes })
}

fn metadata_to_little_endian(dtype: DataType, bytes: &mut [u8], native_big_endian: bool) {
    if !native_big_endian {
        return;
    }
    // Complex storage has separate real/imaginary components. Packed and
    // one-byte scalars already have their canonical bit ordering within a byte.
    let component_bytes = match dtype {
        DataType::Complex64 => 4,
        DataType::Complex128 => 8,
        _ => dtype.byte_size().max(1),
    };
    for component in bytes.chunks_exact_mut(component_bytes) {
        component.reverse();
    }
}

fn trace_metadata_failure(kind: &str, reason: &str) {
    if let Some(trace) = nxrt_tracer::global_context().filter(|trace| trace.is_enabled()) {
        let mut span = trace.span("plugin.initializer_metadata", "optimize");
        span.set_args(
            nxrt_tracer::Args::new()
                .with("kind", kind.to_string())
                .with("reason", reason.to_string())
                .with("available", false),
        );
    }
}

// ORTCHAR_T follows native filesystem encoding; never reinterpret Windows
// UTF-16 as UTF-8 or replace non-UTF-8 Unix path bytes.
#[cfg(not(windows))]
unsafe fn read_ort_path(path: *const std::os::raw::c_char) -> Result<std::path::PathBuf, String> {
    use std::os::unix::ffi::OsStrExt;
    if path.is_null() {
        return Err(
            "ORT returned a null filesystem path; expose the model/initializer file location"
                .into(),
        );
    }
    Ok(std::ffi::OsStr::from_bytes(unsafe { CStr::from_ptr(path) }.to_bytes()).into())
}
#[cfg(windows)]
unsafe fn read_ort_path(path: *const u16) -> Result<std::path::PathBuf, String> {
    use std::os::windows::ffi::OsStringExt;
    if path.is_null() {
        return Err(
            "ORT returned a null filesystem path; expose the model/initializer file location"
                .into(),
        );
    }
    let mut len = 0;
    while unsafe { *path.add(len) } != 0 {
        len += 1;
    }
    Ok(std::ffi::OsString::from_wide(unsafe { std::slice::from_raw_parts(path, len) }).into())
}

/// A reader that extracts nxrt IR from an ORT `OrtGraph*`.
pub struct OutboundGraphReader {
    graph: Graph,
    /// Maps ORT node index (position in the `Graph_GetNodes` array) → our NodeId.
    ort_index_to_node_id: Vec<NodeId>,
    /// The original ORT node pointers, kept for passing back to
    /// `EpGraphSupportInfo_AddNodesToFuse`.
    ort_node_ptrs: Vec<*const ort::OrtNode>,
    /// Bounded host-readable numeric metadata, proven immutable by ORT.
    /// Expert banks and overridable defaults are never copied into this map.
    initializer_metadata: HashMap<String, Arc<nxrt_ir::TensorData>>,
    /// Names of every **constant** initializer in this graph, whatever its
    /// dtype.
    ///
    /// ORT hands a fused node's subgraph over with its initializers listed as
    /// *graph inputs* of that subgraph, so `is_graph_input` cannot distinguish
    /// a weight from an activation at Compile time. This set can.
    ///
    /// `Graph_GetInitializers` alone is not enough: its own documentation says
    /// it "includes constant and non-constant initializers", and from ONNX IR
    /// version 4 an initializer that is also declared as a graph input is only
    /// a *default* — the caller may replace it at every `Run`. Caching a
    /// prepack of one of those would return the default value's answer forever.
    /// Membership here therefore also requires
    /// `ValueInfo_IsConstantInitializer`.
    constant_initializer_names: HashSet<String>,
    /// ORT-declared types for absent slots, which have no SSA value in the IR.
    absent_output_dtypes: HashMap<(NodeId, usize), DataType>,
}

// OutboundGraphReader intentionally does NOT implement Send or Sync.
// The raw OrtNode pointers it holds are only valid within the ORT callback
// frame in which the reader was constructed. Granting Send/Sync would allow
// the reader (and its dangling pointers) to escape to other threads.
// Use it stack-locally inside a single GetCapability/Compile callback only.

impl OutboundGraphReader {
    /// Read an `OrtGraph*` and produce an IR `Graph`.
    ///
    /// # Safety
    ///
    /// `graph_ptr` must be a valid `OrtGraph*` from ORT, and the host ORT API
    /// must have been initialized via [`crate::status::set_host_api`].
    pub unsafe fn from_ort_graph(graph_ptr: *const ort::OrtGraph) -> Result<Self, String> {
        unsafe { Self::from_ort_graph_at_depth(graph_ptr, 0, true) }
    }

    /// Read initializer declarations and provenance without requesting their values.
    ///
    /// # Safety
    /// The same graph lifetime and host API requirements as `from_ort_graph` apply.
    pub(crate) unsafe fn from_ort_graph_without_initializer_payloads(
        graph_ptr: *const ort::OrtGraph,
    ) -> Result<Self, String> {
        unsafe { Self::from_ort_graph_at_depth(graph_ptr, 0, false) }
    }

    unsafe fn from_ort_graph_at_depth(
        graph_ptr: *const ort::OrtGraph,
        depth: usize,
        read_initializer_payloads: bool,
    ) -> Result<Self, String> {
        if graph_ptr.is_null() {
            return Err("cannot read ORT graph: graph pointer is null; pass a live graph".into());
        }
        if depth > nxrt_ep_api::abi::MAX_GRAPH_NESTING {
            return Err(format!(
                "ORT graph nesting depth {depth} exceeds supported import limit {}; reduce nested graph depth",
                nxrt_ep_api::abi::MAX_GRAPH_NESTING
            ));
        }
        let api = crate::status::host_api();
        if api.is_null() {
            return Err("host ORT API not initialized".into());
        }

        // This is separate from ONNX node attributes. Ordinary ORT hosts do
        // not negotiate this optional nxrt interface.
        let verified_function = unsafe { nxrt_ep_api::abi::model_function::discover(&*api) };
        let mut ir_graph = Graph::new();
        let mut ir_version = 0;
        Self::check(unsafe {
            ((*api)
                .Graph_GetOnnxIRVersion
                .ok_or("Graph_GetOnnxIRVersion is null")?)(graph_ptr, &mut ir_version)
        })?;
        if ir_version > 0 {
            ir_graph.ir_version = Some(ir_version);
        }
        let mut num_opsets = 0;
        Self::check(unsafe {
            ((*api)
                .Graph_GetNumOperatorSets
                .ok_or("Graph_GetNumOperatorSets is null")?)(graph_ptr, &mut num_opsets)
        })?;
        let mut domains = vec![ptr::null(); num_opsets];
        let mut versions = vec![0; num_opsets];
        Self::check(unsafe {
            ((*api)
                .Graph_GetOperatorSets
                .ok_or("Graph_GetOperatorSets is null")?)(
                graph_ptr,
                domains.as_mut_ptr(),
                versions.as_mut_ptr(),
                num_opsets,
            )
        })?;
        for (domain, version) in domains.into_iter().zip(versions) {
            if domain.is_null() || version <= 0 {
                return Err(format!(
                    "graph returned a null opset domain or invalid version {version}; provide valid model operator-set metadata"
                ));
            }
            let domain = unsafe { CStr::from_ptr(domain) }
                .to_str()
                .map_err(|error| format!("opset domain is not UTF-8: {error}"))?
                .to_owned();
            if ir_graph
                .set_opset_import(domain.clone(), version as u64)
                .is_some()
            {
                return Err(format!(
                    "graph repeats opset domain '{domain}'; provide one import per domain"
                ));
            }
        }
        let mut ort_index_to_node_id = Vec::new();

        // Get nodes.
        let num_nodes = unsafe { Self::graph_num_nodes(api, graph_ptr)? };

        let mut ort_nodes: Vec<*const ort::OrtNode> = vec![ptr::null(); num_nodes];
        if num_nodes > 0 {
            unsafe { Self::graph_get_nodes(api, graph_ptr, ort_nodes.as_mut_ptr(), num_nodes)? };
        }

        // Get graph inputs (value infos).
        let num_inputs = unsafe { Self::graph_num_inputs(api, graph_ptr)? };
        let mut input_infos: Vec<*const ort::OrtValueInfo> = vec![ptr::null(); num_inputs];
        if num_inputs > 0 {
            unsafe {
                Self::graph_get_inputs(api, graph_ptr, input_infos.as_mut_ptr(), num_inputs)?
            };
        }

        // Get graph outputs.
        let num_outputs = unsafe { Self::graph_num_outputs(api, graph_ptr)? };
        let mut output_infos: Vec<*const ort::OrtValueInfo> = vec![ptr::null(); num_outputs];
        if num_outputs > 0 {
            unsafe {
                Self::graph_get_outputs(api, graph_ptr, output_infos.as_mut_ptr(), num_outputs)?
            };
        }

        // Build a name→ValueId map for wiring edges.
        let mut value_map: HashMap<String, ValueId> = HashMap::new();

        // Create graph input values.
        for info in &input_infos {
            if info.is_null() {
                continue;
            }
            let (name, dtype, shape) = unsafe { Self::read_value_info(api, *info, &mut ir_graph)? };
            let vid = Self::create_value(&mut ir_graph, &name, dtype, shape);
            ir_graph.add_input(vid);
            value_map.insert(name, vid);
        }

        // First pass: create output values for all nodes.
        let mut node_output_names: Vec<Vec<(String, DataType)>> = Vec::with_capacity(num_nodes);
        let mut node_input_names: Vec<Vec<String>> = Vec::with_capacity(num_nodes);

        for ort_node in &ort_nodes {
            if ort_node.is_null() {
                node_output_names.push(Vec::new());
                node_input_names.push(Vec::new());
                continue;
            }

            // Read node outputs.
            let n_out = unsafe { Self::node_num_outputs(api, *ort_node)? };
            let mut out_infos: Vec<*const ort::OrtValueInfo> = vec![ptr::null(); n_out];
            if n_out > 0 {
                unsafe {
                    Self::node_get_outputs(api, *ort_node, out_infos.as_mut_ptr(), n_out)?;
                }
            }

            let mut out_names = Vec::with_capacity(n_out);
            for info in &out_infos {
                if info.is_null() {
                    out_names.push((String::new(), DataType::Undefined));
                    continue;
                }
                let (name, dtype, shape) =
                    unsafe { Self::read_value_info(api, *info, &mut ir_graph)? };
                if !name.is_empty() && !value_map.contains_key(&name) {
                    let vid = Self::create_value(&mut ir_graph, &name, dtype, shape);
                    value_map.insert(name.clone(), vid);
                }
                out_names.push((name, dtype));
            }
            node_output_names.push(out_names);

            // Read node inputs.
            let n_in = unsafe { Self::node_num_inputs(api, *ort_node)? };
            let mut in_infos: Vec<*const ort::OrtValueInfo> = vec![ptr::null(); n_in];
            if n_in > 0 {
                unsafe {
                    Self::node_get_inputs(api, *ort_node, in_infos.as_mut_ptr(), n_in)?;
                }
            }

            let mut in_names = Vec::with_capacity(n_in);
            for info in &in_infos {
                if info.is_null() {
                    in_names.push(String::new());
                    continue;
                }
                let (name, dtype, shape) =
                    unsafe { Self::read_value_info(api, *info, &mut ir_graph)? };
                if !name.is_empty() && !value_map.contains_key(&name) {
                    let vid = Self::create_value(&mut ir_graph, &name, dtype, shape);
                    value_map.insert(name.clone(), vid);
                }
                in_names.push(name);
            }
            let get_implicit_count = unsafe { (*api).Node_GetNumImplicitInputs }
                .ok_or("OrtApi.Node_GetNumImplicitInputs is null; lexical dependencies are required for whole-graph claims")?;
            let mut implicit_count = 0;
            Self::check(unsafe { get_implicit_count(*ort_node, &mut implicit_count) })?;
            if implicit_count > 0 {
                let get_implicit = unsafe { (*api).Node_GetImplicitInputs }.ok_or(
                    "OrtApi.Node_GetImplicitInputs is null; cannot import lexical captures",
                )?;
                let mut implicit = vec![ptr::null(); implicit_count];
                Self::check(unsafe {
                    get_implicit(*ort_node, implicit.as_mut_ptr(), implicit_count)
                })?;
                for info in implicit {
                    if info.is_null() {
                        return Err(
                            "ORT implicit input pointer is null; return live capture descriptors"
                                .into(),
                        );
                    }
                    let (name, dtype, shape) =
                        unsafe { Self::read_value_info(api, info, &mut ir_graph)? };
                    if !name.is_empty() {
                        value_map.entry(name.clone()).or_insert_with(|| {
                            Self::create_value(&mut ir_graph, &name, dtype, shape)
                        });
                    }
                }
            }
            node_input_names.push(in_names);
        }

        let constant_initializer_names =
            unsafe { Self::read_constant_initializer_names(api, graph_ptr) }
                .inspect_err(|reason| trace_metadata_failure("constant provenance", reason))
                .unwrap_or_default();
        let initializer_metadata = if read_initializer_payloads {
            unsafe {
                Self::read_initializer_metadata(api, graph_ptr, &constant_initializer_names, |_| {
                    true
                })
            }
            .inspect_err(|reason| trace_metadata_failure("numeric payload", reason))
            .unwrap_or_default()
        } else {
            HashMap::new()
        };

        let mut absent_output_dtypes = HashMap::new();

        // Second pass: create nodes with proper edges and attributes.
        for (i, ort_node) in ort_nodes.iter().enumerate() {
            if ort_node.is_null() {
                continue;
            }

            let op_type = unsafe { Self::node_op_type(api, *ort_node)? };
            let domain = unsafe { Self::node_domain(api, *ort_node)? };
            let since_version = unsafe { Self::node_since_version(api, *ort_node)? };
            let name = unsafe { Self::node_name(api, *ort_node).unwrap_or_default() };

            let inputs: Vec<Option<ValueId>> = node_input_names[i]
                .iter()
                .map(|n| {
                    if n.is_empty() {
                        None
                    } else {
                        value_map.get(n).copied()
                    }
                })
                .collect();

            let outputs: Vec<Option<ValueId>> = node_output_names[i]
                .iter()
                .map(|(n, _)| {
                    if n.is_empty() {
                        None
                    } else {
                        Some(*value_map.get(n).unwrap_or_else(|| {
                            panic!("BUG: output name {n:?} not found in value_map")
                        }))
                    }
                })
                .collect();

            let mut node = Node::new_with_output_slots(NodeId(0), &op_type, inputs, outputs);
            node.name = name;
            node.set_domain(domain.clone());
            if let Some((verified_function, overload)) = verified_function {
                // SAFETY: the node was returned by this same live host graph.
                let tag = unsafe { verified_function(*ort_node) };
                node.set_verified_function_specialization(std::num::NonZeroU8::new(tag));
                if tag != 0
                    && let Some(overload) = overload
                {
                    // SAFETY: the callback borrows a NUL-terminated string from this live node.
                    let value = unsafe { overload(*ort_node) };
                    if !value.is_null() {
                        node.overload = unsafe { std::ffi::CStr::from_ptr(value) }
                            .to_str()
                            .map_err(|_| "verified function overload is not UTF-8")?
                            .into();
                    }
                }
            }
            if since_version > 0 {
                node.version = Some(since_version as i64);
            }

            // Read node attributes from ORT and populate IR node.
            node.attributes = unsafe { Self::read_node_attributes(api, *ort_node) }
                .map_err(|reason| format!("node #{i} ('{op_type}') attributes: {reason}"))?;

            let nid = ir_graph.insert_node(node);
            // Keep GRAPH attributes and their executable bodies in the same
            // owning scope. The provider receives this complete recursive graph.
            let get_count = unsafe { (*api).Node_GetNumSubgraphs }.ok_or(
                "OrtApi.Node_GetNumSubgraphs is null; a complete graph is required for EP claim",
            )?;
            let mut body_count = 0;
            Self::check(unsafe { get_count(*ort_node, &mut body_count) })?;
            if body_count > 0 {
                let get_bodies = unsafe { (*api).Node_GetSubgraphs }.ok_or(
                    "OrtApi.Node_GetSubgraphs is null; control-flow bodies cannot be imported",
                )?;
                let mut bodies = vec![ptr::null(); body_count];
                let mut names = vec![ptr::null(); body_count];
                Self::check(unsafe {
                    get_bodies(
                        *ort_node,
                        bodies.as_mut_ptr(),
                        body_count,
                        names.as_mut_ptr(),
                    )
                })?;
                let mut seen = HashSet::new();
                for (body, name) in bodies.into_iter().zip(names) {
                    if name.is_null() {
                        return Err(format!(
                            "node #{i} ('{op_type}') returned a subgraph without an attribute name; supply named graph attributes"
                        ));
                    }
                    let name = unsafe { CStr::from_ptr(name) }
                        .to_str()
                        .map_err(|err| {
                            format!("node #{i} graph attribute name is not UTF-8: {err}")
                        })?
                        .to_owned();
                    if !seen.insert(name.clone()) {
                        return Err(format!(
                            "node #{i} graph attribute '{name}' is repeated; the ORT graph-name API cannot distinguish GRAPH-list elements losslessly; use native graph compilation"
                        ));
                    }
                    let body_reader = unsafe {
                        Self::from_ort_graph_at_depth(body, depth + 1, read_initializer_payloads)
                    }
                    .map_err(|reason| {
                        format!("node #{i} ('{op_type}') subgraph '{name}': {reason}")
                    })?;
                    // Graph-backed EP matching receives complete owned bodies,
                    // including bounded constant facts from each lexical scope.
                    let body = body_reader.into_owned_body();
                    ir_graph
                        .node_mut(nid)
                        .attributes_mut()
                        .insert(name.clone(), Attribute::Graph(Box::new(body.clone())));
                    ir_graph.set_subgraph(nid, name, body);
                }
            }
            for (slot, (name, dtype)) in node_output_names[i].iter().enumerate() {
                if name.is_empty() {
                    absent_output_dtypes.insert((nid, slot), *dtype);
                }
            }
            ort_index_to_node_id.push(nid);
        }

        // Set graph outputs.
        for info in &output_infos {
            if info.is_null() {
                continue;
            }
            let (name, dtype, shape) = unsafe { Self::read_value_info(api, *info, &mut ir_graph)? };
            let vid = *value_map
                .entry(name.clone())
                .or_insert_with(|| Self::create_value(&mut ir_graph, &name, dtype, shape));
            ir_graph.add_output(vid);
        }

        // Initializer identity is scope-local even when ORT queries this body
        // as an independent callback root. This never rewrites boundary edges.
        unsafe {
            Self::read_initializer_refs(
                api,
                graph_ptr,
                &mut ir_graph,
                &value_map,
                &constant_initializer_names,
            )
        }?;

        // ORT queries nested scopes independently as well as their owners.
        // Close only the callback root over ancestor captures; recursively
        // imported bodies retain their true ONNX formal arity and lexical links.
        if depth == 0 {
            let get_parent = unsafe { (*api).Graph_GetParentNode }
                .ok_or("OrtApi.Graph_GetParentNode is null; cannot resolve callback graph scope")?;
            let mut parent = ptr::null();
            Self::check(unsafe { get_parent(graph_ptr, &mut parent) })?;
            if !parent.is_null() {
                let mut required = ir_graph.required_outer_names();
                let mut count = 0;
                Self::check(unsafe {
                    ((*api)
                        .Node_GetNumImplicitInputs
                        .ok_or("Node_GetNumImplicitInputs is null")?)(
                        parent, &mut count
                    )
                })?;
                let mut infos = vec![ptr::null(); count];
                Self::check(unsafe {
                    ((*api)
                        .Node_GetImplicitInputs
                        .ok_or("Node_GetImplicitInputs is null")?)(
                        parent,
                        infos.as_mut_ptr(),
                        count,
                    )
                })?;
                for info in infos {
                    if info.is_null() {
                        return Err("enclosing node returned null implicit-input metadata; provide every lexical capture".into());
                    }
                    let (name, dtype, shape) =
                        unsafe { Self::read_value_info(api, info, &mut ir_graph) }?;
                    if required.remove(&name) {
                        let capture = *value_map.entry(name.clone()).or_insert_with(|| {
                            Self::create_value(&mut ir_graph, &name, dtype, shape)
                        });
                        ir_graph.add_input(capture);
                    }
                }
                if !required.is_empty() {
                    let mut names = required.into_iter().collect::<Vec<_>>();
                    names.sort();
                    return Err(format!(
                        "callback subgraph has unresolved ancestor captures {names:?}; expose them through the enclosing node's implicit inputs"
                    ));
                }
            }
        }

        // Root and nested capability queries receive identical owned constant
        // facts. Keeping root metadata only in a side map hides readable scalar
        // conditions from graph compilers and makes ordinary loops unclaimable.
        if let std::borrow::Cow::Owned(bound) =
            crate::initializer_metadata::seed_metadata(&ir_graph, &initializer_metadata)
        {
            ir_graph = bound;
        }

        Ok(Self {
            graph: ir_graph,
            ort_index_to_node_id,
            ort_node_ptrs: ort_nodes,
            initializer_metadata,
            constant_initializer_names,
            absent_output_dtypes,
        })
    }

    fn create_value(
        graph: &mut Graph,
        name: &str,
        dtype: DataType,
        shape: Option<Shape>,
    ) -> ValueId {
        let known = shape.is_some();
        let value = graph.create_named_value(name, dtype, shape.unwrap_or_default());
        if !known {
            graph.mark_value_shape_unknown(value);
        }
        value
    }

    fn into_owned_body(self) -> Graph {
        if let std::borrow::Cow::Owned(bound) =
            crate::initializer_metadata::seed_metadata(&self.graph, &self.initializer_metadata)
        {
            return bound;
        }
        self.graph
    }

    /// Get the IR graph for capability discovery.
    pub fn to_ir_graph(&self) -> &Graph {
        &self.graph
    }

    /// Validate the flat partition from declarations alone.
    pub(crate) fn ownable_partition_initializers(&self) -> Option<Vec<ValueId>> {
        let graph = &self.graph;
        if graph.nodes().is_empty() || !graph.subgraphs().is_empty() {
            return None;
        }
        if !graph.outputs().iter().all(|id| {
            graph
                .value(*id)
                .producer()
                .is_some_and(|id| graph.nodes().get(id).is_some())
        }) {
            return None;
        }
        let mut constants = Vec::new();
        let mut seen = HashSet::new();
        for id in graph.nodes().values().flat_map(|node| node.input_values()) {
            let value = graph.value(id);
            if value
                .name
                .as_ref()
                .is_some_and(|name| self.constant_initializer_names.contains(name))
            {
                self.ownable_initializer(id)?;
                if seen.insert(id) {
                    constants.push(id);
                }
            } else if !graph.inputs().contains(&id)
                && !value
                    .producer()
                    .is_some_and(|id| graph.nodes().get(id).is_some())
            {
                return None;
            }
        }
        (!constants.is_empty()).then_some(constants)
    }

    /// Validate only the declarations of the initializers this claim reads.
    /// Compile rechecks the projected graph before borrowing any payload.
    pub(crate) fn staged_claim_initializer_ownership(
        &self,
        claim: &nxrt_ep_api::abi::SubgraphClaim,
    ) -> Option<bool> {
        if self
            .graph
            .subgraphs()
            .keys()
            .any(|(node, _)| claim.node_ids.contains(node))
        {
            return None;
        }
        let mut owns = false;
        for id in claim
            .node_ids
            .iter()
            .flat_map(|&node| self.graph.node(node).input_values())
        {
            if self
                .graph
                .value(id)
                .name
                .as_ref()
                .is_some_and(|name| self.constant_initializer_names.contains(name))
            {
                self.ownable_initializer(id)?;
                owns = true;
            }
        }
        Some(owns)
    }

    fn ownable_initializer(&self, id: ValueId) -> Option<()> {
        if self.graph.inputs().contains(&id) || !self.graph.initializers().contains_key(&id) {
            return None;
        }
        let value = self.graph.value(id);
        let dims = nxrt_ir::as_static_shape(value.tensor_shape()?)?;
        (Self::weight_layout(value.dtype(), dims)?.bytes != 0).then_some(())
    }

    fn weight_layout(dtype: DataType, dims: Vec<usize>) -> Option<MetadataLayout> {
        let bytes = nxrt_ir::checked_expected_bytes(dtype, &dims)?;
        (dtype.bit_size() != 0 && dims.len() <= MAX_METADATA_RANK && bytes <= isize::MAX as usize)
            .then_some(MetadataLayout { dtype, dims, bytes })
    }

    /// SAFETY: `graph` is the live Compile callback graph used to construct `self`.
    pub(crate) unsafe fn with_weight_bytes(
        &self,
        graph: *const ort::OrtGraph,
        ids: &[ValueId],
        upload: impl FnOnce(Vec<BorrowedWeight<'_>>) -> Result<(), String>,
    ) -> Result<(), String> {
        unsafe { self.with_weight_bytes_from_api(crate::status::host_api(), graph, ids, upload) }
    }

    unsafe fn with_weight_bytes_from_api(
        &self,
        api: *const ort::OrtApi,
        graph: *const ort::OrtGraph,
        ids: &[ValueId],
        upload: impl FnOnce(Vec<BorrowedWeight<'_>>) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut pending = ids
            .iter()
            .map(|&id| {
                let name = self
                    .graph
                    .value(id)
                    .name
                    .as_deref()
                    .ok_or("unnamed initializer")?;
                Ok((name, id))
            })
            .collect::<Result<HashMap<_, _>, String>>()?;
        let mut weights = Vec::with_capacity(ids.len());
        for info in unsafe { Self::initializer_infos(api, graph) }? {
            let mut name = ptr::null();
            Self::check(unsafe {
                ((*api).GetValueInfoName.ok_or("GetValueInfoName is null")?)(info, &mut name)
            })?;
            if name.is_null() {
                continue;
            }
            let name = unsafe { CStr::from_ptr(name) }.to_string_lossy();
            let Some(id) = pending.remove(name.as_ref()) else {
                continue;
            };
            let value = self.graph.value(id);
            let layout = value
                .tensor_shape()
                .and_then(|shape| nxrt_ir::as_static_shape(shape))
                .and_then(|dims| Self::weight_layout(value.dtype(), dims))
                .ok_or_else(|| {
                    format!("initializer '{name}' has an invalid device weight layout")
                })?;
            let data = unsafe { Self::initializer_data(api, info, &layout, false) }
                .map_err(|error| format!("initializer '{name}': {error}"))?
                .ok_or_else(|| {
                    format!("initializer '{name}' requires immutable host tensor storage")
                })?;
            // The initializer OrtValue is borrowed from the callback graph.
            let bytes = unsafe { std::slice::from_raw_parts(data, layout.bytes) };
            weights.push(BorrowedWeight {
                id,
                dtype: layout.dtype,
                dims: layout.dims,
                bytes,
            });
        }
        if !pending.is_empty() {
            return Err(format!(
                "Compile did not expose required initializer(s) {:?}; preserve their host storage",
                pending.keys()
            ));
        }
        upload(weights)
    }

    /// An absent slot can still have an authoritative ORT element type.
    pub fn absent_output_dtype(&self, node: &Node, slot: usize) -> Option<DataType> {
        let source = self.graph.nodes().get(node.id())?;
        // Rewrites can replace an operator in place or reuse its arena ID.
        // Imported absent-slot metadata belongs to the original operator schema
        // and output slots, not to an arbitrary node with the same integer ID.
        if source.op_type != node.op_type
            || source.domain() != node.domain()
            || source.version != node.version
            || source.outputs() != node.outputs()
        {
            return None;
        }
        self.absent_output_dtypes.get(&(node.id(), slot)).copied()
    }

    /// Names of the graph's **constant** initializers, i.e. the values ORT
    /// keeps fixed for the whole session.
    ///
    /// Deliberately not "every initializer": an IR>=4 initializer that also
    /// appears as a graph input is only a default the caller may replace on
    /// any `Run`, and is excluded. Anything keyed on this set may assume the
    /// buffer never changes.
    pub fn constant_initializer_names(&self) -> &HashSet<String> {
        &self.constant_initializer_names
    }

    /// Owned immutable numeric metadata copied within the callback's lifetime.
    pub fn initializer_metadata(&self) -> &HashMap<String, Arc<nxrt_ir::TensorData>> {
        &self.initializer_metadata
    }

    /// SAFETY: `graph` is the live callback projection used to construct `self`.
    pub(crate) unsafe fn device_rewrite_metadata(
        &self,
        graph: *const ort::OrtGraph,
    ) -> Result<HashMap<String, Arc<nxrt_ir::TensorData>>, String> {
        unsafe { self.device_rewrite_metadata_from_api(crate::status::host_api(), graph) }
    }

    unsafe fn device_rewrite_metadata_from_api(
        &self,
        api: *const ort::OrtApi,
        graph: *const ort::OrtGraph,
    ) -> Result<HashMap<String, Arc<nxrt_ir::TensorData>>, String> {
        let names = self
            .graph
            .nodes()
            .values()
            .flat_map(|node| {
                crate::shared_shapes::native_shape_operands(node)
                    .into_iter()
                    .flatten()
                    .filter_map(|&slot| node.inputs().get(slot).copied().flatten())
                    .filter_map(|id| self.graph.value(id).name.as_deref())
            })
            .collect::<HashSet<_>>();
        if names.is_empty() {
            return Ok(HashMap::new());
        }
        unsafe {
            Self::read_initializer_metadata(api, graph, &self.constant_initializer_names, |name| {
                names.contains(name)
            })
        }
    }

    /// Map our internal `NodeId` back to the ORT node's index in the original
    /// `Graph_GetNodes` array, for reporting claims.
    pub fn node_id_to_ort_index(&self, node_id: NodeId) -> usize {
        self.ort_index_to_node_id
            .iter()
            .position(|&nid| nid == node_id)
            .unwrap_or(0)
    }

    /// Get the original ORT `OrtNode*` pointer for one of our `NodeId`s.
    pub fn node_id_to_ort_ptr(&self, node_id: NodeId) -> *const ort::OrtNode {
        let idx = self.node_id_to_ort_index(node_id);
        self.ort_node_ptrs.get(idx).copied().unwrap_or(ptr::null())
    }

    // ─── ORT API wrappers ───────────────────────────────────────────────

    unsafe fn graph_num_nodes(
        api: *const ort::OrtApi,
        graph: *const ort::OrtGraph,
    ) -> Result<usize, String> {
        let f = unsafe { (*api).Graph_GetNumNodes }.ok_or("OrtApi.Graph_GetNumNodes is null")?;
        let mut count = 0usize;
        let status = unsafe { f(graph, &mut count) };
        Self::check(status)?;
        Ok(count)
    }

    unsafe fn graph_get_nodes(
        api: *const ort::OrtApi,
        graph: *const ort::OrtGraph,
        out: *mut *const ort::OrtNode,
        count: usize,
    ) -> Result<(), String> {
        let f = unsafe { (*api).Graph_GetNodes }.ok_or("OrtApi.Graph_GetNodes is null")?;
        let status = unsafe { f(graph, out, count) };
        Self::check(status)
    }

    unsafe fn graph_num_inputs(
        api: *const ort::OrtApi,
        graph: *const ort::OrtGraph,
    ) -> Result<usize, String> {
        let f = unsafe { (*api).Graph_GetNumInputs }.ok_or("OrtApi.Graph_GetNumInputs is null")?;
        let mut count = 0usize;
        let status = unsafe { f(graph, &mut count) };
        Self::check(status)?;
        Ok(count)
    }

    unsafe fn graph_get_inputs(
        api: *const ort::OrtApi,
        graph: *const ort::OrtGraph,
        out: *mut *const ort::OrtValueInfo,
        count: usize,
    ) -> Result<(), String> {
        let f = unsafe { (*api).Graph_GetInputs }.ok_or("OrtApi.Graph_GetInputs is null")?;
        let status = unsafe { f(graph, out, count) };
        Self::check(status)
    }

    unsafe fn graph_num_outputs(
        api: *const ort::OrtApi,
        graph: *const ort::OrtGraph,
    ) -> Result<usize, String> {
        let f =
            unsafe { (*api).Graph_GetNumOutputs }.ok_or("OrtApi.Graph_GetNumOutputs is null")?;
        let mut count = 0usize;
        let status = unsafe { f(graph, &mut count) };
        Self::check(status)?;
        Ok(count)
    }

    unsafe fn graph_get_outputs(
        api: *const ort::OrtApi,
        graph: *const ort::OrtGraph,
        out: *mut *const ort::OrtValueInfo,
        count: usize,
    ) -> Result<(), String> {
        let f = unsafe { (*api).Graph_GetOutputs }.ok_or("OrtApi.Graph_GetOutputs is null")?;
        let status = unsafe { f(graph, out, count) };
        Self::check(status)
    }

    unsafe fn node_num_inputs(
        api: *const ort::OrtApi,
        node: *const ort::OrtNode,
    ) -> Result<usize, String> {
        let f = unsafe { (*api).Node_GetNumInputs }.ok_or("OrtApi.Node_GetNumInputs is null")?;
        let mut count = 0usize;
        let status = unsafe { f(node, &mut count) };
        Self::check(status)?;
        Ok(count)
    }

    unsafe fn node_get_inputs(
        api: *const ort::OrtApi,
        node: *const ort::OrtNode,
        out: *mut *const ort::OrtValueInfo,
        count: usize,
    ) -> Result<(), String> {
        let f = unsafe { (*api).Node_GetInputs }.ok_or("OrtApi.Node_GetInputs is null")?;
        let status = unsafe { f(node, out, count) };
        Self::check(status)
    }

    unsafe fn node_num_outputs(
        api: *const ort::OrtApi,
        node: *const ort::OrtNode,
    ) -> Result<usize, String> {
        let f = unsafe { (*api).Node_GetNumOutputs }.ok_or("OrtApi.Node_GetNumOutputs is null")?;
        let mut count = 0usize;
        let status = unsafe { f(node, &mut count) };
        Self::check(status)?;
        Ok(count)
    }

    unsafe fn node_get_outputs(
        api: *const ort::OrtApi,
        node: *const ort::OrtNode,
        out: *mut *const ort::OrtValueInfo,
        count: usize,
    ) -> Result<(), String> {
        let f = unsafe { (*api).Node_GetOutputs }.ok_or("OrtApi.Node_GetOutputs is null")?;
        let status = unsafe { f(node, out, count) };
        Self::check(status)
    }

    unsafe fn node_op_type(
        api: *const ort::OrtApi,
        node: *const ort::OrtNode,
    ) -> Result<String, String> {
        let f =
            unsafe { (*api).Node_GetOperatorType }.ok_or("OrtApi.Node_GetOperatorType is null")?;
        let mut ptr: *const std::ffi::c_char = std::ptr::null();
        let status = unsafe { f(node, &mut ptr) };
        Self::check(status)?;
        if ptr.is_null() {
            return Err("Node_GetOperatorType returned null".into());
        }
        Ok(unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned())
    }

    unsafe fn node_domain(
        api: *const ort::OrtApi,
        node: *const ort::OrtNode,
    ) -> Result<String, String> {
        let f = unsafe { (*api).Node_GetDomain }.ok_or("OrtApi.Node_GetDomain is null")?;
        let mut ptr: *const std::ffi::c_char = std::ptr::null();
        let status = unsafe { f(node, &mut ptr) };
        Self::check(status)?;
        if ptr.is_null() {
            return Ok(String::new());
        }
        Ok(unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned())
    }

    unsafe fn node_since_version(
        api: *const ort::OrtApi,
        node: *const ort::OrtNode,
    ) -> Result<i32, String> {
        let f =
            unsafe { (*api).Node_GetSinceVersion }.ok_or("OrtApi.Node_GetSinceVersion is null")?;
        let mut version: i32 = 0;
        let status = unsafe { f(node, &mut version) };
        Self::check(status)?;
        Ok(version)
    }

    unsafe fn node_name(
        api: *const ort::OrtApi,
        node: *const ort::OrtNode,
    ) -> Result<String, String> {
        let f = unsafe { (*api).Node_GetName }.ok_or("OrtApi.Node_GetName is null")?;
        let mut ptr: *const std::ffi::c_char = std::ptr::null();
        let status = unsafe { f(node, &mut ptr) };
        Self::check(status)?;
        if ptr.is_null() {
            return Ok(String::new());
        }
        Ok(unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned())
    }

    /// Read dtype and shape from an `OrtValueInfo*`.
    unsafe fn read_value_info(
        api: *const ort::OrtApi,
        info: *const ort::OrtValueInfo,
        graph: &mut Graph,
    ) -> Result<(String, DataType, Option<Shape>), String> {
        // Get name.
        let get_name =
            unsafe { (*api).GetValueInfoName }.ok_or("OrtApi.GetValueInfoName is null")?;
        let mut name_ptr: *const std::ffi::c_char = ptr::null();
        let status = unsafe { get_name(info, &mut name_ptr) };
        Self::check(status)?;
        let name = if name_ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(name_ptr) }
                .to_string_lossy()
                .into_owned()
        };

        // Get type info.
        let get_type_info =
            unsafe { (*api).GetValueInfoTypeInfo }.ok_or("OrtApi.GetValueInfoTypeInfo is null")?;
        let mut type_info: *const ort::OrtTypeInfo = ptr::null();
        let status = unsafe { get_type_info(info, &mut type_info) };
        Self::check(status)?;

        if type_info.is_null() {
            return Ok((name, DataType::Undefined, None));
        }

        // Cast to tensor info.
        let cast_fn = unsafe { (*api).CastTypeInfoToTensorInfo }
            .ok_or("OrtApi.CastTypeInfoToTensorInfo is null")?;
        let mut tensor_info: *const ort::OrtTensorTypeAndShapeInfo = ptr::null();
        let status = unsafe { cast_fn(type_info, &mut tensor_info) };
        Self::check(status)?;

        if tensor_info.is_null() {
            return Ok((name, DataType::Undefined, None));
        }

        // Get element type.
        let get_elem_type =
            unsafe { (*api).GetTensorElementType }.ok_or("OrtApi.GetTensorElementType is null")?;
        let mut elem_type: ort::ONNXTensorElementDataType = 0;
        let status = unsafe { get_elem_type(tensor_info, &mut elem_type) };
        Self::check(status)?;
        let dtype = DataType::from_onnx(elem_type as _).unwrap_or(DataType::Undefined);

        let has_shape = unsafe { (*api).TensorTypeAndShape_HasShape }
            .ok_or("OrtApi.TensorTypeAndShape_HasShape is null; unknown rank must be distinguishable from a scalar")?;
        if !unsafe { has_shape(tensor_info) } {
            return Ok((name, dtype, None));
        }
        // Get dimensions.
        let get_dims_count =
            unsafe { (*api).GetDimensionsCount }.ok_or("OrtApi.GetDimensionsCount is null")?;
        let mut dims_count = 0usize;
        let status = unsafe { get_dims_count(tensor_info, &mut dims_count) };
        Self::check(status)?;

        let shape = if dims_count > 0 {
            let get_dims = unsafe { (*api).GetDimensions }.ok_or("OrtApi.GetDimensions is null")?;
            let mut dims: Vec<i64> = vec![0; dims_count];
            let status = unsafe { get_dims(tensor_info, dims.as_mut_ptr(), dims_count) };
            Self::check(status)?;

            let mut names = vec![ptr::null(); dims_count];
            if dims.iter().any(|&dim| dim < 0) {
                let get_symbols = unsafe { (*api).GetSymbolicDimensions }.ok_or(
                    "OrtApi.GetSymbolicDimensions is null; symbolic identities cannot be imported",
                )?;
                Self::check(unsafe { get_symbols(tensor_info, names.as_mut_ptr(), dims_count) })?;
            }
            let mut shape = Vec::with_capacity(dims_count);
            for (dim, symbolic_name) in dims.into_iter().zip(names) {
                if dim >= 0 {
                    shape.push(nxrt_ir::Dim::Static(dim as usize));
                } else {
                    let symbol = if symbolic_name.is_null() {
                        graph.create_symbol(None)
                    } else {
                        let name =
                            unsafe { CStr::from_ptr(symbolic_name) }
                                .to_str()
                                .map_err(|error| {
                                    format!(
                                        "value '{name}' symbolic dimension is not UTF-8: {error}"
                                    )
                                })?;
                        if name.is_empty() {
                            graph.create_symbol(None)
                        } else {
                            graph.intern_symbol(name)
                        }
                    };
                    shape.push(nxrt_ir::Dim::Symbolic(symbol));
                }
            }
            Some(shape)
        } else {
            Some(Vec::new())
        };

        Ok((name, dtype, shape))
    }

    // ─── Attribute reading ─────────────────────────────────────────────

    /// Read all attributes from an ORT node and return them as owned IR
    /// `Attribute` values. Copies all data during the Compile call frame.
    unsafe fn read_node_attributes(
        api: *const ort::OrtApi,
        node: *const ort::OrtNode,
    ) -> Result<HashMap<String, Attribute>, String> {
        let get_num = unsafe { (*api).Node_GetNumAttributes }
            .ok_or("OrtApi.Node_GetNumAttributes is null")?;
        let mut num_attrs = 0usize;
        let status = unsafe { get_num(node, &mut num_attrs) };
        Self::check(status)?;

        if num_attrs == 0 {
            return Ok(HashMap::new());
        }

        let get_attrs =
            unsafe { (*api).Node_GetAttributes }.ok_or("OrtApi.Node_GetAttributes is null")?;
        let mut attr_ptrs: Vec<*const ort::OrtOpAttr> = vec![ptr::null(); num_attrs];
        let status = unsafe { get_attrs(node, attr_ptrs.as_mut_ptr(), num_attrs) };
        Self::check(status)?;

        let get_name = unsafe { (*api).OpAttr_GetName }.ok_or("OrtApi.OpAttr_GetName is null")?;
        let get_type = unsafe { (*api).OpAttr_GetType }.ok_or("OrtApi.OpAttr_GetType is null")?;
        let read_attr = unsafe { (*api).ReadOpAttr }.ok_or("OrtApi.ReadOpAttr is null")?;

        let mut result = HashMap::with_capacity(num_attrs);

        for &attr_ptr in &attr_ptrs {
            if attr_ptr.is_null() {
                return Err("Node_GetAttributes returned a null attribute; expose complete attribute metadata".into());
            }

            // Get name.
            let mut name_ptr: *const std::ffi::c_char = ptr::null();
            let status = unsafe { get_name(attr_ptr, &mut name_ptr) };
            Self::check(status)?;
            if name_ptr.is_null() {
                return Err("OpAttr_GetName returned null; supply a named attribute".into());
            }
            let name = unsafe { CStr::from_ptr(name_ptr) }
                .to_str()
                .map_err(|error| format!("attribute name is not UTF-8: {error}"))?
                .to_owned();

            // Get type.
            let mut attr_type: ort::OrtOpAttrType = 0;
            let status = unsafe { get_type(attr_ptr, &mut attr_type) };
            Self::check(status)?;

            let attr_value = unsafe { Self::read_attr_value(api, read_attr, attr_ptr, attr_type) }
                .map_err(|reason| format!("attribute '{name}': {reason}"))?;

            if let Some(value) = attr_value {
                result.insert(name, value);
            }
        }

        Ok(result)
    }

    /// Read attribute payloads exactly; GRAPH attributes are imported separately
    /// through Node_GetSubgraphs, preserving their owning scope.
    unsafe fn read_attr_value(
        api: *const ort::OrtApi,
        read_attr: unsafe extern "C" fn(
            *const ort::OrtOpAttr,
            ort::OrtOpAttrType,
            *mut std::ffi::c_void,
            usize,
            *mut usize,
        ) -> *mut ort::OrtStatus,
        attr_ptr: *const ort::OrtOpAttr,
        attr_type: ort::OrtOpAttrType,
    ) -> Result<Option<Attribute>, String> {
        if attr_type == ort::ORT_OP_ATTR_GRAPH {
            return Ok(None);
        }
        if attr_type == ort::ORT_OP_ATTR_TENSOR {
            return unsafe { Self::read_tensor_attribute(api, attr_ptr) }
                .map(|value| Some(Attribute::Tensor(value)));
        }
        let mut required = 0;
        let status = unsafe { read_attr(attr_ptr, attr_type, ptr::null_mut(), 0, &mut required) };
        if required == 0 {
            Self::check(status)?;
        } else {
            // The size query convention returns buffer-too-small with the size.
            let _ = Self::check(status);
        }
        // u64 storage provides alignment for every supported scalar/list type.
        let mut storage = vec![0u64; required.div_ceil(8)];
        let mut written = 0;
        let read = Self::check(unsafe {
            read_attr(
                attr_ptr,
                attr_type,
                storage.as_mut_ptr().cast(),
                required,
                &mut written,
            )
        });
        if let Err(reason) = read {
            // ONNX's discriminator gives proto3 scalar attributes their type
            // even when a zero-valued field is omitted from the wire. ORT 32
            // ReadOpAttr still tests protobuf has_i/has_f in these two cases.
            // Interpret only its explicit field-absence reports as the typed
            // protobuf default; all buffer/type/host failures remain errors.
            match (attr_type, required, written, reason.as_str()) {
                (ort::ORT_OP_ATTR_INT, 8, 8, "Attribute has no int64 value.") => {
                    return Ok(Some(Attribute::Int(0)));
                }
                (ort::ORT_OP_ATTR_FLOAT, 4, 4, "Attribute has no float value.") => {
                    return Ok(Some(Attribute::Float(0.0)));
                }
                _ => return Err(reason),
            }
        }
        if written != required {
            return Err(format!(
                "attribute size changed while reading: expected {required} bytes, got {written}"
            ));
        }
        let bytes = unsafe { std::slice::from_raw_parts(storage.as_ptr().cast::<u8>(), required) };
        let malformed =
            || format!("attribute type {attr_type} has invalid payload length {required}");
        let value = match attr_type {
            ort::ORT_OP_ATTR_INT if required == 8 => Attribute::Int(i64::from_ne_bytes(
                bytes.try_into().map_err(|_| malformed())?,
            )),
            ort::ORT_OP_ATTR_FLOAT if required == 4 => Attribute::Float(f32::from_ne_bytes(
                bytes.try_into().map_err(|_| malformed())?,
            )),
            ort::ORT_OP_ATTR_INTS if required.is_multiple_of(8) => Attribute::Ints(
                bytes
                    .chunks_exact(8)
                    .map(|b| i64::from_ne_bytes(b.try_into().expect("exact chunk")))
                    .collect(),
            ),
            ort::ORT_OP_ATTR_FLOATS if required.is_multiple_of(4) => Attribute::Floats(
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_ne_bytes(b.try_into().expect("exact chunk")))
                    .collect(),
            ),
            ort::ORT_OP_ATTR_STRING => Attribute::String(bytes.to_vec()),
            ort::ORT_OP_ATTR_STRINGS => {
                if !bytes.is_empty() && bytes.last() != Some(&0) {
                    return Err(malformed());
                }
                Attribute::Strings(if bytes.is_empty() {
                    Vec::new()
                } else {
                    bytes[..bytes.len() - 1]
                        .split(|&b| b == 0)
                        .map(<[u8]>::to_vec)
                        .collect()
                })
            }
            _ => {
                return Err(format!(
                    "cannot faithfully import attribute type {attr_type} with {required} bytes; use a supported ORT attribute representation"
                ));
            }
        };
        Ok(Some(value))
    }

    unsafe fn read_tensor_attribute(
        api: *const ort::OrtApi,
        attr: *const ort::OrtOpAttr,
    ) -> Result<nxrt_ir::TensorData, String> {
        let release_value = unsafe { (*api).ReleaseValue }.ok_or("OrtApi.ReleaseValue is null")?;
        let release_shape = unsafe { (*api).ReleaseTensorTypeAndShapeInfo }
            .ok_or("OrtApi.ReleaseTensorTypeAndShapeInfo is null")?;
        struct ValueGuard(*mut ort::OrtValue, unsafe extern "C" fn(*mut ort::OrtValue));
        impl Drop for ValueGuard {
            fn drop(&mut self) {
                unsafe { (self.1)(self.0) }
            }
        }
        struct ShapeGuard(
            *mut ort::OrtTensorTypeAndShapeInfo,
            unsafe extern "C" fn(*mut ort::OrtTensorTypeAndShapeInfo),
        );
        impl Drop for ShapeGuard {
            fn drop(&mut self) {
                unsafe { (self.1)(self.0) }
            }
        }
        let get = unsafe { (*api).OpAttr_GetTensorAttributeAsOrtValue }
            .ok_or("OrtApi.OpAttr_GetTensorAttributeAsOrtValue is null")?;
        let mut value = ptr::null_mut();
        Self::check(unsafe { get(attr, &mut value) })?;
        if value.is_null() {
            return Err("tensor attribute returned a null OrtValue".into());
        }
        let value = ValueGuard(value, release_value);
        let get_shape = unsafe { (*api).GetTensorTypeAndShape }
            .ok_or("OrtApi.GetTensorTypeAndShape is null")?;
        let mut shape = ptr::null_mut();
        Self::check(unsafe { get_shape(value.0, &mut shape) })?;
        if shape.is_null() {
            return Err("tensor attribute returned null shape information".into());
        }
        let shape = ShapeGuard(shape, release_shape);
        let mut dtype = 0;
        Self::check(unsafe {
            ((*api)
                .GetTensorElementType
                .ok_or("GetTensorElementType is null")?)(shape.0, &mut dtype)
        })?;
        let dtype = DataType::from_onnx(dtype as _)
            .ok_or_else(|| format!("unsupported tensor attribute dtype {dtype}"))?;
        let mut rank = 0;
        Self::check(unsafe {
            ((*api)
                .GetDimensionsCount
                .ok_or("GetDimensionsCount is null")?)(shape.0, &mut rank)
        })?;
        let mut dims = vec![0i64; rank];
        Self::check(unsafe {
            ((*api).GetDimensions.ok_or("GetDimensions is null")?)(shape.0, dims.as_mut_ptr(), rank)
        })?;
        let dims = dims
            .into_iter()
            .map(|d| {
                usize::try_from(d).map_err(|_| format!("tensor attribute has invalid extent {d}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut tensor = nxrt_ir::TensorData::from_raw(dtype, dims, Vec::new());
        if dtype == DataType::String {
            let count = tensor
                .checked_numel()
                .ok_or("string tensor attribute element count overflows")?;
            let mut size = 0;
            Self::check(unsafe {
                ((*api)
                    .GetStringTensorDataLength
                    .ok_or("GetStringTensorDataLength is null")?)(value.0, &mut size)
            })?;
            let mut data = vec![0u8; size];
            let mut offsets = vec![0usize; count];
            Self::check(unsafe {
                ((*api)
                    .GetStringTensorContent
                    .ok_or("GetStringTensorContent is null")?)(
                    value.0,
                    data.as_mut_ptr().cast(),
                    size,
                    offsets.as_mut_ptr(),
                    count,
                )
            })?;
            offsets.push(size);
            let mut strings = Vec::with_capacity(count);
            for pair in offsets.windows(2) {
                strings.push(
                    data.get(pair[0]..pair[1])
                        .ok_or("string tensor attribute contains invalid offsets")?
                        .to_vec(),
                );
            }
            tensor.strings = strings.into();
        } else {
            let mut info = ptr::null();
            Self::check(unsafe {
                ((*api)
                    .GetTensorMemoryInfo
                    .ok_or("GetTensorMemoryInfo is null")?)(value.0, &mut info)
            })?;
            if info.is_null() {
                return Err("tensor attribute has null memory information".into());
            }
            let mut device = 0;
            unsafe {
                ((*api)
                    .MemoryInfoGetDeviceType
                    .ok_or("MemoryInfoGetDeviceType is null")?)(info, &mut device)
            };
            if device != ort::OrtMemoryInfoDeviceType_CPU {
                return Err(format!(
                    "tensor attribute is on device type {device}; host-readable attribute storage is required"
                ));
            }
            let size = tensor
                .checked_expected_bytes()
                .ok_or("tensor attribute byte size is unsupported or overflows")?;
            let mut data = ptr::null();
            Self::check(unsafe {
                ((*api).GetTensorData.ok_or("GetTensorData is null")?)(value.0, &mut data)
            })?;
            if size != 0 {
                if data.is_null() {
                    return Err("nonempty tensor attribute has a null data pointer".into());
                }
                tensor.data = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size) }
                    .to_vec()
                    .into();
            }
        }
        Ok(tensor)
    }

    // ─── Initializer reading ────────────────────────────────────────────

    /// Read the names of every **constant** initializer, of any dtype, without
    /// touching the tensor data.
    ///
    /// `read_initializer_metadata` copies only bounded immutable scalar/numeric tensors,
    /// for axes and rewrite matching. Constant-weight detection
    /// needs the opposite: every initializer, including a 1 GB `MatMulNBits`
    /// `B`, and none of the bytes.
    ///
    /// Non-constant initializers — IR>=4 defaults for a matching graph input,
    /// which the caller may override on any `Run` — are excluded. If ORT
    /// cannot answer whether an initializer is constant, it is treated as
    /// non-constant: the cost of a false negative is a repeated prepack, the
    /// cost of a false positive is a wrong answer.
    unsafe fn read_constant_initializer_names(
        api: *const ort::OrtApi,
        graph: *const ort::OrtGraph,
    ) -> Result<HashSet<String>, String> {
        let get_num = unsafe { (*api).Graph_GetNumInitializers }
            .ok_or("OrtApi.Graph_GetNumInitializers is null")?;
        let mut num_init = 0usize;
        let status = unsafe { get_num(graph, &mut num_init) };
        Self::check(status)?;
        if num_init == 0 {
            return Ok(HashSet::new());
        }

        let get_inits = unsafe { (*api).Graph_GetInitializers }
            .ok_or("OrtApi.Graph_GetInitializers is null")?;
        let mut init_infos: Vec<*const ort::OrtValueInfo> = vec![ptr::null(); num_init];
        let status = unsafe { get_inits(graph, init_infos.as_mut_ptr(), num_init) };
        Self::check(status)?;

        let get_name =
            unsafe { (*api).GetValueInfoName }.ok_or("OrtApi.GetValueInfoName is null")?;
        let is_constant = unsafe { (*api).ValueInfo_IsConstantInitializer }
            .ok_or("OrtApi.ValueInfo_IsConstantInitializer is null")?;
        let mut names = HashSet::with_capacity(num_init);
        for &info in &init_infos {
            if info.is_null() {
                continue;
            }
            let mut constant = false;
            let status = unsafe { is_constant(info, &mut constant) };
            if !status.is_null() {
                Self::check(status).ok();
                continue;
            }
            if !constant {
                continue;
            }
            let mut name_ptr: *const std::ffi::c_char = ptr::null();
            let status = unsafe { get_name(info, &mut name_ptr) };
            if !status.is_null() || name_ptr.is_null() {
                Self::check(status).ok();
                continue;
            }
            let name = unsafe { CStr::from_ptr(name_ptr) }
                .to_string_lossy()
                .into_owned();
            if !name.is_empty() {
                names.insert(name);
            }
        }
        Ok(names)
    }

    /// Own only bounded fixed-width scalar/numeric metadata during the callback. Constant-name
    /// provenance and host memory are checked before any payload pointer is read.
    unsafe fn initializer_infos(
        api: *const ort::OrtApi,
        graph: *const ort::OrtGraph,
    ) -> Result<impl Iterator<Item = *const ort::OrtValueInfo>, String> {
        let mut count = 0;
        Self::check(unsafe {
            ((*api)
                .Graph_GetNumInitializers
                .ok_or("Graph_GetNumInitializers is null")?)(graph, &mut count)
        })?;
        let mut infos = vec![ptr::null(); count];
        if count > 0 {
            Self::check(unsafe {
                ((*api)
                    .Graph_GetInitializers
                    .ok_or("Graph_GetInitializers is null")?)(
                    graph, infos.as_mut_ptr(), count
                )
            })?;
        }
        Ok(infos.into_iter().filter(|info| !info.is_null()))
    }

    unsafe fn read_initializer_metadata(
        api: *const ort::OrtApi,
        graph: *const ort::OrtGraph,
        constants: &HashSet<String>,
        read_payload: impl Fn(&str) -> bool,
    ) -> Result<HashMap<String, Arc<nxrt_ir::TensorData>>, String> {
        if constants.is_empty() {
            return Ok(HashMap::new());
        }
        let mut result = HashMap::new();
        for info in unsafe { Self::initializer_infos(api, graph) }? {
            let mut name = ptr::null();
            Self::check(unsafe {
                ((*api).GetValueInfoName.ok_or("GetValueInfoName is null")?)(info, &mut name)
            })?;
            if name.is_null() {
                continue;
            }
            let name = unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned();
            if !constants.contains(&name) || !read_payload(&name) {
                continue;
            }
            if let Some(tensor) = unsafe { Self::read_numeric_metadata(api, info) }
                .map_err(|reason| format!("initializer '{name}' metadata: {reason}"))?
            {
                result.insert(name, Arc::new(tensor));
            }
        }
        Ok(result)
    }

    /// Preserve initializer provenance separately from storage availability.
    /// File references and unresolved declarations never cache ORT values or
    /// touch payloads; original callback input/output bindings remain unchanged.
    unsafe fn read_initializer_refs(
        api: *const ort::OrtApi,
        source: *const ort::OrtGraph,
        graph: &mut Graph,
        values: &HashMap<String, ValueId>,
        constants: &HashSet<String>,
    ) -> Result<(), String> {
        if constants.is_empty() {
            return Ok(());
        }
        let can_read_external = unsafe { (*api).ValueInfo_GetExternalInitializerInfo }.is_some()
            && unsafe { (*api).ReleaseExternalInitializerInfo }.is_some();
        if !can_read_external {
            trace_metadata_failure(
                "external initializer reference",
                "external metadata callbacks are unavailable; initializer storage remains unresolved",
            );
        }
        let mut count = 0;
        Self::check(unsafe {
            ((*api)
                .Graph_GetNumInitializers
                .ok_or("Graph_GetNumInitializers is null")?)(source, &mut count)
        })?;
        let mut infos = vec![ptr::null(); count];
        if count > 0 {
            Self::check(unsafe {
                ((*api)
                    .Graph_GetInitializers
                    .ok_or("Graph_GetInitializers is null")?)(
                    source, infos.as_mut_ptr(), count
                )
            })?;
        }
        for info in infos {
            if info.is_null() {
                continue;
            }
            let mut name = ptr::null();
            Self::check(unsafe {
                ((*api).GetValueInfoName.ok_or("GetValueInfoName is null")?)(info, &mut name)
            })?;
            if name.is_null() {
                continue;
            }
            let name = unsafe { CStr::from_ptr(name) }.to_string_lossy();
            if !constants.contains(name.as_ref()) {
                continue;
            }
            let Some(&value) = values.get(name.as_ref()) else {
                continue;
            };
            let metadata = graph.value(value);
            let dims = nxrt_ir::as_static_shape(metadata.shape()).ok_or_else(|| format!("body initializer '{name}' has symbolic dimensions; provide its static storage shape"))?;
            let weight = if can_read_external {
                unsafe {
                    Self::read_external_initializer_ref(api, source, info, metadata.dtype(), &dims)
                }
                .map_err(|reason| format!("body initializer '{name}': {reason}"))?
            } else {
                None
            };
            // Constness is independent of payload availability. In-memory or
            // unavailable storage must never turn a local into an outer capture.
            graph.set_initializer(
                value,
                weight.unwrap_or_else(|| nxrt_ir::WeightRef::Unresolved {
                    dtype: metadata.dtype(),
                    dims,
                }),
            );
        }
        Ok(())
    }

    unsafe fn read_external_initializer_ref(
        api: *const ort::OrtApi,
        graph: *const ort::OrtGraph,
        value: *const ort::OrtValueInfo,
        dtype: DataType,
        dims: &[usize],
    ) -> Result<Option<nxrt_ir::WeightRef>, String> {
        let release = unsafe { (*api).ReleaseExternalInitializerInfo }.ok_or("ReleaseExternalInitializerInfo is null; provide ownership-safe external metadata callbacks")?;
        let mut info = ptr::null_mut();
        Self::check(unsafe {
            ((*api)
                .ValueInfo_GetExternalInitializerInfo
                .ok_or("ValueInfo_GetExternalInitializerInfo is null")?)(
                value, &mut info
            )
        })?;
        if info.is_null() {
            return Ok(None);
        }
        struct OwnedInfo {
            info: *mut ort::OrtExternalInitializerInfo,
            release: unsafe extern "C" fn(*mut ort::OrtExternalInitializerInfo),
        }
        impl Drop for OwnedInfo {
            fn drop(&mut self) {
                unsafe { (self.release)(self.info) };
            }
        }
        let info = OwnedInfo { info, release };
        let path = unsafe {
            ((*api)
                .ExternalInitializerInfo_GetFilePath
                .ok_or("ExternalInitializerInfo_GetFilePath is null")?)(info.info)
        };
        let path = unsafe { read_ort_path(path) }?;
        if path.as_os_str().is_empty() {
            return Err(
                "external initializer file path is empty; provide its weight file location".into(),
            );
        }
        let path = if path.is_absolute() {
            path
        } else {
            let mut model = ptr::null();
            Self::check(unsafe {
                ((*api)
                    .Graph_GetModelPath
                    .ok_or("Graph_GetModelPath is null; cannot resolve relative weight file")?)(
                    graph, &mut model,
                )
            })?;
            let model = unsafe { read_ort_path(model) }?;
            if !model.is_absolute() {
                return Err(format!(
                    "model path {model:?} is not absolute; provide the source model location to resolve relative weight file {path:?}"
                ));
            }
            model
                .parent()
                .ok_or("model path has no parent directory; provide the source model file")?
                .join(path)
        };
        let raw_offset = unsafe {
            ((*api)
                .ExternalInitializerInfo_GetFileOffset
                .ok_or("ExternalInitializerInfo_GetFileOffset is null")?)(info.info)
        };
        let offset = usize::try_from(raw_offset).map_err(|_| format!("external initializer offset {raw_offset} is not addressable; provide a nonnegative file offset"))?;
        let length = unsafe {
            ((*api)
                .ExternalInitializerInfo_GetByteSize
                .ok_or("ExternalInitializerInfo_GetByteSize is null")?)(info.info)
        };
        let expected = nxrt_ir::checked_expected_bytes(dtype, dims)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| format!("external initializer dtype {dtype:?} shape {dims:?} has no addressable fixed-width byte size; provide a supported tensor layout"))?;
        if length != expected || offset.checked_add(length).is_none() {
            return Err(format!(
                "external initializer file {path:?} offset {offset} length {length} disagrees with {dtype:?} shape {dims:?} ({expected} bytes) or exceeds addressable file ranges; correct external-data metadata"
            ));
        }
        Ok(Some(nxrt_ir::WeightRef::External {
            path,
            offset,
            length,
            dtype,
            dims: dims.to_vec(),
        }))
    }

    unsafe fn read_metadata_layout(
        api: *const ort::OrtApi,
        info: *const ort::OrtTensorTypeAndShapeInfo,
        metadata_only: bool,
    ) -> Result<Option<MetadataLayout>, String> {
        let mut dtype = 0;
        Self::check(unsafe {
            ((*api)
                .GetTensorElementType
                .ok_or("GetTensorElementType is null")?)(info, &mut dtype)
        })?;
        if metadata_element_type(dtype).is_none() {
            return Ok(None);
        }
        let mut rank = 0;
        Self::check(unsafe {
            ((*api)
                .GetDimensionsCount
                .ok_or("GetDimensionsCount is null")?)(info, &mut rank)
        })?;
        if rank > MAX_METADATA_RANK {
            return Ok(None);
        }
        let mut dims = vec![0; rank];
        if rank > 0 {
            Self::check(unsafe {
                ((*api).GetDimensions.ok_or("GetDimensions is null")?)(
                    info,
                    dims.as_mut_ptr(),
                    rank,
                )
            })?;
        }
        if metadata_only {
            Ok(metadata_layout(dtype, &dims))
        } else {
            Ok(metadata_element_type(dtype)
                .zip(
                    dims.into_iter()
                        .map(usize::try_from)
                        .collect::<Result<Vec<_>, _>>()
                        .ok(),
                )
                .and_then(|(dtype, dims)| Self::weight_layout(dtype, dims)))
        }
    }

    unsafe fn read_numeric_metadata(
        api: *const ort::OrtApi,
        info: *const ort::OrtValueInfo,
    ) -> Result<Option<nxrt_ir::TensorData>, String> {
        let mut type_info = ptr::null();
        Self::check(unsafe {
            ((*api)
                .GetValueInfoTypeInfo
                .ok_or("GetValueInfoTypeInfo is null")?)(info, &mut type_info)
        })?;
        if type_info.is_null() {
            return Err("null type information; provide tensor initializer metadata".into());
        }
        let mut tensor_info = ptr::null();
        Self::check(unsafe {
            ((*api)
                .CastTypeInfoToTensorInfo
                .ok_or("CastTypeInfoToTensorInfo is null")?)(type_info, &mut tensor_info)
        })?;
        if tensor_info.is_null() {
            return Ok(None);
        }
        let Some(layout) = (unsafe { Self::read_metadata_layout(api, tensor_info, true) })? else {
            return Ok(None);
        };
        let Some(data) = (unsafe { Self::initializer_data(api, info, &layout, true) })? else {
            return Ok(None);
        };
        let mut bytes = unsafe { std::slice::from_raw_parts(data, layout.bytes) }.to_vec();
        metadata_to_little_endian(layout.dtype, &mut bytes, cfg!(target_endian = "big"));
        Ok(Some(nxrt_ir::TensorData::from_raw(
            layout.dtype,
            layout.dims,
            bytes,
        )))
    }

    unsafe fn initializer_data(
        api: *const ort::OrtApi,
        info: *const ort::OrtValueInfo,
        layout: &MetadataLayout,
        metadata_only: bool,
    ) -> Result<Option<*const u8>, String> {
        // This check precedes GetInitializerValue: large expert banks are not
        // materialized just to discover that their bytes are unnecessary.
        let mut value = ptr::null();
        Self::check(unsafe {
            ((*api)
                .ValueInfo_GetInitializerValue
                .ok_or("ValueInfo_GetInitializerValue is null")?)(info, &mut value)
        })?;
        if value.is_null() {
            return Ok(None);
        }
        let mut memory = ptr::null();
        Self::check(unsafe {
            ((*api)
                .GetTensorMemoryInfo
                .ok_or("GetTensorMemoryInfo is null")?)(value, &mut memory)
        })?;
        if memory.is_null() {
            return Err(
                "null tensor memory information; provide host-readable initializer storage".into(),
            );
        }
        let mut device = 0;
        unsafe {
            ((*api)
                .MemoryInfoGetDeviceType
                .ok_or("MemoryInfoGetDeviceType is null")?)(memory, &mut device)
        };
        if device != ort::OrtMemoryInfoDeviceType_CPU {
            return Ok(None);
        }
        let release = unsafe { (*api).ReleaseTensorTypeAndShapeInfo }
            .ok_or("ReleaseTensorTypeAndShapeInfo is null")?;
        let mut shape = ptr::null_mut();
        Self::check(unsafe {
            ((*api)
                .GetTensorTypeAndShape
                .ok_or("GetTensorTypeAndShape is null")?)(value.cast_mut(), &mut shape)
        })?;
        if shape.is_null() {
            return Err("null initializer shape; provide live shape metadata".into());
        }
        struct ShapeGuard(
            *mut ort::OrtTensorTypeAndShapeInfo,
            unsafe extern "C" fn(*mut ort::OrtTensorTypeAndShapeInfo),
        );
        impl Drop for ShapeGuard {
            fn drop(&mut self) {
                unsafe { (self.1)(self.0) }
            }
        }
        let shape = ShapeGuard(shape, release);
        if unsafe { Self::read_metadata_layout(api, shape.0, metadata_only) }?.as_ref()
            != Some(layout)
        {
            return Err("initializer storage type/shape differs from its declaration; correct the initializer metadata".into());
        }
        let data = if layout.bytes > 0 {
            let mut data = ptr::null();
            Self::check(unsafe {
                ((*api).GetTensorData.ok_or("GetTensorData is null")?)(value, &mut data)
            })?;
            if data.is_null() {
                return Err(
                    "nonempty initializer has null data; provide valid host storage".into(),
                );
            }
            data.cast()
        } else {
            std::ptr::NonNull::<u8>::dangling().as_ptr()
        };
        Ok(Some(data))
    }

    /// Check an OrtStatus and convert to Result, extracting the error message.
    fn check(status: *mut ort::OrtStatus) -> Result<(), String> {
        if status.is_null() {
            return Ok(());
        }
        // Extract the real error message before releasing.
        let api = crate::status::host_api();
        let message = if !api.is_null() {
            // SAFETY: api is valid (set during CreateEpFactories).
            let msg_ptr = unsafe { (*api).GetErrorMessage.map(|f| f(status)) };
            let msg = msg_ptr
                .filter(|&p| !p.is_null())
                .map(|p| {
                    // SAFETY: ORT guarantees a null-terminated string.
                    unsafe { std::ffi::CStr::from_ptr(p) }
                        .to_string_lossy()
                        .into_owned()
                })
                .unwrap_or_else(|| "ORT API call failed".into());
            // Release the status only after we've copied the message.
            if let Some(release) = unsafe { (*api).ReleaseStatus } {
                unsafe { release(status) };
            }
            msg
        } else {
            "ORT API call failed (host API not available)".into()
        };
        Err(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(miri, ignore = "requires upstream ORT's model editor ABI")]
    fn ort_unranked_past_metadata_types_causal_conv_scratch() {
        let process = match nxrt_ort_testkit::ort_test_process() {
            Ok(process) => process,
            Err(error) => {
                let _ = nxrt_ort_testkit::require_or_skip::<()>(None, error);
                return;
            }
        };
        let api = unsafe { &*process.api() };
        let check = |status: *const ort::OrtStatus| {
            if !status.is_null() {
                let message = unsafe { api.GetErrorMessage.unwrap()(status) };
                let message = unsafe { std::ffi::CStr::from_ptr(message) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { api.ReleaseStatus.unwrap()(status.cast_mut()) };
                panic!("creating unranked ORT past_state metadata: {message}");
            }
        };
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let past = unsafe {
            let editor = api.GetModelEditorApi.unwrap()();
            assert!(!editor.is_null(), "use full ORT with the model editor API");
            let mut tensor = ptr::null_mut();
            check(api.CreateTensorTypeAndShapeInfo.unwrap()(&mut tensor));
            check(api.SetTensorElementType.unwrap()(
                tensor,
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            ));
            let mut tensor_type = ptr::null_mut();
            check((*editor).CreateTensorTypeInfo.unwrap()(
                tensor,
                &mut tensor_type,
            ));
            api.ReleaseTensorTypeAndShapeInfo.unwrap()(tensor);
            let mut info = ptr::null_mut();
            check((*editor).CreateValueInfo.unwrap()(
                c"past_state".as_ptr(),
                tensor_type,
                &mut info,
            ));
            api.ReleaseTypeInfo.unwrap()(tensor_type);
            let imported = OutboundGraphReader::read_value_info(api, info, &mut graph);
            api.ReleaseValueInfo.unwrap()(info);
            let (name, dtype, shape) = imported.unwrap();
            assert_eq!(dtype, DataType::Float32);
            assert!(shape.is_none(), "ORT dtype-only metadata is not a scalar");
            OutboundGraphReader::create_value(&mut graph, &name, dtype, shape)
        };

        let x = graph.create_named_value("x", DataType::Float16, nxrt_ir::static_shape([1, 3, 5]));
        let w = graph.create_named_value(
            "weight",
            DataType::Float16,
            nxrt_ir::static_shape([3, 1, 3]),
        );
        let y = graph.create_named_value("y", DataType::Float16, nxrt_ir::static_shape([1, 3, 5]));
        let mut node = Node::new_with_output_slots(
            NodeId(0),
            "CausalConvWithState",
            vec![Some(x), Some(w), None, Some(past)],
            vec![Some(y), None],
        );
        node.set_domain("com.microsoft");
        assert_eq!(
            crate::shared_shapes::infer_node_output_dtypes(&graph, &node).unwrap(),
            [Some(DataType::Float16), Some(DataType::Float32)]
        );
    }

    #[test]
    fn governed_partition_routes_shared_constant_and_internal_edge() {
        use nxrt_ir::{TensorData, WeightRef, static_shape};

        let mut graph = Graph::new();
        let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
        let bias = graph.create_named_value("bias", DataType::Float32, static_shape([1]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
        graph.add_input(x);
        graph.add_output(output);
        graph.set_initializer(
            bias,
            WeightRef::Unresolved {
                dtype: DataType::Float32,
                dims: vec![1],
            },
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(bias), Some(x)],
            vec![y],
        ));
        graph.insert_node(Node::new(
            NodeId(1),
            "Add",
            vec![Some(y), Some(bias)],
            vec![output],
        ));
        let mut reader = OutboundGraphReader {
            graph,
            ort_index_to_node_id: vec![],
            ort_node_ptrs: vec![],
            initializer_metadata: HashMap::new(),
            constant_initializer_names: HashSet::from(["bias".into()]),
            absent_output_dtypes: HashMap::new(),
        };
        assert_eq!(reader.ownable_partition_initializers(), Some(vec![bias]));
        let staged_claim = nxrt_ep_api::abi::SubgraphClaim {
            ep_id: nxrt_ep_api::EpId(0),
            node_ids: vec![NodeId(0)],
            input_values: vec![x, bias],
            output_values: vec![y],
            meta_def: None,
        };
        assert_eq!(
            reader.staged_claim_initializer_ownership(&staged_claim),
            Some(true),
        );
        let original = reader.to_ir_graph();
        let plan = crate::weights::WeightPlan::new(original, original).unwrap();
        let cache = nxrt_ir::GraphViewCache::build(original).unwrap();
        let view = nxrt_ir::GraphView::new(original, &cache);
        assert!(crate::ep::build_subgraph_routing(&view, original, &plan.slots).is_none());

        let payloads = HashMap::from([(
            "bias".into(),
            Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                2_f32.to_le_bytes().to_vec(),
            )),
        )]);
        let seeded = crate::initializer_metadata::seed_metadata(original, &payloads);
        let plan = crate::weights::WeightPlan::new(original, &seeded).unwrap();
        let cache = nxrt_ir::GraphViewCache::build(&seeded).unwrap();
        let view = nxrt_ir::GraphView::new(&seeded, &cache);
        let routing = crate::ep::build_subgraph_routing(&view, &seeded, &plan.slots).unwrap();
        assert!(matches!(
            routing.input_sources[0].as_slice(),
            [
                crate::compute::NodeInputSource::Weight(0),
                crate::compute::NodeInputSource::Ort(0)
            ]
        ));
        assert!(matches!(
            routing.input_sources[1].as_slice(),
            [
                crate::compute::NodeInputSource::Buffer(0),
                crate::compute::NodeInputSource::Weight(0)
            ]
        ));
        assert!(routing.single_kernel_input_slots().is_none());

        reader.graph.add_input(bias);
        assert!(reader.ownable_partition_initializers().is_none());
        assert_eq!(
            reader.staged_claim_initializer_ownership(&staged_claim),
            None
        );
        let boundary = reader.graph.create_named_value(
            "native_boundary",
            DataType::Float32,
            static_shape([4]),
        );
        let unweighted = reader.graph.insert_node(Node::new(
            NodeId(2),
            "Neg",
            vec![Some(output)],
            vec![boundary],
        ));
        let unweighted_claim = nxrt_ep_api::abi::SubgraphClaim {
            node_ids: vec![unweighted],
            input_values: vec![output],
            output_values: vec![boundary],
            ..staged_claim
        };
        assert_eq!(
            reader.staged_claim_initializer_ownership(&unweighted_claim),
            Some(false)
        );
    }

    #[test]
    fn governed_capability_skips_payload_lookup_even_for_small_host_constants() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Fixture {
            dtype: ort::ONNXTensorElementDataType,
            dims: Vec<i64>,
            device: ort::OrtMemoryInfoDeviceType,
            data: Vec<u8>,
            initializer_reads: AtomicUsize,
            data_reads: AtomicUsize,
        }
        unsafe extern "C" fn type_info(
            value: *const ort::OrtValueInfo,
            out: *mut *const ort::OrtTypeInfo,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = value.cast() };
            ptr::null_mut()
        }
        unsafe extern "C" fn tensor_info(
            value: *const ort::OrtTypeInfo,
            out: *mut *const ort::OrtTensorTypeAndShapeInfo,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = value.cast() };
            ptr::null_mut()
        }
        unsafe extern "C" fn dtype(
            value: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut ort::ONNXTensorElementDataType,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = (*value.cast::<Fixture>()).dtype };
            ptr::null_mut()
        }
        unsafe extern "C" fn rank(
            value: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut usize,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = (*value.cast::<Fixture>()).dims.len() };
            ptr::null_mut()
        }
        unsafe extern "C" fn dims(
            value: *const ort::OrtTensorTypeAndShapeInfo,
            out: *mut i64,
            count: usize,
        ) -> *mut ort::OrtStatus {
            unsafe {
                ptr::copy_nonoverlapping((*value.cast::<Fixture>()).dims.as_ptr(), out, count)
            };
            ptr::null_mut()
        }
        unsafe extern "C" fn initializer(
            value: *const ort::OrtValueInfo,
            out: *mut *const ort::OrtValue,
        ) -> *mut ort::OrtStatus {
            unsafe {
                (*value.cast::<Fixture>())
                    .initializer_reads
                    .fetch_add(1, Ordering::Relaxed);
                *out = value.cast();
            };
            ptr::null_mut()
        }
        unsafe extern "C" fn count(
            _: *const ort::OrtGraph,
            out: *mut usize,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = 1 };
            ptr::null_mut()
        }
        unsafe extern "C" fn initializers(
            graph: *const ort::OrtGraph,
            out: *mut *const ort::OrtValueInfo,
            _: usize,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = graph.cast() };
            ptr::null_mut()
        }
        unsafe extern "C" fn name(
            _: *const ort::OrtValueInfo,
            out: *mut *const std::ffi::c_char,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = c"bias".as_ptr() };
            ptr::null_mut()
        }
        unsafe extern "C" fn memory(
            value: *const ort::OrtValue,
            out: *mut *const ort::OrtMemoryInfo,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = value.cast() };
            ptr::null_mut()
        }
        unsafe extern "C" fn device(
            value: *const ort::OrtMemoryInfo,
            out: *mut ort::OrtMemoryInfoDeviceType,
        ) {
            unsafe { *out = (*value.cast::<Fixture>()).device };
        }
        unsafe extern "C" fn shape(
            value: *const ort::OrtValue,
            out: *mut *mut ort::OrtTensorTypeAndShapeInfo,
        ) -> *mut ort::OrtStatus {
            unsafe { *out = value.cast_mut().cast() };
            ptr::null_mut()
        }
        unsafe extern "C" fn release(_: *mut ort::OrtTensorTypeAndShapeInfo) {}
        unsafe extern "C" fn data(
            value: *const ort::OrtValue,
            out: *mut *const std::ffi::c_void,
        ) -> *mut ort::OrtStatus {
            let fixture = unsafe { &*value.cast::<Fixture>() };
            fixture.data_reads.fetch_add(1, Ordering::Relaxed);
            unsafe {
                *out = if fixture.data.len() >= 2 {
                    fixture.data.as_ptr().add(1).cast()
                } else {
                    ptr::null()
                }
            };
            ptr::null_mut()
        }
        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.GetValueInfoTypeInfo = Some(type_info);
        api.CastTypeInfoToTensorInfo = Some(tensor_info);
        api.GetTensorElementType = Some(dtype);
        api.GetDimensionsCount = Some(rank);
        api.GetDimensions = Some(dims);
        api.ValueInfo_GetInitializerValue = Some(initializer);
        api.GetTensorMemoryInfo = Some(memory);
        api.MemoryInfoGetDeviceType = Some(device);
        api.GetTensorTypeAndShape = Some(shape);
        api.ReleaseTensorTypeAndShapeInfo = Some(release);
        api.GetTensorData = Some(data);
        api.Graph_GetNumInitializers = Some(count);
        api.Graph_GetInitializers = Some(initializers);
        api.GetValueInfoName = Some(name);
        let bias = Fixture {
            dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            dims: vec![1],
            device: ort::OrtMemoryInfoDeviceType_CPU,
            data: [vec![0], 2_f32.to_ne_bytes().to_vec()].concat(),
            initializer_reads: AtomicUsize::new(0),
            data_reads: AtomicUsize::new(0),
        };
        let graph = (&bias as *const Fixture).cast();
        let constants = HashSet::from(["bias".into()]);
        let read = |payloads| unsafe {
            OutboundGraphReader::read_initializer_metadata(&api, graph, &constants, |_| payloads)
                .unwrap()
        };
        assert!(read(false).is_empty());
        assert_eq!(bias.initializer_reads.load(Ordering::Relaxed), 0);
        assert_eq!(bias.data_reads.load(Ordering::Relaxed), 0);
        assert_eq!(read(true)["bias"].data.as_ref(), &2_f32.to_le_bytes());
        assert_eq!(bias.initializer_reads.load(Ordering::Relaxed), 1);
        assert_eq!(bias.data_reads.load(Ordering::Relaxed), 1);

        let large = Fixture {
            dims: vec![256],
            data: vec![0x5a; 1025],
            initializer_reads: AtomicUsize::new(0),
            data_reads: AtomicUsize::new(0),
            ..bias
        };
        let info = (&large as *const Fixture).cast();
        assert!(
            unsafe { OutboundGraphReader::read_numeric_metadata(&api, info) }
                .unwrap()
                .is_none()
        );
        assert_eq!(large.initializer_reads.load(Ordering::Relaxed), 0);
        let mut graph = Graph::new();
        let weight =
            graph.create_named_value("bias", DataType::Float32, nxrt_ir::static_shape([256]));
        graph.set_initializer(
            weight,
            nxrt_ir::WeightRef::Unresolved {
                dtype: DataType::Float32,
                dims: vec![256],
            },
        );
        let output = graph.create_value(DataType::Float32, nxrt_ir::static_shape([256]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(weight)],
            vec![output],
        ));
        graph.add_output(output);
        let reader = OutboundGraphReader {
            graph,
            ort_index_to_node_id: vec![],
            ort_node_ptrs: vec![],
            initializer_metadata: HashMap::new(),
            constant_initializer_names: constants,
            absent_output_dtypes: HashMap::new(),
        };
        assert_eq!(reader.ownable_partition_initializers(), Some(vec![weight]));
        assert!(
            unsafe {
                reader.device_rewrite_metadata_from_api(&api, (&bias as *const Fixture).cast())
            }
            .unwrap()
            .is_empty()
        );
        assert_eq!(
            bias.initializer_reads.load(Ordering::Relaxed),
            1,
            "even a small ordinary weight must not be looked up for Device matching"
        );
        let mut uploads = 0;
        unsafe {
            reader.with_weight_bytes_from_api(&api, info.cast(), &[weight], |weights| {
                let [
                    BorrowedWeight {
                        id,
                        dtype,
                        dims,
                        bytes,
                    },
                ] = weights.as_slice()
                else {
                    panic!("expected exactly one borrowed initializer");
                };
                assert_eq!(
                    (*id, *dtype, dims.as_slice()),
                    (weight, DataType::Float32, &[256][..])
                );
                assert_eq!(bytes.len(), 1024);
                assert_eq!(
                    bytes.as_ptr(),
                    large.data[1..].as_ptr(),
                    "Compile borrows original storage"
                );
                uploads += 1;
                Ok(())
            })
        }
        .unwrap();
        assert_eq!(uploads, 1);
        assert_eq!(large.initializer_reads.load(Ordering::Relaxed), 1);
        assert_eq!(large.data_reads.load(Ordering::Relaxed), 1);

        let mut reader = reader;
        let mut graph = Graph::new();
        let x = graph.create_named_value("x", DataType::Float32, nxrt_ir::static_shape([1]));
        graph.add_input(x);
        let axes = graph.create_named_value("bias", DataType::Int64, nxrt_ir::static_shape([1]));
        let y = graph.create_value(DataType::Float32, nxrt_ir::static_shape([1, 1]));
        let mut node = Node::new(NodeId(0), "Unsqueeze", vec![Some(x), Some(axes)], vec![y]);
        node.version = Some(13);
        graph.insert_node(node);
        reader.graph = graph;
        for (extent, data, expected_reads) in [
            (1, [vec![0], 0_i64.to_ne_bytes().to_vec()].concat(), 1),
            (1, vec![], 1),
            (65, vec![], 0),
        ] {
            let fixture = Fixture {
                dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                dims: vec![extent],
                device: ort::OrtMemoryInfoDeviceType_CPU,
                data,
                initializer_reads: AtomicUsize::new(0),
                data_reads: AtomicUsize::new(0),
            };
            let facts = unsafe {
                reader.device_rewrite_metadata_from_api(&api, (&fixture as *const Fixture).cast())
            };
            if extent > 1 {
                assert!(facts.unwrap().is_empty());
            } else if fixture.data.is_empty() {
                assert!(facts.unwrap_err().contains("initializer 'bias' metadata:"));
            } else {
                assert_eq!(facts.unwrap()["bias"].data.as_slice(), 0_i64.to_le_bytes());
            }
            assert_eq!(
                fixture.initializer_reads.load(Ordering::Relaxed),
                expected_reads
            );
        }

        for (dtype, dims, device, expected_reads) in [
            (
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                vec![129],
                ort::OrtMemoryInfoDeviceType_CPU,
                0,
            ),
            (
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                vec![1],
                ort::OrtMemoryInfoDeviceType_GPU,
                1,
            ),
            (
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
                vec![],
                ort::OrtMemoryInfoDeviceType_GPU,
                1,
            ),
            (
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                vec![],
                ort::OrtMemoryInfoDeviceType_GPU,
                1,
            ),
            (
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
                vec![1],
                ort::OrtMemoryInfoDeviceType_CPU,
                0,
            ),
            (
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                vec![65536],
                ort::OrtMemoryInfoDeviceType_CPU,
                0,
            ),
        ] {
            let fixture = Fixture {
                dtype,
                dims,
                device,
                data: vec![],
                initializer_reads: AtomicUsize::new(0),
                data_reads: AtomicUsize::new(0),
            };
            let tensor = unsafe {
                OutboundGraphReader::read_numeric_metadata(
                    &api,
                    (&fixture as *const Fixture).cast(),
                )
            }
            .unwrap();
            assert!(tensor.is_none());
            assert_eq!(
                fixture.initializer_reads.load(Ordering::Relaxed),
                expected_reads
            );
            assert_eq!(fixture.data_reads.load(Ordering::Relaxed), 0);
        }
        for (dtype, data, expected) in [
            (ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, vec![0, 1], vec![1]),
            (
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                [vec![0], (-3i32).to_ne_bytes().to_vec()].concat(),
                (-3i32).to_le_bytes().to_vec(),
            ),
        ] {
            let fixture = Fixture {
                dtype,
                dims: vec![],
                device: ort::OrtMemoryInfoDeviceType_CPU,
                data,
                initializer_reads: AtomicUsize::new(0),
                data_reads: AtomicUsize::new(0),
            };
            let tensor = unsafe {
                OutboundGraphReader::read_numeric_metadata(
                    &api,
                    (&fixture as *const Fixture).cast(),
                )
            }
            .unwrap()
            .unwrap();
            assert_eq!(fixture.data_reads.load(Ordering::Relaxed), 1);
            drop(fixture);
            assert_eq!(tensor.data.as_slice(), expected);
        }
        let byte_fixture = Fixture {
            dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
            dims: vec![],
            device: ort::OrtMemoryInfoDeviceType_CPU,
            data: vec![0, 15],
            initializer_reads: AtomicUsize::new(0),
            data_reads: AtomicUsize::new(0),
        };
        let byte = unsafe {
            OutboundGraphReader::read_numeric_metadata(
                &api,
                (&byte_fixture as *const Fixture).cast(),
            )
        }
        .unwrap()
        .unwrap();
        assert_eq!(byte.data.as_slice(), &[15]);
        assert_eq!(byte_fixture.data_reads.load(Ordering::Relaxed), 1);
        let fixture = Fixture {
            dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            dims: vec![],
            device: ort::OrtMemoryInfoDeviceType_CPU,
            data: [vec![0], 7.5f32.to_ne_bytes().to_vec()].concat(),
            initializer_reads: AtomicUsize::new(0),
            data_reads: AtomicUsize::new(0),
        };
        let tensor = unsafe {
            OutboundGraphReader::read_numeric_metadata(&api, (&fixture as *const Fixture).cast())
        }
        .unwrap()
        .unwrap();
        assert_eq!(fixture.data_reads.load(Ordering::Relaxed), 1);
        drop(fixture);
        assert_eq!(tensor.data.as_slice(), 7.5f32.to_le_bytes());
    }

    #[test]
    fn compile_metadata_policy_bounds_bytes_rank_and_dtype() {
        let float = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        let int = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        assert_eq!(metadata_layout(float, &[]).unwrap().bytes, 4);
        assert_eq!(
            metadata_layout(ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &[])
                .unwrap()
                .bytes,
            1
        );
        for tag in 0..=64 {
            let dtype = DataType::from_onnx(tag).filter(|dtype| dtype.bit_size() != 0);
            let layout = metadata_layout(tag as _, &[]);
            match dtype {
                Some(dtype) => {
                    let layout = layout.unwrap();
                    assert_eq!(layout.dtype, dtype);
                    assert!(layout.dims.is_empty());
                    assert_eq!(layout.bytes, dtype.storage_bytes(1));
                }
                None => assert!(layout.is_none(), "unsupported scalar tag {tag}"),
            }
        }
        assert_eq!(metadata_layout(int, &[64]).unwrap().bytes, 512);
        assert_eq!(metadata_layout(float, &[1, 1, 1, 128]).unwrap().bytes, 512);
        assert_eq!(metadata_layout(int, &[0]).unwrap().bytes, 0);
        for (dtype, dims) in [
            (float, vec![129]),
            (int, vec![65]),
            (int, vec![-1]),
            (int, vec![i64::MAX, i64::MAX]),
            (float, vec![1; MAX_METADATA_RANK + 1]),
            (ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, vec![1]),
            (ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, vec![1]),
            (ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, vec![1]),
        ] {
            assert!(
                metadata_layout(dtype, &dims).is_none(),
                "dtype={dtype}, dims={dims:?}"
            );
        }
    }

    #[test]
    fn metadata_endianness_preserves_scalar_bits_and_complex_component_order() {
        for (dtype, source, expected) in [
            (DataType::Int32, vec![1, 2, 3, 4], vec![4, 3, 2, 1]),
            (DataType::Float16, vec![1, 2], vec![2, 1]),
            (DataType::Bool, vec![1], vec![1]),
            (DataType::Uint4, vec![0x8f], vec![0x8f]),
            (
                DataType::Complex64,
                vec![1, 2, 3, 4, 5, 6, 7, 8],
                vec![4, 3, 2, 1, 8, 7, 6, 5],
            ),
            (
                DataType::Complex128,
                (0..16).collect(),
                vec![7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8],
            ),
        ] {
            let mut little = source.clone();
            metadata_to_little_endian(dtype, &mut little, false);
            assert_eq!(little, source);
            let mut big = source;
            metadata_to_little_endian(dtype, &mut big, true);
            assert_eq!(big, expected, "{dtype:?}");
        }
    }

    #[test]
    fn ort_filesystem_paths_preserve_native_encoding() {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let raw = [
                b'w' as std::os::raw::c_char,
                0xffu8 as std::os::raw::c_char,
                0,
            ];
            let path = unsafe { read_ort_path(raw.as_ptr()) }.unwrap();
            assert_eq!(path.as_os_str().as_bytes(), &[b'w', 0xff]);
        }
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let raw = [0xd83du16, 0xde00, 0xd800, 0];
            let path = unsafe { read_ort_path(raw.as_ptr()) }.unwrap();
            assert_eq!(path.as_os_str().encode_wide().collect::<Vec<_>>(), raw[..3]);
        }
    }

    #[test]
    fn external_body_weights_keep_owned_file_ranges_without_reading_ort_payloads() {
        use nxrt_ir::{WeightRef, static_shape};
        use std::sync::atomic::{AtomicUsize, Ordering};
        #[cfg(windows)]
        type PathChar = u16;
        #[cfg(not(windows))]
        type PathChar = std::os::raw::c_char;
        fn chars(path: &std::path::Path) -> Vec<PathChar> {
            #[cfg(windows)]
            {
                use std::os::windows::ffi::OsStrExt;
                path.as_os_str().encode_wide().chain([0]).collect()
            }
            #[cfg(not(windows))]
            {
                use std::os::unix::ffi::OsStrExt;
                path.as_os_str()
                    .as_bytes()
                    .iter()
                    .map(|&v| v as PathChar)
                    .chain([0])
                    .collect()
            }
        }
        struct Fixture {
            file: Vec<PathChar>,
            model: Vec<PathChar>,
            offset: i64,
            length: usize,
            releases: AtomicUsize,
            payload_reads: AtomicUsize,
        }
        unsafe extern "C" fn count(
            _: *const ort::OrtGraph,
            out: *mut usize,
        ) -> *mut ort::OrtStatus {
            unsafe {
                *out = 1;
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn initializers(
            graph: *const ort::OrtGraph,
            out: *mut *const ort::OrtValueInfo,
            _: usize,
        ) -> *mut ort::OrtStatus {
            unsafe {
                *out = graph.cast();
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn name(
            _: *const ort::OrtValueInfo,
            out: *mut *const std::os::raw::c_char,
        ) -> *mut ort::OrtStatus {
            unsafe {
                *out = c"bank".as_ptr();
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn info(
            value: *const ort::OrtValueInfo,
            out: *mut *mut ort::OrtExternalInitializerInfo,
        ) -> *mut ort::OrtStatus {
            unsafe {
                *out = value.cast_mut().cast();
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn file(info: *const ort::OrtExternalInitializerInfo) -> *const PathChar {
            unsafe { (*info.cast::<Fixture>()).file.as_ptr() }
        }
        unsafe extern "C" fn model(
            graph: *const ort::OrtGraph,
            out: *mut *const PathChar,
        ) -> *mut ort::OrtStatus {
            unsafe {
                *out = (*graph.cast::<Fixture>()).model.as_ptr();
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn offset(info: *const ort::OrtExternalInitializerInfo) -> i64 {
            unsafe { (*info.cast::<Fixture>()).offset }
        }
        unsafe extern "C" fn length(info: *const ort::OrtExternalInitializerInfo) -> usize {
            unsafe { (*info.cast::<Fixture>()).length }
        }
        unsafe extern "C" fn release(info: *mut ort::OrtExternalInitializerInfo) {
            unsafe {
                (*info.cast::<Fixture>())
                    .releases
                    .fetch_add(1, Ordering::SeqCst);
            }
        }
        unsafe extern "C" fn payload(
            value: *const ort::OrtValueInfo,
            _: *mut *const ort::OrtValue,
        ) -> *mut ort::OrtStatus {
            unsafe {
                (*value.cast::<Fixture>())
                    .payload_reads
                    .fetch_add(1, Ordering::SeqCst);
            }
            ptr::null_mut()
        }
        let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
        api.Graph_GetNumInitializers = Some(count);
        api.Graph_GetInitializers = Some(initializers);
        api.GetValueInfoName = Some(name);
        api.ValueInfo_GetExternalInitializerInfo = Some(info);
        api.ExternalInitializerInfo_GetFilePath = Some(file);
        api.ExternalInitializerInfo_GetFileOffset = Some(offset);
        api.ExternalInitializerInfo_GetByteSize = Some(length);
        api.ReleaseExternalInitializerInfo = Some(release);
        api.Graph_GetModelPath = Some(model);
        api.ValueInfo_GetInitializerValue = Some(payload);
        let root = std::env::temp_dir().join(format!("nxrt-body-external-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("专家.bin");
        let expected: Vec<_> = (0u8..32).collect();
        std::fs::write(&path, [vec![0xaa; 8], expected.clone()].concat()).unwrap();
        let mut fixture = Fixture {
            file: chars(std::path::Path::new("专家.bin")),
            model: chars(&root.join("model.onnx")),
            offset: 8,
            length: 32,
            releases: AtomicUsize::new(0),
            payload_reads: AtomicUsize::new(0),
        };
        let mut body = Graph::new();
        let bank = body.create_named_value("bank", DataType::Uint8, static_shape([4, 8]));
        let output = body.create_value(DataType::Uint8, static_shape([4, 8]));
        body.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(bank)],
            vec![output],
        ));
        body.add_output(output);
        assert!(body.required_outer_names().contains("bank"));
        let values = HashMap::from([("bank".into(), bank)]);
        unsafe {
            OutboundGraphReader::read_initializer_refs(
                &api,
                (&fixture as *const Fixture).cast(),
                &mut body,
                &values,
                &HashSet::new(),
            )
        }
        .unwrap();
        assert!(
            !body.is_initializer(bank),
            "overridable defaults must retain their input semantics"
        );
        assert_eq!(fixture.releases.load(Ordering::SeqCst), 0);
        let constants = HashSet::from(["bank".into()]);
        unsafe {
            OutboundGraphReader::read_initializer_refs(
                &api,
                (&fixture as *const Fixture).cast(),
                &mut body,
                &values,
                &constants,
            )
        }
        .unwrap();
        assert!(
            body.required_outer_names().is_empty(),
            "body-local weights must not masquerade as ancestor captures"
        );
        let weight = &body.initializers()[&bank];
        let WeightRef::External {
            path: imported,
            offset,
            length,
            ..
        } = weight
        else {
            panic!("file-backed initializer");
        };
        assert_eq!((imported, *offset, *length), (&path, 8, 32));
        assert_eq!(fixture.releases.load(Ordering::SeqCst), 1);
        assert_eq!(fixture.payload_reads.load(Ordering::SeqCst), 0);
        let mut store = nxrt_loader::WeightStore::new();
        store.map_external(imported).unwrap();
        assert_eq!(store.bytes(weight).unwrap(), expected);
        drop(store);
        for (offset, length, needle) in [(-1, 32, "nonnegative"), (8, 31, "disagrees")] {
            fixture.offset = offset;
            fixture.length = length;
            let error = unsafe {
                OutboundGraphReader::read_external_initializer_ref(
                    &api,
                    (&fixture as *const Fixture).cast(),
                    (&fixture as *const Fixture).cast(),
                    DataType::Uint8,
                    &[4, 8],
                )
            }
            .unwrap_err();
            assert!(error.contains(needle), "{error}");
        }
        assert_eq!(fixture.releases.load(Ordering::SeqCst), 3);
        fixture.file = chars(std::path::Path::new(""));
        let error = unsafe {
            OutboundGraphReader::read_external_initializer_ref(
                &api,
                (&fixture as *const Fixture).cast(),
                (&fixture as *const Fixture).cast(),
                DataType::Uint8,
                &[4, 8],
            )
        }
        .unwrap_err();
        assert!(error.contains("file path is empty"), "{error}");
        assert_eq!(fixture.releases.load(Ordering::SeqCst), 4);
        assert_eq!(fixture.payload_reads.load(Ordering::SeqCst), 0);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn owned_body_facts_are_scoped_and_preserve_formal_inputs() {
        use nxrt_ir::{TensorData, WeightRef, static_shape};
        for expected in [3f32, 7f32] {
            let mut graph = Graph::new();
            let scale = graph.create_named_value("scale", DataType::Float32, static_shape([]));
            graph.add_input(scale);
            let out = graph.create_value(DataType::Float32, static_shape([]));
            let node = graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(scale)],
                vec![out],
            ));
            graph.add_output(out);
            let reader = OutboundGraphReader {
                graph,
                ort_index_to_node_id: vec![],
                ort_node_ptrs: vec![],
                initializer_metadata: HashMap::from([(
                    "scale".into(),
                    TensorData::from_raw(
                        DataType::Float32,
                        vec![],
                        expected.to_le_bytes().to_vec(),
                    )
                    .into(),
                )]),
                constant_initializer_names: HashSet::from(["scale".into()]),
                absent_output_dtypes: HashMap::new(),
            };
            let body = reader.into_owned_body();
            assert_eq!(body.inputs(), [scale]);
            assert_eq!(body.value(scale).name.as_deref(), Some("scale"));
            assert!(!body.is_constant_initializer(scale));
            let alias = body.node(node).inputs()[0].unwrap();
            assert_ne!(alias, scale);
            let WeightRef::Inline(tensor) = &body.initializers()[&alias] else {
                panic!("owned fact");
            };
            assert_eq!(tensor.data.as_slice(), expected.to_le_bytes());
        }
    }

    #[test]
    fn owned_body_retains_constant_facts_for_whole_moe_matching() {
        use nxrt_ir::{TensorData, WeightRef, dequantize_packed::Format};
        let mut graph =
            nxrt_ort_testkit::routed_moe::fixture_banks(2, 32, 32, [None, Some(Format::Q4_0)])
                .graph;
        let inputs = graph.inputs().to_vec();
        let outputs = graph.outputs().to_vec();
        let mut metadata = HashMap::new();
        for id in graph.nodes().keys().collect::<Vec<_>>() {
            let node = graph.node(id);
            if node.op_type != "Constant" {
                continue;
            }
            let value = node.outputs()[0].unwrap();
            let tensor = match node.attributes.values().next().unwrap() {
                Attribute::Ints(values) => TensorData::from_raw(
                    DataType::Int64,
                    vec![values.len()],
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ),
                Attribute::Float(value) => {
                    TensorData::from_raw(DataType::Float32, vec![], value.to_le_bytes().to_vec())
                }
                Attribute::Tensor(tensor) => tensor.clone(),
                other => panic!("unexpected fixture literal: {other:?}"),
            };
            let name = format!("literal_{}", value.0);
            graph.value_mut(value).set_name(Some(name.clone()));
            metadata.insert(name, Arc::new(tensor));
            graph.remove_node(id);
        }
        let reader = OutboundGraphReader {
            graph,
            initializer_metadata: metadata.clone(),
            ort_index_to_node_id: vec![],
            ort_node_ptrs: vec![],
            constant_initializer_names: metadata.keys().cloned().collect(),
            absent_output_dtypes: HashMap::new(),
        };
        assert_eq!(
            reader.to_ir_graph().inputs(),
            inputs,
            "the callback boundary IDs remain unchanged"
        );
        let body = reader.into_owned_body();
        assert_eq!(body.inputs(), inputs);
        assert_eq!(body.outputs(), outputs);
        body.validate().unwrap();
        assert!(!body.initializers().is_empty());
        for weight in body.initializers().values() {
            let WeightRef::Inline(tensor) = weight else {
                panic!("owned metadata must be inline");
            };
            assert!(
                metadata.values().any(|source| Arc::ptr_eq(source, tensor)),
                "owned subgraphs share immutable metadata payloads"
            );
        }
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let optimized =
            crate::compile_optimizer::optimize(&body, &HashMap::new(), &provider, &[], &[])
                .unwrap();
        assert_eq!(
            optimized.num_nodes(),
            1,
            "body facts must survive the reader for composed affine/packed MoE fusion"
        );
        assert_eq!(
            optimized.nodes().values().next().unwrap().op_type,
            nxrt_ir::routed_moe::OP
        );
    }

    #[test]
    fn rewritten_nodes_do_not_inherit_unrelated_absent_output_types() {
        let mut graph = Graph::new();
        let y = graph.create_value(DataType::Float32, vec![]);
        let mut node = Node::new(NodeId(0), "Original", vec![], vec![y]);
        node.push_output(None);
        let id = graph.insert_node(node);
        let reader = OutboundGraphReader {
            graph,
            ort_index_to_node_id: vec![],
            ort_node_ptrs: vec![],
            initializer_metadata: HashMap::new(),
            constant_initializer_names: HashSet::new(),
            absent_output_dtypes: HashMap::from([((id, 1), DataType::Int64)]),
        };
        let original = reader.graph.node(id);
        assert_eq!(
            reader.absent_output_dtype(original, 1),
            Some(DataType::Int64)
        );
        let mut replacement = original.clone();
        replacement.op_type = "Replacement".into();
        assert_eq!(reader.absent_output_dtype(&replacement, 1), None);
        replacement = original.clone();
        replacement.version = Some(2);
        assert_eq!(reader.absent_output_dtype(&replacement, 1), None);
    }
}
