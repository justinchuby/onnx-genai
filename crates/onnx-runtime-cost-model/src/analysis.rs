//! First-principles structural workload analysis over ONNX IR graphs.
//!
//! Uses `onnx_runtime_ir::pattern` (`Pattern` compiled once in `LazyLock` + one
//! shared [`MatchSession`] per immutable graph revision) together with
//! [`onnx_runtime_ir::quantized_matmul::AffineMatMul::recognize`] to classify
//! structural regions (`DequantizeLinear -> [Transpose] -> MatMul`, sparse
//! `Gather`, standard opset-23 `Attention`, dense projections, elementwise/norm)
//! without ad-hoc manual producer-chain chasing or hardcoded model/vendor names
//! (`RULES.md` Rule 2, Rule 10; `.github/skills/onnx-ir-rewriter/SKILL.md`).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::LazyLock;

use onnx_runtime_ir::pattern::{
    BoundaryPolicy, MatchBudgetScope, MatchOptions, MatchSession, Pattern,
};
use onnx_runtime_ir::quantized_matmul::AffineMatMul;
use onnx_runtime_ir::{DataType, Dim, Graph, Node, NodeId, ValueId};

use crate::hardware::QuantizationFormat;
use crate::structure::{ExecutionPhase, KernelStructure, MemoryAccessPattern, WorkloadClass};

/// Minimum table-to-output byte ratio required to classify an indexed lookup
/// as a sparse embedding table rather than a small dense gather.
const SPARSE_LOOKUP_MIN_RATIO: u64 = 8;

/// Minimum table size (64 KiB) to classify an indexed lookup as a high-vocab
/// sparse embedding table.
const SPARSE_LOOKUP_MIN_TABLE_BYTES: u64 = 64 * 1024;

/// Arithmetic-intensity threshold (FLOPs/byte) below which a projection with
/// small effective `M` is structurally classified as decode/memory-bound.
const DECODE_MEMORY_BOUND_AI_THRESHOLD: f64 = 8.0;

// ---- Compile-once declarative ONNX IR patterns -----------------------------

/// Standard opset-21+ blockwise QDQ projection: `DequantizeLinear -> MatMul`.
static QDQ_MATMUL_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_native(
        "(x, w, scale, rest:slots[0:1]) => {
            dq = DequantizeLinear(w, scale, ...rest)
            out = MatMul(x, dq)
            return out
        }",
    )
    .expect("built-in QDQ MatMul pattern must compile; fix its textual definition")
});

/// Standard opset-21+ transposed blockwise QDQ projection:
/// `DequantizeLinear -> Transpose -> MatMul`.
static QDQ_TRANSPOSE_MATMUL_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_native(
        "(x, w, scale, rest:slots[0:1]) => {
            dq = DequantizeLinear(w, scale, ...rest)
            wt = Transpose(dq)
            out = MatMul(x, wt)
            return out
        }",
    )
    .expect("built-in QDQ Transpose MatMul pattern must compile; fix its textual definition")
});

/// Standard ONNX `Gather` table lookup pattern.
static GATHER_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_native(
        "(table, indices) => {
            out = Gather(table, indices)
            return out
        }",
    )
    .expect("built-in Gather pattern must compile; fix its textual definition")
});

/// Standard ONNX opset-23 `Attention` pattern.
static STANDARD_ATTENTION_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_native(
        "(q, k, v, rest:slots[0:*]) => {
            out = Attention(q, k, v, ...rest)
            return out
        }",
    )
    .expect("built-in Attention pattern must compile; fix its textual definition")
});

fn structural_match_options() -> MatchOptions {
    MatchOptions {
        boundary: BoundaryPolicy::Structural,
        budget_scope: MatchBudgetScope::Root,
        ..Default::default()
    }
}

/// A recognized standard opset-21+ quantized projection region
/// (`DequantizeLinear -> [Transpose] -> MatMul`) discovered via declarative
/// [`Pattern`] + [`MatchSession`] and optionally verified by [`AffineMatMul`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QdqProjectionRegion {
    /// Terminal `MatMul` node consuming the dequantized weight.
    pub matmul_node: NodeId,
    /// Upstream `DequantizeLinear` node.
    pub dq_node: NodeId,
    /// Optional `Transpose` node between `DequantizeLinear` and `MatMul`.
    pub transpose_node: Option<NodeId>,
    /// Quantized weight value entering `DequantizeLinear`.
    pub weight_value: ValueId,
    /// Scale value entering `DequantizeLinear`.
    pub scale_value: ValueId,
    /// Quantization format of `weight_value`.
    pub quantization_format: QuantizationFormat,
    /// Storage bytes of the quantized weight + scale initializers.
    pub weight_bytes: u64,
    /// Whether `onnx_runtime_ir::quantized_matmul::AffineMatMul::recognize`
    /// verified exact blockwise affine dot-product eligibility.
    pub affine_verified: bool,
}

impl QdqProjectionRegion {
    /// All member nodes in topological order (`[dq, optional transpose, matmul]`).
    pub fn member_nodes(&self) -> Vec<NodeId> {
        let mut nodes = Vec::with_capacity(3);
        nodes.push(self.dq_node);
        if let Some(t) = self.transpose_node {
            nodes.push(t);
        }
        nodes.push(self.matmul_node);
        nodes
    }
}

/// Complete structural summary of one ONNX IR node under an [`ExecutionPhase`].
#[derive(Clone, Debug, PartialEq)]
pub struct NodeWorkloadAnalysis {
    /// Machine-independent kernel structure (traffic, weights, activations, FLOPs).
    pub structure: KernelStructure,
    /// First-principles workload classification derived from graph properties.
    pub workload_class: WorkloadClass,
    /// Whether any input or output has a symbolic (unresolved) dimension or the
    /// operator produces data-dependent output shapes.
    pub has_dynamic_shapes: bool,
    /// Maximum tensor rank across inputs and outputs.
    pub max_tensor_rank: usize,
    /// Maximum static element count across inputs and outputs, if any static
    /// shapes are known.
    pub max_tensor_elements: Option<u64>,
    /// Initializer [`ValueId`]s directly consumed by this node (deduplicated).
    pub initializer_values: Vec<ValueId>,
    /// Anchor node this helper node should co-locate with (e.g., `DequantizeLinear`
    /// / `Transpose` co-located with their consumer `MatMul` inside a recognized
    /// QDQ projection region so EPs receive the pattern intact for local fusion).
    pub coplacement_anchor: Option<NodeId>,
}

/// Whole-graph structural workload analysis computed from ONE shared
/// [`MatchSession`] per immutable graph revision.
#[derive(Clone, Debug)]
pub struct GraphWorkloadAnalysis {
    /// Per-node structural analysis keyed by [`NodeId`].
    pub nodes: HashMap<NodeId, NodeWorkloadAnalysis>,
    /// Recognized `DequantizeLinear -> [Transpose] -> MatMul` QDQ projection
    /// regions keyed by terminal `MatMul` [`NodeId`].
    pub qdq_projections: HashMap<NodeId, QdqProjectionRegion>,
    /// Nodes recognized as standard ONNX `Gather` table lookups via [`GATHER_PATTERN`].
    pub gather_nodes: HashSet<NodeId>,
    /// Nodes recognized as standard ONNX opset-23 `Attention` via [`STANDARD_ATTENTION_PATTERN`].
    pub standard_attention_nodes: HashSet<NodeId>,
}

impl GraphWorkloadAnalysis {
    /// Analyze every node in `graph` under `phase` using ONE shared
    /// [`MatchSession`] and compile-once declarative IR patterns.
    pub fn analyze(graph: &Graph, phase: ExecutionPhase) -> Self {
        let mut qdq_projections: HashMap<NodeId, QdqProjectionRegion> = HashMap::new();
        let mut helper_to_anchor: HashMap<NodeId, NodeId> = HashMap::new();
        let mut gather_nodes = HashSet::new();
        let mut standard_attention_nodes = HashSet::new();

        if let Ok(session) = MatchSession::new(graph) {
            let opts = structural_match_options();
            let captured_by_subgraphs = collect_lexical_captures(graph);

            for (pattern, has_transpose) in [
                (&*QDQ_TRANSPOSE_MATMUL_PATTERN, true),
                (&*QDQ_MATMUL_PATTERN, false),
            ] {
                if let Ok(matches) = session.find_matches(pattern, opts) {
                    for matched in matches {
                        let Ok(Some(out_v)) = matched.value("out") else {
                            continue;
                        };
                        let Some(matmul_node) = out_v.value().producer() else {
                            continue;
                        };
                        if qdq_projections.contains_key(&matmul_node) {
                            continue;
                        }
                        let Ok(Some(dq_v)) = matched.value("dq") else {
                            continue;
                        };
                        let Some(dq_node) = dq_v.value().producer() else {
                            continue;
                        };
                        let transpose_node = if has_transpose {
                            matched
                                .value("wt")
                                .ok()
                                .flatten()
                                .and_then(|v| v.value().producer())
                        } else {
                            None
                        };
                        let Ok(Some(w_v)) = matched.value("w") else {
                            continue;
                        };
                        let Ok(Some(s_v)) = matched.value("scale") else {
                            continue;
                        };
                        let weight_value = w_v.id();
                        let scale_value = s_v.id();
                        let Some(qfmt) =
                            QuantizationFormat::from_dtype(graph.value(weight_value).dtype())
                        else {
                            continue;
                        };

                        let mut qdq_bytes = 0u64;
                        for vid in [weight_value, scale_value] {
                            if let Some(wref) = graph.initializers().get(&vid) {
                                let elems = wref
                                    .dims()
                                    .iter()
                                    .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
                                qdq_bytes = qdq_bytes
                                    .saturating_add(tensor_storage_bytes(wref.dtype(), elems));
                            }
                        }
                        let affine_verified = AffineMatMul::recognize(
                            graph,
                            graph.node(matmul_node),
                            &captured_by_subgraphs,
                        )
                        .is_ok();

                        if graph.num_uses(dq_v.id()) == 1
                            && !graph.value(dq_v.id()).is_graph_output()
                        {
                            helper_to_anchor.insert(dq_node, matmul_node);
                        }
                        if let Some(t_node) = transpose_node
                            && let Ok(Some(wt_v)) = matched.value("wt")
                            && graph.num_uses(wt_v.id()) == 1
                            && !graph.value(wt_v.id()).is_graph_output()
                        {
                            helper_to_anchor.insert(t_node, matmul_node);
                        }

                        qdq_projections.insert(
                            matmul_node,
                            QdqProjectionRegion {
                                matmul_node,
                                dq_node,
                                transpose_node,
                                weight_value,
                                scale_value,
                                quantization_format: qfmt,
                                weight_bytes: qdq_bytes,
                                affine_verified,
                            },
                        );
                    }
                }
            }

            if let Ok(matches) = session.find_matches(&GATHER_PATTERN, opts) {
                for matched in matches {
                    if let Ok(Some(out_v)) = matched.value("out")
                        && let Some(nid) = out_v.value().producer()
                    {
                        gather_nodes.insert(nid);
                    }
                }
            }

            if let Ok(matches) = session.find_matches(&STANDARD_ATTENTION_PATTERN, opts) {
                for matched in matches {
                    if let Ok(Some(out_v)) = matched.value("out")
                        && let Some(nid) = out_v.value().producer()
                    {
                        standard_attention_nodes.insert(nid);
                    }
                }
            }
        }

        let mut nodes = HashMap::with_capacity(graph.num_nodes());
        for (nid, _) in graph.nodes().iter() {
            let analysis = analyze_node_with_context(
                graph,
                nid,
                phase,
                qdq_projections.get(&nid),
                gather_nodes.contains(&nid),
                standard_attention_nodes.contains(&nid),
                helper_to_anchor.get(&nid).copied(),
            );
            nodes.insert(nid, analysis);
        }

        Self {
            nodes,
            qdq_projections,
            gather_nodes,
            standard_attention_nodes,
        }
    }

    /// Look up the structural analysis for one node.
    pub fn node(&self, node_id: NodeId) -> Option<&NodeWorkloadAnalysis> {
        self.nodes.get(&node_id)
    }
}

/// Analyze an entire graph under `phase` using ONE shared [`MatchSession`] and
/// compile-once declarative IR patterns.
pub fn analyze_graph(graph: &Graph, phase: ExecutionPhase) -> GraphWorkloadAnalysis {
    GraphWorkloadAnalysis::analyze(graph, phase)
}

fn collect_lexical_captures(graph: &Graph) -> HashSet<ValueId> {
    graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect()
}

/// Compute storage bytes for `elements` of `dtype`, respecting sub-byte dtypes
/// (`Int4`, `Uint4`, `Int2`, `Uint2`, `Float4E2M1`).
pub fn tensor_storage_bytes(dtype: DataType, elements: u64) -> u64 {
    let bits = dtype.bit_size() as u64;
    if bits == 0 {
        return 0;
    }
    elements.saturating_mul(bits).div_ceil(8)
}

fn static_elements(dims: &[Dim]) -> Option<u64> {
    if dims.is_empty() {
        return Some(1);
    }
    let mut total = 1u64;
    for dim in dims {
        match dim {
            Dim::Static(n) => total = total.saturating_mul(*n as u64),
            Dim::Symbolic(_) => return None,
        }
    }
    Some(total)
}

/// Resolve tensor element count, substituting `phase.effective_m()` for at most
/// one leading symbolic batch/sequence dimension when estimating phase traffic.
fn phase_estimated_elements(dims: &[Dim], phase: ExecutionPhase) -> Option<u64> {
    if let Some(exact) = static_elements(dims) {
        return Some(exact);
    }
    let m = phase.effective_m()?;
    let mut total = 1u64;
    let mut substituted = false;
    for (idx, dim) in dims.iter().enumerate() {
        match dim {
            Dim::Static(n) => total = total.saturating_mul(*n as u64),
            Dim::Symbolic(_) if !substituted && idx <= 1 => {
                total = total.saturating_mul(m.max(1));
                substituted = true;
            }
            Dim::Symbolic(_) => return None,
        }
    }
    Some(total)
}

fn is_data_dependent_shape_op(node: &Node) -> bool {
    node.is_default_domain()
        && matches!(
            node.op_type.as_str(),
            "NonZero" | "Unique" | "Compress" | "NonMaxSuppression"
        )
}

fn is_projection_op(node: &Node) -> bool {
    matches!(
        node.op_type.as_str(),
        "MatMul"
            | "Gemm"
            | "QLinearMatMul"
            | "MatMulInteger"
            | "FusedMatMul"
            | "MatMulNBits"
            | "AffineMatMul"
            | "QMatMul"
    ) || node.domain() == "pkg.gguf"
}

fn is_attention_op(node: &Node, matched_standard_attention: bool) -> bool {
    matched_standard_attention
        || matches!(
            node.op_type.as_str(),
            "Attention"
                | "MultiHeadAttention"
                | "GroupQueryAttention"
                | "ScaledDotProductAttention"
        )
}

fn is_indexed_lookup_op(node: &Node, matched_gather: bool) -> bool {
    matched_gather
        || (node.is_default_domain()
            && matches!(node.op_type.as_str(), "GatherElements" | "GatherND"))
}

fn is_elementwise_or_norm_op(node: &Node) -> bool {
    node.is_default_domain()
        && matches!(
            node.op_type.as_str(),
            "Add"
                | "Sub"
                | "Mul"
                | "Div"
                | "Relu"
                | "Gelu"
                | "Silu"
                | "Sigmoid"
                | "Tanh"
                | "Sqrt"
                | "Pow"
                | "Exp"
                | "Log"
                | "Neg"
                | "Abs"
                | "Clip"
                | "Cast"
                | "Softmax"
                | "LogSoftmax"
                | "LayerNormalization"
                | "RMSNormalization"
                | "SimplifiedLayerNormalization"
                | "SkipSimplifiedLayerNormalization"
                | "BatchNormalization"
                | "Reshape"
                | "Transpose"
                | "Unsqueeze"
                | "Squeeze"
                | "Concat"
                | "Slice"
                | "Split"
                | "RotaryEmbedding"
                | "DequantizeLinear"
                | "QuantizeLinear"
        )
}

/// Analyze one node in `graph` under `phase` using declarative IR pattern
/// recognition (`Pattern` + `MatchSession` + `AffineMatMul`).
///
/// For whole-graph planning, prefer [`analyze_graph`] so a single
/// [`MatchSession`] is constructed once for the entire graph revision.
pub fn analyze_node(graph: &Graph, node_id: NodeId, phase: ExecutionPhase) -> NodeWorkloadAnalysis {
    let whole = analyze_graph(graph, phase);
    whole.nodes.get(&node_id).cloned().unwrap_or_else(|| {
        analyze_node_with_context(graph, node_id, phase, None, false, false, None)
    })
}

fn analyze_node_with_context(
    graph: &Graph,
    node_id: NodeId,
    phase: ExecutionPhase,
    qdq_region: Option<&QdqProjectionRegion>,
    matched_gather: bool,
    matched_standard_attention: bool,
    coplacement_anchor: Option<NodeId>,
) -> NodeWorkloadAnalysis {
    let node = graph.node(node_id);
    let mut has_dynamic_shapes = is_data_dependent_shape_op(node);
    let mut max_tensor_rank = 0usize;
    let mut max_tensor_elements: Option<u64> = None;

    let mut weight_bytes = 0u64;
    let mut activation_read_bytes = 0u64;
    let mut activation_write_bytes = 0u64;
    let mut initializer_set = BTreeSet::new();
    let mut detected_quant: Option<QuantizationFormat> =
        qdq_region.map(|r| r.quantization_format.clone());
    let mut compute_dtype: Option<DataType> = None;

    for slot in node.inputs().iter().flatten().copied() {
        let val = graph.value(slot);
        let shape = val.shape();
        max_tensor_rank = max_tensor_rank.max(shape.len());
        if shape.iter().any(|d| matches!(d, Dim::Symbolic(_))) {
            has_dynamic_shapes = true;
        }
        if let Some(elems) = static_elements(shape) {
            max_tensor_elements = Some(max_tensor_elements.map_or(elems, |m| m.max(elems)));
        }

        if compute_dtype.is_none() && val.dtype() != DataType::Undefined {
            compute_dtype = Some(val.dtype());
        }
        if detected_quant.is_none()
            && let Some(q) = QuantizationFormat::from_dtype(val.dtype())
            && q.is_quantized()
        {
            detected_quant = Some(q);
        }

        if let Some(weight) = graph.initializers().get(&slot) {
            if initializer_set.insert(slot) {
                let elems = weight
                    .dims()
                    .iter()
                    .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
                weight_bytes =
                    weight_bytes.saturating_add(tensor_storage_bytes(weight.dtype(), elems));
            }
        } else if let Some(elems) = phase_estimated_elements(shape, phase) {
            activation_read_bytes =
                activation_read_bytes.saturating_add(tensor_storage_bytes(val.dtype(), elems));
        }
    }

    for slot in node.outputs().iter().flatten().copied() {
        let val = graph.value(slot);
        let shape = val.shape();
        max_tensor_rank = max_tensor_rank.max(shape.len());
        if shape.iter().any(|d| matches!(d, Dim::Symbolic(_))) {
            has_dynamic_shapes = true;
        }
        if let Some(elems) = static_elements(shape) {
            max_tensor_elements = Some(max_tensor_elements.map_or(elems, |m| m.max(elems)));
        }
        if let Some(elems) = phase_estimated_elements(shape, phase) {
            activation_write_bytes =
                activation_write_bytes.saturating_add(tensor_storage_bytes(val.dtype(), elems));
        }
    }

    if detected_quant.is_none()
        && let Some(dt) = compute_dtype
    {
        detected_quant = QuantizationFormat::from_dtype(dt);
    }

    let activation_bytes = activation_read_bytes.saturating_add(activation_write_bytes);
    let qdq_upstream_weight_bytes = qdq_region.map_or(0, |r| r.weight_bytes);
    let effective_weight_traffic = if weight_bytes > 0 {
        weight_bytes
    } else {
        qdq_upstream_weight_bytes
    };

    // Derive FLOPs, access pattern, effective traffic, and WorkloadClass.
    let (bytes_moved, flops, access_pattern, workload_class) =
        if is_indexed_lookup_op(node, matched_gather) {
            // Sparse table lookup only reads the gathered rows, not the whole table,
            // even though keeping the full table resident on a discrete device costs
            // `weight_bytes` of device memory.
            let gathered_bytes = activation_write_bytes.max(1);
            let sparse_table = effective_weight_traffic >= SPARSE_LOOKUP_MIN_TABLE_BYTES
                && effective_weight_traffic
                    >= gathered_bytes.saturating_mul(SPARSE_LOOKUP_MIN_RATIO);
            let traffic =
                activation_read_bytes.saturating_add(activation_write_bytes.saturating_mul(2));
            let class = if sparse_table {
                WorkloadClass::SparseEmbeddingLookup
            } else if has_dynamic_shapes {
                WorkloadClass::DynamicShapeRegion
            } else {
                WorkloadClass::General
            };
            (
                traffic,
                Some(0),
                if sparse_table {
                    MemoryAccessPattern::SparseIndexed
                } else {
                    MemoryAccessPattern::Elementwise
                },
                class,
            )
        } else if is_attention_op(node, matched_standard_attention) {
            let traffic = effective_weight_traffic.saturating_add(activation_bytes);
            let attn_flops = estimate_attention_flops(graph, node, phase);
            (
                traffic,
                attn_flops,
                MemoryAccessPattern::Attention,
                WorkloadClass::Attention,
            )
        } else if is_projection_op(node) {
            let dims = extract_projection_dims(graph, node, phase);
            let flops =
                dims.map(|(m, k, n)| 2u64.saturating_mul(m).saturating_mul(k).saturating_mul(n));
            let traffic = if effective_weight_traffic > 0 {
                effective_weight_traffic.saturating_add(activation_bytes)
            } else {
                activation_bytes
            };
            let ai = flops.and_then(|f| {
                if traffic > 0 {
                    Some(f as f64 / traffic as f64)
                } else {
                    None
                }
            });
            let m = dims.map(|(m, _, _)| m).or_else(|| phase.effective_m());
            let is_decode_bw_bound = match (m, ai) {
                (Some(m_val), Some(ai_val)) => {
                    m_val <= 4 && ai_val < DECODE_MEMORY_BOUND_AI_THRESHOLD
                }
                (Some(m_val), None) => {
                    m_val <= 4 && effective_weight_traffic > activation_bytes * 4
                }
                (None, Some(ai_val)) => ai_val < DECODE_MEMORY_BOUND_AI_THRESHOLD,
                (None, None) => matches!(phase, ExecutionPhase::Decode { .. }),
            };
            let class = if is_decode_bw_bound {
                WorkloadClass::DecodeMemoryBoundProjection
            } else {
                WorkloadClass::ComputeBoundProjection
            };
            (traffic, flops, MemoryAccessPattern::DenseStreaming, class)
        } else if is_elementwise_or_norm_op(node) {
            let traffic = effective_weight_traffic.saturating_add(activation_bytes);
            let out_elems = node
                .outputs()
                .first()
                .copied()
                .flatten()
                .and_then(|v| phase_estimated_elements(graph.value(v).shape(), phase));
            let class = if has_dynamic_shapes && phase.effective_m().is_none() {
                WorkloadClass::DynamicShapeRegion
            } else {
                WorkloadClass::ElementwiseOrNorm
            };
            (traffic, out_elems, MemoryAccessPattern::Elementwise, class)
        } else {
            let traffic = effective_weight_traffic.saturating_add(activation_bytes);
            let class = if has_dynamic_shapes {
                WorkloadClass::DynamicShapeRegion
            } else {
                WorkloadClass::General
            };
            (traffic, None, MemoryAccessPattern::Unknown, class)
        };

    let mut structure = KernelStructure::from_bytes(bytes_moved)
        .with_weight_bytes(weight_bytes)
        .with_activation_bytes(activation_bytes)
        .with_access_pattern(access_pattern);
    if let Some(f) = flops {
        structure = structure.with_flops(f);
    }
    if let Some(dt) = compute_dtype {
        structure = structure.with_compute_dtype(dt);
    }
    if let Some(q) = detected_quant {
        structure = structure.with_quantization_format(q);
    }

    NodeWorkloadAnalysis {
        structure,
        workload_class,
        has_dynamic_shapes,
        max_tensor_rank,
        max_tensor_elements,
        initializer_values: initializer_set.into_iter().collect(),
        coplacement_anchor,
    }
}

/// Estimate exact scaled dot-product attention FLOPs (`QK^T` + `P*V`):
/// `2 * B * Hq * Sq * Sk * D + 2 * B * Hq * Sq * Sk * Dv`.
///
/// Supports 4D `[B, H, S, D]` and 3D `[B, S, H*D]` layouts (with `q_num_heads`
/// / `kv_num_heads` attributes). Returns `None` whenever key/value sequence
/// length `Sk` or head widths cannot be resolved — never fabricating a
/// constant-multiple estimate that omits `Sk`.
fn estimate_attention_flops(graph: &Graph, node: &Node, phase: ExecutionPhase) -> Option<u64> {
    let q_vid = node.inputs().first().copied().flatten()?;
    let k_vid = node.inputs().get(1).copied().flatten()?;
    let v_vid = node.inputs().get(2).copied().flatten()?;

    let q_shape = graph.value(q_vid).shape();
    let k_shape = graph.value(k_vid).shape();
    let v_shape = graph.value(v_vid).shape();

    let resolve_dim = |dim: &Dim, allow_phase_m: bool| -> Option<u64> {
        match dim {
            Dim::Static(n) => Some(*n as u64),
            Dim::Symbolic(_) if allow_phase_m => phase.effective_m().map(|m| m.max(1)),
            Dim::Symbolic(_) => None,
        }
    };

    let (b, hq, sq, sk, d, dv) = match (q_shape.len(), k_shape.len(), v_shape.len()) {
        // 4D layout: Q [B, Hq, Sq, D], K [B, Hk, Sk, D], V [B, Hk, Sk, Dv]
        (4, 4, 4) => {
            let b = resolve_dim(&q_shape[0], false)?;
            let hq = resolve_dim(&q_shape[1], false)?;
            let sq = resolve_dim(&q_shape[2], true)?;
            let d = resolve_dim(&q_shape[3], false)?;
            let sk = resolve_dim(&k_shape[2], false)?;
            let dv = resolve_dim(&v_shape[3], false)?;
            (b, hq, sq, sk, d, dv)
        }
        // 3D layout: Q [B, Sq, Hq*D], K [B, Sk, Hk*D], V [B, Sk, Hk*Dv]
        (3, 3, 3) => {
            let b = resolve_dim(&q_shape[0], false)?;
            let sq = resolve_dim(&q_shape[1], true)?;
            let q_hidden = resolve_dim(&q_shape[2], false)?;
            let sk = resolve_dim(&k_shape[1], false)?;
            let k_hidden = resolve_dim(&k_shape[2], false)?;
            let v_hidden = resolve_dim(&v_shape[2], false)?;

            let hq = node
                .attributes
                .get("q_num_heads")
                .or_else(|| node.attributes.get("num_heads"))
                .and_then(|a| match a {
                    onnx_runtime_ir::Attribute::Int(v) if *v > 0 => Some(*v as u64),
                    _ => None,
                })?;
            let hk = node
                .attributes
                .get("kv_num_heads")
                .and_then(|a| match a {
                    onnx_runtime_ir::Attribute::Int(v) if *v > 0 => Some(*v as u64),
                    _ => None,
                })
                .unwrap_or(hq);
            if q_hidden % hq != 0 || k_hidden % hk != 0 || v_hidden % hk != 0 {
                return None;
            }
            let d = q_hidden / hq;
            let dv = v_hidden / hk;
            (b, hq, sq, sk, d, dv)
        }
        _ => return None,
    };

    let qk_flops = 2u64
        .saturating_mul(b)
        .saturating_mul(hq)
        .saturating_mul(sq)
        .saturating_mul(sk)
        .saturating_mul(d);
    let pv_flops = 2u64
        .saturating_mul(b)
        .saturating_mul(hq)
        .saturating_mul(sq)
        .saturating_mul(sk)
        .saturating_mul(dv);
    Some(qk_flops.saturating_add(pv_flops))
}

/// Extract `(M, K, N)` for a matrix-multiply-like node when shapes permit.
fn extract_projection_dims(
    graph: &Graph,
    node: &Node,
    phase: ExecutionPhase,
) -> Option<(u64, u64, u64)> {
    let a_vid = node.inputs().first().copied().flatten()?;
    let b_vid = node.inputs().get(1).copied().flatten()?;
    let a_shape = graph.value(a_vid).shape();
    let b_shape = graph.value(b_vid).shape();
    if a_shape.len() < 2 || b_shape.len() < 2 {
        return None;
    }

    let k = match a_shape.last()? {
        Dim::Static(n) => *n as u64,
        Dim::Symbolic(_) => return None,
    };

    let mut m = 1u64;
    let mut resolved_m = true;
    for dim in &a_shape[..a_shape.len() - 1] {
        match dim {
            Dim::Static(n) => m = m.saturating_mul(*n as u64),
            Dim::Symbolic(_) => {
                if let Some(phase_m) = phase.effective_m() {
                    m = m.saturating_mul(phase_m.max(1));
                } else {
                    resolved_m = false;
                }
            }
        }
    }
    if !resolved_m {
        return None;
    }

    let trans_b = node
        .attributes
        .get("transB")
        .and_then(|a| match a {
            onnx_runtime_ir::Attribute::Int(v) => Some(*v != 0),
            _ => None,
        })
        .unwrap_or(false);

    let n = if let Some(out_vid) = node.outputs().first().copied().flatten()
        && let Some(Dim::Static(out_last)) = graph.value(out_vid).shape().last()
    {
        *out_last as u64
    } else if trans_b {
        match b_shape.first()? {
            Dim::Static(n) => *n as u64,
            Dim::Symbolic(_) => return None,
        }
    } else {
        match b_shape.last()? {
            Dim::Static(n) => *n as u64,
            Dim::Symbolic(_) => return None,
        }
    };

    Some((m.max(1), k.max(1), n.max(1)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    fn zero_weight(dtype: DataType, dims: Vec<usize>) -> WeightRef {
        let elems: usize = dims.iter().product();
        let bytes = tensor_storage_bytes(dtype, elems as u64) as usize;
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            dtype,
            dims,
            vec![0u8; bytes],
        )))
    }

    #[test]
    fn classifies_large_gather_as_sparse_embedding_lookup() {
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        // [32000, 128] FP16 table = 8.192 MB; gathering 1 token -> 256 bytes.
        let table = g.create_named_value("embed", DataType::Float16, static_shape([32000, 128]));
        g.set_initializer(table, zero_weight(DataType::Float16, vec![32000, 128]));
        let idx = g.create_named_value("ids", DataType::Int64, static_shape([1, 1]));
        g.add_input(idx);
        let out = g.create_named_value("h", DataType::Float16, static_shape([1, 1, 128]));
        let nid = g.insert_node(Node::new(
            NodeId(0),
            "Gather",
            vec![Some(table), Some(idx)],
            vec![out],
        ));
        g.add_output(out);

        let info = analyze_node(&g, nid, ExecutionPhase::Decode { batch_size: 1 });
        assert_eq!(info.workload_class, WorkloadClass::SparseEmbeddingLookup);
        assert_eq!(
            info.structure.access_pattern,
            MemoryAccessPattern::SparseIndexed
        );
        assert_eq!(info.structure.weight_bytes, 32000 * 128 * 2);
        assert!(info.structure.bytes_moved < 4096);
    }

    #[test]
    fn classifies_projection_as_decode_memory_bound_vs_prefill_compute_bound() {
        let build_mm = |seq: usize| {
            let mut g = Graph::new();
            g.set_opset_import("", 21);
            let x = g.create_named_value("x", DataType::Float16, static_shape([1, seq, 1024]));
            g.add_input(x);
            let w = g.create_named_value("w", DataType::Float16, static_shape([1024, 4096]));
            g.set_initializer(w, zero_weight(DataType::Float16, vec![1024, 4096]));
            let y = g.create_named_value("y", DataType::Float16, static_shape([1, seq, 4096]));
            let nid = g.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(x), Some(w)],
                vec![y],
            ));
            g.add_output(y);
            (g, nid)
        };

        let (g_dec, nid_dec) = build_mm(1);
        let dec = analyze_node(&g_dec, nid_dec, ExecutionPhase::Decode { batch_size: 1 });
        assert_eq!(
            dec.workload_class,
            WorkloadClass::DecodeMemoryBoundProjection
        );
        assert!(dec.structure.arithmetic_intensity().unwrap() < 2.0);

        let (g_pre, nid_pre) = build_mm(64);
        let pre = analyze_node(&g_pre, nid_pre, ExecutionPhase::Prefill { token_count: 64 });
        assert_eq!(pre.workload_class, WorkloadClass::ComputeBoundProjection);
        assert!(pre.structure.arithmetic_intensity().unwrap() > 40.0);
    }

    #[test]
    fn detects_qdq_int4_quantization_format_on_matmul() {
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        let x = g.create_named_value("x", DataType::Float16, static_shape([1, 64, 64]));
        g.add_input(x);
        let qw = g.create_named_value("qw", DataType::Int4, static_shape([64, 64]));
        g.set_initializer(qw, zero_weight(DataType::Int4, vec![64, 64]));
        let sc = g.create_named_value("sc", DataType::Float16, static_shape([2, 64]));
        g.set_initializer(sc, zero_weight(DataType::Float16, vec![2, 64]));
        let dq = g.create_named_value("dq", DataType::Float16, static_shape([64, 64]));
        g.insert_node(Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(qw), Some(sc)],
            vec![dq],
        ));
        let y = g.create_named_value("y", DataType::Float16, static_shape([1, 64, 64]));
        let mm = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(dq)],
            vec![y],
        ));
        g.add_output(y);

        let info = analyze_node(&g, mm, ExecutionPhase::Prefill { token_count: 64 });
        assert_eq!(
            info.structure.quantization_format,
            Some(QuantizationFormat::Int4Block)
        );
        assert_eq!(info.workload_class, WorkloadClass::ComputeBoundProjection);
    }

    #[test]
    fn recognizes_qdq_transpose_matmul_region_via_match_session_and_affine_matmul() {
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        let x = g.create_named_value("x", DataType::Float16, static_shape([1, 64, 64]));
        g.add_input(x);
        let qw = g.create_named_value("qw", DataType::Int4, static_shape([64, 64]));
        g.set_initializer(qw, zero_weight(DataType::Int4, vec![64, 64]));
        let sc = g.create_named_value("sc", DataType::Float16, static_shape([64, 2]));
        g.set_initializer(sc, zero_weight(DataType::Float16, vec![64, 2]));
        let dq_out = g.create_named_value("dq", DataType::Float16, static_shape([64, 64]));
        let mut dq = Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(qw), Some(sc)],
            vec![dq_out],
        );
        dq.attributes
            .insert("axis".into(), onnx_runtime_ir::Attribute::Int(1));
        dq.attributes
            .insert("block_size".into(), onnx_runtime_ir::Attribute::Int(32));
        let dq_id = g.insert_node(dq);

        let wt_out = g.create_named_value("wt", DataType::Float16, static_shape([64, 64]));
        let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(dq_out)], vec![wt_out]);
        tr.attributes
            .insert("perm".into(), onnx_runtime_ir::Attribute::Ints(vec![1, 0]));
        let tr_id = g.insert_node(tr);

        let y = g.create_named_value("y", DataType::Float16, static_shape([1, 64, 64]));
        let mm_id = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(wt_out)],
            vec![y],
        ));
        g.add_output(y);

        let whole = analyze_graph(&g, ExecutionPhase::Prefill { token_count: 64 });
        let region = whole
            .qdq_projections
            .get(&mm_id)
            .expect("MatchSession must recognize QDQ Transpose MatMul region");
        assert_eq!(region.dq_node, dq_id);
        assert_eq!(region.transpose_node, Some(tr_id));
        assert_eq!(region.quantization_format, QuantizationFormat::Int4Block);
        assert!(
            region.affine_verified,
            "AffineMatMul::recognize must verify exact opset-21 blockwise INT4 contract"
        );
        assert_eq!(whole.node(dq_id).unwrap().coplacement_anchor, Some(mm_id));
        assert_eq!(whole.node(tr_id).unwrap().coplacement_anchor, Some(mm_id));
    }

    #[test]
    fn attention_flops_scale_with_kv_seq_len_and_return_none_when_unresolved() {
        let mut g = Graph::new();
        g.set_opset_import("", 23);
        let q = g.create_named_value("q", DataType::Float16, static_shape([1, 4, 16, 64]));
        let k = g.create_named_value("k", DataType::Float16, static_shape([1, 4, 2048, 64]));
        let v = g.create_named_value("v", DataType::Float16, static_shape([1, 4, 2048, 64]));
        g.add_input(q);
        g.add_input(k);
        g.add_input(v);
        let out = g.create_named_value("o", DataType::Float16, static_shape([1, 4, 16, 64]));
        let nid = g.insert_node(Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v)],
            vec![out],
        ));
        g.add_output(out);

        let info = analyze_node(&g, nid, ExecutionPhase::Prefill { token_count: 16 });
        // 2 * B * Hq * Sq * Sk * D + 2 * B * Hq * Sq * Sk * Dv = 4 * 1 * 4 * 16 * 2048 * 64
        let expected = 4u64 * 4 * 16 * 2048 * 64;
        assert_eq!(info.structure.flops, Some(expected));

        // 3D Attention without q_num_heads attribute leaves FLOPs honest None.
        let mut g_unk = Graph::new();
        g_unk.set_opset_import("", 23);
        let q3 = g_unk.create_named_value("q", DataType::Float16, static_shape([1, 16, 256]));
        let k3 = g_unk.create_named_value("k", DataType::Float16, static_shape([1, 2048, 256]));
        let v3 = g_unk.create_named_value("v", DataType::Float16, static_shape([1, 2048, 256]));
        g_unk.add_input(q3);
        g_unk.add_input(k3);
        g_unk.add_input(v3);
        let o3 = g_unk.create_named_value("o", DataType::Float16, static_shape([1, 16, 256]));
        let nid3 = g_unk.insert_node(Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q3), Some(k3), Some(v3)],
            vec![o3],
        ));
        g_unk.add_output(o3);
        let info3 = analyze_node(&g_unk, nid3, ExecutionPhase::Prefill { token_count: 16 });
        assert_eq!(info3.structure.flops, None);
    }
}
