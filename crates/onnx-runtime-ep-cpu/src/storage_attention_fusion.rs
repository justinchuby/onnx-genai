//! CPU claim-time lowering of explicit storage/temporary-precision boundaries.

use onnx_runtime_ir::Graph;
use onnx_runtime_ir::graph_rewrite::{OptimizationPass, OptimizerError, PassContext, Result};
use onnx_runtime_ir::pattern::MatchSession;
use onnx_runtime_ir::storage_attention::{KvComputePrecision, Recognition, recognize};

const COMPUTE_ENV: &str = "ONNX_GENAI_ATTENTION_KV_COMPUTE_DTYPE";

pub struct StorageAttentionFusion {
    precision: std::result::Result<KvComputePrecision, String>,
}

impl StorageAttentionFusion {
    pub fn new() -> Self {
        let precision = match std::env::var(COMPUTE_ENV) {
            Ok(value) => parse_precision(&value),
            Err(std::env::VarError::NotPresent) => Ok(KvComputePrecision::Storage),
            Err(std::env::VarError::NotUnicode(value)) => Err(format!(
                "{COMPUTE_ENV}={value:?} is not Unicode; set storage, float32, float16, or bfloat16"
            )),
        };
        Self { precision }
    }

    pub fn with_precision(precision: KvComputePrecision) -> Self {
        Self {
            precision: Ok(precision),
        }
    }
}

impl Default for StorageAttentionFusion {
    fn default() -> Self {
        Self::new()
    }
}

fn parse_precision(value: &str) -> std::result::Result<KvComputePrecision, String> {
    match value {
        "storage" => Ok(KvComputePrecision::Storage),
        "float32" => Ok(KvComputePrecision::Float32),
        "float16" => Ok(KvComputePrecision::Float16),
        "bfloat16" => Ok(KvComputePrecision::BFloat16),
        _ => Err(format!(
            "{COMPUTE_ENV}={value:?} is unsupported; set storage (default), float32, float16, or bfloat16. This CPU policy rounds temporary K/V operands, never queries or persistent histories"
        )),
    }
}

impl OptimizationPass for StorageAttentionFusion {
    fn name(&self) -> &str {
        "CpuStorageAttentionFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> Result<()> {
        let precision = *self
            .precision
            .as_ref()
            .map_err(|reason| OptimizerError::Fusion(format!("{}: {reason}", self.name())))?;
        let regions = {
            let session = MatchSession::new(graph).map_err(|error| {
                OptimizerError::Fusion(format!(
                    "{}: cannot prepare storage-boundary recognition: {error}",
                    self.name()
                ))
            })?;
            let mut regions = Vec::new();
            for (id, _) in graph.nodes().iter() {
                match recognize(graph, &session, id, precision).map_err(|error| {
                    OptimizerError::Fusion(format!(
                        "{}: storage-boundary recognition failed at node {id:?}: {error}",
                        self.name()
                    ))
                })? {
                    Recognition::Matched(region) => regions.push(region),
                    Recognition::NotAttention | Recognition::Declined(_) => {}
                }
            }
            regions
        };
        for region in regions {
            region.apply(graph).map_err(|error| {
                OptimizerError::Fusion(format!(
                    "{}: cannot apply checked storage boundary: {error}; rebuild recognition on the unchanged graph",
                    self.name()
                ))
            })?;
        }
        fold_sliding_window_masks(graph);
        Ok(())
    }
}

/// Fold exact `SlidingWindowMask` subgraphs (`And(Greater(keys, Sub(query, W)),
/// LessOrEqual(keys, query))` over append-order `Range(0..total)` and
/// `Range(past..total)`) feeding an opset-25+ causal `StorageAttention`'s
/// `attn_mask` into native `left_window_size = W - 1`, eliminating O(S * T)
/// mask materialization and per-element mask scans.
fn fold_sliding_window_masks(graph: &mut Graph) {
    use onnx_runtime_ir::storage_attention::{OP, SOURCE_OPSET};
    use onnx_runtime_ir::{Attribute, DataType, NodeId, ValueId, WeightRef};

    fn scalar_i64(graph: &Graph, vid: ValueId) -> Option<i64> {
        if !graph.is_constant_initializer(vid) {
            return None;
        }
        let weight = graph.initializers().get(&vid)?;
        let WeightRef::Inline(data) = weight else {
            return None;
        };
        if data.dtype != DataType::Int64 || data.numel() != 1 || data.data.len() != 8 {
            return None;
        }
        Some(i64::from_le_bytes(data.data[..8].try_into().ok()?))
    }

    fn ints_1(graph: &Graph, vid: ValueId) -> Option<i64> {
        scalar_i64(graph, vid)
    }

    fn is_shape_gather(graph: &Graph, vid: ValueId, target_val: ValueId, axis_idx: i64) -> bool {
        let Some(g_id) = graph.value(vid).producer() else {
            return false;
        };
        let g = graph.node(g_id);
        if !g.is_default_domain() || g.op_type != "Gather" || g.inputs().len() != 2 {
            return false;
        }
        if g.attr("axis").and_then(|a| a.as_int()).unwrap_or(0) != 0 {
            return false;
        }
        let (Some(data), Some(idx)) = (g.inputs()[0], g.inputs()[1]) else {
            return false;
        };
        if scalar_i64(graph, idx) != Some(axis_idx) {
            return false;
        }
        let Some(s_id) = graph.value(data).producer() else {
            return false;
        };
        let s = graph.node(s_id);
        s.is_default_domain()
            && s.op_type == "Shape"
            && s.inputs().first().copied().flatten() == Some(target_val)
            && s.attr("start").is_none()
            && s.attr("end").is_none()
    }

    let candidates: Vec<(NodeId, ValueId, i64)> = graph
        .nodes()
        .iter()
        .filter_map(|(id, node)| {
            if node.domain() != onnx_runtime_ir::RUNTIME_DOMAIN || node.op_type != OP {
                return None;
            }
            let source_opset = node.attr(SOURCE_OPSET)?.as_int()?;
            if source_opset < 25 {
                return None;
            }
            if node.attr("is_causal").and_then(|a| a.as_int()) != Some(1) {
                return None;
            }
            if node.attr("left_window_size").is_some() || node.attr("right_window_size").is_some() {
                return None;
            }
            let q = node.inputs().first().copied().flatten()?;
            let mask = node.inputs().get(3).copied().flatten()?;
            let past_key = node.inputs().get(4).copied().flatten()?;
            let q_rank = graph.value(q).tensor_shape()?.len();
            let q_seq_axis = match q_rank {
                3 => 1i64,
                4 => 2i64,
                _ => return None,
            };

            let and_id = graph.value(mask).producer()?;
            let and_node = graph.node(and_id);
            if !and_node.is_default_domain()
                || and_node.op_type != "And"
                || and_node.inputs().len() != 2
            {
                return None;
            }
            let (a0, a1) = (and_node.inputs()[0]?, and_node.inputs()[1]?);
            let (n0, n1) = (
                graph.node(graph.value(a0).producer()?),
                graph.node(graph.value(a1).producer()?),
            );
            let (gt_node, le_node) = if n0.is_default_domain()
                && n0.op_type == "Greater"
                && n1.is_default_domain()
                && n1.op_type == "LessOrEqual"
            {
                (n0, n1)
            } else if n1.is_default_domain()
                && n1.op_type == "Greater"
                && n0.is_default_domain()
                && n0.op_type == "LessOrEqual"
            {
                (n1, n0)
            } else {
                return None;
            };
            if gt_node.inputs().len() != 2 || le_node.inputs().len() != 2 {
                return None;
            }
            let (keys_gt, lower_val) = (gt_node.inputs()[0]?, gt_node.inputs()[1]?);
            let (keys_le, query_val) = (le_node.inputs()[0]?, le_node.inputs()[1]?);
            if keys_gt != keys_le {
                return None;
            }
            // lower = Sub(query, width)
            let sub_node = graph.node(graph.value(lower_val).producer()?);
            if !sub_node.is_default_domain()
                || sub_node.op_type != "Sub"
                || sub_node.inputs().len() != 2
            {
                return None;
            }
            if sub_node.inputs()[0]? != query_val {
                return None;
            }
            let width = scalar_i64(graph, sub_node.inputs()[1]?)?;
            if width <= 0 {
                return None;
            }
            // query = Unsqueeze(q_range, [1])
            let unsq_node = graph.node(graph.value(query_val).producer()?);
            if !unsq_node.is_default_domain()
                || unsq_node.op_type != "Unsqueeze"
                || unsq_node.inputs().len() != 2
            {
                return None;
            }
            if ints_1(graph, unsq_node.inputs()[1]?) != Some(1) {
                return None;
            }
            let q_range = graph.node(graph.value(unsq_node.inputs()[0]?).producer()?);
            let k_range = graph.node(graph.value(keys_gt).producer()?);
            if !q_range.is_default_domain()
                || q_range.op_type != "Range"
                || q_range.inputs().len() != 3
                || !k_range.is_default_domain()
                || k_range.op_type != "Range"
                || k_range.inputs().len() != 3
            {
                return None;
            }
            // k_range = Range(0, total, 1), q_range = Range(past_len, total, 1)
            if scalar_i64(graph, k_range.inputs()[0]?) != Some(0)
                || scalar_i64(graph, k_range.inputs()[2]?) != Some(1)
                || scalar_i64(graph, q_range.inputs()[2]?) != Some(1)
            {
                return None;
            }
            let total_val = k_range.inputs()[1]?;
            if q_range.inputs()[1]? != total_val {
                return None;
            }
            let past_len_val = q_range.inputs()[0]?;
            if !is_shape_gather(graph, past_len_val, past_key, 2) {
                return None;
            }
            // total = Add(past_len, q_len) (either operand order)
            let add_node = graph.node(graph.value(total_val).producer()?);
            if !add_node.is_default_domain()
                || add_node.op_type != "Add"
                || add_node.inputs().len() != 2
            {
                return None;
            }
            let (add0, add1) = (add_node.inputs()[0]?, add_node.inputs()[1]?);
            let q_len_val = if add0 == past_len_val {
                add1
            } else if add1 == past_len_val {
                add0
            } else {
                return None;
            };
            if !is_shape_gather(graph, q_len_val, q, q_seq_axis) {
                return None;
            }
            Some((id, mask, width - 1))
        })
        .collect();

    if candidates.is_empty() {
        return;
    }
    let mut dead_roots = Vec::with_capacity(candidates.len());
    for (node_id, mask_vid, left_window) in candidates {
        graph.replace_input(node_id, 3, None);
        graph
            .node_mut(node_id)
            .attributes_mut()
            .insert("left_window_size".into(), Attribute::Int(left_window));
        dead_roots.push(mask_vid);
    }
    // Collect all value names referenced in nested subgraphs so lexical
    // captures are never mistaken for dead producers during pruning.
    fn collect_subgraph_names(graph: &Graph, out: &mut std::collections::HashSet<String>) {
        for sub in graph.subgraphs().values() {
            for val in sub.values().values() {
                if let Some(name) = &val.name {
                    out.insert(name.clone());
                }
            }
            collect_subgraph_names(sub, out);
        }
    }
    let mut captured_names = std::collections::HashSet::new();
    collect_subgraph_names(graph, &mut captured_names);

    // Prune any now-unused mask construction nodes (reverse BFS over dead producers).
    // Note: a value shared by two dead consumers (e.g. `k_pos` used by both
    // `Greater` and `LessOrEqual`) must be re-checked after the second consumer
    // is removed, so we rely on `graph.values.get(vid)` rather than a visited set.
    let mut queue = dead_roots;
    while let Some(vid) = queue.pop() {
        let Some(val) = graph.values().get(vid) else {
            continue;
        };
        if graph.outputs().contains(&vid)
            || graph.has_uses(vid)
            || val
                .name
                .as_deref()
                .is_some_and(|n| captured_names.contains(n))
        {
            continue;
        }
        let Some(prod_id) = val.producer() else {
            continue;
        };
        let Some(prod) = graph.try_node(prod_id) else {
            continue;
        };
        if prod.outputs().iter().flatten().any(|&out_id| {
            graph.outputs().contains(&out_id)
                || graph.has_uses(out_id)
                || graph
                    .values()
                    .get(out_id)
                    .and_then(|v| v.name.as_deref())
                    .is_some_and(|n| captured_names.contains(n))
        }) {
            continue;
        }
        let upstream: Vec<ValueId> = prod.inputs().iter().flatten().copied().collect();
        graph.remove_node(prod_id);
        queue.extend(upstream);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporary_precision_policy_rejects_unknown_values_instead_of_defaulting() {
        assert_eq!(
            parse_precision("storage").unwrap(),
            KvComputePrecision::Storage
        );
        assert_eq!(
            parse_precision("float16").unwrap(),
            KvComputePrecision::Float16
        );
        assert_eq!(
            parse_precision("bfloat16").unwrap(),
            KvComputePrecision::BFloat16
        );
        assert_eq!(
            parse_precision("float32").unwrap(),
            KvComputePrecision::Float32
        );
        let error = parse_precision("auto").unwrap_err();
        assert!(error.contains(COMPUTE_ENV) && error.contains("persistent histories"));
        let pass = StorageAttentionFusion {
            precision: Err(error),
        };
        assert!(
            pass.run(&mut Graph::new(), &PassContext::default())
                .unwrap_err()
                .to_string()
                .contains("auto")
        );
    }

    #[test]
    fn fold_sliding_window_masks_rewrites_exact_mask_and_prunes_dead_nodes() {
        use onnx_runtime_ir::storage_attention::{KV_COMPUTE_DTYPE, OP, SOURCE_OPSET};
        use onnx_runtime_ir::{
            Attribute, DataType, Dim, Graph, Node, NodeId, RUNTIME_DOMAIN, TensorData, WeightRef,
        };

        let mut g = Graph::new();
        let s4 = |d: [usize; 4]| d.into_iter().map(Dim::Static).collect::<Vec<_>>();
        let q = g.create_named_value("q", DataType::Float32, s4([1, 4, 8, 16]));
        let k = g.create_named_value("k", DataType::Float16, s4([1, 2, 8, 16]));
        let v = g.create_named_value("v", DataType::Float16, s4([1, 2, 8, 16]));
        let pk = g.create_named_value("past_k", DataType::Float16, s4([1, 2, 16, 16]));
        let pv = g.create_named_value("past_v", DataType::Float16, s4([1, 2, 16, 16]));
        for inp in [q, k, v, pk, pv] {
            g.add_input(inp);
        }

        let add_i64 = |g: &mut Graph, name: &str, vals: &[i64], dims: Vec<usize>| {
            let shape = dims.iter().copied().map(Dim::Static).collect();
            let vid = g.create_named_value(name, DataType::Int64, shape);
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            g.set_initializer(
                vid,
                WeightRef::Inline(TensorData::from_raw(DataType::Int64, dims, bytes).into()),
            );
            vid
        };
        let zero = add_i64(&mut g, "c0", &[0], vec![]);
        let one = add_i64(&mut g, "c1", &[1], vec![]);
        let two = add_i64(&mut g, "c2", &[2], vec![]);
        let width = add_i64(&mut g, "win_w", &[256], vec![]);
        let axis_1 = add_i64(&mut g, "axis_1", &[1], vec![1]);

        let q_shape = g.create_named_value("q_shape", DataType::Int64, vec![]);
        g.insert_node(Node::new(NodeId(0), "Shape", vec![Some(q)], vec![q_shape]));
        let q_len = g.create_named_value("q_len", DataType::Int64, vec![]);
        let gq = g.insert_node(Node::new(
            NodeId(0),
            "Gather",
            vec![Some(q_shape), Some(two)],
            vec![q_len],
        ));
        g.node_mut(gq)
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(0));

        let pk_shape = g.create_named_value("pk_shape", DataType::Int64, vec![]);
        g.insert_node(Node::new(
            NodeId(0),
            "Shape",
            vec![Some(pk)],
            vec![pk_shape],
        ));
        let p_len = g.create_named_value("p_len", DataType::Int64, vec![]);
        let gp = g.insert_node(Node::new(
            NodeId(0),
            "Gather",
            vec![Some(pk_shape), Some(two)],
            vec![p_len],
        ));
        g.node_mut(gp)
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(0));

        let total = g.create_named_value("total", DataType::Int64, vec![]);
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(p_len), Some(q_len)],
            vec![total],
        ));

        let q_pos = g.create_named_value("q_pos", DataType::Int64, vec![]);
        g.insert_node(Node::new(
            NodeId(0),
            "Range",
            vec![Some(p_len), Some(total), Some(one)],
            vec![q_pos],
        ));
        let q_2d = g.create_named_value("q_2d", DataType::Int64, vec![]);
        g.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(q_pos), Some(axis_1)],
            vec![q_2d],
        ));

        let k_pos = g.create_named_value("k_pos", DataType::Int64, vec![]);
        g.insert_node(Node::new(
            NodeId(0),
            "Range",
            vec![Some(zero), Some(total), Some(one)],
            vec![k_pos],
        ));

        let lo_bound = g.create_named_value("lo", DataType::Int64, vec![]);
        g.insert_node(Node::new(
            NodeId(0),
            "Sub",
            vec![Some(q_2d), Some(width)],
            vec![lo_bound],
        ));
        let gt = g.create_named_value("gt", DataType::Bool, vec![]);
        g.insert_node(Node::new(
            NodeId(0),
            "Greater",
            vec![Some(k_pos), Some(lo_bound)],
            vec![gt],
        ));
        let le = g.create_named_value("le", DataType::Bool, vec![]);
        g.insert_node(Node::new(
            NodeId(0),
            "LessOrEqual",
            vec![Some(k_pos), Some(q_2d)],
            vec![le],
        ));
        let mask = g.create_named_value("mask", DataType::Bool, vec![]);
        g.insert_node(Node::new(
            NodeId(0),
            "And",
            vec![Some(gt), Some(le)],
            vec![mask],
        ));

        let y = g.create_named_value("y", DataType::Float32, s4([1, 4, 8, 16]));
        let pr_k = g.create_named_value("present_k", DataType::Float16, vec![]);
        let pr_v = g.create_named_value("present_v", DataType::Float16, vec![]);
        let mut attn_node = Node::new(
            NodeId(0),
            OP,
            vec![Some(q), Some(k), Some(v), Some(mask), Some(pk), Some(pv)],
            vec![y, pr_k, pr_v],
        );
        attn_node.set_domain(RUNTIME_DOMAIN);
        attn_node
            .attributes
            .insert(SOURCE_OPSET.into(), Attribute::Int(25));
        attn_node
            .attributes
            .insert("is_causal".into(), Attribute::Int(1));
        attn_node
            .attributes
            .insert(KV_COMPUTE_DTYPE.into(), Attribute::String("storage".into()));
        let attn = g.insert_node(attn_node);
        for out in [y, pr_k, pr_v] {
            g.add_output(out);
        }

        fold_sliding_window_masks(&mut g);

        let attn_node = g.node(attn);
        assert!(
            attn_node.inputs()[3].is_none(),
            "mask input must be cleared"
        );
        assert!(
            matches!(
                attn_node.attributes.get("left_window_size"),
                Some(Attribute::Int(255))
            ),
            "left_window_size must be width - 1 = 255"
        );
        assert_eq!(
            g.nodes().len(),
            1,
            "all dead SlidingWindowMask nodes must be pruned"
        );
    }
}
