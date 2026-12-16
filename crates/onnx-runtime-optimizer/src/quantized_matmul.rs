//! Provider-selected lowering of immutable standard affine RHS operands.

use onnx_runtime_ir::packed_arithmetic::ActivationArithmetic;
use onnx_runtime_ir::packed_matmul::PackedMatMul;
use onnx_runtime_ir::quantized_matmul::{AffineMatMul, Codes};
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};

use crate::{OptimizationPass, PassContext, Result};

pub const ROUND_AFFINE_WEIGHTS: &str = "_nxrt_round_affine_weights";
pub const STREAM_DECODED_ROWS: &str = "_nxrt_stream_decoded_rows";

pub struct AffineMatMulFusion {
    /// CUDA only uses the packed GEMV when the graph proves one row.
    pub single_row_only: bool,
    pub max_columns: usize,
    pub gguf_layout: fn(&str) -> Option<(usize, usize)>,
    /// Explicit provider-selected packed activation arithmetic for lowered
    /// GGUF projections. None keeps the default float32 arithmetic.
    pub packed_arithmetic: Option<PackedArithmeticPolicy>,
    /// Whether `BlockQuantizedMatMul` on this provider accepts Float16/BFloat16
    /// activations and outputs in addition to Float32.
    pub allow_half_compute: bool,
}

/// A provider's explicit packed activation arithmetic selection.
///
/// `arithmetics` is an ordered preference list. Each lowered projection gets
/// the first listed arithmetic the provider implements for its weight format
/// (for example `[q8_k, q8_0]` selects q8_k for Q4_K/Q6_K weights and q8_0
/// for Q8_0 weights). Formats no listed arithmetic implements keep float32.
/// The selection is stamped on each node as its explicit arithmetic and ABI.
#[derive(Clone, Debug)]
pub struct PackedArithmeticPolicy {
    pub arithmetics: Vec<ActivationArithmetic>,
    /// Whether the claiming provider implements an arithmetic for a GGUF
    /// format string.
    pub implements: fn(ActivationArithmetic, &str) -> bool,
}

impl PackedArithmeticPolicy {
    /// The non-float32 arithmetic this policy selects for `format`, if any.
    pub fn select(&self, format: &str) -> Option<ActivationArithmetic> {
        self.arithmetics.iter().copied().find(|&arithmetic| {
            arithmetic != ActivationArithmetic::Float32 && (self.implements)(arithmetic, format)
        })
    }

    fn stamp_attributes(
        &self,
        attributes: &mut std::collections::HashMap<String, Attribute>,
        format: &str,
    ) {
        if let Some(selected) = self.select(format) {
            stamp_arithmetic_attributes(attributes, selected);
        }
    }
}

fn stamp_arithmetic(node: &mut Node, arithmetic: ActivationArithmetic) {
    stamp_arithmetic_attributes(&mut node.attributes, arithmetic);
}

fn stamp_arithmetic_attributes(
    attributes: &mut std::collections::HashMap<String, Attribute>,
    arithmetic: ActivationArithmetic,
) {
    attributes.insert(
        onnx_runtime_ir::packed_arithmetic::ATTRIBUTE.into(),
        Attribute::String(arithmetic.name().as_bytes().to_vec()),
    );
    attributes.insert(
        onnx_runtime_ir::packed_arithmetic::LAYOUT_ATTRIBUTE.into(),
        Attribute::Int(arithmetic.layout_version()),
    );
}

/// Applies a provider's packed arithmetic policy to grouped selected-bank
/// projections (`PackedGroupedMatMul`, e.g. depthformer codebook heads and
/// packed expert banks). Nodes already declaring an arithmetic, including an
/// explicit float32, are left unchanged.
pub struct PackedGroupedArithmeticStamp {
    pub policy: PackedArithmeticPolicy,
}

impl OptimizationPass for PackedGroupedArithmeticStamp {
    fn name(&self) -> &str {
        "PackedGroupedArithmeticStamp"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> Result<()> {
        for mut node in graph.nodes_mut() {
            if node.domain() != onnx_runtime_ir::RUNTIME_DOMAIN
                || node.op_type != onnx_runtime_ir::quantized_grouped::PACKED_OP
                || node
                    .attributes
                    .contains_key(onnx_runtime_ir::packed_arithmetic::ATTRIBUTE)
                || node.attributes.contains_key("block_layout_version")
            {
                continue;
            }
            let Some(Attribute::String(format)) = node.attributes.get("format") else {
                continue;
            };
            let Ok(format) = String::from_utf8(format.clone()) else {
                continue;
            };
            self.policy.stamp_attributes(node.attributes_mut(), &format);
        }
        Ok(())
    }
}

impl OptimizationPass for AffineMatMulFusion {
    fn name(&self) -> &str {
        "AffineMatMulFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> Result<()> {
        let candidates: Vec<_> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                ((node.is_default_domain() && node.op_type == "MatMul")
                    || onnx_runtime_ir::packed_matmul::is_transposed_gemm(graph, node)
                    || (node.domain() == onnx_runtime_ir::RUNTIME_DOMAIN
                        && node.op_type == onnx_runtime_ir::packed_matmul::OP))
                    .then_some(id)
            })
            .collect();
        let captured: std::collections::HashSet<_> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        for id in candidates {
            if graph.node(id).domain() == onnx_runtime_ir::RUNTIME_DOMAIN
                && graph.node(id).op_type == onnx_runtime_ir::packed_matmul::OP
            {
                if let Ok(packed) = PackedMatMul::recognize_packed_node(
                    graph,
                    graph.node(id),
                    self.gguf_layout,
                    true,
                    self.allow_half_compute,
                ) && self.accepts(packed.k, packed.n, packed.single_row)
                {
                    lower_gguf(
                        graph,
                        id,
                        packed,
                        ctx,
                        &captured,
                        self.packed_arithmetic.as_ref(),
                    );
                }
                continue;
            }
            let Ok(pattern) = AffineMatMul::recognize(graph, graph.node(id), &captured) else {
                if let Ok(packed) =
                    PackedMatMul::recognize(graph, graph.node(id), &captured, self.gguf_layout)
                    && self.accepts(packed.k, packed.n, packed.single_row)
                {
                    lower_gguf(
                        graph,
                        id,
                        packed,
                        ctx,
                        &captured,
                        self.packed_arithmetic.as_ref(),
                    );
                }
                continue;
            };
            if !self.accepts(pattern.k, pattern.n, pattern.single_row)
                || self.single_row_only && pattern.block > i32::MAX as usize
            {
                continue;
            }
            let Ok(repacked) = Repacked::new(graph, ctx, &pattern) else {
                continue;
            };
            let [b, s, z] = repacked.install(graph, &pattern);
            let mut fused = Node::new(
                NodeId(0),
                "MatMulNBits",
                vec![Some(pattern.activation), b, s, z],
                vec![pattern.output],
            );
            fused.set_domain("com.microsoft");
            for (name, value) in [
                ("K", pattern.k as i64),
                ("N", pattern.n as i64),
                ("bits", 4),
                ("block_size", pattern.block as i64),
                ("accuracy_level", 0),
                (ROUND_AFFINE_WEIGHTS, 1),
            ] {
                fused.attributes.insert(name.into(), Attribute::Int(value));
            }
            graph.ensure_opset_import(fused.domain(), 1);
            graph.replace_node(id, fused);
            graph.remove_nodes(&pattern.removed);
            let count = match pattern.codes {
                Codes::Native { .. } => None,
                Codes::Unpacked { count } => Some(count),
            };
            for source in [
                Some(pattern.weight),
                Some(pattern.scale),
                pattern.zero_point,
                count,
            ]
            .into_iter()
            .flatten()
            {
                if !graph.has_uses(source)
                    && !graph.value(source).is_graph_output()
                    && !captured.contains(&source)
                {
                    graph.remove_initializer(source);
                    graph.gc_value_if_orphan(source);
                }
            }
        }
        Ok(())
    }
}

impl AffineMatMulFusion {
    fn accepts(&self, k: usize, n: usize, single_row: bool) -> bool {
        n <= self.max_columns
            && (!self.single_row_only
                || single_row && k <= i32::MAX as usize && n <= i32::MAX as usize)
    }
}

fn lower_gguf(
    graph: &mut Graph,
    id: NodeId,
    p: PackedMatMul,
    ctx: &PassContext,
    captured: &std::collections::HashSet<ValueId>,
    arithmetic: Option<&PackedArithmeticPolicy>,
) {
    let Some(source) = graph.initializers().get(&p.weight) else {
        return;
    };
    if source.dtype() != DataType::Uint8
        || ctx
            .initializer_bytes(source)
            .is_none_or(|b| b.len() != p.packed_shape.iter().product::<usize>())
    {
        return;
    }
    let owned = graph.num_uses(p.weight) == 1
        && !captured.contains(&p.weight)
        && !graph.value(p.weight).is_graph_output()
        && !graph.value(p.weight).is_graph_input();
    // Keep the existing conservative exclusion of non-owned inline operands.
    // Shape COW now shares immutable physical bytes, but this rewrite still
    // requires the same private-source topology proof as before.
    if !owned && matches!(source, WeightRef::Inline(_)) {
        return;
    }
    let mut weight = source.clone();
    match &mut weight {
        WeightRef::Unresolved { .. } => return,
        WeightRef::Inline(t) => std::sync::Arc::make_mut(t).dims = p.packed_shape.to_vec(),
        WeightRef::External { dims, .. } => *dims = p.packed_shape.to_vec(),
    }
    if owned {
        graph.remove_initializer(p.weight).expect("checked above");
    }
    let packed = graph.create_value(DataType::Uint8, static_shape(p.packed_shape));
    graph.set_initializer(packed, weight);
    let mut fused = Node::new(
        NodeId(0),
        "BlockQuantizedMatMul",
        vec![Some(p.activation), Some(packed)],
        vec![p.output],
    );
    fused.name = graph.node(id).name.clone();
    fused.set_domain(onnx_runtime_ir::RUNTIME_DOMAIN);
    fused
        .attributes
        .insert("K".into(), Attribute::Int(p.k as i64));
    fused
        .attributes
        .insert("N".into(), Attribute::Int(p.n as i64));
    match p.declared_arithmetic {
        // The source declaration is authoritative; the kernel factory
        // refuses an arithmetic it does not implement for this format.
        Some(declared) => stamp_arithmetic(&mut fused, declared),
        None => {
            if let Some(selected) = arithmetic.and_then(|policy| policy.select(&p.format)) {
                stamp_arithmetic(&mut fused, selected);
            }
        }
    }
    fused
        .attributes
        .insert("format".into(), Attribute::String(p.format.into_bytes()));
    fused
        .attributes
        .insert(STREAM_DECODED_ROWS.into(), Attribute::Int(1));
    graph.ensure_opset_import(fused.domain(), 1);
    graph.replace_node(id, fused);
    graph.remove_nodes(&p.removed);
    if owned {
        graph.gc_value_if_orphan(p.weight);
    }
}

struct Repacked {
    weight: Vec<u8>,
    scales: Vec<u8>,
    zero_points: Option<Vec<u8>>,
}

impl Repacked {
    fn new(
        graph: &Graph,
        ctx: &PassContext,
        p: &AffineMatMul,
    ) -> std::result::Result<Self, &'static str> {
        let bytes = |id| {
            if !graph.is_constant_initializer(id) {
                return Err("packed operands must be immutable dense initializers");
            }
            graph
                .initializers()
                .get(&id)
                .and_then(|w| ctx.initializer_bytes(w))
                .ok_or("could not resolve packed initializer bytes")
        };
        let weight_src = bytes(p.weight)?;
        let scale_src = bytes(p.scale)?;
        let zp_src = p.zero_point.map(bytes).transpose()?;
        let blocks = p.k.div_ceil(p.block);
        let scale_count = p.n.checked_mul(blocks).ok_or("scale shape overflow")?;
        let weight_count = p.n.checked_mul(p.k).ok_or("weight shape overflow")?;
        let (src_len, sign_bias, unpacked) = match p.codes {
            Codes::Native { signed } => {
                (weight_count.div_ceil(2), if signed { 8 } else { 0 }, false)
            }
            Codes::Unpacked { count } => {
                let count =
                    <[u8; 8]>::try_from(bytes(count)?).map_err(|_| "invalid Unpack count")?;
                if usize::try_from(i64::from_le_bytes(count)).ok() != Some(p.k) {
                    return Err("Unpack count must equal logical K");
                }
                (
                    p.n.checked_mul(p.k.div_ceil(2))
                        .ok_or("packed shape overflow")?,
                    0,
                    true,
                )
            }
        };
        let scale_len = scale_count
            .checked_mul(4)
            .ok_or("scale byte size overflow")?;
        if weight_src.len() != src_len
            || scale_src.len() != scale_len
            || zp_src.is_some_and(|z| {
                z.len()
                    != if unpacked {
                        scale_count
                    } else {
                        scale_count.div_ceil(2)
                    }
            })
        {
            return Err("initializer byte length disagrees with weight/parameter shape");
        }
        // All conversions are a permutation and/or a bias of integer codes;
        // no real-valued weight is ever constructed. Check scale values before
        // bypassing standalone CPU DequantizeLinear's range validation.
        if scale_src.as_chunks::<4>().0.iter().any(|s| {
            let s = f32::from_le_bytes(*s);
            !s.is_finite() || s <= 0.0
        }) || zp_src.is_some_and(|z| unpacked && z.iter().any(|&x| x > 15))
        {
            return Err(
                "scales must be finite and positive; Unpack zero points must fit four bits",
            );
        }
        let row_bytes = blocks
            .checked_mul(p.block / 2)
            .ok_or("packed row overflow")?;
        let weight_len =
            p.n.checked_mul(row_bytes)
                .ok_or("packed RHS byte size overflow")?;
        if weight_len > isize::MAX as usize {
            return Err("packed RHS exceeds addressable size");
        }
        let mut weight = vec![0; weight_len];
        let mut scales = vec![0; scale_len];
        // MatMulNBits defaults to 8, whereas ONNX DequantizeLinear defaults to 0.
        let zp_row = blocks.div_ceil(2);
        let mut zero_points = (zp_src.is_some() || sign_bias == 0).then(|| vec![0; p.n * zp_row]);
        let get_nibble = |bytes: &[u8], i| (bytes[i / 2] >> ((i % 2) * 4)) & 15;
        for n in 0..p.n {
            for k in 0..p.k {
                let q = if unpacked {
                    let byte = if p.transposed {
                        n * p.k.div_ceil(2) + k / 2
                    } else {
                        (k / 2) * p.n + n
                    };
                    (weight_src[byte] >> ((k % 2) * 4)) & 15
                } else {
                    get_nibble(
                        weight_src,
                        if p.transposed {
                            n * p.k + k
                        } else {
                            k * p.n + n
                        },
                    )
                } ^ sign_bias;
                weight[n * row_bytes + k / 2] |= q << ((k % 2) * 4);
            }
            for b in 0..blocks {
                let src = if p.transposed {
                    n * blocks + b
                } else {
                    b * p.n + n
                };
                let dst = n * blocks + b;
                scales[dst * 4..dst * 4 + 4].copy_from_slice(&scale_src[src * 4..src * 4 + 4]);
                if let (Some(z), Some(out)) = (zp_src, &mut zero_points) {
                    let code = if unpacked {
                        z[src]
                    } else {
                        get_nibble(z, src) ^ sign_bias
                    };
                    out[n * zp_row + b / 2] |= code << ((b % 2) * 4);
                }
            }
        }
        Ok(Self {
            weight,
            scales,
            zero_points,
        })
    }

    fn install(self, graph: &mut Graph, p: &AffineMatMul) -> [Option<ValueId>; 3] {
        let mut make = |dtype, shape: Vec<usize>, raw| {
            let value = graph.create_value(dtype, static_shape(shape.iter().copied()));
            graph.set_initializer(
                value,
                WeightRef::Inline(TensorData::from_raw(dtype, shape, raw).into()),
            );
            Some(value)
        };
        let blocks = p.k.div_ceil(p.block);
        [
            make(DataType::Uint8, vec![p.n, blocks, p.block / 2], self.weight),
            make(DataType::Float32, vec![p.n, blocks], self.scales),
            self.zero_points
                .and_then(|z| make(DataType::Uint8, vec![p.n, blocks.div_ceil(2)], z)),
        ]
    }
}

#[cfg(test)]
mod ownership_tests {
    use super::*;
    use std::sync::Arc;

    fn q8_0_packed_matmul() -> (Graph, NodeId, ValueId, Vec<u8>) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let input = graph.create_named_value("input", DataType::Float32, static_shape([1, 32]));
        let weight = graph.create_named_value("packed", DataType::Uint8, static_shape([68]));
        let decoded = graph.create_named_value("decoded", DataType::Float32, static_shape([2, 32]));
        let rhs = graph.create_named_value("rhs", DataType::Float32, static_shape([32, 2]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 2]));
        graph.add_input(input);
        graph.add_output(output);
        let mut payload = vec![0_u8; 68];
        payload[1] = 0x3c;
        payload[35] = 0x3c; // two valid Q8_0 unit-scale blocks
        graph.set_initializer(
            weight,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Uint8, vec![68], payload.clone()).into(),
            ),
        );
        let mut dq = Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(weight)],
            vec![decoded],
        );
        dq.attributes
            .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
        dq.attributes
            .insert("shape".into(), Attribute::Ints(vec![2, 32]));
        graph.insert_node(dq);
        let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(decoded)], vec![rhs]);
        transpose
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        graph.insert_node(transpose);
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(input), Some(rhs)],
            vec![output],
        ));
        (graph, node, weight, payload)
    }

    fn lower(graph: &mut Graph, packed_arithmetic: Option<PackedArithmeticPolicy>) {
        AffineMatMulFusion {
            single_row_only: false,
            max_columns: usize::MAX,
            gguf_layout: |name| {
                onnx_runtime_ir::dequantize_packed::Format::parse(name).map(|format| format.block())
            },
            packed_arithmetic,
            allow_half_compute: true,
        }
        .run(graph, &PassContext::new())
        .unwrap();
    }

    #[test]
    fn packed_rewrite_applies_explicit_arithmetic_only_where_implemented() {
        for (implemented, expected) in [(true, Some(3)), (false, None)] {
            let (mut graph, node, _, _) = q8_0_packed_matmul();
            lower(
                &mut graph,
                Some(PackedArithmeticPolicy {
                    arithmetics: vec![ActivationArithmetic::Q8K],
                    implements: if implemented {
                        |arithmetic, format| {
                            arithmetic == ActivationArithmetic::Q8K && format == "gguf:q8_0"
                        }
                    } else {
                        |_, _| false
                    },
                }),
            );
            let node = graph.node(node);
            assert_eq!(node.op_type, "BlockQuantizedMatMul");
            assert_eq!(
                node.attr("block_layout_version")
                    .and_then(Attribute::as_int),
                expected
            );
            assert_eq!(
                ActivationArithmetic::from_node(node).unwrap(),
                if implemented {
                    ActivationArithmetic::Q8K
                } else {
                    ActivationArithmetic::Float32
                }
            );
        }
    }

    #[test]
    fn composite_policy_selects_first_arithmetic_implementing_each_format() {
        // Q8_0 weights: q8_k is listed first but does not implement Q8_0,
        // so the node gets its own declared q8_0 arithmetic and ABI tag.
        let implements = |arithmetic, format: &str| match arithmetic {
            ActivationArithmetic::Q8K => format == "gguf:q4_k",
            ActivationArithmetic::Q8_0 => format == "gguf:q8_0",
            ActivationArithmetic::Float32 => true,
        };
        let policy = PackedArithmeticPolicy {
            arithmetics: vec![ActivationArithmetic::Q8K, ActivationArithmetic::Q8_0],
            implements,
        };
        assert_eq!(policy.select("gguf:q4_k"), Some(ActivationArithmetic::Q8K));
        assert_eq!(policy.select("gguf:q8_0"), Some(ActivationArithmetic::Q8_0));
        assert_eq!(policy.select("gguf:q5_k"), None);
        let (mut graph, node, _, _) = q8_0_packed_matmul();
        lower(&mut graph, Some(policy));
        let node = graph.node(node);
        assert_eq!(
            ActivationArithmetic::from_node(node).unwrap(),
            ActivationArithmetic::Q8_0
        );
        assert_eq!(
            node.attr("block_layout_version")
                .and_then(Attribute::as_int),
            Some(2)
        );
    }

    #[test]
    fn source_arithmetic_declaration_is_carried_and_overrides_policy() {
        let policy = PackedArithmeticPolicy {
            arithmetics: vec![ActivationArithmetic::Q8_0],
            implements: |arithmetic, format| {
                arithmetic == ActivationArithmetic::Q8_0 && format == "gguf:q8_0"
            },
        };
        for (declared, version, policy, expected) in [
            ("q8_0", Some(2), None, Some(ActivationArithmetic::Q8_0)),
            (
                "float32",
                None,
                Some(policy.clone()),
                Some(ActivationArithmetic::Float32),
            ),
            // A malformed declaration is refused by the recognizer: the decode
            // stays unfused and placement validation reports it.
            ("q8_0", None, Some(policy.clone()), None),
        ] {
            let (mut graph, node, _, _) = q8_0_packed_matmul();
            let dq = graph
                .nodes()
                .iter()
                .find(|(_, n)| n.op_type == "DequantizePacked")
                .map(|(id, _)| id)
                .unwrap();
            let mut dq_node = graph.node_mut(dq);
            let attributes = dq_node.attributes_mut();
            attributes.insert(
                onnx_runtime_ir::packed_arithmetic::ATTRIBUTE.into(),
                Attribute::String(declared.into()),
            );
            if let Some(version) = version {
                attributes.insert(
                    onnx_runtime_ir::packed_arithmetic::LAYOUT_ATTRIBUTE.into(),
                    Attribute::Int(version),
                );
            }
            lower(&mut graph, policy);
            let node = graph.node(node);
            match expected {
                Some(expected) => {
                    assert_eq!(node.op_type, "BlockQuantizedMatMul");
                    assert_eq!(ActivationArithmetic::from_node(node).unwrap(), expected);
                    assert_eq!(
                        node.attr(onnx_runtime_ir::packed_arithmetic::LAYOUT_ATTRIBUTE)
                            .and_then(Attribute::as_int),
                        Some(expected.layout_version())
                    );
                }
                None => {
                    assert_eq!(node.op_type, "MatMul");
                    let error = onnx_runtime_ir::dequantize_packed::validate_claim(
                        graph.node(dq),
                        &[],
                        &[],
                    )
                    .unwrap_err();
                    assert!(error.contains("block_layout_version"), "{error}");
                }
            }
        }
        let (graph, _, _, _) = q8_0_packed_matmul();
        let mut dq = graph
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == "DequantizePacked")
            .map(|(_, n)| n.clone())
            .unwrap();
        dq.attributes.insert(
            onnx_runtime_ir::packed_arithmetic::ATTRIBUTE.into(),
            Attribute::String(b"q8_0".to_vec()),
        );
        dq.attributes.insert(
            onnx_runtime_ir::packed_arithmetic::LAYOUT_ATTRIBUTE.into(),
            Attribute::Int(2),
        );
        let error = onnx_runtime_ir::dequantize_packed::validate_claim(&dq, &[], &[]).unwrap_err();
        assert!(error.contains("not fused"), "{error}");
    }

    #[test]
    fn grouped_stamp_applies_policy_only_to_undeclared_packed_grouped_nodes() {
        let implements = |arithmetic, format: &str| match arithmetic {
            ActivationArithmetic::Q8K => format == "gguf:q4_k",
            ActivationArithmetic::Q8_0 => format == "gguf:q8_0",
            ActivationArithmetic::Float32 => true,
        };
        let mut graph = Graph::new();
        let mut ids = Vec::new();
        for (format, declared) in [
            ("gguf:q8_0", None),
            ("gguf:q4_k", None),
            ("gguf:q5_k", None),
            ("gguf:q8_0", Some("float32")),
        ] {
            let mut node = Node::new(
                NodeId(0),
                onnx_runtime_ir::quantized_grouped::PACKED_OP,
                vec![],
                vec![],
            );
            node.set_domain(onnx_runtime_ir::RUNTIME_DOMAIN);
            node.attributes
                .insert("format".into(), Attribute::String(format.into()));
            if let Some(declared) = declared {
                node.attributes.insert(
                    onnx_runtime_ir::packed_arithmetic::ATTRIBUTE.into(),
                    Attribute::String(declared.into()),
                );
            }
            ids.push(graph.insert_node(node));
        }
        PackedGroupedArithmeticStamp {
            policy: PackedArithmeticPolicy {
                arithmetics: vec![ActivationArithmetic::Q8K, ActivationArithmetic::Q8_0],
                implements,
            },
        }
        .run(&mut graph, &PassContext::new())
        .unwrap();
        let stamped: Vec<_> = ids
            .iter()
            .map(|&id| {
                let node = graph.node(id);
                (
                    node.attr(onnx_runtime_ir::packed_arithmetic::ATTRIBUTE)
                        .and_then(|v| v.as_str())
                        .map(str::to_owned),
                    node.attr("block_layout_version")
                        .and_then(Attribute::as_int),
                )
            })
            .collect();
        assert_eq!(
            stamped,
            [
                (Some("q8_0".to_owned()), Some(2)),
                (Some("q8_k".to_owned()), Some(3)),
                (None, None),
                (Some("float32".to_owned()), None),
            ]
        );
    }

    #[test]
    fn packed_rewrite_preserves_original_shared_inline_initializer() {
        let (mut graph, node, weight, payload) = q8_0_packed_matmul();
        let original = graph.clone();
        let WeightRef::Inline(source) = original.initializers().get(&weight).unwrap() else {
            panic!("inline fixture");
        };
        let WeightRef::Inline(before) = graph.initializers().get(&weight).unwrap() else {
            panic!("inline fixture");
        };
        assert!(
            Arc::ptr_eq(source, before),
            "graph clone must share the actual immutable source"
        );
        lower(&mut graph, None);
        assert_eq!(
            graph.node(node).op_type,
            "BlockQuantizedMatMul",
            "the real recognizer must select the packed rewrite"
        );
        let rewritten = graph.node(node).inputs()[1].unwrap();
        let WeightRef::Inline(changed) = graph.initializers().get(&rewritten).unwrap() else {
            panic!("inline rewrite");
        };
        assert_eq!(source.dims, vec![68]);
        assert_eq!(source.data, payload);
        assert_eq!(changed.dims, vec![2, 1, 34]);
        assert_eq!(changed.data, source.data);
        assert_eq!(
            changed.data.as_ptr(),
            source.data.as_ptr(),
            "shape-only COW must retain the immutable physical payload"
        );
        assert!(
            !Arc::ptr_eq(source, changed),
            "descriptor mutation must COW instead of altering the original source"
        );
        assert_eq!(original.node(node).op_type, "MatMul");
    }

    #[test]
    fn lowers_specialized_packed_matmul_node_preserving_name_and_dtype_gate() {
        let make_graph = |input_dtype: DataType, output_dtype: DataType| {
            let mut graph = Graph::new();
            graph.set_opset_import(onnx_runtime_ir::RUNTIME_DOMAIN, 1);
            let x = graph.create_named_value("x", input_dtype, static_shape([4, 32]));
            graph.add_input(x);
            let w = graph.create_named_value("w", DataType::Uint8, static_shape([68]));
            graph.set_initializer(
                w,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Uint8,
                    vec![68],
                    vec![0; 68],
                ))),
            );
            let y = graph.create_named_value("y", output_dtype, static_shape([4, 2]));
            let mut node = Node::new(
                NodeId(0),
                onnx_runtime_ir::packed_matmul::OP,
                vec![Some(x), Some(w)],
                vec![y],
            );
            node.set_domain(onnx_runtime_ir::RUNTIME_DOMAIN);
            node.name = "model/layers.0/self_attn/q_proj/PackedMatMul".into();
            node.attributes
                .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
            node.attributes
                .insert("shape".into(), Attribute::Ints(vec![2, 32]));
            if output_dtype != DataType::Float32 {
                node.attributes.insert(
                    "output_dtype".into(),
                    Attribute::Int(i64::from(output_dtype.to_onnx())),
                );
            }
            let id = graph.insert_node(node);
            graph.add_output(y);
            (graph, id)
        };

        let (mut f32_graph, f32_id) = make_graph(DataType::Float32, DataType::Float32);
        let policy = PackedArithmeticPolicy {
            arithmetics: vec![ActivationArithmetic::Q8_0],
            implements: |a, f| a == ActivationArithmetic::Q8_0 && f == "gguf:q8_0",
        };
        lower(&mut f32_graph, Some(policy));
        let lowered = f32_graph.node(f32_id);
        assert_eq!(lowered.op_type, "BlockQuantizedMatMul");
        assert_eq!(lowered.name, "model/layers.0/self_attn/q_proj/PackedMatMul");
        assert_eq!(
            ActivationArithmetic::from_node(lowered).unwrap(),
            ActivationArithmetic::Q8_0
        );

        let (mut f16_graph, f16_id) = make_graph(DataType::Float16, DataType::Float16);
        AffineMatMulFusion {
            single_row_only: false,
            max_columns: usize::MAX,
            gguf_layout: |name| {
                onnx_runtime_ir::dequantize_packed::Format::parse(name).map(|f| f.block())
            },
            packed_arithmetic: None,
            allow_half_compute: false,
        }
        .run(&mut f16_graph, &PassContext::new())
        .unwrap();
        assert_eq!(
            f16_graph.node(f16_id).op_type,
            onnx_runtime_ir::packed_matmul::OP,
            "providers disallowing half compute must leave Float16 PackedMatMul untouched"
        );
        lower(&mut f16_graph, None);
        assert_eq!(f16_graph.node(f16_id).op_type, "BlockQuantizedMatMul");

        let (mut mixed_graph, mixed_id) = make_graph(DataType::Float16, DataType::Float32);
        lower(&mut mixed_graph, None);
        assert_eq!(
            mixed_graph.node(mixed_id).op_type,
            onnx_runtime_ir::packed_matmul::OP,
            "mixed input/output dtype PackedMatMul must not lower to same-dtype BlockQuantizedMatMul"
        );
    }
}
