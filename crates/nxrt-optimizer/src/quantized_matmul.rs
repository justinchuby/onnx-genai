//! Provider-selected lowering of immutable standard affine RHS operands.

use nxrt_ir::packed_arithmetic::ActivationArithmetic;
use nxrt_ir::packed_matmul::PackedMatMul;
use nxrt_ir::quantized_matmul::{AffineMatMul, Codes};
use nxrt_ir::{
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
}

/// Explicit opt-in packed activation arithmetic for lowered GGUF projections,
/// read by each provider when its pass list is built.
///
/// Unset or `float32` keeps the default float32 arithmetic. The value may be
/// one arithmetic or an ordered comma-separated composite such as `q8_k,q8_0`:
/// each projection gets the first listed arithmetic the claiming provider
/// implements for its weight format, and formats none implement keep float32.
/// The selection is graph numerical semantics and can change outputs; see
/// `docs/quantization/PACKED_ACTIVATION_ARITHMETIC.md`.
pub const PACKED_ACTIVATION_ARITHMETIC_ENV: &str = "NXRT_PACKED_ACTIVATION_ARITHMETIC";

/// Fails graph optimization with an invalid packed-arithmetic policy value, so
/// a misspelled opt-in cannot silently run the default arithmetic.
pub struct InvalidPackedArithmeticPolicy(pub String);

impl OptimizationPass for InvalidPackedArithmeticPolicy {
    fn name(&self) -> &str {
        "InvalidPackedArithmeticPolicy"
    }

    fn run(&self, _graph: &mut Graph, _ctx: &PassContext) -> Result<()> {
        Err(nxrt_ir::graph_rewrite::OptimizerError::Fusion(
            self.0.clone(),
        ))
    }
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

    /// Parse an explicit [`PACKED_ACTIVATION_ARITHMETIC_ENV`] value for a
    /// provider whose kernels are described by `implements`.
    ///
    /// Unset or `float32` keeps the default float32 arithmetic (`Ok(None)`).
    /// Otherwise the value is one integer arithmetic or an ordered
    /// comma-separated list of distinct ones such as `q8_k,q8_0`. Errors name
    /// the variable, the rejected item and the accepted values so a misspelled
    /// opt-in can never silently run the default arithmetic.
    pub fn parse(
        value: Option<&std::ffi::OsStr>,
        implements: fn(ActivationArithmetic, &str) -> bool,
    ) -> std::result::Result<Option<Self>, String> {
        let Some(value) = value else {
            return Ok(None);
        };
        let remedy = "set 'float32' (default), 'q8_k', 'q8_0', or an ordered comma-separated list of distinct integer arithmetics such as 'q8_k,q8_0', or unset it";
        let text = value.to_str().ok_or_else(|| {
            format!("{PACKED_ACTIVATION_ARITHMETIC_ENV}={value:?} is not UTF-8; {remedy}")
        })?;
        if text == "float32" {
            return Ok(None);
        }
        let mut arithmetics = Vec::new();
        for item in text.split(',') {
            let arithmetic = ActivationArithmetic::parse(item)
                .filter(|arithmetic| *arithmetic != ActivationArithmetic::Float32)
                .ok_or_else(|| {
                    format!(
                        "{PACKED_ACTIVATION_ARITHMETIC_ENV}={text:?}: {item:?} is not an integer packed activation arithmetic (float32 is only valid alone); {remedy}"
                    )
                })?;
            if arithmetics.contains(&arithmetic) {
                return Err(format!(
                    "{PACKED_ACTIVATION_ARITHMETIC_ENV}={text:?} lists '{}' more than once; {remedy}",
                    arithmetic.name()
                ));
            }
            arithmetics.push(arithmetic);
        }
        Ok(Some(Self {
            arithmetics,
            implements,
        }))
    }

    /// Read [`PACKED_ACTIVATION_ARITHMETIC_ENV`] once for a provider's pass
    /// list. See [`Self::parse`].
    pub fn from_env(
        implements: fn(ActivationArithmetic, &str) -> bool,
    ) -> std::result::Result<Option<Self>, String> {
        Self::parse(
            std::env::var_os(PACKED_ACTIVATION_ARITHMETIC_ENV).as_deref(),
            implements,
        )
    }

    /// Stamp the selected arithmetic and its ABI tag onto a lowered projection's
    /// attributes; formats the policy does not select stay float32.
    pub fn stamp_attributes(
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
        nxrt_ir::packed_arithmetic::ATTRIBUTE.into(),
        Attribute::String(arithmetic.name().as_bytes().to_vec()),
    );
    attributes.insert(
        nxrt_ir::packed_arithmetic::LAYOUT_ATTRIBUTE.into(),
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
            if node.domain() != nxrt_ir::RUNTIME_DOMAIN
                || node.op_type != nxrt_ir::quantized_grouped::PACKED_OP
                || node
                    .attributes
                    .contains_key(nxrt_ir::packed_arithmetic::ATTRIBUTE)
                || node.attributes.contains_key("block_layout_version")
            {
                continue;
            }
            // Grouped banks name their format through packed metadata, which
            // accepts only canonical names; a dense-only alias is never stamped.
            let Ok(metadata) = nxrt_ir::dequantize_packed::Metadata::from_node(&node) else {
                continue;
            };
            let format = metadata.format().name().to_owned();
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
                (node.is_default_domain() && node.op_type == "MatMul"
                    || nxrt_ir::packed_matmul::is_transposed_gemm(graph, node)
                    || (node.domain() == nxrt_ir::gguf_functions::DOMAIN
                        && node.op_type == nxrt_ir::gguf_functions::PACKED_MUL_MAT))
                    .then_some(id)
            })
            .collect();
        let captured: std::collections::HashSet<_> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        for id in candidates {
            let Ok(pattern) = AffineMatMul::recognize(graph, graph.node(id), &captured) else {
                let node = graph.node(id);
                let packed = if node.domain() == nxrt_ir::gguf_functions::DOMAIN
                    && node.op_type == nxrt_ir::gguf_functions::PACKED_MUL_MAT
                {
                    PackedMatMul::recognize_verified_gguf(graph, node, self.gguf_layout)
                } else {
                    PackedMatMul::recognize(graph, node, &captured, self.gguf_layout)
                };
                if let Ok(packed) = packed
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
            if pattern.bits != 4
                || pattern.compute_dtype != DataType::Float32
                || !self.accepts(pattern.k, pattern.n, pattern.single_row)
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
    // Keep the existing conservative exclusion of non-owned inline operands for
    // raw decoded chains; verified `pkg.gguf::MulMat` calls (`p.removed.is_empty()`)
    // share immutable inline payload bytes via descriptor COW while retaining the
    // original initializer until all uses are rewritten.
    if !owned && !p.removed.is_empty() && matches!(source, WeightRef::Inline(_)) {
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
    fused.set_domain(nxrt_ir::RUNTIME_DOMAIN);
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
                nxrt_ir::dequantize_packed::Format::parse(name).map(|format| format.block())
            },
            packed_arithmetic,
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
                nxrt_ir::packed_arithmetic::ATTRIBUTE.into(),
                Attribute::String(declared.into()),
            );
            if let Some(version) = version {
                attributes.insert(
                    nxrt_ir::packed_arithmetic::LAYOUT_ATTRIBUTE.into(),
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
                        node.attr(nxrt_ir::packed_arithmetic::LAYOUT_ATTRIBUTE)
                            .and_then(Attribute::as_int),
                        Some(expected.layout_version())
                    );
                }
                None => {
                    assert_eq!(node.op_type, "MatMul");
                    let error =
                        nxrt_ir::dequantize_packed::validate_claim(graph.node(dq), &[], &[])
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
            nxrt_ir::packed_arithmetic::ATTRIBUTE.into(),
            Attribute::String(b"q8_0".to_vec()),
        );
        dq.attributes.insert(
            nxrt_ir::packed_arithmetic::LAYOUT_ATTRIBUTE.into(),
            Attribute::Int(2),
        );
        let error = nxrt_ir::dequantize_packed::validate_claim(&dq, &[], &[]).unwrap_err();
        assert!(error.contains("not fused"), "{error}");
    }

    #[test]
    fn grouped_stamp_applies_policy_only_to_undeclared_packed_grouped_nodes() {
        let implements = |arithmetic, format: &str| match arithmetic {
            ActivationArithmetic::Q8K => format == "gguf:q4_k",
            ActivationArithmetic::Q8_0 => format == "gguf:q8_0" || format == "q8_0",
            ActivationArithmetic::Float32 => true,
        };
        let mut graph = Graph::new();
        let mut ids = Vec::new();
        for (format, declared) in [
            ("gguf:q8_0", None),
            ("gguf:q4_k", None),
            ("gguf:q5_k", None),
            ("gguf:q8_0", Some("float32")),
            // Dense-only alias: not a grouped bank format, so never stamped.
            ("q8_0", None),
        ] {
            let mut node = Node::new(
                NodeId(0),
                nxrt_ir::quantized_grouped::PACKED_OP,
                vec![],
                vec![],
            );
            node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
            node.attributes
                .insert("format".into(), Attribute::String(format.into()));
            node.attributes
                .insert("shape".into(), Attribute::Ints(vec![4, 8, 256]));
            if let Some(declared) = declared {
                node.attributes.insert(
                    nxrt_ir::packed_arithmetic::ATTRIBUTE.into(),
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
                    node.attr(nxrt_ir::packed_arithmetic::ATTRIBUTE)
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
                (None, None),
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

    fn canonical_packed_mul_mat_body(
        format: nxrt_ir::dequantize_packed::Format,
        n: usize,
        k: usize,
    ) -> Graph {
        let mut body = Graph::new();
        body.set_opset_import(String::new(), 29);
        let x_in = body.create_named_value("X", DataType::Float32, vec![]);
        let w_in = body.create_named_value("W", DataType::Uint8, vec![]);
        body.add_input(x_in);
        body.add_input(w_in);
        let decoded = body.create_named_value("decoded", DataType::Float32, static_shape([n, k]));
        let transposed =
            body.create_named_value("transposed", DataType::Float32, static_shape([k, n]));
        let y_out = body.create_named_value("Y", DataType::Float32, vec![]);
        body.add_output(y_out);

        let mut dq = Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(w_in)],
            vec![decoded],
        );
        dq.attributes.insert(
            "format".into(),
            Attribute::String(format.name().as_bytes().to_vec()),
        );
        dq.attributes
            .insert("shape".into(), Attribute::Ints(vec![n as i64, k as i64]));
        body.insert_node(dq);

        let mut tr = Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(decoded)],
            vec![transposed],
        );
        tr.attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        body.insert_node(tr);

        body.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x_in), Some(transposed)],
            vec![y_out],
        ));
        body
    }

    #[test]
    fn affine_matmul_fusion_lowers_verified_pkg_gguf_mul_mat_and_refuses_tampered() {
        let format = nxrt_ir::dequantize_packed::Format::Q8_0;
        let payload = vec![0x3Cu8; 68];
        let mut graph = Graph::new();
        graph.ir_version = Some(10);
        graph.set_opset_import(String::new(), 29);
        graph.set_opset_import(
            nxrt_ir::gguf_functions::DOMAIN,
            nxrt_ir::gguf_functions::VERSION as u64,
        );
        let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 32]));
        let w = graph.create_named_value("w", DataType::Uint8, static_shape([68]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
        graph.add_input(x);
        graph.add_output(y);
        graph.set_initializer(
            w,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Uint8,
                vec![68],
                payload,
            ))),
        );
        let func = nxrt_ir::gguf_functions::packed_mul_mat_typed(
            format,
            2,
            32,
            DataType::Float32,
            DataType::Float32,
        )
        .unwrap();
        let key = nxrt_ir::ModelFunctionKey::from_function(&func);
        let mut call = Node::new(
            NodeId(0),
            func.name.as_str(),
            vec![Some(x), Some(w)],
            vec![y],
        );
        call.set_domain(func.domain.clone());
        call.overload = func.overload.clone();
        call.version = Some(nxrt_ir::gguf_functions::VERSION);
        let call_id = graph.insert_node(call);
        graph.model_functions.insert(
            key.clone(),
            nxrt_ir::ModelFunction {
                declaration: func.clone(),
                body: canonical_packed_mul_mat_body(format, 2, 32),
            },
        );
        graph.refresh_model_function_specializations();

        // Tampered declaration must NOT be fused into BlockQuantizedMatMul.
        let mut tampered_decl = graph.clone();
        tampered_decl
            .model_functions
            .get_mut(&key)
            .unwrap()
            .declaration
            .node
            .clear();
        lower(&mut tampered_decl, None);
        assert_eq!(
            tampered_decl.node(call_id).op_type,
            nxrt_ir::gguf_functions::PACKED_MUL_MAT
        );

        // Tampered body must NOT be fused into BlockQuantizedMatMul.
        let mut tampered_body = graph.clone();
        tampered_body.model_functions.get_mut(&key).unwrap().body = Graph::new();
        lower(&mut tampered_body, None);
        assert_eq!(
            tampered_body.node(call_id).op_type,
            nxrt_ir::gguf_functions::PACKED_MUL_MAT
        );

        // Shared inline packed weight across two verified projections must lower both
        // while sharing the immutable backing byte buffer.
        let mut shared = graph.clone();
        let x2 = shared.create_named_value("x2", DataType::Float32, static_shape([1, 32]));
        let y2 = shared.create_named_value("y2", DataType::Float32, static_shape([1, 2]));
        shared.add_input(x2);
        shared.add_output(y2);
        let mut call2 = Node::new(
            NodeId(0),
            func.name.as_str(),
            vec![Some(x2), Some(w)],
            vec![y2],
        );
        call2.set_domain(func.domain.clone());
        call2.overload = func.overload.clone();
        call2.version = Some(nxrt_ir::gguf_functions::VERSION);
        let call2_id = shared.insert_node(call2);
        shared.refresh_model_function_specializations();
        lower(&mut shared, None);
        assert_eq!(shared.node(call_id).op_type, "BlockQuantizedMatMul");
        assert_eq!(shared.node(call2_id).op_type, "BlockQuantizedMatMul");
        let w1 = shared.node(call_id).inputs()[1].unwrap();
        let w2 = shared.node(call2_id).inputs()[1].unwrap();
        let WeightRef::Inline(d1) = shared.initializers().get(&w1).unwrap() else {
            panic!("expected inline weight 1");
        };
        let WeightRef::Inline(d2) = shared.initializers().get(&w2).unwrap() else {
            panic!("expected inline weight 2");
        };
        assert_eq!(d1.dims, vec![2, 1, 34]);
        assert_eq!(d2.dims, vec![2, 1, 34]);
        assert_eq!(d1.data.as_ptr(), d2.data.as_ptr());

        // Verified declaration lowers cleanly to streamed BlockQuantizedMatMul.
        lower(&mut graph, None);
        let fused = graph.node(call_id);
        assert_eq!(fused.domain(), nxrt_ir::RUNTIME_DOMAIN);
        assert_eq!(fused.op_type, "BlockQuantizedMatMul");
        assert_eq!(
            fused.attr(STREAM_DECODED_ROWS).and_then(Attribute::as_int),
            Some(1)
        );
        assert_eq!(fused.attr("K").and_then(Attribute::as_int), Some(32));
        assert_eq!(fused.attr("N").and_then(Attribute::as_int), Some(2));
        let packed_w = fused.inputs()[1].unwrap();
        assert_eq!(graph.initializers()[&packed_w].dims(), [2, 1, 34]);
    }
}
