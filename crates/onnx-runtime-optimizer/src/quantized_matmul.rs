//! Provider-selected lowering of immutable standard affine RHS operands.

use onnx_runtime_ir::packed_arithmetic::{self, ActivationArithmetic};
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
}

type PackedActivation = fn(&str) -> ActivationArithmetic;

struct AffineMatMulWithPackedActivation {
    fusion: AffineMatMulFusion,
    packed_activation: PackedActivation,
}

impl OptimizationPass for AffineMatMulFusion {
    fn name(&self) -> &str {
        "AffineMatMulFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> Result<()> {
        self.run_with_policy(graph, ctx, |_| ActivationArithmetic::Float32)
    }
}

impl OptimizationPass for AffineMatMulWithPackedActivation {
    fn name(&self) -> &str {
        self.fusion.name()
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> Result<()> {
        let policy: PackedActivation = if graph.model_metadata_props.iter().any(|entry| {
            entry.key == packed_arithmetic::MODEL_SOURCE_METADATA_KEY && entry.value == "gguf"
        }) {
            self.packed_activation
        } else {
            |_| ActivationArithmetic::Float32
        };
        self.fusion.run_with_policy(graph, ctx, policy)
    }
}

impl AffineMatMulFusion {
    /// Select packed projection arithmetic for GGUF-tagged graphs only.
    pub fn with_gguf_packed_activation(
        self,
        packed_activation: fn(&str) -> ActivationArithmetic,
    ) -> impl OptimizationPass {
        AffineMatMulWithPackedActivation {
            fusion: self,
            packed_activation,
        }
    }

    fn run_with_policy(
        &self,
        graph: &mut Graph,
        ctx: &PassContext,
        packed_activation: PackedActivation,
    ) -> Result<()> {
        let candidates: Vec<_> = graph
            .nodes
            .iter()
            .filter_map(|(id, node)| {
                (node.is_default_domain() && node.op_type == "MatMul").then_some(id)
            })
            .collect();
        let captured: std::collections::HashSet<_> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        for id in candidates {
            let Ok(pattern) = AffineMatMul::recognize(graph, graph.node(id), &captured) else {
                if let Ok(packed) =
                    PackedMatMul::recognize(graph, graph.node(id), &captured, self.gguf_layout)
                    && self.accepts(packed.k, packed.n, packed.single_row)
                {
                    let arithmetic = packed_activation(&packed.format);
                    lower_gguf(graph, id, packed, arithmetic, ctx, &captured);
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
            fused.domain = "com.microsoft".into();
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
            graph.opset_imports.entry(fused.domain.clone()).or_insert(1);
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
                    && !graph.value(source).is_graph_output
                    && !captured.contains(&source)
                {
                    graph.initializers.remove(&source);
                    graph.gc_value_if_orphan(source);
                }
            }
        }
        Ok(())
    }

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
    arithmetic: ActivationArithmetic,
    ctx: &PassContext,
    captured: &std::collections::HashSet<ValueId>,
) {
    let Some(source) = graph.initializers.get(&p.weight) else {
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
        && !graph.value(p.weight).is_graph_output
        && !graph.value(p.weight).is_graph_input;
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
        graph.initializers.remove(&p.weight).expect("checked above");
    }
    let packed = graph.create_value(DataType::Uint8, static_shape(p.packed_shape));
    graph.set_initializer(packed, weight);
    let mut fused = Node::new(
        NodeId(0),
        "BlockQuantizedMatMul",
        vec![Some(p.activation), Some(packed)],
        vec![p.output],
    );
    fused.domain = onnx_runtime_ir::RUNTIME_DOMAIN.into();
    fused
        .attributes
        .insert("K".into(), Attribute::Int(p.k as i64));
    fused
        .attributes
        .insert("N".into(), Attribute::Int(p.n as i64));
    fused
        .attributes
        .insert("format".into(), Attribute::String(p.format.into_bytes()));
    fused
        .attributes
        .insert(STREAM_DECODED_ROWS.into(), Attribute::Int(1));
    if arithmetic != ActivationArithmetic::Float32 {
        fused.attributes.insert(
            packed_arithmetic::ATTRIBUTE.into(),
            Attribute::String(arithmetic.name().as_bytes().to_vec()),
        );
        fused.attributes.insert(
            "block_layout_version".into(),
            Attribute::Int(arithmetic.layout_version()),
        );
    }
    graph.opset_imports.entry(fused.domain.clone()).or_insert(1);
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
                .initializers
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

    #[test]
    fn packed_rewrite_preserves_original_shared_inline_initializer() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 29);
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
        let original = graph.clone();
        let WeightRef::Inline(source) = original.initializers.get(&weight).unwrap() else {
            panic!("inline fixture");
        };
        let WeightRef::Inline(before) = graph.initializers.get(&weight).unwrap() else {
            panic!("inline fixture");
        };
        assert!(
            Arc::ptr_eq(source, before),
            "graph clone must share the actual immutable source"
        );
        let pass = AffineMatMulFusion {
            single_row_only: false,
            max_columns: usize::MAX,
            gguf_layout: |name| {
                onnx_runtime_ir::dequantize_packed::Format::parse(name).map(|format| format.block())
            },
        }
        .with_gguf_packed_activation(|_| ActivationArithmetic::AutoGgmlQ8_0);
        let mut tagged = graph.clone();
        tagged.model_metadata_props = vec![onnx_runtime_ir::onnx::StringStringEntryProto {
            key: packed_arithmetic::MODEL_SOURCE_METADATA_KEY.into(),
            value: "gguf".into(),
        }]
        .into();
        pass.run(&mut tagged, &PassContext::new()).unwrap();
        assert_eq!(
            ActivationArithmetic::from_node(tagged.node(node)).unwrap(),
            ActivationArithmetic::AutoGgmlQ8_0,
        );
        pass.run(&mut graph, &PassContext::new()).unwrap();
        assert_eq!(
            graph.node(node).op_type,
            "BlockQuantizedMatMul",
            "the real recognizer must select the packed rewrite"
        );
        assert_eq!(
            ActivationArithmetic::from_node(graph.node(node)).unwrap(),
            ActivationArithmetic::Float32,
        );
        let rewritten = graph.node(node).inputs[1].unwrap();
        let WeightRef::Inline(changed) = graph.initializers.get(&rewritten).unwrap() else {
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
}
