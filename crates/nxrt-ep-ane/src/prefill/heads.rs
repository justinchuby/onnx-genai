//! Fold a private head-major to token-major permutation into the input write.
use super::*;
use nxrt_ir::{Dim, NodeId, TensorData, ValueId, WeightRef, static_shape};

pub(super) const HEADS: &str = "input_heads";

struct Pattern {
    reshape: NodeId,
    transpose: NodeId,
    source: ValueId,
    shape: ValueId,
    heads: i64,
    k: i64,
}

pub(super) fn private(g: &Graph, id: ValueId, op: &str) -> Option<NodeId> {
    let producer = g.value(id).producer()?;
    let n = g.node(producer);
    (g.num_uses(id) == 1
        && !g.outputs().contains(&id)
        && g.value(id).dtype() == DataType::Float32
        && n.is_default_domain()
        && n.op_type == op
        && n.overload.is_empty()
        && n.outputs() == [Some(id)]
        && !n.has_runtime_artifact())
    .then_some(producer)
}

fn pattern(g: &Graph, n: &Node) -> Option<Pattern> {
    if n.op_type != residual::LINEAR || n.attr(HEADS).is_some() {
        return None;
    }
    let input = n.inputs()[0]?;
    let reshape = private(g, input, "Reshape")?;
    let view = g.node(reshape);
    let [Some(ordered), Some(shape)] = view.inputs() else {
        return None;
    };
    let WeightRef::Inline(target) = g.initializer(*shape)? else {
        return None;
    };
    if g.effective_opset(view)? < 5
        || !g.is_constant_initializer(*shape)
        || target.dtype != DataType::Int64
        || target.dims != [3]
        || !view.attributes.is_empty()
        || target.data.as_slice() != bytemuck::cast_slice::<i64, u8>(&[0, 0, -1])
    {
        return None;
    }
    let transpose = private(g, *ordered, "Transpose")?;
    let tr = g.node(transpose);
    let [Some(source)] = tr.inputs() else {
        return None;
    };
    let [b, Dim::Static(h), s, Dim::Static(d)] = g.value(*source).shape() else {
        return None;
    };
    let width = h.checked_mul(*d)?;
    let k = i64::try_from(width).ok()?;
    if *h < 2
        || *d == 0
        || n.attr("K")?.as_int()? != k
        || g.value(*source).dtype() != DataType::Float32
        || tr.attributes.len() != 1
        || tr.attr("perm")?.as_ints()? != [0, 2, 1, 3]
        || g.value(*ordered).shape() != [*b, *s, Dim::Static(*h), Dim::Static(*d)]
        || g.value(input).shape() != [*b, *s, Dim::Static(width)]
    {
        return None;
    }
    Some(Pattern {
        reshape,
        transpose,
        source: *source,
        shape: *shape,
        heads: *h as i64,
        k,
    })
}

pub(super) fn fold(g: &mut Graph, id: NodeId, profile: Profile, allow_attention: bool) {
    let Some(p) = pattern(g, g.node(id)) else {
        return;
    };
    let mut fused = g.node(id).clone();
    fused
        .attributes
        .insert(HEADS.into(), Attribute::Int(p.heads));
    if !profile.can_accelerate_group(g, &fused) {
        return;
    }
    // Preserve the logical [B,S,K] shape with a view of the original [B,H,S,D]
    // storage. Only this private consumer interprets the head-major bytes.
    let target = g.create_value(DataType::Int64, static_shape([3]));
    g.set_initializer(
        target,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![3],
            [0i64, -1, p.k]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        ))),
    );
    let attention = allow_attention
        .then(|| context::match_input(g, p.source, &mut fused))
        .flatten();
    g.replace_input(p.reshape, 0, Some(attention.map_or(p.source, |(_, q)| q)));
    g.replace_input(p.reshape, 1, Some(target));
    g.remove_node(p.transpose);
    if let Some((id, _)) = attention {
        g.remove_node(id);
        g.gc_value_if_orphan(p.source);
    }
    g.gc_value_if_orphan(p.shape);
    g.replace_node(id, fused);
}

#[derive(Clone, Copy)]
pub(super) struct Heads {
    pub rows: usize,
    pub width: usize,
    sequence: usize,
    heads: usize,
    pub(super) dim: usize,
}

impl Heads {
    pub fn compile(n: &Node, shapes: &[Vec<usize>]) -> Result<Option<Self>> {
        let Some(attr) = n.attr(HEADS) else {
            return Ok(None);
        };
        let invalid = || {
            error(
                "invalid head-major projection. Expected [batch, sequence, K] and an integer head count",
            )
        };
        let [b, s, k] = shapes.first().ok_or_else(invalid)?.as_slice() else {
            return Err(invalid());
        };
        if n.op_type != residual::LINEAR {
            return Err(invalid());
        }
        Self::new(*b, *s, *k, attr.as_int().ok_or_else(invalid)?)
    }

    pub fn new(b: usize, s: usize, k: usize, count: i64) -> Result<Option<Self>> {
        let layout = Self::checked(b, s, k, count)?;
        Ok((s > 1 && layout.heads > 1).then_some(layout))
    }

    pub(super) fn checked(b: usize, s: usize, k: usize, count: i64) -> Result<Self> {
        let invalid = || {
            error(
                "invalid head geometry. Use nonzero axes and a head count dividing the projection width",
            )
        };
        let heads = usize::try_from(count).map_err(|_| invalid())?;
        if b == 0 || s == 0 || k == 0 || heads == 0 || !k.is_multiple_of(heads) {
            return Err(invalid());
        }
        let rows = b.checked_mul(s).ok_or_else(invalid)?;
        rows.checked_mul(k)
            .and_then(|v| v.checked_mul(4))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(invalid)?;
        Ok(Self {
            rows,
            width: k,
            sequence: s,
            heads,
            dim: k / heads,
        })
    }

    pub fn validate(self, shape: &[usize]) -> Result<()> {
        if shape != [self.rows / self.sequence, self.sequence, self.width] {
            return Err(error(
                "head-major projection shape changed. Rebuild for the current batch and sequence",
            ));
        }
        Ok(())
    }

    pub fn write(self, src: &[f32], start: usize, dst: &mut [f32]) -> Result<()> {
        self.pack(src, start, dst.len(), |offset, data| {
            dst[offset..offset + data.len()].copy_from_slice(data)
        })
    }

    pub fn pack(
        self,
        src: &[f32],
        start: usize,
        len: usize,
        mut emit: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        self.visit(src.len(), start, len, |row, offset, dim| {
            emit(row, &src[offset..offset + dim])
        })
    }

    // Offsets in the token-major tile and the full head-major tensor.
    pub fn visit(
        self,
        total: usize,
        start: usize,
        len: usize,
        mut emit: impl FnMut(usize, usize, usize),
    ) -> Result<()> {
        if total != self.rows * self.width
            || !len.is_multiple_of(self.width)
            || start > self.rows
            || len / self.width > self.rows - start
        {
            return Err(error(
                "head-major projection tile exceeds prepared rows. Rebuild for the current activation shape",
            ));
        }
        for i in 0..len / self.width {
            let token = start + i;
            let b = token / self.sequence;
            let s = token % self.sequence;
            for h in 0..self.heads {
                let offset = ((b * self.heads + h) * self.sequence + s) * self.dim;
                emit(i * self.width + h * self.dim, offset, self.dim);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::graph_rewrite::PassContext;

    #[derive(Clone, Copy, PartialEq)]
    enum Case {
        Private,
        Masked,
        VisibleContext,
        Scaled,
        VisibleTranspose,
        SharedView,
        WrongPermutation,
        DifferentShape,
        TooCostly,
    }

    #[test]
    fn only_private_admitted_head_permutations_fold_into_residual_projection() {
        use Case::*;
        for case in [
            Private,
            Masked,
            VisibleContext,
            Scaled,
            VisibleTranspose,
            SharedView,
            WrongPermutation,
            DifferentShape,
            TooCostly,
        ] {
            let mut g = Graph::new();
            g.set_opset_import("", 23);
            g.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
            let x = g.create_value(DataType::Float32, static_shape([2, 4, 4, 8]));
            let skip = g.create_value(DataType::Float32, static_shape([2, 4, 32]));
            let mut source = x;
            if matches!(case, Masked | VisibleContext | Scaled) {
                let q = g.create_value(DataType::Float32, static_shape([2, 4, 4, 8]));
                let k = g.create_value(DataType::Float32, static_shape([2, 2, 16, 8]));
                let v = g.create_value(DataType::Float32, static_shape([2, 2, 16, 8]));
                let m = g.create_value(DataType::Bool, static_shape([4, 16]));
                for input in [q, k, v, m] {
                    g.add_input(input);
                }
                let mut att = Node::new(
                    NodeId(0),
                    "Attention",
                    vec![Some(q), Some(k), Some(v), Some(m)],
                    vec![x],
                );
                att.attributes.insert("is_causal".into(), Attribute::Int(0));
                if case == Scaled {
                    att.attributes
                        .insert("scale".into(), Attribute::Float(0.25));
                }
                g.insert_node(att);
                if case == VisibleContext {
                    g.add_output(x);
                }
                if case == Masked {
                    source = q;
                }
            } else {
                g.add_input(x);
            }
            g.add_input(skip);
            let ordered = g.create_value(DataType::Float32, static_shape([2, 4, 4, 8]));
            let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(x)], vec![ordered]);
            let perm = if case == WrongPermutation {
                vec![0, 1, 2, 3]
            } else {
                vec![0, 2, 1, 3]
            };
            tr.attributes.insert("perm".into(), Attribute::Ints(perm));
            g.insert_node(tr);
            if case == VisibleTranspose {
                g.add_output(ordered);
            }
            let shape = g.create_value(DataType::Int64, static_shape([3]));
            let dims = if case == DifferentShape {
                [2i64, 4, 32]
            } else {
                [0, 0, -1]
            };
            g.set_initializer(
                shape,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![3],
                    bytemuck::cast_slice(&dims).to_vec(),
                ))),
            );
            let view = g.create_value(DataType::Float32, static_shape([2, 4, 32]));
            let reshape = g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(ordered), Some(shape)],
                vec![view],
            ));
            if case == SharedView {
                let copy = g.create_value(DataType::Float32, static_shape([2, 4, 32]));
                g.insert_node(Node::new(
                    NodeId(0),
                    "Identity",
                    vec![Some(view)],
                    vec![copy],
                ));
                g.add_output(copy);
            }
            let w = g.create_value(DataType::Uint8, static_shape([32, 1, 18]));
            g.set_initializer(
                w,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Uint8,
                    vec![32, 1, 18],
                    vec![0; 32 * 18],
                ))),
            );
            let y = g.create_value(DataType::Float32, static_shape([2, 4, 32]));
            let z = g.create_value(DataType::Float32, static_shape([2, 4, 32]));
            let mut n = Node::new(
                NodeId(0),
                "BlockQuantizedMatMul",
                vec![Some(view), Some(w)],
                vec![y],
            )
            .with_domain(nxrt_ir::RUNTIME_DOMAIN);
            for key in ["K", "N"] {
                n.attributes.insert(key.into(), Attribute::Int(32));
            }
            n.attributes
                .insert("format".into(), Attribute::String(b"gguf:q4_0".to_vec()));
            let id = g.insert_node(n);
            g.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(skip), Some(y)],
                vec![z],
            ));
            g.add_output(z);
            residual::Fuse {
                profile: Profile {
                    linear_prefill: true,
                    host_gflops: 1.,
                    dispatch_us: if case == TooCostly { 1e9 } else { 0.01 },
                    ..super::super::tests::profile()
                },
                packed: None,
                direct_normalization: true,
            }
            .run(&mut g, &PassContext::new())
            .unwrap();
            g.validate().unwrap();
            let fused = matches!(case, Private | Masked | VisibleContext | Scaled);
            assert_eq!(g.node(id).attr(context::OPSET).is_some(), case == Masked);
            assert_eq!(
                g.node(id).inputs().len(),
                if case == Masked { 6 } else { 3 }
            );
            assert_eq!(
                g.nodes().iter().any(|(_, n)| n.op_type == "Attention"),
                matches!(case, VisibleContext | Scaled)
            );
            assert!(residual::plain(g.node(id)).attr(context::OPSET).is_none());
            assert_eq!(g.node(id).op_type, residual::LINEAR);
            assert_eq!(
                g.node(id).attr(HEADS).and_then(Attribute::as_int),
                fused.then_some(4)
            );
            assert_eq!(
                g.node(reshape).inputs()[0],
                Some(if fused { source } else { ordered })
            );
            assert_eq!(
                g.nodes().iter().any(|(_, n)| n.op_type == "Transpose"),
                !fused
            );
            assert!(residual::plain(g.node(id)).attr(HEADS).is_none());
            if fused {
                let target = g.node(reshape).inputs()[1].unwrap();
                let WeightRef::Inline(t) = g.initializer(target).unwrap() else {
                    panic!()
                };
                assert_eq!(
                    t.data.as_slice(),
                    bytemuck::cast_slice::<i64, u8>(&[0, -1, 32])
                );
            }
        }
    }

    #[test]
    fn head_tiles_cross_batches_and_skip_single_token_decode() -> Result<()> {
        let mut n = Node::new(NodeId(0), residual::LINEAR, vec![], vec![]);
        n.attributes.insert(HEADS.into(), Attribute::Int(2));
        let compile = |shape: Vec<usize>| Heads::compile(&n, &[shape]);
        assert!(compile(vec![2, 1, 4])?.is_none());
        assert!(compile(vec![2, 3, 5]).is_err());
        let layout = compile(vec![2, 3, 4])?.unwrap();
        assert!(layout.validate(&[3, 2, 4]).is_err());
        let src = std::array::from_fn::<_, 24, _>(|i| i as f32);
        let mut dst = [0.; 24];
        layout.write(&src, 0, &mut dst[..16])?;
        layout.write(&src, 4, &mut dst[16..])?;
        assert_eq!(
            dst,
            [
                0., 1., 6., 7., 2., 3., 8., 9., 4., 5., 10., 11., 12., 13., 18., 19., 14., 15.,
                20., 21., 16., 17., 22., 23.
            ]
        );
        assert!(layout.write(&src, 5, &mut dst[..8]).is_err());
        assert!(layout.write(&src, 0, &mut dst[..3]).is_err());
        Ok(())
    }
}
