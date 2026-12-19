//! Publish normalized multi-projection banks in [B,H,S,D] order. A private
//! RotaryEmbedding can run on that native layout with the same cache rows.
use super::*;
use heads::Heads;
use nxrt_ir::{Dim, NodeId, TensorData, ValueId, WeightRef, static_shape};

pub(super) const ATTR: &str = "output_heads";
pub(super) type Layouts = Box<[Option<Heads>]>;

struct Pattern {
    raw: ValueId,
    rotary: Option<NodeId>,
    view: NodeId,
    transpose: NodeId,
    result: ValueId,
    split: ValueId,
    heads: i64,
    dim: i64,
}

fn next(g: &Graph, v: ValueId) -> Option<(&Node, ValueId)> {
    let [id] = g.consumers(v)[..] else {
        return None;
    };
    let n = g.node(id);
    let [Some(y)] = n.outputs() else { return None };
    (g.num_uses(v) == 1
        && !g.outputs().contains(&v)
        && n.is_default_domain()
        && n.overload.is_empty()
        && !n.has_runtime_artifact()
        && n.inputs().first() == Some(&Some(v))
        && g.value(*y).dtype() == DataType::Float32)
        .then_some((n, *y))
}

fn pattern(g: &Graph, raw: ValueId, k: usize) -> Option<Pattern> {
    let [b, s, Dim::Static(width)] = g.value(raw).shape() else {
        return None;
    };
    // The host can reuse the normalized activation for any one bank this wide.
    if *width > k || *width == 0 || g.value(raw).dtype() != DataType::Float32 {
        return None;
    }
    let (first, y) = next(g, raw)?;
    let (rotary, (view, split)) = if first.op_type == "RotaryEmbedding" {
        if g.effective_opset(first)? < 23 || g.value(y).shape() != g.value(raw).shape() {
            return None;
        }
        (Some(first.id()), next(g, y)?)
    } else {
        (None, (first, y))
    };
    let [_, Some(target)] = view.inputs() else {
        return None;
    };
    let WeightRef::Inline(t) = g.initializer(*target)? else {
        return None;
    };
    let [_, _, Dim::Static(h), Dim::Static(d)] = g.value(split).shape() else {
        return None;
    };
    let heads = i64::try_from(*h).ok()?;
    let dim = i64::try_from(*d).ok()?;
    if view.op_type != "Reshape"
        || g.effective_opset(view)? < 5
        || !view.attributes.is_empty()
        || !g.is_constant_initializer(*target)
        || t.dtype != DataType::Int64
        || t.dims != [4]
        || t.data.as_slice() != bytemuck::cast_slice::<i64, u8>(&[0, 0, heads, dim])
        || *h < 2
        || h.checked_mul(*d)? != *width
        || g.value(split).shape()[..2] != [*b, *s]
        || (rotary.is_some() && first.attr("num_heads")?.as_int()? != heads)
    {
        return None;
    }
    let (tr, result) = next(g, split)?;
    if tr.op_type != "Transpose"
        || tr.inputs().len() != 1
        || tr.attributes.len() != 1
        || tr.attr("perm")?.as_ints()? != [0, 2, 1, 3]
        || g.value(result).shape() != [*b, Dim::Static(*h), *s, Dim::Static(*d)]
    {
        return None;
    }
    Some(Pattern {
        raw,
        rotary,
        view: view.id(),
        transpose: tr.id(),
        result,
        split,
        heads,
        dim,
    })
}

pub(super) fn fold(g: &mut Graph, id: NodeId) {
    let n = g.node(id);
    let Some(k) = n
        .attr("K")
        .and_then(Attribute::as_int)
        .and_then(|v| usize::try_from(v).ok())
    else {
        return;
    };
    let Some(widths) = n.attr("ns").and_then(Attribute::as_ints) else {
        return;
    };
    let Some(input) = n.inputs().first().copied().flatten() else {
        return;
    };
    let [b, s, Dim::Static(depth)] = g.value(input).shape() else {
        return;
    };
    if *depth != k || widths.len() != n.outputs().len() {
        return;
    }
    let mut counts = vec![1; n.outputs().len()];
    let patterns: Vec<_> = n
        .outputs()
        .iter()
        .zip(widths)
        .map(|(&out, &width)| {
            let raw = out?;
            if g.value(raw).shape() != [*b, *s, Dim::Static(usize::try_from(width).ok()?)] {
                return None;
            }
            pattern(g, raw, k)
        })
        .collect();
    for (candidate, count) in patterns.into_iter().zip(&mut counts) {
        let Some(p) = candidate else {
            continue;
        };
        let shape = g.create_value(DataType::Int64, static_shape([4]));
        g.set_initializer(
            shape,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![4],
                bytemuck::cast_slice(&[0, p.heads, -1, p.dim]).to_vec(),
            ))),
        );
        g.set_node_outputs(p.transpose, vec![]);
        g.remove_node(p.transpose);
        g.replace_input(p.view, 1, Some(shape));
        if let Some(r) = p.rotary {
            let pre = g.create_value(DataType::Float32, g.value(p.result).shape().to_vec());
            let rotated = g.replace_input(p.view, 0, Some(p.raw));
            g.replace_output(p.view, 0, Some(pre));
            g.replace_input(r, 0, Some(pre));
            g.replace_output(r, 0, Some(p.result));
            if let Some(v) = rotated {
                g.gc_value_if_orphan(v);
            }
        } else {
            g.replace_output(p.view, 0, Some(p.result));
        }
        g.gc_value_if_orphan(p.split);
        *count = p.heads;
    }
    if counts.iter().any(|&c| c > 1) {
        let mut n = g.node(id).clone();
        n.attributes.insert(ATTR.into(), Attribute::Ints(counts));
        g.replace_node(id, n);
    }
}

pub(super) fn compile(n: &Node, shapes: &[Vec<usize>]) -> Result<Layouts> {
    let Some(attr) = n.attr(ATTR) else {
        return Ok(Default::default());
    };
    let invalid =
        || error("invalid head-major outputs. Check bank widths, head counts and activation rank");
    let heads = attr.as_ints().ok_or_else(invalid)?;
    let widths = n
        .attr("ns")
        .and_then(Attribute::as_ints)
        .ok_or_else(invalid)?;
    let [b, s, k] = shapes.first().ok_or_else(invalid)?.as_slice() else {
        return Err(invalid());
    };
    if n.op_type != norm::MULTI || heads.len() != widths.len() || heads.len() != n.outputs().len() {
        return Err(invalid());
    }
    widths
        .iter()
        .zip(heads)
        .map(|(&w, &h)| {
            if h == 1 {
                return Ok(None);
            }
            let width = usize::try_from(w).map_err(|_| invalid())?;
            if width > *k {
                return Err(invalid());
            }
            Heads::new(*b, *s, width, h)
        })
        .collect()
}

impl Heads {
    pub(super) fn publish(
        self,
        y: &mut TensorMut,
        start: usize,
        data: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<()> {
        host::validate_host_output("head-major projection", y)?;
        self.validate(y.shape)?;
        if !y.is_contiguous()
            || y.dtype != DataType::Float32
            || bias.is_some_and(|v| v.len() != self.width)
        {
            return Err(error(
                "head-major publication needs a contiguous F32 output and matching bias",
            ));
        }
        let ptr = y.data_ptr_mut::<f32>();
        self.visit(y.numel(), start, data.len(), |src, dst, len| {
            // SAFETY: both callers validate host access. visit covers disjoint
            // in-range head runs. Destination offsets may be byte-aligned.
            unsafe {
                if let Some(v) = bias {
                    let col = src % self.width;
                    for (i, (&x, &shift)) in data[src..src + len]
                        .iter()
                        .zip(&v[col..col + len])
                        .enumerate()
                    {
                        ptr.add(dst + i).write_unaligned(x + shift);
                    }
                } else {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().add(src).cast::<u8>(),
                        ptr.add(dst).cast::<u8>(),
                        len * 4,
                    );
                }
            }
        })
    }

    pub(super) fn reorder_host(self, y: &mut TensorMut, tmp: ep::WorkspaceView) -> Result<()> {
        host::validate_host_output("multi-projection", y)?;
        self.validate(y.shape)?;
        let len = self.rows * self.width;
        if !y.is_contiguous()
            || y.dtype != DataType::Float32
            || tmp.bytes() < len * 4
            || !tmp.ptr().0.cast::<f32>().is_aligned()
        {
            return Err(error(
                "invalid host projection output or workspace for head permutation",
            ));
        }
        // SAFETY: the projection initialized this dense result. Workspace is
        // disjoint, aligned for F32 and no longer needed for the RMS activation.
        let src = unsafe {
            let p = tmp.ptr().0.cast::<f32>();
            std::ptr::copy_nonoverlapping(y.data_ptr_mut::<u8>(), p.cast::<u8>(), len * 4);
            std::slice::from_raw_parts(p, len)
        };
        self.publish(y, 0, src, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::graph_rewrite::PassContext;

    // Bank zero rotates before the view. Bank one goes straight to the view.
    // A visible intermediate or a different RoPE partition must protect just
    // the affected bank, even if the two middle dimensions happen to match.
    #[test]
    fn private_banks_move_rotation_after_the_head_view_independently() -> Result<()> {
        for (expose, heads, expected) in [(false, 2, [2, 2]), (true, 2, [1, 2]), (false, 4, [1, 2])]
        {
            let mut g = Graph::new();
            g.set_opset_import("", 23);
            g.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
            let dense = || static_shape([1, 2, 32]);
            let x = g.create_value(DataType::Float32, dense());
            g.add_input(x);
            let mut constant = |dtype, dims: Vec<usize>, bytes| {
                let id = g.create_value(dtype, static_shape(dims.iter().copied()));
                g.set_initializer(
                    id,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, dims, bytes))),
                );
                id
            };
            let scale = constant(DataType::Float32, vec![32], vec![0; 128]);
            let w = constant(DataType::Uint8, vec![32, 1, 18], vec![0; 32 * 18]);
            let shape = constant(
                DataType::Int64,
                vec![4],
                bytemuck::cast_slice(&[0i64, 0, 2, 16]).to_vec(),
            );
            let rms = g.create_value(DataType::Float32, dense());
            g.insert_node(Node::new(
                NodeId(0),
                "RMSNormalization",
                vec![Some(x), Some(scale)],
                vec![rms],
            ));
            let q = g.create_value(DataType::Float32, dense());
            let v = g.create_value(DataType::Float32, dense());
            let mut n = Node::new(
                NodeId(0),
                multi::OP,
                vec![Some(rms), Some(w), None, Some(w)],
                vec![q, v],
            )
            .with_domain(nxrt_ir::RUNTIME_DOMAIN);
            n.attributes.insert("K".into(), Attribute::Int(32));
            n.attributes
                .insert("ns".into(), Attribute::Ints(vec![32, 32]));
            n.attributes.insert(
                "formats".into(),
                Attribute::Strings(vec![b"gguf:q4_0".to_vec(); 2]),
            );
            let id = g.insert_node(n);
            let cache =
                g.create_value(DataType::Float32, static_shape([1, 2, 16 / heads as usize]));
            g.add_input(cache);
            let rotated = g.create_value(DataType::Float32, dense());
            let mut rope = Node::new(
                NodeId(0),
                "RotaryEmbedding",
                vec![Some(q), Some(cache), Some(cache)],
                vec![rotated],
            );
            rope.attributes
                .insert("num_heads".into(), Attribute::Int(heads));
            let rope = g.insert_node(rope);
            if expose {
                g.add_output(rotated);
            }
            for bank in [rotated, v] {
                let view = g.create_value(DataType::Float32, static_shape([1, 2, 2, 16]));
                let result = g.create_value(DataType::Float32, static_shape([1, 2, 2, 16]));
                g.insert_node(Node::new(
                    NodeId(0),
                    "Reshape",
                    vec![Some(bank), Some(shape)],
                    vec![view],
                ));
                let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(view)], vec![result]);
                tr.attributes
                    .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
                g.insert_node(tr);
                g.add_output(result);
            }
            residual::Fuse {
                profile: Profile {
                    linear_prefill: true,
                    host_multi_gflops: 0.1,
                    ..super::super::tests::profile()
                },
                packed: None,
                direct_normalization: true,
            }
            .run(&mut g, &PassContext::new())
            .unwrap();
            g.validate().unwrap();
            let n = g.node(id);
            assert_eq!(n.op_type, norm::MULTI);
            assert_eq!(n.attr(ATTR).unwrap().as_ints().unwrap(), expected);
            assert!(residual::plain(n).attr(ATTR).is_none());
            assert_eq!(
                g.nodes()
                    .iter()
                    .filter(|(_, n)| n.op_type == "Transpose")
                    .count(),
                usize::from(expected[0] == 1)
            );
            let pre = g.node(rope).inputs()[0].unwrap();
            assert_eq!(
                g.value(pre).shape().len(),
                if expected[0] == 2 { 4 } else { 3 }
            );
            assert_eq!(&g.node(rope).inputs()[1..], &[Some(cache), Some(cache)]);
            assert_eq!(
                Region::from_graph(&g, n, 128).unwrap().staged_width(n),
                if expected[0] == 2 { 0 } else { 32 }
            );
            assert!(compile(n, &[vec![1, 1, 32]])?.iter().all(Option::is_none));
        }
        Ok(())
    }

    #[test]
    fn tiled_head_publication_and_host_reorder_agree_across_batches() -> Result<()> {
        let layout = Heads::new(2, 3, 4, 2)?.unwrap();
        let src = std::array::from_fn::<_, 24, _>(|i| i as f32);
        let bias = [1., 2., 3., 4.];
        let mut bytes = [0xabu8; 102];
        let mut y = TensorMut::new(
            ep::DevicePtrMut(bytes.as_mut_ptr().wrapping_add(1).cast()),
            DataType::Float32,
            &[2, 3, 4],
            &[12, 4, 1],
            DeviceId::cpu(),
        )
        .with_byte_offset(4);
        layout.publish(&mut y, 0, &src[..16], Some(&bias))?;
        layout.publish(&mut y, 4, &src[16..], Some(&bias))?;
        let expected = [
            1., 3., 5., 7., 9., 11., 5., 7., 9., 11., 13., 15., 13., 15., 17., 19., 21., 23., 17.,
            19., 21., 23., 25., 27.,
        ];
        assert_eq!(&bytes[5..101], bytemuck::cast_slice::<f32, u8>(&expected));
        assert_eq!((bytes[4], bytes[101]), (0xab, 0xab));
        let mut sums = std::array::from_fn::<_, 24, _>(|i| src[i] + bias[i % 4]);
        let mut scratch = [0f32; 24];
        let mut out = TensorMut::new(
            ep::DevicePtrMut(sums.as_mut_ptr().cast()),
            DataType::Float32,
            &[2, 3, 4],
            &[12, 4, 1],
            DeviceId::cpu(),
        );
        let tmp = ep::WorkspaceView::new(ep::DevicePtrMut(scratch.as_mut_ptr().cast()), 96);
        layout.reorder_host(&mut out, tmp)?;
        assert_eq!(sums, expected);
        Ok(())
    }
}
