//! Publish normalized multi-projection banks in [B,H,S,D] order. A private
//! RotaryEmbedding can run on that native layout with the same cache rows.
use super::*;
use heads::Heads;
use nxrt_ir::{Dim, NodeId, TensorData, ValueId, WeightRef, static_shape};

pub(super) const ATTR: &str = "output_heads";
#[derive(Default)]
pub(super) struct Layouts {
    pub banks: Box<[Option<Bank>]>,
    cache_shape: Option<[usize; 3]>,
}

#[derive(Clone, Copy)]
pub(super) struct Bank {
    heads: Heads,
    pub mode: Option<rotary::Mode>,
}

impl Layouts {
    pub fn cache_inputs(&self) -> usize {
        if self.cache_shape.is_some() { 2 } else { 0 }
    }

    pub fn bind<'a, 'b>(
        &self,
        args: &'a [TensorView<'b>],
    ) -> Result<(&'a [TensorView<'b>], Option<rotary::Cache<'a>>)> {
        let Some(shape) = self.cache_shape else {
            return Ok((args, None));
        };
        let [args @ .., cos, sin] = args else {
            return Err(error("missing projection cosine and sine inputs"));
        };
        if cos.shape != shape || sin.shape != shape {
            return Err(error(format!(
                "projection rotary caches must both have shape {shape:?}"
            )));
        }
        Ok((
            args,
            Some(rotary::Cache {
                cos: host::contiguous_f32_slice(cos)?,
                sin: host::contiguous_f32_slice(sin)?,
            }),
        ))
    }
}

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
    let mut modes = vec![0; counts.len()];
    let mut caches = None;
    for (i, (candidate, count)) in patterns.into_iter().zip(&mut counts).enumerate() {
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
        if let Some(r) = p.rotary
            && let Some((pair, mode)) = rotary::pattern(g, id, r, p.dim)
            && caches.is_none_or(|prev| prev == pair)
        {
            caches = Some(pair);
            modes[i] = mode as i64;
            let rotated = g.replace_input(p.view, 0, Some(p.raw));
            g.replace_output(p.view, 0, Some(p.result));
            g.remove_node(r);
            if let Some(v) = rotated {
                g.gc_value_if_orphan(v);
            }
        } else if let Some(r) = p.rotary {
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
        if let Some(pair) = caches {
            let mut inputs = n.inputs().to_vec();
            let scale = inputs
                .pop()
                .expect("normalized multi-projection has a scale");
            inputs.extend(pair.map(Some));
            inputs.push(scale);
            n.set_inputs(inputs);
            n.attributes
                .insert(rotary::ATTR.into(), Attribute::Ints(modes));
        }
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
    let modes = match n.attr(rotary::ATTR) {
        Some(attr) => Some(
            attr.as_ints()
                .filter(|m| m.len() == heads.len())
                .ok_or_else(invalid)?,
        ),
        None => None,
    };
    let mut cache_shape = None;
    let mut banks = Vec::with_capacity(heads.len());
    for (i, (&w, &h)) in widths.iter().zip(heads).enumerate() {
        let mode = match modes.map_or(0, |m| m[i]) {
            0 => None,
            1 => Some(rotary::Mode::Split),
            2 => Some(rotary::Mode::Interleaved),
            _ => return Err(invalid()),
        };
        if h == 1 && mode.is_none() {
            banks.push(None);
            continue;
        }
        let width = usize::try_from(w).map_err(|_| invalid())?;
        if width > *k || h < 2 {
            return Err(invalid());
        }
        let heads = Heads::checked(*b, *s, width, h)?;
        if mode.is_some() {
            let shape = [*b, *s, heads.dim / 2];
            if !heads.dim.is_multiple_of(8) || cache_shape.is_some_and(|prev| prev != shape) {
                return Err(invalid());
            }
            cache_shape = Some(shape);
        }
        banks.push((*s > 1 || mode.is_some()).then_some(Bank { heads, mode }));
    }
    if modes.is_some() != cache_shape.is_some() {
        return Err(invalid());
    }
    Ok(Layouts {
        banks: banks.into_boxed_slice(),
        cache_shape,
    })
}

impl Bank {
    pub(super) fn publish(
        self,
        y: &mut TensorMut,
        start: usize,
        data: &[f32],
        bias: Option<&[f32]>,
        cache: Option<rotary::Cache<'_>>,
    ) -> Result<()> {
        host::validate_host_output("head-major projection", y)?;
        self.heads.validate(y.shape)?;
        if !y.is_contiguous()
            || y.dtype != DataType::Float32
            || bias.is_some_and(|v| v.len() != self.heads.width)
        {
            return Err(error(
                "head-major publication needs a contiguous F32 output and matching bias",
            ));
        }
        let rotation = self
            .mode
            .map(|m| {
                cache
                    .map(|c| (m, c))
                    .ok_or_else(|| error("missing rotary cache for head publication"))
            })
            .transpose()?;
        let ptr = y.data_ptr_mut::<f32>();
        self.heads
            .visit(y.numel(), start, data.len(), |src, dst, len| {
                // SAFETY: both callers validate host access. visit covers disjoint
                // in-range head runs. Destination offsets may be byte-aligned.
                unsafe {
                    if let Some((mode, cache)) = rotation {
                        let col = src % self.heads.width;
                        mode.write(
                            &data[src..src + len],
                            bias.map(|v| &v[col..col + len]),
                            cache,
                            start + src / self.heads.width,
                            ptr.add(dst),
                        );
                    } else if let Some(v) = bias {
                        let col = src % self.heads.width;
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

    pub(super) fn reorder_host(
        self,
        y: &mut TensorMut,
        tmp: ep::WorkspaceView,
        cache: Option<rotary::Cache<'_>>,
    ) -> Result<()> {
        host::validate_host_output("multi-projection", y)?;
        self.heads.validate(y.shape)?;
        let len = self.heads.rows * self.heads.width;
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
        self.publish(y, 0, src, None, cache)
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
        for (expose, heads, full, expected) in [
            (false, 2, false, [2, 2]),
            (false, 2, true, [2, 2]),
            (true, 2, true, [1, 2]),
            (false, 4, true, [1, 2]),
        ] {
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
            if full {
                rope.attributes
                    .insert("interleaved".into(), Attribute::Int(1));
                rope.attributes
                    .insert("rotary_embedding_dim".into(), Attribute::Int(32 / heads));
            }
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
            let fused = full && expected[0] == 2;
            assert_eq!(n.attr(rotary::ATTR).is_some(), fused);
            assert!(residual::plain(n).attr(rotary::ATTR).is_none());
            assert_eq!(residual::projection_inputs(n), Some(4));
            assert_eq!(
                residual::plain(n).inputs(),
                &[Some(x), Some(w), None, Some(w)]
            );
            if fused {
                assert!(
                    g.nodes()
                        .iter()
                        .all(|(_, n)| n.op_type != "RotaryEmbedding")
                );
                assert_eq!(&n.inputs()[4..], &[Some(cache), Some(cache), Some(scale)]);
                let profile = Profile {
                    linear_prefill: true,
                    ..super::super::tests::profile()
                };
                assert!(profile.candidate(&g, n));
            } else {
                let pre = g.node(rope).inputs()[0].unwrap();
                assert_eq!(
                    g.value(pre).shape().len(),
                    if expected[0] == 2 { 4 } else { 3 }
                );
                assert_eq!(&g.node(rope).inputs()[1..], &[Some(cache), Some(cache)]);
            }
            assert_eq!(
                Region::from_graph(&g, n, 128).unwrap().staged_width(n),
                if expected[0] == 2 { 0 } else { 32 }
            );
            let decode = compile(n, &[vec![1, 1, 32]])?;
            assert_eq!(decode.banks[0].is_some(), fused);
            assert!(decode.banks[1].is_none());
            assert_eq!(decode.cache_inputs(), if fused { 2 } else { 0 });
            if fused {
                assert!(decode.bind(&[]).is_err());
                let short = [0f32; 4];
                let bad = TensorView::new(
                    ep::DevicePtr(short.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 1, 4],
                    &[4, 4, 1],
                    DeviceId::cpu(),
                );
                assert!(decode.bind(&[bad, bad]).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn sibling_dependent_rotary_cache_cannot_become_a_projection_input() {
        let mut g = Graph::new();
        let x = g.create_value(DataType::Float32, static_shape([1, 2, 16]));
        let q = g.create_value(DataType::Float32, static_shape([1, 2, 16]));
        let peer = g.create_value(DataType::Float32, static_shape([1, 2, 4]));
        let cache = g.create_value(DataType::Float32, static_shape([1, 2, 4]));
        let result = g.create_value(DataType::Float32, static_shape([1, 2, 16]));
        g.add_input(x);
        let projection = g.insert_node(Node::new(
            NodeId(0),
            multi::OP,
            vec![Some(x)],
            vec![q, peer],
        ));
        g.insert_node(Node::new(NodeId(0), "Cos", vec![Some(peer)], vec![cache]));
        let mut n = Node::new(
            NodeId(0),
            "RotaryEmbedding",
            vec![Some(q), Some(cache), Some(cache)],
            vec![result],
        );
        n.attributes.insert("num_heads".into(), Attribute::Int(2));
        n.attributes.insert("interleaved".into(), Attribute::Int(0));
        n.attributes
            .insert("rotary_embedding_dim".into(), Attribute::Int(8));
        let r = g.insert_node(n);
        assert!(rotary::pattern(&g, projection, r, 8).is_none());
    }

    #[test]
    fn rotary_publication_matches_biased_host_results_across_tiles_and_batches() -> Result<()> {
        use rotary::{Cache, Mode};
        let data = std::array::from_fn::<_, 96, _>(|i| i as f32 / 7. - 2.);
        let bias = std::array::from_fn::<_, 16, _>(|i| i as f32 / 13.);
        let cos = std::array::from_fn::<_, 24, _>(|i| (i as f32).cos());
        let sin = std::array::from_fn::<_, 24, _>(|i| (i as f32).sin());
        let cache = Some(Cache {
            cos: &cos,
            sin: &sin,
        });
        for mode in [Mode::Split, Mode::Interleaved] {
            let bank = Bank {
                heads: Heads::checked(2, 3, 16, 2)?,
                mode: Some(mode),
            };
            let mut biased = std::array::from_fn::<_, 96, _>(|i| data[i] + bias[i % 16]);
            let mut expected = [0f32; 96];
            for row in 0..6 {
                for h in 0..2 {
                    let src = row * 16 + h * 8;
                    let dst = ((row / 3 * 2 + h) * 3 + row % 3) * 8;
                    for i in 0..4 {
                        let (a, b) = match mode {
                            Mode::Split => (i, i + 4),
                            Mode::Interleaved => (2 * i, 2 * i + 1),
                        };
                        let (c, s) = (cos[row * 4 + i], sin[row * 4 + i]);
                        expected[dst + a] = c * biased[src + a] - s * biased[src + b];
                        expected[dst + b] = s * biased[src + a] + c * biased[src + b];
                    }
                }
            }
            let mut bytes = [0xabu8; 386];
            let mut y = TensorMut::new(
                ep::DevicePtrMut(bytes.as_mut_ptr().wrapping_add(1).cast()),
                DataType::Float32,
                &[2, 3, 16],
                &[48, 16, 1],
                DeviceId::cpu(),
            );
            assert!(bank.publish(&mut y, 0, &data, None, None).is_err());
            bank.publish(&mut y, 0, &data[..64], Some(&bias), cache)?;
            bank.publish(&mut y, 4, &data[64..], Some(&bias), cache)?;
            assert_eq!(&bytes[1..385], bytemuck::cast_slice::<f32, u8>(&expected));
            assert_eq!((bytes[0], bytes[385]), (0xab, 0xab));
            let mut tmp = [0f32; 96];
            let mut out = TensorMut::new(
                ep::DevicePtrMut(biased.as_mut_ptr().cast()),
                DataType::Float32,
                &[2, 3, 16],
                &[48, 16, 1],
                DeviceId::cpu(),
            );
            let workspace = ep::WorkspaceView::new(ep::DevicePtrMut(tmp.as_mut_ptr().cast()), 384);
            bank.reorder_host(&mut out, workspace, cache)?;
            assert_eq!(biased, expected);
        }
        Ok(())
    }

    #[test]
    fn tiled_head_publication_and_host_reorder_agree_across_batches() -> Result<()> {
        let layout = Bank {
            heads: Heads::new(2, 3, 4, 2)?.unwrap(),
            mode: None,
        };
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
        layout.publish(&mut y, 0, &src[..16], Some(&bias), None)?;
        layout.publish(&mut y, 4, &src[16..], Some(&bias), None)?;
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
        layout.reorder_host(&mut out, tmp, None)?;
        assert_eq!(sums, expected);
        Ok(())
    }
}
