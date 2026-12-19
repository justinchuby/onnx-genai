//! One activation tile feeds a set of independent projections. The ANE
//! request owns one surface per output. Bias stays in F32 at publication.
use super::*;

pub(super) const MAX_BANKS: usize = 8;
pub(super) const OP: &str = "BlockQuantizedMultiMatMul";

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct Group {
    pub formats: Box<[Format]>,
    pub widths: Box<[usize]>,
    biases: Box<[bool]>,
}

pub(super) fn candidate(g: &Graph, n: &Node) -> bool {
    let count = n.outputs().len();
    n.domain() == nxrt_ir::RUNTIME_DOMAIN
        && n.op_type == OP
        && n.overload.is_empty()
        && g.effective_opset(n) == Some(1)
        && supports_arity(n.inputs().len(), count)
        && n.inputs()[0].is_some_and(|id| g.value(id).dtype() == DataType::Float32)
        && n.outputs()
            .iter()
            .all(|y| y.is_some_and(|id| g.value(id).dtype() == DataType::Float32))
        && n.inputs()[1..].chunks(2).all(|pair| {
            pair[0].is_some_and(|id| {
                g.is_constant_initializer(id) && g.value(id).dtype() == DataType::Uint8
            }) && pair
                .get(1)
                .copied()
                .flatten()
                .is_none_or(|id| g.value(id).dtype() == DataType::Float32)
        })
}

pub(super) fn weight_slot(index: usize) -> usize {
    1 + 2 * index
}
fn bias_slot(index: usize) -> usize {
    weight_slot(index) + 1
}
pub(super) fn bias<'a, 'b>(
    inputs: &'a [TensorView<'b>],
    index: usize,
) -> Option<&'a TensorView<'b>> {
    inputs.get(bias_slot(index)).filter(|v| !v.is_absent())
}
pub(super) fn supports_arity(inputs: usize, outputs: usize) -> bool {
    (2..=MAX_BANKS).contains(&outputs) && (2 * outputs..=2 * outputs + 1).contains(&inputs)
}

impl Group {
    pub fn parse(node: &Node, shapes: &[Vec<usize>]) -> Option<Region> {
        if !node.attributes.keys().all(|a| {
            matches!(
                a.as_str(),
                "K" | "ns"
                    | "formats"
                    | "activation_arithmetic"
                    | "block_layout_version"
                    | "_nxrt_stream_decoded_rows"
            )
        }) || nxrt_ir::packed_arithmetic::ActivationArithmetic::from_node(node).ok()?
            != nxrt_ir::packed_arithmetic::ActivationArithmetic::Float32
        {
            return None;
        }
        let k = usize::try_from(node.attr("K")?.as_int()?).ok()?;
        let ns = node.attr("ns")?.as_ints()?;
        let Attribute::Strings(names) = node.attr("formats")? else {
            return None;
        };
        let count = ns.len();
        if count != node.outputs().len()
            || names.len() != count
            || !supports_arity(node.inputs().len(), count)
            || k == 0
            || k > MAX_CHANNELS
        {
            return None;
        }
        let rows = packed::activation_rows(shapes.first()?, k)?;
        if rows == 0 || rows > i32::MAX as usize {
            return None;
        }
        let mut formats = Vec::with_capacity(count);
        let mut widths = Vec::with_capacity(count);
        let mut biases = Vec::with_capacity(count);
        let mut n = 0usize;
        for (i, (&width, name)) in ns.iter().zip(names).enumerate() {
            let width = usize::try_from(width).ok()?;
            let format = Format::parse(std::str::from_utf8(name).ok()?)?;
            nxrt_quantization::validate_gguf_format(format).ok()?;
            let (block, bytes) = format.block();
            let bias = node.inputs().get(bias_slot(i)).copied().flatten().is_some();
            if width == 0
                || width > MAX_CHANNELS
                || !k.is_multiple_of(block)
                || shapes.get(weight_slot(i))?.as_slice() != [width, k / block, bytes]
                || (bias && shapes.get(bias_slot(i))?.as_slice() != [width])
            {
                return None;
            }
            n = n.checked_add(width)?;
            formats.push(format);
            widths.push(width);
            biases.push(bias);
        }
        n.checked_mul(k)?.checked_mul(4)?;
        rows.checked_mul(k.max(n))?.checked_mul(4)?;
        Some(Region {
            rows,
            k,
            n,
            op: Operation::Multi(Self {
                formats: formats.into(),
                widths: widths.into(),
                biases: biases.into(),
            }),
        })
    }

    pub(super) fn staged_width(&self, node: &Node) -> usize {
        // A direct head write replaces the transpose required on the host.
        let counts = node
            .attr(output_heads::ATTR)
            .and_then(Attribute::as_ints)
            .unwrap_or_default();
        self.widths
            .iter()
            .zip(&self.biases)
            .enumerate()
            .filter_map(|(i, (&width, &bias))| {
                (!bias && counts.get(i).is_none_or(|&h| h <= 1)).then_some(width)
            })
            .sum()
    }

    pub fn validate(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<()> {
        if !supports_arity(inputs.len(), outputs.len()) {
            return Err(error(
                "ANE multi-projection expects interleaved weights and optional biases",
            ));
        }
        for (i, (&width, &present)) in self.widths.iter().zip(&self.biases).enumerate() {
            let bias = bias(inputs, i);
            if bias.is_some() != present || bias.is_some_and(|v| v.shape != [width]) {
                return Err(error(format!(
                    "ANE projection {i} expects its declared optional bias of width {width}"
                )));
            }
            if let Some(b) = bias {
                host::contiguous_f32_slice(b)?;
            }
        }
        Ok(())
    }
}

/// Copy each valid element once, adding an optional F32 vector in the same pass.
pub(super) fn publish(
    dst: &mut TensorMut,
    start: usize,
    data: &[f32],
    bias: &TensorView,
) -> Result<()> {
    let bias = host::contiguous_f32_slice(bias)?;
    if bias.is_empty()
        || !data.len().is_multiple_of(bias.len())
        || !dst.is_contiguous()
        || start
            .checked_add(data.len())
            .is_none_or(|end| end > dst.numel())
    {
        return Err(error(
            "invalid ANE projection tile; check contiguous destination and bias width",
        ));
    }
    let ptr = dst.data_ptr_mut::<f32>();
    // SAFETY: the caller validated the host F32 output. The tile bounds above
    // cover exactly these writes, and the kernel forbids in-place multi-output
    // execution. The destination may have an unaligned byte offset.
    for (row, src) in data.chunks_exact(bias.len()).enumerate() {
        for (col, (&value, &shift)) in src.iter().zip(bias).enumerate() {
            unsafe {
                ptr.add(start + row * bias.len() + col)
                    .write_unaligned(value + shift);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, ValueId};

    fn fixture() -> (Node, Vec<Vec<usize>>) {
        let mut node = Node::new(
            NodeId(0),
            OP,
            vec![
                Some(ValueId(0)),
                Some(ValueId(1)),
                None,
                Some(ValueId(2)),
                Some(ValueId(3)),
            ],
            vec![ValueId(4), ValueId(5)],
        )
        .with_domain(nxrt_ir::RUNTIME_DOMAIN);
        node.attributes.insert("K".into(), Attribute::Int(64));
        node.attributes
            .insert("ns".into(), Attribute::Ints(vec![64, 32]));
        node.attributes.insert(
            "formats".into(),
            Attribute::Strings(vec![b"gguf:q4_0".to_vec(); 2]),
        );
        (
            node,
            vec![
                vec![1, 129, 64],
                vec![64, 2, 18],
                vec![],
                vec![32, 2, 18],
                vec![32],
            ],
        )
    }

    fn graph_fixture() -> (Graph, NodeId) {
        use nxrt_ir::{TensorData, WeightRef, static_shape};
        let (node, shapes) = fixture();
        let mut graph = Graph::new();
        graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
        let x = graph.create_value(DataType::Float32, static_shape([1, 129, 64]));
        graph.add_input(x);
        for slot in [1, 3] {
            let dims = shapes[slot].clone();
            let id = graph.create_value(DataType::Uint8, static_shape(dims.iter().copied()));
            graph.set_initializer(
                id,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Uint8,
                    dims.clone(),
                    vec![0; dims.iter().product()],
                ))),
            );
        }
        let bias = graph.create_value(DataType::Float32, static_shape([32]));
        graph.add_input(bias);
        for width in [64, 32] {
            let y = graph.create_value(DataType::Float32, static_shape([1, 129, width]));
            graph.add_output(y);
        }
        let id = graph.insert_node(node);

        (graph, id)
    }

    #[test]
    fn fold_only_private_profitable_rms_and_retain_bank_positions() -> Result<()> {
        use nxrt_ir::{TensorData, WeightRef, graph_rewrite::PassContext, static_shape};
        for (direct, exposed, slow_host, expected) in [
            (true, false, true, true),
            (false, false, true, false),
            (true, true, true, false),
            (true, false, false, false),
        ] {
            let (mut g, id) = graph_fixture();
            g.set_opset_import("", 23);
            let x = g.node(id).inputs()[0].unwrap();
            let normed = g.create_value(DataType::Float32, static_shape([1, 129, 64]));
            let scale = g.create_value(DataType::Float32, static_shape([64]));
            g.set_initializer(
                scale,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    vec![64],
                    vec![0; 256],
                ))),
            );
            let mut rms = Node::new(
                NodeId(0),
                "RMSNormalization",
                vec![Some(x), Some(scale)],
                vec![normed],
            );
            rms.attributes
                .insert("epsilon".into(), Attribute::Float(0.01));
            g.insert_node(rms);
            let mut n = g.node(id).clone();
            n.set_input(0, Some(normed));
            g.replace_node(id, n);
            if exposed {
                g.add_output(normed);
            }
            let profile = Profile {
                linear_prefill: true,
                host_multi_gflops: if slow_host { 1. } else { 1000. },
                ..super::super::tests::profile()
            };
            let offers = profile.estimate_regions(&g, std::num::NonZeroUsize::new(129).unwrap())?;
            residual::Fuse {
                profile,
                packed: None,
                direct_normalization: direct,
            }
            .run(&mut g, &PassContext::new())
            .unwrap();
            let n = g.node(id);
            assert_eq!(n.op_type == norm::MULTI, expected);
            assert_eq!(g.try_value(normed).is_none(), expected);
            if expected {
                assert_eq!(n.inputs()[0], Some(x));
                assert_eq!(n.inputs().last(), Some(&Some(scale)));
                assert_eq!(n.inputs()[2], None);
                assert_eq!(n.attr(norm::EPS).unwrap().as_float(), Some(0.01));
                let host = residual::plain(n);
                assert_eq!(host.op_type, OP);
                assert_eq!(host.inputs(), &n.inputs()[..5]);
                assert!(host.attr(norm::EPS).is_none());
                let after =
                    profile.estimate_regions(&g, std::num::NonZeroUsize::new(129).unwrap())?;
                assert_eq!(offers.len(), 1);
                assert_eq!(after.len(), 1);
                assert_eq!(after[0].node, id);
                assert_eq!(after[0].weight_bytes, offers[0].weight_bytes);
                assert_eq!(after[0].decode_saved_us, 0.);
                let input_copy_us = 4. * 129. * 64. / (profile.staging_gb_s * 1000.);
                assert!(
                    (after[0].prefill_saved_us - offers[0].prefill_saved_us - input_copy_us).abs()
                        < 1e-9
                );
            }
        }
        Ok(())
    }

    #[test]
    fn region_estimates_price_one_input_and_only_unbiased_output_copies() -> Result<()> {
        use std::num::NonZeroUsize;
        let (graph, id) = graph_fixture();
        let rows = NonZeroUsize::new(129).unwrap();
        let mut p = Profile {
            linear_prefill: true,
            ..super::super::tests::profile()
        };
        assert!(p.estimate_regions(&graph, rows)?.is_empty());
        p.host_multi_gflops = 1.;
        let offers = p.estimate_regions(&graph, rows)?;
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].node, id);
        assert_eq!(offers[0].weight_bytes.get(), 64 * 96 * 2);
        assert_eq!(offers[0].decode_saved_us, 0.);
        let expected = 2. * 129. * 6144. / 1000.
            - (2. * p.dispatch_us
                + 4. * 129. * (64. + 64.) / (p.staging_gb_s * 1000.)
                + 2. * 160. * 6144. / (p.ane_gflops * 1000.));
        assert!((offers[0].prefill_saved_us - expected).abs() < 1e-9);
        p.max_program_bytes = 64 * 96 * 2 - 1;
        assert!(p.estimate_regions(&graph, rows)?.is_empty());
        p.host_multi_gflops = f64::NAN;
        assert!(p.estimate_regions(&graph, rows).is_err());
        Ok(())
    }

    #[test]
    fn aligned_total_width_cannot_hide_unaligned_independent_outputs() {
        let (mut node, mut shapes) = fixture();
        node.attributes
            .insert("ns".into(), Attribute::Ints(vec![63, 33]));
        shapes[1][0] = 63;
        shapes[3][0] = 33;
        shapes[4][0] = 33;
        let r = Region::parse(&node, &shapes).unwrap();
        assert_eq!(r.n, 96);
        let mut profile = Profile {
            linear_prefill: true,
            host_multi_gflops: 1.,
            ..super::super::tests::profile()
        };
        assert!(profile.select(&node, &r));
        profile.tile_rows = std::num::NonZeroUsize::new(127).unwrap();
        assert!(!profile.select(&node, &r));
    }

    #[test]
    fn interleaved_banks_keep_slots_widths_and_arithmetic() {
        let (mut node, mut shapes) = fixture();
        let r = Region::parse(&node, &shapes).unwrap();
        assert_eq!((r.rows, r.k, r.n, r.parameters()), (129, 64, 96, 6144));
        assert_eq!(r.op.weight_slot(1), 3);
        let Operation::Multi(group) = r.op else {
            panic!()
        };
        assert_eq!(&*group.biases, &[false, true]);
        assert_eq!(&*group.widths, &[64, 32]);
        shapes[4][0] = 64;
        assert!(Region::parse(&node, &shapes).is_none());
        shapes[4][0] = 32;
        shapes[3][1] = 1;
        assert!(Region::parse(&node, &shapes).is_none());
        shapes[3][1] = 2;
        node.attributes.insert(
            "bank_arithmetics".into(),
            Attribute::Strings(vec![b"float32".to_vec(), b"q8_0".to_vec()]),
        );
        assert!(Region::parse(&node, &shapes).is_none());
        node.attributes.remove("bank_arithmetics");
        node.attributes.insert(
            "activation_arithmetic".into(),
            Attribute::String(b"q8_0".to_vec()),
        );
        node.attributes
            .insert("block_layout_version".into(), Attribute::Int(2));
        assert!(Region::parse(&node, &shapes).is_none());
    }

    #[test]
    #[ignore = "requires Apple Neural Engine and IOSurface access"]
    fn one_input_reuses_distinct_surfaces_for_biased_and_plain_results() -> Result<()> {
        let (node, mut shapes) = fixture();
        // Identity and a rectangular projection selecting the last 32 values.
        let mut raw = vec![0x88u8; 64 * 36];
        for (j, block) in raw.chunks_exact_mut(18).enumerate() {
            block[..2].copy_from_slice(&f16::ONE.to_le_bytes());
            let column = j / 2;
            if column / 32 == j % 2 {
                block[2 + column % 16] += if column % 32 < 16 { 1 } else { 16 };
            }
        }
        let banks: Arc<[nxrt_ir::TensorBytes]> =
            vec![raw.clone().into(), raw[32 * 36..].to_vec().into()].into();
        for blockwise in [false, true] {
            let shared = Arc::new(SharedProgram {
                exact_prefill: None,
                banks: banks.clone(),
                surfaces: None,
                compiled: Arc::default(),
                programs: Default::default(),
                pairing: None,
                tile: 128,
                blockwise,
                decode: false,
            });
            let counters = Arc::<Counters>::default();
            for rows in [129, 64, 31] {
                shapes[0] = vec![rows, 64];
                let region = Region::parse(&node, &shapes).unwrap();
                let mut kernel = Projection {
                    region,
                    shared: shared.clone(),
                    counters: counters.clone(),
                    layouts: Default::default(),
                    boundary: Boundary::Plain,
                    post: None,
                    immutable: false,
                };
                let x: Vec<_> = (0..rows * 64)
                    .map(|i| ((i + rows) % 91) as f32 / 8. - 4.)
                    .collect();
                let bias: Vec<_> = (0..32).map(|i| i as f32 / 97.).collect();
                let mut wide = vec![f32::NAN; rows * 64 + 2];
                let mut narrow = vec![f32::NAN; rows * 32 + 2];
                let narrow_shape = [rows, 32];
                let inputs = [
                    TensorView::new(
                        ep::DevicePtr(x.as_ptr().cast()),
                        DataType::Float32,
                        &shapes[0],
                        &[64, 1],
                        DeviceId::cpu(),
                    ),
                    TensorView::new(
                        ep::DevicePtr(banks[0].as_ptr().cast()),
                        DataType::Uint8,
                        &shapes[1],
                        &[36, 18, 1],
                        DeviceId::cpu(),
                    ),
                    TensorView::absent(DataType::Float32),
                    TensorView::new(
                        ep::DevicePtr(banks[1].as_ptr().cast()),
                        DataType::Uint8,
                        &shapes[3],
                        &[36, 18, 1],
                        DeviceId::cpu(),
                    ),
                    TensorView::new(
                        ep::DevicePtr(bias.as_ptr().cast()),
                        DataType::Float32,
                        &[32],
                        &[1],
                        DeviceId::cpu(),
                    ),
                ];
                let mut outputs = [
                    TensorMut::new(
                        ep::DevicePtrMut(wide.as_mut_ptr().cast()),
                        DataType::Float32,
                        &shapes[0],
                        &[64, 1],
                        DeviceId::cpu(),
                    )
                    .with_byte_offset(4),
                    TensorMut::new(
                        ep::DevicePtrMut(narrow.as_mut_ptr().cast()),
                        DataType::Float32,
                        &narrow_shape,
                        &[32, 1],
                        DeviceId::cpu(),
                    )
                    .with_byte_offset(4),
                ];
                kernel.set_constant_inputs(&[false, true, true, false, true]);
                assert!(kernel.execute(&inputs, &mut outputs).is_err());
                kernel.set_constant_inputs(&[false, true, false, true, false]);
                let before = counters.staged_bytes();
                kernel.execute(&inputs, &mut outputs)?;
                assert_eq!(
                    counters.staged_bytes() - before,
                    rows * kernel.region.staged_width(&node) * 4
                );
                assert_eq!(&wide[1..=rows * 64], x.as_slice());
                for (src, out) in x.chunks_exact(64).zip(narrow[1..].chunks_exact(32)) {
                    for i in 0..32 {
                        assert_eq!(out[i], src[32 + i] + bias[i]);
                    }
                }
                // The same compiled banks also accept normalized tiles.
                // Constant twos have unit RMS-normalized values before scale.
                let mut fused = node.clone();
                fused.op_type = norm::MULTI.into();
                fused.extend_inputs([Some(ValueId(6))]);
                fused
                    .attributes
                    .insert(norm::EPS.into(), Attribute::Float(0.));
                let mut fused_shapes = shapes.clone();
                fused_shapes.push(vec![64]);
                let src = vec![2f32; rows * 64];
                let scale: Vec<_> = (0..64).map(|i| i as f32 / 8.).collect();
                let mut views = inputs.to_vec();
                views[0] = TensorView::new(
                    ep::DevicePtr(src.as_ptr().cast()),
                    DataType::Float32,
                    &shapes[0],
                    &[64, 1],
                    DeviceId::cpu(),
                );
                views.push(TensorView::new(
                    ep::DevicePtr(scale.as_ptr().cast()),
                    DataType::Float32,
                    &[64],
                    &[1],
                    DeviceId::cpu(),
                ));
                let cpu = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
                let rms =
                    norm::Norm::compile(&cpu, &fused, &fused_shapes, Some(shared.tile))?.unwrap();
                let bytes = rms.requirement()?.capacity.preferred() as usize;
                let mut scratch = vec![0u32; bytes.div_ceil(4)];
                let workspace =
                    ep::WorkspaceView::new(ep::DevicePtrMut(scratch.as_mut_ptr().cast()), bytes);
                kernel.boundary = Boundary::Normalized(rms);
                let before = counters.staged_bytes();
                kernel.execute_in_context(
                    &views,
                    &mut outputs,
                    ep::resources::KernelExecutionContext::new(Some(workspace), None),
                )?;
                assert_eq!(
                    counters.staged_bytes() - before,
                    rows * kernel.region.staged_width(&fused) * 4
                );
                for row in wide[1..].chunks_exact(64) {
                    assert_eq!(row, scale.as_slice());
                }
                for row in narrow[1..].chunks_exact(32) {
                    for i in 0..32 {
                        assert_eq!(row[i], scale[32 + i] + bias[i]);
                    }
                }
                for out in [&wide, &narrow] {
                    assert!(out[0].is_nan() && out.last().unwrap().is_nan());
                }
            }
            assert_eq!(counters.snapshot(), (1, 8, 448));
            // Only the plain input and both unbiased outputs are copies.
            // RMS and the narrow bias operate directly on the surfaces.
            assert_eq!(counters.staged_bytes(), 224 * (64 + 64 + 64) * 4);
            let guard = shared.programs.lock(false)?;
            let programs = guard.value.as_ref().unwrap();
            for p in programs {
                assert_ne!(p.outputs[0].base_address(), p.outputs[1].base_address());
                for i in 0..2 {
                    assert_eq!(
                        p.outputs[i].base_address(),
                        programs[0].outputs[i].base_address()
                    );
                }
            }
        }
        Ok(())
    }
}
