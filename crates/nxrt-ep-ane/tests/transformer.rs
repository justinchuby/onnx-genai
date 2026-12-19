#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
use half::f16;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{
    DataType::Float16, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};
use nxrt_session::{
    InferenceSession, PluginExecutionProvider, Tensor,
    plugin_interop::{HostPluginPlacement, NativePluginSpec, is_plugin_fused_node},
};
use std::{sync::Arc, time::Instant};

fn constant(g: &mut Graph, dims: &[usize], data: &[f16]) -> ValueId {
    let v = g.create_named_value(
        format!("w{}", g.initializers().len()),
        Float16,
        static_shape(dims.iter().copied()),
    );
    g.set_initializer(
        v,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            Float16,
            dims.to_vec(),
            bytemuck::cast_slice(data).to_vec(),
        ))),
    );
    v
}
fn op(g: &mut Graph, ty: &str, args: &[ValueId], dims: [usize; 2]) -> ValueId {
    let v = g.create_named_value(format!("v{}", g.num_nodes()), Float16, static_shape(dims));
    g.insert_node(Node::new(
        NodeId(0),
        ty,
        args.iter().copied().map(Some).collect(),
        vec![v],
    ));
    v
}
fn transformer<const M: usize, const D: usize>() -> (Graph, Vec<f16>) {
    let mut seed = 17u32;
    let mut vals = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                f16::from_f32(((seed >> 16) as f32 / 32768. - 1.) * 0.08 * (128. / D as f32).sqrt())
            })
            .collect::<Vec<_>>()
    };
    let data = vals(M * D);
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_named_value("x", Float16, static_shape([M, D]));
    g.add_input(x);
    let gamma = constant(&mut g, &[D], &[f16::ONE; D]);
    let scale = constant(&mut g, &[1], &[f16::from_f32(1. / (D as f32).sqrt())]);
    let mut proj = |g: &mut Graph, x, k, n| {
        let w = constant(g, &[k, n], &vals(k * n));
        op(g, "MatMul", &[x, w], [M, n])
    };
    let h = op(&mut g, "LayerNormalization", &[x, gamma], [M, D]);
    let q = proj(&mut g, h, D, D);
    let k = proj(&mut g, h, D, D);
    let v = proj(&mut g, h, D, D);
    let kt = op(&mut g, "Transpose", &[k], [D, M]);
    let scores = op(&mut g, "MatMul", &[q, kt], [M, M]);
    let scaled = op(&mut g, "Mul", &[scores, scale], [M, M]);
    let probs = op(&mut g, "Softmax", &[scaled], [M, M]);
    let z = op(&mut g, "MatMul", &[probs, v], [M, D]);
    let attn = proj(&mut g, z, D, D);
    let r = op(&mut g, "Add", &[x, attn], [M, D]);
    let u = op(&mut g, "LayerNormalization", &[r, gamma], [M, D]);
    let a = proj(&mut g, u, D, 4 * D);
    let mid = op(&mut g, "Relu", &[a], [M, 4 * D]);
    let down = proj(&mut g, mid, 4 * D, D);
    let y = op(&mut g, "Add", &[r, down], [M, D]);
    g.add_output(y);
    (g, data)
}

#[test]
#[ignore = "requires Apple Silicon, IOSurface access and NXRT_ANE_PLUGIN"]
fn strict_transformer() -> Result<(), Box<dyn std::error::Error>> {
    compare::<64, 128>()?;
    compare::<256, 256>()
}

fn compare<const M: usize, const D: usize>() -> Result<(), Box<dyn std::error::Error>> {
    println!("single-head encoder M={M}, D={D}");
    let path = std::env::var("NXRT_ANE_PLUGIN")?;
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let plugin = Arc::new(PluginExecutionProvider::new(
        NativePluginSpec::host(
            path.into(),
            Some("ane".into()),
            "ane",
            "ane",
            Default::default(),
            HostPluginPlacement::Exclusive,
        )?,
        cpu.clone(),
    )?);
    let (g, data) = transformer::<M, D>();
    let mut reference = InferenceSession::builder()
        .model_graph(g.clone(), Arc::new(Default::default()))
        .execution_provider(cpu)
        .build()?;
    let t = Instant::now();
    let mut session = InferenceSession::builder()
        .model_graph(g, Arc::new(Default::default()))
        .execution_provider(plugin)
        .build()?;
    println!("ANE session build {:?}", t.elapsed());
    assert_eq!(session.graph().num_nodes(), 1);
    assert!(session.graph().nodes().values().all(is_plugin_fused_node));
    for sign in [1., -1.] {
        let values: Vec<_> = data
            .iter()
            .map(|x| f16::from_f32(sign * x.to_f32()))
            .collect();
        let x = Tensor::from_raw(Float16, vec![M, D], bytemuck::cast_slice(&values))?;
        let expect = reference.run(&[("x", &x)])?;
        let actual = session.run(&[("x", &x)])?;
        let read = |t: &Tensor| {
            t.as_bytes()
                .chunks_exact(2)
                .map(|p| f16::from_le_bytes([p[0], p[1]]).to_f32())
                .collect::<Vec<_>>()
        };
        let (a, b) = (read(&expect[0]), read(&actual[0]));
        assert_eq!(a.len(), M * D);
        assert_eq!(b.len(), a.len());
        let mut max = 0f32;
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            let diff = (x - y).abs();
            assert!(diff < 0.005, "output {i}: CPU {x}, ANE {y}");
            max = max.max(diff);
        }
        println!("max abs error {max}");
        if sign > 0. {
            for (label, s) in [("cpu", &mut reference), ("ane", &mut session)] {
                let mut samples = Vec::new();
                for i in 0..111 {
                    let start = Instant::now();
                    std::hint::black_box(s.run(&[("x", &x)])?);
                    if i >= 10 {
                        samples.push(start.elapsed());
                    }
                }
                samples.sort();
                println!("{label} p50 {:?} p95 {:?}", samples[50], samples[95]);
            }
        }
    }
    Ok(())
}
