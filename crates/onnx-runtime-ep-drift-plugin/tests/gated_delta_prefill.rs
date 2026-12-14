use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};
use std::{path::PathBuf, sync::Arc, time::Instant};

fn graph(n: usize, heads: usize, query_heads: usize, width: usize) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert("com.microsoft".into(), 1);
    let mut val = |name, ty, dims: &[usize]| {
        graph.create_named_value(name, ty, static_shape(dims.iter().copied()))
    };
    let input = val(
        "x",
        DataType::Float16,
        &[n, (2 * query_heads + heads) * width],
    );
    let offsets = val("offsets", DataType::Int32, &[2]);
    let gate = val("gate", DataType::Float32, &[n, heads]);
    let beta = val("beta", DataType::Float32, &[n, heads]);
    let state = val("initial", DataType::Float32, &[1, heads, width, width]);
    let a = val("a_log", DataType::Float32, &[heads]);
    let bias = val("dt_bias", DataType::Float32, &[heads]);
    let y = val("y", DataType::Float16, &[n, heads, width]);
    let present = val("present", DataType::Float32, &[1, heads, width, width]);
    for id in [input, offsets, gate, beta, state, a, bias] {
        graph.add_input(id);
    }
    for id in [y, present] {
        graph.add_output(id);
    }
    let mut node = Node::new(
        NodeId(0),
        "GatedDeltaNet",
        vec![
            Some(input),
            None,
            None,
            Some(offsets),
            Some(gate),
            Some(beta),
            Some(state),
            Some(a),
            Some(bias),
        ],
        vec![y, present],
    );
    node.domain = "com.microsoft".into();
    node.attributes
        .insert("qk_l2_norm".into(), Attribute::Int(1));
    node.attributes.insert(
        "gate_activation".into(),
        Attribute::String("softplus".into()),
    );
    node.attributes.insert(
        "beta_activation".into(),
        Attribute::String("sigmoid".into()),
    );
    graph.insert_node(node);
    graph
}

#[test]
#[ignore = "requires matched Metal Drift plugin and native libraries"]
fn benchmark() -> anyhow::Result<()> {
    let plugin = PathBuf::from(std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").unwrap());
    let ep = Arc::new(PluginExecutionProvider::new(
        onnx_runtime_session::plugin_interop::NativePluginSpec::host(
            plugin,
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            onnx_runtime_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?);
    let lengths =
        std::env::var("NXRT_GDN_BENCH_LENGTHS").unwrap_or_else(|_| "1,64,256,1024,2048".into());
    let output_dir = std::env::var_os("NXRT_GDN_OUTPUTS").map(PathBuf::from);
    let comparison_dir = std::env::var_os("NXRT_GDN_REFERENCE").map(PathBuf::from);
    let (h, hq, w) = (16, 8, 128);
    for n in lengths.split(',').map(|s| s.parse::<usize>().unwrap()) {
        let mut session = InferenceSession::builder()
            .model_graph(graph(n, h, hq, w), Arc::new(Default::default()))
            .execution_provider(ep.clone())
            .build()?;
        let pattern = |i: usize| {
            ((i.wrapping_mul(69069).wrapping_add(i / 101 * 191 + 1) % 1009) as f32 - 504.) / 2048.
        };
        let values: Vec<_> = (0..(n * (2 * hq + h) * w))
            .flat_map(|i| half::f16::from_f32(pattern(i)).to_bits().to_le_bytes())
            .collect();
        let x = Tensor::from_raw(DataType::Float16, vec![n, (2 * hq + h) * w], &values)?;
        let offsets = Tensor::from_raw(
            DataType::Int32,
            vec![2],
            &[0i32.to_le_bytes(), (n as i32).to_le_bytes()].concat(),
        )?;
        let gate = Tensor::from_f32(
            &[n, h],
            &(0..(n * h)).map(|i| pattern(i) - 3.).collect::<Vec<_>>(),
        )?;
        let beta = Tensor::from_f32(
            &[n, h],
            &(0..(n * h)).map(|i| pattern(i + 172)).collect::<Vec<_>>(),
        )?;
        let initial = Tensor::from_f32(
            &[1, h, w, w],
            &(0..(h * w * w))
                .map(|i| pattern(i) * 0.0625)
                .collect::<Vec<_>>(),
        )?;
        let a_log = Tensor::from_f32(&[h], &vec![-0.6; h])?;
        let dt_bias = Tensor::from_f32(&[h], &vec![0.0; h])?;
        let feeds = [
            ("x", &x),
            ("offsets", &offsets),
            ("gate", &gate),
            ("beta", &beta),
            ("initial", &initial),
            ("a_log", &a_log),
            ("dt_bias", &dt_bias),
        ];
        let first = session.run(&feeds)?;
        if let Some(path) = output_dir.as_ref() {
            for (i, value) in first.iter().enumerate() {
                std::fs::write(path.join(format!("{n}-{i}.bin")), value.as_bytes())?;
            }
        }
        if let Some(path) = comparison_dir.as_ref() {
            for (i, value) in first.iter().enumerate() {
                let reference = std::fs::read(path.join(format!("{n}-{i}.bin")))?;
                let element = if value.dtype == DataType::Float16 {
                    2
                } else {
                    4
                };
                let wide = |x: &[u8]| {
                    if element == 2 {
                        half::f16::from_bits(u16::from_le_bytes([x[0], x[1]])).to_f32()
                    } else {
                        f32::from_le_bytes(x.try_into().unwrap())
                    }
                };
                let diff = value
                    .as_bytes()
                    .chunks_exact(element)
                    .zip(reference.chunks_exact(element))
                    .map(|(a, b)| (wide(a) - wide(b)).abs())
                    .fold(0.0, f32::max);
                anyhow::ensure!(diff < 0.00006, "N={n} output={i}, max_error={diff}");
                println!("PARITY N={n} output={i} max_abs={diff}");
            }
        }
        for _ in 0..3 {
            session.run(&feeds)?;
        }
        let mut times = Vec::new();
        for _ in 0..9 {
            let t = Instant::now();
            std::hint::black_box(session.run(&feeds)?);
            times.push(t.elapsed().as_secs_f64() * 1000.);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "BENCH N={n} H={h} HQ={hq} K=V={w} median_ms={:.4} min_ms={:.4} max_ms={:.4}",
            times[4], times[0], times[8]
        );
    }
    Ok(())
}
