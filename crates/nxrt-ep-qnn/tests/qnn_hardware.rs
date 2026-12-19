//! Real Qualcomm QAIRT hardware integration tests (`QnnHtp.dll` Hexagon NPU + `QnnGpu.dll`
//! Adreno GPU + `QnnSystem.dll`).
//!
//! Marked `#[ignore]` so CI hosts without Qualcomm QAIRT hardware stay green.
//! Run on a Qualcomm device (e.g. Snapdragon X Elite Windows ARM64) with:
//! `QNN_TEST_LIB_DIR=<dir-with-QnnHtp-and-QnnGpu> cargo test -p nxrt-ep-qnn --test qnn_hardware -- --ignored --nocapture`

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use nxrt_ep_qnn::{
    BwFloatBlockBitwidth, GpuPrecision, HtpPerformanceMode, HtpPrecision, QnnCompiledGraphKernel,
    QnnConfig, QnnRuntime, QnnSharedContext, compile_partition, partition_graph,
};
use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};

fn qnn_lib_dir() -> PathBuf {
    std::env::var_os("QNN_TEST_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(r"C:\Users\manfr\work\qnn-env\Lib\site-packages\onnxruntime_qnn")
        })
}

fn add_val(g: &mut Graph, name: &str, dt: DataType, dims: &[usize]) -> ValueId {
    g.create_named_value(name, dt, static_shape(dims.iter().copied()))
}

fn set_inline_init(g: &mut Graph, vid: ValueId, dt: DataType, dims: Vec<usize>, bytes: Vec<u8>) {
    g.set_initializer(
        vid,
        WeightRef::Inline(Arc::new(TensorData::from_raw(dt, dims, bytes))),
    );
}

fn add_f32_init(g: &mut Graph, name: &str, dims: &[usize], vals: &[f32]) -> ValueId {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let vid = add_val(g, name, DataType::Float32, dims);
    g.set_initializer(
        vid,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            dims.to_vec(),
            bytes,
        ))),
    );
    vid
}

fn add_f16_init(g: &mut Graph, name: &str, dims: &[usize], vals: &[f32]) -> ValueId {
    let bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect();
    let vid = add_val(g, name, DataType::Float16, dims);
    g.set_initializer(
        vid,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float16,
            dims.to_vec(),
            bytes,
        ))),
    );
    vid
}

#[test]
#[ignore = "requires Qualcomm QAIRT libraries and both HTP and Adreno GPU hardware"]
fn legacy_add_converts_and_runs_without_host_fallback() {
    use nxrt_ep_qnn::{QnnExecutionProvider, compiled_qnn_backend};
    use nxrt_session::{InferenceSession, Tensor};

    let mut graph = Graph::new();
    graph.set_opset_import("", 6);
    let x = add_val(&mut graph, "x", DataType::Float32, &[2, 2]);
    let bias = add_f32_init(&mut graph, "bias", &[2], &[1.0, -2.0]);
    let y = add_val(&mut graph, "y", DataType::Float32, &[2, 2]);
    graph.add_input(x);
    graph.add_output(y);
    let mut add = Node::new(NodeId(0), "Add", vec![Some(x), Some(bias)], vec![y]);
    add.attributes.insert("broadcast".into(), Attribute::Int(1));
    graph.insert_node(add);
    let input = Tensor::from_f32(&[2, 2], &[3.0, 4.0, -5.0, 6.0]).unwrap();

    for config in [QnnConfig::htp(), QnnConfig::gpu()] {
        let backend = config.backend;
        let ep = QnnExecutionProvider::new(config.with_library_dir(qnn_lib_dir()));
        let mut session = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .execution_provider(Arc::new(ep))
            .option("opset_conversion", "strict")
            .build()
            .unwrap_or_else(|error| panic!("{backend:?} could not build converted Add: {error}"));
        assert_eq!(session.graph().opset_import(""), Some(29));
        let nodes = session.graph().nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            compiled_qnn_backend(nodes.values().next().unwrap()),
            Some(backend)
        );
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [4.0, 2.0, -4.0, 4.0]
        );
    }
}

fn build_fp16_mlp_graph(
    seq: usize,
    hidden: usize,
    inter: usize,
    w_up: &[f32],
    w_down: &[f32],
    b_down: &[f32],
) -> Graph {
    let mut g = Graph::new();
    g.ensure_opset_import("", 21);
    let x = add_val(&mut g, "x", DataType::Float16, &[1, seq, hidden]);
    let wu = add_f16_init(&mut g, "w_up", &[hidden, inter], w_up);
    let wd = add_f16_init(&mut g, "w_down", &[inter, hidden], w_down);
    let bd = add_f16_init(&mut g, "b_down", &[hidden], b_down);

    let h1 = add_val(&mut g, "h1", DataType::Float16, &[1, seq, inter]);
    let h2 = add_val(&mut g, "h2", DataType::Float16, &[1, seq, inter]);
    let h3 = add_val(&mut g, "h3", DataType::Float16, &[1, seq, hidden]);
    let y = add_val(&mut g, "y", DataType::Float16, &[1, seq, hidden]);

    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(wu)],
        vec![h1],
    ));
    g.insert_node(Node::new(NodeId(0), "Silu", vec![Some(h1)], vec![h2]));
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(h2), Some(wd)],
        vec![h3],
    ));
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(h3), Some(bd)],
        vec![y],
    ));

    g.set_inputs(vec![x]);
    g.set_outputs(vec![y]);
    g
}

fn ref_mlp_f32(
    x: &[f32],
    seq: usize,
    hidden: usize,
    inter: usize,
    w_up: &[f32],
    w_down: &[f32],
    b_down: &[f32],
) -> Vec<f32> {
    let mut h = vec![0.0f32; seq * inter];
    for s in 0..seq {
        for j in 0..inter {
            let mut acc = 0.0f32;
            for k in 0..hidden {
                acc += x[s * hidden + k] * w_up[k * inter + j];
            }
            let sig = 1.0 / (1.0 + (-acc).exp());
            h[s * inter + j] = acc * sig;
        }
    }
    let mut out = vec![0.0f32; seq * hidden];
    for s in 0..seq {
        for j in 0..hidden {
            let mut acc = b_down[j];
            for k in 0..inter {
                acc += h[s * inter + k] * w_down[k * hidden + j];
            }
            out[s * hidden + j] = acc;
        }
    }
    out
}

fn f32_slice_to_f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect()
}

fn f16_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| half::f16::from_le_bytes(c.try_into().unwrap()).to_f32())
        .collect()
}

#[cfg(all(windows, target_arch = "aarch64"))]
#[test]
#[ignore = "requires signed Qualcomm QAIRT HTP and FastRPC read-only DMA imports"]
fn htp_real_hardware_mapped_context_holds_file_until_last_graph() {
    const ROWS: usize = 32;
    const K: usize = 512;
    const N: usize = 2048;
    let runtime = QnnRuntime::new(
        QnnConfig::htp()
            .with_library_dir(qnn_lib_dir())
            .with_htp(|h| {
                h.precision = HtpPrecision::Float16;
                h.performance_mode = HtpPerformanceMode::Balanced;
            }),
    )
    .expect("initialize the signed HTP provider");
    let mut g = Graph::new();
    g.ensure_opset_import("", 29);
    let x = add_val(&mut g, "x", DataType::Float16, &[1, ROWS, K]);
    let weights: Vec<f32> = (0..K * N)
        .map(|i| ((i * 19 + (i / N) * 11) as i32 % 251 - 125) as f32 / 1024.)
        .collect();
    let w = add_f16_init(&mut g, "w", &[K, N], &weights);
    let y = add_val(&mut g, "y", DataType::Float16, &[1, ROWS, N]);
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    g.set_inputs(vec![x]);
    g.set_outputs(vec![y]);
    g.validate().expect("valid standard ONNX projection");

    let context = QnnSharedContext::new(Arc::clone(&runtime)).unwrap();
    let partitions = partition_graph(&context, &g, None, false).unwrap();
    let [partition] = partitions.as_slice() else {
        panic!("expected one HTP partition");
    };
    let name = "mapped_context_projection".to_owned();
    let compiled = compile_partition(&context, &g, None, partition, name.clone()).unwrap();
    let inputs = compiled.input_specs().to_vec();
    let outputs = compiled.output_specs().to_vec();
    let folder = tempfile::tempdir().expect("create isolated context directory");
    let path = folder.path().join("projection.bin");
    std::fs::write(&path, context.serialize_binary().unwrap()).expect("write native HTP context");
    drop(compiled);
    drop(context);

    let copied = QnnSharedContext::from_binary_file(Arc::clone(&runtime), &path).unwrap();
    let copied =
        QnnCompiledGraphKernel::new(copied, name.clone(), inputs.clone(), outputs.clone()).unwrap();
    let mapped = QnnSharedContext::from_mapped_binary_file(runtime, &path)
        .expect("load the native context with real read-only DMA imports");
    let mapped_kernel =
        QnnCompiledGraphKernel::new(Arc::clone(&mapped), name, inputs, outputs).unwrap();
    drop(mapped);
    let open_for_write = || std::fs::OpenOptions::new().write(true).open(&path);
    assert_eq!(
        open_for_write().unwrap_err().raw_os_error(),
        Some(windows_sys::Win32::Foundation::ERROR_SHARING_VIOLATION as i32),
        "the live graph must retain the Windows file-sharing lease",
    );
    for seed in [11, 37] {
        let x: Vec<_> = (0..ROWS * K)
            .flat_map(|i| {
                half::f16::from_f32(((i * seed % 251) as f32 - 125.) / 256.).to_le_bytes()
            })
            .collect();
        let (mut reference, mut actual) = (vec![0xff; ROWS * N * 2], vec![0xff; ROWS * N * 2]);
        copied.execute_raw(&[&x], &mut [&mut reference]).unwrap();
        mapped_kernel
            .execute_raw(&[&x], &mut [&mut actual])
            .unwrap();
        assert!(f16_bytes_to_f32_vec(&actual).iter().all(|v| v.is_finite()));
        assert!(
            actual == reference,
            "mapped projection changed device outputs for seed {seed}"
        );
    }
    drop(mapped_kernel);
    open_for_write().expect("the last graph did not release its mapped context and file lease");
}

#[test]
#[ignore = "requires Qualcomm QAIRT QnnHtp.dll + Hexagon NPU hardware"]
fn htp_real_hardware_broadcasts_a_rank_zero_constant() {
    let runtime = QnnRuntime::new(QnnConfig::htp().with_library_dir(qnn_lib_dir())).unwrap();
    let shared = QnnSharedContext::new(runtime).unwrap();
    let mut graph = Graph::new();
    graph.ensure_opset_import("", 29);
    let x = add_val(&mut graph, "x", DataType::Float16, &[2, 3]);
    let bias = add_f16_init(&mut graph, "bias", &[], &[2.0]);
    let y = add_val(&mut graph, "y", DataType::Float16, &[2, 3]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![y],
    ));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);

    let parts = partition_graph(&shared, &graph, None, false)
        .expect("HTP must claim scalar broadcast without CPU fallback");
    assert_eq!(parts.len(), 1);
    let kernel = compile_partition(&shared, &graph, None, &parts[0], "scalar_bias".into()).unwrap();
    let input = f32_slice_to_f16_bytes(&[-8.0, -2.0, -0.5, 0.0, 0.5, 8.0]);
    let mut output = [0; 12];
    kernel.execute_raw(&[&input], &mut [&mut output]).unwrap();
    assert_eq!(
        f16_bytes_to_f32_vec(&output),
        [-6.0, 0.0, 1.5, 2.0, 2.5, 10.0]
    );
}

#[test]
#[ignore = "requires Qualcomm QAIRT QnnHtp.dll + Hexagon NPU hardware"]
fn htp_real_hardware_fp16_and_cross_session_shared_context() {
    let lib_dir = qnn_lib_dir();
    let cfg = QnnConfig::htp().with_library_dir(&lib_dir).with_htp(|h| {
        h.performance_mode = HtpPerformanceMode::Burst;
        h.optimization_level = 3;
        h.precision = HtpPrecision::Float16;
        h.weight_sharing_enabled = true;
    });

    let runtime = QnnRuntime::new(cfg.clone()).expect("load QnnHtp.dll + init HTP runtime");
    println!(
        "[HTP] loaded provider={} api={:?} build={:?} perf_vote={}",
        runtime.library().provider_name(),
        runtime.api_version(),
        runtime.build_id(),
        runtime.has_htp_perf_vote()
    );

    let hidden = 128;
    let inter = 256;
    let w_up: Vec<f32> = (0..hidden * inter)
        .map(|i| (((i * 37) % 19) as f32 - 9.0) * 0.01)
        .collect();
    let w_down: Vec<f32> = (0..inter * hidden)
        .map(|i| (((i * 53) % 17) as f32 - 8.0) * 0.01)
        .collect();
    let b_down: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.002 - 0.1).collect();

    // 1. Two independent sessions (`ar64_prefill` + `ar1_decode`) sharing ONE `QnnSharedContext`!
    let shared = QnnSharedContext::new(Arc::clone(&runtime)).expect("create shared HTP QnnContext");
    let g_ar64 = build_fp16_mlp_graph(64, hidden, inter, &w_up, &w_down, &b_down);
    let g_ar1 = build_fp16_mlp_graph(1, hidden, inter, &w_up, &w_down, &b_down);

    let t0 = Instant::now();
    let p64 = partition_graph(&shared, &g_ar64, None, false).expect("partition AR-64 on HTP");
    let k64 = compile_partition(&shared, &g_ar64, None, &p64[0], "ar64_prefill".into())
        .expect("compile AR-64 on HTP");
    let p1 = partition_graph(&shared, &g_ar1, None, false).expect("partition AR-1 on HTP");
    let k1 = compile_partition(&shared, &g_ar1, None, &p1[0], "ar1_decode".into())
        .expect("compile AR-1 on HTP");
    println!(
        "[HTP] compiled AR-64 + AR-1 in {:.1} ms | stats={:?}",
        t0.elapsed().as_secs_f64() * 1e3,
        shared.stats()
    );
    assert_eq!(shared.stats().unique_weights, 3);
    assert_eq!(shared.stats().deduplicated_weight_hits, 3);
    assert!(shared.stats().deduplicated_bytes_saved > 0);

    // 2. Verify live numerical accuracy on Hexagon NPU for both AR-1 and AR-64.
    let x1: Vec<f32> = (0..hidden).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let x1_bytes = f32_slice_to_f16_bytes(&x1);
    let mut y1_bytes = vec![0u8; hidden * 2];
    k1.execute_raw(&[&x1_bytes], &mut [&mut y1_bytes])
        .expect("execute AR-1 on HTP");
    let y1 = f16_bytes_to_f32_vec(&y1_bytes);
    let y1_ref = ref_mlp_f32(&x1, 1, hidden, inter, &w_up, &w_down, &b_down);
    let max_err1 = y1
        .iter()
        .zip(y1_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("[HTP] AR-1 max_abs_err={max_err1:.6}");
    assert!(max_err1 < 0.05, "HTP AR-1 max_abs_err={max_err1}");

    let x64: Vec<f32> = (0..64 * hidden)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.08)
        .collect();
    let x64_bytes = f32_slice_to_f16_bytes(&x64);
    let mut y64_bytes = vec![0u8; 64 * hidden * 2];
    k64.execute_raw(&[&x64_bytes], &mut [&mut y64_bytes])
        .expect("execute AR-64 on HTP");
    let y64 = f16_bytes_to_f32_vec(&y64_bytes);
    let y64_ref = ref_mlp_f32(&x64, 64, hidden, inter, &w_up, &w_down, &b_down);
    let max_err64 = y64
        .iter()
        .zip(y64_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("[HTP] AR-64 max_abs_err={max_err64:.6}");
    assert!(max_err64 < 0.05, "HTP AR-64 max_abs_err={max_err64}");

    // 3. Serialize BOTH graphs + ONE shared weight bank into ONE `.bin`, inspect via
    //    `QnnSystem.dll`, reload into a fresh `QnnSharedContext`, and re-execute!
    let bin = shared
        .serialize_binary()
        .expect("QnnContext_getBinary on HTP");
    println!(
        "[HTP] serialized shared AR-64+AR-1 .bin = {} bytes",
        bin.len()
    );
    if let Ok(meta) = shared.inspect_binary(&bin) {
        println!("[HTP] QnnSystem metadata: {meta:?}");
        assert!(meta.graph_names.contains(&"ar64_prefill".to_string()));
        assert!(meta.graph_names.contains(&"ar1_decode".to_string()));
    }

    let reloaded = QnnSharedContext::from_binary(Arc::clone(&runtime), &bin)
        .expect("QnnContext_createFromBinary on HTP");
    let k1_rel = QnnCompiledGraphKernel::new(
        Arc::clone(&reloaded),
        "ar1_decode".into(),
        k1.input_specs().to_vec(),
        k1.output_specs().to_vec(),
    )
    .unwrap();
    let k64_rel = QnnCompiledGraphKernel::new(
        Arc::clone(&reloaded),
        "ar64_prefill".into(),
        k64.input_specs().to_vec(),
        k64.output_specs().to_vec(),
    )
    .unwrap();

    let mut y1_rel = vec![0u8; hidden * 2];
    k1_rel
        .execute_raw(&[&x1_bytes], &mut [&mut y1_rel])
        .expect("execute reloaded AR-1 on HTP");
    assert_eq!(
        y1_bytes, y1_rel,
        "reloaded AR-1 output must match live output bit-for-bit"
    );

    let mut y64_rel = vec![0u8; 64 * hidden * 2];
    k64_rel
        .execute_raw(&[&x64_bytes], &mut [&mut y64_rel])
        .expect("execute reloaded AR-64 on HTP");
    assert_eq!(
        y64_bytes, y64_rel,
        "reloaded AR-64 output must match live output bit-for-bit"
    );

    // Warm latency measurement on HTP.
    for _ in 0..5 {
        k1_rel
            .execute_raw(&[&x1_bytes], &mut [&mut y1_rel])
            .unwrap();
    }
    let iters = 50;
    let t_run = Instant::now();
    for _ in 0..iters {
        k1_rel
            .execute_raw(&[&x1_bytes], &mut [&mut y1_rel])
            .unwrap();
    }
    println!(
        "[HTP] reloaded AR-1 MLP avg latency = {:.3} ms ({iters} iters)",
        t_run.elapsed().as_secs_f64() * 1e3 / iters as f64
    );
    // Compare single shared `.bin` size against separate non-shared `.bin`s on a 2 MiB weight
    // matrix to prove QnnHtp weight sharing stores shared weights once!
    let big_k = 1024usize;
    let big_n = 1024usize;
    let big_w: Vec<f32> = (0..big_k * big_n)
        .map(|i| (((i * 17) % 13) as f32 - 6.0) * 0.005)
        .collect();
    let big_b: Vec<f32> = vec![0.0f32; big_n];
    let make_big_lin = |seq: usize| {
        let mut g = Graph::new();
        g.ensure_opset_import("", 21);
        let x = add_val(&mut g, "x", DataType::Float16, &[1, seq, big_k]);
        let w = add_f16_init(&mut g, "w", &[big_k, big_n], &big_w);
        let b = add_f16_init(&mut g, "b", &[big_n], &big_b);
        let mm = add_val(&mut g, "mm", DataType::Float16, &[1, seq, big_n]);
        let y = add_val(&mut g, "y", DataType::Float16, &[1, seq, big_n]);
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w)],
            vec![mm],
        ));
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(mm), Some(b)],
            vec![y],
        ));
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);
        g
    };
    let big_shared = QnnSharedContext::new(Arc::clone(&runtime)).unwrap();
    let g_b64 = make_big_lin(64);
    let g_b1 = make_big_lin(1);
    let pb64 = partition_graph(&big_shared, &g_b64, None, false).unwrap();
    let _ = compile_partition(&big_shared, &g_b64, None, &pb64[0], "big_ar64".into()).unwrap();
    let pb1 = partition_graph(&big_shared, &g_b1, None, false).unwrap();
    let _ = compile_partition(&big_shared, &g_b1, None, &pb1[0], "big_ar1".into()).unwrap();
    let shared_big_bin = big_shared.serialize_binary().unwrap();

    let unshared_1 = QnnSharedContext::new(Arc::clone(&runtime)).unwrap();
    let p_u1 = partition_graph(&unshared_1, &g_b64, None, false).unwrap();
    let _ = compile_partition(&unshared_1, &g_b64, None, &p_u1[0], "solo_ar64".into()).unwrap();
    let solo1_len = unshared_1.serialize_binary().unwrap().len();
    let unshared_2 = QnnSharedContext::new(Arc::clone(&runtime)).unwrap();
    let p_u2 = partition_graph(&unshared_2, &g_b1, None, false).unwrap();
    let _ = compile_partition(&unshared_2, &g_b1, None, &p_u2[0], "solo_ar1".into()).unwrap();
    let solo2_len = unshared_2.serialize_binary().unwrap().len();
    println!(
        "[HTP Weight Sharing Proof] 2 MiB FP16 weight: shared(AR-64+AR-1) = {} B vs solo1+solo2 = {} B ({:.2}x smaller)",
        shared_big_bin.len(),
        solo1_len + solo2_len,
        (solo1_len + solo2_len) as f64 / shared_big_bin.len() as f64,
    );
    assert!(
        shared_big_bin.len() < (solo1_len + solo2_len) * 3 / 4,
        "shared context binary ({}) should be significantly smaller than 2x solo ({})",
        shared_big_bin.len(),
        solo1_len + solo2_len
    );
}

#[test]
#[ignore = "requires Qualcomm QAIRT QnnHtp.dll + Hexagon NPU hardware"]
fn htp_real_hardware_qdq_int4_block32_and_uint16_session() {
    let lib_dir = qnn_lib_dir();
    let cfg = QnnConfig::htp().with_library_dir(&lib_dir).with_htp(|h| {
        h.performance_mode = HtpPerformanceMode::Burst;
        h.optimization_level = 3;
        h.precision = HtpPrecision::Default;
    });

    let runtime = QnnRuntime::new(cfg.clone()).expect("init HTP runtime for QDQ");
    let shared = QnnSharedContext::new(Arc::clone(&runtime)).expect("create HTP context");

    // Full-QDQ W4A16: standard ONNX opset 21 `QuantizeLinear(uint16) -> DequantizeLinear ->
    // MatMul(x, DequantizeLinear(INT4, axis=0, block_size=32)) -> QuantizeLinear(uint16) -> DequantizeLinear`!
    // The EP can fuse the interior QDQ with LPBQ weights and fixed-point activation I/O.
    let k = 128usize;
    let n = 64usize;
    let mut g = Graph::new();
    g.ensure_opset_import("", 21);

    let x = add_val(&mut g, "x", DataType::Float32, &[1, 1, k]);
    let act_scale = add_f32_init(&mut g, "act_s", &[], &[1.0 / 32767.0 * 4.0]);
    let act_zp = add_val(&mut g, "act_zp", DataType::Uint16, &[]);
    g.set_initializer(
        act_zp,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Uint16,
            vec![],
            32768u16.to_le_bytes().to_vec(),
        ))),
    );
    let x_q = add_val(&mut g, "x_q", DataType::Uint16, &[1, 1, k]);
    let x_dq = add_val(&mut g, "x_dq", DataType::Float32, &[1, 1, k]);
    g.insert_node(Node::new(
        NodeId(0),
        "QuantizeLinear",
        vec![Some(x), Some(act_scale), Some(act_zp)],
        vec![x_q],
    ));
    g.insert_node(Node::new(
        NodeId(0),
        "DequantizeLinear",
        vec![Some(x_q), Some(act_scale), Some(act_zp)],
        vec![x_dq],
    ));

    let mut packed = vec![0u8; (k * n).div_ceil(2)];
    let mut w_i8 = vec![0i8; k * n];
    for idx in 0..(k * n) {
        let v: i8 = ((idx % 7) as i8) - 3; // [-3..=3]
        w_i8[idx] = v;
        let nib = (v as u8) & 0x0F;
        if idx % 2 == 0 {
            packed[idx / 2] |= nib;
        } else {
            packed[idx / 2] |= nib << 4;
        }
    }
    let w = add_val(&mut g, "w_int4", DataType::Int4, &[k, n]);
    g.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int4,
            vec![k, n],
            packed,
        ))),
    );
    let blocks = k / 32;
    // Each block scale must be an exact product of its channel scale and a
    // 4-bit code. Keep nonuniform blocks without requiring a second quantization.
    let scales: Vec<f32> = (0..blocks * n)
        .map(|i| (5 + i % 5) as f32 / 128.0)
        .collect();
    let s = add_f32_init(&mut g, "w_scale", &[blocks, n], &scales);
    let dq_out = add_val(&mut g, "w_fp", DataType::Float32, &[k, n]);
    let mut dq = Node::new(
        NodeId(0),
        "DequantizeLinear",
        vec![Some(w), Some(s)],
        vec![dq_out],
    );
    dq.attributes.insert("axis".into(), Attribute::Int(0));
    dq.attributes
        .insert("block_size".into(), Attribute::Int(32));
    g.insert_node(dq);

    let mm_fp = add_val(&mut g, "mm_fp", DataType::Float32, &[1, 1, n]);
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x_dq), Some(dq_out)],
        vec![mm_fp],
    ));

    let out_scale = add_f32_init(&mut g, "out_s", &[], &[1.0 / 32767.0 * 32.0]);
    let mm_q = add_val(&mut g, "mm_q", DataType::Uint16, &[1, 1, n]);
    let y = add_val(&mut g, "y", DataType::Float32, &[1, 1, n]);
    g.insert_node(Node::new(
        NodeId(0),
        "QuantizeLinear",
        vec![Some(mm_fp), Some(out_scale), Some(act_zp)],
        vec![mm_q],
    ));
    g.insert_node(Node::new(
        NodeId(0),
        "DequantizeLinear",
        vec![Some(mm_q), Some(out_scale), Some(act_zp)],
        vec![y],
    ));
    g.set_inputs(vec![x]);
    g.set_outputs(vec![y]);

    let parts = partition_graph(&shared, &g, None, false).expect("partition full-QDQ W4A16 on HTP");
    let [partition] = parts.as_slice() else {
        panic!("full-QDQ fixture should compile as one HTP partition");
    };
    let mut inputs = partition
        .units
        .iter()
        .flat_map(|unit| &unit.ops)
        .flat_map(|op| &op.inputs);
    assert!(
        inputs.any(|tensor| matches!(
            tensor,
            nxrt_ep_qnn::lowering::LoweredTensor::StaticConstant {
                quant: nxrt_ep_qnn::shared_context::QuantEncoding::BlockwiseExpansion { .. },
                ..
            }
        )),
        "the exact block-scale fixture must use LPBQ on HTP"
    );
    let kernel = compile_partition(&shared, &g, None, partition, "htp_lpbq_w4a16".into())
        .expect("compile full-QDQ W4A16 LPBQ on HTP");

    let x_vals: Vec<f32> = (0..k).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect();
    let x_bytes: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut y_bytes = vec![0u8; n * 4];
    kernel
        .execute_raw(&[&x_bytes], &mut [&mut y_bytes])
        .expect("run full-QDQ W4A16 LPBQ on HTP");
    let got: Vec<f32> = y_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    let mut expected = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = 0.0f32;
        for kk in 0..k {
            let sc = scales[(kk / 32) * n + j];
            acc += x_vals[kk] * (w_i8[kk * n + j] as f32 * sc);
        }
        expected[j] = acc;
    }
    let max_err = got
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "[HTP Full-QDQ W4A16 LPBQ] max_abs_err={max_err:.6} (got[0]={:.4}, exp[0]={:.4})",
        got[0], expected[0]
    );
    assert!(
        max_err < 0.02,
        "HTP Full-QDQ W4A16 LPBQ max_abs_err={max_err}"
    );

    // Warm latency benchmark of W4A16 LPBQ on Hexagon NPU.
    for _ in 0..5 {
        kernel
            .execute_raw(&[&x_bytes], &mut [&mut y_bytes])
            .unwrap();
    }
    let iters = 50;
    let t0 = Instant::now();
    for _ in 0..iters {
        kernel
            .execute_raw(&[&x_bytes], &mut [&mut y_bytes])
            .unwrap();
    }
    println!(
        "[HTP Full-QDQ W4A16 LPBQ] avg latency = {:.3} ms ({iters} iters)",
        t0.elapsed().as_secs_f64() * 1e3 / iters as f64
    );
}

#[test]
#[ignore = "requires signed Qualcomm QAIRT HTP with registered I/O on Hexagon NPU hardware"]
fn htp_real_hardware_opset29_runtime_a16w8_rhs_transpose() {
    use nxrt_ep_qnn::{
        ffi::{QNN_DATATYPE_SFIXED_POINT_8, QNN_DATATYPE_SFIXED_POINT_16},
        lowering::QnnParamSpec,
    };

    const M: usize = 32;
    const K: usize = 128;
    const N: usize = 64;
    const A_SCALE: f32 = 1.0 / 256.0;
    const W_SCALE: f32 = 1.0 / 8.0;
    const Y_SCALE: f32 = W_SCALE;

    let mut g = Graph::new();
    g.ensure_opset_import("", 29);
    let a = add_val(&mut g, "a", DataType::Int16, &[M, K]);
    let w = add_val(&mut g, "w", DataType::Int8, &[N, K]);
    let y = add_val(&mut g, "y", DataType::Int16, &[M, N]);
    let a_s = add_f32_init(&mut g, "a_s", &[], &[A_SCALE]);
    let w_s = add_f32_init(&mut g, "w_s", &[], &[W_SCALE]);
    let y_s = add_f32_init(&mut g, "y_s", &[], &[Y_SCALE]);
    let zp16 = add_val(&mut g, "zp16", DataType::Int16, &[]);
    set_inline_init(&mut g, zp16, DataType::Int16, vec![], vec![0, 0]);

    let a_fp = add_val(&mut g, "a_fp", DataType::Float32, &[M, K]);
    let w_fp = add_val(&mut g, "w_fp", DataType::Float32, &[N, K]);
    g.insert_node(Node::new(
        NodeId(0),
        "DequantizeLinear",
        vec![Some(a), Some(a_s), Some(zp16)],
        vec![a_fp],
    ));
    g.insert_node(Node::new(
        NodeId(0),
        "DequantizeLinear",
        vec![Some(w), Some(w_s)],
        vec![w_fp],
    ));
    let w_t = add_val(&mut g, "w_t", DataType::Float32, &[K, N]);
    let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(w_fp)], vec![w_t]);
    transpose
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![1, 0]));
    g.insert_node(transpose);
    let y_fp = add_val(&mut g, "y_fp", DataType::Float32, &[M, N]);
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a_fp), Some(w_t)],
        vec![y_fp],
    ));
    g.insert_node(Node::new(
        NodeId(0),
        "QuantizeLinear",
        vec![Some(y_fp), Some(y_s), Some(zp16)],
        vec![y],
    ));
    g.set_inputs(vec![a, w]);
    g.set_outputs(vec![y]);
    g.validate()
        .expect("valid standard opset 29 A16/W8 QDQ graph");

    let runtime = QnnRuntime::new(QnnConfig::htp().with_library_dir(qnn_lib_dir()))
        .expect("initialize the signed QAIRT HTP backend");
    let shared = QnnSharedContext::new(runtime).expect("create signed HTP context");
    let parts = partition_graph(&shared, &g, None, false).expect("partition without CPU fallback");
    let [partition] = parts.as_slice() else {
        panic!("expected exactly one HTP partition, got {parts:?}");
    };
    assert_eq!(partition.input_values, [a, w]);
    assert_eq!(partition.output_values, [y]);
    let [unit] = partition.units.as_slice() else {
        panic!("expected one full-QDQ unit, got {:?}", partition.units);
    };
    assert_eq!(unit.consumed_nodes.len(), 5);
    let [op] = unit.ops.as_slice() else {
        panic!("expected one HTP MatMul, got {:?}", unit.ops);
    };
    assert_eq!(op.qnn_op_type, "MatMul");
    assert!(op.params.contains(&QnnParamSpec::ScalarBool {
        name: "transpose_in1",
        value: true,
    }));

    let kernel = compile_partition(&shared, &g, None, partition, "runtime_a16w8".into())
        .expect("compile transposed runtime-weight MatMul on signed HTP");
    let kernel_debug = format!("{kernel:?}");
    assert!(
        kernel_debug.contains("zero_copy: true"),
        "signed HTP fixture requires registered I/O; check rpcmem support and QAIRT libraries: {kernel_debug}"
    );
    let [a_spec, w_spec] = kernel.input_specs() else {
        panic!(
            "expected A16 and W8 APP_WRITE inputs, got {:?}",
            kernel.input_specs()
        );
    };
    assert_eq!(a_spec.data_type, QNN_DATATYPE_SFIXED_POINT_16);
    assert_eq!(w_spec.onnx_name, "w");
    assert_eq!(w_spec.data_type, QNN_DATATYPE_SFIXED_POINT_8);
    assert_eq!(w_spec.dims, [N as u32, K as u32]);
    assert_eq!(w_spec.byte_len, N * K);
    assert_eq!(
        kernel.output_specs()[0].data_type,
        QNN_DATATYPE_SFIXED_POINT_16
    );

    let q: Vec<_> = (0..M * K)
        .map(|i| {
            let (m, k) = (i / K, i % K);
            ((k * 13 + m * 7) % 11 + m / 11) as i16 - 6
        })
        .collect();
    let a_bytes: Vec<_> = q.iter().flat_map(|&q| (q * 256).to_le_bytes()).collect();
    let [first, second] = [0, 1].map(|case| {
        let weights: Vec<_> = (0..N * K)
            .map(|i| ((i * (11 + 2 * case) + (i / K) * 3 + case * 7) % 17) as i8 - 8)
            .collect();
        let w_bytes: Vec<_> = weights.iter().map(|&x| x as u8).collect();
        let mut output = vec![0xa5; M * N * 2];
        kernel
            .execute_raw(&[&a_bytes, &w_bytes], &mut [&mut output])
            .unwrap_or_else(|error| {
                panic!("execute signed HTP with runtime weight set {case}: {error}")
            });
        for (i, &got) in output.as_chunks::<2>().0.iter().enumerate() {
            let (m, n) = (i / N, i % N);
            // A16 codes decode to q, and W8 and Y use the same scale.
            let expected: i32 = (0..K)
                .map(|k| i32::from(q[m * K + k]) * i32::from(weights[n * K + k]))
                .sum();
            assert_eq!(
                i32::from(i16::from_le_bytes(got)),
                expected,
                "weight set {case}, y[{m}, {n}]"
            );
        }
        output
    });
    assert_ne!(
        first, second,
        "changing only W8 must change the compiled partition output"
    );
}

#[test]
#[ignore = "requires Qualcomm QAIRT QnnHtp.dll + Hexagon NPU hardware"]
fn htp_real_hardware_opset29_int8_bw_float_block_a16_context_roundtrip() {
    htp_opset29_bw_float_block_a16_context_roundtrip(BwFloatBlockBitwidth::Int8);
}

#[test]
#[ignore = "requires Qualcomm QAIRT QnnHtp.dll + Hexagon NPU hardware"]
fn htp_real_hardware_opset29_int4_bw_float_block_a16_context_roundtrip() {
    htp_opset29_bw_float_block_a16_context_roundtrip(BwFloatBlockBitwidth::Int4);
}

fn htp_opset29_bw_float_block_a16_context_roundtrip(bitwidth: BwFloatBlockBitwidth) {
    use nxrt_ep_qnn::{QuantEncoding, lowering::LoweredTensor};

    const K: usize = 128;
    const N: usize = 96;
    const BLOCK: usize = 32;
    const A_SCALE: f32 = 1.0 / 32.0;
    const Y_SCALE: f32 = 1.0 / 256.0;
    const A_ZP: u16 = 32761;
    const Y_ZP: u16 = 32773;
    let runtime = QnnRuntime::new(
        QnnConfig::htp()
            .with_library_dir(qnn_lib_dir())
            .with_htp(|h| h.precision = HtpPrecision::Float16),
    )
    .expect("initialize the signed QAIRT HTP backend with explicit FP16 precision");
    let blocks = K / BLOCK;
    let (weight_dtype, code_modulus, code_center) = match bitwidth {
        BwFloatBlockBitwidth::Int4 => (DataType::Int4, 16, 8),
        BwFloatBlockBitwidth::Int8 => (DataType::Int8, 97, 48),
    };
    let code = |k: usize, n: usize| ((k * 7 + n * 37) % code_modulus) as i8 - code_center;
    let scale = |b: usize, n: usize| [16.0, 17.0, 19.0, 23.0][(b + n) % blocks] / 4096.0;
    let zero = |b: usize, n: usize| ((b * 5 + n * 3) % 15) as i8 - 7;
    let onnx_codes = |codes: Vec<u8>| {
        if bitwidth == BwFloatBlockBitwidth::Int4 {
            codes
                .chunks(2)
                .map(|p| (p[0] & 0x0f) | (p.get(1).copied().unwrap_or(0) << 4))
                .collect()
        } else {
            codes
        }
    };

    for (rows, transposed) in [(1, false), (128, true)] {
        let mut g = Graph::new();
        g.ensure_opset_import("", 29);
        let a_dims = [1, rows, K];
        let y_dims = [1, rows, N];
        let a_q = add_val(&mut g, "a", DataType::Uint16, &a_dims);
        let a_scale = add_f16_init(&mut g, "a_scale", &[], &[A_SCALE]);
        let a_zp = add_val(&mut g, "a_zp", DataType::Uint16, &[]);
        set_inline_init(
            &mut g,
            a_zp,
            DataType::Uint16,
            vec![],
            A_ZP.to_le_bytes().to_vec(),
        );
        let a_fp = add_val(&mut g, "a_fp", DataType::Float16, &a_dims);
        g.insert_node(Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(a_q), Some(a_scale), Some(a_zp)],
            vec![a_fp],
        ));

        let w_dims = if transposed { [N, K] } else { [K, N] };
        let s_dims = if transposed { [N, blocks] } else { [blocks, N] };
        let coordinates = |i: usize, contraction: usize| {
            if transposed {
                (i % contraction, i / contraction)
            } else {
                (i / N, i % N)
            }
        };
        let w_q = add_val(&mut g, "w", weight_dtype, &w_dims);
        let w_bytes = (0..K * N)
            .map(|i| {
                let (k, n) = coordinates(i, K);
                code(k, n) as u8
            })
            .collect();
        set_inline_init(
            &mut g,
            w_q,
            weight_dtype,
            w_dims.to_vec(),
            onnx_codes(w_bytes),
        );
        let w_scales: Vec<_> = (0..blocks * N)
            .map(|i| {
                let (b, n) = coordinates(i, blocks);
                scale(b, n)
            })
            .collect();
        let w_scale = add_f16_init(&mut g, "w_scale", &s_dims, &w_scales);
        let w_zp = add_val(&mut g, "w_zp", weight_dtype, &s_dims);
        let w_zps = (0..blocks * N)
            .map(|i| {
                let (b, n) = coordinates(i, blocks);
                zero(b, n) as u8
            })
            .collect();
        set_inline_init(
            &mut g,
            w_zp,
            weight_dtype,
            s_dims.to_vec(),
            onnx_codes(w_zps),
        );
        let w_fp = add_val(&mut g, "w_fp", DataType::Float16, &w_dims);
        let mut dw = Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(w_q), Some(w_scale), Some(w_zp)],
            vec![w_fp],
        );
        dw.attributes
            .insert("axis".into(), Attribute::Int(i64::from(transposed)));
        dw.attributes
            .insert("block_size".into(), Attribute::Int(BLOCK as i64));
        g.insert_node(dw);
        let rhs = if transposed {
            let rhs = add_val(&mut g, "rhs", DataType::Float16, &[K, N]);
            let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(w_fp)], vec![rhs]);
            tr.attributes
                .insert("perm".into(), Attribute::Ints(vec![1, 0]));
            g.insert_node(tr);
            rhs
        } else {
            w_fp
        };
        let y_fp = add_val(&mut g, "y_fp", DataType::Float16, &y_dims);
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(a_fp), Some(rhs)],
            vec![y_fp],
        ));
        let y_scale = add_f16_init(&mut g, "y_scale", &[], &[Y_SCALE]);
        let y_zp = add_val(&mut g, "y_zp", DataType::Uint16, &[]);
        set_inline_init(
            &mut g,
            y_zp,
            DataType::Uint16,
            vec![],
            Y_ZP.to_le_bytes().to_vec(),
        );
        let y_q = add_val(&mut g, "y", DataType::Uint16, &y_dims);
        g.insert_node(Node::new(
            NodeId(0),
            "QuantizeLinear",
            vec![Some(y_fp), Some(y_scale), Some(y_zp)],
            vec![y_q],
        ));
        g.set_inputs(vec![a_q]);
        g.set_outputs(vec![y_q]);
        g.validate().expect("valid standard opset 29 QDQ graph");

        let shared =
            QnnSharedContext::new(Arc::clone(&runtime)).expect("create signed HTP context");
        let parts =
            partition_graph(&shared, &g, None, false).expect("partition without CPU fallback");
        let [partition] = parts.as_slice() else {
            panic!("expected exactly one HTP partition");
        };
        assert_eq!(partition.input_values, [a_q]);
        assert_eq!(partition.output_values, [y_q]);
        assert!(
            partition
                .units
                .iter()
                .flat_map(|u| &u.ops)
                .flat_map(|op| &op.inputs)
                .any(|t| {
                    matches!(
                        t,
                        LoweredTensor::StaticConstant {
                            quant: QuantEncoding::BwFloatBlock { bitwidth: lowered, .. },
                            ..
                        } if *lowered == bitwidth
                    )
                }),
            "the signed backend must validate BW_FLOAT_BLOCK, not a legacy fallback"
        );
        let name = format!("opset29_int{}_block_ar{rows}", bitwidth as u32);
        let kernel = compile_partition(&shared, &g, None, partition, name.clone())
            .expect("compile BW_FLOAT_BLOCK on the signed HTP device");

        let input: Vec<_> = (0..rows * K)
            .map(|i| (i32::from(A_ZP) + ((i * 13 + (i / K) * 11) % 41) as i32 - 20) as u16)
            .collect();
        let input_bytes: Vec<_> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut output = vec![0xff; rows * N * 2];
        kernel
            .execute_raw(&[&input_bytes], &mut [&mut output])
            .expect("execute native HTP MatMul");
        let round_fp16 = |v| half::f16::from_f32(v).to_f32();
        for (i, &got) in output.as_chunks::<2>().0.iter().enumerate() {
            let (row, n) = (i / N, i % N);
            let dot: f32 = (0..K)
                .map(|k| {
                    let b = k / BLOCK;
                    let a = round_fp16((f32::from(input[row * K + k]) - f32::from(A_ZP)) * A_SCALE);
                    let w = round_fp16(
                        f32::from(i16::from(code(k, n)) - i16::from(zero(b, n))) * scale(b, n),
                    );
                    a * w
                })
                .sum();
            let expected = (round_fp16(round_fp16(dot) / Y_SCALE).round_ties_even() as i32
                + i32::from(Y_ZP))
            .clamp(0, i32::from(u16::MAX)) as u16;
            let got = u16::from_le_bytes(got);
            assert!(
                got.abs_diff(expected) <= 1,
                "AR{rows} output[{row}, {n}]: got {got}, expected {expected}"
            );
        }

        let inputs = kernel.input_specs().to_vec();
        let outputs = kernel.output_specs().to_vec();
        let binary = shared
            .serialize_binary()
            .expect("save the compiled HTP context");
        drop(kernel);
        drop(shared);
        drop(parts);
        drop(g);
        let reloaded = QnnSharedContext::from_binary(Arc::clone(&runtime), &binary)
            .expect("reload the serialized HTP context");
        let kernel = QnnCompiledGraphKernel::new(reloaded, name, inputs, outputs).unwrap();
        let mut replay = vec![0xff; output.len()];
        kernel
            .execute_raw(&[&input_bytes], &mut [&mut replay])
            .expect("execute reloaded HTP MatMul");
        assert_eq!(
            replay, output,
            "AR{rows} reloaded A16 outputs must be bit-identical"
        );
    }
}

#[test]
#[ignore = "requires Qualcomm QAIRT QnnHtp.dll + Hexagon NPU hardware"]
fn htp_real_hardware_qwen25_05b_sized_block_and_gqa_benchmark() {
    let lib_dir = qnn_lib_dir();
    let cfg = QnnConfig::htp().with_library_dir(&lib_dir).with_htp(|h| {
        h.performance_mode = HtpPerformanceMode::Burst;
        h.optimization_level = 3;
        h.precision = HtpPrecision::Float16;
        h.weight_sharing_enabled = true;
    });
    let runtime = QnnRuntime::new(cfg).expect("init HTP runtime for Qwen2.5-0.5B block");
    let shared = QnnSharedContext::new(Arc::clone(&runtime)).expect("create shared HTP context");

    // Qwen2.5-0.5B real transformer block dimensions (hidden=896, intermediate=4864, GQA 14:2, head_dim=64).
    let hidden = 896usize;
    let inter = 4864usize;
    let w_up: Vec<f32> = (0..hidden * inter)
        .map(|i| (((i * 31) % 17) as f32 - 8.0) * 0.002)
        .collect();
    let w_down: Vec<f32> = (0..inter * hidden)
        .map(|i| (((i * 29) % 19) as f32 - 9.0) * 0.002)
        .collect();
    let b_down = vec![0.0f32; hidden];

    let g_ar64 = build_fp16_mlp_graph(64, hidden, inter, &w_up, &w_down, &b_down);
    let g_ar1 = build_fp16_mlp_graph(1, hidden, inter, &w_up, &w_down, &b_down);

    let t_comp = Instant::now();
    let p64 = partition_graph(&shared, &g_ar64, None, false).unwrap();
    let k64 =
        compile_partition(&shared, &g_ar64, None, &p64[0], "qwen05b_mlp_ar64".into()).unwrap();
    let p1 = partition_graph(&shared, &g_ar1, None, false).unwrap();
    let k1 = compile_partition(&shared, &g_ar1, None, &p1[0], "qwen05b_mlp_ar1".into()).unwrap();
    let bin = shared.serialize_binary().unwrap();
    println!(
        "[HTP Qwen2.5-0.5B 1-layer MLP FP16] compile(AR-64+AR-1)={:.1} ms | shared .bin={:.2} MiB | stats={:?}",
        t_comp.elapsed().as_secs_f64() * 1e3,
        bin.len() as f64 / (1024.0 * 1024.0),
        shared.stats()
    );

    let x1_b = f32_slice_to_f16_bytes(&vec![0.1f32; hidden]);
    let mut y1_b = vec![0u8; hidden * 2];
    for _ in 0..5 {
        k1.execute_raw(&[&x1_b], &mut [&mut y1_b]).unwrap();
    }
    let iters = 30;
    let t1 = Instant::now();
    for _ in 0..iters {
        k1.execute_raw(&[&x1_b], &mut [&mut y1_b]).unwrap();
    }
    let ar1_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

    let x64_b = f32_slice_to_f16_bytes(&vec![0.1f32; 64 * hidden]);
    let mut y64_b = vec![0u8; 64 * hidden * 2];
    for _ in 0..3 {
        k64.execute_raw(&[&x64_b], &mut [&mut y64_b]).unwrap();
    }
    let t64 = Instant::now();
    for _ in 0..10 {
        k64.execute_raw(&[&x64_b], &mut [&mut y64_b]).unwrap();
    }
    let ar64_ms = t64.elapsed().as_secs_f64() * 1e3 / 10.0;
    println!(
        "[HTP Qwen2.5-0.5B 1-layer MLP FP16] AR-1={ar1_ms:.3} ms (24L est {:.1} ms) | AR-64={ar64_ms:.3} ms ({:.0} tok/s 1L)",
        ar1_ms * 24.0,
        64.0 / (ar64_ms / 1e3)
    );

    // Also run standard opset 23 GQA Attention (14:2 heads, head_dim=64, kv=512) live on HTP!
    let mut ga = Graph::new();
    ga.ensure_opset_import("", 23);
    let q = add_val(&mut ga, "q", DataType::Float16, &[1, 14, 1, 64]);
    let k = add_val(&mut ga, "k", DataType::Float16, &[1, 2, 512, 64]);
    let v = add_val(&mut ga, "v", DataType::Float16, &[1, 2, 512, 64]);
    let out = add_val(&mut ga, "out", DataType::Float16, &[1, 14, 1, 64]);
    ga.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v)],
        vec![out],
    ));
    ga.set_inputs(vec![q, k, v]);
    ga.set_outputs(vec![out]);
    let pa = partition_graph(&shared, &ga, None, false).expect("partition opset 23 GQA on HTP");
    let ka = compile_partition(&shared, &ga, None, &pa[0], "qwen05b_gqa_kv512".into())
        .expect("compile opset 23 GQA on HTP");
    let q_b = f32_slice_to_f16_bytes(&vec![0.1f32; 14 * 64]);
    let k_b = f32_slice_to_f16_bytes(&vec![0.1f32; 2 * 512 * 64]);
    let v_b = f32_slice_to_f16_bytes(&vec![0.25f32; 2 * 512 * 64]);
    let mut o_b = vec![0u8; 14 * 64 * 2];
    for _ in 0..5 {
        ka.execute_raw(&[&q_b, &k_b, &v_b], &mut [&mut o_b])
            .unwrap();
    }
    let tg = Instant::now();
    for _ in 0..iters {
        ka.execute_raw(&[&q_b, &k_b, &v_b], &mut [&mut o_b])
            .unwrap();
    }
    let gqa_ms = tg.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let o_vals = f16_bytes_to_f32_vec(&o_b);
    let max_attn_err = o_vals
        .iter()
        .map(|&v| (v - 0.25).abs())
        .fold(0.0f32, f32::max);
    println!(
        "[HTP Qwen2.5-0.5B opset-23 GQA (14:2, D=64, KV=512)] max_abs_err={max_attn_err:.6} | AR-1 avg={gqa_ms:.3} ms"
    );
    assert!(max_attn_err < 1e-2);
}

#[test]
#[ignore = "requires Qualcomm QAIRT QnnGpu.dll + Adreno GPU hardware"]
fn gpu_real_hardware_fp16_gqa_attention_and_shared_context() {
    let lib_dir = qnn_lib_dir();
    let cfg = QnnConfig::gpu()
        .with_library_dir(&lib_dir)
        .with_gpu(|g| g.precision = GpuPrecision::Float16);

    let runtime = match QnnRuntime::new(cfg.clone()) {
        Ok(rt) => rt,
        Err(err) => {
            let msg = err.to_string();
            // On Windows ARM64 hosts where only OpenCL 1.1 / Microsoft OpenCLOn12 is installed,
            // QAIRT `QnnGpu.dll` returns `PLATFORM_NOT_SUPPORTED (1006)` or `CANNOT_INITIALIZE (4000)`.
            // Verify the crate degrades gracefully with an actionable OpenCL >= 2.0 diagnostic.
            if msg.contains("OpenCL >= 2.0") {
                println!("[GPU] QnnGpu.dll loaded & degraded gracefully: {msg}");
                return;
            }
            panic!("unexpected QnnGpu.dll initialization error: {msg}");
        }
    };
    println!(
        "[GPU] loaded provider={} api={:?} build={:?}",
        runtime.library().provider_name(),
        runtime.api_version(),
        runtime.build_id(),
    );

    let shared = QnnSharedContext::new(Arc::clone(&runtime)).expect("create Adreno GPU QnnContext");

    let hidden = 128;
    let inter = 256;
    let w_up: Vec<f32> = (0..hidden * inter)
        .map(|i| (((i * 37) % 19) as f32 - 9.0) * 0.01)
        .collect();
    let w_down: Vec<f32> = (0..inter * hidden)
        .map(|i| (((i * 53) % 17) as f32 - 8.0) * 0.01)
        .collect();
    let b_down: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.002 - 0.1).collect();

    let g_ar64 = build_fp16_mlp_graph(64, hidden, inter, &w_up, &w_down, &b_down);
    let g_ar1 = build_fp16_mlp_graph(1, hidden, inter, &w_up, &w_down, &b_down);

    let p64 = partition_graph(&shared, &g_ar64, None, false).expect("partition AR-64 on GPU");
    let k64 = compile_partition(&shared, &g_ar64, None, &p64[0], "gpu_ar64".into())
        .expect("compile AR-64 on GPU");
    let p1 = partition_graph(&shared, &g_ar1, None, false).expect("partition AR-1 on GPU");
    let k1 = compile_partition(&shared, &g_ar1, None, &p1[0], "gpu_ar1".into())
        .expect("compile AR-1 on GPU");
    println!("[GPU] shared context stats = {:?}", shared.stats());
    assert_eq!(shared.stats().unique_weights, 3);
    assert_eq!(shared.stats().deduplicated_weight_hits, 3);

    let x1: Vec<f32> = (0..hidden).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let x1_bytes = f32_slice_to_f16_bytes(&x1);
    let mut y1_bytes = vec![0u8; hidden * 2];
    k1.execute_raw(&[&x1_bytes], &mut [&mut y1_bytes])
        .expect("execute AR-1 on Adreno GPU");
    let y1 = f16_bytes_to_f32_vec(&y1_bytes);
    let y1_ref = ref_mlp_f32(&x1, 1, hidden, inter, &w_up, &w_down, &b_down);
    let max_err1 = y1
        .iter()
        .zip(y1_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("[GPU] AR-1 FP16 MLP max_abs_err={max_err1:.6}");
    assert!(max_err1 < 0.05, "GPU AR-1 max_abs_err={max_err1}");

    let x64: Vec<f32> = (0..64 * hidden)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.08)
        .collect();
    let x64_bytes = f32_slice_to_f16_bytes(&x64);
    let mut y64_bytes = vec![0u8; 64 * hidden * 2];
    k64.execute_raw(&[&x64_bytes], &mut [&mut y64_bytes])
        .expect("execute AR-64 on Adreno GPU");
    let y64 = f16_bytes_to_f32_vec(&y64_bytes);
    let y64_ref = ref_mlp_f32(&x64, 64, hidden, inter, &w_up, &w_down, &b_down);
    let max_err64 = y64
        .iter()
        .zip(y64_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("[GPU] AR-64 FP16 MLP max_abs_err={max_err64:.6}");
    assert!(max_err64 < 0.05, "GPU AR-64 max_abs_err={max_err64}");

    // Warm latency benchmark on Adreno GPU.
    for _ in 0..5 {
        k1.execute_raw(&[&x1_bytes], &mut [&mut y1_bytes]).unwrap();
    }
    let iters = 50;
    let t_run = Instant::now();
    for _ in 0..iters {
        k1.execute_raw(&[&x1_bytes], &mut [&mut y1_bytes]).unwrap();
    }
    println!(
        "[GPU] AR-1 FP16 MLP avg latency = {:.3} ms ({iters} iters)",
        t_run.elapsed().as_secs_f64() * 1e3 / iters as f64
    );

    // Also test standard opset 23 `Attention` (GQA 14:2 heads, head_dim=64) on Adreno GPU!
    let mut ga = Graph::new();
    ga.ensure_opset_import("", 23);
    let q = add_val(&mut ga, "q", DataType::Float16, &[1, 14, 1, 64]);
    let k = add_val(&mut ga, "k", DataType::Float16, &[1, 2, 16, 64]);
    let v = add_val(&mut ga, "v", DataType::Float16, &[1, 2, 16, 64]);
    let out = add_val(&mut ga, "out", DataType::Float16, &[1, 14, 1, 64]);
    ga.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v)],
        vec![out],
    ));
    ga.set_inputs(vec![q, k, v]);
    ga.set_outputs(vec![out]);

    let pa =
        partition_graph(&shared, &ga, None, false).expect("partition opset 23 Attention on GPU");
    let ka = compile_partition(&shared, &ga, None, &pa[0], "gpu_std_gqa".into())
        .expect("compile opset 23 Attention on GPU");
    let q_b = f32_slice_to_f16_bytes(&vec![0.1f32; 14 * 64]);
    let k_b = f32_slice_to_f16_bytes(&vec![0.1f32; 2 * 16 * 64]);
    let v_b = f32_slice_to_f16_bytes(&vec![0.25f32; 2 * 16 * 64]);
    let mut o_b = vec![0u8; 14 * 64 * 2];
    ka.execute_raw(&[&q_b, &k_b, &v_b], &mut [&mut o_b])
        .expect("execute opset 23 GQA Attention on Adreno GPU");
    let o_vals = f16_bytes_to_f32_vec(&o_b);
    let max_attn_err = o_vals
        .iter()
        .map(|&v| (v - 0.25).abs())
        .fold(0.0f32, f32::max);
    println!("[GPU] standard opset 23 GQA Attention (14:2, D=64) max_abs_err={max_attn_err:.6}");
    assert!(max_attn_err < 1e-2, "GPU GQA Attention err={max_attn_err}");

    // Check whether QnnGpu supports binary context serialization on QAIRT 2.53.0.
    match shared.serialize_binary() {
        Ok(bin) => println!("[GPU] QnnContext_getBinary succeeded: {} bytes", bin.len()),
        Err(err) => println!("[GPU] QnnContext_getBinary returned: {err}"),
    }
}

/// Real Hexagon HTP hardware test verifying:
/// 1. Multimodal Vision pipeline (`Conv2d` + `BatchNormalization` + `HardSwish` + `MaxPool` +
///    `DepthWiseConv2d` + `Resize` + `Clip` + `GlobalAveragePool` + `Flatten` + `LayerNormalization`)
/// 2. Multimodal Audio/General pipeline (`Pad` + `Conv1d` + `InstanceNormalization` + `LeakyRelu` +
///    `Elu` + `ReduceMax` + `ArgMax`)
/// 3. Dynamic runtime HTP power-mode switching (`Burst` -> `PowerSaver` -> `Disabled` -> `Burst`)
///    without rebuilding contexts.
#[test]
#[ignore = "requires Qualcomm QAIRT QnnHtp.dll + Hexagon NPU hardware"]
fn htp_real_hardware_multimodal_vision_audio_and_power() {
    let qnn_dir = qnn_lib_dir();
    let cfg = QnnConfig::htp().with_library_dir(&qnn_dir).with_htp(|h| {
        h.performance_mode = HtpPerformanceMode::Burst;
        h.optimization_level = 3;
        h.precision = HtpPrecision::Float16;
        h.weight_sharing_enabled = true;
        h.vtcm_size_mb = Some(8);
    });
    let runtime = QnnRuntime::new(cfg).expect("load real QnnHtp.dll");
    let shared = QnnSharedContext::new(Arc::clone(&runtime)).expect("create shared HTP context");

    let f32_bytes =
        |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

    // 1. Vision pipeline on real QnnHtp.dll.
    let mut gv = Graph::new();
    gv.ensure_opset_import("", 23);
    let img = add_val(&mut gv, "img", DataType::Float32, &[1, 3, 8, 8]);
    let w1 = add_val(&mut gv, "w1", DataType::Float32, &[4, 3, 3, 3]);
    set_inline_init(
        &mut gv,
        w1,
        DataType::Float32,
        vec![4, 3, 3, 3],
        f32_bytes(&[0.05; 4 * 3 * 3 * 3]),
    );
    let b1 = add_val(&mut gv, "b1", DataType::Float32, &[4]);
    set_inline_init(
        &mut gv,
        b1,
        DataType::Float32,
        vec![4],
        f32_bytes(&[0.1; 4]),
    );
    let c1 = add_val(&mut gv, "c1", DataType::Float32, &[1, 4, 8, 8]);
    let mut conv1 = Node::new(
        NodeId(0),
        "Conv",
        vec![Some(img), Some(w1), Some(b1)],
        vec![c1],
    );
    conv1
        .attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
    gv.insert_node(conv1);

    let bn_s = add_val(&mut gv, "bn_s", DataType::Float32, &[4]);
    let bn_b = add_val(&mut gv, "bn_b", DataType::Float32, &[4]);
    let bn_m = add_val(&mut gv, "bn_m", DataType::Float32, &[4]);
    let bn_v = add_val(&mut gv, "bn_v", DataType::Float32, &[4]);
    set_inline_init(
        &mut gv,
        bn_s,
        DataType::Float32,
        vec![4],
        f32_bytes(&[1.0; 4]),
    );
    set_inline_init(
        &mut gv,
        bn_b,
        DataType::Float32,
        vec![4],
        f32_bytes(&[0.0; 4]),
    );
    set_inline_init(
        &mut gv,
        bn_m,
        DataType::Float32,
        vec![4],
        f32_bytes(&[0.0; 4]),
    );
    set_inline_init(
        &mut gv,
        bn_v,
        DataType::Float32,
        vec![4],
        f32_bytes(&[1.0; 4]),
    );
    let bn_out = add_val(&mut gv, "bn_out", DataType::Float32, &[1, 4, 8, 8]);
    gv.insert_node(Node::new(
        NodeId(0),
        "BatchNormalization",
        vec![Some(c1), Some(bn_s), Some(bn_b), Some(bn_m), Some(bn_v)],
        vec![bn_out],
    ));

    let hswish = add_val(&mut gv, "hswish", DataType::Float32, &[1, 4, 8, 8]);
    gv.insert_node(Node::new(
        NodeId(0),
        "HardSwish",
        vec![Some(bn_out)],
        vec![hswish],
    ));

    let pooled = add_val(&mut gv, "pooled", DataType::Float32, &[1, 4, 4, 4]);
    let mut mp = Node::new(NodeId(0), "MaxPool", vec![Some(hswish)], vec![pooled]);
    mp.attributes
        .insert("kernel_shape".into(), Attribute::Ints(vec![2, 2]));
    mp.attributes
        .insert("strides".into(), Attribute::Ints(vec![2, 2]));
    gv.insert_node(mp);

    let wdw = add_val(&mut gv, "wdw", DataType::Float32, &[4, 1, 3, 3]);
    set_inline_init(
        &mut gv,
        wdw,
        DataType::Float32,
        vec![4, 1, 3, 3],
        f32_bytes(&[0.1; 4 * 3 * 3]),
    );
    let dw_out = add_val(&mut gv, "dw_out", DataType::Float32, &[1, 4, 4, 4]);
    let mut dw = Node::new(
        NodeId(0),
        "Conv",
        vec![Some(pooled), Some(wdw)],
        vec![dw_out],
    );
    dw.attributes.insert("group".into(), Attribute::Int(4));
    dw.attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
    gv.insert_node(dw);

    let resized = add_val(&mut gv, "resized", DataType::Float32, &[1, 4, 8, 8]);
    let mut rsz = Node::new(NodeId(0), "Resize", vec![Some(dw_out)], vec![resized]);
    rsz.attributes
        .insert("mode".into(), Attribute::String("linear".into()));
    gv.insert_node(rsz);

    let cmin = add_val(&mut gv, "cmin", DataType::Float32, &[1]);
    let cmax = add_val(&mut gv, "cmax", DataType::Float32, &[1]);
    set_inline_init(&mut gv, cmin, DataType::Float32, vec![1], f32_bytes(&[0.0]));
    set_inline_init(&mut gv, cmax, DataType::Float32, vec![1], f32_bytes(&[6.0]));
    let clipped = add_val(&mut gv, "clipped", DataType::Float32, &[1, 4, 8, 8]);
    gv.insert_node(Node::new(
        NodeId(0),
        "Clip",
        vec![Some(resized), Some(cmin), Some(cmax)],
        vec![clipped],
    ));

    let gap = add_val(&mut gv, "gap", DataType::Float32, &[1, 4, 1, 1]);
    gv.insert_node(Node::new(
        NodeId(0),
        "GlobalAveragePool",
        vec![Some(clipped)],
        vec![gap],
    ));

    let flat = add_val(&mut gv, "flat", DataType::Float32, &[1, 4]);
    gv.insert_node(Node::new(NodeId(0), "Flatten", vec![Some(gap)], vec![flat]));

    let ln_s = add_val(&mut gv, "ln_s", DataType::Float32, &[4]);
    set_inline_init(
        &mut gv,
        ln_s,
        DataType::Float32,
        vec![4],
        f32_bytes(&[1.0; 4]),
    );
    let v_out = add_val(&mut gv, "v_out", DataType::Float32, &[1, 4]);
    gv.insert_node(Node::new(
        NodeId(0),
        "LayerNormalization",
        vec![Some(flat), Some(ln_s)],
        vec![v_out],
    ));
    gv.set_inputs(vec![img]);
    gv.set_outputs(vec![v_out]);

    let pv = partition_graph(&shared, &gv, None, false).expect("partition vision pipeline on HTP");
    assert_eq!(
        pv.len(),
        1,
        "vision pipeline should fuse into 1 HTP partition"
    );
    let kv = compile_partition(&shared, &gv, None, &pv[0], "htp_vision_pipe".into())
        .expect("compile vision pipeline on HTP");

    let img_in = f32_bytes(&[0.5f32; 3 * 8 * 8]);
    let mut v_out_bytes = vec![0u8; 4 * 4];
    kv.execute_raw(&[&img_in], &mut [&mut v_out_bytes])
        .expect("execute vision pipeline on HTP");
    let v_vals: Vec<f32> = v_out_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert!(
        v_vals.iter().all(|v| v.is_finite()),
        "vision output non-finite: {v_vals:?}"
    );
    println!("[HTP-Multimodal] Vision pipeline executed on real HTP: out={v_vals:?}");

    // 2. Audio pipeline on real QnnHtp.dll (Pad -> Conv1d -> InstanceNorm -> LeakyRelu -> Elu -> ReduceMax).
    let mut ga = Graph::new();
    ga.ensure_opset_import("", 23);
    let mel = add_val(&mut ga, "mel", DataType::Float32, &[1, 4, 16]);
    let pads = add_val(&mut ga, "pads", DataType::Int64, &[6]);
    set_inline_init(
        &mut ga,
        pads,
        DataType::Int64,
        vec![6],
        [0i64, 0, 1, 0, 0, 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    let padded = add_val(&mut ga, "padded", DataType::Float32, &[1, 4, 18]);
    ga.insert_node(Node::new(
        NodeId(0),
        "Pad",
        vec![Some(mel), Some(pads)],
        vec![padded],
    ));

    let w1d = add_val(&mut ga, "w1d", DataType::Float32, &[8, 4, 3]);
    set_inline_init(
        &mut ga,
        w1d,
        DataType::Float32,
        vec![8, 4, 3],
        f32_bytes(&[0.05; 8 * 4 * 3]),
    );
    let c1d = add_val(&mut ga, "c1d", DataType::Float32, &[1, 8, 16]);
    ga.insert_node(Node::new(
        NodeId(0),
        "Conv",
        vec![Some(padded), Some(w1d)],
        vec![c1d],
    ));

    let ins = add_val(&mut ga, "ins", DataType::Float32, &[8]);
    let inb = add_val(&mut ga, "inb", DataType::Float32, &[8]);
    set_inline_init(
        &mut ga,
        ins,
        DataType::Float32,
        vec![8],
        f32_bytes(&[1.0; 8]),
    );
    set_inline_init(
        &mut ga,
        inb,
        DataType::Float32,
        vec![8],
        f32_bytes(&[0.0; 8]),
    );
    let inorm = add_val(&mut ga, "inorm", DataType::Float32, &[1, 8, 16]);
    ga.insert_node(Node::new(
        NodeId(0),
        "InstanceNormalization",
        vec![Some(c1d), Some(ins), Some(inb)],
        vec![inorm],
    ));

    let lr = add_val(&mut ga, "lr", DataType::Float32, &[1, 8, 16]);
    ga.insert_node(Node::new(
        NodeId(0),
        "LeakyRelu",
        vec![Some(inorm)],
        vec![lr],
    ));

    let elu = add_val(&mut ga, "elu", DataType::Float32, &[1, 8, 16]);
    ga.insert_node(Node::new(NodeId(0), "Elu", vec![Some(lr)], vec![elu]));

    let rmax = add_val(&mut ga, "rmax", DataType::Float32, &[1, 8, 1]);
    let mut rm = Node::new(NodeId(0), "ReduceMax", vec![Some(elu)], vec![rmax]);
    rm.attributes
        .insert("axes".into(), Attribute::Ints(vec![-1]));
    ga.insert_node(rm);

    ga.set_inputs(vec![mel]);
    ga.set_outputs(vec![rmax]);

    let pa = partition_graph(&shared, &ga, None, false).expect("partition audio pipeline on HTP");
    assert_eq!(
        pa.len(),
        1,
        "audio pipeline should fuse into 1 HTP partition"
    );
    let ka = compile_partition(&shared, &ga, None, &pa[0], "htp_audio_pipe".into())
        .expect("compile audio pipeline on HTP");

    let mel_in = f32_bytes(
        &(0..4 * 16)
            .map(|i| (i as f32) * 0.02 - 0.5)
            .collect::<Vec<_>>(),
    );
    let mut a_out_bytes = vec![0u8; 8 * 4];
    ka.execute_raw(&[&mel_in], &mut [&mut a_out_bytes])
        .expect("execute audio pipeline on HTP");
    let a_vals: Vec<f32> = a_out_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert!(
        a_vals.iter().all(|v| v.is_finite()),
        "audio output non-finite: {a_vals:?}"
    );
    println!("[HTP-Multimodal] Audio pipeline executed on real HTP: out={a_vals:?}");

    // 3. Dynamic HTP power-mode switching on live hardware without rebuilding context.
    assert!(
        runtime
            .set_htp_performance_mode(HtpPerformanceMode::PowerSaver)
            .expect("switch to PowerSaver")
    );
    ka.execute_raw(&[&mel_in], &mut [&mut a_out_bytes])
        .expect("execute under PowerSaver");
    runtime
        .release_htp_power_vote()
        .expect("release HTP power vote");
    assert!(!runtime.has_htp_perf_vote());
    assert!(
        runtime
            .set_htp_performance_mode(HtpPerformanceMode::Burst)
            .expect("re-acquire Burst vote")
    );
    assert!(runtime.has_htp_perf_vote());
    kv.execute_raw(&[&img_in], &mut [&mut v_out_bytes])
        .expect("execute vision pipeline after Burst re-acquire");
    println!("[HTP-Power] Dynamic Burst -> PowerSaver -> Disabled -> Burst verified on real HTP!");
}
