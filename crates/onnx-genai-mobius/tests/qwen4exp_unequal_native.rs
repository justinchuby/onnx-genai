//! Original mixed-storage Task with independent GDN8/QSA256/index128/RoPE64.
#[allow(dead_code)]
mod fixture {
    include!("support/qwen4exp_mixed_fixture.rs");
}
#[path = "support/qwen4exp_native_task.rs"]
mod task;
use fixture::{UNEQUAL_CHUNKS as CHUNKS, UNEQUAL_TOKENS as TOKENS};
use onnx_runtime_loader::gguf_index;
#[test]
fn qwen4_mixed_unequal_attention_index_partial_rope_native_all_states_and_eos_chunks() {
    let bytes = fixture::MixedQwen4Fixture::unequal_widths().single_file();
    assert!(
        bytes.len() < 16 * 1024 * 1024,
        "modest synthetic original storage"
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unequal.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    assert_eq!(
        index.tensors["blk.1.attn_q.weight"]
            .decoded_shape
            .as_deref(),
        Some(&[2048, 256][..])
    );
    assert_eq!(
        index.tensors["blk.1.indexer.q_proj.weight"]
            .decoded_shape
            .as_deref(),
        Some(&[512, 256][..])
    );
    assert_eq!(
        index.tensors["blk.1.attn_q_norm.weight"].storage.shape,
        &[256]
    );
    assert_eq!(
        index.tensors["blk.1.indexer.q_norm.weight"].storage.shape,
        &[128]
    );
    let (whole_hidden, whole_logits, whole) = task::run(&path, &[TOKENS.len()], &TOKENS);
    let (chunk_hidden, chunk_logits, chunked) = task::run(&path, &CHUNKS, &TOKENS);
    assert_eq!(whole_hidden.len(), chunk_hidden.len());
    assert_eq!(whole_logits.len(), chunk_logits.len());
    for (a, b) in whole_hidden
        .iter()
        .zip(&chunk_hidden)
        .chain(whole_logits.iter().zip(&chunk_logits))
    {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 2e-4 * (1. + b.abs()),
            "{a} != {b}"
        );
    }
    assert_eq!(whole.len(), 1);
    assert_eq!(chunked.len(), 5);
    for step in whole.iter().chain(&chunked) {
        let out = &step["outputs"];
        let count = step["query_start"].as_u64().unwrap() + step["query_length"].as_u64().unwrap();
        assert_eq!(out["key"]["shape"], serde_json::json!([1, 2, count, 256]));
        assert_eq!(out["value"]["shape"], serde_json::json!([1, 2, count, 256]));
        assert_eq!(
            out["pooled"]["shape"],
            serde_json::json!([1, count.div_ceil(4), 128])
        );
        assert_eq!(out["tail"]["shape"], serde_json::json!([1, 4, 256]));
        assert_eq!(out["grecurrent"]["shape"], serde_json::json!([1, 4, 8, 8]));
    }
    check_task_reference(&bytes, &whole, &chunked);
    if let Some(directory) = std::env::var_os("NXRT_QWEN4_UNEQUAL_ORACLE_EXPORT_DIR") {
        use std::io::Write;
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        let source = directory.join("synthetic-qwen4exp-unequal.gguf");
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&source)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        let document = serde_json::json!({"version":1,"synthetic":true,"source_gguf":source,"source_gguf_bytes":bytes.len(),"source_gguf_bytes_sequence":bytes,"tokens":[TOKENS],"whole":{"chunk_sizes":[TOKENS.len()],"steps":whole},"chunked":{"chunk_sizes":CHUNKS,"steps":chunked}});
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join("native.json"))
            .unwrap()
            .write_all(&serde_json::to_vec_pretty(&document).unwrap())
            .unwrap();
    }
}

#[test]
fn qwen4_unequal_indexer_actual_scores_use_index_width_and_partial_rotary_prefix() {
    use onnx_genai_mobius::{
        builder::{GraphBuilder, Limits, Module, Parameter},
        component::TensorBinding,
        gguf::qwen4exp_facts::{FactLimits, Qwen4ExpDefinition},
        nn::{
            CompressionCountLayout, IndexProjectionWeights, PooledKeyIndexer,
            PooledKeyIndexerConfig, PooledKeyIndexerInputs, PooledKeyIndexerWeights,
        },
    };
    use onnx_runtime_ir::DataType;
    use onnx_runtime_loader::KeyedWeightFile;
    use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
    let bytes = fixture::MixedQwen4Fixture::unequal_widths().single_file();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unequal-indexer.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    let facts = Qwen4ExpDefinition::from_index(
        &index,
        FactLimits {
            max_layers: 8,
            max_tensors: 1024,
            max_array_values: 1024,
        },
    )
    .unwrap();
    let g = facts.geometry();
    let parameter = |name: &str| {
        let t = &index.tensors[name];
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: t.storage.dtype,
            storage_shape: t.storage.shape.clone(),
            logical_shape: t
                .decoded_shape
                .clone()
                .unwrap_or_else(|| t.storage.shape.clone()),
            packed_format: t.packed_format.map(str::to_owned),
        })
    };
    let module = PooledKeyIndexer::new(
        PooledKeyIndexerConfig {
            hidden: g.hidden,
            query_heads: g.index_heads,
            head_width: g.index_width,
            rotary_width: g.rope_width,
            group_size: g.compression,
            dtype: DataType::Float32,
            norm_epsilon: g.epsilon,
            count_layout: CompressionCountLayout::Batched,
        },
        PooledKeyIndexerWeights {
            projection: IndexProjectionWeights::Separate {
                query: parameter("blk.1.indexer.q_proj.weight"),
                key: parameter("blk.1.indexer.k_proj.weight"),
            },
            query_norm: parameter("blk.1.indexer.q_norm.weight"),
            key_norm: parameter("blk.1.indexer.k_norm.weight"),
        },
    )
    .unwrap();
    let n = TOKENS.len();
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 1024,
        max_inline_bytes: 65536,
    });
    let hidden = graph
        .input(
            "hidden",
            DataType::Float32,
            vec![1.into(), n.into(), g.hidden.into()],
        )
        .unwrap();
    let cos = graph
        .input(
            "cos",
            DataType::Float32,
            vec![1.into(), n.into(), g.rope_width.into()],
        )
        .unwrap();
    let sin = graph
        .input(
            "sin",
            DataType::Float32,
            vec![1.into(), n.into(), g.rope_width.into()],
        )
        .unwrap();
    let counts = graph
        .input("counts", DataType::Int64, vec![1.into(), (n + 1).into()])
        .unwrap();
    let tail = graph
        .input(
            "tail",
            DataType::Float32,
            vec![
                1.into(),
                g.compression.into(),
                (g.index_width + 2 * g.rope_width).into(),
            ],
        )
        .unwrap();
    let pooled = graph
        .input(
            "pooled",
            DataType::Float32,
            vec![1.into(), 0.into(), g.index_width.into()],
        )
        .unwrap();
    let output = module
        .forward(
            &mut graph.ops(),
            PooledKeyIndexerInputs {
                hidden,
                cos,
                sin,
                boundary_counts: counts,
                tail,
                pooled_keys: pooled,
            },
        )
        .unwrap();
    graph.output("scores", &output.scores).unwrap();
    graph.output("next_pooled", &output.pooled_keys).unwrap();
    graph.output("next_tail", &output.tail).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph.finish().unwrap(), vec![KeyedWeightFile::gguf(&path)])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let hidden = Tensor::from_f32(
        &[1, n, g.hidden],
        &(0..n * g.hidden)
            .map(|i| ((i * 7 % 19) as f32 - 9.) * 0.17)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut cos = Vec::new();
    let mut sin = Vec::new();
    for position in 0..n {
        let frequencies = (0..g.rope_width / 2)
            .map(|j| g.rope_base.powf(-2. * j as f64 / g.rope_width as f64) as f32)
            .collect::<Vec<_>>();
        let c = frequencies
            .iter()
            .map(|f| (position as f32 * f).cos())
            .collect::<Vec<_>>();
        let s = frequencies
            .iter()
            .map(|f| (position as f32 * f).sin())
            .collect::<Vec<_>>();
        cos.extend_from_slice(&c);
        cos.extend_from_slice(&c);
        sin.extend_from_slice(&s);
        sin.extend_from_slice(&s);
    }
    let cos = Tensor::from_f32(&[1, n, g.rope_width], &cos).unwrap();
    let sin = Tensor::from_f32(&[1, n, g.rope_width], &sin).unwrap();
    let counts =
        Tensor::from_i64(&[1, n + 1], &(0..=n).map(|i| i as i64).collect::<Vec<_>>()).unwrap();
    let tail = Tensor::zeros(
        DataType::Float32,
        vec![1, g.compression, g.index_width + 2 * g.rope_width],
    )
    .unwrap();
    let pooled = Tensor::zeros(DataType::Float32, vec![1, 0, g.index_width]).unwrap();
    let outputs = session
        .run(&[
            ("hidden", &hidden),
            ("cos", &cos),
            ("sin", &sin),
            ("counts", &counts),
            ("tail", &tail),
            ("pooled", &pooled),
        ])
        .unwrap();
    assert_eq!(outputs.len(), 3);
    assert_eq!(outputs[0].shape, vec![1, n, n.div_ceil(g.compression)]);
    assert_eq!(
        outputs[1].shape,
        vec![1, n.div_ceil(g.compression), g.index_width]
    );
    assert_eq!(
        outputs[2].shape,
        vec![1, g.compression, g.index_width + 2 * g.rope_width]
    );
    assert!(
        outputs
            .iter()
            .all(|t| t.dtype == DataType::Float32 && t.to_vec_f32().iter().all(|v| v.is_finite()))
    );
    assert!(
        outputs[0].to_vec_f32().iter().any(|v| *v > 0.001),
        "observable index scores must distinguish their scale"
    );
    let encode =
        |t: &Tensor| serde_json::json!({"dtype":"F32","shape":t.shape,"values":t.to_vec_f32()});
    check_indexer_reference(
        &bytes,
        &serde_json::json!({"scores":encode(&outputs[0]),"pooled":encode(&outputs[1]),"tail":encode(&outputs[2])}),
    );
    if let Some(directory) = std::env::var_os("NXRT_QWEN4_UNEQUAL_ORACLE_EXPORT_DIR") {
        use std::io::Write;
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();

        let document = serde_json::json!({"version":1,"source_gguf_bytes_sequence":bytes,
            "inputs":{"hidden":encode(&hidden),"cos":encode(&cos),"sin":encode(&sin)},
            "outputs":{"scores":encode(&outputs[0]),"pooled":encode(&outputs[1]),"tail":encode(&outputs[2])}});
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join("indexer-native.json"))
            .unwrap()
            .write_all(&serde_json::to_vec_pretty(&document).unwrap())
            .unwrap();
    }
}

fn check_frozen_outputs(actual: &serde_json::Value, expected: &serde_json::Value, label: &str) {
    let actual = actual.as_object().unwrap();
    let expected = expected.as_object().unwrap();
    assert_eq!(
        actual.keys().collect::<std::collections::BTreeSet<_>>(),
        expected.keys().collect::<std::collections::BTreeSet<_>>(),
        "{label} complete output inventory"
    );
    for (name, expected) in expected {
        let actual = &actual[name];
        assert_eq!(actual["dtype"], expected["dtype"], "{label}/{name} dtype");
        assert_eq!(
            actual["shape"], expected["shape"],
            "{label}/{name} complete shape"
        );
        let actual = actual["values"].as_array().unwrap();
        let wanted = expected["values"].as_array().unwrap();
        assert_eq!(actual.len(), wanted.len());
        if expected["dtype"] == "I64" {
            assert_eq!(actual, wanted, "{label}/{name} exact raw history");
        } else {
            assert_eq!(expected["dtype"], "F32");
            for (index, (a, b)) in actual.iter().zip(wanted).enumerate() {
                let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
                assert!(
                    a.is_finite() && b.is_finite() && (a - b).abs() <= 2e-4 * (1. + b.abs()),
                    "{label}/{name}[{index}] Native={a} independent={b}"
                );
            }
        }
    }
}
fn check_task_reference(bytes: &[u8], whole: &[serde_json::Value], chunked: &[serde_json::Value]) {
    assert_eq!(bytes, include_bytes!("fixtures/qwen4_unequal/source.gguf"));
    let expected: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen4_unequal/expected.json")).unwrap();
    for (schedule, actual) in [("whole", whole), ("chunked", chunked)] {
        let expected = expected[schedule].as_array().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(a["query_start"], b["query_start"]);
            assert_eq!(a["query_length"], b["query_length"]);
            check_frozen_outputs(&a["outputs"], &b["outputs"], &format!("{schedule}/{i}"));
        }
    }
}
fn check_indexer_reference(bytes: &[u8], outputs: &serde_json::Value) {
    assert_eq!(bytes, include_bytes!("fixtures/qwen4_unequal/source.gguf"));
    let expected: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen4_unequal/indexer-expected.json")).unwrap();
    check_frozen_outputs(outputs, &expected, "observable indexer");
}
