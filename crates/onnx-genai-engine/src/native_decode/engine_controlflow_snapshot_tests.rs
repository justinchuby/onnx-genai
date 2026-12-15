//! Full public Engine snapshot/restore with observable history-dependent control flow.
use super::*;
use crate::{Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest};
use onnx_runtime_ir::WeightRef;

fn sequence_shape(graph: &mut Graph) -> Shape {
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    vec![batch.into(), sequence.into(), 1.into()]
}
fn constant(
    graph: &mut Graph,
    name: &str,
    dtype: DataType,
    shape: Vec<usize>,
    data: Vec<u8>,
) -> onnx_runtime_ir::ValueId {
    let value = graph.create_named_value(name, dtype, static_shape(shape.iter().copied()));
    graph.set_initializer(
        value,
        WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, shape, data))),
    );
    value
}
fn package() -> anyhow::Result<tempfile::TempDir> {
    let root = tempfile::tempdir()?;
    let source = tiny_decoder(false);
    let mut graph = source.graph().clone();
    let raw = graph.outputs()[0];
    graph.value_mut(raw).name = Some("unbiased_logits".into());
    let raw_shape = graph.value(raw).shape().to_vec();
    let past = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("past_key_values.0.key"))
        .unwrap();
    let history = graph.create_named_value("history", DataType::Float32, vec![]);
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![past],
        history,
        &[
            ("axes", Attribute::Ints(vec![0, 1, 2, 3])),
            ("keepdims", Attribute::Int(0)),
        ],
    );
    let yes = constant(&mut graph, "choose_then", DataType::Bool, vec![], vec![1]);
    let selected = graph.create_named_value("selected", DataType::Float32, raw_shape.clone());
    let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(yes)], vec![selected]));
    for (name, op) in [("then_branch", "Add"), ("else_branch", "Sub")] {
        let mut body = Graph::new();
        let shape = sequence_shape(&mut body);
        let token = body.create_named_value("unbiased_logits", DataType::Float32, shape.clone());
        let h = body.create_named_value("history", DataType::Float32, vec![]);
        let result = body.create_named_value("branch_result", DataType::Float32, shape);
        // Both inputs are current outer lexical captures, not body formals.
        insert_op(&mut body, op, vec![token, h], result, &[]);
        body.add_output(result);
        graph.subgraphs.insert((owner, name.into()), body);
    }
    let trip = constant(
        &mut graph,
        "trip",
        DataType::Int64,
        vec![],
        3_i64.to_le_bytes().to_vec(),
    );
    let s = graph.create_named_value("s", DataType::Float32, raw_shape.clone());
    let loop_node = graph.insert_node(Node::new(
        NodeId(0),
        "Loop",
        vec![Some(trip), Some(yes), Some(selected)],
        vec![s],
    ));
    let mut body = Graph::new();
    let shape = sequence_shape(&mut body);
    let iteration = body.create_named_value("iteration", DataType::Int64, vec![]);
    let cond = body.create_named_value("cond", DataType::Bool, vec![]);
    let carried = body.create_named_value("selected", DataType::Float32, shape.clone());
    body.add_input(iteration);
    body.add_input(cond);
    body.add_input(carried);
    let cond_out = body.create_named_value("cond_out", DataType::Bool, vec![]);
    insert_op(&mut body, "Identity", vec![cond], cond_out, &[]);
    let h = body.create_named_value("history", DataType::Float32, vec![]);
    let sum = body.create_named_value("carried_out", DataType::Float32, shape);
    // The formal carried value shadows outer `selected`; history remains a
    // live lexical capture. Three iterations yield s = token + 4 * sum(past).
    insert_op(&mut body, "Add", vec![carried, h], sum, &[]);
    body.add_output(cond_out);
    body.add_output(sum);
    graph.subgraphs.insert((loop_node, "body".into()), body);
    let signs = constant(
        &mut graph,
        "signs",
        DataType::Float32,
        vec![2],
        [1_f32.to_le_bytes(), (-1_f32).to_le_bytes()].concat(),
    );
    let mut output_shape = raw_shape;
    *output_shape.last_mut().unwrap() = 2.into();
    let signed = graph.create_named_value("signed", DataType::Float32, output_shape.clone());
    insert_op(&mut graph, "Mul", vec![s, signs], signed, &[]);
    let bias = constant(
        &mut graph,
        "external_bias",
        DataType::Float32,
        vec![2],
        [(-6_f32).to_le_bytes(), 6_f32.to_le_bytes()].concat(),
    );
    let logits = graph.create_named_value("logits", DataType::Float32, output_shape);
    insert_op(&mut graph, "Add", vec![signed, bias], logits, &[]);
    let mut outputs = graph.outputs().to_vec();
    outputs[0] = logits;
    graph.set_outputs(outputs);
    let mut model =
        onnx_runtime_loader::encode_model_proto(&onnx_runtime_loader::Model::new(&graph))?;
    let initializer = model
        .graph
        .as_mut()
        .unwrap()
        .initializer
        .iter_mut()
        .find(|tensor| tensor.name == "external_bias")
        .unwrap();
    initializer.raw_data.clear();
    initializer.data_location = 1;
    initializer.external_data = [
        ("location", "weights.bin"),
        ("offset", "64"),
        ("length", "8"),
    ]
    .into_iter()
    .map(
        |(key, value)| onnx_runtime_loader::proto::onnx::StringStringEntryProto {
            key: key.into(),
            value: value.into(),
        },
    )
    .collect();
    let mut bytes = vec![0_u8; 64];
    bytes.extend([(-6_f32).to_le_bytes(), 6_f32.to_le_bytes()].concat());
    std::fs::write(root.path().join("weights.bin"), bytes)?;
    std::fs::write(root.path().join("decoder.onnx"), model.encode_to_vec())?;
    let authored = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-engine");
    let metadata = std::fs::read_to_string(authored.join("inference_metadata.yaml"))?
        .replace("artifact: model.onnx.textproto", "artifact: decoder.onnx");
    std::fs::write(root.path().join("inference_metadata.yaml"), metadata)?;
    std::fs::copy(
        authored.join("tokenizer.json"),
        root.path().join("tokenizer.json"),
    )?;
    Ok(root)
}
fn request(tokens: Vec<u32>) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens));
    request.options.greedy = true;
    request.options.session_prompt_mode = crate::SessionPromptMode::Full;
    request.options.max_new_tokens = 1;
    request.options.stop_on_eos = false;
    request
}
fn exercise(device: NativeDecodeDevice) -> anyhow::Result<()> {
    let root = package()?;
    let mut engine = Engine::from_dir(
        root.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(device),
            limits: crate::ResourceLimits {
                host_ram_limit: crate::ResourceLimit::Bytes(96 << 20),
                vram_limit: crate::ResourceLimit::Bytes(16 << 20),
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let session = engine.create_session()?;
    assert_eq!(
        &*engine
            .generate_in_session(session, request(vec![0, 1]))?
            .token_ids,
        &[1]
    );
    let saved = engine.capture_native_session(session)?;
    assert_eq!(saved.materialized_token_count(), 2);
    assert_eq!(
        saved.logical_token_count(),
        3,
        "capture includes one pending sampled token"
    );
    assert!(
        saved.state_bytes()? > 0,
        "capture owns actual KV bytes, not an empty stateless inventory"
    );
    // At A: h=1, current pending token=1, logits=[-1,1] -> token 1.
    assert_eq!(
        &*engine
            .generate_in_session(session, request(vec![0, 1, 1]))?
            .token_ids,
        &[1]
    );
    // At B: h=2, current pending token=1, logits=[3,-3] -> token 0.
    assert_eq!(
        &*engine
            .generate_in_session(session, request(vec![0, 1, 1, 1]))?
            .token_ids,
        &[0]
    );
    engine.restore_native_session(session, saved)?;
    // Stale B KV would select 0. Restoring A must recover h=1 and its pending
    // token, not merely reproduce a byte snapshot of the same implementation.
    assert_eq!(
        &*engine
            .generate_in_session(session, request(vec![0, 1, 1]))?
            .token_ids,
        &[1]
    );
    Ok(())
}

#[test]
fn cpu_engine_controlflow_kv_snapshot_matches_history_dependent_oracle() -> anyhow::Result<()> {
    exercise(NativeDecodeDevice::Cpu)
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires actual production MLX/Metal and a fresh trace; run in its own process"]
fn mlx_engine_controlflow_kv_snapshot_matches_history_dependent_oracle() -> anyhow::Result<()> {
    let trace_path =
        std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").expect("supply a fresh MLX trace path");
    assert!(!std::path::Path::new(&trace_path).exists());
    let library = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .expect("supply the production semantic-controlflow MLX plugin");
    exercise(NativeDecodeDevice::Plugin {
        library: library.into(),
        registration_name: None,
        session_options: Default::default(),
        provider_name: "mlx".into(),
        require_full_graph: false,
        dimension_overrides: Vec::new(),
        plugin_host_resources: Some(crate::NativePluginHostResources::Arenas(
            crate::NativePluginHostArenaCapacities {
                weights: onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
                session_workspace: onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
                step_workspace: onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
            },
        )),
    })?;
    let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(trace_path)?)?;
    let events = trace
        .as_array()
        .or_else(|| {
            trace
                .get("traceEvents")
                .and_then(serde_json::Value::as_array)
        })
        .expect("MLX trace events");
    for op in ["If", "Loop"] {
        assert!(
            events.iter().any(|event| event["name"]
                .as_str()
                .is_some_and(|name| name.starts_with("mlx.compute["))
                && event["args"]["ops"]
                    .as_str()
                    .is_some_and(|ops| ops.split(',').any(|actual| actual == op))),
            "actual MLX compute must contain {op}; optimizer elimination or CPU control-flow fallback is not evidence"
        );
    }
    assert!(
        events.iter().any(|event| event["name"] == "mlx.eval"),
        "real GPU evaluation required"
    );
    Ok(())
}
