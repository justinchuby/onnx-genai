#![cfg(feature = "native-backend")]
use crate::{
    EngineConfig, EngineDecodeBackend, GenerateOptions, GeneratePrompt, GenerateRequest,
    GenerationBoundary, GenerationControl, NativeDecodeDevice, PipelineGenerateRequest,
};
use nxrt_metadata::{
    ComponentImplementation, DecoderAbi, SequenceInputKind,
    decoder_workflow::{DecoderFacts, EmbeddingProducer, decoder_workflow_with_embedding_producer},
};
use nxrt_model_io::Value;
use std::{
    collections::BTreeMap,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

// Prototype binding boundary for the test worker. No Engine request entry
// point currently accepts this producer's inputs or component overrides.
fn bind_image_fixture(
    mut request: PipelineGenerateRequest,
    plan: &crate::multimodal::positions::MropePositions,
    features: Value,
    insertion: usize,
    worker_context: NonZeroUsize,
) -> anyhow::Result<PipelineGenerateRequest> {
    use anyhow::{Context, ensure};
    ensure!(
        request.inputs.is_empty()
            && request.component_overrides.is_empty()
            && request.session_id.is_none(),
        "prepared image binding does not accept application inputs, component overrides, or a persistent session"
    );
    let GeneratePrompt::TokenIds(ids) = &request.request.prompt else {
        anyhow::bail!("prepared image binding requires the actual lexical token sequence");
    };
    ensure!(
        (1..ids.len()).contains(&insertion),
        "invalid image insertion at {insertion} for {} lexical rows",
        ids.len()
    );
    let [feature_rows, 1] = features.shape() else {
        anyhow::bail!(
            "test projector must supply [rows,1] features; got {:?}",
            features.shape()
        );
    };
    let feature_rows =
        usize::try_from(*feature_rows).context("invalid projected feature row count")?;
    let options = &mut request.request.options;
    let context = match options.max_context {
        Some(requested) => NonZeroUsize::new(requested)
            .context("requested image context must be positive")?
            .min(worker_context),
        None => worker_context,
    };
    plan.admit_prefill(ids.len(), feature_rows, options.max_new_tokens, context)?;
    options.max_context = Some(context.get());
    let rows = i64::try_from(plan.shape()[2])?;
    Ok(request
        .with_input("image.features", features)
        .with_input(
            "image.insert_at",
            Value::from_slice_i64(&[i64::try_from(insertion)?], &[1])?,
        )
        .with_input(
            "image.positions",
            Value::from_slice_i64(plan.ids(), &[3, 1, rows])?,
        )
        .with_input(
            "image.initial_rotary",
            Value::from_slice_i64(&[plan.continuation().next_rotary_position()], &[1])?,
        ))
}

fn fixture() -> anyhow::Result<(tempfile::TempDir, DecoderAbi)> {
    let root = tempfile::tempdir()?;
    std::fs::copy(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        root.path().join("tokenizer.json"),
    )?;
    // Both are real Native graphs. The producer changes physical S independently
    // from the prompt token count; decoder KV appends its actual produced rows.
    std::fs::write(
        root.path().join("producer.onnx.textproto"),
        r#"ir_version: 10
opset_import {domain:"" version:13}
graph {name:"generic_embedding_producer"
 node {input:"tokens" output:"floats" op_type:"Cast" attribute{name:"to" i:1 type:INT}}
 node {input:"floats" input:"axis" output:"embedded" op_type:"Unsqueeze"}
 node {input:"one" input:"copies" input:"one" output:"repeats" op_type:"Concat" attribute{name:"axis" i:0 type:INT}}
 node {input:"embedded" input:"repeats" output:"hidden" op_type:"Tile"}
 initializer {name:"axis" data_type:7 dims:1 int64_data:2}
 initializer {name:"one" data_type:7 dims:1 int64_data:1}
 input {name:"tokens" type{tensor_type{elem_type:7 shape{dim{dim_value:1} dim{dim_param:"tokens"}}}}}
 input {name:"copies" type{tensor_type{elem_type:7 shape{dim{dim_value:1}}}}}
 output {name:"hidden" type{tensor_type{elem_type:1 shape{dim{dim_value:1} dim{dim_param:"physical_sequence"} dim{dim_value:1}}}}}
}"#,
    )?;
    std::fs::write(
        root.path().join("decoder.onnx.textproto"),
        r#"ir_version: 10
opset_import {domain:"" version:13}
graph {name:"generic_embedding_decoder"
 node {input:"embeddings" output:"logits" op_type:"Identity"}
 node {input:"embeddings" input:"axis" output:"current" op_type:"Unsqueeze"}
 node {input:"past" input:"current" output:"present" op_type:"Concat" attribute{name:"axis" i:2 type:INT}}
 node {input:"past_value" input:"current" output:"present_value" op_type:"Concat" attribute{name:"axis" i:2 type:INT}}
 initializer {name:"axis" data_type:7 dims:1 int64_data:1}
 input {name:"embeddings" type{tensor_type{elem_type:1 shape{dim{dim_value:1} dim{dim_param:"physical_sequence"} dim{dim_value:1}}}}}
 input {name:"past" type{tensor_type{elem_type:1 shape{dim{dim_value:1} dim{dim_value:1} dim{dim_param:"past_sequence"} dim{dim_value:1}}}}}
 input {name:"past_value" type{tensor_type{elem_type:1 shape{dim{dim_value:1} dim{dim_value:1} dim{dim_param:"past_sequence"} dim{dim_value:1}}}}}
 output {name:"logits" type{tensor_type{elem_type:1 shape{dim{dim_value:1} dim{dim_param:"physical_sequence"} dim{dim_value:1}}}}}
 output {name:"present" type{tensor_type{elem_type:1 shape{dim{dim_value:1} dim{dim_value:1} dim{dim_param:"total_sequence"} dim{dim_value:1}}}}}
 output {name:"present_value" type{tensor_type{elem_type:1 shape{dim{dim_value:1} dim{dim_value:1} dim{dim_param:"total_sequence"} dim{dim_value:1}}}}}
}"#,
    )?;
    let contract = |shape: serde_json::Value| -> nxrt_metadata::TensorContract {
        serde_json::from_value(serde_json::json!({"dtype":"float32","shape":shape,"batch_layout":{"kind":"request_aligned","axis":0}})).unwrap()
    };
    let hidden = contract(serde_json::json!([1, "physical_sequence", 1]));
    let abi = DecoderAbi {
        sequence_source: Some(SequenceInputKind::InputsEmbeds),
        inputs_embeds_input: Some("embeddings".into()),
        logits_output: Some("logits".into()),
        kv_inputs: Some(vec!["past".into(), "past_value".into()]),
        kv_outputs: Some(vec!["present".into(), "present_value".into()]),
        ..Default::default()
    };
    let facts = DecoderFacts {
        max_sequence_length: Some(32),
        port_contracts: BTreeMap::from([
            ("embeddings".into(), hidden.clone()),
            ("logits".into(), hidden),
            (
                "past".into(),
                contract(serde_json::json!([1, 1, "past_sequence", 1])),
            ),
            (
                "present".into(),
                contract(serde_json::json!([1, 1, "total_sequence", 1])),
            ),
            (
                "past_value".into(),
                contract(serde_json::json!([1, 1, "past_sequence", 1])),
            ),
            (
                "present_value".into(),
                contract(serde_json::json!([1, 1, "total_sequence", 1])),
            ),
        ]),
    };
    let producer = EmbeddingProducer {
        name: "producer".into(),
        component: serde_json::from_value(
            serde_json::json!({"implementation":{"kind":"onnx","artifact":"producer.onnx.textproto"},"contract":{"id":nxrt_metadata::execution_semantics::AUXILIARY_COMPUTE_CONTRACT,"version":"1.0","parameters":{"purpose":"input_preparation"}},"ports":{"inputs":{"tokens":{"dtype":"int64","shape":[1,"tokens"],"batch_layout":{"kind":"request_aligned","axis":0}},"copies":{"dtype":"int64","shape":[1]}},"outputs":{"hidden":{"dtype":"float32","shape":[1,"physical_sequence",1],"batch_layout":{"kind":"request_aligned","axis":0}}}}}),
        )?,
        token_input: "tokens".into(),
        iteration_input: None,
        embeddings_output: "hidden".into(),
        inputs: BTreeMap::from([("copies".into(), "request.copies".into())]),
        outputs: BTreeMap::from([("hidden".into(), "actual.embeddings".into())]),
        decoder_inputs: BTreeMap::new(),
    };
    let mut workflow = decoder_workflow_with_embedding_producer(
        &abi,
        ComponentImplementation::Onnx {
            artifact: "decoder.onnx.textproto".into(),
        },
        &facts,
        producer,
    )?;
    workflow.publication_mode = nxrt_metadata::WorkflowPublicationMode::CommitOnly;
    // This is a newly authored current-schema package, not a legacy offline
    // migration. Serialize every required output protocol explicitly.
    for output in workflow.outputs.values_mut() {
        output.family = nxrt_metadata::WorkflowOutputFamily::Materialized;
    }
    workflow.inputs.insert("request.copies".into(), serde_json::from_value(serde_json::json!({"contract":{"dtype":"int64","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"application","name":"copies"},"required":true}))?);
    let metadata = serde_json::json!({"schema_version":nxrt_metadata::SUPPORTED_SCHEMA_VERSION.to_string(),"model":{"max_sequence_length":32,"vocab_size":1},"package":{"tokenizer":{"vocab_size":32,"artifacts":[{"location":"tokenizer.json"}],"special_tokens":{"eos_token_id":[3]}}},"pipeline":{"workflow":workflow}});
    // Validate the complete serialized authored document before either loader
    // runs, so a missing required protocol field reports at fixture creation.
    let parsed = nxrt_metadata::parse_metadata_json(&metadata)?;
    nxrt_metadata::validate_metadata(&parsed).map_err(|errors| {
        anyhow::anyhow!(
            "authored generic producer fixture is invalid: {}",
            errors.join("; ")
        )
    })?;
    std::fs::write(
        root.path().join("inference_metadata.yaml"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    Ok((root, abi))
}
fn request(
    tokens: usize,
    copies: i64,
    forward_count: Arc<AtomicUsize>,
) -> anyhow::Result<PipelineGenerateRequest> {
    let control = GenerationControl::new().with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            forward_count.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    });
    Ok(PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![4; tokens]),
        options: GenerateOptions {
            max_new_tokens: 64,
            max_context: Some(64),
            greedy: true,
            stop_on_eos: false,
            ..Default::default()
        },
    })
    .with_input("copies", Value::from_slice_i64(&[copies], &[1])?)
    .with_generation_control(control))
}

fn load_native_worker(
    root: &std::path::Path,
    io: &DecoderAbi,
) -> anyhow::Result<(
    crate::pipeline::WorkflowRuntime,
    crate::native_decode::NativeDecodeSession,
    nxrt_model_io::Tokenizer,
)> {
    let config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        context_limit: std::num::NonZeroUsize::new(16),
        ..Default::default()
    };
    let limits = config.onnx_load_limits;
    let (runtime, governor) = crate::pipeline::WorkflowRuntime::from_dir_with_session_options(
        root,
        config,
        nxrt_ort::SessionOptions::default(),
    )?;
    let decoder = crate::native_decode::NativeDecodeSession::load_with_resources(
        crate::native_model_source::NativeModelSource::File(root.join("decoder.onnx.textproto")),
        NativeDecodeDevice::Cpu,
        crate::native_decode::NativeDecodeLoadOptions {
            onnx_load_limits: &limits,
            state_scope: crate::ProcessorAllocationScope::external_host(
                Arc::new(governor.memory().clone()),
                &governor.process_memory_manager(),
            )?,
            parameter_overlay_sources: &[],
            external_mapping_admission: Some(governor.mapping_admission()),
            keyed_weight_files: &[],
            cpu_resources: governor.cpu_memory_resources(Default::default()),
            #[cfg(feature = "native-cuda")]
            cuda_offload_policy: None,
            #[cfg(feature = "native-cuda")]
            cuda_memory_governor: Arc::new(governor.memory().clone()),
            #[cfg(feature = "native-cuda")]
            process_memory_manager: governor.process_memory_manager(),
            io: Some(io),
            metadata_max_len: Some(32),
            key_sequence_lengths_policy: crate::decode::KeySequenceLengthsPolicy::Canonical,
            decode_precision: nxrt_session::DecodePrecision::Model,
            decode_batch: None,
        },
    )?;
    let tokenizer = nxrt_model_io::Tokenizer::from_file(root.join("tokenizer.json"))?;
    Ok((runtime, decoder, tokenizer))
}

#[test]
fn generic_native_producer_physical_context_refuses_before_decoder_and_cached_boundary_retries()
-> anyhow::Result<()> {
    let (root, io) = fixture()?;
    let (runtime, mut decoder, tokenizer) = load_native_worker(root.path(), &io)?;
    let chain = crate::ProcessorChain::new(crate::ProcessorAllocationScope::standalone(
        16 * 1024 * 1024,
    ));
    let forwards = Arc::new(AtomicUsize::new(0));
    let mut run = |tokens: usize, copies: i64| -> anyhow::Result<crate::GenerateResult> {
        let mut req = request(tokens, copies, forwards.clone())?;
        // GenerationRequest.max_context is the caller's authoritative effective
        // bound; this test exercises its exact actual producer boundary.
        req.request.options.max_context = Some(16);
        let options = req.request.options.clone();
        let control = req.generation_control.take();
        decoder.generate_with_callback_and_staged_observer(
            &vec![4; tokens],
            &options,
            &chain,
            &tokenizer,
            &runtime,
            control.as_ref(),
            None,
            None,
            Some(req),
        )
    };
    for physical in [16, 20] {
        let producers = runtime.native_component_run_count().unwrap();
        let error = run(1, physical).unwrap_err();
        assert!(
            error
                .chain()
                .any(|cause| cause.is::<crate::ContextLimitError>()),
            "{error:#}"
        );
        assert_eq!(
            forwards.load(Ordering::SeqCst),
            0,
            "oversized actual embeddings must not reach decoder"
        );
        assert!(
            runtime.native_component_run_count().unwrap() > producers,
            "actual Native producer executes before its extent is known"
        );
    }
    let result = run(14, 1)?;
    assert_eq!(
        result.token_ids.len(),
        2,
        "prefill14 plus two selected outputs fills16"
    );
    assert_eq!(result.finish_reason, crate::FinishReason::Length);
    assert_eq!(
        forwards.load(Ordering::SeqCst),
        2,
        "cached producer row1 at physical15 is legal"
    );
    let result = run(15, 1)?;
    assert_eq!(result.token_ids.len(), 1);
    assert_eq!(result.finish_reason, crate::FinishReason::Length);
    Ok(())
}

#[test]
fn native_worker_routes_complete_image_positions_and_carries_only_rotary_progress()
-> anyhow::Result<()> {
    use crate::multimodal::positions::{MropeCursor, MropeSpan};
    use nxrt_ir::{DataType, TensorData, WeightRef};
    use nxrt_mobius::component::TensorBinding;

    let (root, mut io) = fixture()?;
    let path = root.path().join("decoder.onnx.textproto");
    let decoder_source = std::fs::read_to_string(&path)?;
    // Greedy output names the sum of the three coordinates for the last
    // query row, so text at rotary 4 cannot pass as text at physical 6.
    let decoder_source = decoder_source
            .replace(
                r#"node {input:"embeddings" output:"logits" op_type:"Identity"}"#,
                r#"node {input:"coordinates" input:"coordinate_axis" output:"sum" op_type:"ReduceSum" attribute{name:"keepdims" i:0 type:INT}}
     node {input:"sum" input:"vocab_size" input:"scores" output:"logits" op_type:"OneHot"}
     initializer {name:"coordinate_axis" data_type:7 dims:1 int64_data:0}
     initializer {name:"vocab_size" data_type:7 int64_data:32}
     initializer {name:"scores" data_type:1 dims:2 float_data:0 float_data:1}
     input {name:"coordinates" type{tensor_type{elem_type:7 shape{dim{dim_value:3} dim{dim_value:1} dim{dim_param:"physical_sequence"}}}}}"#,
            )
            .replace(
                r#"output {name:"logits" type{tensor_type{elem_type:1 shape{dim{dim_value:1} dim{dim_param:"physical_sequence"} dim{dim_value:1}}}}}"#,
                r#"output {name:"logits" type{tensor_type{elem_type:1 shape{dim{dim_value:1} dim{dim_param:"physical_sequence"} dim{dim_value:32}}}}}"#,
            );
    std::fs::write(path, decoder_source)?;
    io.position_ids_input = Some("coordinates".into());
    let table = TensorBinding {
        name: "test.table".into(),
        storage_dtype: DataType::Float32,
        storage_shape: vec![32, 1],
        logical_shape: vec![32, 1],
        packed_format: None,
    };
    let artifact = crate::multimodal::windowed_embedding::build_windowed_embedding(
        table,
        nxrt_mobius::builder::Limits {
            max_nodes: 64,
            max_inline_bytes: 4096,
        },
    )?;
    let mut graph = artifact.graph;
    let table = *graph
        .initializers()
        .keys()
        .find(|&&id| graph.value(id).name.as_deref() == Some("test.table"))
        .ok_or_else(|| anyhow::anyhow!("producer lost its actual embedding table"))?;
    graph.set_initializer(
        table,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![32, 1],
            vec![0; 128],
        ))),
    );
    std::fs::write(
        root.path().join("mrope-producer.onnx"),
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?,
    )?;

    let metadata_path = root.path().join("inference_metadata.yaml");
    let mut document: serde_json::Value = serde_json::from_slice(&std::fs::read(&metadata_path)?)?;
    let old: nxrt_metadata::WorkflowSpec =
        serde_json::from_value(document["pipeline"]["workflow"].clone())?;
    let mut decoder_ports = old.components["decoder"].ports.inputs.clone();
    decoder_ports.extend(old.components["decoder"].ports.outputs.clone());
    let coords: nxrt_metadata::TensorContract = serde_json::from_value(
        serde_json::json!({"dtype":"int64","shape":[3,1,"physical_sequence"]}),
    )?;
    decoder_ports.insert("coordinates".into(), coords.clone());
    decoder_ports.get_mut("logits").unwrap().shape[2] = nxrt_metadata::TensorDimension::Fixed(32);
    let producer = EmbeddingProducer {
        name: "producer".into(),
        component: serde_json::from_value(serde_json::json!({
            "implementation":{"kind":"onnx","artifact":"mrope-producer.onnx"},
            "contract":{"id":nxrt_metadata::execution_semantics::AUXILIARY_COMPUTE_CONTRACT,"version":"1.0","parameters":{"purpose":"input_preparation"}},
            "ports":{"inputs":{
                "token_ids":{"dtype":"int64","shape":[1,"tokens"],"batch_layout":{"kind":"request_aligned","axis":0}},
                "features":{"dtype":"float32","shape":["features",1]},
                "insert_at":{"dtype":"int64","shape":[1]},
                "iteration":{"dtype":"int64","shape":[1]},
                "position_offset":{"dtype":"int64","shape":[1]},
                "prefill_position_ids":{"dtype":"int64","shape":[3,1,"prefill_rows"]}},
                "outputs":{
                    "inputs_embeds":decoder_ports["embeddings"],
                    "position_ids":coords,
                    "next_position":{"dtype":"int64","shape":[1]}}}
        }))?,
        token_input: "token_ids".into(),
        iteration_input: Some("iteration".into()),
        embeddings_output: "inputs_embeds".into(),
        inputs: BTreeMap::from([
            ("features".into(), "image.features".into()),
            ("insert_at".into(), "image.insert_at".into()),
            ("position_offset".into(), "image.rotary".into()),
            ("prefill_position_ids".into(), "image.positions".into()),
        ]),
        outputs: BTreeMap::from([
            ("inputs_embeds".into(), "image.embeddings".into()),
            ("position_ids".into(), "image.step_positions".into()),
            ("next_position".into(), "image.next_rotary".into()),
        ]),
        decoder_inputs: BTreeMap::from([("coordinates".into(), "position_ids".into())]),
    };
    let mut workflow = decoder_workflow_with_embedding_producer(
        &io,
        old.components["decoder"].implementation.clone(),
        &DecoderFacts {
            max_sequence_length: Some(32),
            port_contracts: decoder_ports,
        },
        producer,
    )?;
    workflow.publication_mode = old.publication_mode;
    for (name, output) in &mut workflow.outputs {
        output.family = old.outputs[name].family.clone();
    }
    workflow.inputs.remove("application.coordinates");
    for (name, dtype, shape) in [
        (
            "image.features",
            "float32",
            serde_json::json!(["features", 1]),
        ),
        ("image.insert_at", "int64", serde_json::json!([1])),
        (
            "image.positions",
            "int64",
            serde_json::json!([3, 1, "prefill_rows"]),
        ),
        ("image.initial_rotary", "int64", serde_json::json!([1])),
    ] {
        workflow.inputs.insert(
            name.into(),
            serde_json::from_value(serde_json::json!({
                "contract":{"dtype":dtype,"shape":shape},"role":{"kind":"opaque"},
                "source":{"kind":"application","name":name},"required":true
            }))?,
        );
    }
    workflow.state.insert("image.rotary".into(), serde_json::from_value(serde_json::json!({
            "contract":{"dtype":"int64","shape":[1]},"class":"semantic","scope":"invocation",
            "initializer":"image.initial_rotary","recurrence":{"kind":"invariant"},"management":"workflow"
        }))?);
    for step in &mut workflow.steps {
        if let nxrt_metadata::WorkflowStep::Loop { carried, .. } = step {
            carried.push(nxrt_metadata::WorkflowCarry {
                cell: "image.rotary".into(),
                initial: None,
                next: "image.next_rotary".into(),
            });
        }
    }
    document["model"]["vocab_size"] = 32.into();
    document["pipeline"]["workflow"] = serde_json::to_value(workflow)?;
    std::fs::write(metadata_path, serde_json::to_vec_pretty(&document)?)?;

    let (runtime, mut decoder, tokenizer) = load_native_worker(root.path(), &io)?;
    let chain = crate::ProcessorChain::new(crate::ProcessorAllocationScope::standalone(16 << 20));
    let grid = nxrt_preprocess::image::ImageGridPlan::from_resized_dimensions((56, 56), 14, 2)?;
    let one = NonZeroUsize::new(1).unwrap();
    let worker_context = NonZeroUsize::new(16).unwrap();
    let plan = MropeCursor::default().append(
        &[
            MropeSpan::Text(one),
            MropeSpan::StillImage(grid),
            MropeSpan::Text(one),
        ],
        worker_context,
    )?;
    assert_eq!(plan.continuation().kv_rows(), 6);
    assert_eq!(plan.continuation().next_rotary_position(), 4);
    let prompt = [4, 5];
    let options = GenerateOptions {
        max_new_tokens: 3,
        max_context: Some(16),
        greedy: true,
        stop_on_eos: false,
        ..Default::default()
    };
    let request = || {
        PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(prompt.to_vec()),
            options: options.clone(),
        })
    };
    let features = || Value::from_slice_f32(&[0.; 4], &[4, 1]);
    for spoof in [
        request().with_input(
            "image.positions",
            Value::from_slice_i64(&[0; 18], &[3, 1, 6])?,
        ),
        request().with_input(
            "image.initial_rotary",
            Value::from_slice_i64(&[i64::MAX], &[1])?,
        ),
        request().with_component_override("producer", "other"),
    ] {
        let Err(error) = bind_image_fixture(spoof, &plan, features()?, 1, worker_context) else {
            panic!("application overrides cannot replace trusted image bindings");
        };
        assert!(
            error
                .to_string()
                .contains("does not accept application inputs")
        );
    }
    let Err(error) = bind_image_fixture(
        request(),
        &plan,
        Value::from_slice_f32(&[0.; 3], &[3, 1])?,
        1,
        worker_context,
    ) else {
        panic!("a shorter actual splice must fail before workflow execution");
    };
    assert!(error.to_string().contains("splice has 5 rows"), "{error:#}");
    let mut too_long = request();
    too_long.request.options.max_new_tokens = 11;
    too_long.request.options.max_context = Some(usize::MAX);
    let Err(error) = bind_image_fixture(too_long, &plan, features()?, 1, worker_context) else {
        panic!("continuation past the physical context must fail before workflow execution");
    };
    assert!(
        error
            .to_string()
            .contains("exceed the 16-row physical context"),
        "{error:#}"
    );
    if let Ok(rows) = usize::try_from(i64::MAX) {
        let mut too_long = request();
        too_long.request.options.max_new_tokens = rows;
        let Err(error) = bind_image_fixture(too_long, &plan, features()?, 1, worker_context) else {
            panic!("rotary coordinate overflow must fail before workflow execution");
        };
        assert!(
            error.to_string().contains("rotary continuation from 4"),
            "{error:#}"
        );
    }
    assert_eq!(decoder.current_len(), 0);

    // This resets at entry. Retry exercises invocation-scoped carry, not
    // rollback of a previously committed Engine owner.
    let mut run = |control: Option<&GenerationControl>| {
        let request = bind_image_fixture(request(), &plan, features()?, 1, worker_context)?;
        let bound_options = request.request.options.clone();
        decoder.generate_with_callback_and_staged_observer(
            &prompt,
            &bound_options,
            &chain,
            &tokenizer,
            &runtime,
            control,
            None,
            None,
            Some(request),
        )
    };
    let forwards = AtomicUsize::new(0);
    let abort = GenerationControl::new().with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward
            && forwards.fetch_add(1, Ordering::SeqCst) == 2
        {
            anyhow::bail!("abort after routing the first advanced rotary carry")
        }
        Ok(())
    });
    let error = run(Some(&abort)).unwrap_err();
    assert!(format!("{error:#}").contains("abort after routing the first advanced rotary carry"));
    let result = run(None)?;
    assert_eq!(result.token_ids, [9, 12, 15]);
    assert_eq!(decoder.current_len(), 8);
    Ok(())
}

#[test]
fn engine_interpreted_embedding_producer_requires_physical_context_lifecycle_before_any_forward()
-> anyhow::Result<()> {
    let (root, _) = fixture()?;
    let mut engine = crate::Engine::from_dir(
        root.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            context_limit: std::num::NonZeroUsize::new(16),
            ..Default::default()
        },
    )?;
    // The producer's extra request input selects the interpreted path even
    // when the package also has a Native decoder for plain token requests.
    let forwards = Arc::new(AtomicUsize::new(0));
    for physical in [1, 16, 20] {
        let before = engine.native_component_run_count();
        assert!(
            before.is_some(),
            "the actual Native component execution witness must exist"
        );
        let error = engine
            .generate_with_pipeline_request(request(1, physical, forwards.clone())?)
            .unwrap_err();
        assert!(
            error.chain().any(|cause| matches!(
                cause.downcast_ref::<crate::ContextLimitError>(),
                Some(crate::ContextLimitError::UnsupportedPolicy { .. })
            )),
            "{error:#}"
        );
        assert!(format!("{error:#}").contains("InputsEmbeds"));
        assert_eq!(
            engine.native_component_run_count(),
            before,
            "unsupported context lifecycle refuses before producer as well as decoder"
        );
        assert_eq!(forwards.load(Ordering::SeqCst), 0);
    }
    Ok(())
}
