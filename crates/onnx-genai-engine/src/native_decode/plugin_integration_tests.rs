//! EP-agnostic native plugin hardware integration tests.
//!
//! Configure any loadable native plugin EP via:
//! - `NXRT_TEST_PLUGIN_PATH`: path to the plugin dynamic library
//! - `NXRT_TEST_PLUGIN_REGISTRATION` (optional): plugin registration name
//! - `NXRT_TEST_PLUGIN_PROVIDER` (optional, default `"plugin"`): provider name
//! - `NXRT_TEST_PLUGIN_DECODER` (for prefill/decode parity): path to an ONNX decoder
//! - `NXRT_TEST_PLUGIN_SHARED_KV=1` (optional): exercise shared-tensor external KV
//! - `NXRT_TEST_PLUGIN_TOKENIZER` (optional): exercise full `Engine` package generation

use crate::native_decode_device::{NativeDecodeDevice, plugin_execution_provider};
use onnx_runtime_ep_cpu::CpuExecutionProvider;

fn configured_plugin_env() -> anyhow::Result<(std::path::PathBuf, Option<String>, String)> {
    let library = std::env::var_os("NXRT_TEST_PLUGIN_PATH").ok_or_else(|| {
        anyhow::anyhow!("set NXRT_TEST_PLUGIN_PATH to a built native plugin library")
    })?;
    let registration = std::env::var("NXRT_TEST_PLUGIN_REGISTRATION")
        .ok()
        .filter(|value| !value.is_empty());
    let provider =
        std::env::var("NXRT_TEST_PLUGIN_PROVIDER").unwrap_or_else(|_| "plugin".to_string());
    Ok((library.into(), registration, provider))
}

#[test]
#[ignore = "requires a built native plugin library exporting shared tensors (NXRT_TEST_PLUGIN_PATH)"]
fn engine_external_kv_runs_declared_workflow_and_releases_scheduler() -> anyhow::Result<()> {
    use crate::{
        Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest,
        NativeDecodeExtent, NativeExternalKvDecoder,
    };
    use onnx_runtime_ep_api::abi::shared_tensor::PluginSharedTensor;
    use prost::Message;

    let (plugin_path, registration, provider_name) = configured_plugin_env()?;
    let cpu: std::sync::Arc<dyn onnx_runtime_ep_api::ExecutionProvider> =
        std::sync::Arc::new(CpuExecutionProvider::new()?);
    let allocator = plugin_execution_provider(
        plugin_path.clone(),
        registration.clone(),
        provider_name.clone(),
        true,
        cpu,
        Default::default(),
    )?
    .shared_tensor_allocator()?
    .ok_or_else(|| {
        anyhow::anyhow!("selected test plugin does not export a shared tensor allocator")
    })?;
    assert!(
        allocator
            .allocate(onnx_runtime_ir::DataType::Float32, &[0])
            .is_err(),
        "shared tensor allocator must reject zero-byte allocations"
    );

    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-native-engine");
    let package = tempfile::tempdir()?;
    let model = package.path().join("model.onnx");
    let source = std::fs::read_to_string(fixture.join("model.onnx.textproto"))?;
    std::fs::write(
        &model,
        onnx_std::textproto::from_textproto(&source)?
            .to_proto()?
            .encode_to_vec(),
    )?;
    let metadata = std::fs::read_to_string(fixture.join("inference_metadata.yaml"))?
        .replace("artifact: model.onnx.textproto", "artifact: model.onnx");
    std::fs::write(package.path().join("inference_metadata.yaml"), metadata)?;
    std::fs::copy(
        fixture.join("tokenizer.json"),
        package.path().join("tokenizer.json"),
    )?;
    let mut engine = Engine::from_dir(
        package.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )?;
    let decoder_parts = || {
        let kv_inputs = vec![
            "past_key_values.0.key".into(),
            "past_key_values.0.value".into(),
        ];
        let kv_outputs = vec!["present.0.key".into(), "present.0.value".into()];
        let mut axes = vec![
            ("input_ids".into(), 1, NativeDecodeExtent::Query),
            ("position_ids".into(), 1, NativeDecodeExtent::Query),
            ("attention_mask".into(), 1, NativeDecodeExtent::QueryAndPast),
        ];
        for (past, present) in kv_inputs.iter().zip(&kv_outputs) {
            axes.push((String::clone(past), 2, NativeDecodeExtent::Past));
            axes.push((String::clone(present), 2, NativeDecodeExtent::QueryAndPast));
        }
        let dimensions = axes
            .iter()
            .map(|(name, _, _)| (name.clone(), 0, 1))
            .collect();
        (
            NativeDecodeDevice::Plugin {
                library: plugin_path.clone(),
                registration_name: registration.clone(),
                session_options: Default::default(),
                provider_name: provider_name.clone(),
                require_full_graph: true,
                dimension_overrides: dimensions,
                plugin_host_resources: None,
            },
            onnx_genai_metadata::DecoderAbi {
                token_input: Some("input_ids".into()),
                position_ids_input: Some("position_ids".into()),
                attention_mask_input: Some("attention_mask".into()),
                logits_output: Some("logits".into()),
                kv_inputs: Some(kv_inputs),
                kv_outputs: Some(kv_outputs),
                ..Default::default()
            },
            axes,
        )
    };
    let make_decoder = || {
        let (device, abi, axes) = decoder_parts();
        NativeExternalKvDecoder::new(model.clone(), device, abi, axes)
    };
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
    request.options.greedy = true;
    request.options.max_new_tokens = 3;
    request.options.stop_on_eos = false;
    let error = engine
        .generate_with_external_kv(
            request.clone(),
            make_decoder()?,
            |_, _| -> anyhow::Result<PluginSharedTensor> {
                anyhow::bail!("injected KV allocation error")
            },
            None,
        )
        .expect_err("allocation error must reach the caller");
    assert!(
        format!("{error:#}").contains("injected KV allocation error"),
        "{error:#}"
    );
    assert_eq!(engine.scheduler.running_count(), 0);

    let cache_lengths = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let lengths = cache_lengths.clone();
    let decoder = make_decoder()?.with_profile_cache(std::num::NonZeroUsize::new(3).unwrap());
    let probe = decoder.request_factory()();
    let inspect = decoder.request_factory();
    let idle_at_allocate = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let idle = idle_at_allocate.clone();
    engine.configure_external_kv(decoder, move |dtype, shape| {
        assert_eq!(dtype, onnx_runtime_ir::DataType::Float32);
        lengths.lock().unwrap().push(shape[2]);
        idle.lock().unwrap().push(inspect().idle_profiles());
        Ok(allocator.allocate(dtype, shape)?)
    })?;
    let mut events = Vec::new();
    let mut admissions = 0;
    let result = engine.generate_with_callbacks(
        request.clone(),
        Some(&mut || admissions += 1),
        Some(&mut |event| {
            events.push(event.token_id);
            Ok(())
        }),
    )?;
    assert_eq!(admissions, 1);
    assert_eq!(result.token_ids, vec![1, 1, 1]);
    assert_eq!(events, result.token_ids);
    assert_eq!(*cache_lengths.lock().unwrap(), [1, 1, 2, 2, 3, 3]);
    assert_eq!(engine.scheduler.running_count(), 0);

    assert_eq!(probe.idle_profiles(), [(1, 0), (1, 1), (1, 2)]);
    idle_at_allocate.lock().unwrap().clear();
    assert_eq!(
        engine.generate(request.clone())?.token_ids,
        result.token_ids
    );
    assert_eq!(
        idle_at_allocate.lock().unwrap()[0],
        [(1, 1), (1, 2)],
        "the next request checks out the existing prefill executor before allocation"
    );
    assert_eq!(probe.idle_profiles(), [(1, 0), (1, 1), (1, 2)]);

    let (device, _, axes) = decoder_parts();
    let unsupported = Engine::from_dir(
        package.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            native_shared_kv_axes: Some(axes.clone()),
            ..Default::default()
        },
    )
    .err()
    .expect("CPU must reject requested device-owned KV");
    assert!(format!("{unsupported:#}").contains("requires a native plugin"));
    let mut loaded = Engine::from_dir(
        package.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(device),
            native_shared_kv_axes: Some(axes),
            ..Default::default()
        },
    )?;
    assert!(loaded.external_kv_request.is_some());
    assert_eq!(
        loaded.generate(request.clone())?.token_ids,
        result.token_ids
    );
    assert_eq!(loaded.scheduler.running_count(), 0);
    drop(loaded);

    let (device, abi, axes) = decoder_parts();
    engine.configure_plugin_shared_kv(device, abi, axes, None)?;
    // A configured Engine has already admitted the graph and its immutable weights.
    std::fs::rename(&model, package.path().join("admitted-model.onnx"))?;
    let second = engine.generate(request)?;
    assert_eq!(second.token_ids, result.token_ids);
    assert_eq!(
        *cache_lengths.lock().unwrap(),
        [1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3]
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    Ok(())
}

fn check_engine_package(
    model: &std::path::Path,
    tokenizer: &std::path::Path,
    device: NativeDecodeDevice,
    abi: &onnx_genai_metadata::DecoderAbi,
    axes: Vec<(String, usize, crate::NativeDecodeExtent)>,
    prompt: &[crate::TokenId],
    expected: &[crate::TokenId],
) -> anyhow::Result<()> {
    use anyhow::Context;
    use onnx_genai_metadata::{
        ComponentImplementation,
        decoder_workflow::{DecoderFacts, decoder_workflow},
    };

    let package = tempfile::tempdir()?;
    let artifact = "decoder.onnx";
    let destination = package.path().join(artifact);
    if std::fs::hard_link(model, &destination).is_err() {
        std::fs::copy(model, &destination).context("copy ONNX decoder into the test package")?;
    }
    std::fs::copy(tokenizer, package.path().join("tokenizer.json"))
        .context("copy tokenizer into the test package")?;
    let workflow = decoder_workflow(
        abi,
        ComponentImplementation::Onnx {
            artifact: artifact.into(),
        },
        &DecoderFacts {
            max_sequence_length: None,
            port_contracts: crate::graph_port_contracts(
                &destination,
                &onnx_runtime_loader::OnnxLoadLimits::default(),
            )?,
        },
    )?;
    let metadata = serde_yaml::to_string(&serde_json::json!({
        "pipeline": { "workflow": workflow },
    }))?;
    std::fs::write(package.path().join("inference_metadata.yaml"), metadata)?;

    let profile_cache = std::num::NonZeroUsize::new(expected.len());
    let mut engine = crate::Engine::from_dir(
        package.path(),
        crate::EngineConfig {
            decode_backend: crate::EngineDecodeBackend::Native,
            native_device: Some(device),
            native_shared_kv_axes: Some(axes),
            native_shared_kv_profile_cache: profile_cache,
            ..Default::default()
        },
    )
    .context("load the decoder package through strict plugin EP")?;
    let graph = engine
        .native_session
        .as_ref()
        .context("Engine must hold its native decoder")?
        .compiled_graph();
    assert_eq!(
        graph.nodes().len(),
        1,
        "plugin must claim the decoder in full"
    );
    assert_eq!(
        graph.nodes().values().next().unwrap().op_type,
        "NativePluginFused"
    );
    let mut request = crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(prompt.to_vec()));
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.cold_start = true;
    request.options.max_new_tokens = expected.len();
    let output = engine
        .generate(request.clone())
        .context("generate through standard Engine and strict plugin")?;
    assert_eq!(output.token_ids, expected, "plugin greedy parity");
    assert_eq!(engine.scheduler.running_count(), 0);
    if profile_cache.is_some() {
        let warm = engine
            .generate(request)
            .context("generate with resident plugin profiles")?;
        assert_eq!(warm.token_ids, expected);
        assert_eq!(warm.prefix_cache_hit_len, 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires an ONNX decoder (NXRT_TEST_PLUGIN_DECODER) and plugin library (NXRT_TEST_PLUGIN_PATH)"]
fn plugin_native_decoder_runs_prefill_and_cached_decode() -> anyhow::Result<()> {
    use crate::NativeDecodeSession;
    use crate::native_decode::{NativeDecodeExtent, NativeExternalKvDecoder};

    let model = std::env::var("NXRT_TEST_PLUGIN_DECODER")?;
    let (plugin_path, registration, provider_name) = configured_plugin_env()?;
    let use_shared_kv = std::env::var("NXRT_TEST_PLUGIN_SHARED_KV").as_deref() == Ok("1");
    let tokens = [1, 42, 314, 209, 15, 7, 91, 12];
    let mut ports = Vec::new();
    let mut kv_ports = Vec::new();
    {
        let (graph, _) = onnx_runtime_loader::load_model_with_weights(
            std::path::Path::new(&model),
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )?;
        for &id in graph.inputs().iter().chain(graph.outputs()) {
            if graph.initializers().contains_key(&id) {
                continue;
            }
            let port = graph.value(id).name.as_deref().unwrap_or_default();
            let (axis, extent) = match port {
                "input_ids" | "position_ids" | "logits" => (1, NativeDecodeExtent::Query),
                "attention_mask" => (1, NativeDecodeExtent::QueryAndPast),
                name if name.starts_with("past_key_values.") => {
                    let suffix = name.strip_prefix("past_key_values.").unwrap();
                    kv_ports.push((name.to_string(), format!("present.{suffix}")));
                    (2, NativeDecodeExtent::Past)
                }
                name if name.starts_with("present.") => (2, NativeDecodeExtent::QueryAndPast),
                _ => anyhow::bail!("unexpected decoder test port {port:?}"),
            };
            ports.push((port.to_string(), axis, extent));
        }
    }
    let (kv_inputs, kv_outputs) = kv_ports.into_iter().unzip();
    let abi = onnx_genai_metadata::DecoderAbi {
        token_input: Some("input_ids".into()),
        attention_mask_input: Some("attention_mask".into()),
        position_ids_input: Some("position_ids".into()),
        logits_output: Some("logits".into()),
        kv_inputs: Some(kv_inputs),
        kv_outputs: Some(kv_outputs),
        ..Default::default()
    };
    use onnx_runtime_memory_api::DeviceKey;
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
    use std::sync::Arc;
    let manager = ProcessMemoryManager::new()?;
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        256 * 1024 * 1024,
        0,
    )));
    let scope = crate::ProcessorAllocationScope::external_host(books, &manager)?;
    let template = NativeDecodeDevice::Plugin {
        library: plugin_path,
        registration_name: registration,
        session_options: Default::default(),
        provider_name,
        require_full_graph: true,
        dimension_overrides: ports
            .iter()
            .map(|(port, _, _)| (port.clone(), 0, 1))
            .collect(),
        plugin_host_resources: None,
    };
    let mut external = if use_shared_kv {
        Some(NativeExternalKvDecoder::new(
            model.clone().into(),
            template.clone(),
            abi.clone(),
            ports.clone(),
        )?)
    } else {
        None
    };
    let shared_allocator = external
        .as_ref()
        .map(|decoder| decoder.shared_tensor_allocator())
        .transpose()?;
    let load = |query: usize, past: usize| -> anyhow::Result<NativeDecodeSession> {
        let dimension_overrides = ports
            .iter()
            .flat_map(|(port, axis, extent)| {
                let length = match extent {
                    NativeDecodeExtent::Query => query,
                    NativeDecodeExtent::Past => past,
                    NativeDecodeExtent::QueryAndPast => query + past,
                };
                [(port.clone(), 0, 1), (port.clone(), *axis, length)]
            })
            .collect();
        let mut decoder = NativeDecodeSession::load_with_io(
            &model,
            {
                let mut selected = template.clone();
                if let NativeDecodeDevice::Plugin {
                    dimension_overrides: dims,
                    ..
                } = &mut selected
                {
                    *dims = dimension_overrides;
                }
                selected
            },
            Some(&abi),
            None,
        )?;
        let graph = decoder.compiled_graph();
        assert_eq!(graph.nodes().len(), 1);
        let node = graph.nodes().values().next().unwrap();
        assert_eq!(node.op_type, "NativePluginFused");
        decoder.bind_semantic_payload_scope(scope.clone())?;
        Ok(decoder)
    };
    let argmax = |row: &[f32]| {
        row.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(token, _)| token)
    };
    let mut reference =
        NativeDecodeSession::load_with_io(&model, NativeDecodeDevice::Cpu, Some(&abi), None)?;
    let mut previous = None;
    let mut query = tokens.to_vec();
    let mut past = 0;
    let mut selected_tokens = Vec::new();
    for stage in ["prefill", "decode 1", "decode 2"] {
        let actual =
            if let Some((cursor, allocator)) = external.as_mut().zip(shared_allocator.as_ref()) {
                if stage == "decode 1" {
                    let previous_graph = std::ptr::from_ref(
                        cursor
                            .compiled_graph()
                            .expect("prefill has a committed profile"),
                    );
                    let error = cursor
                        .forward(&query, |_, _| {
                            anyhow::bail!("injected shared KV allocation failure")
                        })
                        .err()
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "expected allocation failure to leave the prefix uncommitted"
                            )
                        })?;
                    assert!(format!("{error:#}").contains("injected shared KV allocation failure"));
                    assert_eq!(cursor.prefix_len(), past);
                    assert_eq!(
                        cursor.compiled_graph().map(std::ptr::from_ref),
                        Some(previous_graph)
                    );
                    assert_eq!(
                        cursor.cached_buffers().count(),
                        abi.kv_inputs.as_ref().unwrap().len()
                    );
                }
                let logits = {
                    use crate::decode_loop::DecodeLoopBackend;
                    let mut backend = crate::native_decode::ExternalKvLoop {
                        decoder: cursor,
                        prompt: &tokens,
                        pending: query.clone(),
                        allocate: |dtype, shape: &[usize]| Ok(allocator.allocate(dtype, shape)?),
                    };
                    assert_eq!(backend.context_len(), past + query.len());
                    assert_eq!(backend.processor_prompt_tokens(), tokens);
                    let row = backend.next_logits()?;
                    let token = argmax(&row).expect("complete vocabulary row");
                    backend.commit_token(u32::try_from(token)?)?;
                    assert_eq!(backend.context_len(), past + query.len() + 1);
                    crate::LogitsBatch::from_rows(vec![row])
                };
                assert_eq!(cursor.prefix_len(), past + query.len());
                let graph = cursor
                    .compiled_graph()
                    .expect("successful external forward compiled its graph");
                assert_eq!(graph.nodes().len(), 1);
                assert_eq!(
                    graph.nodes().values().next().unwrap().op_type,
                    "NativePluginFused"
                );
                assert!(
                    cursor
                        .binding_transfer_stats()
                        .iter()
                        .all(|stats| *stats == Default::default())
                );
                logits
            } else {
                let mut decoder = load(query.len(), past)?;
                if let Some(snapshot) = previous.take() {
                    decoder.restore_owned_past_snapshot(snapshot)?;
                }
                let logits = decoder.decode(&query, past)?;
                if stage != "decode 2" {
                    previous = Some(decoder.snapshot_past()?);
                }
                logits
            };
        let expected = reference.decode(&query, past)?;
        let actual = actual
            .last()
            .ok_or_else(|| anyhow::anyhow!("plugin returned no logits"))?;
        let expected = expected
            .last()
            .ok_or_else(|| anyhow::anyhow!("CPU returned no logits"))?;
        assert_eq!(actual.len(), expected.len());
        let token = argmax(actual).ok_or_else(|| anyhow::anyhow!("plugin logits are empty"))?;
        assert_eq!(Some(token), argmax(expected));
        let max_error = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_error < 0.005, "{stage} logit max error {max_error}");
        past += query.len();
        let token = u32::try_from(token)?;
        selected_tokens.push(token);
        query = vec![token];
    }
    if let Some(tokenizer) = std::env::var_os("NXRT_TEST_PLUGIN_TOKENIZER") {
        anyhow::ensure!(
            use_shared_kv,
            "set NXRT_TEST_PLUGIN_SHARED_KV=1 for the Engine package test"
        );
        check_engine_package(
            std::path::Path::new(&model),
            std::path::Path::new(&tokenizer),
            template,
            &abi,
            ports,
            &tokens,
            &selected_tokens,
        )?;
    }
    Ok(())
}
