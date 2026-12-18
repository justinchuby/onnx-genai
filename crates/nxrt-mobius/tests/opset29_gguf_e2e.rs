//! End-to-end GGUF import, opset conversion and EP execution against the scalar decoder.

use std::{collections::BTreeMap, path::Path, sync::Arc};

use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId};
use nxrt_loader::{AdmittedGgufGroup, KeyedWeightFile, OpenedWeightSource};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_mobius::gguf::{self, BuildOptions};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};

#[allow(dead_code)]
mod oracle {
    include!("support/gguf_decoder_oracle.rs");
    include!("support/qwen_source.rs");
}
use oracle::QwenSource;

#[allow(dead_code)]
mod plain {
    include!("support/qwen4exp_fixture.rs");
}
#[allow(dead_code)]
#[path = "support/qwen4exp_native_task.rs"]
mod mixed_task;

#[derive(Debug)]
struct Mapping;
impl ExternalMappingAdmission for Mapping {
    fn reserve(
        &self,
        _: &Path,
        _: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(()))
    }
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Baseline,
    Optimized,
    Legacy,
}

fn options() -> BuildOptions {
    BuildOptions {
        sequence_source: nxrt_metadata::SequenceInputKind::TokenIds,
        cache_dtype: DataType::Float32,
        context_limit: std::num::NonZeroUsize::new(8),
        max_layers: 8,
        max_tensors: 256,
        max_nodes: 4096,
        max_inline_bytes: 65536,
    }
}

fn legacy_output(graph: &mut Graph) {
    graph.set_opset_import("", 12);
    let logits = graph
        .outputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("logits"))
        .unwrap();
    let shape = graph.value(logits).shape().to_vec();
    let output = graph.create_named_value("legacy_softmax", DataType::Float32, shape.clone());
    let mut node = Node::new(NodeId(0), "Softmax", vec![Some(logits)], vec![output]);
    node.name = "legacy_softmax".into();
    node.version = Some(12);
    node.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(node);
    graph.add_output(output);
    let reduced =
        graph.create_named_value("legacy_reduce", DataType::Float32, vec![shape[0], shape[1]]);
    let mut node = Node::new(NodeId(0), "ReduceSum", vec![Some(logits)], vec![reduced]);
    node.name = "legacy_reduce".into();
    node.attributes
        .insert("axes".into(), Attribute::Ints(vec![2]));
    node.attributes.insert("keepdims".into(), Attribute::Int(0));
    graph.insert_node(node);
    graph.add_output(reduced);
}

fn legacy_softmax(row: &[f32], tokens: usize) -> Vec<f32> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp = row.iter().map(|x| (x - max).exp()).collect::<Vec<_>>();
    let sum = exp.iter().sum::<f32>();
    assert!(tokens > 0);
    exp.into_iter().map(|x| x / sum).collect()
}

fn near(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.is_finite()
                && expected.is_finite()
                && (actual - expected).abs() <= 0.0002 * (1.0 + expected.abs()),
            "{label}[{index}]: actual={actual}, reference={expected}"
        );
    }
}

fn execute(
    mut session: InferenceSession,
    fixture: &oracle::Fixture,
    chunks: &[usize],
    mode: Mode,
) -> Vec<f32> {
    let ids = [1i64, 3, 2, 5, 4, 2];
    let mut current = BTreeMap::new();
    for layer in 0..2 {
        for kind in ["key", "value"] {
            current.insert(
                format!("past_key_values.{layer}.{kind}"),
                Tensor::zeros(DataType::Float32, vec![1, 4, 0, 6]).unwrap(),
            );
        }
    }
    let mut logits = Vec::new();
    let mut end = 0;
    for &count in chunks {
        let start = end;
        end += count;
        let tokens = Tensor::from_i64(&[1, count], &ids[start..end]).unwrap();
        let positions = Tensor::from_i64(
            &[1, count],
            &(start..end).map(|i| i as i64).collect::<Vec<_>>(),
        )
        .unwrap();
        let mut inputs = vec![("input_ids", &tokens), ("position_ids", &positions)];
        inputs.extend(current.iter().map(|(name, tensor)| (name.as_str(), tensor)));
        let names = session
            .outputs()
            .iter()
            .map(|output| output.name.clone())
            .collect::<Vec<_>>();
        let outputs = session.run(&inputs).unwrap();
        assert_eq!(names.len(), outputs.len());
        let output = names.into_iter().zip(outputs).collect::<BTreeMap<_, _>>();
        assert_eq!(
            output.contains_key("legacy_softmax"),
            matches!(mode, Mode::Legacy)
        );
        assert_eq!(
            output.contains_key("legacy_reduce"),
            matches!(mode, Mode::Legacy)
        );
        let reference = fixture.reference_positions(
            &ids[..end].iter().map(|&id| id as usize).collect::<Vec<_>>(),
            &(0..end).map(|i| i as i64).collect::<Vec<_>>(),
            1.0,
            1,
        );
        for (name, tensor) in &output {
            let expected = if name == "logits" {
                &reference[name][start * fixture.vocab..]
            } else if name == "last_hidden_state" {
                &reference[name][start * fixture.hidden..]
            } else if name == "legacy_softmax" {
                let logits = &reference["logits"][start * fixture.vocab..];
                let expected = legacy_softmax(logits, count);
                near(&tensor.to_vec_f32(), &expected, "legacy_softmax");
                assert!((tensor.to_vec_f32().iter().sum::<f32>() - 1.0).abs() < 1e-5);
                continue;
            } else if name == "legacy_reduce" {
                let logits = &reference["logits"][start * fixture.vocab..];
                let sums = logits
                    .chunks_exact(fixture.vocab)
                    .map(|row| row.iter().sum())
                    .collect::<Vec<_>>();
                near(&tensor.to_vec_f32(), &sums, "legacy_reduce");
                continue;
            } else {
                &reference[name]
            };
            near(&tensor.to_vec_f32(), expected, name);
        }
        logits.extend(output["logits"].to_vec_f32());
        current = output
            .into_iter()
            .filter(|(name, _)| name.starts_with("present."))
            .map(|(name, value)| (name.replacen("present.", "past_key_values.", 1), value))
            .collect();
    }
    assert_eq!(end, ids.len());
    logits
}

fn build(
    source: &nxrt_loader::AdmittedWeightSource,
    policy: Arc<Mapping>,
    mode: Mode,
    provider: Option<Arc<dyn nxrt_ep_api::ExecutionProvider>>,
    chunk: usize,
) -> InferenceSession {
    let group = AdmittedGgufGroup::from_sources(
        std::slice::from_ref(source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let mut model = gguf::build(&group, options()).unwrap();
    assert_eq!(model.graph.opset_import(""), Some(29));
    assert!(
        model
            .graph
            .nodes()
            .values()
            .any(|node| node.op_type == "Attention")
    );
    if matches!(mode, Mode::Legacy) {
        legacy_output(&mut model.graph);
        assert_eq!(model.graph.opset_import(""), Some(12));
        assert_eq!(
            model
                .graph
                .nodes()
                .values()
                .find(|node| node.name == "legacy_reduce")
                .unwrap()
                .version,
            None
        );
    }

    if matches!(mode, Mode::Optimized | Mode::Legacy) {
        let (proof, report) = onnx_std::VersionConverter::new()
            .convert_graph_candidate(&model.graph, 29)
            .unwrap();
        assert!(report.is_success(), "{}", report.diagnostics());
        if matches!(mode, Mode::Legacy) {
            let proof = proof.unwrap();
            assert!(
                report.ops_decomposed > 0,
                "legacy Softmax must actually be rewritten"
            );
            assert!(
                report
                    .changed_nodes
                    .iter()
                    .any(|node| node.op_type == "ReduceSum" && node.source_version == Some(12))
            );
            assert!(proof.nodes().values().any(|node| node.op_type == "Flatten"));
        } else {
            assert!(
                proof.is_none(),
                "the native opset 29 graph needs no conversion"
            );
        }
    }
    let mut builder = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            model.graph,
            vec![KeyedWeightFile::gguf_source(source.clone())],
        )
        .external_weight_mapping_admission(policy)
        .option(
            "optimization",
            if matches!(mode, Mode::Baseline) {
                "none"
            } else {
                "all"
            },
        )
        .option(
            "opset_conversion",
            if matches!(mode, Mode::Baseline) {
                "none"
            } else {
                "strict"
            },
        );
    if let Some(provider) = provider {
        builder = builder.execution_provider(provider);
    } else {
        builder = builder.device(DevicePreference::Cpu);
    }
    if chunk > 0 {
        builder = builder
            .dimension_override("input_ids", 0, 1)
            .dimension_override("input_ids", 1, chunk);
    }
    let session = builder.build().unwrap();
    if matches!(mode, Mode::Legacy) {
        assert_eq!(session.graph().opset_import(""), Some(29));
        let reduce = find_graph_node(session.graph(), "legacy_reduce").unwrap_or_else(|| {
            panic!(
                "missing converted legacy_reduce: {}",
                session
                    .graph()
                    .nodes()
                    .values()
                    .map(|node| format!("{}:{} ({:?})", node.id().0, node.name, node.op_type))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        });
        assert!(reduce.inputs().get(1).is_some_and(Option::is_some));
        assert!(!reduce.attributes.contains_key("axes"));
    }
    session
}

fn find_graph_node<'a>(graph: &'a Graph, name: &str) -> Option<&'a Node> {
    graph
        .nodes()
        .values()
        .find(|node| node.name == name)
        .or_else(|| {
            graph
                .nodes()
                .values()
                .filter_map(nxrt_session::plugin_interop::plugin_shape_graph)
                .find_map(|graph| find_graph_node(graph, name))
        })
}

fn source(path: &Path) -> (nxrt_loader::AdmittedWeightSource, Arc<Mapping>) {
    let policy = Arc::new(Mapping);
    let source =
        OpenedWeightSource::open_confined(path.parent().unwrap(), "original.gguf", "original.gguf")
            .unwrap()
            .admit_and_map(policy.clone(), || Ok(()))
            .unwrap();
    (source, policy)
}

fn qnn_provider() -> Option<Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    let path = std::env::var_os("QNN_TEST_LIB_DIR")?;
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    let config = nxrt_ep_qnn::QnnConfig::htp()
        .with_library_dir(std::path::PathBuf::from(path))
        .with_htp(|htp| htp.precision = nxrt_ep_qnn::HtpPrecision::PreserveFloat32);
    Some(Arc::new(
        nxrt_ep_qnn::QnnExecutionProvider::new(config)
            .with_host_fallback(cpu)
            .unwrap(),
    ))
}

fn drift_provider() -> Option<Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    let path = std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN")?;
    assert!(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY").is_some(),
        "set NXRT_ML_DRIFT_BACKEND_LIBRARY for the selected Drift plugin"
    );
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    Some(Arc::new(
        nxrt_session::PluginExecutionProvider::new(
            nxrt_session::plugin_interop::NativePluginSpec::host(
                std::path::PathBuf::from(path),
                Some("ml_drift:metal".into()),
                "ml_drift",
                "metal",
                Default::default(),
                nxrt_session::plugin_interop::HostPluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            cpu,
        )
        .unwrap(),
    ))
}

fn drift_claims(session: &InferenceSession) -> usize {
    session
        .graph()
        .nodes()
        .values()
        .filter(|node| nxrt_session::plugin_interop::is_plugin_fused_node(node))
        .count()
}

#[test]
fn gguf_opset29_cpu_end_to_end_prefill_decode_and_legacy_rewrite() {
    let fixture = QwenSource::new(24, 37, 6, true, true);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.gguf");
    std::fs::write(&path, fixture.bytes(1.0)).unwrap();
    let (source, policy) = source(&path);
    for chunks in [&[6][..], &[3, 1, 2][..], &[1, 1, 1, 1, 1, 1][..]] {
        let baseline = execute(
            build(&source, policy.clone(), Mode::Baseline, None, 0),
            &fixture.canonical,
            chunks,
            Mode::Baseline,
        );
        let optimized = execute(
            build(&source, policy.clone(), Mode::Optimized, None, 0),
            &fixture.canonical,
            chunks,
            Mode::Optimized,
        );
        near(&optimized, &baseline, "CPU optimized vs baseline");
        let legacy = execute(
            build(&source, policy.clone(), Mode::Legacy, None, 0),
            &fixture.canonical,
            chunks,
            Mode::Legacy,
        );
        near(
            &legacy,
            &baseline,
            "CPU converted legacy Softmax vs baseline",
        );
    }
}

#[test]
fn gguf_opset29_optional_accelerator_end_to_end() {
    let fixture = QwenSource::new(24, 37, 6, true, true);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.gguf");
    std::fs::write(&path, fixture.bytes(1.0)).unwrap();
    let (source, policy) = source(&path);
    let mut providers = Vec::new();
    if let Some(provider) = drift_provider() {
        providers.push(("Drift/Metal", provider));
    }
    if let Some(provider) = qnn_provider() {
        providers.push(("QNN HTP + CPU", provider));
    }
    #[cfg(feature = "opset-e2e-cuda")]
    if std::env::var_os("NXRT_OPSET_E2E_CUDA").is_some() {
        // CUDA provider is selected through Session's explicit device route below.
        let chunks = [6];
        let baseline = build(&source, policy.clone(), Mode::Baseline, None, 0);
        let group = AdmittedGgufGroup::from_sources(
            std::slice::from_ref(&source),
            1,
            source.bytes().len(),
            || Ok(()),
        )
        .unwrap();
        let mut model = gguf::build(&group, options()).unwrap();
        legacy_output(&mut model.graph);
        let cuda = nxrt_session::SessionBuilder::new()
            .model_graph_with_keyed_weights(
                model.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Gpu { index: Some(0) })
            .option("optimization", "all")
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(cuda.graph().opset_import(""), Some(29));
        assert_eq!(cuda.device_id(), nxrt_ir::DeviceId::cuda(0));
        let expected = execute(baseline, &fixture.canonical, &chunks, Mode::Baseline);
        let actual = execute(cuda, &fixture.canonical, &chunks, Mode::Legacy);
        near(&actual, &expected, "CUDA vs scalar CPU");
    }
    if providers.is_empty() {
        eprintln!(
            "optional accelerator E2E: unset NXRT_ML_DRIFT_TEST_PLUGIN/NXRT_ML_DRIFT_BACKEND_LIBRARY and QNN_TEST_LIB_DIR; CUDA additionally requires opset-e2e-cuda and NXRT_OPSET_E2E_CUDA; CPU E2E remains mandatory"
        );
    }
    for (name, provider) in providers {
        let schedules: &[&[usize]] = if name == "Drift/Metal" {
            &[&[6]]
        } else {
            &[&[6], &[1, 1, 1, 1, 1, 1]]
        };
        for &chunks in schedules {
            let expected = execute(
                build(&source, policy.clone(), Mode::Baseline, None, 0),
                &fixture.canonical,
                chunks,
                Mode::Baseline,
            );
            let session = build(
                &source,
                policy.clone(),
                Mode::Legacy,
                Some(provider.clone()),
                chunks[0],
            );
            let claimed = session
                .graph()
                .nodes()
                .values()
                .filter(|node| {
                    nxrt_session::plugin_interop::is_plugin_fused_node(node)
                        || nxrt_ep_qnn::is_qnn_fused_node(node)
                })
                .count();
            assert!(
                claimed > 0,
                "{name}: selected EP did not claim any graph partition"
            );
            if name == "Drift/Metal" {
                let partition = session
                    .graph()
                    .nodes()
                    .values()
                    .filter_map(nxrt_session::plugin_interop::plugin_shape_graph)
                    .collect::<Vec<_>>();
                for output in ["legacy_softmax", "legacy_reduce"] {
                    assert!(
                        partition
                            .iter()
                            .any(|graph| graph.nodes().values().any(|node| node.name == output)),
                        "Metal must claim rewritten {output}"
                    );
                }
            }
            let actual = execute(session, &fixture.canonical, chunks, Mode::Legacy);
            near(&actual, &expected, name);
        }
    }
}

#[test]
fn gguf_opset29_fixed_qsa_metal_decode_and_prefill() {
    let Some(provider) = drift_provider() else {
        eprintln!(
            "fixed-QSA Metal E2E: set NXRT_ML_DRIFT_TEST_PLUGIN and NXRT_ML_DRIFT_BACKEND_LIBRARY"
        );
        return;
    };
    let fixture = plain::SyntheticQwen4Fixture::new();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed.gguf");
    std::fs::write(&path, fixture.with_aligned_heads()).unwrap();
    let tokens = &plain::TOKENS[..5];
    let (hidden, logits, _) = mixed_task::run_with_profile(
        &path,
        &[2, 1, 2],
        tokens,
        |_| {},
        |builder| {
            builder
                .device(DevicePreference::Cpu)
                .option("optimization", "all")
                .option("opset_conversion", "none")
                .build()
                .unwrap()
        },
        true,
    );
    let (actual_hidden, actual_logits, _) = mixed_task::run_with_profile(
        &path,
        &[2, 1, 2],
        tokens,
        |_| {},
        |builder| {
            let session = builder
                .execution_provider(provider.clone())
                .option("optimization", "all")
                .option("opset_conversion", "strict")
                .build()
                .unwrap();
            assert!(
                drift_claims(&session) > 0,
                "fixed-QSA GGUF must claim actual Metal partitions"
            );
            session
        },
        true,
    );
    near(&actual_hidden, &hidden, "fixed-QSA Metal hidden vs CPU");
    near(&actual_logits, &logits, "fixed-QSA Metal logits vs CPU");
}
