//! Real serialized model loading, production EP fusion and MLX source imports.
//! This proves source reuse, not derived quantized materialization caching.
use super::*;
use onnx_runtime_ep_api::resources::{ExecutionResources, ResourceClass};
use onnx_runtime_ep_api::sources::ResourceMappingAdmission;
use onnx_runtime_memory_api::DeviceKey;
use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
use prost::Message;

struct ModelFiles(std::path::PathBuf);
impl Drop for ModelFiles {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
#[test]
#[ignore = "requires production resource-enabled MLX, actual Metal and a fresh trace file"]
fn loaded_external_moe_runs_placed_mlx_experts_and_reuses_source_views() {
    check_loaded_sources(false);
}

#[test]
#[ignore = "requires production resource-enabled MLX, actual Metal and a fresh trace file"]
fn loaded_q4_external_moe_runs_real_mlx_and_recovers_after_completed_body_failure() {
    check_loaded_sources(true);
}

fn check_loaded_sources(q4: bool) {
    use onnx_runtime_ort_testkit::routed_moe::{fixture_banks, unfused_reference};
    const PAGE: usize = 65536;
    let trace_path =
        std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").expect("supply a fresh MLX trace file");
    assert!(!std::path::Path::new(&trace_path).exists());
    let width = if q4 { 64 } else { 48 };
    let formats = if q4 {
        [Some(onnx_runtime_ir::dequantize_packed::Format::Q4_0); 2]
    } else {
        [None, None]
    };
    let repeats = if q4 { 2 } else { 1 };
    let fixture = fixture_banks(3 * repeats, width, width, formats);
    let mut oracle_graph = unfused_reference(&fixture.graph, fixture.banks);
    let selected_output = oracle_graph.outputs().len();
    oracle_graph.add_output(fixture.selected);
    let mut reference = crate::InferenceSession::from_graph(oracle_graph).unwrap();
    let inputs_for = |route: usize, generation: usize| -> Vec<(String, Tensor)> {
        fixture
            .graph
            .inputs()
            .iter()
            .map(|&id| {
                let value = fixture.graph.value(id);
                let name = value.name.clone().unwrap();
                let shape = onnx_runtime_ir::as_static_shape(value.shape()).unwrap();
                let len = shape.iter().product::<usize>();
                let tensor = if value.dtype() == DataType::Float32 {
                    let values = if name == "router" {
                        [
                            [4., 3., -2., 4., 3., -2., 4., 3., -2.],
                            [4., 3., -2., 4., -2., 3., -2., 4., 3.],
                            [4., -2., 3., -2., 4., 3., 4., -2., 3.],
                            [4., -2., 3., 4., -2., 3., 4., -2., 3.],
                        ][route]
                            .repeat(repeats)
                    } else if name.starts_with('s') {
                        let seed = usize::from(name.as_bytes()[1] - b'0') * 11;
                        let rows = shape[1];
                        let blocks = shape[2];
                        (0..len)
                            .map(|index| {
                                let expert = index / (rows * blocks);
                                let row = (index / blocks) % rows;
                                let block = index % blocks;
                                (1 + (seed + expert + 3 * row + 2 * block) % 7) as f32 / 512.
                            })
                            .collect()
                    } else {
                        (0..len)
                            .map(|index| {
                                0.25 + (index % 7) as f32 * 0.03125 + generation as f32 * 0.015625
                            })
                            .collect()
                    };
                    Tensor::from_f32(&shape, &values).unwrap()
                } else if q4 {
                    // GGUF Q4_0: little-endian f16 scale followed by 16 bytes
                    // whose low/high nibbles encode the first/last 16 columns.
                    // Each expert, row and projection has different legal data.
                    let projection = usize::from(name.as_bytes()[1] - b'0');
                    let rows = if projection == 1 { 2 * width } else { width };
                    let blocks_per_expert = rows * (width / 32);
                    let mut bytes = Vec::with_capacity(len);
                    for block in 0..len / 18 {
                        let expert = block / blocks_per_expert;
                        let local = block % blocks_per_expert;
                        let row = local / (width / 32);
                        let seed = projection * 11 + expert * 5 + row * 5 + local;
                        let scale_bits = [0x1800u16, 0x1c00, 0x2000][seed % 3];
                        bytes.extend_from_slice(&scale_bits.to_le_bytes());
                        for k in 0..16 {
                            let low = 9 + (seed + k * 7) % 3;
                            let high = 9 + (seed + (k + 16) * 7) % 3;
                            bytes.push(((high << 4) | low) as u8);
                        }
                    }
                    assert_eq!(bytes.len(), len);
                    Tensor::from_raw(value.dtype(), shape, &bytes).unwrap()
                } else {
                    let projection = usize::from(name.as_bytes()[1] - b'0');
                    let seed = projection * 11;
                    let rows = shape[1];
                    let width = shape[2];
                    let depth = 48;
                    let blocks = depth / 16;
                    let zero = |expert, row, block| 6 + (seed + 2 * expert + row + block) % 4;
                    let bytes: Vec<_> = (0..len)
                        .map(|index| {
                            let expert = index / (rows * width);
                            let row = (index / width) % rows;
                            let pair = index % width;
                            if name.starts_with('z') {
                                let block = pair * 2;
                                let low = zero(expert, row, block);
                                let high = if block + 1 < blocks {
                                    zero(expert, row, block + 1)
                                } else {
                                    (seed + expert + row) % 16
                                }; // ignored odd-block padding
                                ((high << 4) | low) as u8
                            } else {
                                let depth = pair * 2;
                                let code = |k| {
                                    zero(expert, row, k / 16)
                                        + 1
                                        + (seed + 3 * expert + 5 * row + 7 * k) % 3
                                };
                                ((code(depth + 1) << 4) | code(depth)) as u8
                            }
                        })
                        .collect();
                    Tensor::from_raw(value.dtype(), shape, &bytes).unwrap()
                };
                (name, tensor)
            })
            .collect()
    };

    let initial = inputs_for(0, 0);
    let mut graph = fixture.graph.clone();
    // Keep the source standard ONNX graph. Only source storage changes here;
    // production CPU provider passes must discover and fuse the MoE pattern.
    let bank_ids: Vec<_> = graph
        .inputs()
        .iter()
        .copied()
        .filter(|&id| {
            matches!(
                graph.value(id).name.as_deref(),
                Some("w1" | "s1" | "z1" | "w2" | "s2" | "z2")
            )
        })
        .collect();
    assert_eq!(bank_ids.len(), if q4 { 2 } else { 6 });
    if q4 {
        let first = initial
            .iter()
            .find(|(name, _)| name == "w1")
            .unwrap()
            .1
            .as_bytes();
        let down = initial
            .iter()
            .find(|(name, _)| name == "w2")
            .unwrap()
            .1
            .as_bytes();
        let stride = first.len() / 3;
        assert_ne!(
            &first[..stride],
            &first[stride..2 * stride],
            "expert 1 must differ from expert 0"
        );
        assert_ne!(
            &first[stride..2 * stride],
            &first[2 * stride..],
            "expert 2 must differ from expert 1"
        );
        assert_ne!(
            &first[..18],
            &down[..18],
            "first/down decoding cannot share a constant block"
        );
    }
    let files = ModelFiles(std::env::temp_dir().join(format!(
            "nxrt-loaded-mlx-moe-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        )));
    std::fs::create_dir(&files.0).unwrap();
    let mut bank_file = vec![0u8; (bank_ids.len() + 1) * PAGE];
    let mut expected_views = std::collections::BTreeMap::new();
    for (index, &id) in bank_ids.iter().enumerate() {
        let value = graph.value(id);
        let name = value.name.as_ref().unwrap();
        let tensor = &initial.iter().find(|(n, _)| n == name).unwrap().1;
        let shape = onnx_runtime_ir::as_static_shape(value.shape()).unwrap();
        let dtype = value.dtype();
        let bytes = tensor.as_bytes();
        let offset = (index + 1) * PAGE;
        assert!(bytes.len() < PAGE);
        bank_file[offset..offset + bytes.len()].copy_from_slice(bytes);
        let expert_bytes = bytes.len() / 3;
        let body_shape = if q4 {
            vec![expert_bytes as u64]
        } else {
            match name.as_bytes()[0] {
                b'w' => vec![shape[1] as u64, 3, 8],
                b's' => vec![shape[1] as u64, 3],
                b'z' => vec![shape[1] as u64, 2],
                _ => unreachable!(),
            }
        };
        expected_views.insert(
            (
                (offset + expert_bytes) as u64,
                expert_bytes as u64,
                // Pinned MLX 0.32.4 mlx-c array.h mlx_dtype: UINT8=1, FLOAT32=10.
                match dtype {
                    DataType::Uint8 => 1,
                    DataType::Float32 => 10,
                    _ => unreachable!(),
                },
                body_shape,
            ),
            1usize,
        );
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(onnx_runtime_ir::TensorData::from_raw(
                dtype,
                shape,
                bytes.to_vec(),
            ))),
        );
    }
    graph.set_inputs(
        graph
            .inputs()
            .iter()
            .copied()
            .filter(|id| !bank_ids.contains(id))
            .collect(),
    );
    // The encoder writes inline storage. Make the serialized ONNX external
    // contract explicit; the real loader resolves this relative bank pathname.
    let mut model =
        onnx_runtime_loader::encode_model_proto(&onnx_runtime_loader::Model::new(&graph)).unwrap();
    for (index, &id) in bank_ids.iter().enumerate() {
        let name = graph.value(id).name.as_ref().unwrap();
        let tensor = model
            .graph
            .as_mut()
            .unwrap()
            .initializer
            .iter_mut()
            .find(|t| &t.name == name)
            .unwrap();
        let length = tensor.raw_data.len();
        tensor.raw_data.clear();
        tensor.data_location = 1;
        tensor.external_data = [
            ("location".to_string(), "banks.bin".to_string()),
            ("offset".into(), ((index + 1) * PAGE).to_string()),
            ("length".into(), length.to_string()),
        ]
        .into_iter()
        .map(|(key, value)| onnx_runtime_loader::proto::onnx::StringStringEntryProto { key, value })
        .collect();
    }
    std::fs::write(files.0.join("banks.bin"), bank_file).unwrap();
    let model_path = files.0.join("model.onnx");
    std::fs::write(&model_path, model.encode_to_vec()).unwrap();
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        256 << 20,
        0,
    )));
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            onnx_runtime_ep_cpu::CpuMemoryResources::default()
                .with_buffer_memory(
                    onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books).unwrap(),
                )
                .unwrap(),
        )
        .unwrap(),
    );
    let domain = host.resource_domain().unwrap().clone();
    let funding = domain.funding(DeviceKey::HOST).unwrap();
    let plugin_path = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .expect("supply the merged production MLX library; do not enable research routes");
    assert!(
        std::env::var_os("ONNXRUNTIME_EP_MLX_EXPERIMENTAL_BLOCK16_GEMV").is_none(),
        "unmerged research route must remain disabled"
    );
    let factory =
        onnx_runtime_ep_api::abi::native_arena::NativeArenaFactory::load(&plugin_path).unwrap();
    let scopes = [
        ResourceClass::Weights,
        ResourceClass::SessionWorkspace,
        ResourceClass::StepWorkspace,
    ]
    .into_iter()
    .map(|class| {
        factory
            .prepare_scope(
                &funding,
                class,
                onnx_runtime_ep_api::CapacityRange::exact(16 << 20),
            )
            .unwrap()
    })
    .collect();
    let envelope = Arc::new(ExecutionResources::new(domain, scopes).unwrap());
    let plugin = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                plugin_path.into(),
                None,
                "mlx_loaded_experts",
                "mlx",
                Default::default(),
                crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            host.clone(),
        )
        .unwrap(),
    );
    let observation = Arc::new(ExpertBodyObservation::default());
    let target: Arc<dyn ExecutionProvider> = if q4 {
        Arc::new(ObservedExpertProvider {
            inner: plugin.clone(),
            observation: observation.clone(),
            zero_body: false,
        })
    } else {
        plugin.clone()
    };
    let configured = host
        .fork_with_expert_body_provider(
            target.clone(),
            vec![1],
            onnx_runtime_ep_api::ExpertPlacementPolicy::StaticEligible,
        )
        .unwrap();
    let admission = Arc::new(ResourceMappingAdmission::new(funding).unwrap());
    let owner = Arc::downgrade(&admission);
    let mut session = crate::InferenceSession::builder()
        .model(&model_path)
        .execution_provider(configured.clone())
        .execution_resources(envelope.clone())
        .external_weight_mapping_admission(admission)
        .option("optimization", "none")
        .build()
        .unwrap();
    assert!(
        session
            .graph()
            .nodes()
            .values()
            .any(|node| node.op_type == onnx_runtime_ir::routed_moe::OP),
        "production EP passes must fuse the loaded standard source graph"
    );
    let loaded_mappings: Vec<_> = session.exec.weights.retained_external_mappings().collect();
    assert_eq!(
        loaded_mappings.len(),
        1,
        "loader must map the coarse bank file once"
    );
    let expected_owner = loaded_mappings[0].identity() as u64;
    drop(loaded_mappings);
    drop(envelope);
    assert!(
        owner.upgrade().is_some(),
        "loaded store/catalog retain the actual mapped owner policy"
    );
    let mut previous: Option<Vec<f32>> = None;
    let routes = [0, 1, 2, 3, 0, 1, 2, 3, 0];
    for (run, route) in routes.into_iter().enumerate() {
        let mut inputs = inputs_for(route, 0);
        // Banks remain immutable; change actual activation values every Run.
        let dynamic = inputs_for(route, run);
        for (name, tensor) in &mut inputs {
            if name == "x" {
                *tensor = dynamic.iter().find(|(n, _)| n == "x").unwrap().1.clone();
            }
        }
        let all: Vec<_> = inputs.iter().map(|(name, t)| (name.as_str(), t)).collect();
        let oracle = reference.run(&all).unwrap();
        assert_eq!(
            oracle[selected_output]
                .to_vec_i64()
                .iter()
                .filter(|&&expert| expert == 1)
                .count(),
            [3, 2, 1, 0][route] * repeats,
            "independent standard TopK proves foreign rows, including completely unselected batches"
        );
        let expected = oracle[0].to_vec_f32();
        let runtime: Vec<_> = inputs
            .iter()
            .filter(|(name, _)| name == "x" || name == "router")
            .map(|(name, t)| (name.as_str(), t))
            .collect();
        let before = observation.calls.load(std::sync::atomic::Ordering::Relaxed);
        let actual = session.run(&runtime).unwrap()[0].to_vec_f32();
        if q4 {
            assert_eq!(
                observation.calls.load(std::sync::atomic::Ordering::Relaxed) - before,
                usize::from(route != 3),
                "unselected batches must not call the actual GPU body"
            );
        }
        assert_eq!(actual.len(), expected.len());
        if q4 {
            let peak = expected.iter().map(|x| x.abs()).fold(0f32, f32::max);
            assert!(expected.iter().all(|v| v.is_finite()) && peak > 100. * 1e-6);
            assert!(
                expected.iter().any(|v| v.abs() > 1e-6 + 2e-5 * v.abs()),
                "zero-output negative control must fail the Q4 oracle"
            );
        }
        for (got, want) in actual.iter().zip(&expected) {
            let tolerance = if q4 {
                1e-6 + 2e-5 * want.abs()
            } else {
                2e-5 * want.abs().max(1.)
            };
            assert!(
                got.is_finite() && (got - want).abs() <= tolerance,
                "run={run} route={route}: {got} != {want}"
            );
        }
        if let Some(prior) = previous {
            if q4 {
                let peak = actual.iter().map(|v| v.abs()).fold(0f32, f32::max);
                let delta = actual
                    .iter()
                    .zip(&prior)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(
                    delta > 10. * (1e-6 + 2e-5 * peak),
                    "changed Q4 routes/X must produce a signal above oracle tolerance"
                );
            }
            assert_ne!(
                actual, prior,
                "changing routes/activation values must not replay stale outputs"
            );
        }
        previous = Some(actual);
    }
    if q4 {
        let rows = observation.rows.lock().unwrap();
        assert!(
            rows.contains(&6) && rows.contains(&4) && rows.contains(&2),
            "actual Q4 body must cover >4-row decode/GEMM and smaller batches: {rows:?}"
        );
        drop(rows);
        let inputs = inputs_for(0, 10);
        let all: Vec<_> = inputs.iter().map(|(name, t)| (name.as_str(), t)).collect();
        let expected = reference.run(&all).unwrap()[0].to_vec_f32();
        let runtime: Vec<_> = all
            .iter()
            .copied()
            .filter(|(name, _)| *name == "x" || *name == "router")
            .collect();
        let before = observation.calls.load(std::sync::atomic::Ordering::Relaxed);
        observation
            .fail_after_compute
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let error = session.run(&runtime).unwrap_err().to_string();
        assert!(error.contains("injected completed body failure"), "{error}");
        assert_eq!(
            observation.calls.load(std::sync::atomic::Ordering::Relaxed),
            before + 1
        );
        observation
            .fail_after_compute
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let actual = session.run(&runtime).unwrap()[0].to_vec_f32();
        assert_eq!(actual.len(), expected.len());
        for (got, want) in actual.iter().zip(&expected) {
            assert!(
                got.is_finite() && (got - want).abs() <= 1e-6 + 2e-5 * want.abs(),
                "healthy Q4 retry: {got} != {want}"
            );
        }
    }
    drop(session);
    drop(configured);
    drop(target);
    drop(plugin);
    assert!(
        owner.upgrade().is_none(),
        "session and imported-leaf destruction must release the actual mapping owner"
    );
    let trace: serde_json::Value =
        serde_json::from_slice(&std::fs::read(trace_path).unwrap()).unwrap();
    let events = trace
        .as_array()
        .or_else(|| {
            trace
                .get("traceEvents")
                .and_then(serde_json::Value::as_array)
        })
        .unwrap();
    let computes = events
        .iter()
        .filter(|e| {
            e["name"]
                .as_str()
                .is_some_and(|name| name.starts_with("mlx.compute["))
        })
        .count();
    assert_eq!(
        computes,
        routes.iter().filter(|&&route| route != 3).count() + if q4 { 2 } else { 0 },
        "only batches selecting expert 1 execute its actual MLX body; skip then return must remain correct"
    );
    assert!(
        events.iter().filter(|e| e["name"] == "mlx.eval").count() >= computes,
        "actual GPU evaluation required for every placed body call"
    );
    let exact = |value: &serde_json::Value| {
        value
            .as_u64()
            .or_else(|| value.as_str().and_then(|s| s.parse().ok()))
            .unwrap()
    };
    let mut actual_views = std::collections::BTreeMap::new();
    let mut owners = std::collections::BTreeSet::new();
    for event in events
        .iter()
        .filter(|e| e["name"] == "mlx.immutable_import")
    {
        let args = &event["args"];
        owners.insert(exact(&args["source_identity"]));
        let shape = args["shape"]
            .as_array()
            .expect("structured import shape")
            .iter()
            .map(exact)
            .collect::<Vec<_>>();
        let key = (
            exact(&args["view_offset"]),
            exact(&args["bytes"]),
            exact(&args["dtype"]),
            shape,
        );
        *actual_views.entry(key).or_insert(0usize) += 1;
    }
    assert_eq!(
        owners,
        std::collections::BTreeSet::from([expected_owner]),
        "all declared source banks must import from the actual loader-owned coarse mapping"
    );
    assert_eq!(
        actual_views, expected_views,
        "each expert-1 source view imports once across normal Runs and any failure/retry; dtype, shape, offset and bytes must all match"
    );
}
