//! Source-import ownership/reuse only; this does not measure quantized derived caches.
use super::*;
use onnx_runtime_ep_api::resources::{ExecutionResources, KernelExecutionContext, ResourceClass};
use onnx_runtime_ep_api::{DevicePtr, ExternalMmapRegion, TensorBacking};
use onnx_runtime_ir::DeviceId;
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{
    LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};

use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};

#[test]
#[ignore = "requires resource-enabled MLX EP, actual Metal device and a fresh trace file"]
fn placed_mlx_experts_reuse_certified_sources_across_routes_and_mapping_owners() {
    use onnx_runtime_ir::routed_moe::expert_body::SelectedExpertBody;
    use onnx_runtime_ort_testkit::routed_moe::{fixture_banks, unfused_reference};
    const PAGE: usize = 65536;
    let trace_path =
        std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").expect("supply a fresh MLX trace file");
    assert!(
        !std::path::Path::new(&trace_path).exists(),
        "use a fresh trace path, not prior import evidence"
    );
    let fixture = fixture_banks(3, 48, 48, [None, None]);
    let mut reference =
        crate::InferenceSession::from_graph(unfused_reference(&fixture.graph, fixture.banks))
            .unwrap();
    let mut graph = fixture.graph;
    onnx_runtime_optimizer::quantized_grouped::QuantizedGroupedFusion
        .run(&mut graph, &PassContext::new())
        .unwrap();
    onnx_runtime_optimizer::routed_moe::RoutedMoeFusion
        .run(&mut graph, &PassContext::new())
        .unwrap();
    let node = graph
        .nodes()
        .values()
        .find(|n| n.op_type == onnx_runtime_ir::routed_moe::OP)
        .unwrap();
    let body = SelectedExpertBody::from_source(&graph, node).unwrap();
    let banks: Vec<_> = body
        .operands()
        .iter()
        .map(|operand| {
            let id = node.inputs()[operand.source().get()].unwrap();
            (
                graph.value(id).name.clone().unwrap(),
                operand.expert_bytes(),
            )
        })
        .collect();
    assert!(!banks.is_empty());
    let inputs_for = |route: usize, generation: usize| -> Vec<(String, Tensor)> {
        graph
            .inputs()
            .iter()
            .map(|&id| {
                let value = graph.value(id);
                let name = value.name.clone().unwrap();
                let shape = onnx_runtime_ir::as_static_shape(value.shape()).unwrap();
                let len = shape.iter().product::<usize>();
                let tensor = if value.dtype() == DataType::Float32 {
                    let values = if name == "router" {
                        [
                            [4., 3., -2., 4., 3., -2., 4., 3., -2.],
                            [4., 3., -2., 4., -2., 3., -2., 4., 3.],
                            [4., -2., 3., -2., 4., 3., 4., -2., 3.],
                        ][route % 3]
                            .to_vec()
                    } else if name.starts_with('s') {
                        let seed = usize::from(name.as_bytes()[1] - b'0') * 11 + generation * 17;
                        let rows = shape[1];
                        let blocks = shape[2];
                        (0..len)
                            .map(|index| {
                                let expert = index / (rows * blocks);
                                let row = (index / blocks) % rows;
                                let block = index % blocks;
                                (1 + (seed + expert + 3 * row + 2 * block) % 7) as f32
                                    * [1., 1.5, 2., 2.5][generation]
                                    / 512.
                            })
                            .collect()
                    } else {
                        (0..len)
                            .map(|index| 0.25 + (index % 7) as f32 * 0.03125)
                            .collect()
                    };
                    Tensor::from_f32(&shape, &values).unwrap()
                } else {
                    let projection = usize::from(name.as_bytes()[1] - b'0');
                    let seed = projection * 11 + generation * 17;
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
    let file_for = |first_generation| {
        let mut file = vec![0u8; banks.len() * 2 * PAGE];
        for (index, (name, _)) in banks.iter().enumerate() {
            for variant in 0..2 {
                let inputs = inputs_for(0, first_generation + variant);
                let bytes = inputs.iter().find(|(n, _)| n == name).unwrap().1.as_bytes();
                assert!(bytes.len() < PAGE);
                let offset = (index * 2 + variant) * PAGE;
                file[offset..offset + bytes.len()].copy_from_slice(bytes);
            }
        }
        file
    };
    let source_path = std::env::temp_dir().join(format!(
        "nxrt-routed-immutable-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let other_path = source_path.with_extension("other.bin");
    // Both files are complete before admission and remain immutable thereafter.
    std::fs::write(&source_path, file_for(0)).unwrap();
    std::fs::write(&other_path, file_for(2)).unwrap();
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
                    onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone())
                        .unwrap(),
                )
                .unwrap(),
        )
        .unwrap(),
    );
    let domain = host.resource_domain().unwrap().clone();
    let funding = domain.funding(DeviceKey::HOST).unwrap();
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .expect("set the resource-enabled real MLX library");
    let factory = onnx_runtime_ep_api::abi::native_arena::NativeArenaFactory::load(&path).unwrap();
    let scopes: Vec<_> = [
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
    let map = |source_path: &std::path::Path| {
        let admission = Arc::new(
            onnx_runtime_ep_api::sources::ResourceMappingAdmission::new(funding.clone()).unwrap(),
        );
        let weak = Arc::downgrade(&admission);
        let mut store = WeightStore::with_mapping_admission(admission);
        store.map_external(source_path).unwrap();
        let mapping = store.retained_external_mappings().next().unwrap();
        let pointer = mapping.bytes().as_ptr();
        let identity = mapping.identity();
        drop(mapping);
        let envelope = ExecutionResources::new(domain.clone(), scopes.clone())
            .unwrap()
            .with_initializer_sources(store.retained_external_mappings())
            .unwrap();
        (store, envelope, pointer, identity, weak)
    };
    let (store, envelope, base, identity, owner) = map(&source_path);
    let (other_store, other_envelope, other_base, other_identity, other_owner) = map(&other_path);
    assert_ne!(
        identity, other_identity,
        "new mapping owners need distinct certified identities"
    );
    let plugin = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path.into(),
                None,
                "mlx_source_reuse",
                "mlx",
                Default::default(),
                crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            host.clone(),
        )
        .unwrap(),
    );
    let configured = host
        .fork_with_expert_body_provider(
            plugin.clone(),
            vec![1],
            onnx_runtime_ep_api::ExpertPlacementPolicy::StaticEligible,
        )
        .unwrap();
    let kernel = compile(&graph, node.id(), &configured);
    let mut first = None;
    // Three certified view sets: original offset, alternate offset, new owner.
    // Ordinary mutable inputs in between must use their current bytes instead.
    for (route, variant, source) in [
        (0, 0, 0),
        (1, 0, 0),
        (2, 0, 0),
        (0, 3, 1),
        (0, 0, 0),
        (0, 1, 2),
        (2, 1, 2),
        (0, 2, 3),
        (1, 2, 3),
    ] {
        let inputs = inputs_for(route, variant);
        let expected = reference
            .run(
                &inputs
                    .iter()
                    .map(|(n, t)| (n.as_str(), t))
                    .collect::<Vec<_>>(),
            )
            .unwrap()[0]
            .to_vec_f32();
        if route == 0 && variant == 0 && first.is_none() {
            first = Some(expected.clone());
        }
        if route == 0 && source != 0 {
            assert!(
                expected
                    .iter()
                    .zip(first.as_ref().unwrap())
                    .any(|(a, b)| (a - b).abs() > 1e-4),
                "each mutable/offset/new-owner bank set must change the oracle answer at fixed routes"
            );
        }
        let tensors: Vec<_> = node
            .inputs()
            .iter()
            .map(|id| {
                let name = graph.value(id.unwrap()).name.as_ref().unwrap();
                &inputs.iter().find(|(n, _)| n == name).unwrap().1
            })
            .collect();
        let strides: Vec<Vec<i64>> = tensors
            .iter()
            .map(|t| {
                let mut s = vec![1; t.shape.len()];
                for i in (0..s.len().saturating_sub(1)).rev() {
                    s[i] = s[i + 1] * t.shape[i + 1] as i64;
                }
                s
            })
            .collect();
        let views: Vec<_> = tensors
            .iter()
            .zip(&strides)
            .enumerate()
            .map(|(slot, (tensor, stride))| {
                let name = graph
                    .value(node.inputs()[slot].unwrap())
                    .name
                    .as_ref()
                    .unwrap();
                if source != 1
                    && let Some(index) = banks.iter().position(|(n, _)| n == name)
                {
                    let offset = (index * 2 + usize::from(source == 2)) * PAGE;
                    let (base, id) = if source == 3 {
                        (other_base, other_identity)
                    } else {
                        (base, identity)
                    };
                    TensorView::new(
                        DevicePtr(base.wrapping_add(offset).cast()),
                        tensor.dtype,
                        &tensor.shape,
                        stride,
                        DeviceId::cpu(),
                    )
                    .with_backing(TensorBacking::ExternalMmap(
                        ExternalMmapRegion {
                            mapping_id: id,
                            offset,
                            len: tensor.as_bytes().len(),
                        },
                    ))
                } else {
                    view(tensor, stride)
                }
            })
            .collect();
        let mut output = vec![f32::NAN; 144];
        let mut destination = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(output.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, 3, 48],
            &[144, 48, 1],
            DeviceId::cpu(),
        );
        let metadata: Vec<_> = views
            .iter()
            .map(|v| onnx_runtime_ep_api::TensorMetadata::new(v.dtype, v.shape, true))
            .collect();
        let output_metadata = [onnx_runtime_ep_api::OutputMetadata::from_view(&destination)];
        let cached = kernel
            .workspace_requirement(&metadata, &output_metadata)
            .unwrap();
        let requirement = kernel
            .workspace_requirement_for_execution(
                &views,
                std::slice::from_ref(&destination),
                &metadata,
                &output_metadata,
                Some(cached),
            )
            .unwrap()
            .require_ready()
            .unwrap();
        let mut storage =
            vec![
                0u128;
                (requirement.capacity.preferred() as usize + requirement.alignment + 16)
                    .div_ceil(16)
            ];
        let pointer = storage.as_mut_ptr().cast::<u8>();
        let pointer = pointer.wrapping_add(pointer.align_offset(requirement.alignment.max(16)));
        let lane = onnx_runtime_ep_api::WorkspaceView::new(
            onnx_runtime_ep_api::DevicePtrMut(pointer.cast()),
            requirement.capacity.preferred() as usize,
        );
        let resources = if source == 3 {
            &other_envelope
        } else {
            &envelope
        };
        kernel
            .execute_in_context(
                &views,
                std::slice::from_mut(&mut destination),
                KernelExecutionContext::new(Some(lane), Some(resources)),
            )
            .unwrap();
        for (got, want) in output.iter().zip(&expected) {
            assert!(
                got.is_finite() && (got - want).abs() <= 2e-5 * want.abs().max(1.),
                "route={route} source={source}: {got} != {want}"
            );
        }
    }
    let live = manager.process_used(Tier::Host);
    drop(store);
    drop(other_store);
    drop(envelope);
    drop(other_envelope);
    assert_eq!(
        manager.process_used(Tier::Host),
        live,
        "cached imports retain original source funding after source catalogs and stores drop"
    );
    // MappedFile alone retains each original admission after stores/catalogs
    // disappear. No local strong policy owner or custom accounting wrapper exists.
    assert!(
        owner.upgrade().is_some() && other_owner.upgrade().is_some(),
        "cached leaf imports must retain both actual MappedFile owners"
    );
    drop(kernel);
    drop(configured);
    drop(plugin);
    assert!(
        owner.upgrade().is_none() && other_owner.upgrade().is_none(),
        "last imported leaf destruction must retire both original mapping owners"
    );
    drop(scopes);
    drop(funding);
    drop(host);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
    std::fs::remove_file(source_path).unwrap();
    std::fs::remove_file(other_path).unwrap();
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
    let exact_u64 = |value: &serde_json::Value| {
        value
            .as_u64()
            .or_else(|| value.as_str().and_then(|v| v.parse().ok()))
            .expect("identity/offset/bytes must preserve exact integer precision")
    };
    let mut actual = std::collections::BTreeMap::new();
    for event in events
        .iter()
        .filter(|event| event["name"] == "mlx.immutable_import")
    {
        let args = &event["args"];
        assert!(
            args["dtype"].is_u64(),
            "import dtype must be a precise integer"
        );
        assert!(
            args["shape"].is_array() || args["shape"].is_string(),
            "import trace must identify its shape"
        );
        let key = (
            exact_u64(&args["source_identity"]),
            exact_u64(&args["view_offset"]),
            exact_u64(&args["bytes"]),
        );
        *actual.entry(key).or_insert(0usize) += 1;
    }
    let mut expected_keys = std::collections::BTreeMap::new();
    for (owner, variant) in [(identity, 0), (identity, 1), (other_identity, 0)] {
        for (index, (_, bytes)) in banks.iter().enumerate() {
            let key = (
                owner as u64,
                ((index * 2 + variant) * PAGE + bytes) as u64,
                *bytes as u64,
            );
            assert!(
                expected_keys.insert(key, 1usize).is_none(),
                "fixture view keys must be unique"
            );
        }
    }
    assert_eq!(
        actual, expected_keys,
        "every certified owner/expert/offset view imports exactly once; warm/mutable calls cannot reuse a wrong key or introduce duplicates"
    );
    let imports: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "mlx.immutable_import_bytes")
        .collect();
    assert_eq!(
        imports.len(),
        3 * banks.len(),
        "only cold certified owner/offset view sets import; warm route/row changes and ordinary mutable views must not add immutable imports"
    );
    let imported_bytes: f64 = imports
        .iter()
        .map(|event| {
            event["args"]["bytes"]
                .as_f64()
                .expect("source-import trace reports actual imported view bytes")
        })
        .sum();
    assert_eq!(
        imported_bytes,
        (3 * banks.iter().map(|(_, bytes)| bytes).sum::<usize>()) as f64,
        "cold imports cover exactly the selected expert slices, not full banks or repeated warm views"
    );
}
