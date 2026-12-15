//! Actual factory/dispatch acceptance. Costs are explicit test controls, not measurements.
use super::*;
use onnx_runtime_ep_api::{ExpertCostEstimate, ExpertPlacementPolicy};

use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
use std::sync::atomic::Ordering;

#[derive(Clone, Copy)]
enum Choice {
    Cpu,
    Target,
    Crossing,
}
impl Choice {
    fn policy(self) -> ExpertPlacementPolicy {
        let (cpu, target) = match self {
            Self::Cpu => (
                ExpertCostEstimate::new(1, 0),
                ExpertCostEstimate::new(100, 1),
            ),
            Self::Target => (
                ExpertCostEstimate::new(100, 0),
                ExpertCostEstimate::new(1, 1),
            ),
            // One preferred tile: 1 row stays CPU (10 < 16), while 2/3
            // rows choose the target (20 > 17, 30 > 18).
            Self::Crossing => (
                ExpertCostEstimate::new(10, 0),
                ExpertCostEstimate::new(1, 15),
            ),
        };
        ExpertPlacementPolicy::EstimatedCosts { cpu, target }
    }
    fn target(self, rows: usize) -> bool {
        match self {
            Self::Cpu => false,
            Self::Target => rows != 0,
            Self::Crossing => rows >= 2,
        }
    }
}

fn check_dynamic_selection(use_mlx: bool, choice: Choice, direct: bool) {
    let _test_context = (!use_mlx).then(isolated_test_body_context);
    use onnx_runtime_ep_api::resources::{ExecutionResources, ResourceClass};
    use onnx_runtime_memory_api::DeviceKey;
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
    use onnx_runtime_ort_testkit::routed_moe::{fixture_banks, unfused_reference};

    let fixture = fixture_banks(3, 48, 48, [None, None]);
    let mut original = unfused_reference(&fixture.graph, fixture.banks);
    let selected_output = original.outputs().len();
    original.add_output(fixture.selected);
    let mut reference = crate::InferenceSession::from_graph(original).unwrap();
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
    let node_id = node.id();
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        256 << 20,
        0,
    )));
    let host = if use_mlx {
        let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books).unwrap();
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(
                onnx_runtime_ep_cpu::CpuMemoryResources::default()
                    .with_buffer_memory(memory)
                    .unwrap(),
            )
            .unwrap(),
        )
    } else {
        provider(Arc::new(WeightStore::new()))
    };
    let observation = Arc::new(ExpertBodyObservation::default());
    let (target, resources): (Arc<dyn ExecutionProvider>, Option<Arc<ExecutionResources>>) =
        if use_mlx {
            let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
                .expect("set the production resource-enabled MLX image");
            let factory =
                onnx_runtime_ep_api::abi::native_arena::NativeArenaFactory::load(&path).unwrap();
            let domain = host.resource_domain().unwrap().clone();
            let funding = domain.funding(DeviceKey::HOST).unwrap();
            let scopes = [
                ResourceClass::Weights,
                ResourceClass::SessionWorkspace,
                ResourceClass::StepWorkspace,
            ]
            .into_iter()
            .map(|class| {
                let scope = factory
                    .prepare_scope(
                        &funding,
                        class,
                        onnx_runtime_ep_api::CapacityRange::exact(16 << 20),
                    )
                    .unwrap();
                if class == ResourceClass::StepWorkspace {
                    *observation.expected_scope.lock().unwrap() =
                        Some((scope.slot(), scope.identity()));
                }
                scope
            })
            .collect();
            let resources = Arc::new(ExecutionResources::new(domain, scopes).unwrap());
            let plugin = Arc::new(
                crate::PluginExecutionProvider::new(
                    crate::plugin_interop::NativePluginSpec::host(
                        path.into(),
                        None,
                        "mlx_dynamic_experts",
                        "mlx",
                        Default::default(),
                        crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
                    )
                    .unwrap(),
                    host.clone(),
                )
                .unwrap(),
            );
            (plugin, Some(resources))
        } else {
            (host.clone(), None)
        };
    let target = Arc::new(ObservedExpertProvider {
        inner: target,
        observation: observation.clone(),
        zero_body: !use_mlx,
    });
    let configured = host
        .fork_with_expert_body_provider(target, vec![1], choice.policy())
        .unwrap();
    let kernel = direct.then(|| compile(&graph, node_id, &configured));
    let mut session = if direct {
        None
    } else {
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), Arc::new(WeightStore::new()))
            .execution_provider(configured);
        if let Some(resources) = &resources {
            builder = builder.execution_resources(resources.clone());
        }
        Some(builder.build().unwrap())
    };
    assert!(
        observation.compiles.load(Ordering::Relaxed) > 0,
        "actual target program must be compiled even when estimates later choose CPU"
    );
    let mut observed_target = Vec::new();
    let mut prior = None;
    for (turn, route) in [0usize, 1, 2, 0].into_iter().enumerate() {
        let routers = [
            [4., 3., -2., 4., -2., 3., 4., -2., 3.],
            [4., 3., -2., -2., 4., 3., 4., -2., 3.],
            [4., 3., -2., -2., 4., 3., 3., 4., -2.],
        ];
        let inputs: Vec<_> = graph
            .inputs()
            .iter()
            .map(|&id| {
                let value = graph.value(id);
                let name = value.name.clone().unwrap();
                let shape = onnx_runtime_ir::as_static_shape(value.shape()).unwrap();
                let count = shape.iter().product::<usize>();
                let tensor = if value.dtype() == DataType::Float32 {
                    let values: Vec<_> = (0..count)
                        .map(|i| {
                            if name == "router" {
                                routers[route][i]
                            } else if name.starts_with('s') {
                                0.01 * (1 + i % 5) as f32
                            } else {
                                ((i + turn * 3) % 17) as f32 * 0.03125 - 0.25
                            }
                        })
                        .collect();
                    Tensor::from_f32(&shape, &values).unwrap()
                } else {
                    let bytes: Vec<_> = (0..count)
                        .map(|i| {
                            if name.starts_with('z')
                                || (!use_mlx && name == "w2" && i / (count / shape[0]) == 1)
                            {
                                // The CPU protocol stub is valid only for this explicitly
                                // zero down projection. Other experts remain nonzero.
                                0x77
                            } else {
                                (((i * 7 + 3) % 16) << 4 | ((i * 3 + 1) % 16)) as u8
                            }
                        })
                        .collect();
                    Tensor::from_raw(value.dtype(), shape, &bytes).unwrap()
                };
                (name, tensor)
            })
            .collect();
        let borrowed: Vec<_> = inputs.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let oracle = reference.run(&borrowed).unwrap();
        let expected = oracle[0].to_vec_f32();
        assert!(
            expected.iter().any(|v| v.abs() > 1e-5),
            "full source oracle must be nonzero"
        );
        let selected = oracle[selected_output].to_vec_i64();
        let rows = selected.iter().filter(|&&e| e == 1).count();
        assert_eq!(
            rows,
            route + 1,
            "independent standard TopK must prove the row-count boundary"
        );
        let mut before = observation.calls.load(Ordering::Relaxed);
        let mut before_rows = observation.rows.lock().unwrap().len();
        let actual = if let Some(kernel) = &kernel {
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
                    let mut strides = vec![1; t.shape.len()];
                    for axis in (0..strides.len().saturating_sub(1)).rev() {
                        strides[axis] = strides[axis + 1] * t.shape[axis + 1] as i64;
                    }
                    strides
                })
                .collect();
            let views: Vec<_> = tensors
                .iter()
                .zip(&strides)
                .map(|(t, s)| view(t, s))
                .collect();
            let mut output = vec![42f32; 3 * 48];
            let mut destination = TensorMut::new(
                DevicePtrMut(output.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 3, 48],
                &[144, 48, 1],
                onnx_runtime_ir::DeviceId::cpu(),
            );
            let metadata: Vec<_> = views
                .iter()
                .map(|v| onnx_runtime_ep_api::TensorMetadata::new(v.dtype, v.shape, true))
                .collect();
            let outputs = [onnx_runtime_ep_api::OutputMetadata::from_view(&destination)];
            let cached = kernel.workspace_requirement(&metadata, &outputs).unwrap();
            let requirement = kernel
                .workspace_requirement_for_execution(
                    &views,
                    std::slice::from_ref(&destination),
                    &metadata,
                    &outputs,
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
            let base = storage.as_mut_ptr().cast::<u8>();
            let base = base.wrapping_add(base.align_offset(requirement.alignment.max(16)));
            let loan = WorkspaceView::new(
                DevicePtrMut(base.cast()),
                requirement.capacity.preferred() as usize,
            );
            if !use_mlx && matches!(choice, Choice::Crossing) && turn == 1 {
                observation
                    .fail_after_compute
                    .store(true, Ordering::Relaxed);
                let failure = kernel
                    .execute_in_context(
                        &views,
                        std::slice::from_mut(&mut destination),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(loan),
                            resources.as_deref(),
                        ),
                    )
                    .unwrap_err()
                    .to_string();
                observation
                    .fail_after_compute
                    .store(false, Ordering::Relaxed);
                assert!(
                    failure.contains("injected completed body failure"),
                    "{failure}"
                );
                assert_eq!(
                    observation.calls.load(Ordering::Relaxed),
                    before + 1,
                    "target executes once before its error, without reselecting/retrying another body"
                );
                assert_eq!(
                    output,
                    vec![42.; 3 * 48],
                    "a target error must not publish partial output or silently retry on CPU"
                );
                // Retry below with the identical kernel/policy/loan. Only the
                // successful execution belongs in the following row witness.
                before = observation.calls.load(Ordering::Relaxed);
                before_rows = observation.rows.lock().unwrap().len();
            }
            kernel
                .execute_in_context(
                    &views,
                    std::slice::from_mut(&mut destination),
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                        Some(loan),
                        resources.as_deref(),
                    ),
                )
                .unwrap();
            output
        } else {
            session.as_mut().unwrap().run(&borrowed).unwrap()[0].to_vec_f32()
        };
        let calls = observation.calls.load(Ordering::Relaxed) - before;
        let executed_rows = observation.rows.lock().unwrap()[before_rows..].to_vec();
        let target = choice.target(rows);
        assert_eq!(
            calls != 0,
            target,
            "actual production dispatch must follow the explicit estimates, not static eligibility"
        );
        if target {
            assert_eq!(
                executed_rows.iter().sum::<usize>(),
                rows,
                "target receives exactly the independently selected rows"
            );
            if direct {
                assert_eq!(
                    executed_rows,
                    vec![rows],
                    "preferred loan must yield one real body fragment"
                );
            }
        } else {
            assert!(
                executed_rows.is_empty(),
                "CPU choice cannot launch the target"
            );
        }
        observed_target.push(target);
        for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                got.is_finite() && (got - want).abs() <= 2e-5 * want.abs().max(1.),
                "turn={turn} element={i}: {got} != {want}"
            );
        }
        assert_eq!(actual.len(), expected.len());
        if let Some(prior) = prior {
            assert_ne!(
                actual, prior,
                "changed live activations must not replay stale outputs"
            );
        }
        prior = Some(actual);
    }
    if matches!(choice, Choice::Crossing) {
        assert_eq!(observed_target, [false, true, true, false]);
    }
}

#[test]
fn dynamic_costs_switch_cpu_and_target_on_the_same_routed_kernel() {
    check_dynamic_selection(false, Choice::Crossing, true);
}
#[test]
#[ignore = "requires resource-enabled real MLX/Metal; fresh-process trace must show zero MLX compute/eval"]
fn funded_mlx_dynamic_costs_choose_cpu_without_body_compute() {
    check_dynamic_selection(true, Choice::Cpu, false);
}
#[test]
#[ignore = "requires resource-enabled real MLX/Metal; fresh-process trace must show actual MLX body compute/eval"]
fn funded_mlx_dynamic_costs_choose_target_and_match_source() {
    check_dynamic_selection(true, Choice::Target, false);
}
#[test]
#[ignore = "requires resource-enabled real MLX/Metal; source rows must switch the same routed kernel between CPU and MLX"]
fn funded_mlx_dynamic_costs_cross_at_group_rows() {
    check_dynamic_selection(true, Choice::Crossing, true);
}
