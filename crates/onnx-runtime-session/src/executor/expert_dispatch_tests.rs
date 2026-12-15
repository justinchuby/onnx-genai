use super::*;

// Compare the exported body with the source graph's unweighted projection,
// before any routing, threshold masking or final reduction is reconstructed.
// The GPU variant also executes the actual factory-built mixed kernel and native Executor.
pub(super) fn check_affine_expert_source(use_mlx: bool, funded: bool) {
    let _test_context = (!use_mlx).then(isolated_test_body_context);
    use onnx_runtime_ep_api::routed_experts::{ExpertRoutes, RouteDecision};
    use onnx_runtime_ir::routed_moe::expert_body::SelectedExpertBody;

    use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
    use onnx_runtime_ort_testkit::routed_moe::{fixture_banks, unfused_reference};
    use std::{mem::MaybeUninit, num::NonZeroUsize};
    let fixture = fixture_banks(3, 48, 48, [None, None]);
    let down = fixture
        .graph
        .topological_order()
        .unwrap()
        .into_iter()
        .rfind(|&id| fixture.graph.node(id).op_type == "GroupedMatMul")
        .unwrap();
    let down = fixture.graph.node(down).outputs()[0].unwrap();
    let first = fixture
        .graph
        .topological_order()
        .unwrap()
        .into_iter()
        .find(|&id| fixture.graph.node(id).op_type == "GroupedMatMul")
        .unwrap();
    let first = fixture.graph.node(first).outputs()[0].unwrap();
    let mut original = unfused_reference(&fixture.graph, fixture.banks);
    let selected_output = original.outputs().len();
    original.add_output(fixture.selected);
    let down_output = original.outputs().len();
    original.add_output(down);
    let first_output = original.outputs().len();
    original.add_output(first);
    let routing = fixture
        .graph
        .nodes()
        .values()
        .find(|node| node.op_type == "Softmax")
        .unwrap()
        .outputs()[0]
        .unwrap();
    let active = fixture
        .graph
        .nodes()
        .values()
        .find(|node| node.op_type == "Greater")
        .unwrap()
        .outputs()[0]
        .unwrap();
    let routing_output = original.outputs().len();
    original.add_output(routing);
    let active_output = original.outputs().len();
    original.add_output(active);
    let mut reference = crate::InferenceSession::from_graph(original).unwrap();
    let mut fused = fixture.graph;
    onnx_runtime_optimizer::quantized_grouped::QuantizedGroupedFusion
        .run(&mut fused, &PassContext::new())
        .unwrap();
    onnx_runtime_optimizer::routed_moe::RoutedMoeFusion
        .run(&mut fused, &PassContext::new())
        .unwrap();
    let nodes: Vec<_> = fused
        .nodes()
        .values()
        .filter(|node| node.op_type == onnx_runtime_ir::routed_moe::OP)
        .collect();
    assert_eq!(nodes.len(), 1, "the real standard source pattern must fuse");
    let source_node = nodes[0];
    let body = SelectedExpertBody::from_source(&fused, source_node).unwrap();
    assert_eq!(body.operands()[0].body_shape(), [96, 3, 8]);
    assert_eq!(body.operands()[2].body_shape(), [96, 2]);
    use onnx_runtime_ep_api::resources::{ExecutionResources, ResourceClass};
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        256 << 20,
        0,
    )));
    let host = if funded {
        let memory =
            onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let resources = onnx_runtime_ep_cpu::CpuMemoryResources::default()
            .with_buffer_memory(memory)
            .unwrap();
        Arc::new(
            onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources)
                .unwrap(),
        )
    } else {
        provider(Arc::new(WeightStore::new()))
    };
    let mut step_slot = None;
    let envelope = funded.then(|| {
        assert!(use_mlx);
        let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
        let factory =
            onnx_runtime_ep_api::abi::native_arena::NativeArenaFactory::load(path).unwrap();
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
                step_slot = Some(scope.slot());
            }
            scope
        })
        .collect();
        Arc::new(ExecutionResources::new(domain, scopes).unwrap())
    });
    let plugin = use_mlx.then(|| {
        let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
            .expect("set NXRT_MLX_PLUGIN_PATH to the real MLX plugin library");
        Arc::new(
            crate::PluginExecutionProvider::new(
                crate::plugin_interop::NativePluginSpec::host(
                    path.into(),
                    None,
                    "mlx_affine",
                    "mlx",
                    Default::default(),
                    crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
                )
                .unwrap(),
                host.clone(),
            )
            .unwrap(),
        )
    });
    let target: &dyn ExecutionProvider = plugin
        .as_ref()
        .map_or(host.as_ref() as &dyn ExecutionProvider, |ep| {
            ep.as_ref() as &dyn ExecutionProvider
        });
    let graph = body.graph();
    let ids = graph.topological_order().unwrap();
    let kernel = target
        .get_tensor_body_kernel(TensorBodyRequest {
            initializer_resolver: None,
            execution_resources: envelope.as_ref(),
            output_storage: if use_mlx {
                onnx_runtime_ep_api::TensorBodyOutputStorage::CallerProvided
            } else {
                onnx_runtime_ep_api::TensorBodyOutputStorage::KernelOwned
            },
            scope: GraphKernelScope::Unscoped,
            graph,
            nodes: &ids,
            inputs: graph.inputs(),
            outputs: graph.outputs(),
        })
        .unwrap();
    let observed = Arc::new(ExpertBodyObservation::default());
    let expected_step = envelope.as_ref().map(|resources| {
        let slot = step_slot.unwrap();
        let scope = resources.require(slot).unwrap();
        *observed.expected_scope.lock().unwrap() = Some((slot, scope.identity()));
        scope.identity()
    });
    let mut mixed = {
        let inner: Arc<dyn ExecutionProvider> = match &plugin {
            Some(plugin) => plugin.clone(),
            None => host.clone(),
        };
        let target = Arc::new(ObservedExpertProvider {
            inner,
            observation: observed.clone(),
            zero_body: !use_mlx,
        });
        let configured = host
            .fork_with_expert_body_provider(
                target,
                vec![1],
                onnx_runtime_ep_api::ExpertPlacementPolicy::StaticEligible,
            )
            .unwrap();
        assert!(
            configured
                .fork_for_native_execution()
                .unwrap()
                .claim_graph(&fused)
                .unwrap()
                .contains(&source_node.id()),
            "native leaf forks must retain explicit expert placement"
        );
        let kernel = compile(&fused, source_node.id(), &configured);
        assert!(
            kernel.routed_program().is_some(),
            "factory must finish an actual routed kernel"
        );
        let build_session = |graph, provider: Arc<dyn ExecutionProvider>| {
            let mut builder = crate::InferenceSession::builder()
                .model_graph(graph, Arc::new(WeightStore::new()))
                .execution_provider(provider);
            if let Some(resources) = &envelope {
                builder = builder.execution_resources(resources.clone());
            }
            builder.build().unwrap()
        };
        let executor = build_session(fused.clone(), configured.clone());
        let mut nested_graph = Graph::new();
        nested_graph.set_opset_imports(fused.opset_imports().clone());
        let condition =
            nested_graph.create_named_value("condition", DataType::Bool, static_shape([]));
        nested_graph.add_input(condition);
        for &id in fused.inputs() {
            let value = fused.value(id);
            let input = nested_graph.create_named_value(
                value.name.as_ref().unwrap(),
                value.dtype(),
                value.shape().to_vec(),
            );
            nested_graph.add_input(input);
        }
        let result = fused.value(fused.outputs()[0]);
        let output = nested_graph.create_named_value(
            "nested_output",
            result.dtype(),
            result.shape().to_vec(),
        );
        nested_graph.add_output(output);
        let owner = nested_graph.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(condition)],
            vec![output],
        ));
        let mut branch = fused.clone();
        branch.set_inputs(vec![]);
        nested_graph.set_subgraph(owner, "then_branch", branch.clone());
        nested_graph.set_subgraph(owner, "else_branch", branch);
        let nested = build_session(nested_graph, configured);
        Some((kernel, executor, nested))
    };
    let mut observed_rows = std::collections::BTreeSet::new();
    let mut saturation = [false; 3];
    let mut observed_active = std::collections::BTreeSet::new();
    for iteration in 0..5 {
        if !use_mlx {
            EXPERT_BODY_TEST_CONTEXT.store(
                if iteration == 1 { 4 } else { 1 },
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        let inputs: Vec<_> = fused
            .inputs()
            .iter()
            .map(|&id| {
                let value = fused.value(id);
                let name = value.name.clone().unwrap();
                let shape = onnx_runtime_ir::as_static_shape(value.shape()).unwrap();
                let n = shape.iter().product::<usize>();
                let tensor = if value.dtype() == DataType::Float32 {
                    let values: Vec<_> = (0..n)
                        .map(|i| {
                            if name == "router" {
                                // Different active expert memberships and group row counts.
                                let patterns = [
                                    [4., 3., -2., 4., -2., 3., -2., 4., 3.],
                                    [4., 3., -2., 4., 3., -2., 4., 3., -2.],
                                    [-2., 4., 3., -2., 4., 3., 4., -2., 3.],
                                    [100., 0., -100., f32::NAN, 0., -100., -100., 100., 0.],
                                    [f32::NAN; 9],
                                ];
                                patterns[iteration][i]
                            } else if name.starts_with('s') {
                                0.01 * (1 + (i + iteration) % 5) as f32
                            } else {
                                ((i % 11) as f32 - 5.)
                                    * 0.03125
                                    * if iteration == 1 { 64. } else { 1. }
                            }
                        })
                        .collect();
                    Tensor::from_f32(&shape, &values).unwrap()
                } else {
                    let bytes: Vec<_> = (0..n)
                        .map(|i| {
                            if !use_mlx && name == "w2" && i / (n / shape[0]) == 1 {
                                // CI's foreign protocol stub is exact for this
                                // deliberately zero down-projection expert.
                                // Native experts remain nonzero, with the full
                                // original standard graph as the final-Y oracle.
                                let blocks = fused.value(source_node.inputs()[6].unwrap()).shape()
                                    [2]
                                .as_static()
                                .unwrap();
                                let block = (i % shape[2]) / (shape[2] / blocks);
                                let zero = [
                                    6 + iteration as u8,
                                    8 - iteration as u8,
                                    7 + iteration as u8,
                                ][block];
                                (zero << 4) | zero
                            } else if name.starts_with('z') {
                                // Three real blocks: high nibble of byte 1 is padding.
                                // Poison it differently on every invocation.
                                if i % 2 == 1 {
                                    ((15 - iteration as u8) << 4) | (7 + iteration as u8)
                                } else {
                                    ((8 - iteration as u8) << 4) | (6 + iteration as u8)
                                }
                            } else {
                                let low = (i + iteration * 3) as u8 % 16;
                                let high = (i * 7 + iteration) as u8 % 16;
                                (high << 4) | low
                            }
                        })
                        .collect();
                    Tensor::from_raw(value.dtype(), shape, &bytes).unwrap()
                };
                (name, tensor)
            })
            .collect();
        let borrowed: Vec<_> = inputs
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect();
        let expected = reference.run(&borrowed).unwrap();
        let selections = expected[selected_output].to_vec_i64();
        let expected_down = expected[down_output].to_vec_f32();
        let probabilities = expected[routing_output].to_vec_f32();
        let included: Vec<_> = expected[active_output]
            .as_bytes()
            .iter()
            .map(|&byte| {
                assert!(byte <= 1, "source activity must be ONNX BOOL");
                byte == 1
            })
            .collect();
        let decisions: Vec<_> = selections
            .iter()
            .zip(&probabilities)
            .map(|(&id, &weight)| {
                let expert = usize::try_from(id).unwrap();
                assert!(expert < body.experts());
                RouteDecision { expert, weight }
            })
            .collect();
        let mut order = [MaybeUninit::uninit(); 6];
        let mut counts = [0; 3];
        let mut starts = [0; 4];
        let mut active_experts = [0; 3];
        let routes = ExpertRoutes::group_masked(
            &decisions,
            &included,
            &mut order,
            &mut counts,
            &mut starts,
            &mut active_experts,
            NonZeroUsize::new(2).unwrap(),
        )
        .unwrap();
        observed_active.insert(routes.route_count());
        let mut contributions = vec![0f32; 6 * 48];
        for pair in expected[first_output].to_vec_f32().chunks_exact(2) {
            saturation[0] |= pair[0] > 0.75;
            saturation[1] |= pair[1] > 0.75;
            saturation[2] |= pair[1] < -0.75;
        }
        let source = |id| {
            let name = fused.value(id).name.as_ref().unwrap();
            &inputs.iter().find(|(key, _)| key == name).unwrap().1
        };
        let x = source(source_node.inputs()[0].unwrap()).to_vec_f32();
        let tile_rows = [2, 3, 1, 2, 3][iteration];
        for start in (0..3).step_by(tile_rows) {
            for group in routes.groups() {
                let Some(group) = group.for_rows(start..(start + tile_rows).min(3)).unwrap() else {
                    continue;
                };
                let expert = group.expert();
                let slots: Vec<_> = group.iter().map(|task| task.slot).collect();
                assert!(slots.iter().all(|&slot| included[slot]));
                observed_rows.insert(slots.len());
                let gathered: Vec<_> = slots
                    .iter()
                    .flat_map(|&slot| {
                        let row = slot / 2;
                        x[row * 48..(row + 1) * 48].iter().copied()
                    })
                    .collect();
                let mut tensors = vec![Tensor::from_f32(&[slots.len(), 48], &gathered).unwrap()];
                for operand in body.operands() {
                    let bank = source(source_node.inputs()[operand.source().get()].unwrap());
                    let bytes = operand.expert_bytes();
                    tensors.push(
                        Tensor::from_raw(
                            operand.dtype(),
                            operand.body_shape().to_vec(),
                            &bank.as_bytes()[expert * bytes..(expert + 1) * bytes],
                        )
                        .unwrap(),
                    );
                }
                let strides: Vec<Vec<i64>> = tensors
                    .iter()
                    .map(|tensor| {
                        let mut strides = vec![1; tensor.shape.len()];
                        for axis in (0..strides.len().saturating_sub(1)).rev() {
                            strides[axis] = strides[axis + 1] * tensor.shape[axis + 1] as i64;
                        }
                        strides
                    })
                    .collect();
                let views: Vec<_> = tensors
                    .iter()
                    .zip(&strides)
                    .map(|(t, s)| view(t, s))
                    .collect();
                let actual = if use_mlx {
                    let mut output = vec![f32::NAN; slots.len() * 48];
                    let shape = [slots.len(), 48];
                    let target = TensorMut::new(
                        onnx_runtime_ep_api::DevicePtrMut(output.as_mut_ptr().cast()),
                        DataType::Float32,
                        &shape,
                        &[48, 1],
                        onnx_runtime_ir::DeviceId::cpu(),
                    );
                    let mut targets = [target];
                    if funded && iteration == 0 {
                        output.fill(42.);
                        let missing = onnx_runtime_ep_api::resources::ExecutionResources::new(
                            host.resource_domain().unwrap().clone(),
                            vec![],
                        )
                        .unwrap();
                        let error = kernel
                            .execute_in_context(
                                &views,
                                &mut targets,
                                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                    None,
                                    Some(&missing),
                                ),
                            )
                            .unwrap_err()
                            .to_string();
                        assert!(error.contains("no prepared scope"), "{error}");
                        assert!(
                            output.iter().all(|&value| value == 42.),
                            "missing Step scope must fail before publishing GPU output"
                        );
                    }
                    kernel
                        .execute_in_context(
                            &views,
                            &mut targets,
                            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                None,
                                envelope.as_deref(),
                            ),
                        )
                        .unwrap();
                    output
                } else {
                    floats(
                        &kernel
                            .execute_kernel_sized(
                                &views,
                                &[true],
                                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                    None,
                                    envelope.as_deref(),
                                ),
                            )
                            .unwrap(),
                    )
                };
                if !use_mlx && expert == 1 {
                    assert!(
                        slots
                            .iter()
                            .all(|&slot| expected_down[slot * 48..(slot + 1) * 48]
                                .iter()
                                .all(|&value| value == 0.)),
                        "original source must prove CI foreign expert's zero projection; canonical math still uses the normal tolerance"
                    );
                } else {
                    assert!(
                        actual.iter().any(|x| x.abs() > 1e-4),
                        "nonvacuous native/real GPU expert output"
                    );
                }
                for (local, &slot) in slots.iter().enumerate() {
                    for col in 0..48 {
                        let got = actual[local * 48 + col];
                        let expected = expected_down[slot * 48 + col];
                        contributions[slot * 48 + col] = got * decisions[slot].weight;
                        assert!(
                            got.is_finite()
                                && (got - expected).abs() <= 2e-5 * expected.abs().max(1.),
                            "mlx={use_mlx} iteration={iteration} expert={expert} slot={slot} col={col}: {got} != {expected}"
                        );
                    }
                }
            }
        }
        if let Some((kernel, executor, nested)) = &mut mixed {
            let tensors: Vec<_> = source_node
                .inputs()
                .iter()
                .map(|id| source(id.unwrap()))
                .collect();
            let strides: Vec<Vec<i64>> = tensors
                .iter()
                .map(|tensor| {
                    let mut result = vec![1; tensor.shape.len()];
                    for axis in (0..result.len().saturating_sub(1)).rev() {
                        result[axis] = result[axis + 1] * tensor.shape[axis + 1] as i64;
                    }
                    result
                })
                .collect();
            let views: Vec<_> = tensors
                .iter()
                .zip(&strides)
                .map(|(tensor, strides)| view(tensor, strides))
                .collect();
            let mut actual = vec![42f32; 3 * 48];
            let output_shape = [1, 3, 48];
            let mut destination = TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(actual.as_mut_ptr().cast()),
                DataType::Float32,
                &output_shape,
                &[144, 48, 1],
                onnx_runtime_ir::DeviceId::cpu(),
            );
            let metadata: Vec<_> = views
                .iter()
                .map(|v| onnx_runtime_ep_api::TensorMetadata::new(v.dtype, v.shape, true))
                .collect();
            let output_metadata = [onnx_runtime_ep_api::OutputMetadata::from_view(&destination)];
            let preparation = kernel
                .workspace_requirement(&metadata, &output_metadata)
                .unwrap();
            assert_eq!(
                preparation,
                onnx_runtime_ep_api::WorkspacePreparation::Deferred
            );
            let requirement = kernel
                .workspace_requirement_for_execution(
                    &views,
                    std::slice::from_ref(&destination),
                    &metadata,
                    &output_metadata,
                    Some(preparation),
                )
                .unwrap()
                .require_ready()
                .unwrap();
            let capacity = if iteration % 2 == 0 {
                requirement.capacity.minimum()
            } else {
                requirement.capacity.preferred()
            } as usize;
            let mut storage =
                vec![
                    0u128;
                    (requirement.capacity.preferred() as usize + requirement.alignment + 16)
                        .div_ceil(16)
                ];
            let base = storage.as_mut_ptr().cast::<u8>();
            let base = base.wrapping_add(base.align_offset(requirement.alignment.max(16)));
            let loan = WorkspaceView::new(onnx_runtime_ep_api::DevicePtrMut(base.cast()), capacity);
            let before = observed.calls.load(std::sync::atomic::Ordering::Relaxed);
            kernel
                .execute_in_context(
                    &views,
                    std::slice::from_mut(&mut destination),
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                        Some(loan),
                        envelope.as_deref(),
                    ),
                )
                .unwrap();
            let foreign_rows = routes
                .groups()
                .find(|group| group.expert() == 1)
                .map_or(0, |group| group.len());
            let calls = observed.calls.load(std::sync::atomic::Ordering::Relaxed) - before;
            assert_eq!(
                calls,
                if iteration % 2 == 0 {
                    foreign_rows
                } else {
                    usize::from(foreign_rows != 0)
                },
                "minimum loan tiles one row; preferred loan batches all source rows"
            );
            let expected_y = expected[0].to_vec_f32();
            let check_y = |got: &[f32]| {
                for (col, (&got, &expected)) in got.iter().zip(&expected_y).enumerate() {
                    assert!(
                        got.is_finite() && (got - expected).abs() <= 2e-5 * expected.abs().max(1.),
                        "production mixed iteration={iteration}, col={col}: {got} != {expected}"
                    );
                }
            };
            check_y(&actual);
            if !use_mlx && iteration == 0 {
                // Synthetic tags test forwarding only. They are not source
                // ownership/funding proof and must not authorize native import.
                let mut tagged = views.clone();
                let mut tags = Vec::new();
                for (index, operand) in body.operands().iter().enumerate() {
                    let source = &mut tagged[operand.source().get()];
                    let tag = onnx_runtime_ep_api::TensorBacking::ExternalMmap(
                        onnx_runtime_ep_api::ExternalMmapRegion {
                            mapping_id: 1000 + index,
                            offset: 4096 * (index + 1),
                            len: source.byte_size(),
                        },
                    );
                    source.backing = tag;
                    tags.push(tag);
                }
                *observed.expected_backings.lock().unwrap() = Some(tags);
                kernel
                    .execute_in_context(
                        &tagged,
                        std::slice::from_mut(&mut destination),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(loan),
                            envelope.as_deref(),
                        ),
                    )
                    .unwrap();
                *observed.expected_backings.lock().unwrap() = None;
                assert!(
                    observed
                        .provenance_calls
                        .load(std::sync::atomic::Ordering::Relaxed)
                        > 0
                );
                check_y(&actual);
            }
            let before = observed.calls.load(std::sync::atomic::Ordering::Relaxed);
            let published = executor.run(&borrowed).unwrap();
            check_y(&published[0].to_vec_f32());
            assert_eq!(
                observed.calls.load(std::sync::atomic::Ordering::Relaxed) > before,
                foreign_rows != 0,
                "native Executor must actually invoke the target body only for active placed experts"
            );
            let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
            let mut nested_inputs = borrowed.clone();
            nested_inputs.push(("condition", &condition));
            let before = observed.calls.load(std::sync::atomic::Ordering::Relaxed);
            let nested_y = nested.run(&nested_inputs).unwrap();
            check_y(&nested_y[0].to_vec_f32());
            assert_eq!(
                observed.calls.load(std::sync::atomic::Ordering::Relaxed) > before,
                foreign_rows != 0,
                "nested control flow must execute the configured target, not silently lose placement at a leaf fork"
            );
            if iteration == 0 {
                // A short or misaligned loan must fail before even validating
                // NaN scale values, without touching destination or target.
                let bad_scales = Tensor::from_f32(
                    &tensors[3].shape,
                    &vec![f32::NAN; tensors[3].as_bytes().len() / 4],
                )
                .unwrap();
                let mut bad = views.clone();
                bad[3] = view(&bad_scales, &strides[3]);
                let minimum = requirement.capacity.minimum() as usize;
                let short = WorkspaceView::new(loan.ptr(), minimum - 1);
                let misaligned = WorkspaceView::new(
                    onnx_runtime_ep_api::DevicePtrMut(
                        loan.ptr().0.cast::<u8>().wrapping_add(1).cast(),
                    ),
                    minimum,
                );
                for invalid in [short, misaligned] {
                    actual.fill(42.);
                    let before = observed.calls.load(std::sync::atomic::Ordering::Relaxed);
                    let message = kernel
                        .execute_in_context(
                            &bad,
                            std::slice::from_mut(&mut destination),
                            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                Some(invalid),
                                envelope.as_deref(),
                            ),
                        )
                        .unwrap_err()
                        .to_string();
                    assert!(message.contains("workspace"), "{message}");
                    assert_eq!(
                        observed.calls.load(std::sync::atomic::Ordering::Relaxed),
                        before
                    );
                    assert_eq!(actual, vec![42.; 3 * 48]);
                }
                actual.fill(42.);
                observed
                    .fail_after_compute
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                let message = kernel
                    .execute_in_context(
                        &views,
                        std::slice::from_mut(&mut destination),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(loan),
                            envelope.as_deref(),
                        ),
                    )
                    .unwrap_err()
                    .to_string();
                observed
                    .fail_after_compute
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                assert!(
                    message.contains("injected completed body failure"),
                    "{message}"
                );
                assert_eq!(
                    actual,
                    vec![42.; 3 * 48],
                    "failure after real GPU compute cannot publish partial Y"
                );
                kernel
                    .execute_in_context(
                        &views,
                        std::slice::from_mut(&mut destination),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(loan),
                            envelope.as_deref(),
                        ),
                    )
                    .unwrap();
                check_y(&actual);
                let mut padded = vec![0u8; tensors[2].as_bytes().len() * 2];
                for (to, &from) in padded.chunks_exact_mut(2).zip(tensors[2].as_bytes()) {
                    to[0] = from;
                }
                let padded_strides: Vec<_> = strides[2].iter().map(|stride| stride * 2).collect();
                let mut strided = views.clone();
                strided[2] = TensorView::new(
                    onnx_runtime_ep_api::DevicePtr(padded.as_ptr().cast()),
                    DataType::Uint8,
                    &tensors[2].shape,
                    &padded_strides,
                    onnx_runtime_ir::DeviceId::cpu(),
                );
                actual.fill(42.);
                let before = observed.calls.load(std::sync::atomic::Ordering::Relaxed);
                let message = kernel
                    .execute_in_context(
                        &strided,
                        std::slice::from_mut(&mut destination),
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(loan),
                            envelope.as_deref(),
                        ),
                    )
                    .unwrap_err()
                    .to_string();
                assert!(message.contains("contiguous Host"), "{message}");
                assert_eq!(
                    observed.calls.load(std::sync::atomic::Ordering::Relaxed),
                    before
                );
                assert_eq!(actual, vec![42.; 3 * 48]);
            }
        }
        let expected_y = expected[0].to_vec_f32();
        for row in 0..3 {
            for col in 0..48 {
                let mut actual = 0f32;
                for selection in 0..2 {
                    actual += contributions[(row * 2 + selection) * 48 + col];
                }
                let expected = expected_y[row * 48 + col];
                assert!(
                    actual.is_finite()
                        && (actual - expected).abs() <= 2e-5 * expected.abs().max(1.),
                    "mlx={use_mlx} iteration={iteration} folded row={row} col={col}: {actual} != {expected}"
                );
            }
        }
    }
    if mixed.is_some() {
        assert_eq!(
            observed
                .preparations
                .load(std::sync::atomic::Ordering::Relaxed),
            if use_mlx { 9 } else { 27 },
            "three kernels cache rows 1..3; only independent target context changes 1 -> 4 -> 1 invalidate preparation"
        );
        assert_eq!(
            observed.compiles.load(std::sync::atomic::Ordering::Relaxed),
            3,
            "one target compile for direct, Executor and selected nested branch; never per expert or route update"
        );
    }
    assert!(
        observed_active.contains(&0)
            && observed_active.contains(&2)
            && observed_active.contains(&6),
        "must exercise all active, threshold/NaN exclusions and fully masked snapshots: {observed_active:?}"
    );
    assert_eq!(
        saturation, [true; 3],
        "source must exercise gate cap and both up clipping bounds"
    );
    assert!(
        observed_rows.contains(&1) && observed_rows.contains(&2) && observed_rows.contains(&3),
        "one compiled body must handle changing group rows: {observed_rows:?}"
    );
    if let Some(identity) = expected_step {
        let ids = observed.scopes.lock().unwrap();
        assert!(!ids.is_empty(), "funded target must actually execute");
        assert!(ids.iter().all(|&id| id == identity));
        drop(ids);
        assert_eq!(
            manager.snapshot().unwrap().external_capacities.len(),
            3,
            "no per-expert native arena admission"
        );
        drop(mixed);
        drop(kernel);
        drop(plugin);
        drop(envelope);
        drop(host);
        assert!(
            manager.snapshot().unwrap().external_capacities.is_empty(),
            "dropping plans and final envelope must retire all native backing"
        );
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[derive(Default)]
struct ExpertBodyObservation {
    expected_backings: std::sync::Mutex<Option<Vec<onnx_runtime_ep_api::TensorBacking>>>,
    provenance_calls: std::sync::atomic::AtomicUsize,
    expected_scope: std::sync::Mutex<
        Option<(
            onnx_runtime_ep_api::resources::ResourceSlot,
            onnx_runtime_ep_api::resources::ResourceScopeId,
        )>,
    >,
    scopes: std::sync::Mutex<Vec<onnx_runtime_ep_api::resources::ResourceScopeId>>,
    calls: std::sync::atomic::AtomicUsize,
    rows: std::sync::Mutex<Vec<usize>>,
    compiles: std::sync::atomic::AtomicUsize,
    preparations: std::sync::atomic::AtomicUsize,
    fail_after_compute: std::sync::atomic::AtomicBool,
}
struct ObservedExpertBody {
    inner: Box<dyn Kernel>,
    observation: Arc<ExpertBodyObservation>,
}
impl Kernel for ObservedExpertBody {
    fn workspace_requirement(
        &self,
        inputs: &[onnx_runtime_ep_api::TensorMetadata<'_>],
        outputs: &[onnx_runtime_ep_api::OutputMetadata<'_>],
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspacePreparation> {
        self.observation
            .preparations
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.inner.workspace_requirement(inputs, outputs)
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[onnx_runtime_ep_api::TensorMetadata<'_>],
        output_metadata: &[onnx_runtime_ep_api::OutputMetadata<'_>],
        cached: Option<onnx_runtime_ep_api::WorkspacePreparation>,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        self.inner.workspace_requirement_for_execution(
            inputs,
            outputs,
            metadata,
            output_metadata,
            cached,
        )
    }
    fn workspace_requirement_for_bound_execution(
        &self,
        workspace: Option<WorkspaceView>,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceRequirement> {
        self.inner
            .workspace_requirement_for_bound_execution(workspace)
    }
    fn discard_host_workspace_admission(&self) {
        self.inner.discard_host_workspace_admission();
    }
    fn execute(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> onnx_runtime_ep_api::Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> onnx_runtime_ep_api::Result<()> {
        if let Some((slot, identity)) = *self.observation.expected_scope.lock().unwrap() {
            let scope = kernel_execution_context.resource_scope(slot)?;
            assert_eq!(scope.identity(), identity);
            self.observation
                .scopes
                .lock()
                .unwrap()
                .push(scope.identity());
        }
        if let Some(tags) = &*self.observation.expected_backings.lock().unwrap() {
            assert_eq!(inputs.len(), tags.len() + 1);
            for (input, &expected) in inputs[1..].iter().zip(tags) {
                assert_eq!(
                    input.backing, expected,
                    "expert views preserve the full original bank provenance; expert offset is applied only in byte_offset"
                );
            }
            self.observation
                .provenance_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let workspace = kernel_execution_context.workspace();

        assert!(
            workspace.is_some(),
            "operation must explicitly lend scratch, forbidding hidden grants"
        );
        assert_eq!(
            inputs[1].byte_offset,
            inputs[1].byte_size(),
            "global expert 1 is not local expert 0"
        );
        assert_eq!(
            inputs[2].byte_offset,
            inputs[2].byte_size(),
            "every encoded operand must bind the same global expert"
        );
        self.observation
            .rows
            .lock()
            .unwrap()
            .push(inputs[0].shape[0]);
        self.observation
            .calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.inner.execute_in_context(
            inputs,
            outputs,
            kernel_execution_context.for_workspace(workspace),
        )?;
        if self
            .observation
            .fail_after_compute
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return Err(EpError::KernelFailed(
                "injected completed body failure".into(),
            ));
        }
        Ok(())
    }
}
struct ObservedExpertProvider {
    zero_body: bool,
    inner: Arc<dyn ExecutionProvider>,
    observation: Arc<ExpertBodyObservation>,
}
impl ExecutionProvider for ObservedExpertProvider {
    fn workspace_preparation_context(&self) -> onnx_runtime_ep_api::WorkspaceContextReader {
        if self.zero_body {
            onnx_runtime_ep_api::WorkspaceContextReader::new(test_body_context)
        } else {
            self.inner.workspace_preparation_context()
        }
    }
    fn name(&self) -> &str {
        "observed expert target"
    }
    fn device_type(&self) -> onnx_runtime_ir::DeviceType {
        self.inner.device_type()
    }
    fn device_id(&self) -> onnx_runtime_ir::DeviceId {
        self.inner.device_id()
    }
    fn initialize(&mut self, _: &EpConfig) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> onnx_runtime_ep_api::Result<()> {
        Ok(())
    }
    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[onnx_runtime_ir::Shape],
        dtypes: &[DataType],
        layouts: &[onnx_runtime_ir::TensorLayout],
    ) -> onnx_runtime_ep_api::KernelMatch {
        self.inner.supports_op(node, opset, shapes, dtypes, layouts)
    }
    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        self.inner.get_kernel(node, shapes, opset)
    }
    fn get_tensor_body_kernel(
        &self,
        request: TensorBodyRequest<'_>,
    ) -> onnx_runtime_ep_api::Result<Box<dyn Kernel>> {
        assert_eq!(
            request.output_storage,
            onnx_runtime_ep_api::TensorBodyOutputStorage::CallerProvided
        );
        self.observation
            .compiles
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Box::new(ObservedExpertBody {
            inner: if self.zero_body {
                Box::new(ZeroExpertBody::default())
            } else {
                self.inner.get_tensor_body_kernel(request)?
            },
            observation: self.observation.clone(),
        }))
    }
    fn allocate(
        &self,
        size: usize,
        alignment: usize,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::DeviceBuffer> {
        self.inner.allocate(size, alignment)
    }
    fn deallocate(
        &self,
        buffer: onnx_runtime_ep_api::DeviceBuffer,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.inner.deallocate(buffer)
    }
    fn copy(
        &self,
        source: &onnx_runtime_ep_api::DeviceBuffer,
        target: &mut onnx_runtime_ep_api::DeviceBuffer,
        size: usize,
    ) -> onnx_runtime_ep_api::Result<()> {
        self.inner.copy(source, target, size)
    }
    fn copy_async(
        &self,
        source: &onnx_runtime_ep_api::DeviceBuffer,
        target: &mut onnx_runtime_ep_api::DeviceBuffer,
        size: usize,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::Fence> {
        self.inner.copy_async(source, target, size)
    }
    fn sync(&self) -> onnx_runtime_ep_api::Result<()> {
        self.inner.sync()
    }
}

// A protocol stub for the CPU CI fixture's proved-zero expert. Real GPU math
// has a separate explicit hardware test; this does not simulate MLX arithmetic.
#[derive(Default)]
struct ZeroExpertBody {
    prepared: std::cell::Cell<bool>,
    rows: std::cell::Cell<usize>,
}
// CPU protocol fixtures share a deliberately mutable preparation epoch.
// Hold this test-only lock through kernel/session teardown, including readers.
static EXPERT_BODY_TEST_CONTEXT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn isolated_test_body_context() -> std::sync::MutexGuard<'static, ()> {
    let guard = EXPERT_BODY_TEST_CONTEXT_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    EXPERT_BODY_TEST_CONTEXT.store(1, std::sync::atomic::Ordering::Relaxed);
    guard
}
static EXPERT_BODY_TEST_CONTEXT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(1);
fn test_body_context() -> onnx_runtime_ep_api::WorkspaceContextKey {
    onnx_runtime_ep_api::WorkspaceContextKey::new(
        EXPERT_BODY_TEST_CONTEXT.load(std::sync::atomic::Ordering::Relaxed) as u64,
    )
}
fn test_body_scratch(rows: usize) -> std::alloc::Layout {
    // Deliberately nonmonotone: querying only the largest batch underfunds R=2.
    let (size, align) = match rows {
        1 => (64, 64),
        2 => (512, 128),
        _ => (16, 16),
    };
    std::alloc::Layout::from_size_align(
        size * EXPERT_BODY_TEST_CONTEXT.load(std::sync::atomic::Ordering::Relaxed),
        align,
    )
    .unwrap()
}
impl Kernel for ZeroExpertBody {
    fn workspace_requirement(
        &self,
        inputs: &[onnx_runtime_ep_api::TensorMetadata<'_>],
        _: &[onnx_runtime_ep_api::OutputMetadata<'_>],
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspacePreparation> {
        let layout = test_body_scratch(inputs[0].shape[0]);
        Ok(onnx_runtime_ep_api::WorkspacePreparation::Ready(
            onnx_runtime_ep_api::WorkspaceRequirement {
                capacity: onnx_runtime_ep_api::CapacityRange::exact(layout.size() as u64),
                alignment: layout.align(),
                ..onnx_runtime_ep_api::WorkspaceRequirement::NONE
            },
        ))
    }
    fn workspace_requirement_for_execution(
        &self,
        _inputs: &[TensorView],
        _outputs: &[TensorMut],
        _metadata: &[onnx_runtime_ep_api::TensorMetadata<'_>],
        _output_metadata: &[onnx_runtime_ep_api::OutputMetadata<'_>],
        cached: Option<onnx_runtime_ep_api::WorkspacePreparation>,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        assert!(
            !self.prepared.replace(true),
            "prior prepared plan must be consumed"
        );
        self.rows.set(_inputs[0].shape[0]);
        if self.rows.get() == 2 {
            Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Bind(
                onnx_runtime_ep_api::WorkspaceRequirement {
                    capacity: onnx_runtime_ep_api::CapacityRange::exact(16),
                    alignment: 16,
                    ..onnx_runtime_ep_api::WorkspaceRequirement::NONE
                },
            ))
        } else {
            Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
                cached.unwrap().require_ready()?,
            ))
        }
    }
    fn workspace_requirement_for_bound_execution(
        &self,
        workspace: Option<WorkspaceView>,
    ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceRequirement> {
        assert!(self.prepared.get());
        assert_eq!(workspace.unwrap().bytes(), 16);
        let layout = test_body_scratch(self.rows.get());
        Ok(onnx_runtime_ep_api::WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::exact(layout.size() as u64),
            alignment: layout.align(),
            ..onnx_runtime_ep_api::WorkspaceRequirement::NONE
        })
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> onnx_runtime_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        assert!(
            self.prepared.replace(false),
            "live refinement must prepare each execution"
        );
        let layout = test_body_scratch(inputs[0].shape[0]);
        let [scratch] = onnx_runtime_ep_api::WorkspaceLayout::new([layout])?.bind(workspace)?;
        // SAFETY: checked exclusive Host scratch loan, valid extent/alignment.
        unsafe {
            std::slice::from_raw_parts_mut(scratch.ptr().0.cast::<u8>(), scratch.bytes())
                .fill(0x5a);
        }
        self.execute(inputs, outputs)
    }
    fn execute(
        &self,
        _: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> onnx_runtime_ep_api::Result<()> {
        for output in outputs {
            let count = output.validate()?;
            assert_eq!(output.dtype, DataType::Float32);
            assert!(output.device.is_host_accessible() && output.is_contiguous());
            // SAFETY: live exclusive caller-provided Host output, checked f32
            // extent/alignment under the same borrowed kernel buffer contract.
            unsafe {
                std::slice::from_raw_parts_mut(output.data_ptr_mut::<f32>(), count).fill(0.);
            }
        }
        Ok(())
    }
}

#[test]
fn routed_expert_target_is_strict_and_does_not_change_default_cpu_encoding_support() {
    let _test_context = isolated_test_body_context();

    use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
    let fixture = onnx_runtime_ort_testkit::routed_moe::fixture_banks(
        1,
        32,
        32,
        [
            Some(onnx_runtime_ir::dequantize_packed::Format::Q4_0),
            Some(onnx_runtime_ir::dequantize_packed::Format::Q8_0),
        ],
    );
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
        .find(|node| node.op_type == onnx_runtime_ir::routed_moe::OP)
        .unwrap();
    let host = provider(Arc::new(WeightStore::new()));
    let observation = Arc::new(ExpertBodyObservation::default());
    let target = Arc::new(ObservedExpertProvider {
        inner: host.clone(),
        observation: observation.clone(),
        zero_body: true,
    });
    let configured = host
        .fork_with_expert_body_provider(
            target.clone(),
            vec![1],
            onnx_runtime_ep_api::ExpertPlacementPolicy::StaticEligible,
        )
        .unwrap();
    let message = configured.claim_graph(&graph).err().unwrap().to_string();
    assert!(
        message.contains("expert program export for node") && message.contains("packed/GGUF"),
        "{message}"
    );
    assert_eq!(
        observation
            .compiles
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    let shapes: Vec<_> = node
        .inputs()
        .iter()
        .map(|id| {
            id.map(|id| onnx_runtime_ir::as_static_shape(graph.value(id).shape()).unwrap())
                .unwrap_or_default()
        })
        .collect();
    assert!(
        host.get_kernel(node, &shapes, 1)
            .unwrap()
            .routed_program()
            .is_none(),
        "without placement policy, existing native CPU support remains available"
    );
    for experts in [vec![], vec![1, 1]] {
        let message = host
            .fork_with_expert_body_provider(
                target.clone(),
                experts,
                onnx_runtime_ep_api::ExpertPlacementPolicy::StaticEligible,
            )
            .err()
            .unwrap()
            .to_string();
        assert!(
            message.contains("nonempty set of distinct global expert IDs"),
            "{message}"
        );
    }
    let message = CpuExecutionProvider::new()
        .unwrap()
        .fork_with_expert_body_provider(
            target,
            vec![1],
            onnx_runtime_ep_api::ExpertPlacementPolicy::StaticEligible,
        )
        .err()
        .unwrap()
        .to_string();
    assert!(message.contains("initialize the CPU provider"), "{message}");
}

#[test]
fn routed_expert_empty_batch_uses_no_workspace_or_body_calls() {
    let _test_context = isolated_test_body_context();

    use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
    let mut graph =
        onnx_runtime_ort_testkit::routed_moe::fixture_banks(0, 48, 48, [None, None]).graph;
    onnx_runtime_optimizer::quantized_grouped::QuantizedGroupedFusion
        .run(&mut graph, &PassContext::new())
        .unwrap();
    onnx_runtime_optimizer::routed_moe::RoutedMoeFusion
        .run(&mut graph, &PassContext::new())
        .unwrap();
    let node = graph
        .nodes()
        .values()
        .find(|node| node.op_type == onnx_runtime_ir::routed_moe::OP)
        .unwrap();
    let host = provider(Arc::new(WeightStore::new()));
    let observation = Arc::new(ExpertBodyObservation::default());
    let target = Arc::new(ObservedExpertProvider {
        inner: host.clone(),
        observation: observation.clone(),
        zero_body: true,
    });
    let configured = host
        .fork_with_expert_body_provider(
            target,
            vec![1],
            onnx_runtime_ep_api::ExpertPlacementPolicy::StaticEligible,
        )
        .unwrap();
    let kernel = compile(&graph, node.id(), &configured);
    let tensors: Vec<_> = node
        .inputs()
        .iter()
        .map(|id| {
            let value = graph.value(id.unwrap());
            let shape = onnx_runtime_ir::as_static_shape(value.shape()).unwrap();
            let count = shape.iter().product();
            if value.dtype() == DataType::Float32 {
                Tensor::from_f32(&shape, &vec![1.; count]).unwrap()
            } else {
                Tensor::from_raw(value.dtype(), shape, &vec![0x88; count]).unwrap()
            }
        })
        .collect();
    let strides: Vec<Vec<i64>> = tensors
        .iter()
        .map(|t| {
            let mut result = vec![1; t.shape.len()];
            for axis in (0..result.len().saturating_sub(1)).rev() {
                result[axis] = result[axis + 1] * t.shape[axis + 1] as i64;
            }
            result
        })
        .collect();
    let views: Vec<_> = tensors
        .iter()
        .zip(&strides)
        .map(|(t, s)| view(t, s))
        .collect();
    let shape = [1, 0, 48];
    let output = TensorMut::new(
        onnx_runtime_ep_api::DevicePtrMut(std::ptr::NonNull::<u128>::dangling().as_ptr().cast()),
        DataType::Float32,
        &shape,
        &[0, 48, 1],
        onnx_runtime_ir::DeviceId::cpu(),
    );
    let metadata: Vec<_> = views
        .iter()
        .map(|v| onnx_runtime_ep_api::TensorMetadata::new(v.dtype, v.shape, true))
        .collect();
    let requirement = kernel
        .workspace_requirement(
            &metadata,
            &[onnx_runtime_ep_api::OutputMetadata::from_view(&output)],
        )
        .unwrap()
        .require_ready()
        .unwrap();
    assert_eq!(requirement.capacity.minimum(), 0);
    kernel
        .execute_in_context(
            &views,
            &mut [output],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
    assert_eq!(
        observation.calls.load(std::sync::atomic::Ordering::Relaxed),
        0
    );
}

#[path = "expert_source_import_tests.rs"]
mod source_import_tests;

#[path = "loaded_expert_source_tests.rs"]
mod loaded_source_tests;

#[path = "expert_dispatch_tests/dynamic_selection.rs"]
mod dynamic_selection;

#[path = "expert_dispatch_tests/cache_selection.rs"]
mod cache_selection;
