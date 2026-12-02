use super::*;
use crate::kernels::testutil::{Owned, PreparedTestKernel};
use onnx_runtime_ep_api::{DevicePtrMut, TensorMetadata, WorkspaceView};
use onnx_runtime_ir::NodeId;

fn grouped() -> (Box<dyn Kernel>, Conv2dGeometry) {
    let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
    node.attributes.insert("group".into(), Attribute::Int(2));
    node.attributes
        .insert("dilations".into(), Attribute::Ints(vec![2, 1]));
    node.attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 0, 0, 1]));
    let kernel = ConvFactory
        .create(&node, &[vec![2, 4, 5, 7], vec![6, 2, 2, 3]])
        .unwrap();
    let g = kernel
        .as_any()
        .downcast_ref::<ConvKernel>()
        .unwrap()
        .geometry;
    (kernel, g)
}
#[test]
fn coarse_col_and_nn_tiers_keep_dirty_reuse_groups_and_epilogues() {
    const CHILD: &str = "NXRT_CONV_WORKSPACE_CHILD";
    const NAME: &str = concat!(
        module_path!(),
        "::coarse_col_and_nn_tiers_keep_dirty_reuse_groups_and_epilogues"
    );
    let name = NAME
        .split_once("::")
        .expect("crate-qualified module path")
        .1;
    if std::env::var_os(CHILD).is_none() {
        let mut backends = vec!["generic"];
        #[cfg(all(
            not(feature = "mlas"),
            any(target_arch = "x86", target_arch = "x86_64")
        ))]
        if crate::backend::has_simd_x86() {
            backends.push("simd");
        }
        for backend in backends.drain(..) {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env("NXRT_CPU_GEMM_BACKEND", backend)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success(),
                "{backend}: {stdout}\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                stdout.contains("test result: ok. 1 passed; 0 failed;"),
                "{stdout}"
            );
        }
        return;
    }
    crate::dispatch_ledger::enable();
    for workers in [1, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let (kernel, g) = grouped();
                let w = Owned::f32(&g.w, &vec![0.5; g.w.iter().product()]);
                let bias = Owned::f32(&[6], &[-0.5; 6]);
                let meta = [
                    TensorMetadata::new(DataType::Float32, &g.x, true),
                    TensorMetadata::new(DataType::Float32, &g.w, true),
                ];
                let req = kernel
                    .workspace_requirement(&meta, &[])
                    .unwrap()
                    .require_ready()
                    .unwrap();
                let (minimum, preferred) = (
                    req.capacity.minimum() as usize,
                    req.capacity.preferred() as usize,
                );
                assert_eq!(minimum, 2 * 2 * 3 * g.output[2] * g.output[3] * 4);
                let mut backing = vec![u128::MAX; preferred.div_ceil(16) + 1];
                let origin = backing.as_mut_ptr();
                for (round, available) in [
                    minimum - 1,
                    minimum,
                    preferred,
                    minimum + (preferred - minimum) / 2,
                    minimum,
                ]
                .into_iter()
                .enumerate()
                {
                    let x = Owned::f32(&g.x, &vec![1. + round as f32 * 0.25; g.x.iter().product()]);
                    let mut y = Owned::f32(&g.output, &vec![91.; g.output.iter().product()]);
                    backing.fill(u128::MAX);
                    crate::dispatch_ledger::reset();
                    let inputs = [x.view(), w.view(), bias.view()];
                    let offer = WorkspaceView::new(DevicePtrMut(origin.cast()), available);
                    let result = kernel.execute_in_context(
                        &inputs,
                        &mut [y.view_mut()],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(offer),
                            None,
                        ),
                    );
                    // SAFETY: read-only inspection of the complete fixture backing.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(origin.cast::<u8>(), backing.len() * 16)
                    };
                    assert_eq!(origin, backing.as_mut_ptr());
                    if available < minimum {
                        assert!(result.unwrap_err().to_string().contains("workspace"));
                        assert!(y.to_f32().iter().all(|&v| v == 91.));
                        assert!(bytes.iter().all(|&v| v == 0xff));
                        assert!(crate::dispatch_ledger::snapshot().is_empty());
                    } else {
                        result.unwrap();
                        let expected = scalar_ref_execute(
                            &x.to_f32(),
                            &w.to_f32(),
                            Some(&bias.to_f32()),
                            &g.x,
                            &g.w,
                            &g.output,
                            2,
                            &g.strides,
                            &g.dilations,
                            &g.pads,
                            false,
                        );
                        assert_eq!(y.to_f32(), expected);
                        let seen = crate::dispatch_ledger::snapshot();
                        let gemm: Vec<_> = seen
                            .iter()
                            .filter(|o| o.family == crate::dispatch_ledger::KernelFamily::MatMulF32)
                            .collect();
                        assert!(!gemm.is_empty(), "{seen:?}");
                        let native = preferred > minimum && available >= preferred;
                        let isa = if native {
                            crate::dispatch_ledger::Isa::Avx2Fma
                        } else {
                            crate::dispatch_ledger::Isa::Scalar
                        };
                        assert!(gemm.iter().all(|o| o.isa == isa), "{seen:?}");
                        if !native {
                            assert!(bytes[minimum..].iter().all(|&v| v == 0xff));
                        }
                    }
                    assert!(bytes[available..].iter().all(|&v| v == 0xff));
                }
            });
    }
    crate::dispatch_ledger::disable();
}

#[test]
fn grouped_workspace_pool_reuses_one_owner_without_warm_issuer_callbacks() {
    use crate::kernels::testutil::RecordingGovernor;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
    };
    use std::sync::Arc;
    let (kernel, g) = grouped();
    let request = kernel
        .workspace_requirement(&[], &[])
        .unwrap()
        .require_ready()
        .unwrap();
    let minimum = request.capacity.minimum();
    let books = Arc::new(RecordingGovernor::new_host(minimum));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources =
        crate::CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
    let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let x = Owned::f32(&g.x, &vec![1.; g.x.iter().product()]);
    let w = Owned::f32(&g.w, &vec![1.; g.w.iter().product()]);
    let mut y = Owned::zeros_f32(&g.output);
    let first = provider
        .allocate_workspace(request.capacity, request.alignment, request.role())
        .unwrap();
    assert_eq!(first.len() as u64, minimum);
    let identity = first.managed_owner().unwrap().identity();
    provider.deallocate_workspace(first).unwrap();
    let before = (books.claims(), books.releases());
    drop(
        books
            .reserve(Tier::Host, 0, request.role(), HolderId::new(99))
            .unwrap(),
    );
    books.probe_zero_release();
    assert_eq!(
        (books.claims(), books.releases()),
        (before.0 + 1, before.1 + 1)
    );
    let warm = (books.claims(), books.releases());
    for _ in 0..32 {
        let mut owner = provider
            .allocate_workspace(request.capacity, request.alignment, request.role())
            .unwrap();
        assert_eq!(owner.managed_owner().unwrap().identity(), identity);
        let offer = WorkspaceView::new(DevicePtrMut(owner.as_mut_ptr()), owner.len());
        kernel
            .execute_in_context(
                &[x.view(), w.view()],
                &mut [y.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(offer), None),
            )
            .unwrap();
        provider.deallocate_workspace(owner).unwrap();
    }
    assert_eq!((books.claims(), books.releases()), warm);
    let expected = scalar_ref_execute(
        &x.to_f32(),
        &w.to_f32(),
        None,
        &g.x,
        &g.w,
        &g.output,
        2,
        &g.strides,
        &g.dilations,
        &g.pads,
        false,
    );
    assert_eq!(y.to_f32(), expected);
    assert_eq!(books.used(Tier::Host), minimum);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn pointwise_output_aliases_publish_after_all_input_weight_and_bias_reads() {
    for target in 0..3 {
        let x = Owned::f32(&[1, 2, 1, 1], &[2., 3.]);
        let w = Owned::f32(&[2, 2, 1, 1], &[1., 2., 3., 4.]);
        let bias = Owned::f32(&[2], &[-1., 1.]);
        let kernel = ConvFactory
            .create(
                &Node::new(NodeId(0), OP, vec![], vec![]),
                &[vec![1, 2, 1, 1], vec![2, 2, 1, 1]],
            )
            .unwrap();
        let inputs = [x.view(), w.view(), bias.view()];
        let ptr = inputs[target].data.0.cast_mut();
        let mut out = TensorMut::new(
            DevicePtrMut(ptr),
            DataType::Float32,
            &[1, 2, 1, 1],
            &[2, 1, 1, 1],
            inputs[0].device,
        );
        kernel
            .execute_prepared(&inputs, std::slice::from_mut(&mut out))
            .unwrap();
        // SAFETY: each chosen fixture owns at least two initialized f32 slots;
        // all kernel borrows and writes completed before this read-only view.
        assert_eq!(
            unsafe { std::slice::from_raw_parts(ptr.cast::<f32>(), 2) },
            &[7., 19.]
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn terminal_depthwise_and_empty_routes_need_no_matrix_workspace() {
    let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
    node.attributes.insert("group".into(), Attribute::Int(3));
    let kernel = ConvFactory
        .create(&node, &[vec![1, 3, 5, 5], vec![3, 1, 3, 3]])
        .unwrap();
    let req = kernel
        .workspace_requirement(&[], &[])
        .unwrap()
        .require_ready()
        .unwrap();
    assert!(req.capacity.is_empty());
    let x = Owned::f32(&[1, 3, 5, 5], &[1.; 75]);
    let w = Owned::f32(&[3, 1, 3, 3], &[1.; 27]);
    let mut y = Owned::zeros_f32(&[1, 3, 3, 3]);
    kernel
        .execute(&[x.view(), w.view()], &mut [y.view_mut()])
        .unwrap();
    assert_eq!(y.to_f32(), vec![9.; 27]);
    let kernel = ConvFactory
        .create(&node, &[vec![0, 3, 5, 5], vec![3, 1, 3, 3]])
        .unwrap();
    assert!(
        kernel
            .workspace_requirement(&[], &[])
            .unwrap()
            .require_ready()
            .unwrap()
            .capacity
            .is_empty()
    );
    let x = Owned::f32(&[0, 3, 5, 5], &[]);
    let mut y = Owned::zeros_f32(&[0, 3, 3, 3]);
    kernel
        .execute(&[x.view(), w.view()], &mut [y.view_mut()])
        .unwrap();
    assert!(y.to_f32().is_empty());
}

#[test]
fn empty_output_retains_host_and_descriptor_validation_without_reading_weights() {
    let kernel = ConvFactory
        .create(
            &Node::new(NodeId(0), OP, vec![], vec![]),
            &[vec![0, 2, 5, 5], vec![3, 2, 3, 3]],
        )
        .unwrap();
    let x = Owned::f32(&[0, 2, 5, 5], &[]);
    let w = Owned::f32(&[3, 2, 3, 3], &[1.; 54]);
    let bias = Owned::f32(&[3], &[0.; 3]);
    let mut y = Owned::zeros_f32(&[0, 3, 3, 3]);
    assert!(
        kernel
            .workspace_requirement(&[], &[])
            .unwrap()
            .require_ready()
            .unwrap()
            .capacity
            .is_empty()
    );
    let mut descriptor = w.view();
    descriptor.data = onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast());
    kernel
        .execute(&[x.view(), descriptor, bias.view()], &mut [y.view_mut()])
        .expect("valid host descriptor is checked without dereferencing its unused weight payload");
    for slot in 0..3 {
        let mut inputs = [x.view(), w.view(), bias.view()];
        inputs[slot].device = onnx_runtime_ir::DeviceId::cuda(0);
        let error = kernel
            .execute(&inputs, &mut [y.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("host-accessible") && error.contains(&format!("input {slot}")),
            "{error}"
        );
    }
    let bad = TensorView::new(
        w.view().data,
        DataType::Float32,
        &[3, 2, 3, 3],
        &[1],
        x.view().device,
    );
    let error = kernel
        .execute(&[x.view(), bad], &mut [y.view_mut()])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("descriptor") && error.contains("input 1"),
        "{error}"
    );
}

#[test]
fn zero_contraction_retains_bias_and_relu_without_a_matrix_lane() {
    let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
    node.attributes
        .insert("activation".into(), Attribute::String(b"Relu".to_vec()));
    let kernel = ConvFactory
        .create(&node, &[vec![2, 0, 3, 3], vec![2, 0, 1, 1]])
        .unwrap();
    let x = Owned::f32(&[2, 0, 3, 3], &[]);
    let w = Owned::f32(&[2, 0, 1, 1], &[]);
    let bias = Owned::f32(&[2], &[-2., 3.]);
    let mut y = Owned::zeros_f32(&[2, 2, 3, 3]);
    let req = kernel
        .workspace_requirement(&[], &[])
        .unwrap()
        .require_ready()
        .unwrap();
    assert!(req.capacity.is_empty());
    kernel
        .execute(&[x.view(), w.view(), bias.view()], &mut [y.view_mut()])
        .unwrap();
    let expected: Vec<_> = (0..36)
        .map(|i| if i / 9 % 2 == 0 { 0. } else { 3. })
        .collect();
    assert_eq!(y.to_f32(), expected);
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn fallible_bnns_attempt_keeps_untouched_or_funded_complete_fallback() {
    for pads in [[0, 0, 0, 0], [1, 0, 0, 1]] {
        let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
        node.attributes.insert(
            "pads".into(),
            Attribute::Ints(pads.iter().map(|&v| v as i64).collect()),
        );
        let kernel = ConvFactory
            .create(&node, &[vec![1, 3, 5, 5], vec![2, 3, 3, 3]])
            .unwrap();
        let concrete = kernel.as_any().downcast_ref::<ConvKernel>().unwrap();
        let g = concrete.geometry;
        assert!(matches!(
            workspace::Plan::new(concrete).unwrap(),
            workspace::Plan::Gemm {
                bnns: workspace::BnnsAttempt::Eligible,
                ..
            }
        ));
        let x = Owned::f32(&g.x, &vec![1.; 75]);
        let w = Owned::f32(&g.w, &vec![0.5; 54]);
        let xdata = x.to_f32();
        let wdata = w.to_f32();
        let attempt = bnns::bnns_conv_execute(
            &xdata, &wdata, None, &g.x, &g.w, &g.output, &g.strides, &g.pads, 1, false,
        );
        assert_eq!(attempt.is_some(), pads == [0, 0, 0, 0]);
        let req = kernel
            .workspace_requirement(&[], &[])
            .unwrap()
            .require_ready()
            .unwrap();
        assert!(req.capacity.minimum() > 0);
        let mut backing = vec![u128::MAX; (req.capacity.preferred() as usize).div_ceil(16)];
        let lane = WorkspaceView::new(
            DevicePtrMut(backing.as_mut_ptr().cast()),
            backing.len() * 16,
        );
        let mut y = Owned::zeros_f32(&g.output);
        kernel
            .execute_in_context(
                &[x.view(), w.view()],
                &mut [y.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(lane), None),
            )
            .unwrap();
        let expected = scalar_ref_execute(
            &xdata,
            &wdata,
            None,
            &g.x,
            &g.w,
            &g.output,
            1,
            &g.strides,
            &g.dilations,
            &g.pads,
            false,
        );
        assert_eq!(y.to_f32(), expected);
        if attempt.is_some() {
            assert!(
                backing.iter().all(|&v| v == u128::MAX),
                "BNNS success must not initialize unused fallback scratch"
            );
        } else {
            assert!(
                backing.iter().any(|&v| v != u128::MAX),
                "declined BNNS must execute the funded im2col fallback"
            );
        }
    }
}
