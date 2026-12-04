use super::*;
use onnx_runtime_ep_api::{DevicePtrMut, WorkspacePreparation};
const ROWS: usize = 2;
const HIDDEN: usize = 16;
const EXPERTS: usize = 2;

fn fixture() -> (QMoEKernel, [Owned; input_workspace::COUNT]) {
    let banks: [_; 3] = std::array::from_fn(|_| quantize(EXPERTS, HIDDEN, HIDDEN, 4, 16, true));
    let inputs = std::array::from_fn(|slot| match slot {
        0 => Owned::f32(&[ROWS, HIDDEN], &pseudo_random_values(ROWS * HIDDEN, 51)),
        1 => Owned::f32(&[ROWS, EXPERTS], &[2., 1., 1., 3.]),
        2 | 5 | 8 => Owned::u8(
            &[EXPERTS, HIDDEN, HIDDEN / 2],
            &banks[(slot - 2) / 3].packed,
        ),
        3 | 6 | 9 => Owned::f32(&[EXPERTS, HIDDEN, 1], &banks[(slot - 3) / 3].scales),
        4 | 7 | 10 => Owned::f32(&[EXPERTS, HIDDEN], &[slot as f32 / 64.; EXPERTS * HIDDEN]),
        11..=13 => Owned::u8(
            &[EXPERTS, HIDDEN, 1],
            banks[slot - 11].zero_points.as_deref().unwrap(),
        ),
        14 => Owned::f32(&[ROWS, EXPERTS], &[0.25, 0.75, 0.5, 0.5]),
        _ => unreachable!(),
    });
    let shapes = inputs
        .each_ref()
        .map(|input| Some((input.dtype, input.shape.as_slice())));
    let mut attrs = attributes(4, 16, 2, true);
    attrs.retain(|(name, _)| *name != "activation_type");
    attrs.push(("activation_type", Attribute::String(b"silu".to_vec())));
    let (graph, node) = model_node("QMoE", &shapes, &[ROWS, HIDDEN], &attrs);
    (test_kernel(&graph, node), inputs)
}
fn copy(input: &Owned, padded: bool) -> Owned {
    let width = input.dtype.byte_size();
    let elements = input.shape.iter().product::<usize>();
    let mut bytes = vec![
        0x5a;
        if padded {
            (2 * elements + 1) * width
        } else {
            elements * width
        }
    ];
    for i in 0..elements {
        let target = if padded {
            (2 * i + 1) * width
        } else {
            i * width
        };
        bytes[target..target + width].copy_from_slice(&input.bytes[i * width..(i + 1) * width]);
    }
    Owned {
        bytes,
        shape: input.shape.clone(),
        strides: input
            .strides
            .iter()
            .map(|&stride| if padded { 2 * stride } else { stride })
            .collect(),
        dtype: input.dtype,
    }
}
fn views<'a>(
    inputs: &'a [Owned; input_workspace::COUNT],
    padded: impl Fn(usize) -> bool,
) -> [TensorView<'a>; input_workspace::COUNT] {
    std::array::from_fn(|slot| {
        let view = inputs[slot].view();
        if padded(slot) {
            view.with_byte_offset(inputs[slot].dtype.byte_size())
        } else {
            view
        }
    })
}
fn metadata<'a>(views: &[TensorView<'a>]) -> Vec<TensorMetadata<'a>> {
    views
        .iter()
        .map(|view| TensorMetadata::new(view.dtype, view.shape, !view.is_absent()))
        .collect()
}
fn refine(
    kernel: &QMoEKernel,
    inputs: &[TensorView],
    output: &mut Owned,
    cached: Option<WorkspacePreparation>,
) -> WorkspaceRequirement {
    kernel
        .workspace_requirement_for_execution(
            inputs,
            &[output.view_mut()],
            &metadata(inputs),
            &[],
            cached,
        )
        .unwrap()
        .require_ready()
        .unwrap()
}
fn run(
    kernel: &QMoEKernel,
    inputs: &[TensorView],
    output: &mut Owned,
    requirement: WorkspaceRequirement,
) {
    let bytes = requirement.capacity.minimum() as usize;
    let marker = u128::from_ne_bytes([0xa5; 16]);
    let mut storage = vec![marker; bytes.div_ceil(16) + 1];
    let workspace = WorkspaceView::new(DevicePtrMut(storage.as_mut_ptr().cast()), bytes);
    kernel
        .execute_in_context(
            inputs,
            &mut [output.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
        )
        .unwrap();
    // SAFETY: synchronous execution has returned; the complete backing is
    // still live and can be inspected as bytes, including alignment padding.
    let tail = unsafe {
        std::slice::from_raw_parts(
            storage.as_ptr().cast::<u8>().add(bytes),
            storage.len() * 16 - bytes,
        )
    };
    assert!(tail.iter().all(|&byte| byte == 0xa5));
}

#[test]
fn every_strided_payload_is_charged_and_cached_metadata_still_refines_current_layouts() {
    in_single_pool(|| {
        let (kernel, originals) = fixture();
        let dense = views(&originals, |_| false);
        let preparation = kernel
            .workspace_requirement(&metadata(&dense), &[])
            .unwrap();
        assert!(matches!(preparation, WorkspacePreparation::Deferred));
        let mut output = Owned::zeros_f32(&[ROWS, HIDDEN]);
        let baseline = refine(&kernel, &dense, &mut output, Some(preparation));
        run(&kernel, &dense, &mut output, baseline);
        let expected = output.to_f32();
        for selected in 0..=input_workspace::COUNT {
            let padded = |slot| selected == input_workspace::COUNT || slot == selected;
            let inputs = std::array::from_fn(|slot| copy(&originals[slot], padded(slot)));
            let actual = views(&inputs, padded);
            // Ready is deliberately stale: the live hook must reclassify strides.
            let requirement = refine(
                &kernel,
                &actual,
                &mut output,
                Some(WorkspacePreparation::Ready(baseline)),
            );
            let layouts = InputSnapshots::new(&actual)
                .unwrap()
                .layouts(false)
                .unwrap();
            assert_eq!(
                requirement.capacity.minimum(),
                baseline.capacity.minimum()
                    + layouts
                        .iter()
                        .map(|layout| layout.size() as u64)
                        .sum::<u64>()
            );
            assert!(requirement.capacity.minimum() > baseline.capacity.minimum());
            let mut fake = actual;
            for view in &mut fake {
                view.data = DevicePtr(0x1000usize as *const std::ffi::c_void);
            }
            let mut backing = vec![0u128; (requirement.capacity.minimum() as usize).div_ceil(16)];
            let before = output.bytes.clone();
            let workspace = WorkspaceView::new(
                DevicePtrMut(backing.as_mut_ptr().cast()),
                requirement.capacity.minimum() as usize - 1,
            );
            // Fake aligned storage must never be read before full capacity binding.
            let failure = kernel
                .execute_in_context(
                    &fake,
                    &mut [output.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                        Some(workspace),
                        None,
                    ),
                )
                .unwrap_err()
                .to_string();
            assert!(failure.contains("workspace"), "{failure}");
            assert_eq!(output.bytes, before);
            let requirement = refine(&kernel, &actual, &mut output, Some(preparation));
            run(&kernel, &actual, &mut output, requirement);
            assert_close(&output.to_f32(), &expected);
            let restored = refine(
                &kernel,
                &dense,
                &mut output,
                Some(WorkspacePreparation::Ready(requirement)),
            );
            assert_eq!(
                restored, baseline,
                "contiguous bindings retain no stale copy lanes"
            );
        }
    });
}

#[test]
fn staged_result_allows_exact_and_shifted_aliases_of_every_source() {
    in_single_pool(|| {
        let (kernel, originals) = fixture();
        let mut expected = Owned::zeros_f32(&[ROWS, HIDDEN]);
        let dense = views(&originals, |_| false);
        let requirement = refine(&kernel, &dense, &mut expected, None);
        run(&kernel, &dense, &mut expected, requirement);
        let expected = expected.to_f32();
        for selected in 0..input_workspace::COUNT {
            for padded in [false, true] {
                for offset in [0, 4] {
                    let mut inputs = std::array::from_fn(|slot| {
                        copy(&originals[slot], padded && slot == selected)
                    });
                    let size = ROWS * HIDDEN * 4;
                    let len = inputs[selected].bytes.len().max(offset + size + 4);
                    inputs[selected].bytes.resize(len, 0x5a);
                    let before = inputs[selected].bytes.clone();
                    let pointer = inputs[selected].bytes.as_mut_ptr();
                    let actual = views(&inputs, |slot| padded && slot == selected);
                    let output_shape = [ROWS, HIDDEN];
                    let output_strides = [HIDDEN as i64, 1];
                    // SAFETY: backing was extended before the borrowed input views
                    // were constructed and stays live until synchronous execution ends.
                    let target = TensorMut::new(
                        DevicePtrMut(unsafe { pointer.add(offset) }.cast()),
                        DataType::Float32,
                        &output_shape,
                        &output_strides,
                        DeviceId::cpu(),
                    );
                    let req = kernel
                        .workspace_requirement_for_execution(
                            &actual,
                            &[target],
                            &metadata(&actual),
                            &[],
                            None,
                        )
                        .unwrap()
                        .require_ready()
                        .unwrap();
                    let mut workspace = vec![0u128; (req.capacity.minimum() as usize).div_ceil(16)];
                    let target = TensorMut::new(
                        DevicePtrMut(unsafe { pointer.add(offset) }.cast()),
                        DataType::Float32,
                        &output_shape,
                        &output_strides,
                        DeviceId::cpu(),
                    );
                    kernel
                        .execute_in_context(
                            &actual,
                            &mut [target],
                            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                                Some(WorkspaceView::new(
                                    DevicePtrMut(workspace.as_mut_ptr().cast()),
                                    req.capacity.minimum() as usize,
                                )),
                                None,
                            ),
                        )
                        .unwrap();
                    let got = inputs[selected].bytes[offset..offset + size]
                        .chunks_exact(4)
                        .map(|value| f32::from_ne_bytes(value.try_into().unwrap()))
                        .collect::<Vec<_>>();
                    assert_close(&got, &expected);
                    assert_eq!(&inputs[selected].bytes[..offset], &before[..offset]);
                    assert_eq!(
                        &inputs[selected].bytes[offset + size..],
                        &before[offset + size..]
                    );
                }
            }
        }
    });
}

#[test]
fn all_snapshots_share_one_reused_owner_and_warm_loans_call_no_issuer() {
    in_single_pool(|| {
        use crate::kernels::testutil::RecordingGovernor;
        use onnx_runtime_memory_governor::{HostWorkspacePool, ProcessMemoryManager};
        let (kernel, originals) = fixture();
        let mut inputs = originals.each_ref().map(|input| copy(input, true));
        let actual = views(&inputs, |_| true);
        let mut output = Owned::zeros_f32(&[ROWS, HIDDEN]);
        let cached = kernel
            .workspace_requirement(&metadata(&actual), &[])
            .unwrap();
        let req = refine(&kernel, &actual, &mut output, Some(cached));
        let books = RecordingGovernor::new_host(req.capacity.minimum());
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, Arc::new(books.clone())).unwrap();
        let cpu = CpuExecutionProvider::with_resources(
            crate::CpuMemoryResources::default()
                .with_workspace_pool(pool)
                .unwrap(),
        )
        .unwrap();
        let mut owner = None;
        let mut warm_counts = None;
        let queries = WORKSPACE_METADATA_QUERIES.with(std::cell::Cell::get);
        let addresses = inputs.each_ref().map(|input| input.bytes.as_ptr());
        let mut first_output = None;
        for iteration in 0..32 {
            let phase = iteration % 3;
            for (index, value) in originals[0].bytes.chunks_exact(4).enumerate() {
                let value =
                    f32::from_ne_bytes(value.try_into().unwrap()) * (1. + phase as f32 / 8.);
                let offset = (2 * index + 1) * 4;
                inputs[0].bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
            }
            inputs[2].bytes[1] = originals[2].bytes[0] ^ (phase as u8 * 0x11);
            assert_eq!(
                inputs.each_ref().map(|input| input.bytes.as_ptr()),
                addresses
            );
            let actual = views(&inputs, |_| true);
            let current = refine(&kernel, &actual, &mut output, Some(cached));
            assert_eq!(current, req);
            let mut backing = cpu
                .allocate_workspace(req.capacity, req.alignment, req.role())
                .unwrap();
            let pointer = backing.as_ptr() as usize;
            if let Some(previous) = owner {
                assert_eq!(pointer, previous);
            } else {
                owner = Some(pointer);
            }
            kernel
                .execute_in_context(
                    &actual,
                    &mut [output.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                        Some(WorkspaceView::new(
                            DevicePtrMut(backing.as_mut_ptr()),
                            backing.len(),
                        )),
                        None,
                    ),
                )
                .unwrap();
            let values = output.to_f32();
            if let Some(first) = &first_output {
                if phase == 0 {
                    assert_eq!(&values, first);
                } else {
                    assert_ne!(
                        &values, first,
                        "same-address input and packed-weight mutations must be observed"
                    );
                }
            } else {
                first_output = Some(values);
            }
            cpu.deallocate_workspace(backing).unwrap();
            let counts = (books.claims(), books.releases());
            if let Some(previous) = warm_counts {
                assert_eq!(
                    counts, previous,
                    "warm borrow and return must not call the issuer"
                );
            } else {
                warm_counts = Some(counts);
            }
        }
        assert_eq!(
            books.claims(),
            1,
            "all fifteen snapshots belong to one operation owner"
        );
        assert_eq!(
            WORKSPACE_METADATA_QUERIES.with(std::cell::Cell::get),
            queries,
            "cached Deferred metadata must not repeat prefix planning"
        );
    });
}

#[test]
fn empty_rows_preserve_output_descriptor_validation() {
    let (kernel, mut originals) = fixture();
    originals[0] = Owned::f32(&[0, HIDDEN], &[]);
    originals[1] = Owned::f32(&[0, EXPERTS], &[]);
    originals[14] = Owned::f32(&[0, EXPERTS], &[]);
    let actual = views(&originals, |_| false);
    let mut output = Owned::zeros_f32(&[0, HIDDEN]);
    let req = refine(&kernel, &actual, &mut output, None);
    assert_eq!(req.capacity.minimum(), 0);
    let mut invalid = output.view_mut();
    invalid.strides = &[1];
    let failure = kernel
        .execute_in_context(
            &actual,
            &mut [invalid],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap_err()
        .to_string();
    assert!(failure.contains("stride"), "{failure}");
}

#[test]
fn empty_route_first_invocation_preserves_metrics_without_expert_admission() {
    let _guard = hold_metrics_test_lock();
    reset_offload_test_state(0);
    let result = run_mmap_qmoe(true, false, &[], &[]);
    assert!(result.catalogs_pageable);
    assert!(result.output.is_empty());
    let stats = crate::weight_offload_stats();
    assert_eq!(stats.layer_executions, 1);
    assert_eq!(stats.active_experts, 0);
    assert_eq!(stats.routed_tokens, 0);
    assert_eq!(stats.host_cache_misses, 0);
    assert_eq!(stats.peak_dequantized_experts, 0);
}
