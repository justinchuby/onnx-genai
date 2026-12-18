use super::*;
use crate::kernels::testutil::{Owned, PreparedTestKernel, Repacked};
use nxrt_ep_api::{DevicePtrMut, WorkspaceRequirement, packed_routed::packed_group_layout};
use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, dequantize_packed::Format};
fn kernel(format: Format, shape: [usize; 3]) -> Packed {
    let mut node = Node::new(NodeId(0), PACKED_OP, vec![], vec![]);
    node.attributes
        .insert("format".into(), Attribute::String(format.name().into()));
    node.attributes.insert(
        "shape".into(),
        Attribute::Ints(shape.map(|d| d as i64).to_vec()),
    );
    Packed {
        skip_minus_one: false,
        metadata: Metadata::from_node(&node).unwrap(),
        integer: None,
    }
}
fn fixture(format: Format) -> [Owned; 3] {
    let (width, bytes) = format.block();
    let k = 2 * width;
    [
        Owned::f32(
            &[2, k],
            &(0..2 * k)
                .map(|i| (i as f32 % 7. - 3.) * 0.125)
                .collect::<Vec<_>>(),
        ),
        Owned::u8(
            &[12 * bytes],
            &(0..12 * bytes)
                .map(|i| ((i * 17 + 93) % 117) as u8)
                .collect::<Vec<_>>(),
        ),
        Owned::i64(&[2, 2], &[2, 0, 1, 2]),
    ]
}
fn requirement(k: &Packed, x: &[TensorView], y: &TensorMut) -> WorkspaceRequirement {
    let m = x
        .iter()
        .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
        .collect::<Vec<_>>();
    k.workspace_requirement_for_execution(
        x,
        std::slice::from_ref(y),
        &m,
        &[OutputMetadata::tensor(y.dtype, y.shape)],
        None,
    )
    .unwrap()
    .require_ready()
    .unwrap()
}
fn bytes(values: usize, index_words: usize) -> usize {
    (values * 4).next_multiple_of(align_of::<usize>()) + index_words * size_of::<usize>()
}
fn bits(v: Vec<f32>) -> Vec<u32> {
    v.into_iter().map(f32::to_bits).collect()
}
// Previous flattened route/block order, retaining full X and route snapshots.
fn reference(kernel: &Packed, inputs: &[TensorView]) -> Vec<f32> {
    let mut y = Owned::zeros_f32(&[
        inputs[0].shape[0],
        inputs[2].shape[1],
        kernel.metadata.shape()[1],
    ]);
    let l = packed_group_layout(&kernel.metadata, inputs, &[y.view_mut()]).unwrap();
    let routes =
        super::super::route_indices(Op::GroupedMatMul { transposed: true }, &inputs[2], l.groups)
            .unwrap();
    let activation = crate::kernels::to_dense_f32(&inputs[0]).unwrap();
    let packed = crate::dtype::to_dense::<u8>(&inputs[1]).unwrap();
    let (width, bytes) = kernel.metadata.format().block();
    let blocks = l.k / width;
    let decode = crate::kernels::dequantize_packed::decoder(kernel.metadata.format());
    let mut values = [0f32; 256];
    let mut output = vec![0f32; l.lanes];
    for (route, row) in output.chunks_exact_mut(l.n).enumerate() {
        let expert = routes[route];
        let token = route / l.selections;
        for (column, out) in row.iter_mut().enumerate() {
            let packed_row = (expert * l.n + column) * blocks * bytes;
            let mut sum = 0f32;
            for block in 0..blocks {
                let source = packed_row + block * bytes;
                decode(&packed[source..source + bytes], &mut values[..width]);
                let activation =
                    &activation[token * l.k + block * width..token * l.k + (block + 1) * width];
                for (&a, &weight) in activation.iter().zip(&values[..width]) {
                    sum += a * weight;
                }
            }
            *out = sum;
        }
    }
    output
}
#[test]
fn every_profile_and_strided_x_routes_match_previous_accumulation_bits() {
    for &format in Format::ALL {
        let width = format.block().0;
        let k = kernel(format, [3, 2, 2 * width]);
        for int32 in [false, true] {
            let mut f = fixture(format);
            if int32 {
                f[2] = Owned::i32(&[2, 2], &[2, 0, 1, 2]);
            }
            let expected = reference(&k, &f.iter().map(Owned::view).collect::<Vec<_>>());
            for mode in 0..6 {
                let x = Repacked::new(&f[0], mode);
                let routes = Repacked::new(&f[2], mode);
                let bank = Repacked::new(&f[1], if mode == 4 { 4 } else { 0 });
                let inputs = [x.view(), bank.view(), routes.view()];
                let mut output = Owned::zeros_f32(&[2, 2, 2]);
                assert_eq!(
                    requirement(&k, &inputs, &output.view_mut())
                        .capacity
                        .minimum(),
                    bytes(
                        8 + Rows::new(PACKED_OP, "X", &inputs[0]).unwrap().scratch_len(),
                        if Rows::new(PACKED_OP, "X", &inputs[0]).unwrap().scratch_len() == 0 {
                            8
                        } else {
                            4
                        }
                    ) as u64
                );
                assert!(k.supports_strided_input(0) && k.supports_strided_input(2));
                assert!(!k.supports_strided_input(1));
                k.execute_prepared(&inputs, &mut [output.view_mut()])
                    .unwrap();
                assert_eq!(
                    bits(output.to_f32()),
                    bits(expected.clone()),
                    "{} mode={mode} int32={int32}",
                    format.name()
                );
                let req = requirement(&k, &inputs, &output.view_mut());
                let mut backing = vec![0u128; (req.capacity.preferred() as usize).div_ceil(16)];
                let lane = WorkspaceView::new(
                    DevicePtrMut(backing.as_mut_ptr().cast()),
                    backing.len() * 16,
                );
                k.execute_in_context(
                    &inputs,
                    &mut [output.view_mut()],
                    nxrt_ep_api::resources::KernelExecutionContext::new(Some(lane), None),
                )
                .unwrap();
                assert_eq!(
                    bits(output.to_f32()),
                    bits(expected.clone()),
                    "{} mode={mode} preferred",
                    format.name()
                );
            }
        }
    }
}
#[test]
fn short_or_misaligned_lane_refuses_before_value_reads_or_initialization() {
    let k = kernel(Format::Q4_0, [3, 2, 64]);
    let f = fixture(Format::Q4_0);
    for mode in [0, 2, 4] {
        let x = Repacked::new(&f[0], mode);
        let mut inputs = [x.view(), f[1].view(), f[2].view()];
        inputs[0].data = DevicePtr(4usize as *const std::ffi::c_void);
        inputs[1].data = DevicePtr(8usize as *const std::ffi::c_void);
        inputs[2].data = DevicePtr(8usize as *const std::ffi::c_void);
        let mut y = Owned::f32(&[2, 2, 2], &[123.; 8]);
        let req = requirement(&k, &inputs, &y.view_mut());
        let mut backing =
            vec![0xaaaaaaaaaaaaaaaau128; (req.capacity.minimum() as usize).div_ceil(16) + 1];
        let ptr = backing.as_mut_ptr().cast::<u8>();
        for lane in [
            None,
            Some(WorkspaceView::new(
                DevicePtrMut(ptr.cast()),
                req.capacity.minimum() as usize - 1,
            )),
            Some(WorkspaceView::new(
                DevicePtrMut(unsafe { ptr.add(1).cast() }),
                req.capacity.minimum() as usize,
            )),
        ] {
            assert!(
                k.execute_in_context(
                    &inputs,
                    &mut [y.view_mut()],
                    nxrt_ep_api::resources::KernelExecutionContext::new(lane, None)
                )
                .is_err()
            );
            assert!(backing.iter().all(|&v| v == 0xaaaaaaaaaaaaaaaau128));
            assert_eq!(y.to_f32(), [123.; 8]);
        }
    }
}

#[test]
fn y_publication_follows_all_three_aliased_sources_and_keeps_padding_untouched() {
    let k = kernel(Format::Q4_0, [3, 2, 64]);
    let f = fixture(Format::Q4_0);
    let expected = reference(&k, &f.iter().map(Owned::view).collect::<Vec<_>>());
    for source in 0..3 {
        for destination in [24usize, 32, 40, 32 + f[source].bytes.len() / 2] {
            let mut memory = vec![
                0xccccccccccccccccccccccccccccccccu128;
                (f[source].bytes.len() + 192).div_ceil(16)
            ];
            let ptr = memory.as_mut_ptr().cast::<u8>();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    f[source].bytes.as_ptr(),
                    ptr.add(32),
                    f[source].bytes.len(),
                );
            }
            let mut inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
            inputs[source].data = DevicePtr(unsafe { ptr.add(32).cast() });
            let mut out = TensorMut::new(
                DevicePtrMut(unsafe { ptr.add(destination).cast() }),
                DataType::Float32,
                &[2, 2, 2],
                &[4, 2, 1],
                DeviceId::cpu(),
            );
            k.execute_prepared(&inputs, std::slice::from_mut(&mut out))
                .unwrap();
            let actual = (0..8)
                .map(|i| unsafe { ptr.add(destination + i * 4).cast::<f32>().read_unaligned() })
                .collect();
            assert_eq!(
                bits(actual),
                bits(expected.clone()),
                "source={source},destination={destination}"
            );
        }
    }
    let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
    let mut memory = [123f32; 64];
    let mut out = TensorMut::new(
        DevicePtrMut(memory.as_mut_ptr().cast()),
        DataType::Float32,
        &[2, 2, 2],
        &[30, 10, -2],
        DeviceId::cpu(),
    )
    .with_byte_offset(8);
    k.execute_prepared(&inputs, std::slice::from_mut(&mut out))
        .unwrap();
    let offsets = [2, 0, 12, 10, 32, 30, 42, 40];
    for (i, &offset) in offsets.iter().enumerate() {
        assert_eq!(memory[offset].to_bits(), expected[i].to_bits());
    }
    for (i, &value) in memory.iter().enumerate() {
        if !offsets.contains(&i) {
            assert_eq!(value, 123.);
        }
    }
}
#[test]
fn zero_lanes_remain_read_free_without_admission_even_with_nonempty_bad_routes() {
    let k = kernel(Format::Q4_0, [3, 0, 64]);
    let x = Owned::f32(&[2, 64], &[0.; 128]);
    let bank = Owned::u8(&[0], &[]);
    let routes = Owned::i64(&[2, 2], &[-1; 4]);
    let mut inputs = [x.view(), bank.view(), routes.view()];
    for v in &mut inputs {
        v.device = DeviceId::cuda(0);
        v.data = DevicePtr(8usize as *const std::ffi::c_void);
    }
    let mut out = Owned::zeros_f32(&[2, 2, 0]);
    let mut y = out.view_mut();
    y.device = DeviceId::cuda(0);
    assert_eq!(requirement(&k, &inputs, &y).capacity.minimum(), 0);
    k.execute(&inputs, std::slice::from_mut(&mut y)).unwrap();
}
#[test]
fn zero_k_still_checks_routes_and_host_access_without_reading_empty_banks() {
    let experts = isize::MAX as usize;
    let k = kernel(Format::Q4_0, [experts, 5, 0]);
    let x = TensorView::new(
        DevicePtr(8usize as *const std::ffi::c_void),
        DataType::Float32,
        &[1, 0],
        &[0, 1],
        DeviceId::cpu(),
    );
    let bank = TensorView::new(
        DevicePtr(std::ptr::dangling()),
        DataType::Uint8,
        &[0],
        &[1],
        DeviceId::cpu(),
    );
    let routes = Owned::i64(&[1, 1], &[(experts - 1) as i64]);
    let mut y = Owned::f32(&[1, 1, 5], &[123.; 5]);
    k.execute_prepared(&[x, bank, routes.view()], &mut [y.view_mut()])
        .unwrap();
    assert!(y.to_f32().iter().all(|v| v.to_bits() == 0));
    y = Owned::f32(&[1, 1, 5], &[123.; 5]);
    let bad = Owned::i64(&[1, 1], &[-1]);
    let text = k
        .execute_prepared(&[x, bank, bad.view()], &mut [y.view_mut()])
        .unwrap_err()
        .to_string();
    assert!(text.contains("group_indices[0] is -1"), "{text}");
    assert_eq!(y.to_f32(), [123.; 5]);
    for slot in 0..3 {
        let mut inputs = [x, bank, routes.view()];
        inputs[slot].device = DeviceId::cuda(0);
        assert!(
            k.execute_prepared(&inputs, &mut [y.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("Host")
        );
    }
    for slot in 0..2 {
        let mut inputs = [x, bank, routes.view()];
        inputs[slot].data = DevicePtr(std::ptr::null());
        assert!(
            k.execute_prepared(&inputs, &mut [y.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("invalid input")
        );
    }
}
#[test]
fn unsupported_packed_stride_and_invalid_routes_never_publish_output() {
    let k = kernel(Format::Q4_0, [3, 2, 64]);
    let mut f = fixture(Format::Q4_0);
    let strided = Repacked::new(&f[1], 2);
    let mut y = Owned::f32(&[2, 2, 2], &[123.; 8]);
    let text = k
        .execute_prepared(
            &[f[0].view(), strided.view(), f[2].view()],
            &mut [y.view_mut()],
        )
        .unwrap_err()
        .to_string();
    assert!(text.contains("packed weights must be contiguous"), "{text}");
    assert_eq!(y.to_f32(), [123.; 8]);
    f[2] = Owned::i64(&[2, 2], &[2, 0, 3, 2]);
    let text = k
        .execute_prepared(
            &f.iter().map(Owned::view).collect::<Vec<_>>(),
            &mut [y.view_mut()],
        )
        .unwrap_err()
        .to_string();
    assert!(text.contains("group_indices[2] is 3"), "{text}");
    assert_eq!(y.to_f32(), [123.; 8]);
}

#[test]
fn one_retained_packed_workspace_has_no_warm_issuer_callbacks_and_trims_exactly() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager};
    use std::sync::Arc;
    let expected = bytes(8 + 2 * 64, 8);
    let books = Arc::new(RecordingGovernor::new_host(expected as u64));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources =
        crate::CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
    let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let k = kernel(Format::Q4_0, [3, 2, 64]);
    let f = fixture(Format::Q4_0);
    let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
    let mut y = Owned::zeros_f32(&[2, 2, 2]);
    let request = requirement(&k, &inputs, &y.view_mut());
    assert_eq!(request.capacity.minimum(), bytes(8, 8) as u64);
    let first = provider
        .allocate_workspace(
            nxrt_ep_api::CapacityRange::exact((expected) as u64),
            request.alignment,
            request.role(),
        )
        .unwrap();
    let identity = first.managed_owner().unwrap().identity();
    assert!(
        provider
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact((expected) as u64),
                request.alignment,
                request.role()
            )
            .is_err()
    );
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
    let calls = (books.claims(), books.releases());
    let strided_x = Repacked::new(&f[0], 2);
    let strided_inputs = [strided_x.view(), f[1].view(), f[2].view()];
    for iteration in 0..4096 {
        let inputs = if iteration % 2 == 0 {
            inputs.as_slice()
        } else {
            &strided_inputs
        };
        let request = requirement(&k, inputs, &y.view_mut());
        assert_eq!(
            request.capacity.minimum(),
            if iteration % 2 == 0 {
                bytes(8, 8)
            } else {
                bytes(72, 4)
            } as u64
        );
        let mut allocation = provider
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact((request.capacity.minimum() as usize) as u64),
                request.alignment,
                request.role(),
            )
            .unwrap();
        assert_eq!(allocation.managed_owner().unwrap().identity(), identity);
        let workspace = WorkspaceView::new(DevicePtrMut(allocation.as_mut_ptr()), allocation.len());
        k.execute_in_context(
            inputs,
            &mut [y.view_mut()],
            nxrt_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
        )
        .unwrap();
        provider.deallocate_workspace(allocation).unwrap();
    }
    assert_eq!(
        (books.claims(), books.releases()),
        calls,
        "including zero-byte callbacks"
    );
    assert_eq!(books.used(Tier::Host), expected as u64);
    assert!(y.to_f32().iter().all(|v| v.is_finite()));
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn metadata_cache_refines_every_format_for_actual_rows_and_rejects_stale_geometry() {
    for &format in Format::ALL {
        let depth = 2 * format.block().0;
        let k = kernel(format, [3, 2, depth]);
        let f = fixture(format);
        let mut metadata = f
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, &v.shape, true))
            .collect::<Vec<_>>();
        let facts = [OutputMetadata::Unresolved {
            dtype: DataType::Float32,
        }];
        let cached = Some(k.workspace_requirement(&metadata, &facts).unwrap());
        assert_eq!(cached, Some(WorkspacePreparation::Deferred));
        let mut y = Owned::zeros_f32(&[2, 2, 2]);
        for mode in [0, 2, 1, 3, 5, 4, 0] {
            let x = Repacked::new(&f[0], mode);
            let inputs = [x.view(), f[1].view(), f[2].view()];
            let row = Rows::new(PACKED_OP, "X", &inputs[0]).unwrap().scratch_len();
            let req = k
                .workspace_requirement_for_execution(
                    &inputs,
                    &[y.view_mut()],
                    &metadata,
                    &facts,
                    cached,
                )
                .unwrap()
                .require_ready()
                .unwrap();
            assert_eq!(
                req.capacity.minimum(),
                bytes(8 + row, if row == 0 { 8 } else { 4 }) as u64,
                "{} mode={mode}",
                format.name()
            );
            let mut backing = vec![0u128; (req.capacity.minimum() as usize).div_ceil(16)];
            let lane = WorkspaceView::new(
                DevicePtrMut(backing.as_mut_ptr().cast()),
                req.capacity.minimum() as usize,
            );
            k.execute_in_context(
                &inputs,
                &mut [y.view_mut()],
                nxrt_ep_api::resources::KernelExecutionContext::new(Some(lane), None),
            )
            .unwrap();
            assert_eq!(bits(y.to_f32()), bits(reference(&k, &inputs)));
        }
        let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
        let mut wrong_y = Owned::zeros_f32(&[2, 2, 3]);
        assert!(
            k.workspace_requirement_for_execution(
                &inputs,
                &[wrong_y.view_mut()],
                &metadata,
                &facts,
                cached
            )
            .is_err()
        );
        let wrong_shape = [1, depth];
        metadata[0].shape = &wrong_shape;
        assert!(
            k.workspace_requirement_for_execution(
                &inputs,
                &[y.view_mut()],
                &metadata,
                &facts,
                cached
            )
            .is_err()
        );
    }
}

#[test]
fn repeated_expert_occurrences_preserve_all_lanes_and_nonfinite_accumulation_bits() {
    for &format in Format::ALL {
        let width = format.block().0;
        let k = kernel(format, [3, 2, 2 * width]);
        for routes in [[2, 2, 2, 2], [0, 2, 2, 0]] {
            for nonfinite in [false, true] {
                let mut f = fixture(format);
                f[2] = Owned::i64(&[2, 2], &routes);
                if nonfinite {
                    f[0].bytes[..4].copy_from_slice(&f32::NAN.to_ne_bytes());
                    f[0].bytes[4..8].copy_from_slice(&f32::INFINITY.to_ne_bytes());
                }
                let expected = reference(&k, &f.iter().map(Owned::view).collect::<Vec<_>>());
                for mode in [0, 2, 4] {
                    let x = Repacked::new(&f[0], mode);
                    let inputs = [x.view(), f[1].view(), f[2].view()];
                    let mut output = Owned::zeros_f32(&[2, 2, 2]);
                    k.execute_prepared(&inputs, &mut [output.view_mut()])
                        .unwrap();
                    assert_eq!(
                        bits(output.to_f32()),
                        bits(expected.clone()),
                        "{} routes={routes:?} nonfinite={nonfinite} layout={mode}",
                        format.name()
                    );
                    let req = requirement(&k, &inputs, &output.view_mut());
                    let mut backing = vec![0u128; (req.capacity.preferred() as usize).div_ceil(16)];
                    let lane = WorkspaceView::new(
                        DevicePtrMut(backing.as_mut_ptr().cast()),
                        req.capacity.preferred() as usize,
                    );
                    k.execute_in_context(
                        &inputs,
                        &mut [output.view_mut()],
                        nxrt_ep_api::resources::KernelExecutionContext::new(Some(lane), None),
                    )
                    .unwrap();
                    assert_eq!(
                        bits(output.to_f32()),
                        bits(expected.clone()),
                        "{} preferred nonfinite={nonfinite} layout={mode}",
                        format.name()
                    );
                }
            }
        }
    }
}

#[test]
fn unique_experts_keep_original_output_order_and_accumulation_bits() {
    for &format in Format::ALL {
        let (width, block_bytes) = format.block();
        let k = kernel(format, [4, 2, 2 * width]);
        let mut f = fixture(format);
        let bytes = (0..16 * block_bytes)
            .map(|i| ((i * 17 + 93) % 117) as u8)
            .collect::<Vec<_>>();
        f[1] = Owned::u8(&[bytes.len()], &bytes);
        f[2] = Owned::i64(&[2, 2], &[3, 0, 1, 2]);
        let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
        let expected = reference(&k, &inputs);
        let mut output = Owned::zeros_f32(&[2, 2, 2]);
        k.execute_prepared(&inputs, &mut [output.view_mut()])
            .unwrap();
        assert_eq!(bits(output.to_f32()), bits(expected), "{}", format.name());
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UniqueDispatch {
    Serial,
    Rayon,
    Spmd,
    Native,
}

#[derive(Debug)]
struct UniqueFragment {
    dispatch: UniqueDispatch,
    start: usize,
    len: usize,
    thread: std::thread::ThreadId,
    rayon_index: Option<usize>,
    in_native_task: bool,
}

#[derive(Default)]
pub(super) struct UniqueWitness(std::sync::Mutex<Vec<UniqueFragment>>);

thread_local! {
    static UNIQUE_WITNESS: std::cell::RefCell<Option<std::sync::Arc<UniqueWitness>>> =
        const { std::cell::RefCell::new(None) };
}

pub(super) fn unique_witness() -> Option<std::sync::Arc<UniqueWitness>> {
    UNIQUE_WITNESS.with(|slot| slot.borrow().clone())
}

pub(super) fn record_unique_fragment(
    witness: &Option<std::sync::Arc<UniqueWitness>>,
    dispatch: UniqueDispatch,
    start: usize,
    len: usize,
) {
    if let Some(witness) = witness {
        witness.0.lock().unwrap().push(UniqueFragment {
            dispatch,
            start,
            len,
            thread: std::thread::current().id(),
            rayon_index: rayon::current_thread_index(),
            in_native_task: crate::task_runtime::in_task(),
        });
    }
}

fn with_unique_witness<R>(witness: &std::sync::Arc<UniqueWitness>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<std::sync::Arc<UniqueWitness>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            UNIQUE_WITNESS.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(UNIQUE_WITNESS.with(|slot| slot.replace(Some(witness.clone()))));
    f()
}

fn admitted_unique_experts(
    format: Format,
    expected_dispatch: UniqueDispatch,
    caller_threads: Option<&[std::thread::ThreadId]>,
) {
    const TOKENS: usize = 3;
    const SELECTIONS: usize = 2;
    const EXPERTS: usize = TOKENS * SELECTIONS;
    const N: usize = 67;
    const K: usize = 512;
    const { assert!(EXPERTS * N * K >= 64 * 1024) };
    assert_ne!(N % 64, 0);
    assert_ne!((EXPERTS * N) % 4, 0);
    let k = kernel(format, [EXPERTS, N, K]);
    let (width, block_bytes) = format.block();
    let mut packed = vec![0u8; EXPERTS * N * (K / width) * block_bytes];
    for (block, bytes) in packed.chunks_exact_mut(block_bytes).enumerate() {
        for (lane, byte) in bytes.iter_mut().enumerate() {
            *byte = (block * 37 + lane * 19) as u8;
        }
        bytes[..2].copy_from_slice(&half::f16::from_f32(0.03125).to_le_bytes());
        if format == Format::Q4K {
            bytes[2..4].copy_from_slice(&half::f16::from_f32(0.015625).to_le_bytes());
        }
    }
    let x = Owned::f32(
        &[TOKENS, K],
        &(0..TOKENS * K)
            .map(|i| ((i * 13 % 47) as f32 - 23.) / 32.)
            .collect::<Vec<_>>(),
    );
    let bank = Owned::u8(&[packed.len()], &packed);
    let routes = Owned::i64(&[TOKENS, SELECTIONS], &[5, 0, 3, 1, 4, 2]);
    let inputs = [x.view(), bank.view(), routes.view()];
    let expected = reference(&k, &inputs);
    assert!(expected.iter().all(|x| x.is_finite()));
    assert!(expected.iter().any(|&x| x != 0.));
    assert!(
        expected
            .chunks_exact(N)
            .skip(1)
            .any(|row| row != &expected[..N])
    );
    let mut output = Owned::zeros_f32(&[TOKENS, SELECTIONS, N]);
    let req = requirement(&k, &inputs, &output.view_mut());
    let mut backing = vec![u128::MAX; (req.capacity.minimum() as usize).div_ceil(16)];
    let lane = WorkspaceView::new(
        DevicePtrMut(backing.as_mut_ptr().cast()),
        req.capacity.minimum() as usize,
    );
    let witness = std::sync::Arc::new(UniqueWitness::default());
    with_unique_witness(&witness, || {
        k.execute_in_context(
            &inputs,
            &mut [output.view_mut()],
            nxrt_ep_api::resources::KernelExecutionContext::new(Some(lane), None),
        )
        .unwrap();
    });
    assert_eq!(bits(output.to_f32()), bits(expected), "{format:?}");
    let fragments = witness.0.lock().unwrap();
    assert!(
        !fragments.is_empty(),
        "actual unique-expert route was not witnessed"
    );
    let mut coverage = vec![0u8; EXPERTS * N];
    for fragment in fragments.iter() {
        assert_eq!(fragment.dispatch, expected_dispatch, "{fragment:?}");
        assert!(fragment.len > 0);
        for count in &mut coverage[fragment.start..fragment.start + fragment.len] {
            *count += 1;
        }
        if let Some(threads) = caller_threads {
            assert!(
                threads.contains(&fragment.thread),
                "{fragment:?} escaped caller Rayon pool"
            );
            assert!(fragment.rayon_index.is_some(), "{fragment:?}");
            assert!(!fragment.in_native_task, "{fragment:?}");
        } else {
            assert!(fragment.rayon_index.is_none(), "{fragment:?} used Rayon");
            if expected_dispatch == UniqueDispatch::Native {
                assert!(
                    fragment.in_native_task,
                    "{fragment:?} did not enter native task runtime"
                );
            }
        }
    }
    assert!(coverage.iter().all(|&count| count == 1), "{coverage:?}");
}

#[test]
#[ignore = "isolated process with SPMD enabled; explicit Rayon budget regression"]
fn large_unique_experts_honor_explicit_rayon_budget() {
    assert_eq!(
        std::env::var(crate::decode_spmd::PERSISTENT_POOL_ENV).unwrap(),
        "1"
    );
    let spmd = crate::decode_spmd::pools().expect("admit this case on a host with SPMD workers");
    assert!(
        spmd.total_workers() > 1,
        "SPMD escape control must not be vacuous"
    );
    for threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let caller_threads = pool.broadcast(|_| std::thread::current().id());
        let before = spmd.counters().dispatches;
        pool.install(|| {
            for format in [Format::Q4K, Format::Q8_0] {
                admitted_unique_experts(
                    format,
                    if threads == 1 {
                        UniqueDispatch::Serial
                    } else {
                        UniqueDispatch::Rayon
                    },
                    Some(&caller_threads),
                );
            }
        });
        assert_eq!(
            spmd.counters().dispatches,
            before,
            "explicit Rayon escaped into SPMD"
        );
    }
}

fn check_native_unique_experts(spmd_enabled: bool) {
    assert_eq!(
        std::env::var(crate::decode_spmd::PERSISTENT_POOL_ENV).unwrap(),
        if spmd_enabled { "1" } else { "0" },
        "run each persistent-pool mode in a separate fresh test process"
    );
    assert!(rayon::current_thread_index().is_none());
    assert!(
        crate::task_runtime::planning_width() > 1,
        "admit at least two native lanes"
    );
    assert!(
        crate::decode_spmd::counters().is_none(),
        "run only this exact test in a fresh process"
    );
    let before = crate::task_runtime::testing::counters();
    for format in [Format::Q4K, Format::Q8_0] {
        admitted_unique_experts(
            format,
            if spmd_enabled {
                UniqueDispatch::Spmd
            } else {
                UniqueDispatch::Native
            },
            None,
        );
    }
    if spmd_enabled {
        let counters = crate::decode_spmd::counters().expect("SPMD must actually dispatch");
        assert!(counters.dispatches >= 2, "{counters:?}");
    } else {
        assert!(
            crate::decode_spmd::counters().is_none(),
            "SPMD was not disabled"
        );
        let after = crate::task_runtime::testing::counters();
        assert!(
            after.dispatches >= before.dispatches + 2,
            "native pool did not dispatch both formats"
        );
    }
}

#[test]
#[ignore = "isolated admitted native process with persistent decode pool enabled"]
fn large_unique_experts_native_spmd() {
    check_native_unique_experts(true);
}

#[test]
#[ignore = "isolated admitted native process with persistent decode pool disabled"]
fn large_unique_experts_native_no_spmd() {
    check_native_unique_experts(false);
}

#[test]
fn single_occurrence_needs_only_the_normalized_route_slot() {
    let k = kernel(Format::Q4_0, [3, 2, 64]);
    let mut f = fixture(Format::Q4_0);
    f[0] = Owned::f32(&[1, 64], &f[0].to_f32()[..64]);
    f[2] = Owned::i64(&[1, 1], &[2]);
    let inputs = f.iter().map(Owned::view).collect::<Vec<_>>();
    let mut output = Owned::zeros_f32(&[1, 1, 2]);
    assert_eq!(
        requirement(&k, &inputs, &output.view_mut())
            .capacity
            .minimum(),
        bytes(2, 1) as u64
    );
    k.execute_prepared(&inputs, &mut [output.view_mut()])
        .unwrap();
    assert_eq!(bits(output.to_f32()), bits(reference(&k, &inputs)));
}

#[test]
fn snapshot_tiles_keep_minimum_and_bound_preference_across_partial_and_tail_tiles() {
    for &format in Format::ALL {
        let width = format.block().0;
        let k = kernel(format, [3, 2, 2 * width]);
        let f = fixture(format);
        let activation = Owned::f32(
            &[7, 2 * width],
            &(0..7 * 2 * width)
                .map(|i| (i as f32 % 17. - 8.) * 0.125)
                .collect::<Vec<_>>(),
        );
        for selections in [1, 2, 3] {
            let routes = Owned::i64(
                &[7, selections],
                &(0..7 * selections)
                    .map(|i| ((i * 5 + 2) % 3) as i64)
                    .collect::<Vec<_>>(),
            );
            let dense = [activation.view(), f[1].view(), routes.view()];
            let expected = bits(reference(&k, &dense));
            for mode in [2, 4] {
                let snapshots = Repacked::new(&activation, mode);
                let inputs = [snapshots.view(), f[1].view(), routes.view()];
                let mut output = Owned::zeros_f32(&[7, selections, 2]);
                let req = requirement(&k, &inputs, &output.view_mut());
                assert_eq!(
                    req.capacity.minimum(),
                    bytes(14 * selections + 2 * width, 7 * selections) as u64
                );
                assert!(req.capacity.preferred() > req.capacity.minimum());
                assert!(req.capacity.preferred() - req.capacity.minimum() <= 256 * 1024);
                let l = packed_group_layout(&k.metadata, &inputs, &[output.view_mut()]).unwrap();
                for capacity in [
                    req.capacity.minimum(),
                    tiles::Plan::fit(l, 2 * width, req.capacity.minimum() as usize, usize::MAX)
                        .unwrap()
                        .unwrap()
                        .workspace
                        .requirement()
                        .capacity
                        .minimum(),
                    tiles::Plan::fit(
                        l,
                        2 * width,
                        req.capacity.minimum() as usize,
                        bytes(14 * selections + 3 * 2 * width, 10 * selections),
                    )
                    .unwrap()
                    .unwrap()
                    .workspace
                    .requirement()
                    .capacity
                    .minimum(),
                ] {
                    let mut backing = vec![0u128; (capacity as usize).div_ceil(16)];
                    let lane = WorkspaceView::new(
                        DevicePtrMut(backing.as_mut_ptr().cast()),
                        capacity as usize,
                    );
                    k.execute_in_context(
                        &inputs,
                        &mut [output.view_mut()],
                        nxrt_ep_api::resources::KernelExecutionContext::new(Some(lane), None),
                    )
                    .unwrap();
                    assert_eq!(
                        bits(output.to_f32()),
                        expected,
                        "{} mode={mode} capacity={capacity}",
                        format.name()
                    );
                }
            }
        }
    }
}

/// Kernel-only minimum/preferred A/B, not model throughput or admission timing.
#[test]
#[ignore = "release measurement; hold the shared host lock"]
#[allow(clippy::assertions_on_constants)] // Runtime profile guard for this opt-in benchmark.
fn snapshot_tiles_cpu_release_ab() {
    assert!(!cfg!(debug_assertions), "use --release");
    use std::{hint::black_box, time::Instant};
    for format in [Format::Q8_0, Format::Q4K] {
        for (depth, columns) in [(2 * format.block().0, 2), (1024, 512)] {
            let (tokens, groups, selections) = (7, 16, 2);
            let k = kernel(format, [groups, columns, depth]);
            let (width, block_bytes) = format.block();
            let activation = Owned::f32(
                &[tokens, depth],
                &(0..tokens * depth)
                    .map(|i| (i as f32 % 17. - 8.) * 0.125)
                    .collect::<Vec<_>>(),
            );
            let bank = Owned::u8(
                &[groups * columns * depth / width * block_bytes],
                &(0..groups * columns * depth / width * block_bytes)
                    .map(|i| (i % 61 + 17) as u8)
                    .collect::<Vec<_>>(),
            );
            for repeated in [false, true] {
                let routes = Owned::i64(
                    &[tokens, selections],
                    &(0..tokens * selections)
                        .map(|i| if repeated { (i % 2) as i64 } else { i as i64 })
                        .collect::<Vec<_>>(),
                );
                for mode in [0, 2, 4] {
                    let x = Repacked::new(&activation, mode);
                    let inputs = [x.view(), bank.view(), routes.view()];
                    let mut output = Owned::zeros_f32(&[tokens, selections, columns]);
                    let req = requirement(&k, &inputs, &output.view_mut());
                    let metadata = inputs
                        .iter()
                        .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                        .collect::<Vec<_>>();
                    let output_shape = [tokens, selections, columns];
                    let facts = [OutputMetadata::tensor(DataType::Float32, &output_shape)];
                    let caps = [
                        req.capacity.minimum() as usize,
                        req.capacity.preferred() as usize,
                    ];
                    let mut backing = vec![0u128; caps[1].div_ceil(16)];
                    let mut expected = None;
                    for &capacity in &caps {
                        let lane =
                            WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), capacity);
                        k.execute_in_context(
                            &inputs,
                            &mut [output.view_mut()],
                            nxrt_ep_api::resources::KernelExecutionContext::new(Some(lane), None),
                        )
                        .unwrap();
                        let actual = bits(output.to_f32());
                        if let Some(expected) = &expected {
                            assert_eq!(&actual, expected);
                        } else {
                            expected = Some(actual);
                        }
                    }
                    let mut samples = [Vec::new(), Vec::new()];
                    for sample in 0..7 {
                        for arm in if sample % 2 == 0 { [0, 1] } else { [1, 0] } {
                            let lane = WorkspaceView::new(
                                DevicePtrMut(backing.as_mut_ptr().cast()),
                                caps[arm],
                            );
                            let start = Instant::now();
                            for _ in 0..5 {
                                let views = [output.view_mut()];
                                black_box(
                                    k.workspace_requirement_for_execution(
                                        &inputs, &views, &metadata, &facts, None,
                                    )
                                    .unwrap()
                                    .require_ready()
                                    .unwrap(),
                                );
                                k.execute_in_context(
                                    black_box(&inputs),
                                    &mut [output.view_mut()],
                                    nxrt_ep_api::resources::KernelExecutionContext::new(
                                        Some(lane),
                                        None,
                                    ),
                                )
                                .unwrap();
                            }
                            samples[arm].push(start.elapsed().as_secs_f64() * 1000. / 5.);
                        }
                    }
                    assert_eq!(bits(output.to_f32()), expected.unwrap());
                    eprintln!(
                        "snapshot_tiles format={} depth={depth} columns={columns} repeated={repeated} mode={mode} minimum={} preferred={} min_ms={:?} pref_ms={:?}",
                        format.name(),
                        caps[0],
                        caps[1],
                        samples[0],
                        samples[1]
                    );
                }
            }
        }
    }
}

#[test]
fn snapshot_tiles_publish_after_all_shifted_alias_sources_and_tail_reads() {
    let depth = 64;
    let k = kernel(Format::Q4_0, [3, 2, depth]);
    let f = fixture(Format::Q4_0);
    let activation = Owned::f32(
        &[7, depth],
        &(0..7 * depth)
            .map(|i| (i as f32 % 11. - 5.) * 0.25)
            .collect::<Vec<_>>(),
    );
    let routes = Owned::i64(&[7, 2], &[2, 0, 2, 2, 1, 2, 0, 1, 2, 1, 0, 0, 2, 0]);
    let dense = [activation.view(), f[1].view(), routes.view()];
    let expected = bits(reference(&k, &dense));
    for step in [1, 2] {
        for source in 0..3 {
            for partial in [false, true] {
                let stride = depth * step + 3;
                let mut x_storage = vec![0u128; (7 * stride * 4 + 64).div_ceil(16)];
                let x_ptr = unsafe { x_storage.as_mut_ptr().cast::<u8>().add(33) };
                for (i, bytes) in activation.bytes.chunks_exact(4).enumerate() {
                    let offset = (i / depth * stride + i % depth * step) * 4;
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), x_ptr.add(offset), 4);
                    }
                }
                let selected = if source == 1 { &f[1] } else { &routes };
                let mut storage = vec![0u128; (selected.bytes.len() + 192).div_ceil(16)];
                let ptr = unsafe { storage.as_mut_ptr().cast::<u8>().add(32) };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        selected.bytes.as_ptr(),
                        ptr,
                        selected.bytes.len(),
                    );
                }
                let shape = [7, depth];
                let strides = [stride as i64, step as i64];
                let x = TensorView::new(
                    DevicePtr(x_ptr.cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                );
                let mut inputs = [x, f[1].view(), routes.view()];
                if source != 0 {
                    inputs[source].data = DevicePtr(ptr.cast());
                }
                let destination = if source == 0 {
                    unsafe { x_ptr.add(3 * stride * 4) }
                } else {
                    ptr
                };
                let mut out = TensorMut::new(
                    DevicePtrMut(destination.cast()),
                    DataType::Float32,
                    &[7, 2, 2],
                    &[4, 2, 1],
                    DeviceId::cpu(),
                );
                let req = requirement(&k, &inputs, &out);
                let layout = packed_group_layout(
                    &k.metadata,
                    &inputs,
                    &[TensorMut::new(
                        DevicePtrMut(destination.cast()),
                        DataType::Float32,
                        &[7, 2, 2],
                        &[4, 2, 1],
                        DeviceId::cpu(),
                    )],
                )
                .unwrap();
                let tile = tiles::Plan::fit(
                    layout,
                    depth,
                    req.capacity.minimum() as usize,
                    if partial {
                        bytes(28 + 3 * depth, 14 + 6)
                    } else {
                        req.capacity.preferred() as usize
                    },
                )
                .unwrap()
                .unwrap();
                assert_eq!(tile.rows, if partial { 3 } else { 7 });
                let capacity = tile.workspace.requirement().capacity.minimum() as usize;
                let mut backing = vec![0u128; capacity.div_ceil(16)];
                let lane = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), capacity);
                k.execute_in_context(
                    &inputs,
                    std::slice::from_mut(&mut out),
                    nxrt_ep_api::resources::KernelExecutionContext::new(Some(lane), None),
                )
                .unwrap();
                let actual = (0..28)
                    .map(|i| unsafe { destination.add(i * 4).cast::<f32>().read_unaligned() })
                    .collect();
                assert_eq!(
                    bits(actual),
                    expected,
                    "step={step},source={source},partial={partial}"
                );
            }
        }
    }
}

#[test]
fn preferred_snapshot_tile_validates_the_last_route_before_reading_any_x_or_bank() {
    let k = kernel(Format::Q4_0, [3, 2, 64]);
    let f = fixture(Format::Q4_0);
    let activation = Owned::f32(&[7, 64], &[0.; 7 * 64]);
    let snapshot = Repacked::new(&activation, 2);
    let routes = Owned::i64(&[7, 2], &[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 3]);
    let mut inputs = [snapshot.view(), f[1].view(), routes.view()];
    inputs[0].data = DevicePtr(4usize as *const std::ffi::c_void);
    inputs[1].data = DevicePtr(8usize as *const std::ffi::c_void);
    let mut output = Owned::f32(&[7, 2, 2], &[123.; 28]);
    let req = requirement(&k, &inputs, &output.view_mut());
    assert!(req.capacity.preferred() > req.capacity.minimum());
    let mut backing = vec![0u128; (req.capacity.preferred() as usize).div_ceil(16)];
    let lane = WorkspaceView::new(
        DevicePtrMut(backing.as_mut_ptr().cast()),
        req.capacity.preferred() as usize,
    );
    let error = k
        .execute_in_context(
            &inputs,
            &mut [output.view_mut()],
            nxrt_ep_api::resources::KernelExecutionContext::new(Some(lane), None),
        )
        .unwrap_err()
        .to_string();
    assert!(error.contains("group_indices[13] is 3"), "{error}");
    assert_eq!(output.to_f32(), [123.; 28]);
}

fn integer_kernel(
    format: Format,
    shape: [usize; 3],
    arithmetic: &str,
    version: i64,
) -> Result<Packed> {
    let mut node = Node::new(NodeId(0), PACKED_OP, vec![], vec![]);
    node.attributes
        .insert("format".into(), Attribute::String(format.name().into()));
    node.attributes.insert(
        "shape".into(),
        Attribute::Ints(shape.map(|d| d as i64).to_vec()),
    );
    node.attributes.insert(
        "activation_arithmetic".into(),
        Attribute::String(arithmetic.as_bytes().to_vec()),
    );
    node.attributes
        .insert("block_layout_version".into(), Attribute::Int(version));
    Packed::from_node(&node)
}
#[test]
fn integer_selected_banks_quantize_once_and_match_shared_row_dots_and_float32() {
    for (format, arithmetic, version) in [
        (Format::Q8_0, "q8_0", 2),
        (Format::Q4_0, "q8_0", 2),
        (Format::Q2K, "q8_k", 3),
        (Format::Q4K, "q8_k", 3),
        (Format::Q6K, "q8_k", 3),
    ] {
        let width = format.block().0;
        let k = integer_kernel(format, [3, 2, 2 * width], arithmetic, version).unwrap();
        let integer = k.integer.expect("explicit integer arithmetic");
        let f = fixture(format);
        let float = kernel(format, [3, 2, 2 * width]);
        let float_expected = reference(&float, &f.iter().map(Owned::view).collect::<Vec<_>>());
        let activation = f[0].to_f32();
        let packed = crate::dtype::to_dense::<u8>(&f[1].view()).unwrap();
        let routes = [2usize, 0, 1, 2];
        let row_bytes = 2 * format.block().1;
        let mut expected = Vec::new();
        for (route, &expert) in routes.iter().enumerate() {
            let token = route / 2;
            let values = &activation[token * 2 * width..(token + 1) * 2 * width];
            let mut quantized = vec![0u8; integer.activation_bytes(2 * width).unwrap()];
            integer.quantize(token, values, &mut quantized).unwrap();
            for column in 0..2 {
                let feature = expert * 2 + column;
                expected.push(
                    integer
                        .dot(
                            feature,
                            &packed[feature * row_bytes..(feature + 1) * row_bytes],
                            &quantized,
                        )
                        .unwrap(),
                );
            }
        }
        for mode in 0..6 {
            let x = Repacked::new(&f[0], mode);
            let route_view = Repacked::new(&f[2], mode);
            let inputs = [x.view(), f[1].view(), route_view.view()];
            let mut output = Owned::f32(&[2, 2, 2], &[f32::NAN; 8]);
            let req = requirement(&k, &inputs, &output.view_mut());
            assert_eq!(req.capacity.minimum(), req.capacity.preferred());
            k.execute_prepared(&inputs, &mut [output.view_mut()])
                .unwrap();
            let actual = output.to_f32();
            assert_eq!(
                bits(actual.clone()),
                bits(expected.clone()),
                "{} mode={mode}",
                format.name()
            );
            // Changed precision, not changed meaning: close to float32.
            let scale = float_expected.iter().fold(1f32, |m, v| m.max(v.abs()));
            for (a, e) in actual.iter().zip(&float_expected) {
                assert!(
                    a.is_finite() && (a - e).abs() <= 0.05 * scale,
                    "{} {a} vs {e}",
                    format.name()
                );
            }
        }
    }
}
#[test]
fn integer_flattened_banks_cross_chunk_boundaries_and_keep_publication_atomic() {
    let tokens = 5;
    let selections = 2;
    let groups = 3;
    let n = 131;
    for (format, arithmetic, version) in [
        (Format::Q8_0, "q8_0", 2),
        (Format::Q4_0, "q8_0", 2),
        (Format::Q2K, "q8_k", 3),
        (Format::Q4K, "q8_k", 3),
        (Format::Q6K, "q8_k", 3),
    ] {
        let (width, bytes) = format.block();
        let depth = 4 * width;
        let row_bytes = 4 * bytes;
        let kernel = integer_kernel(format, [groups, n, depth], arithmetic, version).unwrap();
        let integer = kernel.integer.unwrap();
        let activation: Vec<_> = (0..tokens * depth)
            .map(|i| (i as f32 % 29. - 14.) * 0.125)
            .collect();
        let packed: Vec<_> = (0..groups * n * row_bytes)
            .map(|i| ((i * 17 + 93) % 117) as u8)
            .collect();
        let routes: Vec<_> = (0..tokens * selections)
            .map(|i| ((i * 2 + i / selections) % groups) as i64)
            .collect();
        let x = Owned::f32(&[tokens, depth], &activation);
        let weights = Owned::u8(&[packed.len()], &packed);
        let indices = Owned::i64(&[tokens, selections], &routes);
        let mut expected = Vec::new();
        for token in 0..tokens {
            let mut quantized = vec![0; integer.activation_bytes(depth).unwrap()];
            integer
                .quantize(
                    token,
                    &activation[token * depth..(token + 1) * depth],
                    &mut quantized,
                )
                .unwrap();
            for selection in 0..selections {
                let first = routes[token * selections + selection] as usize * n;
                for feature in first..first + n {
                    expected.push(
                        integer
                            .dot(
                                feature,
                                &packed[feature * row_bytes..(feature + 1) * row_bytes],
                                &quantized,
                            )
                            .unwrap(),
                    );
                }
            }
        }
        let run = || {
            for mode in 0..6 {
                let x = Repacked::new(&x, mode);
                let indices = Repacked::new(&indices, mode);
                let inputs = [x.view(), weights.view(), indices.view()];
                let mut output =
                    Owned::f32(&[tokens, selections, n], &vec![f32::NAN; expected.len()]);
                kernel
                    .execute_prepared(&inputs, &mut [output.view_mut()])
                    .unwrap();
                assert_eq!(
                    bits(output.to_f32()),
                    bits(expected.clone()),
                    "{} mode={mode}",
                    format.name()
                );
            }
        };
        run();
        for threads in [1, 3] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(run);
        }
        if format == Format::Q8_0 {
            let feature = groups * n - 1;
            let mut invalid = packed.clone();
            invalid[feature * row_bytes..feature * row_bytes + 2]
                .copy_from_slice(&0x7c00u16.to_le_bytes());
            let invalid = Owned::u8(&[invalid.len()], &invalid);
            let mut output = Owned::f32(&[tokens, selections, n], &vec![-123.; expected.len()]);
            let error = kernel
                .execute_prepared(
                    &[x.view(), invalid.view(), indices.view()],
                    &mut [output.view_mut()],
                )
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("non-finite scale") && error.contains(&format!("output {feature}")),
                "{error}"
            );
            assert_eq!(output.to_f32(), vec![-123.; expected.len()]);
        }
    }
}

#[test]
fn integer_per_route_rows_preserve_slots_and_skip_unused_nonfinite_activations() {
    for (format, arithmetic, version) in [
        (Format::Q8_0, "q8_0", 2),
        (Format::Q4_0, "q8_0", 2),
        (Format::Q2K, "q8_k", 3),
        (Format::Q4K, "q8_k", 3),
        (Format::Q6K, "q8_k", 3),
    ] {
        let depth = 2 * format.block().0;
        let mut kernel = integer_kernel(format, [3, 2, depth], arithmetic, version).unwrap();
        kernel.skip_minus_one = true;
        let integer = kernel.integer.unwrap();
        let fixture = fixture(format);
        let mut activation: Vec<_> = (0..4 * depth)
            .map(|i| (i as f32 % 19. - 9.) * 0.125)
            .collect();
        activation[depth..2 * depth].fill(f32::NAN);
        let x = Owned::f32(&[2, 2, depth], &activation);
        let routes = [2, -1, 0, -1, 1, 2, 0, 1];
        let indices = Owned::i64(&[2, 4], &routes);
        let packed = crate::dtype::to_dense::<u8>(&fixture[1].view()).unwrap();
        let row_bytes = 2 * format.block().1;
        let mut expected = Vec::new();
        for (route, &expert) in routes.iter().enumerate() {
            if expert == -1 {
                expected.extend([0., 0.]);
                continue;
            }
            let row = (route / 4) * 2 + route % 2;
            let mut quantized = vec![0; integer.activation_bytes(depth).unwrap()];
            integer
                .quantize(
                    row,
                    &activation[row * depth..(row + 1) * depth],
                    &mut quantized,
                )
                .unwrap();
            for column in 0..2 {
                let feature = expert as usize * 2 + column;
                expected.push(
                    integer
                        .dot(
                            feature,
                            &packed[feature * row_bytes..(feature + 1) * row_bytes],
                            &quantized,
                        )
                        .unwrap(),
                );
            }
        }
        for mode in [0, 2, 4] {
            let x = Repacked::new(&x, mode);
            let indices = Repacked::new(&indices, mode);
            let inputs = [x.view(), fixture[1].view(), indices.view()];
            let mut output = Owned::f32(&[2, 4, 2], &[f32::NAN; 16]);
            kernel
                .execute_prepared(&inputs, &mut [output.view_mut()])
                .unwrap();
            assert_eq!(
                bits(output.to_f32()),
                bits(expected.clone()),
                "{format:?}, mode={mode}"
            );
        }
    }
}

#[test]
fn integer_expert_order_is_stable_without_moving_output_rows() {
    let routes = [2, usize::MAX, 0, 2, 1, 0, usize::MAX, 1, 0, 1, 2];
    let mut output = [0.; 33];
    let visited = std::sync::Mutex::new(Vec::new());
    let _serial = crate::task_runtime::testing::force_serial();
    assert!(
        Packed::try_project_expert_ordered(&routes, 3, &mut output, 2, |slot, col, dst| {
            assert_eq!(col, 0);
            assert_eq!(dst.len(), 3);
            visited.lock().unwrap().push(slot);
            dst.fill((slot + 1) as f32);
            Ok(())
        })
        .unwrap()
    );
    assert_eq!(visited.into_inner().unwrap(), [2, 5, 8, 4, 7, 9, 0, 3, 10]);
    for (slot, (row, &expert)) in output.chunks_exact(3).zip(&routes).enumerate() {
        let value = if expert == usize::MAX {
            0.
        } else {
            (slot + 1) as f32
        };
        assert_eq!(row, [value; 3]);
    }
    for routes in [[0, 1, 2, 3], [0, usize::MAX, usize::MAX, 0]] {
        assert!(
            !Packed::try_project_expert_ordered(&routes, 3, &mut output[..12], 2, |_, _, _| {
                panic!("unique or sparse routes should retain column dispatch")
            })
            .unwrap()
        );
    }
}

#[test]
#[cfg_attr(miri, ignore = "long multi-worker prefill")]
fn integer_expert_order_matches_flat_chunks_for_per_route_activations() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            let (groups, n, depth, selections, slots) = (3, 67, 512, 4, 2);
            for (format, arithmetic, version) in [
                (Format::Q2K, "q8_k", 3),
                (Format::Q4K, "q8_k", 3),
                (Format::Q8_0, "q8_0", 2),
            ] {
                let mut kernel =
                    integer_kernel(format, [groups, n, depth], arithmetic, version).unwrap();
                kernel.skip_minus_one = true;
                let integer = kernel.integer.unwrap();
                let (block, bytes) = format.block();
                let packed: Vec<_> = (0..groups * n * (depth / block) * bytes)
                    .map(|i| ((i * 17 + 93) % 117) as u8)
                    .collect();
                let weights = Owned::u8(&[packed.len()], &packed);
                let weight_view = weights.view();
                let bank = crate::kernels::packed_bank::Prepared::new(
                    PACKED_OP,
                    "packed weights",
                    &weight_view,
                    &kernel.metadata,
                )
                .unwrap()
                .read();
                for tokens in [1, 131] {
                    let ids: Vec<_> = (0..tokens)
                        .flat_map(|token| match token % 5 {
                            0 => [2, 2, 0, 1],
                            1 => [1, -1, 2, -1],
                            2 => [2, 0, 1, 2],
                            3 => [0, 1, 1, -1],
                            _ => [-1; 4],
                        })
                        .collect();
                    let indices = Owned::i64(&[tokens, selections], &ids);
                    let mut activations: Vec<_> = (0..tokens * slots * depth)
                        .map(|i| ((i * 13 % 29) as f32 - 14.) * 0.125)
                        .collect();
                    for (token, rows) in activations.chunks_exact_mut(slots * depth).enumerate() {
                        match token % 5 {
                            1 => rows[depth..].fill(f32::NAN),
                            4 => rows.fill(f32::NAN),
                            _ => {}
                        }
                    }
                    let x = Owned::f32(&[tokens, slots, depth], &activations);
                    let inputs = [x.view(), weight_view, indices.view()];
                    let mut y =
                        Owned::f32(&[tokens, selections, n], &vec![f32::NAN; ids.len() * n]);
                    let layout =
                        packed_group_slot_layout(&kernel.metadata, &inputs, &[y.view_mut()])
                            .unwrap();
                    assert!(layout.lanes * layout.k >= 64 * 1024);
                    let mut routes = vec![0; layout.routes];
                    RouteSource::new(Op::GroupedMatMul { transposed: true }, &inputs[2])
                        .unwrap()
                        .copy_with_skip(groups, &mut routes, true)
                        .unwrap();
                    let rows = Rows::new(PACKED_OP, "X", &inputs[0]).unwrap();
                    let mut snapshot = vec![0.; rows.scratch_len()];
                    let mut quantized =
                        vec![0; tokens * slots * integer.activation_bytes(depth).unwrap()];
                    let mut flat = vec![f32::NAN; layout.lanes];
                    for (dst, &expert) in flat.chunks_exact_mut(n).zip(&routes) {
                        if expert == usize::MAX {
                            dst.fill(0.);
                        }
                    }
                    let mut ordered = flat.clone();
                    assert!(
                        !Packed::compute_integer::<false>(
                            layout,
                            integer,
                            &bank,
                            &rows,
                            &mut snapshot,
                            &mut quantized,
                            &routes,
                            slots,
                            &mut flat,
                        )
                        .unwrap()
                    );
                    assert_eq!(
                        Packed::compute_integer::<true>(
                            layout,
                            integer,
                            &bank,
                            &rows,
                            &mut snapshot,
                            &mut quantized,
                            &routes,
                            slots,
                            &mut ordered,
                        )
                        .unwrap(),
                        tokens > 1
                    );
                    assert!(flat.iter().all(|v| v.is_finite()));
                    assert_ne!(flat[..n], flat[n..2 * n], "same expert, different slots");
                    assert_eq!(
                        bits(ordered),
                        bits(flat.clone()),
                        "{format:?}, tokens={tokens}"
                    );
                    kernel
                        .execute_prepared(&inputs, &mut [y.view_mut()])
                        .unwrap();
                    assert_eq!(bits(y.to_f32()), bits(flat), "{format:?}, tokens={tokens}");
                }
            }
        });
}

#[test]
fn integer_arithmetic_rejects_unimplemented_formats_and_wrong_abi() {
    for (format, arithmetic, version, needle) in [
        (Format::Q4K, "q8_0", 2, "q8_0"),
        (Format::Q8_0, "q8_k", 3, "q8_k"),
        (Format::Q8_0, "q8_0", 3, "block_layout_version"),
    ] {
        let width = format.block().0;
        let error = integer_kernel(format, [3, 2, width], arithmetic, version)
            .err()
            .expect("unsupported selection must fail")
            .to_string();
        assert!(
            error.contains(PACKED_OP) && error.contains(needle),
            "{error}"
        );
    }
}
#[test]
fn integer_arithmetic_declines_float32_expert_programs() {
    use nxrt_ep_api::KernelFactory;
    let mut node = Node::new(NodeId(0), PACKED_OP, vec![], vec![]);
    node.attributes.insert(
        "format".into(),
        Attribute::String(Format::Q8_0.name().into()),
    );
    node.attributes
        .insert("shape".into(), Attribute::Ints(vec![3, 2, 32]));
    node.attributes.insert(
        "activation_arithmetic".into(),
        Attribute::String(b"q8_0".to_vec()),
    );
    node.attributes
        .insert("block_layout_version".into(), Attribute::Int(2));
    assert!(
        super::super::PackedFactory
            .expert_program(&nxrt_ir::Graph::default(), &node)
            .unwrap()
            .is_none()
    );
}

#[test]
fn packed_grouped_matmul_accepts_uninit_output_and_guards_reversed_strided_input_alias() {
    use std::mem::MaybeUninit;

    let format = Format::Q4_0;
    let k = kernel(format, [3, 2, 64]);
    let f = fixture(format);
    let x_vals = f[0].to_f32();
    let bank_vals = f[1].bytes.clone();
    let route_vals = [2i64, 0, 1, 2];

    let x_shape = [2usize, 64];
    let x_strides = [64i64, 1];
    let b_shape = [bank_vals.len()];
    let b_strides = [1i64];
    let r_shape = [2usize, 2];
    let r_strides = [2i64, 1];
    let y_shape = [2usize, 2, 2];
    let y_strides = [4i64, 2, 1];

    let xv = TensorView::new(
        DevicePtr(x_vals.as_ptr().cast()),
        DataType::Float32,
        &x_shape,
        &x_strides,
        DeviceId::cpu(),
    );
    let bv = TensorView::new(
        DevicePtr(bank_vals.as_ptr().cast()),
        DataType::Uint8,
        &b_shape,
        &b_strides,
        DeviceId::cpu(),
    );
    let rv = TensorView::new(
        DevicePtr(route_vals.as_ptr().cast()),
        DataType::Int64,
        &r_shape,
        &r_strides,
        DeviceId::cpu(),
    );

    let expected = reference(&k, &[xv, bv, rv]);

    // 1. Direct contiguous write into genuinely uninitialized `MaybeUninit<f32>`.
    let mut y_uninit = vec![MaybeUninit::<f32>::uninit(); 8];
    let y_mut = TensorMut::new(
        DevicePtrMut(y_uninit.as_mut_ptr().cast()),
        DataType::Float32,
        &y_shape,
        &y_strides,
        DeviceId::cpu(),
    );
    k.execute_prepared(&[xv, bv, rv], &mut [y_mut]).unwrap();
    let got: Vec<f32> = y_uninit
        .into_iter()
        .map(|s| unsafe { s.assume_init() })
        .collect();
    assert_eq!(bits(got), bits(expected));

    // 2. Reversed outer-stride `X` (`strides = [-64, 1]`, origin at row 1) whose
    //    earlier row 0 overlaps `y[0]`: `view_may_overlap_output` must detect the
    //    negative-stride overlap and stage instead of corrupting row 0 before reading it.
    let mut shared = vec![0.0f32; 128];
    shared[..64].copy_from_slice(&x_vals[64..128]); // logical row 1 (stored at [0..64])
    shared[64..128].copy_from_slice(&x_vals[..64]); // logical row 0 (stored at [64..128])
    let x_rev_strides = [-64i64, 1];
    let x_rev_ref = TensorView::new(
        DevicePtr(unsafe { shared.as_ptr().add(64) }.cast()),
        DataType::Float32,
        &x_shape,
        &x_rev_strides,
        DeviceId::cpu(),
    );
    let expected_rev = reference(&k, &[x_rev_ref, bv, rv]);

    let shared_ptr = shared.as_mut_ptr();
    let x_rev = TensorView::new(
        DevicePtr(unsafe { shared_ptr.add(64) }.cast()),
        DataType::Float32,
        &x_shape,
        &x_rev_strides,
        DeviceId::cpu(),
    );
    // Place output `y` inside `[0..8]`, which overlaps logical row 1 (`[0..64]`)
    // even though `x_rev.data_ptr()` starts at offset 64!
    let y_alias = TensorMut::new(
        DevicePtrMut(shared_ptr.cast()),
        DataType::Float32,
        &y_shape,
        &y_strides,
        DeviceId::cpu(),
    );
    k.execute_prepared(&[x_rev, bv, rv], &mut [y_alias])
        .unwrap();
    assert_eq!(bits(shared[..8].to_vec()), bits(expected_rev));
}
