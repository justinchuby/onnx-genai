//! Borrow raw half bits only after proving the physical layout and Host origin.
use super::*;

/// Planning predicate only: payload borrowers must still validate the complete
/// descriptor through `contiguous` or `column_major` before forming a slice.
pub(super) fn aligned_host(view: &TensorView<'_>) -> bool {
    matches!(view.dtype, DataType::Float16 | DataType::BFloat16)
        && view.device.is_host_accessible()
        && view.data_ptr::<u16>().is_aligned()
}

pub(super) fn contiguous<'a>(op: &str, view: &'a TensorView<'_>) -> Result<Option<&'a [u16]>> {
    borrow(op, view, view.is_contiguous())
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(super) fn column_major<'a>(op: &str, view: &'a TensorView<'_>) -> Result<Option<&'a [u16]>> {
    let dense_columns = view.shape.len() == 2
        && view.strides.len() == 2
        && view.strides[0] == 1
        && i64::try_from(view.shape[0]).ok() == Some(view.strides[1]);
    borrow(op, view, dense_columns)
}

fn borrow<'a>(
    op: &str,
    view: &'a TensorView<'_>,
    dense_physical: bool,
) -> Result<Option<&'a [u16]>> {
    crate::dtype::validate_f32_widen_input(op, view)?;
    if !dense_physical || !aligned_host(view) {
        return Ok(None);
    }
    let count = view.numel();
    let layout = std::alloc::Layout::array::<u16>(count).map_err(|_| EpError::KernelFailed(format!(
        "{op}: half storage shape {:?} exceeds addressable u16 slice storage; reduce tensor dimensions", view.shape
    )))?;
    let base = view.data.0 as usize;
    let origin = base.checked_add(view.byte_offset).ok_or_else(|| EpError::KernelFailed(format!(
        "{op}: half storage byte_offset {} overflows its origin address; bind a valid Host tensor", view.byte_offset
    )))?;
    origin.checked_add(layout.size()).ok_or_else(|| EpError::KernelFailed(format!(
        "{op}: half storage span of {} bytes overflows the Host address range; bind a complete valid allocation", layout.size()
    )))?;
    // SAFETY: descriptor validation proves count/dtype; the selected physical
    // layout covers exactly count adjacent u16 values. Host origin, alignment,
    // slice addressability and address arithmetic were checked above. As for
    // every TensorView, the importing owner guarantees live allocation bounds.
    Ok(Some(unsafe {
        std::slice::from_raw_parts(view.data_ptr::<u16>(), count)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::{DeviceId, DevicePtr};

    #[test]
    fn half_borrow_preserves_raw_bits_and_declines_unaligned_origins() {
        let bits = [0x0000u16, 0x8000, 0x7fff, 0xffff];
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let shape = [2, 2];
            let strides = [2, 1];
            let view = TensorView::new(
                DevicePtr(bits.as_ptr().cast()),
                dtype,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            assert_eq!(
                contiguous("half borrow fixture", &view).unwrap().unwrap(),
                &bits
            );
            let mut storage = [0u16; 5];
            // SAFETY: eight bytes after the odd origin fit this allocation.
            let origin = unsafe { storage.as_mut_ptr().cast::<u8>().add(1) };
            unsafe {
                std::ptr::copy_nonoverlapping(bits.as_ptr().cast::<u8>(), origin, 8);
            }
            let mut unaligned = view;
            unaligned.data = DevicePtr(origin.cast());
            assert!(!aligned_host(&unaligned));
            assert!(
                contiguous("half borrow fixture", &unaligned)
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn half_borrow_rejects_device_and_unrepresentable_spans_without_payload_reads() {
        let shape = [2, 2];
        let strides = [2, 1];
        let mut view = TensorView::new(
            DevicePtr(4usize as *const std::ffi::c_void),
            DataType::Float16,
            &shape,
            &strides,
            DeviceId::cuda(0),
        );
        assert!(
            contiguous("half device fixture", &view)
                .unwrap_err()
                .to_string()
                .contains("host-accessible")
        );
        view.device = DeviceId::cpu();
        view.data = DevicePtr((usize::MAX - 7) as *const std::ffi::c_void);
        view.byte_offset = 8;
        assert!(
            contiguous("half origin fixture", &view)
                .unwrap_err()
                .to_string()
                .contains("origin address")
        );
        view.byte_offset = 0;
        assert!(
            contiguous("half span fixture", &view)
                .unwrap_err()
                .to_string()
                .contains("address range")
        );
        let huge_shape = [isize::MAX as usize / 2 + 1];
        let huge_strides = [1];
        view.shape = &huge_shape;
        view.strides = &huge_strides;
        assert!(
            contiguous("half extent fixture", &view)
                .unwrap_err()
                .to_string()
                .contains("addressable")
        );
    }

    #[test]
    fn matmul_unaligned_half_views_match_dense_across_decode_prefill_and_constant_layouts() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            for m in [1, 2] {
                for columns in [false, true] {
                    for constant in [false, true] {
                        for slot in 0..2 {
                            let make = |shape: &[usize], values: &[f32]| {
                                if dtype == DataType::Float16 {
                                    Owned::f16(shape, values)
                                } else {
                                    Owned::bf16(shape, values)
                                }
                            };
                            let a_values = &[1., 2., 3., 4.][..m * 2];
                            let a = make(&[m, 2], a_values);
                            let b = make(
                                &[2, 2],
                                if columns {
                                    &[1., 3., 2., 4.]
                                } else {
                                    &[1., 2., 3., 4.]
                                },
                            );
                            let mut inputs = [a.view(), b.view()];
                            let column_strides = [1, 2];
                            if columns {
                                inputs[1].strides = &column_strides;
                            }
                            let source = if slot == 0 { &a.bytes } else { &b.bytes };
                            let mut storage = vec![0u16; source.len().div_ceil(2) + 1];
                            // SAFETY: source bytes fit the shifted live allocation.
                            let origin = unsafe { storage.as_mut_ptr().cast::<u8>().add(1) };
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    source.as_ptr(),
                                    origin,
                                    source.len(),
                                );
                            }
                            inputs[slot].data = DevicePtr(origin.cast());
                            for backend in [CpuBackend::Generic, CpuBackend::from_env().unwrap()] {
                                let mut kernel = MatMulKernel::default();
                                kernel.set_constant_inputs(&[constant, constant]);
                                for _ in 0..2 {
                                    let mut output = Owned::f32(&[m, 2], &vec![93.; m * 2]);
                                    kernel
                                        .execute_with_backend(
                                            &inputs,
                                            &mut [output.view_mut()],
                                            backend,
                                        )
                                        .unwrap();
                                    assert_eq!(
                                        output.to_f32(),
                                        &[7., 10., 15., 22.][..m * 2],
                                        "{dtype:?} M={m} columns={columns} constant={constant} slot={slot} backend={backend:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn matmul_half_device_descriptors_fail_before_output_publication() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            for m in [1, 2] {
                let make = |shape: &[usize], count| {
                    if dtype == DataType::Float16 {
                        Owned::f16(shape, &vec![1.; count])
                    } else {
                        Owned::bf16(shape, &vec![1.; count])
                    }
                };
                let a = make(&[m, 2], m * 2);
                let b = make(&[2, 2], 4);
                for slot in 0..2 {
                    let mut inputs = [a.view(), b.view()];
                    inputs[slot].device = DeviceId::cuda(0);
                    inputs[slot].data = DevicePtr(4usize as *const std::ffi::c_void);
                    for backend in [CpuBackend::Generic, CpuBackend::from_env().unwrap()] {
                        let mut kernel = MatMulKernel::default();
                        kernel.set_constant_inputs(&[true, true]);
                        let mut output = Owned::f32(&[m, 2], &vec![93.; m * 2]);
                        let error = kernel
                            .execute_with_backend(&inputs, &mut [output.view_mut()], backend)
                            .unwrap_err()
                            .to_string();
                        assert!(error.contains("host-accessible"), "{error}");
                        assert_eq!(output.to_f32(), vec![93.; m * 2]);
                    }
                }
            }
        }
    }
}
