//! Borrow eligibility must be safe even before a candidate actually executes.
use super::*;
use onnx_runtime_ep_api::DevicePtr;
use onnx_runtime_ir::DeviceId;

#[test]
fn float_borrow_rejects_unaligned_origins_including_byte_offsets() {
    let backing = [0u32; 8];
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let shape = [2];
        let strides = [1];
        let base = DevicePtr(backing.as_ptr().cast());
        let direct = TensorView::new(
            DevicePtr(base.0.cast::<u8>().wrapping_add(1).cast()),
            dtype,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let offset =
            TensorView::new(base, dtype, &shape, &strides, DeviceId::cpu()).with_byte_offset(1);
        assert!(borrowed_scales(&direct).is_none());
        assert!(borrowed_scales(&offset).is_none());
        assert!(
            borrowed_scales(&TensorView::new(
                base,
                dtype,
                &shape,
                &strides,
                DeviceId::cpu()
            ))
            .is_some()
        );
    }
    assert_eq!(backing, [0; 8]);
}

#[test]
fn empty_and_absent_borrows_never_form_a_slice_from_the_caller_pointer() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let shape = [0];
        let strides = [1];
        let view = TensorView::new(
            DevicePtr(std::ptr::null()),
            dtype,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        // Null origins denote absent inputs in the EP ABI, even with a zero
        // dimension. They must be declined rather than forming a typed slice.
        assert!(borrowed_scales(&view).is_none());
        // Present empty storage may have an unaligned sentinel. Return our own
        // &[], without forming a slice from this non-dereferenceable pointer.
        let present = TensorView::new(
            DevicePtr(std::ptr::dangling::<u8>().cast()),
            dtype,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let values = borrowed_scales(&present).expect("present empty typed borrow");
        let len = match values {
            BorrowedScales::F32(v) => v.len(),
            BorrowedScales::F16(v) => v.len(),
            BorrowedScales::Bf16(v) => v.len(),
        };
        assert_eq!(len, 0);
    }
}

#[test]
fn malformed_borrow_geometry_declines_without_reading_backing() {
    let shape = [2];
    let strides = [1];
    let overflow = TensorView::new(
        DevicePtr((usize::MAX - 3) as *const _),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    assert!(borrowed_scales(&overflow).is_none());
    let empty_shape = [0];
    let empty_overflow = TensorView::new(
        DevicePtr((usize::MAX - 3) as *const _),
        DataType::Float32,
        &empty_shape,
        &strides,
        DeviceId::cpu(),
    )
    .with_byte_offset(8);
    assert!(borrowed_scales(&empty_overflow).is_none());
    let backing = [1u32; 2];
    let wrong_dtype = TensorView::new(
        DevicePtr(backing.as_ptr().cast()),
        DataType::Uint32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    assert!(contiguous_host_slice::<f32>(&wrong_dtype).is_none());
}
