use super::*;
use crate::kernels::testutil::PreparedTestKernel;
use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
use onnx_runtime_ir::{Attribute, DeviceId, NodeId};

fn kernel(format: Format, dtype: DataType, rows: usize) -> PackedKernel {
    let mut node = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
    node.attributes.insert(
        "format".into(),
        Attribute::String(format.name().as_bytes().to_vec()),
    );
    node.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![rows as i64, format.block().0 as i64]),
    );
    node.attributes.insert(
        "output_dtype".into(),
        Attribute::Int(i64::from(dtype.to_onnx())),
    );
    PackedKernel(Metadata::from_node(&node).unwrap())
}

fn requirement(
    kernel: &PackedKernel,
    input: TensorView,
    output: &TensorMut,
    cached: WorkspacePreparation,
) -> WorkspaceRequirement {
    kernel
        .workspace_requirement_for_execution(
            &[input],
            std::slice::from_ref(output),
            &[],
            &[],
            Some(cached),
        )
        .unwrap()
        .require_ready()
        .unwrap()
}

#[test]
fn every_format_and_output_dtype_preserves_direct_and_overlapping_decode() {
    for &format in Format::ALL {
        for dtype in [
            DataType::Float32,
            DataType::Float64,
            DataType::Float16,
            DataType::BFloat16,
        ] {
            let kernel = kernel(format, dtype, 2);
            let packed: Vec<u8> = (0..kernel.0.packed_bytes())
                .map(|i| (i.wrapping_mul(37).wrapping_add(11) % 256) as u8)
                .collect();
            let source_shape = [packed.len()];
            let source = TensorView::new(
                DevicePtr(packed.as_ptr().cast()),
                DataType::Uint8,
                &source_shape,
                &[1],
                DeviceId::cpu(),
            );
            let strides = [format.block().0 as i64, 1];
            let bytes = kernel.0.output_bytes();
            let mut reference = vec![0u64; bytes.div_ceil(8)];
            let mut output = TensorMut::new(
                DevicePtrMut(reference.as_mut_ptr().cast()),
                dtype,
                kernel.0.shape(),
                &strides,
                DeviceId::cpu(),
            );
            let direct = requirement(&kernel, source, &output, WorkspacePreparation::Deferred);
            assert_eq!(direct.capacity.minimum(), 0);
            // Disjoint storage needs neither admission nor output copying.
            kernel
                .execute_in_context(
                    &[source],
                    std::slice::from_mut(&mut output),
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
                )
                .unwrap();
            let reference =
                unsafe { std::slice::from_raw_parts(reference.as_ptr().cast::<u8>(), bytes) }
                    .to_vec();
            // Keep `output_offset` 8-byte aligned (32 or 40) while guaranteeing
            // genuine byte overlap in both directions even for compact formats
            // such as `F8E4M3` whose 2-row packed payload is only 2 bytes.
            let src_before_out = if packed.len() > 8 {
                32
            } else {
                40 - (packed.len() / 2).max(1)
            };
            let src_after_out = if bytes > 8 {
                40
            } else {
                32 + (bytes / 2).max(1)
            };
            for (source_offset, output_offset) in
                [(32, 32), (src_before_out, 40), (src_after_out, 32)]
            {
                let mut backing =
                    vec![0xababababababababu64; (bytes + packed.len() + 128).div_ceil(8)];
                let base = backing.as_mut_ptr().cast::<u8>();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        packed.as_ptr(),
                        base.add(source_offset),
                        packed.len(),
                    );
                }
                let source = TensorView::new(
                    DevicePtr(base.cast()),
                    DataType::Uint8,
                    &source_shape,
                    &[1],
                    DeviceId::cpu(),
                )
                .with_byte_offset(source_offset);
                let mut output = TensorMut::new(
                    DevicePtrMut(base.cast()),
                    dtype,
                    kernel.0.shape(),
                    &strides,
                    DeviceId::cpu(),
                );
                output.byte_offset = output_offset;
                // Cached disjoint Ready must never hide a changed aliasing origin.
                let req = requirement(
                    &kernel,
                    source,
                    &output,
                    WorkspacePreparation::Ready(direct),
                );
                assert_eq!(req.capacity.minimum(), bytes as u64);
                let before =
                    unsafe { std::slice::from_raw_parts(base, backing.len() * 8) }.to_vec();
                kernel
                    .execute_prepared(&[source], std::slice::from_mut(&mut output))
                    .unwrap();
                let after = unsafe { std::slice::from_raw_parts(base, backing.len() * 8) };
                assert_eq!(
                    &after[output_offset..output_offset + bytes],
                    reference,
                    "{} {dtype:?}",
                    format.name()
                );
                assert_eq!(&after[..output_offset], &before[..output_offset]);
                assert_eq!(
                    &after[output_offset + bytes..],
                    &before[output_offset + bytes..]
                );
            }
        }
    }
}

#[test]
fn q8_decode_keeps_values_and_float_encoding() {
    for dtype in [
        DataType::Float32,
        DataType::Float64,
        DataType::Float16,
        DataType::BFloat16,
    ] {
        let kernel = kernel(Format::Q8_0, dtype, 1);
        let mut packed = [0u8; 34];
        packed[..2].copy_from_slice(&half::f16::from_f32(0.5).to_ne_bytes());
        for (i, byte) in packed[2..].iter_mut().enumerate() {
            *byte = (i as i8 - 16) as u8;
        }
        let source = TensorView::new(
            DevicePtr(packed.as_ptr().cast()),
            DataType::Uint8,
            &[34],
            &[1],
            DeviceId::cpu(),
        );
        let mut output = [0u64; 32];
        let mut view = TensorMut::new(
            DevicePtrMut(output.as_mut_ptr().cast()),
            dtype,
            &[1, 32],
            &[32, 1],
            DeviceId::cpu(),
        );
        kernel
            .execute_in_context(
                &[source],
                std::slice::from_mut(&mut view),
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
            )
            .unwrap();
        let bytes = unsafe {
            std::slice::from_raw_parts(output.as_ptr().cast::<u8>(), kernel.0.output_bytes())
        };
        for (i, lane) in bytes.chunks_exact(dtype.byte_size()).enumerate() {
            let expected = (i as f32 - 16.) * 0.5;
            let actual = match dtype {
                DataType::Float32 => f32::from_ne_bytes(lane.try_into().unwrap()) as f64,
                DataType::Float64 => f64::from_ne_bytes(lane.try_into().unwrap()),
                DataType::Float16 => {
                    f64::from(half::f16::from_ne_bytes(lane.try_into().unwrap()).to_f32())
                }
                DataType::BFloat16 => {
                    f64::from(half::bf16::from_ne_bytes(lane.try_into().unwrap()).to_f32())
                }
                _ => unreachable!(),
            };
            assert_eq!(actual, f64::from(expected));
        }
    }
}

#[test]
fn short_overlap_workspace_refuses_before_any_payload_or_scratch_write() {
    let kernel = kernel(Format::Q8_0, DataType::Float32, 1);
    let source = TensorView::new(
        DevicePtr(0x1000usize as *const _),
        DataType::Uint8,
        &[34],
        &[1],
        DeviceId::cpu(),
    );
    let output = TensorMut::new(
        DevicePtrMut(0x1000usize as *mut _),
        DataType::Float32,
        &[1, 32],
        &[32, 1],
        DeviceId::cpu(),
    );
    let mut scratch = [0xababababababababu64; 16];
    let req = requirement(&kernel, source, &output, WorkspacePreparation::Deferred);
    let short = WorkspaceView::new(
        DevicePtrMut(scratch.as_mut_ptr().cast()),
        req.capacity.minimum() as usize - 1,
    );
    let error = kernel
        .execute_in_context(
            &[source],
            &mut [output],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(short), None),
        )
        .unwrap_err();
    assert!(
        error.to_string().contains("DequantizePacked") && error.to_string().contains("workspace"),
        "{error}"
    );
    assert_eq!(scratch, [0xabababababababab; 16]);
}

#[test]
fn empty_decode_validates_descriptors_and_address_overflow_fails_closed() {
    let empty = kernel(Format::Q8_0, DataType::Float32, 0);
    let ptr = std::ptr::NonNull::<u64>::dangling().as_ptr();
    let source = TensorView::new(
        DevicePtr(ptr.cast()),
        DataType::Uint8,
        &[0],
        &[1],
        DeviceId::cpu(),
    );
    let mut output = TensorMut::new(
        DevicePtrMut(ptr.cast()),
        DataType::Float32,
        &[0, 32],
        &[32, 1],
        DeviceId::cpu(),
    );
    empty
        .execute_in_context(
            &[source],
            std::slice::from_mut(&mut output),
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
    output.strides = &[1];
    assert!(
        empty
            .execute_in_context(
                &[source],
                std::slice::from_mut(&mut output),
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None)
            )
            .is_err()
    );
    let kernel = kernel(Format::Q8_0, DataType::Float32, 1);
    let source = TensorView::new(
        DevicePtr((usize::MAX - 7) as *const _),
        DataType::Uint8,
        &[34],
        &[1],
        DeviceId::cpu(),
    );
    let mut output = [0f32; 32];
    let output = TensorMut::new(
        DevicePtrMut(output.as_mut_ptr().cast()),
        DataType::Float32,
        &[1, 32],
        &[32, 1],
        DeviceId::cpu(),
    );
    let error = kernel
        .workspace_requirement_for_execution(&[source], &[output], &[], &[], None)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("packed input buffer extent overflows"),
        "{error}"
    );
}
