use super::*;
use onnx_runtime_ir::dequantize_packed::Format;

use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
use onnx_runtime_ir::{Attribute, DeviceId, NodeId};

fn kernel(dtype: DataType, rows: usize, width: usize) -> PackedGatherKernel {
    let mut node = Node::new(NodeId(0), "DequantizePackedGather", vec![], vec![]);
    node.attributes
        .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
    node.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![rows as i64, width as i64]),
    );
    node.attributes.insert(
        "output_dtype".into(),
        Attribute::Int(dtype.to_onnx() as i64),
    );
    PackedGatherKernel {
        metadata: Metadata::from_node(&node).unwrap(),
        batch_dims: 0,
    }
}

fn requirement(
    kernel: &PackedGatherKernel,
    inputs: &[TensorView],
    output: &TensorMut,
) -> WorkspaceRequirement {
    let WorkspaceExecutionPreparation::Ready(req) = kernel
        .workspace_requirement_for_execution(
            inputs,
            std::slice::from_ref(output),
            &[],
            &[],
            Some(WorkspacePreparation::Deferred),
        )
        .unwrap()
    else {
        panic!("expected complete workspace");
    };
    req
}

fn run(kernel: &PackedGatherKernel, inputs: &[TensorView], output: &mut TensorMut) {
    let req = requirement(kernel, inputs, output);
    let mut scratch = vec![0u128; (req.capacity.minimum() as usize).div_ceil(16)];
    let view = WorkspaceView::new(
        DevicePtrMut(scratch.as_mut_ptr().cast()),
        req.capacity.minimum() as usize,
    );
    kernel
        .execute_in_context(
            inputs,
            std::slice::from_mut(output),
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(view), None),
        )
        .unwrap();
}

#[test]
fn all_output_types_preserve_direct_and_overlapping_gathers() {
    for dtype in [
        DataType::Float32,
        DataType::Float64,
        DataType::Float16,
        DataType::BFloat16,
    ] {
        let kernel = kernel(dtype, 3, 32);
        let mut packed = [0u8; 102];
        for (row, block) in packed.chunks_exact_mut(34).enumerate() {
            block[..2].copy_from_slice(&half::f16::from_f32(0.25).to_ne_bytes());
            for (lane, value) in block[2..].iter_mut().enumerate() {
                *value = (row * 32 + lane) as u8;
            }
        }
        let raw_indices = [-1i64, 0, 1];
        // Reversed indices exercise negative strides and byte offset.
        let mut indices = TensorView::new(
            DevicePtr(raw_indices.as_ptr().cast()),
            DataType::Int64,
            &[3],
            &[-1],
            DeviceId::cpu(),
        );
        indices.byte_offset = 16;
        let source = TensorView::new(
            DevicePtr(packed.as_ptr().cast()),
            DataType::Uint8,
            &[102],
            &[1],
            DeviceId::cpu(),
        );
        let bytes = 96 * dtype.byte_size();
        let mut expected = vec![0u64; bytes.div_ceil(8)];
        let mut output = TensorMut::new(
            DevicePtrMut(expected.as_mut_ptr().cast()),
            dtype,
            &[3, 32],
            &[32, 1],
            DeviceId::cpu(),
        );
        let req = requirement(&kernel, &[source, indices], &output);
        assert_eq!(req.capacity.minimum(), 3 * size_of::<usize>() as u64);
        run(&kernel, &[source, indices], &mut output);
        let expected =
            unsafe { std::slice::from_raw_parts(expected.as_ptr().cast::<u8>(), bytes) }.to_vec();
        // Independent oracle for nontrivial row order [1,0,2].
        let mut values = [0f32; 32];
        for (out_row, source_row) in [1, 0, 2].into_iter().enumerate() {
            decoder(Format::Q8_0)(&packed[source_row * 34..source_row * 34 + 34], &mut values);
            let mut oracle = vec![MaybeUninit::uninit(); 32 * dtype.byte_size()];
            write_values(dtype, &values, &mut oracle);
            let oracle =
                unsafe { std::slice::from_raw_parts(oracle.as_ptr().cast::<u8>(), oracle.len()) };
            assert_eq!(
                &expected[out_row * oracle.len()..(out_row + 1) * oracle.len()],
                oracle
            );
        }
        for (source_offset, output_offset) in [(16, 16), (16, 24), (24, 16)] {
            let mut backing = vec![0xababababababababu64; (bytes + 160).div_ceil(8)];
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
                &[102],
                &[1],
                DeviceId::cpu(),
            );
            let source = source.with_byte_offset(source_offset);
            let mut output = TensorMut::new(
                DevicePtrMut(base.cast()),
                dtype,
                &[3, 32],
                &[32, 1],
                DeviceId::cpu(),
            );
            output.byte_offset = output_offset;
            let before = unsafe { std::slice::from_raw_parts(base, backing.len() * 8) }.to_vec();
            let req = requirement(&kernel, &[source, indices], &output);
            assert_eq!(
                req.capacity.minimum(),
                (3 * size_of::<usize>() + bytes) as u64
            );
            run(&kernel, &[source, indices], &mut output);
            let after = unsafe { std::slice::from_raw_parts(base, backing.len() * 8) };
            assert_eq!(&after[output_offset..output_offset + bytes], expected);
            assert_eq!(&after[..output_offset], &before[..output_offset]);
            assert_eq!(
                &after[output_offset + bytes..],
                &before[output_offset + bytes..]
            );
        }
    }
}

#[test]
fn refuses_short_workspace_and_invalid_last_index_before_packed_read() {
    let kernel = kernel(DataType::Float32, 3, 32);
    let packed = TensorView::new(
        DevicePtr(0x1000usize as *const _),
        DataType::Uint8,
        &[102],
        &[1],
        DeviceId::cpu(),
    );
    let indices_data = [0i32, -1, 3];
    let indices = TensorView::new(
        DevicePtr(indices_data.as_ptr().cast()),
        DataType::Int32,
        &[3],
        &[1],
        DeviceId::cpu(),
    );
    let mut output_data = [123f32; 96];
    let mut output = TensorMut::new(
        DevicePtrMut(output_data.as_mut_ptr().cast()),
        DataType::Float32,
        &[3, 32],
        &[32, 1],
        DeviceId::cpu(),
    );
    let req = requirement(&kernel, &[packed, indices], &output);
    let mut scratch = [0xababababababababu64; 3];
    let short = WorkspaceView::new(
        DevicePtrMut(scratch.as_mut_ptr().cast()),
        req.capacity.minimum() as usize - 1,
    );
    let error = kernel
        .execute_in_context(
            &[packed, indices],
            std::slice::from_mut(&mut output),
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(short), None),
        )
        .unwrap_err();
    assert!(error.to_string().contains("workspace"), "{error}");
    assert_eq!(scratch, [0xabababababababab; 3]);
    let full = WorkspaceView::new(
        DevicePtrMut(scratch.as_mut_ptr().cast()),
        req.capacity.minimum() as usize,
    );
    let error = kernel
        .execute_in_context(
            &[packed, indices],
            std::slice::from_mut(&mut output),
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(full), None),
        )
        .unwrap_err();
    assert!(
        error.to_string().contains("index 3 is out of range"),
        "{error}"
    );
    assert_eq!(output_data, [123.; 96]);
    assert!(normalize_index(i64::MIN, 3).is_err());
}

#[test]
fn scalar_empty_and_zero_width_keep_index_semantics() {
    let packed = [0u8; 102];
    let value = -1i64;
    let scalar = TensorView::new(
        DevicePtr((&value as *const i64).cast()),
        DataType::Int64,
        &[],
        &[],
        DeviceId::cpu(),
    );
    let source = TensorView::new(
        DevicePtr(packed.as_ptr().cast()),
        DataType::Uint8,
        &[102],
        &[1],
        DeviceId::cpu(),
    );
    let kernel_nonempty = kernel(DataType::Float32, 3, 32);
    let mut y = [123f32; 32];
    let mut output = TensorMut::new(
        DevicePtrMut(y.as_mut_ptr().cast()),
        DataType::Float32,
        &[32],
        &[1],
        DeviceId::cpu(),
    );
    run(&kernel_nonempty, &[source, scalar], &mut output);
    assert_eq!(y, [0.; 32]);
    let empty_indices = TensorView::new(
        DevicePtr(std::ptr::NonNull::<u64>::dangling().as_ptr().cast()),
        DataType::Int64,
        &[0],
        &[1],
        DeviceId::cpu(),
    );
    let mut empty_output = TensorMut::new(
        DevicePtrMut(std::ptr::NonNull::<u64>::dangling().as_ptr().cast()),
        DataType::Float32,
        &[0, 32],
        &[32, 1],
        DeviceId::cpu(),
    );
    assert_eq!(
        requirement(&kernel_nonempty, &[source, empty_indices], &empty_output)
            .capacity
            .minimum(),
        0
    );
    kernel_nonempty
        .execute_in_context(
            &[source, empty_indices],
            std::slice::from_mut(&mut empty_output),
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
    let zero_width = kernel(DataType::Float32, 3, 0);
    let empty_source = TensorView::new(
        DevicePtr(std::ptr::NonNull::<u64>::dangling().as_ptr().cast()),
        DataType::Uint8,
        &[0],
        &[1],
        DeviceId::cpu(),
    );
    let mut empty_output = TensorMut::new(
        DevicePtrMut(std::ptr::NonNull::<u64>::dangling().as_ptr().cast()),
        DataType::Float32,
        &[0],
        &[1],
        DeviceId::cpu(),
    );
    run(&zero_width, &[empty_source, scalar], &mut empty_output);
    let bad = i64::MIN;
    let scalar = TensorView::new(
        DevicePtr((&bad as *const i64).cast()),
        DataType::Int64,
        &[],
        &[],
        DeviceId::cpu(),
    );
    let mut scratch = [0u128; 1];
    let view = WorkspaceView::new(DevicePtrMut(scratch.as_mut_ptr().cast()), 16);
    assert!(
        zero_width
            .execute_in_context(
                &[empty_source, scalar],
                std::slice::from_mut(&mut empty_output),
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(view), None)
            )
            .unwrap_err()
            .to_string()
            .contains("out of range")
    );
}

#[test]
fn indices_may_share_output_and_live_origins_refine_cached_requirements() {
    let kernel = kernel(DataType::Float32, 3, 32);
    let packed = [0u8; 102];
    let source = TensorView::new(
        DevicePtr(packed.as_ptr().cast()),
        DataType::Uint8,
        &[102],
        &[1],
        DeviceId::cpu(),
    );
    let mut backing = [0xababababababababu64; 48];
    let ptr = backing.as_mut_ptr();
    unsafe {
        ptr.cast::<i64>().write(-1);
        ptr.cast::<i64>().add(1).write(1);
        ptr.cast::<i64>().add(2).write(0);
    }
    let indices = TensorView::new(
        DevicePtr(ptr.cast()),
        DataType::Int64,
        &[3],
        &[1],
        DeviceId::cpu(),
    );
    let mut output = TensorMut::new(
        DevicePtrMut(ptr.cast()),
        DataType::Float32,
        &[3, 32],
        &[32, 1],
        DeviceId::cpu(),
    );
    let direct = requirement(&kernel, &[source, indices], &output);
    assert_eq!(direct.capacity.minimum(), 3 * size_of::<usize>() as u64);
    run(&kernel, &[source, indices], &mut output);
    assert!(backing.iter().all(|&v| v == 0));
    // Same metadata and stale cached Ready: changed origins still need staging.
    let alias = TensorView::new(
        DevicePtr(ptr.cast()),
        DataType::Uint8,
        &[102],
        &[1],
        DeviceId::cpu(),
    );
    let requirement = kernel
        .workspace_requirement_for_execution(
            &[alias, indices],
            &[output],
            &[],
            &[],
            Some(WorkspacePreparation::Ready(direct)),
        )
        .unwrap()
        .require_ready()
        .unwrap();
    assert_eq!(
        requirement.capacity.minimum(),
        direct.capacity.minimum() + 384
    );
}

#[test]
fn normalizes_negative_indices() {
    assert_eq!(normalize_index(-1, 3).unwrap(), 2);
    assert!(normalize_index(-4, 3).is_err());
}

#[test]
fn all_formats_have_a_decoder() {
    let formats = [
        Format::Q4_0,
        Format::Q4_1,
        Format::Q5_0,
        Format::Q5_1,
        Format::Q8_0,
        Format::Q8_1,
        Format::Q2K,
        Format::Q3K,
        Format::Q4K,
        Format::Q5K,
        Format::Q6K,
        Format::Q8K,
        Format::Iq2Xxs,
        Format::Iq2Xs,
        Format::Iq3Xxs,
        Format::Iq1S,
        Format::Iq4Nl,
        Format::Iq3S,
        Format::Iq2S,
        Format::Iq4Xs,
        Format::Iq1M,
        Format::Tq1_0,
        Format::Tq2_0,
        Format::Mxfp4,
        Format::Nvfp4,
        Format::Q1_0,
        Format::Q2_0,
    ];
    for format in formats {
        let _ = decoder(format);
    }
}
