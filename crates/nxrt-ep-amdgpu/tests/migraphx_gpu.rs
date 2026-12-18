#![cfg(target_os = "linux")]

use std::path::Path;

use nxrt_ep_amdgpu::{AmdGpuExecutionProvider, ONNX_OPSET};
use nxrt_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider, KernelMatch, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceType, Node, NodeId, TensorLayout, ValueId};

struct TestBuffer<'a> {
    provider: &'a AmdGpuExecutionProvider,
    buffer: Option<nxrt_ep_api::DeviceBuffer>,
}

impl Drop for TestBuffer<'_> {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take()
            && let Err(error) = self.provider.deallocate(buffer)
        {
            eprintln!("AMD GPU test buffer release failed: {error}");
        }
    }
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

#[test]
#[ignore = "requires a visible Linux ROCm GPU and MIGraphX under /opt/rocm"]
fn matmul_binds_caller_owned_device_output() {
    let provider = AmdGpuExecutionProvider::load(Path::new("/opt/rocm/lib"), 0).unwrap();
    assert_eq!(provider.device_type(), DeviceType::Rocm);
    let node = Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    let shapes = [[2, 3], [3, 2]];
    let layouts = [TensorLayout::contiguous(), TensorLayout::contiguous()];
    let symbolic = shapes.map(|shape| shape.map(Into::into).to_vec());
    assert!(matches!(
        provider.supports_op(
            &node,
            ONNX_OPSET,
            &symbolic,
            &[DataType::Float32; 2],
            &layouts
        ),
        KernelMatch::Supported { .. }
    ));
    assert!(matches!(
        provider.supports_op(
            &node,
            ONNX_OPSET,
            &symbolic,
            &[DataType::Int32; 2],
            &layouts
        ),
        KernelMatch::Unsupported { .. }
    ));
    let kernel = provider
        .get_kernel(&node, &shapes.map(Vec::from), ONNX_OPSET)
        .unwrap();
    let input = |values: &[f32]| {
        let host = bytes(values);
        let mut buffer = TestBuffer {
            provider: &provider,
            buffer: Some(provider.allocate(host.len(), 64).unwrap()),
        };
        provider
            .copy_from_host(&host, buffer.buffer.as_mut().unwrap())
            .unwrap();
        buffer
    };
    let a = input(&[1., 2., 3., -4., 5., 6.]);
    let b = input(&[7., 8., 9., 10., 11., -12.]);
    let mut c = input(&[f32::NAN; 4]);
    let device = provider.device_id();
    let a = TensorView::new(
        DevicePtr(a.buffer.as_ref().unwrap().as_ptr()),
        DataType::Float32,
        &[2, 3],
        &[3, 1],
        device,
    );
    let b = TensorView::new(
        DevicePtr(b.buffer.as_ref().unwrap().as_ptr()),
        DataType::Float32,
        &[3, 2],
        &[2, 1],
        device,
    );
    let out = TensorMut::new(
        DevicePtrMut(c.buffer.as_mut().unwrap().as_mut_ptr()),
        DataType::Float32,
        &[2, 2],
        &[2, 1],
        device,
    );
    kernel.execute(&[a, b], &mut [out]).unwrap();
    let mut readback = [0; 16];
    provider
        .copy_to_host(c.buffer.as_ref().unwrap(), &mut readback)
        .unwrap();
    assert_eq!(readback.as_slice(), bytes(&[58., -8., 83., -54.]));
}

#[test]
#[ignore = "requires a visible Linux ROCm GPU and HIPRTC under /opt/rocm"]
fn attention_writes_every_output_lane_with_resident_past() {
    use nxrt_ir::{Attribute, compute_contiguous_strides};

    let provider = AmdGpuExecutionProvider::load(Path::new("/opt/rocm/lib"), 0).unwrap();
    let device = provider.device_id();
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![
            Some(ValueId(0)),
            Some(ValueId(1)),
            Some(ValueId(2)),
            None,
            Some(ValueId(3)),
            Some(ValueId(4)),
        ],
        vec![ValueId(5), ValueId(6), ValueId(7)],
    );
    node.attributes.extend([
        ("is_causal".into(), Attribute::Int(1)),
        ("q_num_heads".into(), Attribute::Int(2)),
        ("kv_num_heads".into(), Attribute::Int(1)),
    ]);
    let widths = 129;
    let shapes = [
        vec![1, 2, 2],
        vec![1, 2, 1],
        vec![1, 2, widths],
        vec![],
        vec![1, 1, 1, 1],
        vec![1, 1, 1, widths],
    ];
    let target_shapes = [
        vec![1, 2, 2 * widths],
        vec![1, 1, 3, 1],
        vec![1, 1, 3, widths],
    ];
    let input_strides = shapes
        .each_ref()
        .map(|shape| compute_contiguous_strides(shape).unwrap());
    let output_strides = target_shapes
        .each_ref()
        .map(|shape| compute_contiguous_strides(shape).unwrap());
    let upload = |values: &[f32]| {
        let host = bytes(values);
        let mut buffer = TestBuffer {
            provider: &provider,
            buffer: Some(provider.allocate(host.len(), 64).unwrap()),
        };
        provider
            .copy_from_host(&host, buffer.buffer.as_mut().unwrap())
            .unwrap();
        buffer
    };
    let q = upload(&[0.; 4]);
    let k = upload(&[11., 13.]);
    let v = upload(&[vec![3.; widths], vec![7.; widths]].concat());
    let pk = upload(&[7.]);
    let pv = upload(&vec![-1.; widths]);
    let mut storage = target_shapes
        .each_ref()
        .map(|shape| upload(&vec![f32::NAN; shape.iter().product()]));
    let input = |slot: usize, buffer: &TestBuffer<'_>| {
        TensorView::new(
            DevicePtr(buffer.buffer.as_ref().unwrap().as_ptr()),
            DataType::Float32,
            &shapes[slot],
            &input_strides[slot],
            device,
        )
    };
    let kernel = provider.get_kernel(&node, &shapes, ONNX_OPSET).unwrap();
    let [y, present_k, present_v] = &mut storage;
    let mut outputs = [y, present_k, present_v]
        .into_iter()
        .enumerate()
        .map(|(slot, buffer)| {
            TensorMut::new(
                DevicePtrMut(buffer.buffer.as_mut().unwrap().as_mut_ptr()),
                DataType::Float32,
                &target_shapes[slot],
                &output_strides[slot],
                device,
            )
        })
        .collect::<Vec<_>>();
    kernel
        .execute(
            &[
                input(0, &q),
                input(1, &k),
                input(2, &v),
                TensorView::absent(DataType::Float32),
                input(4, &pk),
                input(5, &pv),
            ],
            &mut outputs,
        )
        .unwrap();
    let expected = [
        [vec![1.; 2 * widths], vec![3.; 2 * widths]].concat(),
        vec![7., 11., 13.],
        [vec![-1.; widths], vec![3.; widths], vec![7.; widths]].concat(),
    ];
    for (buffer, want) in storage.iter().zip(expected) {
        let mut actual = vec![0; want.len() * 4];
        provider
            .copy_to_host(buffer.buffer.as_ref().unwrap(), &mut actual)
            .unwrap();
        assert_eq!(actual, bytes(&want));
    }
}
