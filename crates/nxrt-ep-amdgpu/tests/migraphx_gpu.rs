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
