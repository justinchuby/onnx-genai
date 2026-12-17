use onnx_runtime_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorMut, TensorView, bit_cast::copy_size,
};
use onnx_runtime_ir::{DataType, Node, opset26::bit_cast_target};

use super::check_arity;
use crate::dtype::validate_host_output;

pub struct BitCastFactory;

impl KernelFactory for BitCastFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(BitCastKernel(
            bit_cast_target(node).map_err(EpError::KernelFailed)?,
        )))
    }
}

struct BitCastKernel(DataType);

impl Kernel for BitCastKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("BitCast", inputs, outputs, 1, 1, 1)?;
        let input = &inputs[0];
        let output = &mut outputs[0];
        if !input.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "BitCast: input 0 is on non-host device {:?}; transfer it to CPU first",
                    input.device
                ),
            });
        }
        validate_host_output("BitCast", output)?;
        let bytes = copy_size(input, output, self.0)?;
        if bytes != 0 && !std::ptr::eq(input.data_ptr::<u8>(), output.data_ptr_mut::<u8>()) {
            // Both views cover `bytes` of validated host storage by `copy_size`.
            unsafe { std::ptr::copy(input.data_ptr::<u8>(), output.data_ptr_mut::<u8>(), bytes) };
        }

        Ok(())
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        false
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
    use onnx_runtime_ir::{Attribute, DeviceId, NodeId};

    #[test]
    fn bitcast_copies_raw_payload_at_byte_offset() {
        let bytes = [0xaa_u8, 0x21, 0x03, 0xbb];
        let mut dest = [0xcc_u8; 4];
        let input = TensorView::new(
            DevicePtr(bytes.as_ptr().cast()),
            DataType::Uint4,
            &[3],
            &[1],
            DeviceId::cpu(),
        )
        .with_byte_offset(1);
        let output = TensorMut::new(
            DevicePtrMut(dest.as_mut_ptr().cast()),
            DataType::Float4E2M1,
            &[3],
            &[1],
            DeviceId::cpu(),
        )
        .with_byte_offset(1);
        BitCastKernel(DataType::Float4E2M1)
            .execute(&[input], &mut [output])
            .unwrap();
        assert_eq!(dest, [0xcc, 0x21, 0x03, 0xcc]);
    }

    #[test]
    fn bitcast_rejects_bad_target_even_if_i64_truncation_would_be_valid() {
        for attr in [
            None,
            Some(Attribute::Int(1_i64 << 32 | 1)),
            Some(Attribute::Int(8)),
            Some(Attribute::Float(1.0)),
        ] {
            let mut node = Node::new(NodeId(0), "BitCast", vec![], vec![]);
            if let Some(attr) = attr {
                node.attributes.insert("to".into(), attr);
            }
            assert!(BitCastFactory.create(&node, &[]).is_err());
        }
    }

    #[test]
    fn bitcast_rejects_non_host_and_handles_uninit_and_overlap_miri() {
        use std::mem::MaybeUninit;

        let src = [1.0f32, -2.5f32];
        let mut uninit = [MaybeUninit::<u32>::uninit(); 2];
        let in_v = TensorView::new(
            DevicePtr(src.as_ptr().cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        let mut out_v = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Uint32,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        BitCastKernel(DataType::Uint32)
            .execute(&[in_v], std::slice::from_mut(&mut out_v))
            .unwrap();
        assert_eq!(
            [unsafe { uninit[0].assume_init() }, unsafe {
                uninit[1].assume_init()
            }],
            [1.0f32.to_bits(), (-2.5f32).to_bits()]
        );

        // Exact-in-place no-op and shifted overlap.
        let mut buf = [0x1122_3344u32, 0x5566_7788u32, 0];
        let base = buf.as_mut_ptr();
        let ov_in = TensorView::new(
            DevicePtr(base.cast()),
            DataType::Uint32,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        let mut ov_out = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Int32,
            &[2],
            &[1],
            DeviceId::cpu(),
        )
        .with_byte_offset(4);
        BitCastKernel(DataType::Int32)
            .execute(&[ov_in], std::slice::from_mut(&mut ov_out))
            .unwrap();
        assert_eq!(buf, [0x1122_3344, 0x1122_3344, 0x5566_7788]);

        // Reject GPU input/output cleanly.
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cuda(0),
        );
        assert!(
            BitCastKernel(DataType::Uint32)
                .execute(&[gpu_in], std::slice::from_mut(&mut out_v))
                .is_err()
        );
    }
}
