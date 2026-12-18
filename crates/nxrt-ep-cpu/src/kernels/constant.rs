//! `Constant`: materialize a compile-time constant tensor from an attribute
//! (`docs/architecture/ORT2.md` §4.4).
//!
//! Handles tensor-valued `value` (including packed numeric tensors) and the
//! numeric `value_float`, `value_floats`, `value_int`, and `value_ints` forms.

#[cfg(test)]
mod tests {
    use crate::kernels::testutil::Owned;
    use nxrt_ep_api::{DevicePtrMut, ExecutionProvider, Kernel, KernelFactory, TensorMut};
    use nxrt_ep_ops::constant::{ConstantFactory, numeric_value};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Node, NodeId, TensorData, compute_contiguous_strides,
    };

    use crate::CpuExecutionProvider;

    fn kernel_from(node: &Node) -> Box<dyn Kernel> {
        ConstantFactory.create(node, &[]).unwrap()
    }

    fn node_with(name: &str, attr: Attribute) -> Node {
        let mut n = Node::new(NodeId(0), "Constant", vec![], vec![]);
        n.attributes.insert(name.to_string(), attr);
        n
    }

    #[test]
    fn tensor_constants_keep_the_ir_payload_owner() {
        for (dtype, bytes) in [
            (DataType::Float32, vec![0; 8]),
            (DataType::Uint4, vec![0x21]),
        ] {
            let tensor = TensorData::from_raw(dtype, vec![2], bytes);
            let node = node_with("value", Attribute::Tensor(tensor.clone()));
            let decoded = numeric_value(&node).unwrap();
            let payload = &decoded.data;
            assert_eq!(payload.as_ptr(), tensor.data.as_ptr());
            drop(node);
            assert_eq!(payload.as_slice(), tensor.data.as_slice());
        }
    }

    #[test]
    fn constant_from_tensor_value() {
        let t = TensorData::from_raw(
            DataType::Float32,
            vec![2, 2],
            [1.0f32, 2.0, 3.0, 4.0]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect(),
        );
        let node = node_with("value", Attribute::Tensor(t));
        let k = kernel_from(&node);
        let mut out = Owned::zeros_f32(&[2, 2]);
        k.execute(&[], &mut [out.view_mut()]).unwrap();
        assert_eq!(out.to_f32(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn constant_from_value_float_scalar() {
        let node = node_with("value_float", Attribute::Float(3.5));
        let k = kernel_from(&node);
        let mut out = Owned::zeros_f32(&[]);
        k.execute(&[], &mut [out.view_mut()]).unwrap();
        assert_eq!(out.to_f32(), vec![3.5]);
    }

    #[test]
    fn constant_from_value_ints() {
        let node = node_with("value_ints", Attribute::Ints(vec![7, 8, 9]));
        let k = kernel_from(&node);
        let mut out = Owned::zeros(DataType::Int64, &[3]);
        k.execute(&[], &mut [out.view_mut()]).unwrap();
        assert_eq!(out.to_i64(), vec![7, 8, 9]);
    }

    #[test]
    fn constant_missing_value_errors() {
        let node = Node::new(NodeId(0), "Constant", vec![], vec![]);
        let k = kernel_from(&node);
        let mut out = Owned::zeros_f32(&[1]);
        assert!(k.execute(&[], &mut [out.view_mut()]).is_err());
    }
    #[test]
    fn constant_tensor_bf16_preserves_raw_bits() {
        let bits = [0x3f80u16, 0x7fc1, 0x8000];
        let bytes = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let node = node_with(
            "value",
            Attribute::Tensor(TensorData::from_raw(DataType::BFloat16, vec![3], bytes)),
        );
        let k = kernel_from(&node);
        let mut out = Owned::zeros(DataType::BFloat16, &[3]);
        k.execute(&[], &mut [out.view_mut()]).unwrap();
        assert_eq!(out.to_u16_bits(), bits);
    }

    #[test]
    fn constant_fp8_tensor_opsets_preserve_exact_storage() {
        let ep = CpuExecutionProvider::new().unwrap();
        let payload = [0x01, 0x7f, 0xff];
        for (opset, dtype) in [
            (19, DataType::Float8E4M3FN),
            (19, DataType::Float8E4M3FNUZ),
            (19, DataType::Float8E5M2),
            (19, DataType::Float8E5M2FNUZ),
            (24, DataType::Float8E8M0),
        ] {
            let shape = [payload.len()];
            let node = node_with(
                "value",
                Attribute::Tensor(TensorData::from_raw(
                    dtype,
                    shape.to_vec(),
                    payload.to_vec(),
                )),
            );
            let claim = ep.supports_op(&node, opset, &[], &[], &[]);
            assert!(claim.is_supported(), "{dtype:?}: {:?}", claim.reason());
            let kernel = ep.get_kernel(&node, &[], opset).unwrap();
            let mut out = Owned::zeros(dtype, &shape);
            kernel.execute(&[], &mut [out.view_mut()]).unwrap();
            assert_eq!(out.bytes, payload, "{dtype:?}");
        }
    }

    #[test]
    fn constant_packed_tensor_opsets_preserve_exact_storage() {
        let ep = CpuExecutionProvider::new().unwrap();
        // First Constant schema admitting each dtype at the pinned ONNX commit.
        let cases: &[(u64, DataType, &[usize], &[u8])] = &[
            (21, DataType::Int4, &[3], &[0x78, 0x0f]),
            (21, DataType::Uint4, &[], &[0x0b]),
            (23, DataType::Float4E2M1, &[1, 3], &[0x95, 0x02]),
            (25, DataType::Int2, &[5], &[0xe4, 0x03]),
            (25, DataType::Uint2, &[0, 3], &[]),
        ];
        for &(opset, dtype, shape, payload) in cases {
            let node = node_with(
                "value",
                Attribute::Tensor(TensorData::from_raw(
                    dtype,
                    shape.to_vec(),
                    payload.to_vec(),
                )),
            );
            // Direct provider dispatch: the optimizer would fold this node.
            let claim = ep.supports_op(&node, opset, &[], &[], &[]);
            assert!(claim.is_supported(), "{dtype:?}: {:?}", claim.reason());
            let kernel = ep.get_kernel(&node, &[], opset).unwrap();
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut storage = vec![0xA5u8; payload.len() + 2];
            let out = TensorMut::new(
                DevicePtrMut(storage.as_mut_ptr().cast()),
                dtype,
                shape,
                &strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(1);
            kernel.execute(&[], &mut [out]).unwrap();
            assert_eq!(storage[0], 0xA5, "{dtype:?}: prefix overwritten");
            assert_eq!(&storage[1..storage.len() - 1], payload, "{dtype:?}");
            assert_eq!(
                storage[storage.len() - 1],
                0xA5,
                "{dtype:?}: suffix overwritten"
            );
        }
    }

    #[test]
    fn constant_packed_tensor_rejects_mismatched_output_or_storage() {
        type RejectedOutputCase<'a> = (DataType, &'a [usize], &'a [i64], &'a [u8], &'a str);
        let cases: &[RejectedOutputCase<'_>] = &[
            (
                DataType::Uint4,
                &[3],
                &[1],
                &[0x78, 0x0f],
                "output declares",
            ),
            (DataType::Int4, &[4], &[1], &[0x78, 0x0f], "output declares"),
            (
                DataType::Int4,
                &[3],
                &[2],
                &[0x78, 0x0f],
                "contiguous row-major",
            ),
            (DataType::Int4, &[3], &[1], &[0x78], "expected 2"),
        ];
        for &(dtype, shape, strides, payload, expected_error) in cases {
            let node = node_with(
                "value",
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Int4,
                    vec![3],
                    payload.to_vec(),
                )),
            );
            let kernel = kernel_from(&node);
            let mut storage = [0xA5u8; 3];
            let out = TensorMut::new(
                DevicePtrMut(storage.as_mut_ptr().cast()),
                dtype,
                shape,
                strides,
                DeviceId::cpu(),
            );
            let err = kernel.execute(&[], &mut [out]).unwrap_err().to_string();
            assert!(err.contains(expected_error), "{err}");
            assert_eq!(storage, [0xA5; 3]);
        }
    }

    #[test]
    fn constant_host_validation_uninit_and_dtype_shape_guard_miri() {
        use std::mem::MaybeUninit;

        let node = node_with("value_floats", Attribute::Floats(vec![1.5, -2.5, 4.0]));
        let k = kernel_from(&node);
        assert!(!k.uses_workspace());

        // Direct write into MaybeUninit<f32> output.
        let mut uninit = [MaybeUninit::<f32>::uninit(); 3];
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &[3],
            &[1],
            DeviceId::cpu(),
        );
        k.execute(&[], std::slice::from_mut(&mut ov)).unwrap();
        assert_eq!(
            [
                unsafe { uninit[0].assume_init() },
                unsafe { uninit[1].assume_init() },
                unsafe { uninit[2].assume_init() },
            ],
            [1.5, -2.5, 4.0]
        );

        let mut strided = [-99.0_f32; 7];
        let view = TensorMut::new(
            DevicePtrMut(strided.as_mut_ptr().cast()),
            DataType::Float32,
            &[3],
            &[-2],
            DeviceId::cpu(),
        )
        .with_byte_offset(5 * size_of::<f32>());
        k.execute(&[], &mut [view]).unwrap();
        assert_eq!(strided, [-99., 4., -99., -2.5, -99., 1.5, -99.]);

        // Mismatched dtype or shape must be rejected.
        let mut wrong_dtype = Owned::zeros(DataType::Int32, &[3]);
        assert!(k.execute(&[], &mut [wrong_dtype.view_mut()]).is_err());
        let mut wrong_shape = Owned::zeros_f32(&[1, 3]);
        assert!(k.execute(&[], &mut [wrong_shape.view_mut()]).is_err());

        // Non-host outputs rejected for both ByteAligned and Packed constants.
        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[3],
            &[1],
            DeviceId::cuda(0),
        );
        assert!(k.execute(&[], std::slice::from_mut(&mut gpu_out)).is_err());

        let packed_node = node_with(
            "value",
            Attribute::Tensor(TensorData::from_raw(DataType::Uint4, vec![2], vec![0x21])),
        );
        let packed_k = kernel_from(&packed_node);
        let mut gpu_packed = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Uint4,
            &[2],
            &[1],
            DeviceId::cuda(0),
        );
        assert!(
            packed_k
                .execute(&[], std::slice::from_mut(&mut gpu_packed))
                .is_err()
        );

        // Unsupported sub-byte dtype (e.g. Float6) must be rejected even on contiguous host output.
        let float6_node = node_with(
            "value",
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float6E2M3,
                vec![4],
                vec![0u8; 3],
            )),
        );
        let float6_k = kernel_from(&float6_node);
        let mut float6_out = [0u8; 3];
        let mut float6_mut = TensorMut::new(
            DevicePtrMut(float6_out.as_mut_ptr().cast()),
            DataType::Float6E2M3,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        assert!(
            float6_k
                .execute(&[], std::slice::from_mut(&mut float6_mut))
                .is_err()
        );
    }
}
