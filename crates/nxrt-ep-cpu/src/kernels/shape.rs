use std::mem::MaybeUninit;

use nxrt_ep_api::{Kernel, TensorMut, TensorView};
use nxrt_ep_ops::tensor_metadata::TensorMetadataQuery;
use nxrt_ir::DataType;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    fn shape_kernel(start: i64, end: Option<i64>) -> TensorMetadataQuery {
        TensorMetadataQuery::Shape { start, end }
    }

    #[test]
    fn shape_of_3d_tensor() {
        let x = Owned::f32(&[2, 3, 4], &[0.0; 24]);
        let mut out = Owned::zeros(DataType::Int64, &[3]);
        shape_kernel(0, None)
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![2, 3, 4]);
    }

    #[test]
    fn shape_of_scalar_is_empty() {
        let x = Owned::f32(&[], &[7.0]);
        let mut out = Owned::zeros(DataType::Int64, &[0]);
        shape_kernel(0, None)
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), Vec::<i64>::new());
    }

    #[test]
    fn shape_start_end_slices_dims() {
        // start=0,end=1 → [batch]; the expanded-Attention decomposition relies
        // on this to extract single dims (BatchSize, QSeqLen, …).
        let x = Owned::f32(&[2, 3, 4, 8], &[0.0; 192]);
        let mut out = Owned::zeros(DataType::Int64, &[1]);
        shape_kernel(0, Some(1))
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![2]);
    }

    #[test]
    fn shape_negative_start_end() {
        // start=-2,end=-1 → the second-to-last dim only (QSeqLen/KVSeqLen).
        let x = Owned::f32(&[2, 3, 4, 8], &[0.0; 192]);
        let mut out = Owned::zeros(DataType::Int64, &[1]);
        shape_kernel(-2, Some(-1))
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![4]);
    }

    #[test]
    fn shape_start_only_to_end() {
        // start=1 with no end → all dims from index 1 onward.
        let x = Owned::f32(&[2, 3, 4], &[0.0; 24]);
        let mut out = Owned::zeros(DataType::Int64, &[2]);
        shape_kernel(1, None)
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![3, 4]);
    }

    #[test]
    fn shape_direct_uninit_host_and_shape_validation_miri() {
        use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

        // Direct write into MaybeUninit<i64> even when input lives on a non-host device.
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2, 5, 7],
            &[35, 7, 1],
            DeviceId::cuda(0),
        );
        let mut uninit = [MaybeUninit::<i64>::uninit(); 3];
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Int64,
            &[3],
            &[1],
            DeviceId::cpu(),
        );
        shape_kernel(0, None)
            .execute(&[gpu_in], std::slice::from_mut(&mut ov))
            .unwrap();
        let raw_bytes = unsafe {
            std::slice::from_raw_parts(uninit.as_ptr().cast::<u8>(), 3 * std::mem::size_of::<i64>())
        };
        let decoded: Vec<i64> = raw_bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(decoded, [2, 5, 7]);

        // Wrong output rank ([1, 3] vs [3]) and non-host output rejected cleanly.
        let x = Owned::f32(&[2, 5, 7], &[0.0; 70]);
        let mut wrong_rank = Owned::zeros(DataType::Int64, &[1, 3]);
        assert!(
            shape_kernel(0, None)
                .execute(&[x.view()], &mut [wrong_rank.view_mut()])
                .is_err()
        );
        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<i64>::dangling().as_ptr().cast()),
            DataType::Int64,
            &[3],
            &[1],
            DeviceId::cuda(0),
        );
        assert!(
            shape_kernel(0, None)
                .execute(&[x.view()], std::slice::from_mut(&mut gpu_out))
                .is_err()
        );
    }
}
