//! `ConstantOfShape`: build a tensor of a runtime-supplied shape, every element
//! set to the scalar `value` attribute (`docs/architecture/ORT2.md` §4.4).
//!
//! Input 0 is a 1-D `int64` tensor giving the output dimensions; the output
//! rank equals that tensor's length (an empty length yields a scalar). The
//! `value` attribute is a one-element tensor carrying both the fill value and
//! the output dtype (default: a single `float32` `0`). The op is dtype-generic:
//! the decoded element bits repeat across the output, including packed
//! sub-byte lanes.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::{check_arity, checked_dense_byte_len, elem_size, fill_dense_elements, to_dense_i64};
use crate::strided::{elem_offset, next_index};

/// `ConstantOfShape` kernel carrying the decoded fill element (`dtype` plus its
/// little-endian bytes). Output shape is read from input 0 at execution time.
pub struct ConstantOfShapeKernel {
    dtype: DataType,
    fill: Vec<u8>,
}

/// Factory decoding the `value` attribute into `(dtype, fill bytes)`.
pub struct ConstantOfShapeFactory;

impl KernelFactory for ConstantOfShapeFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let (dtype, fill) = decode_value(node)?;
        Ok(Box::new(ConstantOfShapeKernel { dtype, fill }))
    }
}

/// Decode the `value` attribute (a one-element tensor). ONNX defaults to a
/// single `float32` `0` when the attribute is absent.
fn decode_value(node: &Node) -> Result<(DataType, Vec<u8>)> {
    match node.attr("value") {
        Some(Attribute::Tensor(t)) => {
            let esize = if t.dtype.is_sub_byte() {
                if !8_usize.is_multiple_of(t.dtype.bit_size()) {
                    return Err(EpError::KernelFailed(format!(
                        "ConstantOfShape: cannot fill {:?}: packed elements cross byte boundaries; \
                         use a byte-aligned dtype or a packed dtype whose width divides eight",
                        t.dtype
                    )));
                }
                t.dtype.storage_bytes(1)
            } else {
                elem_size(t.dtype)?
            };
            if t.data.len() < esize {
                return Err(EpError::KernelFailed(format!(
                    "ConstantOfShape: WHAT: `value` tensor holds {} bytes but dtype {:?} needs \
                     {esize}. WHY: `value` must carry exactly one element. \
                     HOW: provide a one-element `value` tensor.",
                    t.data.len(),
                    t.dtype
                )));
            }
            // Exactly the first element's bytes are the fill; any extra are ignored.
            Ok((t.dtype, t.data[..esize].to_vec()))
        }
        _ => Ok((DataType::Float32, 0.0f32.to_le_bytes().to_vec())),
    }
}

impl Kernel for ConstantOfShapeKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("ConstantOfShape", inputs, outputs, 1, 1, 1)?;
        if inputs[0].shape.len() > 1 {
            return Err(EpError::KernelFailed(format!(
                "ConstantOfShape: WHAT: shape input has rank {} (shape {:?}). \
                 WHY: the shape input must be a 1-D int64 tensor. \
                 HOW: provide a rank-1 int64 shape tensor.",
                inputs[0].shape.len(),
                inputs[0].shape
            )));
        }
        let dims = to_dense_i64(&inputs[0])?;
        let mut out_shape = Vec::with_capacity(dims.len());
        for &d in &dims {
            let dim = usize::try_from(d).map_err(|_| {
                EpError::KernelFailed(format!(
                    "ConstantOfShape: WHAT: shape entry {d} is negative or exceeds usize::MAX. \
                     WHY: output dimensions must be non-negative and addressable. \
                     HOW: supply a shape tensor with valid non-negative dimensions."
                ))
            })?;
            out_shape.push(dim);
        }

        let out = &mut outputs[0];
        out.validate()?;
        if !out.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "ConstantOfShape: output tensor is on non-host device {:?}; allocate the output on CPU",
                    out.device
                ),
            });
        }
        if out.dtype != self.dtype {
            return Err(EpError::KernelFailed(format!(
                "ConstantOfShape: WHAT: output dtype {:?} differs from `value` dtype {:?}. \
                 WHY: the output element type is dictated by the `value` attribute. \
                 HOW: allocate the output with dtype {:?}.",
                out.dtype, self.dtype, self.dtype
            )));
        }
        if out.shape != out_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "ConstantOfShape: WHAT: executor supplied output shape {:?}, but the shape input \
                 requires {out_shape:?}. WHY: the output must match the runtime shape tensor. \
                 HOW: allocate the output with shape {out_shape:?}.",
                out.shape
            )));
        }

        if self.dtype.is_sub_byte() {
            if !out.is_contiguous() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "ConstantOfShape: packed {:?} output requires contiguous storage; \
                         supply a contiguous output view for shape {out_shape:?}",
                        self.dtype
                    ),
                });
            }
            if out_shape.contains(&0) {
                return Ok(());
            }
            let n = onnx_runtime_ir::checked_numel(&out_shape).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ConstantOfShape: packed output shape {out_shape:?} overflows element count; reduce dimensions"
                ))
            })?;
            let len = self.dtype.checked_storage_bytes(n).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ConstantOfShape: packed output shape {out_shape:?} overflows byte length; reduce dimensions"
                ))
            })?;
            let bits = self.dtype.bit_size();
            let lane_mask = u8::MAX >> (8 - bits);
            let pattern = (self.fill[0] & lane_mask) * (u8::MAX / lane_mask);
            let dst = out.data_ptr_mut::<u8>();
            // SAFETY: validated contiguous host output covers `len` writable bytes;
            // raw-pointer writes avoid forming `&mut [u8]` over uninitialized storage.
            unsafe {
                std::ptr::write_bytes(dst, pattern, len);
                let tail_bits = (n % (8 / bits)) * bits;
                if tail_bits != 0 {
                    dst.add(len - 1)
                        .write(pattern & (u8::MAX >> (8 - tail_bits)));
                }
            }
            return Ok(());
        }

        let esize = elem_size(self.dtype)?;
        let (n, _) = checked_dense_byte_len(&out_shape, esize)?;
        if n == 0 {
            return Ok(());
        }
        let origin = out.data_ptr_mut::<u8>();
        if out.is_contiguous() {
            // SAFETY: validated host-accessible contiguous output covers `n * esize`
            // writable bytes (disjoint from `self.fill`, which lives on the kernel).
            unsafe { fill_dense_elements(origin, n, &self.fill) };
            return Ok(());
        }
        let mut idx = vec![0usize; out.shape.len()];
        loop {
            let off = elem_offset(out.strides, &idx) * esize as isize;
            // SAFETY: validated host-accessible strided output bounds every logical
            // index; `self.fill` is disjoint from `out`.
            unsafe { std::ptr::copy_nonoverlapping(self.fill.as_ptr(), origin.offset(off), esize) };
            if !next_index(out.shape, &mut idx) {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ir::{NodeId, TensorData};

    fn kernel_with(value: Option<Attribute>) -> Box<dyn Kernel> {
        let mut n = Node::new(NodeId(0), "ConstantOfShape", vec![], vec![]);
        if let Some(v) = value {
            n.attributes.insert("value".to_string(), v);
        }
        ConstantOfShapeFactory.create(&n, &[]).unwrap()
    }

    fn tensor_value(dtype: DataType, bytes: Vec<u8>) -> Attribute {
        Attribute::Tensor(TensorData::from_raw(dtype, vec![1], bytes))
    }

    #[test]
    fn constant_of_shape_default_float_zero() {
        // No `value`: default float32 0 fill. Shape [2,3] → six zeros.
        let k = kernel_with(None);
        let shape = Owned::i64(&[2], &[2, 3]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        k.execute(&[shape.view()], &mut [out.view_mut()]).unwrap();
        assert_eq!(out.to_f32(), vec![0.0; 6]);
        assert_eq!(out.shape, vec![2, 3]);
    }

    #[test]
    fn constant_of_shape_float_fill() {
        let k = kernel_with(Some(tensor_value(
            DataType::Float32,
            2.5f32.to_le_bytes().to_vec(),
        )));
        let shape = Owned::i64(&[2], &[2, 2]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        k.execute(&[shape.view()], &mut [out.view_mut()]).unwrap();
        assert_eq!(out.to_f32(), vec![2.5, 2.5, 2.5, 2.5]);
    }

    #[test]
    fn constant_of_shape_int64_fill() {
        let k = kernel_with(Some(tensor_value(
            DataType::Int64,
            7i64.to_le_bytes().to_vec(),
        )));
        let shape = Owned::i64(&[1], &[4]);
        let mut out = Owned::zeros(DataType::Int64, &[4]);
        k.execute(&[shape.view()], &mut [out.view_mut()]).unwrap();
        assert_eq!(out.to_i64(), vec![7, 7, 7, 7]);
    }

    #[test]
    fn constant_of_shape_rejects_packed_width_crossing_byte_boundaries() {
        let mut node = Node::new(NodeId(0), "ConstantOfShape", vec![], vec![]);
        node.attributes
            .insert("value".into(), tensor_value(DataType::Float6E2M3, vec![1]));
        let Err(error) = ConstantOfShapeFactory.create(&node, &[]) else {
            panic!("ConstantOfShape accepted a cross-byte packed fill");
        };
        assert!(error.to_string().contains("cross byte boundaries"));
    }

    #[test]
    fn constant_of_shape_zero_dim_yields_empty_tensor() {
        // A zero dimension yields an empty (0-element) tensor of the right shape.
        let k = kernel_with(Some(tensor_value(
            DataType::Float32,
            1.0f32.to_le_bytes().to_vec(),
        )));
        let shape = Owned::i64(&[2], &[0, 3]);
        let mut out = Owned::zeros_f32(&[0, 3]);
        k.execute(&[shape.view()], &mut [out.view_mut()]).unwrap();
        assert_eq!(out.to_f32(), Vec::<f32>::new());
        assert_eq!(out.shape, vec![0, 3]);
    }

    #[test]
    fn constant_of_shape_empty_shape_input_yields_scalar() {
        // A length-0 shape tensor → rank-0 (scalar) output with one filled element.
        let k = kernel_with(Some(tensor_value(
            DataType::Float32,
            9.0f32.to_le_bytes().to_vec(),
        )));
        let shape = Owned::i64(&[0], &[]);
        let mut out = Owned::zeros_f32(&[]);
        k.execute(&[shape.view()], &mut [out.view_mut()]).unwrap();
        assert_eq!(out.to_f32(), vec![9.0]);
        assert_eq!(out.shape, Vec::<usize>::new());
    }

    #[test]
    fn constant_of_shape_rejects_dtype_mismatch() {
        let k = kernel_with(Some(tensor_value(
            DataType::Int64,
            1i64.to_le_bytes().to_vec(),
        )));
        let shape = Owned::i64(&[1], &[2]);
        let mut out = Owned::zeros_f32(&[2]);
        let err = k
            .execute(&[shape.view()], &mut [out.view_mut()])
            .unwrap_err();
        assert!(err.to_string().contains("WHY:"));
    }
    #[test]
    fn constant_of_shape_bf16_preserves_fill_bits() {
        let bits = 0x7fc1u16;
        let k = kernel_with(Some(tensor_value(
            DataType::BFloat16,
            bits.to_le_bytes().to_vec(),
        )));
        let shape = Owned::i64(&[1], &[3]);
        let mut out = Owned::zeros(DataType::BFloat16, &[3]);
        k.execute(&[shape.view()], &mut [out.view_mut()]).unwrap();
        assert_eq!(out.to_u16_bits(), vec![bits; 3]);
    }

    #[test]
    fn constant_of_shape_uninit_strided_packed_empty_large_and_non_host() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        // Uninitialized output buffer for multi-byte non-uniform fill, uniform zero fill, and packed Uint4.
        let k_f32 = kernel_with(Some(tensor_value(
            DataType::Float32,
            (-3.25f32).to_le_bytes().to_vec(),
        )));
        let shape = Owned::i64(&[2], &[2, 3]);
        let mut raw = [MaybeUninit::<u8>::uninit(); 6 * 4];
        let uninit_out = TensorMut::new(
            DevicePtrMut(raw.as_mut_ptr().cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        k_f32.execute(&[shape.view()], &mut [uninit_out]).unwrap();
        let bytes: Vec<u8> = raw.iter().map(|b| unsafe { b.assume_init() }).collect();
        let vals: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals, vec![-3.25; 6]);

        // Strided output view writes only logical slots without touching gaps.
        let mut strided_buf = vec![99.0f32; 8];
        let strided_out = TensorMut::new(
            DevicePtrMut(strided_buf.as_mut_ptr().cast()),
            DataType::Float32,
            &[2, 2],
            &[4, 2],
            DeviceId::cpu(),
        );
        let s22 = Owned::i64(&[2], &[2, 2]);
        k_f32.execute(&[s22.view()], &mut [strided_out]).unwrap();
        assert_eq!(
            strided_buf,
            vec![-3.25, 99.0, -3.25, 99.0, -3.25, 99.0, -3.25, 99.0]
        );

        // Packed Uint4 into uninitialized output masks unused high tail nibble to 0.
        let k_u4 = kernel_with(Some(tensor_value(DataType::Uint4, vec![0x0B])));
        let s3 = Owned::i64(&[1], &[3]);
        let mut raw_u4 = [MaybeUninit::<u8>::uninit(); 2];
        let uninit_u4 = TensorMut::new(
            DevicePtrMut(raw_u4.as_mut_ptr().cast()),
            DataType::Uint4,
            &[3],
            &[1],
            DeviceId::cpu(),
        );
        k_u4.execute(&[s3.view()], &mut [uninit_u4]).unwrap();
        let u4_bytes = [unsafe { raw_u4[0].assume_init() }, unsafe {
            raw_u4[1].assume_init()
        }];
        assert_eq!(u4_bytes, [0xBB, 0x0B]);

        // Huge non-zero dims paired with a zero dim succeed cleanly without overflow.
        let huge = 1usize << (usize::BITS / 2 + 1);
        let empty_shape = [huge, huge, 0];
        let empty_dims = Owned::i64(&[3], &[huge as i64, huge as i64, 0]);
        let empty_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            DeviceId::cpu(),
        );
        k_f32
            .execute(&[empty_dims.view()], &mut [empty_out])
            .unwrap();

        // Non-host output or shape input rejected cleanly.
        let gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Uint4,
            &[3],
            &[1],
            DeviceId::cuda(0),
        );
        let err = k_u4
            .execute(&[s3.view()], &mut [gpu_out])
            .unwrap_err()
            .to_string();
        assert!(err.contains("non-host"), "{err}");

        let gpu_shape = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Int64,
            &[1],
            &[1],
            DeviceId::cuda(0),
        );
        let mut cpu_out = Owned::zeros_f32(&[3]);
        let err = k_f32
            .execute(&[gpu_shape], &mut [cpu_out.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(err.contains("Host-accessible"), "{err}");
    }
}
