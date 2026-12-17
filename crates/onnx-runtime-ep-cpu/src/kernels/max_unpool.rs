use std::borrow::Cow;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::Node;
use onnx_runtime_ir::max_unpool::{self as rules, Geometry};

use super::{to_dense_bytes, to_dense_i64, view_may_overlap_output, write_dense_bytes};

pub struct MaxUnpoolFactory(pub u64);

impl KernelFactory for MaxUnpoolFactory {
    fn create(&self, node: &Node, shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let rank = shapes
            .first()
            .ok_or_else(|| {
                EpError::KernelFailed("MaxUnpool: missing X shape; supply X and I".into())
            })?
            .len();
        let geometry = Geometry::from_node(node, rank).map_err(EpError::KernelFailed)?;
        Ok(Box::new(MaxUnpool {
            version: self.0,
            geometry,
        }))
    }
}

struct MaxUnpool {
    version: u64,
    geometry: Geometry,
}

impl Kernel for MaxUnpool {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = EpError::KernelFailed;
        if !(2..=3).contains(&inputs.len())
            || inputs[..2].iter().any(TensorView::is_absent)
            || outputs.len() != 1
            || outputs[0].is_absent()
        {
            return Err(invalid(
                "MaxUnpool: supply X, I, optional output_shape and one output".into(),
            ));
        }
        for (slot, input) in inputs.iter().enumerate() {
            if !input.is_absent() {
                input.validate()?;
                if !input.device.is_host_accessible() {
                    return Err(EpError::InvalidTensorView {
                        reason: format!(
                            "MaxUnpool: input {slot} is on non-host device {:?}; transfer it to CPU first",
                            input.device
                        ),
                    });
                }
            }
        }
        outputs[0].validate()?;
        if !outputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "MaxUnpool: output 0 is on non-host device {:?}; allocate the output on CPU",
                    outputs[0].device
                ),
            });
        }
        let x = &inputs[0];
        let indices = &inputs[1];
        let width = rules::element_bytes(self.version, x.dtype).map_err(invalid)?;
        rules::validate_i64("I", indices.dtype).map_err(invalid)?;
        rules::validate_indices_shape(x.shape, indices.shape).map_err(invalid)?;
        let explicit = inputs
            .get(2)
            .filter(|input| !input.is_absent())
            .map(|input| {
                rules::validate_i64("output_shape", input.dtype).map_err(invalid)?;
                rules::validate_control_shape(x.shape.len(), input.shape).map_err(invalid)?;
                to_dense_i64(input)
            })
            .transpose()?;
        let expected = self
            .geometry
            .output_shape(x.shape, explicit.as_deref())
            .map_err(invalid)?;
        let output = &mut outputs[0];
        if output.dtype != x.dtype || output.shape != expected.as_slice() {
            return Err(invalid(format!(
                "MaxUnpool: output is {:?} {:?}; bind {:?} {expected:?}",
                output.dtype, output.shape, x.dtype
            )));
        }
        let input_bytes = rules::checked_bytes("X", x.shape, width).map_err(invalid)?;
        rules::checked_bytes("I", indices.shape, 8).map_err(invalid)?;
        let bytes = rules::checked_bytes("output", &expected, width).map_err(invalid)?;
        let elements = bytes / width;

        // Pre-validate every index BEFORE mutating `output` so invalid later
        // indices never partially corrupt caller output memory.
        let targets = if input_bytes != 0 {
            let mut raw = to_dense_i64(indices)?;
            for (position, slot) in raw.iter_mut().enumerate() {
                let index = *slot;
                let target = usize::try_from(index)
                    .ok()
                    .filter(|&i| i < elements)
                    .ok_or_else(|| {
                        invalid(format!(
                            "MaxUnpool: I[{position}]={index} is outside [0, {elements}); supply flat output indices"
                        ))
                    })?;
                *slot = target as i64;
            }
            raw
        } else {
            Vec::new()
        };

        if bytes == 0 {
            return Ok(());
        }

        let mut staged: Vec<u8> = Vec::new();
        let direct_out;
        {
            let disjoint = !view_may_overlap_output(x, output);
            let data_cow: Cow<'_, [u8]> = if input_bytes == 0 {
                Cow::Borrowed(&[])
            } else if x.is_contiguous()
                && input_bytes <= isize::MAX as usize
                && (x.data.0 as usize)
                    .checked_add(x.byte_offset)
                    .and_then(|s| s.checked_add(input_bytes))
                    .is_some()
                && disjoint
            {
                // SAFETY: validated contiguous host buffer disjoint from `output`.
                Cow::Borrowed(unsafe {
                    std::slice::from_raw_parts(x.data_ptr::<u8>(), input_bytes)
                })
            } else {
                Cow::Owned(to_dense_bytes(x)?)
            };

            direct_out = output.is_contiguous()
                && bytes <= isize::MAX as usize
                && (output.data.0 as usize)
                    .checked_add(output.byte_offset)
                    .and_then(|s| s.checked_add(bytes))
                    .is_some()
                && (disjoint || matches!(data_cow, Cow::Owned(_)) || input_bytes == 0);

            let dst_ptr = if direct_out {
                output.data_ptr_mut::<u8>()
            } else {
                staged.try_reserve_exact(bytes).map_err(|error| {
                    invalid(format!(
                        "MaxUnpool: cannot allocate {bytes} output bytes ({error}); reduce the output shape"
                    ))
                })?;
                staged.as_mut_ptr()
            };

            // SAFETY: `dst_ptr` covers `bytes` writable bytes disjoint from `data_cow`,
            // and every `target` was pre-validated `< elements`.
            unsafe {
                std::ptr::write_bytes(dst_ptr, 0, bytes);
                let src_ptr = data_cow.as_ptr();
                for (pos, &target) in targets.iter().enumerate() {
                    std::ptr::copy_nonoverlapping(
                        src_ptr.add(pos * width),
                        dst_ptr.add((target as usize) * width),
                        width,
                    );
                }
                if !direct_out {
                    staged.set_len(bytes);
                }
            }
        }
        if direct_out {
            return Ok(());
        }
        write_dense_bytes(output, &staged)
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
    use onnx_runtime_ir::{Attribute, DataType, NodeId};
    use std::mem::MaybeUninit;

    #[test]
    fn max_unpool_host_validation_uninit_direct_write_and_aliased_miri() {
        let mut node = Node::new(NodeId(0), "MaxUnpool", vec![], vec![]);
        node.attributes
            .insert("kernel_shape".into(), Attribute::Ints(vec![2, 2]));
        node.attributes
            .insert("strides".into(), Attribute::Ints(vec![2, 2]));
        let kernel = MaxUnpoolFactory(22).create(&node, &[vec![1, 1, 2, 2]]).unwrap();

        let x = Owned::f32(&[1, 1, 2, 2], &[10., 20., 30., 40.]);
        let idx = Owned::i64(&[1, 1, 2, 2], &[0, 3, 10, 15]);
        let mut uninit: [MaybeUninit<f32>; 16] = [MaybeUninit::uninit(); 16];
        let mut y_mut = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, 1, 4, 4],
            &[16, 16, 4, 1],
            DeviceId::cpu(),
        );
        kernel
            .execute(&[x.view(), idx.view()], std::slice::from_mut(&mut y_mut))
            .unwrap();
        let got: Vec<f32> = uninit.iter().map(|s| unsafe { s.assume_init() }).collect();
        let mut exp = vec![0.0f32; 16];
        exp[0] = 10.;
        exp[3] = 20.;
        exp[10] = 30.;
        exp[15] = 40.;
        assert_eq!(got, exp);

        // Invalid later index must not corrupt output buffer.
        let bad_idx = Owned::i64(&[1, 1, 2, 2], &[0, 3, 10, 99]);
        let mut untouched = Owned::f32(&[1, 1, 4, 4], &[-7.0; 16]);
        assert!(
            kernel
                .execute(&[x.view(), bad_idx.view()], &mut [untouched.view_mut()])
                .is_err()
        );
        assert_eq!(untouched.to_f32(), vec![-7.0; 16]);

        // Aliased X/Y staging under Miri Stacked Borrows.
        let mut alias = [10.0f32, 20., 30., 40., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.];
        let base = alias.as_mut_ptr();
        let xv = TensorView::new(
            DevicePtr(base.cast_const().cast()),
            DataType::Float32,
            &[1, 1, 2, 2],
            &[4, 4, 2, 1],
            DeviceId::cpu(),
        );
        let mut yv = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Float32,
            &[1, 1, 4, 4],
            &[16, 16, 4, 1],
            DeviceId::cpu(),
        );
        kernel
            .execute(&[xv, idx.view()], std::slice::from_mut(&mut yv))
            .unwrap();
        assert_eq!(alias.as_slice(), exp.as_slice());
    }
}
