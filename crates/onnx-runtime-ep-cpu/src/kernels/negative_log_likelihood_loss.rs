use std::borrow::Cow;
use std::mem::MaybeUninit;
use std::ops::Neg;

use onnx_runtime_ep_api::negative_log_likelihood_loss::{Dimensions, Loss, OP, Reduction, weight};
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use crate::dispatch_float;
use crate::dtype::{
    ComputeDomain, NumericElem, output_direct_write_eligible_typed, slice_byte_range,
    to_dense_borrowed, validate_host_output, write_dense,
};

pub struct Factory(pub u64);

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(NativeLoss(Loss::from_node(node, self.0)?)))
    }
}

struct NativeLoss(Loss);

impl Kernel for NativeLoss {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let dims = self.0.validate(inputs, outputs)?;
        for (slot, input) in inputs.iter().enumerate() {
            if slot == 2 && input.is_absent() {
                continue;
            }
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "{OP}: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        input.device
                    ),
                });
            }
        }
        validate_host_output(OP, &outputs[0])?;
        dispatch_float!(inputs[0].dtype, OP, T => {
            if inputs[1].dtype == DataType::Int32 {
                self.compute::<T, i32>(inputs, &mut outputs[0], dims)
            } else {
                self.compute::<T, i64>(inputs, &mut outputs[0], dims)
            }
        })
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

impl NativeLoss {
    fn compute<T: NumericElem, I: NumericElem + Into<i64>>(
        &self,
        inputs: &[TensorView],
        output: &mut TensorMut,
        dims: Dimensions,
    ) -> Result<()>
    where
        T::Acc: Neg<Output = T::Acc>,
    {
        if self.0.reduction == Reduction::None && dims.elements == 0 {
            return Ok(());
        }
        let mut staged: Vec<T> = Vec::new();
        let mut direct = false;
        {
            let x_cow = to_dense_borrowed::<T>(OP, &inputs[0])?;
            let targets_cow = to_dense_borrowed::<I>(OP, &inputs[1])?;
            let weights_cow = weight(inputs)
                .map(|w| to_dense_borrowed::<T>(OP, w))
                .transpose()?;
            let x: &[T] = &x_cow;
            let targets: &[I] = &targets_cow;
            let weights: Option<&[T]> = weights_cow.as_deref();

            // Pre-validate every target class index before mutating any output bytes so
            // invalid labels fail transactionally without leaving partial writes.
            for (i, &label) in targets.iter().enumerate() {
                let _ = self.0.class(label.into(), i, dims.classes)?;
            }

            if self.0.reduction == Reduction::None {
                let mut read_ranges = Vec::with_capacity(3);
                if let Cow::Borrowed(s) = &x_cow {
                    read_ranges.push(slice_byte_range(s));
                }
                if let Cow::Borrowed(s) = &targets_cow {
                    read_ranges.push(slice_byte_range(s));
                }
                if let Some(Cow::Borrowed(s)) = &weights_cow {
                    read_ranges.push(slice_byte_range(s));
                }
                direct =
                    output_direct_write_eligible_typed::<T>(output, dims.elements, &read_ranges);
                let fill = |dst: &mut [MaybeUninit<T>]| -> Result<()> {
                    for (i, (&label, slot)) in targets.iter().zip(dst.iter_mut()).enumerate() {
                        let mut value = T::Acc::default();
                        if let Some(class) = self.0.class(label.into(), i, dims.classes)? {
                            let offset = (i / dims.spatial * dims.classes + class) * dims.spatial
                                + i % dims.spatial;
                            value = -x[offset].to_acc();
                            if let Some(weights) = weights {
                                value = value.c_mul(weights[class].to_acc());
                            }
                        }
                        slot.write(T::from_acc(value));
                    }
                    Ok(())
                };
                if direct {
                    // SAFETY: `output_direct_write_eligible_typed` proved aligned,
                    // contiguous host storage of `dims.elements` `T`s disjoint from reads.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            output.data_ptr_mut::<MaybeUninit<T>>(),
                            dims.elements,
                        )
                    };
                    fill(dst)?;
                } else {
                    staged.try_reserve_exact(dims.elements).map_err(|_| {
                        EpError::KernelFailed(format!(
                            "{OP}: failed to allocate {} loss elements; reduce batch size",
                            dims.elements
                        ))
                    })?;
                    fill(&mut staged.spare_capacity_mut()[..dims.elements])?;
                    // SAFETY: `fill` initialized all `dims.elements` slots.
                    unsafe { staged.set_len(dims.elements) };
                }
            } else {
                let (mut sum, mut weight_sum) = (T::Acc::default(), T::Acc::default());
                let mut count = 0usize;
                for (i, &label) in targets.iter().enumerate() {
                    if let Some(class) = self.0.class(label.into(), i, dims.classes)? {
                        let offset = (i / dims.spatial * dims.classes + class) * dims.spatial
                            + i % dims.spatial;
                        let mut value = -x[offset].to_acc();
                        if let Some(weights) = weights {
                            let w = weights[class].to_acc();
                            value = value.c_mul(w);
                            if self.0.reduction == Reduction::Mean {
                                weight_sum = weight_sum.c_add(w);
                            }
                        }
                        sum = sum.c_add(value);
                        count += 1;
                    }
                }
                let out_val = match self.0.reduction {
                    Reduction::Sum => T::from_acc(sum),
                    Reduction::Mean => {
                        let mean = if weights.is_some() {
                            sum.c_div(weight_sum)
                        } else {
                            sum.c_div_usize(count)
                        };
                        T::from_acc(mean)
                    }
                    Reduction::None => unreachable!(),
                };
                staged.push(out_val);
            }
        }
        if direct {
            return Ok(());
        }
        write_dense(output, &staged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
    use onnx_runtime_ir::{Attribute, NodeId};

    #[test]
    fn nll_loss_host_validation_uninit_transactional_and_aliased_miri() {
        let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
        node.attributes
            .insert("reduction".into(), Attribute::String(b"none".to_vec()));
        let k = Factory(22).create(&node, &[]).unwrap();
        assert!(!k.uses_workspace());

        // 1. Direct write into MaybeUninit<f32> output.
        let x = Owned::f32(&[2, 3], &[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]);
        let t = Owned::i64(&[2], &[1, 2]);
        let mut uninit = [MaybeUninit::<f32>::uninit(); 2];
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        k.execute(&[x.view(), t.view()], std::slice::from_mut(&mut ov))
            .unwrap();
        assert_eq!(
            [unsafe { uninit[0].assume_init() }, unsafe {
                uninit[1].assume_init()
            }],
            [2.0, 6.0]
        );

        // 2. Invalid second label must not mutate caller output buffer.
        let bad_t = Owned::i64(&[2], &[0, 99]);
        let mut sentinel = Owned::f32(&[2], &[42.0, 42.0]);
        assert!(
            k.execute(&[x.view(), bad_t.view()], &mut [sentinel.view_mut()])
                .is_err()
        );
        assert_eq!(sentinel.to_f32(), [42.0, 42.0]);

        // 3. Aliased input/output must stage cleanly under Stacked Borrows.
        let mut alias = [-1.0f32, -2.0, -3.0, -4.0, -5.0, -6.0];
        let ptr = alias.as_mut_ptr();
        let av = TensorView::new(
            DevicePtr(ptr.cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        let mut aout = TensorMut::new(
            DevicePtrMut(ptr.cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        k.execute(&[av, t.view()], std::slice::from_mut(&mut aout))
            .unwrap();
        assert_eq!(&alias[..2], &[2.0, 6.0]);

        // 4. Reject non-host input.
        let gpu_x = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cuda(0),
        );
        assert!(
            k.execute(&[gpu_x, t.view()], &mut [sentinel.view_mut()])
                .is_err()
        );
    }
}
