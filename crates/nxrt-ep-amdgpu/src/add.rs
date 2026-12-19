use std::{ffi::c_void, sync::Arc};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId, Node, Shape, TensorLayout};

use crate::hip::{HipKernel, overlaps, ptr_arg};

const THREADS: u32 = 256;

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "Add"
}

fn unsupported(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU opset-29 Add: {reason}"))
}

pub(crate) fn check_operator(node: &Node, opset: u64) -> Result<()> {
    if matches(node)
        && opset == crate::ONNX_OPSET
        && node.overload.is_empty()
        && node.attributes.is_empty()
        && matches!(node.inputs(), [Some(_), Some(_)])
        && matches!(node.outputs(), [Some(_)])
    {
        Ok(())
    } else {
        Err(unsupported(format!(
            "node '{}' at opset {opset} must be a plain standard Add with two inputs and one output; use opset 29",
            node.name
        )))
    }
}

pub(crate) fn check_inputs(
    shapes: &[Shape],
    dtypes: &[DataType],
    layouts: &[TensorLayout],
) -> Result<()> {
    let ([lhs, rhs], [lhs_layout, rhs_layout]) = (shapes, layouts) else {
        return Err(unsupported(
            "supply shape and layout metadata for both inputs",
        ));
    };
    if dtypes != [DataType::Float32; 2] {
        return Err(unsupported(format!(
            "input types {dtypes:?} are unsupported; bind two FP32 inputs"
        )));
    }
    if lhs.is_empty() || lhs != rhs {
        return Err(unsupported(format!(
            "input shapes {lhs:?} and {rhs:?} must have equal, known nonzero rank and identical extents or symbols; use another provider for broadcasting"
        )));
    }
    let concrete = nxrt_ir::as_static_shape(lhs);
    if [lhs_layout, rhs_layout].iter().any(|layout| {
        layout.strides.is_some()
            && !concrete
                .as_ref()
                .is_some_and(|shape| layout.is_contiguous(shape))
    }) {
        return Err(unsupported(
            "materialize noncontiguous inputs before binding",
        ));
    }
    if let Some(shape) = concrete {
        geometry(&shape)?;
    }
    Ok(())
}

fn geometry(shape: &[usize]) -> Result<(u64, u32)> {
    let bytes = nxrt_ir::checked_expected_bytes(DataType::Float32, shape)
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| {
            unsupported(format!(
                "shape {shape:?} exceeds addressable FP32 storage; split the input"
            ))
        })?;
    let elements = bytes / size_of::<f32>();
    let blocks = elements
        .div_ceil(THREADS as usize)
        .min((u32::MAX / THREADS) as usize);
    Ok((elements as u64, blocks as u32))
}

pub(crate) struct Add {
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
}

impl Kernel for Add {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([lhs, rhs], [out]) = (inputs, outputs) else {
            return Err(unsupported("bind two inputs and one output"));
        };
        if lhs.shape.is_empty() || lhs.shape != rhs.shape || lhs.shape != out.shape {
            return Err(unsupported(format!(
                "bind equal non-scalar input and output shapes; got {:?}, {:?} and {:?}",
                lhs.shape, rhs.shape, out.shape
            )));
        }
        let (mut elements, blocks) = geometry(out.shape)?;
        lhs.validate()?;
        rhs.validate()?;
        out.validate()?;
        if [lhs, rhs].iter().any(|view| {
            view.device != self.device || view.dtype != DataType::Float32 || !view.is_contiguous()
        }) || out.device != self.device
            || out.dtype != DataType::Float32
            || !out.is_contiguous()
            || (elements != 0 && (lhs.is_absent() || rhs.is_absent() || out.is_absent()))
        {
            return Err(unsupported(format!(
                "bind dense FP32 tensors on {:?}; received {:?}/{:?}/{:?} on {:?}/{:?}/{:?}",
                self.device, lhs.dtype, rhs.dtype, out.dtype, lhs.device, rhs.device, out.device
            )));
        }
        if elements == 0 {
            return Ok(());
        }
        let mut a = lhs.data_ptr::<c_void>();
        let mut b = rhs.data_ptr::<c_void>();
        let mut y = out.data_ptr_mut::<c_void>();
        if [a, b]
            .iter()
            .any(|p| overlaps(p.addr(), out.byte_size(), y.addr(), out.byte_size()))
        {
            return Err(unsupported("bind output storage disjoint from both inputs"));
        }
        let mut args = [
            ptr_arg(&mut a),
            ptr_arg(&mut b),
            ptr_arg(&mut y),
            ptr_arg(&mut elements),
        ];
        // SAFETY: Tensor geometry, device, and disjointness were checked above;
        // these borrows last through the synchronized launch.
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Dim, SymbolId};

    #[test]
    fn residual_add_requires_proven_equal_fp32_shapes() {
        let shape = vec![
            Dim::Symbolic(SymbolId(0)),
            Dim::Symbolic(SymbolId(1)),
            Dim::Static(19),
        ];
        let layouts = [TensorLayout::contiguous(), TensorLayout::contiguous()];
        let fp32 = [DataType::Float32; 2];
        assert!(check_inputs(&[shape.clone(), shape.clone()], &fp32, &layouts).is_ok());
        let mut unproven = shape.clone();
        unproven[1] = Dim::Symbolic(SymbolId(2));
        assert!(check_inputs(&[shape.clone(), unproven], &fp32, &layouts).is_err());
        let bias = vec![Dim::Static(19)];
        assert!(check_inputs(&[shape.clone(), bias], &fp32, &layouts).is_err());
        assert!(check_inputs(&[shape.clone(), shape], &[DataType::Int32; 2], &layouts).is_err());
    }
}
