use std::mem::size_of;
use std::sync::Arc;

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::onnx::{
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorShapeProto, TypeProto,
    ValueInfoProto, tensor_shape_proto, type_proto,
};
use nxrt_ir::{DataType, DeviceId, Node};
use prost::Message;

use crate::hip::HipDevice;
use crate::migraphx::{Migraphx, Program};

pub(crate) fn check_operator(node: &Node, opset: u64) -> Result<()> {
    if node.domain().is_empty()
        && node.op_type == "MatMul"
        && node.overload.is_empty()
        && node.attributes.is_empty()
        && opset == crate::ONNX_OPSET
        && matches!(node.inputs(), [Some(_), Some(_)])
        && matches!(node.outputs(), [Some(_)])
    {
        return Ok(());
    }
    Err(EpError::KernelFailed(format!(
        "AMD GPU does not support '{}' ({}::{} at opset {opset}); this MIGraphX path accepts opset-29 MatMul with two present inputs, one output, and no attributes",
        node.name,
        node.domain(),
        node.op_type
    )))
}

pub(crate) fn geometry(lhs: &[usize], rhs: &[usize]) -> Result<[[usize; 2]; 3]> {
    let ([m, k], [other_k, n]) = (lhs, rhs) else {
        return Err(EpError::KernelFailed(format!(
            "AMD GPU MatMul requires two rank-2 matrices, got {lhs:?} and {rhs:?}; use a provider that supports batched or vector MatMul"
        )));
    };
    if k != other_k
        || [m, k, n]
            .into_iter()
            .any(|&axis| axis == 0 || i64::try_from(axis).is_err())
        || [(*m, *k), (*k, *n), (*m, *n)]
            .into_iter()
            .any(|(rows, cols)| {
                rows.checked_mul(cols)
                    .and_then(|elts| elts.checked_mul(size_of::<f32>()))
                    .is_none_or(|bytes| bytes > isize::MAX as usize)
            })
    {
        return Err(EpError::KernelFailed(format!(
            "AMD GPU MatMul cannot represent {lhs:?} × {rhs:?}; supply nonempty matrices with equal inner extents and addressable byte sizes"
        )));
    }
    Ok([[*m, *k], [*k, *n], [*m, *n]])
}

fn onnx_model(shapes: [[usize; 2]; 3]) -> Vec<u8> {
    let value = |name: &str, dims: [usize; 2]| ValueInfoProto {
        name: name.into(),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: DataType::Float32.to_onnx(),
                shape: Some(TensorShapeProto {
                    dim: dims
                        .into_iter()
                        .map(|length| tensor_shape_proto::Dimension {
                            value: Some(tensor_shape_proto::dimension::Value::DimValue(
                                length as i64,
                            )),
                            ..Default::default()
                        })
                        .collect(),
                }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    };
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: crate::ONNX_OPSET as i64,
        }],
        graph: Some(GraphProto {
            name: "nxrt-amdgpu-matmul".into(),
            input: vec![value("lhs", shapes[0]), value("rhs", shapes[1])],
            output: vec![value("product", shapes[2])],
            node: vec![NodeProto {
                op_type: "MatMul".into(),
                input: vec!["lhs".into(), "rhs".into()],
                output: vec!["product".into()],
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    }
    .encode_to_vec()
}

pub(crate) struct MatMul {
    device: DeviceId,
    shapes: [[usize; 2]; 3],
    program: Program,
}

impl MatMul {
    pub(crate) fn new(
        device: DeviceId,
        shapes: [[usize; 2]; 3],
        api: Arc<Migraphx>,
        hip: Arc<HipDevice>,
    ) -> Result<Self> {
        let program = Program::compile(api, hip, &onnx_model(shapes), &shapes)?;
        Ok(Self {
            device,
            shapes,
            program,
        })
    }
}

impl Kernel for MatMul {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([lhs, rhs], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "AMD GPU MatMul needs two inputs and one writable output; bind all three tensors"
                    .into(),
            ));
        };
        for (input, shape) in inputs.iter().zip(&self.shapes[..2]) {
            input.validate()?;
            if input.device != self.device
                || input.dtype != DataType::Float32
                || input.shape != shape
                || !input.is_contiguous()
                || input.is_absent()
            {
                return Err(EpError::KernelFailed(format!(
                    "AMD GPU MatMul input is {:?} {:?} on {:?}; bind contiguous FP32 shape {shape:?} on {:?}",
                    input.dtype, input.shape, input.device, self.device
                )));
            }
        }
        output.validate()?;
        if output.device != self.device
            || output.dtype != DataType::Float32
            || output.shape != self.shapes[2]
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU MatMul output is {:?} {:?} on {:?}; bind a contiguous FP32 output of shape {:?} on {:?}",
                output.dtype, output.shape, output.device, self.shapes[2], self.device
            )));
        }
        let lhs_ptr = lhs.data_ptr::<std::ffi::c_void>();
        let rhs_ptr = rhs.data_ptr::<std::ffi::c_void>();
        let out_ptr = output.data_ptr_mut::<std::ffi::c_void>();
        let output_bytes = output.byte_size();
        for (input, input_ptr) in [(lhs, lhs_ptr), (rhs, rhs_ptr)] {
            let (src, dst) = (input_ptr.addr(), out_ptr.addr());
            if (src <= dst && dst - src < input.byte_size())
                || (dst < src && src - dst < output_bytes)
            {
                return Err(EpError::KernelFailed(
                    "AMD GPU MatMul output overlaps an input; bind disjoint device storage".into(),
                ));
            }
        }
        // SAFETY: Each view has the expected geometry and device; inputs are
        // read-only, and the output does not alias either input.
        unsafe {
            self.program
                .run([lhs_ptr.cast_mut(), rhs_ptr.cast_mut(), out_ptr])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_geometry_rejects_mismatched_empty_and_unaddressable_buffers() {
        assert_eq!(
            geometry(&[2, 3], &[3, 4]).unwrap(),
            [[2, 3], [3, 4], [2, 4]]
        );
        assert!(
            geometry(&[2, 3], &[4, 4])
                .unwrap_err()
                .to_string()
                .contains("inner extents")
        );
        assert!(geometry(&[2, 0], &[0, 4]).is_err());
        assert!(geometry(&[1, 2, 3], &[3, 4]).is_err());
        assert!(geometry(&[isize::MAX as usize, 2], &[2, 4]).is_err());
    }
}
