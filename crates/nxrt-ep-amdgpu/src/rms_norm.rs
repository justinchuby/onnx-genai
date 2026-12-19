use std::{ffi::c_void, sync::Arc};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{Attribute, DataType, DeviceId, Node, Shape, TensorLayout};

use crate::hip::{HipKernel, overlaps, ptr_arg};

pub(crate) const THREADS: u32 = 128;

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "RMSNormalization"
}

fn unavailable(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU opset-29 RMSNormalization: {reason}"))
}

#[derive(Clone, Copy)]
pub(crate) struct Spec {
    axis: i64,
    pub(crate) epsilon: f32,
}

impl Spec {
    pub(crate) fn parse(node: &Node, opset: u64) -> Result<Self> {
        if !matches(node)
            || opset != crate::ONNX_OPSET
            || !node.overload.is_empty()
            || !matches!(node.inputs(), [Some(_), Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return Err(unavailable(
                "requires the standard opset-29 operator with X, scale and one output",
            ));
        }
        let mut spec = Self {
            axis: -1,
            epsilon: 1e-5,
        };
        for (name, value) in &node.attributes {
            match (name.as_str(), value) {
                ("axis", Attribute::Int(axis)) => spec.axis = *axis,
                ("epsilon", Attribute::Float(epsilon))
                    if epsilon.is_finite() && *epsilon >= 0.0 =>
                {
                    spec.epsilon = *epsilon;
                }
                ("stash_type", Attribute::Int(1)) => {}
                _ => {
                    return Err(unavailable(format!(
                        "unsupported {name}={value:?}; use finite nonnegative epsilon and FLOAT stash_type=1",
                    )));
                }
            }
        }
        Ok(spec)
    }

    fn check_width(&self, rank: usize, x: Option<usize>, scale: Option<usize>) -> Result<usize> {
        if nxrt_ir::try_resolve_axis(self.axis, rank) != rank.checked_sub(1) || rank == 0 {
            return Err(unavailable(format!(
                "axis {} must be the final axis of rank-{rank} X; use another provider to normalize multiple axes",
                self.axis
            )));
        }
        if let Some(width) = x
            && width > 0
            && scale == Some(width)
        {
            return Ok(width);
        }
        Err(unavailable(format!(
            "X final extent {x:?} and scale extent {scale:?} must have the same known positive width; bind a matching vector scale"
        )))
    }

    pub(crate) fn check_inputs(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        let ([x, scale], [x_layout, scale_layout]) = (shapes, layouts) else {
            return Err(unavailable(
                "bind shape and layout metadata for X and scale",
            ));
        };
        if dtypes != [DataType::Float32; 2] || scale.len() != 1 {
            return Err(unavailable(format!(
                "requires FP32 X and a rank-1 FP32 scale, got {dtypes:?} and scale shape {scale:?}"
            )));
        }
        let width = self.check_width(
            x.len(),
            x.last().and_then(|dim| dim.as_static()),
            scale[0].as_static(),
        )?;
        let concrete_x = nxrt_ir::as_static_shape(x);
        if !(x_layout.strides.is_none()
            || concrete_x
                .as_ref()
                .is_some_and(|shape| x_layout.is_contiguous(shape)))
            || !scale_layout.is_contiguous(&[width])
        {
            return Err(unavailable(
                "materialize noncontiguous X or scale before binding",
            ));
        }
        if let Some(x) = concrete_x {
            self.geometry(&x, &[width])?;
        }
        Ok(())
    }

    pub(crate) fn geometry(&self, x: &[usize], scale: &[usize]) -> Result<(usize, u32)> {
        let [scale] = scale else {
            return Err(unavailable("scale must be a rank-1 vector"));
        };
        let width = self.check_width(x.len(), x.last().copied(), Some(*scale))?;
        let blocks = nxrt_ir::checked_numel(&x[..x.len() - 1])
            .filter(|&rows| {
                width <= isize::MAX as usize / size_of::<f32>()
                    && rows <= isize::MAX as usize / size_of::<f32>() / width
            })
            .and_then(|rows| u32::try_from(rows).ok())
            .filter(|&blocks| blocks.checked_mul(THREADS).is_some())
            .ok_or_else(|| {
                unavailable(format!(
                    "X shape {x:?} exceeds HIP grid or addressable storage limits; split the batch or sequence"
                ))
            })?;
        Ok((width, blocks))
    }
}

pub(crate) struct RmsNorm {
    pub(crate) spec: Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
}

impl Kernel for RmsNorm {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([x, scale], [y]) = (inputs, outputs) else {
            return Err(unavailable("bind X, scale and one output"));
        };
        let (width, blocks) = self.spec.geometry(x.shape, scale.shape)?;
        x.validate()?;
        scale.validate()?;
        y.validate()?;
        if [x, scale]
            .iter()
            .any(|v| v.dtype != DataType::Float32 || v.device != self.device || !v.is_contiguous())
            || y.dtype != DataType::Float32
            || y.device != self.device
            || !y.is_contiguous()
            || y.shape != x.shape
            || y.is_absent()
            || scale.is_absent()
            || (blocks != 0 && x.is_absent())
        {
            return Err(unavailable(format!(
                "bind dense FP32 X, scale and Y on {:?} with Y.shape == X.shape; got Y {:?} and X {:?}",
                self.device, y.shape, x.shape
            )));
        }
        if blocks == 0 {
            return Ok(());
        }
        let mut src = x.data_ptr::<c_void>();
        let mut weight = scale.data_ptr::<c_void>();
        let mut dst = y.data_ptr_mut::<c_void>();
        if [(src, x.byte_size()), (weight, scale.byte_size())]
            .into_iter()
            .any(|(ptr, len)| overlaps(ptr.addr(), len, dst.addr(), y.byte_size()))
        {
            return Err(unavailable("bind Y in storage disjoint from X and scale"));
        }
        let mut width = width as u64;
        let mut epsilon = self.spec.epsilon;
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut weight),
            ptr_arg(&mut dst),
            ptr_arg(&mut width),
            ptr_arg(&mut epsilon),
        ];
        // SAFETY: ABI, device, extent and disjointness were checked above, and
        // the buffers stay borrowed until the stream completes.
        unsafe {
            self.kernel.launch_with_shared(
                blocks,
                THREADS,
                THREADS * size_of::<f32>() as u32,
                &mut args,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Dim, NodeId, SymbolId, ValueId, static_shape};

    #[test]
    fn symbolic_batch_requires_a_known_compatible_scale_and_final_axis() {
        let mut node = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        let x = vec![Dim::Symbolic(SymbolId(0)), Dim::Static(576)];
        let check = |node: &Node, scale| {
            Spec::parse(node, 29)?.check_inputs(
                &[x.clone(), static_shape([scale])],
                &[DataType::Float32; 2],
                &[TensorLayout::contiguous(), TensorLayout::contiguous()],
            )
        };
        assert!(check(&node, 576).is_ok());
        assert!(
            check(&node, 512)
                .unwrap_err()
                .to_string()
                .contains("matching vector")
        );
        node.attributes.insert("axis".into(), Attribute::Int(1));
        assert!(check(&node, 576).is_ok());
        node.attributes.insert("axis".into(), Attribute::Int(0));
        assert!(
            check(&node, 576)
                .unwrap_err()
                .to_string()
                .contains("final axis")
        );
        node.attributes
            .insert("stash_type".into(), Attribute::Int(11));
        assert!(
            check(&node, 576)
                .unwrap_err()
                .to_string()
                .contains("stash_type")
        );
        assert!(Spec::parse(&node, 23).is_err());
    }
}
