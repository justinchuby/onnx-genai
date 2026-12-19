use std::ffi::c_void;
use std::sync::Arc;

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{
    DataType, DeviceId, Node, Shape, TensorLayout, checked_numel,
    dequantize_packed::Format,
    gguf_functions::{self, VerifiedGgufOp},
};

use crate::hip::{HipKernel, overlaps, ptr_arg};

const TILE_LANES: u32 = 32;
const THREADS: u32 = 256;

#[derive(Clone, Copy)]
pub(crate) enum Encoding {
    Q8,
    Q5,
    Q4K,
    Q6K,
}

impl Encoding {
    fn from_format(format: Format) -> Option<Self> {
        Some(match format {
            Format::Q8_0 => Self::Q8,
            Format::Q5_0 => Self::Q5,
            Format::Q4K => Self::Q4K,
            Format::Q6K => Self::Q6K,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Geometry {
    pub(crate) encoding: Encoding,
    width: usize,
    depth: usize,
    packed_bytes: usize,
}

impl Geometry {
    pub(crate) fn from_spec(node: &Node, opset: u64, spec: Option<VerifiedGgufOp>) -> Result<Self> {
        let Some(VerifiedGgufOp::PackedMulMat(spec)) = spec else {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU node '{}' requires a verified portable pkg.gguf MulMat function; use the canonical GGUF lowering",
                node.name
            )));
        };
        let Some(encoding) = Encoding::from_format(spec.format).filter(|_| {
            opset == gguf_functions::VERSION as u64
                && spec.activation_dtype == DataType::Float32
                && spec.output_dtype == DataType::Float32
                && matches!(node.inputs(), [Some(_), Some(_)])
                && matches!(node.outputs(), [Some(_)])
        }) else {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU GGUF node '{}' at opset {opset} has {:?} weights and {:?} -> {:?} compute; bind canonical Q8_0, Q5_0, Q4_K or Q6_K packed weights with FP32 input/output",
                node.name, spec.format, spec.activation_dtype, spec.output_dtype
            )));
        };
        let width = usize::try_from(spec.width).unwrap_or(0);
        let depth = usize::try_from(spec.depth).unwrap_or(0);
        let (elements, bytes) = spec.format.block();
        let packed_bytes = (width > 0 && depth > 0 && depth.is_multiple_of(elements))
            .then(|| (depth / elements).checked_mul(width)?.checked_mul(bytes))
            .flatten()
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| EpError::KernelFailed(format!(
                "AMD GPU {} weight geometry [{}, {}] is unrepresentable; use positive [N,K] with complete blocks and an addressable packed size",
                spec.format.name(), spec.width, spec.depth,
            )))?;
        Ok(Self {
            encoding,
            width,
            depth,
            packed_bytes,
        })
    }

    pub(crate) fn check_inputs(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        if dtypes != [DataType::Float32, DataType::Uint8] {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU packed projection requires FP32 activation and UINT8 packed weights, got {dtypes:?}; use the canonical GGUF lowering"
            )));
        }
        let ([x, w], [x_layout, w_layout]) = (shapes, layouts) else {
            return Err(EpError::KernelFailed(
                "AMD GPU packed projection needs shape and layout metadata for both inputs".into(),
            ));
        };
        if x.last().and_then(|dim| dim.as_static()) != Some(self.depth)
            || !matches!(w.as_slice(), [bytes] if bytes.as_static() == Some(self.packed_bytes))
        {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU packed projection expects activation depth {} and packed weight shape [{}], got {x:?} and {w:?}; preserve the original GGUF block bytes",
                self.depth, self.packed_bytes
            )));
        }
        let concrete_x = nxrt_ir::as_static_shape(x);
        let x_contiguous = x_layout.strides.is_none()
            || concrete_x
                .as_ref()
                .is_some_and(|shape| x_layout.is_contiguous(shape));
        if !x_contiguous || !w_layout.is_contiguous(&[self.packed_bytes]) {
            return Err(EpError::KernelFailed(
                "AMD GPU packed projection requires contiguous device tensors; materialize strided operands before binding".into(),
            ));
        }
        if let Some(x) = concrete_x {
            self.validate_geometry(&x, &[self.packed_bytes])?;
        }
        Ok(())
    }

    fn validate_geometry(&self, x: &[usize], w: &[usize]) -> Result<(usize, u32)> {
        if x.last() != Some(&self.depth) || w != [self.packed_bytes] {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU packed projection expects activation depth {} and packed weight shape [{}], got {x:?} and {w:?}; bind the canonical dense input views",
                self.depth, self.packed_bytes
            )));
        }
        let rows = checked_numel(&x[..x.len() - 1]);
        let outputs = rows
            .and_then(|count| count.checked_mul(self.width))
            .filter(|&count| count <= isize::MAX as usize / size_of::<f32>())
            .ok_or_else(|| EpError::KernelFailed(format!(
                "AMD GPU packed projection output with activation {x:?} and width {} is too large; split the activation batch",
                self.width
            )))?;
        let blocks = u32::try_from(outputs.div_ceil((THREADS / TILE_LANES) as usize))
            .ok()
            // HIP requires gridDim.x * blockDim.x < 2^32.
            .filter(|&blocks| blocks.checked_mul(THREADS).is_some())
            .ok_or_else(|| EpError::KernelFailed(format!(
                "AMD GPU packed projection needs too many blocks for {outputs} outputs; split the activation batch"
            )))?;
        Ok((outputs, blocks))
    }
}

pub(crate) struct Projection {
    geometry: Geometry,
    module: Arc<HipKernel>,
    device: DeviceId,
}

impl Projection {
    pub(crate) fn new(
        geometry: Geometry,
        module: Arc<HipKernel>,
        device: DeviceId,
        shapes: &[Vec<usize>],
    ) -> Result<Self> {
        let [x, w] = shapes else {
            return Err(EpError::KernelFailed(
                "AMD GPU packed projection needs activation and packed weight shapes".into(),
            ));
        };
        geometry.validate_geometry(x, w)?;
        Ok(Self {
            geometry,
            module,
            device,
        })
    }
}

impl Kernel for Projection {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([x, w], [y]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "AMD GPU packed projection needs two inputs and one output; bind all tensor ports"
                    .into(),
            ));
        };
        let (elements, blocks) = self.geometry.validate_geometry(x.shape, w.shape)?;
        let x_leading = &x.shape[..x.shape.len() - 1];
        if y.shape.split_last() != Some((&self.geometry.width, x_leading)) {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU packed projection output shape {:?} does not match activation leading axes {x_leading:?} and width {}; bind the inferred dense output",
                y.shape, self.geometry.width
            )));
        }
        x.validate()?;
        w.validate()?;
        y.validate()?;
        if x.device != self.device
            || w.device != self.device
            || y.device != self.device
            || x.dtype != DataType::Float32
            || w.dtype != DataType::Uint8
            || y.dtype != DataType::Float32
            || !x.is_contiguous()
            || !w.is_contiguous()
            || !y.is_contiguous()
            || y.is_absent()
            || (elements != 0 && (x.is_absent() || w.is_absent()))
        {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU packed projection requires contiguous FP32/UINT8 inputs and FP32 output on {:?}; received {:?}/{:?} -> {:?}, on {:?}/{:?} -> {:?}",
                self.device, x.dtype, w.dtype, y.dtype, x.device, w.device, y.device
            )));
        }
        if elements == 0 {
            return Ok(());
        }
        let mut x_ptr = x.data_ptr::<c_void>();
        let mut w_ptr = w.data_ptr::<c_void>();
        let mut y_ptr = y.data_ptr_mut::<c_void>();
        for (src_ptr, bytes) in [(x_ptr, x.byte_size()), (w_ptr, w.byte_size())] {
            if overlaps(src_ptr.addr(), bytes, y_ptr.addr(), y.byte_size()) {
                return Err(EpError::KernelFailed(
                    "AMD GPU packed projection output overlaps an input; bind disjoint device storage".into(),
                ));
            }
        }
        let (mut depth, mut width, mut count) = (
            self.geometry.depth as u64,
            self.geometry.width as u64,
            elements as u64,
        );
        let mut args = [
            ptr_arg(&mut x_ptr),
            ptr_arg(&mut w_ptr),
            ptr_arg(&mut y_ptr),
            ptr_arg(&mut depth),
            ptr_arg(&mut width),
            ptr_arg(&mut count),
        ];
        // SAFETY: Parameter pointers match packed_projection.hip's ABI. Validated
        // resident tensor buffers remain borrowed through launch completion.
        unsafe { self.module.launch(blocks, THREADS, &mut args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn launch_rejects_a_padded_grid_with_two_to_the_32_threads() {
        let geometry = Geometry {
            encoding: Encoding::Q8,
            width: 65_536,
            depth: 1_024,
            packed_bytes: 65_536 * (1_024 / 32) * 34,
        };
        assert!(
            geometry
                .validate_geometry(&[2_047, 1_024], &[geometry.packed_bytes])
                .is_ok()
        );
        assert!(
            geometry
                .validate_geometry(&[2_048, 1_024], &[geometry.packed_bytes])
                .is_err()
        );
        let geometry = Geometry {
            width: 1,
            ..geometry
        };
        let first_invalid = ((u32::MAX / THREADS) * (THREADS / TILE_LANES)) as usize + 1;
        assert!(
            geometry
                .validate_geometry(&[first_invalid - 1, 1_024], &[geometry.packed_bytes])
                .is_ok()
        );
        assert!(
            geometry
                .validate_geometry(&[first_invalid, 1_024], &[geometry.packed_bytes])
                .is_err()
        );
    }
}
