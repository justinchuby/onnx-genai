//! FP32 sampling from runtime 2-D and volumetric grids.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DriftKernel, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, i32, i32, i32, i32, i32, *mut c_char, usize) -> *mut c_void;

#[derive(Clone, Copy, PartialEq)]
#[repr(i32)]
enum Mode {
    Nearest,
    Linear,
    Cubic,
}

#[derive(Clone, Copy)]
#[repr(i32)]
enum Padding {
    Zeros,
    Border,
    Reflection,
}

pub(super) struct GridSample {
    rank: usize,
    mode: Mode,
    padding: Padding,
    align_corners: bool,
}

impl GridSample {
    pub(super) fn parse(node: &Node, opset: u64, ranks: &[usize]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "GridSample"
            || opset < 16
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node
                .attributes
                .keys()
                .any(|key| !matches!(key.as_str(), "mode" | "padding_mode" | "align_corners"))
        {
            return None;
        }
        let rank = match ranks {
            [4, 4] => 2,
            [5, 5] if opset >= 20 => 3,
            _ => return None,
        };
        let mode = match node.attr("mode").map(|attr| attr.as_str()) {
            None => Mode::Linear,
            Some(Some("nearest")) => Mode::Nearest,
            Some(Some("bilinear")) if opset < 20 => Mode::Linear,
            Some(Some("linear")) if opset >= 20 => Mode::Linear,
            Some(Some("bicubic")) if rank == 2 && opset < 20 => Mode::Cubic,
            Some(Some("cubic")) if rank == 2 && opset >= 20 => Mode::Cubic,
            _ => return None,
        };
        let padding = match node.attr("padding_mode").map(|attr| attr.as_str()) {
            None | Some(Some("zeros")) => Padding::Zeros,
            Some(Some("border")) => Padding::Border,
            Some(Some("reflection")) => Padding::Reflection,
            _ => return None,
        };
        let align_corners = match node.attr("align_corners").map(|attr| attr.as_int()) {
            None | Some(Some(0)) => false,
            Some(Some(1)) => true,
            _ => return None,
        };
        Some(Self {
            rank,
            mode,
            padding,
            align_corners,
        })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(GridSampleKernel {
            spec: self,
            backend,
            compiled: Mutex::new(None),
        })
    }
}

struct GridSampleKernel {
    spec: GridSample,
    backend: Arc<Backend>,
    compiled: Mutex<Option<DriftKernel>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift GridSample: {reason}"))
}

impl Kernel for GridSampleKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input, grid], [output]) = (inputs, &mut *outputs) else {
            return Err(failure("expected X, grid and one sampled output"));
        };
        let rank = self.spec.rank;
        if input.shape.len() != rank + 2
            || grid.shape.len() != rank + 2
            || grid.shape[0] != input.shape[0]
            || grid.shape[rank + 1] != rank
        {
            return Err(failure(format_args!(
                "expected X [N,C,spatial...] and grid [N,spatial...,{rank}] with equal batch, got {:?} and {:?}",
                input.shape, grid.shape
            )));
        }
        let expected = [&input.shape[..2], &grid.shape[1..rank + 1]].concat();
        if output.shape != expected
            || input.dtype != DataType::Float32
            || grid.dtype != DataType::Float32
            || output.dtype != DataType::Float32
        {
            return Err(failure(format_args!(
                "expected FP32 inputs and output with shape {expected:?}"
            )));
        }
        for input in inputs {
            input.validate()?;
        }
        output.validate()?;
        if expected.contains(&0) {
            return Ok(());
        }
        if input.shape[2..].contains(&0) {
            return Err(failure(
                "input spatial extents must be positive for a nonempty output",
            ));
        }
        let product = |shape: &[usize]| {
            shape
                .iter()
                .try_fold(1usize, |value, &n| value.checked_mul(n))
                .filter(|&n| n <= (i32::MAX - 3) as usize)
                .map(|n| n as i32)
                .ok_or_else(|| failure("tensor shape exceeds signed GPU index range"))
        };
        product(input.shape)?;
        product(grid.shape)?;
        product(output.shape)?;
        let points = product(&grid.shape[1..rank + 1])?;
        let mut geometry = [1; 5];
        geometry[0] = input.shape[0] as i32;
        geometry[1] = input.shape[1] as i32;
        for (destination, &dimension) in geometry[5 - rank..].iter_mut().zip(&input.shape[2..]) {
            *destination = dimension as i32;
        }
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let kernel = match cache.as_ref() {
            Some(kernel)
                if kernel.input_shapes[0] == input.shape
                    && kernel.input_shapes[1] == grid.shape =>
            {
                kernel
            }
            _ => {
                let mut error = [0; 1024];
                // SAFETY: the geometry arrays and diagnostic buffer are valid, and dimensions passed index checks.
                let handle = unsafe {
                    (self.backend.compile_grid_sample)(
                        geometry.as_ptr(),
                        points,
                        rank as i32,
                        self.spec.mode as i32,
                        self.spec.padding as i32,
                        i32::from(self.spec.align_corners),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                cache.insert(DriftKernel {
                    handle: NonNull::new(handle)
                        .ok_or_else(|| diagnostic("compile GridSample", &error))?,
                    input_shapes: vec![input.shape.to_vec(), grid.shape.to_vec()],
                    output_shapes: vec![Some(expected)],
                    backend: Arc::clone(&self.backend),
                })
            }
        };
        kernel.execute(inputs, outputs)
    }
}
