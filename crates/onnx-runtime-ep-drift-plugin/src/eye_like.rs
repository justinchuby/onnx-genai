use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, eye_like::Attributes};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, u32, u32, *mut c_char, usize) -> *mut c_void;

pub(super) struct EyeLike {
    shape: [usize; 2],
    attributes: Attributes,
    opset: u64,
}

impl EyeLike {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "EyeLike"
            || opset < 9
            || node
                .attributes
                .keys()
                .any(|name| !matches!(name.as_str(), "k" | "dtype"))
            || !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return None;
        }
        let [input] = shapes else { return None };
        let shape = input.as_slice().try_into().ok()?;
        let attributes = Attributes::parse(node).ok()?;
        attributes.resolve_dtype(opset, None).ok()?;
        Some(Self {
            shape,
            attributes,
            opset,
        })
    }

    fn words(&self, dtype: DataType) -> Option<usize> {
        let [rows, cols] = self.shape;
        let size = rows.checked_mul(cols)?;
        if rows.max(cols).max(size) > (i32::MAX - 3) as usize {
            return None;
        }
        let words = size.checked_mul(dtype.byte_size())?.div_ceil(4);
        (words <= (i32::MAX - 3) as usize).then_some(words)
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        cfg!(target_endian = "little")
            && matches!(dtypes, [input] if self.attributes.resolve_dtype(self.opset, Some(*input))
                .ok().flatten().is_some_and(|dtype| self.words(dtype).is_some()))
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(EyeKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        })
    }
}

struct EyeKernel {
    spec: EyeLike,
    backend: Arc<Backend>,
    graph: Mutex<Option<(DataType, DeviceGraph)>>,
}

impl Kernel for EyeKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift EyeLike requires one matrix and one output".into(),
            ));
        };
        let dtype = self
            .spec
            .attributes
            .resolve_dtype(self.spec.opset, Some(input.dtype))
            .map_err(EpError::KernelFailed)?
            .ok_or_else(|| {
                EpError::KernelFailed("ML Drift EyeLike could not resolve dtype".into())
            })?;
        if input.shape != self.spec.shape
            || output.shape != self.spec.shape
            || output.dtype != dtype
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift EyeLike needs a matrix and dense host {dtype:?} output with shape {:?}",
                self.spec.shape
            )));
        }
        output.validate()?;
        let words = self.spec.words(dtype).ok_or_else(|| {
            EpError::KernelFailed("ML Drift EyeLike matrix exceeds backend index limits".into())
        })?;
        if words == 0 {
            return Ok(());
        }
        let width = dtype.byte_size();
        let bytes = self.spec.shape.iter().product::<usize>() * width;
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift EyeLike graph lock is poisoned".into()))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == dtype => graph,
            _ => {
                let [rows, cols] = self.spec.shape.map(|dim| dim as i32);
                let diagonal = self
                    .spec
                    .attributes
                    .k
                    .clamp(-i64::from(rows), i64::from(cols)) as i32;
                let geometry = [rows, cols, diagonal, width as i32];
                let one = match dtype {
                    DataType::Float16 => 0x3c00,
                    DataType::BFloat16 => 0x3f80,
                    DataType::Float32 => u64::from(1.0f32.to_bits()),
                    DataType::Float64 => 1.0f64.to_bits(),
                    _ => 1,
                };
                // SAFETY: geometry is a validated four-integer descriptor.
                let handle = unsafe {
                    (self.backend.compile_eye_like)(
                        geometry.as_ptr(),
                        one as u32,
                        (one >> 32) as u32,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        dtype,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile EyeLike", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let destination = output.data_ptr_mut::<u8>();
        let mut staged = Vec::<u32>::new();
        let pointer = if bytes.is_multiple_of(4) && destination.cast::<u32>().is_aligned() {
            destination.cast::<c_void>()
        } else {
            staged.resize(words, 0);
            staged.as_mut_ptr().cast()
        };
        let zero = 0i32;
        // SAFETY: the one scalar input and output words cover the compiled ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [std::ptr::from_ref(&zero).cast()].as_ptr(),
                [pointer].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute EyeLike", &error));
        }
        if !staged.is_empty() {
            // SAFETY: staging and the validated output cover the logical byte count.
            unsafe {
                std::ptr::copy_nonoverlapping(staged.as_ptr().cast::<u8>(), destination, bytes)
            };
        }
        Ok(())
    }
}
