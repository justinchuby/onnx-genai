//! FP32 signal windows generated on the selected GPU.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile = unsafe extern "C" fn(i32, i32, *mut c_char, usize) -> *mut c_void;

#[repr(i32)]
#[derive(Clone, Copy)]
enum Kind {
    Hann,
    Hamming,
    Blackman,
}

pub(super) struct Window {
    kind: Kind,
    periodic: bool,
}

impl Window {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || opset < 17
            || !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || !matches!(shapes, [size] if size.is_empty())
            || node
                .attributes
                .keys()
                .any(|key| !matches!(key.as_str(), "periodic" | "output_datatype"))
        {
            return None;
        }
        let kind = match node.op_type.as_str() {
            "HannWindow" => Kind::Hann,
            "HammingWindow" => Kind::Hamming,
            "BlackmanWindow" => Kind::Blackman,
            _ => return None,
        };
        let periodic = match node.attr("periodic").map(|attr| attr.as_int()) {
            None | Some(Some(1)) => true,
            Some(Some(0)) => false,
            _ => return None,
        };
        if node
            .attr("output_datatype")
            .is_some_and(|attr| attr.as_int() != Some(i64::from(DataType::Float32.to_onnx())))
        {
            return None;
        }
        Some(Self { kind, periodic })
    }

    pub(super) fn supports(dtypes: &[DataType]) -> bool {
        matches!(dtypes, [DataType::Int32 | DataType::Int64])
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(WindowKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        })
    }
}

struct WindowKernel {
    spec: Window,
    backend: Arc<Backend>,
    graph: Mutex<Option<(i32, DeviceGraph)>>,
}

impl Kernel for WindowKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let fail = |reason: &str| EpError::KernelFailed(format!("ML Drift window: {reason}"));
        let ([size], [output]) = (inputs, outputs) else {
            return Err(fail("expected one size scalar and one output"));
        };
        if !Window::supports(&[size.dtype])
            || !size.shape.is_empty()
            || !size.device.is_host_accessible()
            || size.is_absent()
            || output.dtype != DataType::Float32
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(fail(
                "expected a host integer scalar size and dense FP32 output",
            ));
        }
        size.validate()?;
        output.validate()?;
        // SAFETY: the validated host input contains one scalar of the checked dtype.
        let count = unsafe {
            if size.dtype == DataType::Int64 {
                size.data_ptr::<i64>().read_unaligned()
            } else {
                i64::from(size.data_ptr::<i32>().read_unaligned())
            }
        };
        let count = i32::try_from(count)
            .ok()
            .filter(|count| (0..=i32::MAX - 3).contains(count))
            .ok_or_else(|| fail("size must be nonnegative and within GPU index limits"))?;
        if output.shape != [count as usize] {
            return Err(fail("output length does not match the runtime size"));
        }
        if count == 0 {
            return Ok(());
        }
        let parameter = count as f32 - f32::from(u8::from(!self.spec.periodic));
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| fail("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == count => graph,
            _ => {
                // SAFETY: the count and window kind are checked and the error buffer is live.
                let handle = unsafe {
                    (self.backend.compile_window)(
                        count,
                        self.spec.kind as i32,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        count,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile window", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let destination = output.data_ptr_mut::<f32>();
        let mut staging = Vec::<f32>::new();
        let pointer = if destination.is_aligned() {
            destination
        } else {
            staging.resize(count as usize, 0.0);
            staging.as_mut_ptr()
        };
        // SAFETY: the scalar parameter and output cover the compiled ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [std::ptr::from_ref(&parameter).cast()].as_ptr(),
                [pointer.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute window", &error));
        }
        if !staging.is_empty() {
            // SAFETY: staging and the validated output have equal logical byte lengths.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    staging.as_ptr().cast::<u8>(),
                    destination.cast(),
                    count as usize * size_of::<f32>(),
                );
            }
        }
        Ok(())
    }
}
