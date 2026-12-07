//! Compact nonzero positions, then generate ONNX axis-major indices on the GPU.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{
    EpError, HostOutputBytes, Kernel, KernelSizedOutput, Result, TensorMut, TensorView,
    resources::KernelExecutionContext,
};
use onnx_runtime_ir::{DataType, Graph, Node, checked_numel};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile = unsafe extern "C" fn(i32, i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn claims(node: &Node, graph: &Graph, opset: u64) -> bool {
    if !node.is_default_domain()
        || node.op_type != "NonZero"
        || opset < 9
        || !node.attributes.is_empty()
    {
        return false;
    }
    let ([Some(input)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return false;
    };
    supports(graph.value(*input).dtype, opset) && graph.value(*output).dtype == DataType::Int64
}

fn supports(dtype: DataType, opset: u64) -> bool {
    use DataType::*;
    matches!(
        dtype,
        Bool | Int8
            | Uint8
            | Int16
            | Uint16
            | Int32
            | Uint32
            | Int64
            | Uint64
            | Float16
            | Float32
            | Float64
            | Complex64
            | Complex128
    ) || (dtype == BFloat16 && opset >= 13)
}

pub(super) fn prepare(backend: Arc<Backend>, opset: u64) -> Box<dyn Kernel> {
    Box::new(NonZero {
        backend,
        opset,
        compiled: Mutex::new(None),
    })
}

struct NonZero {
    backend: Arc<Backend>,
    opset: u64,
    compiled: Mutex<Option<([i32; 2], DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift NonZero: {reason}"))
}

fn nonzero_positions(input: &TensorView, count: usize) -> Result<Vec<i32>> {
    use DataType::*;
    let width = input.dtype.byte_size();
    let ptr = input.data_ptr::<u8>();
    // SAFETY: input is dense host storage with count validated, fixed-width elements.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, count * width) };
    let predicate: fn(&[u8]) -> bool = match input.dtype {
        Float16 | BFloat16 => {
            |v| u16::from_ne_bytes(v.try_into().expect("two bytes")) & 0x7fff != 0
        }
        Float32 | Complex64 => |v| {
            v.chunks_exact(4).any(|component| {
                u32::from_ne_bytes(component.try_into().expect("four bytes")) & 0x7fff_ffff != 0
            })
        },
        Float64 | Complex128 => |v| {
            v.chunks_exact(8).any(|component| {
                u64::from_ne_bytes(component.try_into().expect("eight bytes"))
                    & 0x7fff_ffff_ffff_ffff
                    != 0
            })
        },
        _ => |v| v.iter().any(|&byte| byte != 0),
    };
    let mut positions = Vec::new();
    for (index, value) in bytes.chunks_exact(width).enumerate() {
        if predicate(value) {
            if positions.len() == positions.capacity() {
                positions.try_reserve(1).map_err(|error| {
                    failure(format_args!(
                        "cannot grow the nonzero position list: {error}"
                    ))
                })?;
            }
            positions.push(index as i32);
        }
    }
    Ok(positions)
}

struct CoordinateWords(Vec<u32>);

impl AsRef<[u8]> for CoordinateWords {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: every word is initialized, and the slice shares the allocation's lifetime.
        unsafe {
            std::slice::from_raw_parts(
                self.0.as_ptr().cast(),
                std::mem::size_of_val(self.0.as_slice()),
            )
        }
    }
}

impl Kernel for NonZero {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> Result<()> {
        Err(failure(
            "use the kernel-sized output path for data-dependent coordinates",
        ))
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested_outputs: &[bool],
        _: KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        let [input] = inputs else {
            return Err(failure("expected one input tensor"));
        };
        if requested_outputs != [true]
            || input.is_absent()
            || !input.is_contiguous()
            || !input.device.is_host_accessible()
            || !supports(input.dtype, self.opset)
        {
            return Err(failure(
                "expected a dense host numeric or boolean input and one INT64 output",
            ));
        }
        input.validate()?;
        let rank = input.shape.len();
        let count = checked_numel(input.shape)
            .filter(|&count| count <= (i32::MAX - 3) as usize)
            .ok_or_else(|| failure("input element count exceeds the GPU index range"))?;
        let positions = if count == 0 {
            Vec::new()
        } else {
            nonzero_positions(input, count)?
        };
        let nnz = positions.len();
        let shape = vec![rank, nnz];
        if rank == 0 || nnz == 0 {
            return Ok(vec![Some(KernelSizedOutput {
                shape,
                dtype: DataType::Int64,
                bytes: Vec::new().into(),
            })]);
        }
        let words = rank
            .checked_mul(nnz)
            .and_then(|n| n.checked_mul(2))
            .filter(|&n| n <= (i32::MAX - 3) as usize)
            .ok_or_else(|| failure("output coordinate storage exceeds the GPU index range"))?;
        let mut metadata = vec![0i32; 2 * rank];
        let mut stride = 1i32;
        for (axis, &extent) in input.shape.iter().enumerate().rev() {
            metadata[axis * 2] = stride;
            metadata[axis * 2 + 1] = extent as i32;
            stride *= extent as i32;
        }

        let mut output = Vec::<u32>::new();
        output.try_reserve_exact(words).map_err(|error| {
            failure(format_args!(
                "cannot allocate {words} output words: {error}"
            ))
        })?;
        output.resize(words, 0);
        let key = [rank as i32, nnz as i32];
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                // SAFETY: geometry meets GPU index limits and the diagnostic buffer is live.
                let handle = unsafe {
                    (self.backend.compile_nonzero)(key[0], key[1], error.as_mut_ptr(), error.len())
                };
                &cache
                    .insert((
                        key,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile NonZero", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: dense positions, axis metadata and output span the compiled ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [positions.as_ptr().cast(), metadata.as_ptr().cast()].as_ptr(),
                [output.as_mut_ptr().cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute NonZero", &error));
        }
        Ok(vec![Some(KernelSizedOutput {
            shape,
            dtype: DataType::Int64,
            bytes: HostOutputBytes::retain(CoordinateWords(output)),
        })])
    }
}
