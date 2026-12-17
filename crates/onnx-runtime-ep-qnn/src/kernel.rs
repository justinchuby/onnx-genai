//! Executable compiled QNN graph kernel (`QnnCompiledGraphKernel`) implementing
//! [`onnx_runtime_ep_api::Kernel`].

use std::ffi::{CString, c_void};
use std::sync::Arc;

use onnx_runtime_ep_api::{EpError, Kernel, TensorMut, TensorView};

use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_SUCCESS, QNN_TENSOR_DATA_FORMAT_DENSE, QNN_TENSOR_TYPE_APP_READ, QNN_TENSOR_TYPE_APP_WRITE,
    QNN_TENSOR_VERSION_1, QNN_TENSORMEMTYPE_MEMHANDLE, Qnn_ClientBuffer_t, Qnn_GraphHandle_t,
    Qnn_Tensor_t, Qnn_TensorUnion_t, Qnn_TensorV1_t, Qnn_TensorV1Data_t,
};
use crate::rpcmem::{RegisteredQnnMem, RpcMemBuffer};
use crate::shared_context::{IoTensorSpec, OwnedQnnTensor, QnnSharedContext};

/// Optional pre-registered `rpcmem` zero-copy staging slot for a graph I/O tensor.
struct ZeroCopySlot {
    mem: RegisteredQnnMem,
    /// Host pointer to the `rpcmem` allocation (valid while `mem` keeps `_backing` alive).
    host_ptr: *mut u8,
    byte_len: usize,
}

// SAFETY: `ZeroCopySlot` owns an exclusive `rpcmem` allocation synchronized by `QnnCompiledGraphKernel`.
unsafe impl Send for ZeroCopySlot {}
unsafe impl Sync for ZeroCopySlot {}

/// A finalized QNN graph bound to its owning [`QnnSharedContext`], ready for execution via
/// `QnnGraph_execute`.
#[derive(Clone)]
pub struct QnnCompiledGraphKernel {
    inner: Arc<CompiledGraphInner>,
}

struct CompiledGraphInner {
    shared_context: Arc<QnnSharedContext>,
    graph_name: String,
    graph_handle: Qnn_GraphHandle_t,
    inputs: Vec<IoTensorSpec>,
    outputs: Vec<IoTensorSpec>,
    /// Pre-built C strings + dimension arrays for zero-allocation execution.
    input_names: Vec<CString>,
    output_names: Vec<CString>,
    /// Optional `rpcmem` zero-copy bindings on HTP (synchronized via Mutex if used).
    zero_copy_inputs: Option<std::sync::Mutex<Vec<ZeroCopySlot>>>,
    zero_copy_outputs: Option<std::sync::Mutex<Vec<ZeroCopySlot>>>,
}

// SAFETY: `Qnn_GraphHandle_t` is owned by `shared_context` (`Arc<QnnSharedContext>`), which
// outlives `CompiledGraphInner`. Execution constructs fresh stack/local `Qnn_Tensor_t` arrays
// per call (or locks `zero_copy_*` when `rpcmem` staging is active).
unsafe impl Send for CompiledGraphInner {}
unsafe impl Sync for CompiledGraphInner {}

impl std::fmt::Debug for QnnCompiledGraphKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QnnCompiledGraphKernel")
            .field("backend", &self.inner.shared_context.backend())
            .field("graph_name", &self.inner.graph_name)
            .field("num_inputs", &self.inner.inputs.len())
            .field("num_outputs", &self.inner.outputs.len())
            .finish()
    }
}

impl QnnCompiledGraphKernel {
    /// Wrap a finalized or retrieved QNN graph handle and its boundary tensor specs.
    pub fn new(
        shared_context: Arc<QnnSharedContext>,
        graph_name: String,
        graph_handle: Qnn_GraphHandle_t,
        inputs: Vec<IoTensorSpec>,
        outputs: Vec<IoTensorSpec>,
    ) -> Result<Self> {
        let input_names = inputs
            .iter()
            .map(|spec| {
                CString::new(spec.qnn_name.as_str()).map_err(|_| QnnError::InvalidConfig {
                    field: "input.qnn_name",
                    reason: format!("input tensor name '{}' contains NUL", spec.qnn_name),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let output_names = outputs
            .iter()
            .map(|spec| {
                CString::new(spec.qnn_name.as_str()).map_err(|_| QnnError::InvalidConfig {
                    field: "output.qnn_name",
                    reason: format!("output tensor name '{}' contains NUL", spec.qnn_name),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let (zero_copy_inputs, zero_copy_outputs) =
            try_setup_rpcmem_slots(&shared_context, &inputs, &outputs);

        Ok(Self {
            inner: Arc::new(CompiledGraphInner {
                shared_context,
                graph_name,
                graph_handle,
                inputs,
                outputs,
                input_names,
                output_names,
                zero_copy_inputs: zero_copy_inputs.map(std::sync::Mutex::new),
                zero_copy_outputs: zero_copy_outputs.map(std::sync::Mutex::new),
            }),
        })
    }

    pub fn graph_name(&self) -> &str {
        &self.inner.graph_name
    }

    pub fn shared_context(&self) -> &Arc<QnnSharedContext> {
        &self.inner.shared_context
    }

    pub fn input_specs(&self) -> &[IoTensorSpec] {
        &self.inner.inputs
    }

    pub fn output_specs(&self) -> &[IoTensorSpec] {
        &self.inner.outputs
    }

    /// Execute the compiled QNN graph directly on caller-provided host byte slices.
    pub fn execute_raw(&self, inputs: &[&[u8]], outputs: &mut [&mut [u8]]) -> Result<()> {
        let backend = self.inner.shared_context.backend();
        if inputs.len() != self.inner.inputs.len() {
            return Err(QnnError::InvalidConfig {
                field: "inputs",
                reason: format!(
                    "QNN graph '{}' expected {} inputs, got {}",
                    self.inner.graph_name,
                    self.inner.inputs.len(),
                    inputs.len()
                ),
            });
        }
        if outputs.len() != self.inner.outputs.len() {
            return Err(QnnError::InvalidConfig {
                field: "outputs",
                reason: format!(
                    "QNN graph '{}' expected {} outputs, got {}",
                    self.inner.graph_name,
                    self.inner.outputs.len(),
                    outputs.len()
                ),
            });
        }

        for (spec, buf) in self.inner.inputs.iter().zip(inputs.iter()) {
            if buf.len() != spec.byte_len {
                return Err(QnnError::TensorByteMismatch {
                    backend,
                    tensor: spec.onnx_name.clone(),
                    expected_bytes: spec.byte_len,
                    actual_bytes: buf.len(),
                });
            }
        }
        for (spec, buf) in self.inner.outputs.iter().zip(outputs.iter()) {
            if buf.len() != spec.byte_len {
                return Err(QnnError::TensorByteMismatch {
                    backend,
                    tensor: spec.onnx_name.clone(),
                    expected_bytes: spec.byte_len,
                    actual_bytes: buf.len(),
                });
            }
        }

        let execute_fn = self
            .inner
            .shared_context
            .runtime()
            .vtable()
            .graphExecute
            .ok_or(QnnError::MissingVtableEntry {
                backend,
                entry: "graphExecute",
            })?;

        // Fast path: if `rpcmem` zero-copy slots were successfully registered on HTP, bind
        // their `Qnn_MemHandle_t` handles.
        if let (Some(zc_in_mtx), Some(zc_out_mtx)) =
            (&self.inner.zero_copy_inputs, &self.inner.zero_copy_outputs)
        {
            let zc_in = zc_in_mtx.lock().expect("zero_copy_inputs mutex poisoned");
            let zc_out = zc_out_mtx.lock().expect("zero_copy_outputs mutex poisoned");

            let mut in_dims_storage: Vec<Box<[u32]>> = self
                .inner
                .inputs
                .iter()
                .map(|s| s.dims.clone().into_boxed_slice())
                .collect();
            let mut out_dims_storage: Vec<Box<[u32]>> = self
                .inner
                .outputs
                .iter()
                .map(|s| s.dims.clone().into_boxed_slice())
                .collect();

            let mut qnn_inputs = Vec::with_capacity(self.inner.inputs.len());
            for (i, ((spec, slot), src)) in self
                .inner
                .inputs
                .iter()
                .zip(zc_in.iter())
                .zip(inputs.iter())
                .enumerate()
            {
                if !src.is_empty() {
                    debug_assert_eq!(slot.byte_len, src.len());
                    // SAFETY: `slot.host_ptr` points to `slot.byte_len == src.len()` writable bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), slot.host_ptr, src.len());
                    }
                }
                qnn_inputs.push(build_memhandle_tensor(
                    spec,
                    &self.inner.input_names[i],
                    QNN_TENSOR_TYPE_APP_WRITE,
                    &mut in_dims_storage[i],
                    slot.mem.raw_handle(),
                ));
            }

            let mut qnn_outputs = Vec::with_capacity(self.inner.outputs.len());
            for (i, (spec, slot)) in self.inner.outputs.iter().zip(zc_out.iter()).enumerate() {
                qnn_outputs.push(build_memhandle_tensor(
                    spec,
                    &self.inner.output_names[i],
                    QNN_TENSOR_TYPE_APP_READ,
                    &mut out_dims_storage[i],
                    slot.mem.raw_handle(),
                ));
            }

            // SAFETY: all tensor metadata, dim arrays, and mem handles stay live for `graphExecute`.
            let status = unsafe {
                execute_fn(
                    self.inner.graph_handle,
                    qnn_inputs.as_ptr(),
                    qnn_inputs.len() as u32,
                    qnn_outputs.as_mut_ptr(),
                    qnn_outputs.len() as u32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            if status != QNN_SUCCESS {
                return Err(QnnError::from_status(
                    backend,
                    "QnnGraph_execute(MEMHANDLE)",
                    status,
                    self.inner
                        .shared_context
                        .runtime()
                        .format_error_detail(status),
                ));
            }
            for (slot, dst) in zc_out.iter().zip(outputs.iter_mut()) {
                if !dst.is_empty() {
                    // SAFETY: `slot.host_ptr` has `slot.byte_len == dst.len()` readable bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(slot.host_ptr, dst.as_mut_ptr(), dst.len());
                    }
                }
            }
            return Ok(());
        }

        // Standard path: `QNN_TENSORMEMTYPE_RAW` client buffers pointing directly at host memory.
        // Build owned tensor descriptors so quant arrays and dims stay pinned during `graphExecute`.
        let mut owned_inputs: Vec<OwnedQnnTensor> = self
            .inner
            .inputs
            .iter()
            .map(|spec| {
                OwnedQnnTensor::new(
                    spec.qnn_id,
                    &spec.qnn_name,
                    QNN_TENSOR_TYPE_APP_WRITE,
                    spec.data_type,
                    &spec.dims,
                    &spec.quant,
                    None,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mut owned_outputs: Vec<OwnedQnnTensor> = self
            .inner
            .outputs
            .iter()
            .map(|spec| {
                OwnedQnnTensor::new(
                    spec.qnn_id,
                    &spec.qnn_name,
                    QNN_TENSOR_TYPE_APP_READ,
                    spec.data_type,
                    &spec.dims,
                    &spec.quant,
                    None,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let qnn_inputs: Vec<Qnn_Tensor_t> = owned_inputs
            .iter_mut()
            .zip(inputs.iter())
            .map(|(owned, buf)| {
                let mut t = owned.to_raw_tensor();
                t.body.v1.data.clientBuf = Qnn_ClientBuffer_t {
                    data: if buf.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        buf.as_ptr().cast_mut().cast::<c_void>()
                    },
                    dataSize: buf.len() as u32,
                };
                t
            })
            .collect();

        let mut qnn_outputs: Vec<Qnn_Tensor_t> = owned_outputs
            .iter_mut()
            .zip(outputs.iter_mut())
            .map(|(owned, buf)| {
                let mut t = owned.to_raw_tensor();
                t.body.v1.data.clientBuf = Qnn_ClientBuffer_t {
                    data: if buf.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        buf.as_mut_ptr().cast::<c_void>()
                    },
                    dataSize: buf.len() as u32,
                };
                t
            })
            .collect();

        // SAFETY: `owned_inputs`, `owned_outputs`, `inputs`, and `outputs` all outlive `execute_fn`.
        let status = unsafe {
            execute_fn(
                self.inner.graph_handle,
                qnn_inputs.as_ptr(),
                qnn_inputs.len() as u32,
                qnn_outputs.as_mut_ptr(),
                qnn_outputs.len() as u32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if status != QNN_SUCCESS {
            return Err(QnnError::from_status(
                backend,
                "QnnGraph_execute",
                status,
                format!(
                    "graph '{}': {}",
                    self.inner.graph_name,
                    self.inner
                        .shared_context
                        .runtime()
                        .format_error_detail(status)
                ),
            ));
        }
        Ok(())
    }
}

impl Kernel for QnnCompiledGraphKernel {
    fn execute(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> onnx_runtime_ep_api::Result<()> {
        let mut in_slices: Vec<&[u8]> = Vec::with_capacity(inputs.len());
        for (idx, view) in inputs.iter().enumerate() {
            if view.is_absent() {
                return Err(EpError::KernelFailed(format!(
                    "QNN graph '{}' received absent optional input at slot {idx}; QNN static graphs require concrete input tensors",
                    self.inner.graph_name
                )));
            }
            let expected = self
                .inner
                .inputs
                .get(idx)
                .map(|s| s.byte_len)
                .unwrap_or(view.byte_size());
            if !view.device.is_host_accessible() {
                return Err(EpError::KernelFailed(format!(
                    "QNN graph '{}' input slot {idx} is on non-host-accessible device {:?}; stage host-accessible buffers",
                    self.inner.graph_name, view.device
                )));
            }
            let actual = view.byte_size();
            if actual != expected {
                return Err(QnnError::TensorByteMismatch {
                    backend: self.inner.shared_context.backend(),
                    tensor: self
                        .inner
                        .inputs
                        .get(idx)
                        .map(|s| s.onnx_name.clone())
                        .unwrap_or_else(|| format!("input_{idx}")),
                    expected_bytes: expected,
                    actual_bytes: actual,
                }
                .into());
            }
            // SAFETY: `view` is host-accessible and valid for `actual` bytes at `byte_offset`.
            let slice = if actual == 0 {
                &[][..]
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        view.data.as_ptr::<u8>().add(view.byte_offset),
                        actual,
                    )
                }
            };
            in_slices.push(slice);
        }

        let mut out_slices: Vec<&mut [u8]> = Vec::with_capacity(outputs.len());
        for (idx, view) in outputs.iter_mut().enumerate() {
            if !view.device.is_host_accessible() {
                return Err(EpError::KernelFailed(format!(
                    "QNN graph '{}' output slot {idx} is on non-host-accessible device {:?}; stage host-accessible buffers",
                    self.inner.graph_name, view.device
                )));
            }
            let expected = self
                .inner
                .outputs
                .get(idx)
                .map(|s| s.byte_len)
                .unwrap_or(view.byte_size());
            let actual = view.byte_size();
            if actual != expected {
                return Err(QnnError::TensorByteMismatch {
                    backend: self.inner.shared_context.backend(),
                    tensor: self
                        .inner
                        .outputs
                        .get(idx)
                        .map(|s| s.onnx_name.clone())
                        .unwrap_or_else(|| format!("output_{idx}")),
                    expected_bytes: expected,
                    actual_bytes: actual,
                }
                .into());
            }
            // SAFETY: `view` is uniquely borrowed, host-accessible, and valid for `actual` bytes.
            let slice = if actual == 0 {
                &mut [][..]
            } else {
                unsafe {
                    std::slice::from_raw_parts_mut(
                        view.data.as_ptr::<u8>().add(view.byte_offset),
                        actual,
                    )
                }
            };
            out_slices.push(slice);
        }

        self.execute_raw(&in_slices, &mut out_slices)
            .map_err(EpError::from)
    }
}

fn build_memhandle_tensor(
    spec: &IoTensorSpec,
    cname: &CString,
    tensor_type: u32,
    dims: &mut Box<[u32]>,
    mem_handle: crate::ffi::Qnn_MemHandle_t,
) -> Qnn_Tensor_t {
    Qnn_Tensor_t {
        version: QNN_TENSOR_VERSION_1,
        body: Qnn_TensorUnion_t {
            v1: Qnn_TensorV1_t {
                id: spec.qnn_id,
                name: cname.as_ptr(),
                r#type: tensor_type,
                dataFormat: QNN_TENSOR_DATA_FORMAT_DENSE,
                dataType: spec.data_type,
                quantizeParams: Default::default(),
                rank: dims.len() as u32,
                dimensions: if dims.is_empty() {
                    std::ptr::null_mut()
                } else {
                    dims.as_mut_ptr()
                },
                memType: QNN_TENSORMEMTYPE_MEMHANDLE,
                data: Qnn_TensorV1Data_t {
                    memHandle: mem_handle,
                },
            },
        },
    }
}

fn try_setup_rpcmem_slots(
    shared_context: &Arc<QnnSharedContext>,
    inputs: &[IoTensorSpec],
    outputs: &[IoTensorSpec],
) -> (Option<Vec<ZeroCopySlot>>, Option<Vec<ZeroCopySlot>>) {
    let runtime = shared_context.runtime();
    let Some(rpcmem) = runtime.rpcmem() else {
        return (None, None);
    };
    if runtime.vtable().memRegister.is_none() {
        return (None, None);
    }
    let ctx_handle = shared_context.raw_context_handle();
    let allocate_slots = |specs: &[IoTensorSpec]| -> Option<Vec<ZeroCopySlot>> {
        let mut slots = Vec::with_capacity(specs.len());
        for spec in specs {
            if spec.byte_len == 0 || spec.quant.is_quantized() {
                return None;
            }
            let mut buf: RpcMemBuffer = rpcmem.allocate(spec.byte_len)?;
            let host_ptr = buf.as_mut_ptr();
            let fd = buf.fd();
            // SAFETY: `ctx_handle` belongs to live `shared_context` and `fd` was returned by `rpcmem`.
            let mem = unsafe {
                RegisteredQnnMem::register_ion(
                    Arc::clone(runtime),
                    ctx_handle,
                    spec.dims.clone(),
                    spec.data_type,
                    fd,
                    Some(buf),
                )
            }
            .ok()?;
            slots.push(ZeroCopySlot {
                mem,
                host_ptr,
                byte_len: spec.byte_len,
            });
        }
        Some(slots)
    };
    match (allocate_slots(inputs), allocate_slots(outputs)) {
        (Some(in_slots), Some(out_slots)) => (Some(in_slots), Some(out_slots)),
        _ => (None, None),
    }
}
