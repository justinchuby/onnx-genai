//! Executable compiled QNN graph kernel (`QnnCompiledGraphKernel`) implementing
//! [`onnx_runtime_ep_api::Kernel`].

use std::ffi::{CString, c_void};
use std::sync::Arc;

use onnx_runtime_ep_api::{EpError, Kernel, TensorMut, TensorView};

use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_SUCCESS, QNN_TENSOR_DATA_FORMAT_DENSE, QNN_TENSOR_TYPE_APP_READ, QNN_TENSOR_TYPE_APP_WRITE,
    QNN_TENSOR_VERSION_1, QNN_TENSORMEMTYPE_MEMHANDLE, Qnn_ClientBuffer_t, Qnn_GraphHandle_t,
    Qnn_Tensor_t, Qnn_Tensor_t__bindgen_ty_1, Qnn_TensorV1_t, Qnn_TensorV1_t__bindgen_ty_1,
    qnn_quantize_params_undefined,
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

/// Pre-allocated raw `Qnn_Tensor_t` descriptors backed by pinned [`OwnedQnnTensor`]
/// metadata so `QnnCompiledGraphKernel::execute_raw` performs **zero heap allocations**
/// on the decode/prefill hot path.
///
/// Field drop order is significant: `raw_inputs` / `raw_outputs` drop before
/// `_owned_inputs` / `_owned_outputs`.
struct PreparedRawIo {
    raw_inputs: Vec<Qnn_Tensor_t>,
    raw_outputs: Vec<Qnn_Tensor_t>,
    initialized: bool,
    _owned_inputs: Box<[OwnedQnnTensor]>,
    _owned_outputs: Box<[OwnedQnnTensor]>,
}

// SAFETY: `PreparedRawIo` is exclusively accessed under `Mutex`, and all raw pointers
// inside `raw_inputs` / `raw_outputs` point either to `_owned_inputs` / `_owned_outputs`
// (which never move or reallocate after `initialized = true`) or to caller slices updated
// for the duration of one synchronous `QnnGraph_execute` call.
unsafe impl Send for PreparedRawIo {}

impl PreparedRawIo {
    fn new(inputs: &[IoTensorSpec], outputs: &[IoTensorSpec]) -> Result<Self> {
        let owned_inputs = inputs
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
            .collect::<Result<Vec<_>>>()?
            .into_boxed_slice();
        let owned_outputs = outputs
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
            .collect::<Result<Vec<_>>>()?
            .into_boxed_slice();
        Ok(Self {
            raw_inputs: Vec::with_capacity(inputs.len()),
            raw_outputs: Vec::with_capacity(outputs.len()),
            initialized: false,
            _owned_inputs: owned_inputs,
            _owned_outputs: owned_outputs,
        })
    }

    /// Materialize the `Qnn_Tensor_t` template arrays once (after `self` is pinned inside
    /// `Arc<CompiledGraphInner>` so internal pointers stay valid under Stacked Borrows).
    fn ensure_initialized(&mut self) {
        if !self.initialized {
            self.raw_inputs.clear();
            for owned in self._owned_inputs.iter_mut() {
                self.raw_inputs.push(owned.to_raw_tensor());
            }
            self.raw_outputs.clear();
            for owned in self._owned_outputs.iter_mut() {
                self.raw_outputs.push(owned.to_raw_tensor());
            }
            self.initialized = true;
        }
    }
}

/// Pre-allocated `rpcmem` zero-copy staging state (initialized once, zero allocations per call).
struct ZeroCopyState {
    raw_inputs: Vec<Qnn_Tensor_t>,
    raw_outputs: Vec<Qnn_Tensor_t>,
    initialized: bool,
    in_slots: Box<[ZeroCopySlot]>,
    out_slots: Box<[ZeroCopySlot]>,
    _in_dims: Box<[Box<[u32]>]>,
    _out_dims: Box<[Box<[u32]>]>,
}

// SAFETY: accessed exclusively under `Mutex`; raw descriptors reference pinned `_in_dims` /
// `_out_dims`, `CompiledGraphInner::{input_names, output_names}`, and `in_slots` / `out_slots`.
unsafe impl Send for ZeroCopyState {}

/// A finalized QNN graph bound to its owning [`QnnSharedContext`], ready for execution via
/// `QnnGraph_execute`.
#[derive(Clone)]
pub struct QnnCompiledGraphKernel {
    inner: Arc<CompiledGraphInner>,
}

struct CompiledGraphInner {
    /// Optional `rpcmem` zero-copy bindings on HTP (zero allocations per `execute_raw` call).
    /// Declared BEFORE `shared_context` (and explicitly cleared in `Drop`) so every
    /// `RegisteredQnnMem` calls `QnnMem_deRegister` while `QnnContext_Handle_t` is still live.
    zero_copy: Option<std::sync::Mutex<ZeroCopyState>>,
    /// Pre-allocated raw client-buffer descriptors (zero allocations per `execute_raw` call).
    prepared_raw: std::sync::Mutex<PreparedRawIo>,
    /// Pre-built C strings for zero-copy descriptor initialization.
    input_names: Box<[CString]>,
    output_names: Box<[CString]>,
    inputs: Vec<IoTensorSpec>,
    outputs: Vec<IoTensorSpec>,
    graph_name: String,
    graph_handle: Qnn_GraphHandle_t,
    shared_context: Arc<QnnSharedContext>,
}

impl Drop for CompiledGraphInner {
    fn drop(&mut self) {
        // Explicitly deregister any `QnnMem` handles before `shared_context` can drop and call
        // `QnnContext_free`.
        self.zero_copy = None;
    }
}

// SAFETY: `Qnn_GraphHandle_t` is owned by `shared_context` (`Arc<QnnSharedContext>`), which
// outlives `CompiledGraphInner`. Execution synchronizes access to pre-allocated descriptor
// tables via `Mutex` (`prepared_raw` / `zero_copy`).
unsafe impl Send for CompiledGraphInner {}
unsafe impl Sync for CompiledGraphInner {}

impl std::fmt::Debug for QnnCompiledGraphKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QnnCompiledGraphKernel")
            .field("backend", &self.inner.shared_context.backend())
            .field("graph_name", &self.inner.graph_name)
            .field("num_inputs", &self.inner.inputs.len())
            .field("num_outputs", &self.inner.outputs.len())
            .field("zero_copy", &self.inner.zero_copy.is_some())
            .finish()
    }
}

impl QnnCompiledGraphKernel {
    /// Retrieve and wrap a finalized graph owned by `shared_context` by name.
    ///
    /// Because the `Qnn_GraphHandle_t` is resolved directly from `shared_context`,
    /// safe callers cannot bind a stale or foreign graph handle.
    pub fn new(
        shared_context: Arc<QnnSharedContext>,
        graph_name: String,
        inputs: Vec<IoTensorSpec>,
        outputs: Vec<IoTensorSpec>,
    ) -> Result<Self> {
        let graph_handle = shared_context.retrieve_graph(&graph_name)?;
        // SAFETY: `graph_handle` was just resolved from `shared_context`.
        unsafe { Self::from_raw_handle(shared_context, graph_name, graph_handle, inputs, outputs) }
    }

    /// Wrap a raw `Qnn_GraphHandle_t` and its boundary tensor specs.
    ///
    /// # Safety
    /// `graph_handle` must be a valid, finalized `Qnn_GraphHandle_t` owned by `shared_context`,
    /// and `inputs`/`outputs` must accurately describe its QNN tensor boundary metadata.
    pub unsafe fn from_raw_handle(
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
            .collect::<Result<Vec<_>>>()?
            .into_boxed_slice();
        let output_names = outputs
            .iter()
            .map(|spec| {
                CString::new(spec.qnn_name.as_str()).map_err(|_| QnnError::InvalidConfig {
                    field: "output.qnn_name",
                    reason: format!("output tensor name '{}' contains NUL", spec.qnn_name),
                })
            })
            .collect::<Result<Vec<_>>>()?
            .into_boxed_slice();

        let prepared_raw = PreparedRawIo::new(&inputs, &outputs)?;
        let zero_copy = match try_setup_rpcmem_slots(&shared_context, &inputs, &outputs) {
            (Some(in_slots), Some(out_slots)) => {
                let in_dims = inputs
                    .iter()
                    .map(|s| s.dims.clone().into_boxed_slice())
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
                let out_dims = outputs
                    .iter()
                    .map(|s| s.dims.clone().into_boxed_slice())
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
                Some(std::sync::Mutex::new(ZeroCopyState {
                    raw_inputs: Vec::with_capacity(inputs.len()),
                    raw_outputs: Vec::with_capacity(outputs.len()),
                    initialized: false,
                    in_slots: in_slots.into_boxed_slice(),
                    out_slots: out_slots.into_boxed_slice(),
                    _in_dims: in_dims,
                    _out_dims: out_dims,
                }))
            }
            _ => None,
        };

        Ok(Self {
            inner: Arc::new(CompiledGraphInner {
                shared_context,
                graph_name,
                graph_handle,
                inputs,
                outputs,
                input_names,
                output_names,
                prepared_raw: std::sync::Mutex::new(prepared_raw),
                zero_copy,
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

    /// Execute the compiled QNN graph directly on caller-provided host byte slices with
    /// zero per-call heap allocations on steady-state calls.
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

        // Fast path: if `rpcmem` zero-copy slots were registered on HTP, reuse their
        // pre-built `QNN_TENSORMEMTYPE_MEMHANDLE` descriptors with zero heap allocations.
        if let Some(zc_mtx) = &self.inner.zero_copy {
            let mut zc_guard = zc_mtx.lock().expect("zero_copy mutex poisoned");
            let ZeroCopyState {
                raw_inputs,
                raw_outputs,
                initialized,
                in_slots,
                out_slots,
                _in_dims,
                _out_dims,
            } = &mut *zc_guard;
            if !*initialized {
                raw_inputs.clear();
                for i in 0..self.inner.inputs.len() {
                    let mem_h = in_slots[i].mem.raw_handle();
                    raw_inputs.push(build_memhandle_tensor(
                        &self.inner.inputs[i],
                        &self.inner.input_names[i],
                        QNN_TENSOR_TYPE_APP_WRITE,
                        &mut _in_dims[i],
                        mem_h,
                    ));
                }
                raw_outputs.clear();
                for i in 0..self.inner.outputs.len() {
                    let mem_h = out_slots[i].mem.raw_handle();
                    raw_outputs.push(build_memhandle_tensor(
                        &self.inner.outputs[i],
                        &self.inner.output_names[i],
                        QNN_TENSOR_TYPE_APP_READ,
                        &mut _out_dims[i],
                        mem_h,
                    ));
                }
                *initialized = true;
            }

            for (slot, src) in in_slots.iter().zip(inputs.iter()) {
                if !src.is_empty() {
                    debug_assert_eq!(slot.byte_len, src.len());
                    // SAFETY: `slot.host_ptr` points to `slot.byte_len == src.len()` writable bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), slot.host_ptr, src.len());
                    }
                }
            }

            // SAFETY: all pre-built descriptors, dim arrays, and mem handles stay live for `graphExecute`.
            let status = unsafe {
                execute_fn(
                    self.inner.graph_handle,
                    raw_inputs.as_ptr(),
                    raw_inputs.len() as u32,
                    raw_outputs.as_mut_ptr(),
                    raw_outputs.len() as u32,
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
            for (slot, dst) in out_slots.iter().zip(outputs.iter_mut()) {
                if !dst.is_empty() {
                    // SAFETY: `slot.host_ptr` has `slot.byte_len == dst.len()` readable bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(slot.host_ptr, dst.as_mut_ptr(), dst.len());
                    }
                }
            }
            return Ok(());
        }

        // Standard zero-allocation path: reuse pre-built `QNN_TENSORMEMTYPE_RAW` descriptors
        // and patch only `clientBuf.{data, dataSize}` in place.
        let mut prepared = self
            .inner
            .prepared_raw
            .lock()
            .expect("prepared_raw mutex poisoned");
        prepared.ensure_initialized();

        for (raw, buf) in prepared.raw_inputs.iter_mut().zip(inputs.iter()) {
            raw.__bindgen_anon_1.v1.__bindgen_anon_1.clientBuf = Qnn_ClientBuffer_t {
                data: if buf.is_empty() {
                    std::ptr::null_mut()
                } else {
                    buf.as_ptr().cast_mut().cast::<c_void>()
                },
                dataSize: buf.len() as u32,
            };
        }
        for (raw, buf) in prepared.raw_outputs.iter_mut().zip(outputs.iter_mut()) {
            raw.__bindgen_anon_1.v1.__bindgen_anon_1.clientBuf = Qnn_ClientBuffer_t {
                data: if buf.is_empty() {
                    std::ptr::null_mut()
                } else {
                    buf.as_mut_ptr().cast::<c_void>()
                },
                dataSize: buf.len() as u32,
            };
        }

        // SAFETY: `prepared` owns pinned metadata/dims/quant arrays and `inputs`/`outputs`
        // stay live for the entire synchronous `graphExecute` call.
        let status = unsafe {
            execute_fn(
                self.inner.graph_handle,
                prepared.raw_inputs.as_ptr(),
                prepared.raw_inputs.len() as u32,
                prepared.raw_outputs.as_mut_ptr(),
                prepared.raw_outputs.len() as u32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };

        // Clear transient caller buffer pointers before releasing the lock.
        for raw in prepared.raw_inputs.iter_mut() {
            raw.__bindgen_anon_1.v1.__bindgen_anon_1.clientBuf = Qnn_ClientBuffer_t {
                data: std::ptr::null_mut(),
                dataSize: 0,
            };
        }
        for raw in prepared.raw_outputs.iter_mut() {
            raw.__bindgen_anon_1.v1.__bindgen_anon_1.clientBuf = Qnn_ClientBuffer_t {
                data: std::ptr::null_mut(),
                dataSize: 0,
            };
        }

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
        const STACK_IO_CAP: usize = 64;

        let validate_input = |idx: usize,
                              view: &TensorView<'_>|
         -> onnx_runtime_ep_api::Result<&[u8]> {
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
            Ok(if actual == 0 {
                &[][..]
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        view.data.as_ptr::<u8>().add(view.byte_offset),
                        actual,
                    )
                }
            })
        };

        let validate_output = |idx: usize,
                               view: &mut TensorMut<'_>|
         -> onnx_runtime_ep_api::Result<&mut [u8]> {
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
            Ok(if actual == 0 {
                &mut [][..]
            } else {
                unsafe {
                    std::slice::from_raw_parts_mut(
                        view.data.as_ptr::<u8>().add(view.byte_offset),
                        actual,
                    )
                }
            })
        };

        if inputs.len() <= STACK_IO_CAP && outputs.len() <= STACK_IO_CAP {
            let mut in_arr: [&[u8]; STACK_IO_CAP] = [&[]; STACK_IO_CAP];
            for (idx, view) in inputs.iter().enumerate() {
                in_arr[idx] = validate_input(idx, view)?;
            }
            let mut out_arr: [&mut [u8]; STACK_IO_CAP] = std::array::from_fn(|_| &mut [][..]);
            for (idx, view) in outputs.iter_mut().enumerate() {
                out_arr[idx] = validate_output(idx, view)?;
            }
            return self
                .execute_raw(&in_arr[..inputs.len()], &mut out_arr[..outputs.len()])
                .map_err(EpError::from);
        }

        let mut in_slices: Vec<&[u8]> = Vec::with_capacity(inputs.len());
        for (idx, view) in inputs.iter().enumerate() {
            in_slices.push(validate_input(idx, view)?);
        }
        let mut out_slices: Vec<&mut [u8]> = Vec::with_capacity(outputs.len());
        for (idx, view) in outputs.iter_mut().enumerate() {
            out_slices.push(validate_output(idx, view)?);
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
        __bindgen_anon_1: Qnn_Tensor_t__bindgen_ty_1 {
            v1: Qnn_TensorV1_t {
                id: spec.qnn_id,
                name: cname.as_ptr(),
                type_: tensor_type,
                dataFormat: QNN_TENSOR_DATA_FORMAT_DENSE,
                dataType: spec.data_type,
                quantizeParams: qnn_quantize_params_undefined(),
                rank: dims.len() as u32,
                dimensions: if dims.is_empty() {
                    std::ptr::null_mut()
                } else {
                    dims.as_mut_ptr()
                },
                memType: QNN_TENSORMEMTYPE_MEMHANDLE,
                __bindgen_anon_1: Qnn_TensorV1_t__bindgen_ty_1 {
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
