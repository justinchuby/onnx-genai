//! Own Metal shared allocations while Session borrows their dense tensor views.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;

use onnx_runtime_ir::{DataType, as_static_shape, checked_expected_bytes};
use onnx_runtime_session::{DeviceIoBinding, ExternalMemorySpec, InferenceSession, Tensor};

use super::{Result, invalid};

type Allocate = unsafe extern "C" fn(usize, *mut *mut c_void, *mut c_char, usize) -> *mut c_void;
type Release = unsafe extern "C" fn(*mut c_void);
type Transfers = unsafe extern "C" fn(*const c_void, *mut u64, *mut u64);

pub(super) type Cache = BTreeMap<String, SharedTensor>;

pub(super) struct SharedBackend {
    allocate: Allocate,
    release: Release,
    transfers: Transfers,
    _library: libloading::Library,
}

impl SharedBackend {
    pub(super) fn load(path: &Path) -> Result<Arc<Self>> {
        // SAFETY: the backend path is explicitly chosen for this trusted native EP.
        unsafe {
            let library = libloading::Library::new(path)?;
            Ok(Arc::new(Self {
                allocate: *library.get(b"nxrt_drift_allocate_shared_tensor")?,
                release: *library.get(b"nxrt_drift_release_shared_tensor")?,
                transfers: *library.get(b"nxrt_drift_shared_tensor_transfers")?,
                _library: library,
            }))
        }
    }

    fn allocate(self: &Arc<Self>, shape: Vec<usize>) -> Result<SharedTensor> {
        let bytes = checked_expected_bytes(DataType::Float32, &shape)
            .filter(|&bytes| bytes > 0)
            .ok_or_else(|| {
                invalid(format!(
                    "Metal shared cache cannot allocate FP32 shape {shape:?}"
                ))
            })?;
        let mut data = std::ptr::null_mut();
        let mut error = [0; 1024];
        // SAFETY: the backend writes only through the live output slots.
        let handle = unsafe { (self.allocate)(bytes, &mut data, error.as_mut_ptr(), error.len()) };
        let Some(handle) = NonNull::new(handle) else {
            // SAFETY: the native diagnostic preserves NUL termination.
            let detail = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
            return Err(invalid(format!(
                "Allocate Metal shared cache for shape {shape:?}: {detail}"
            ))
            .into());
        };
        let Some(data) = NonNull::new(data.cast::<f32>()).filter(|data| data.as_ptr().is_aligned())
        else {
            // SAFETY: ownership of the successful handle has not been transferred.
            unsafe { (self.release)(handle.as_ptr()) };
            return Err(
                invalid("Metal shared cache allocator returned no aligned tensor address").into(),
            );
        };
        Ok(SharedTensor {
            backend: Arc::clone(self),
            handle,
            data,
            bytes,
            shape,
        })
    }
}

pub(super) struct SharedTensor {
    backend: Arc<SharedBackend>,
    handle: NonNull<c_void>,
    data: NonNull<f32>,
    bytes: usize,
    shape: Vec<usize>,
}

impl Drop for SharedTensor {
    fn drop(&mut self) {
        // SAFETY: all Session binding borrows are local to the step and end before its cache owner.
        unsafe { (self.backend.release)(self.handle.as_ptr()) };
    }
}

impl SharedTensor {
    fn transfers(&self) -> (u64, u64) {
        let (mut read, mut written) = (0, 0);
        // SAFETY: the handle and output slots are live until this returns.
        unsafe { (self.backend.transfers)(self.handle.as_ptr(), &mut read, &mut written) };
        (read, written)
    }

    pub(super) fn materialize(&self) -> Result<Tensor> {
        // SAFETY: only called after the synchronous runs and all mutable bindings have ended.
        let view = unsafe { std::slice::from_raw_parts(self.data.as_ptr(), self.bytes / 4) };
        Ok(Tensor::from_f32(&self.shape, view)?)
    }
}

pub(super) struct SharedStep<'a> {
    pub backend: &'a Arc<SharedBackend>,
    pub previous: Option<&'a Cache>,
}

impl SharedStep<'_> {
    pub(super) fn allocate_outputs(&self, session: &InferenceSession) -> Result<Cache> {
        let outputs = session
            .outputs()
            .iter()
            .filter(|value| value.name.starts_with("present."))
            .map(|value| {
                let shape = as_static_shape(&value.shape)
                    .filter(|_| value.dtype == DataType::Float32)
                    .ok_or_else(|| {
                        invalid(format!(
                            "shared output '{}' requires a static FP32 shape",
                            value.name
                        ))
                    })?;
                Ok((value.name.clone(), self.backend.allocate(shape)?))
            })
            .collect::<Result<Cache>>()?;
        if outputs.is_empty() {
            return Err(invalid("shared KV mode requires at least one present.* output").into());
        }
        Ok(outputs)
    }

    pub(super) fn bind<'a>(
        &'a self,
        session: &InferenceSession,
        outputs: &'a mut Cache,
    ) -> Result<BoundSharedStep<'a>> {
        let mut bindings = Vec::new();
        if let Some(previous) = self.previous {
            for input in session.inputs() {
                let Some(suffix) = input.name.strip_prefix("past_key_values.") else {
                    continue;
                };
                let expected = format!("present.{suffix}");
                let cache = previous.get(&expected).ok_or_else(|| {
                    invalid(format!("previous shared step omitted cache {expected:?}"))
                })?;
                if as_static_shape(&input.shape).as_deref() != Some(cache.shape.as_slice())
                    || input.dtype != DataType::Float32
                {
                    return Err(invalid(format!(
                        "shared cache {expected:?} does not match input '{}'",
                        input.name
                    ))
                    .into());
                }
                // SAFETY: previous retains the allocation for all runs. These bindings
                // are read-only and previous is not simultaneously bound as an output.
                bindings.push(unsafe {
                    session.device_binding_from_external_memory(ExternalMemorySpec::input(
                        &input.name,
                        None::<String>,
                        DataType::Float32,
                        cache.shape.clone(),
                        cache.shape.clone(),
                        cache.data.as_ptr().cast(),
                        cache.bytes,
                    ))?
                });
            }
        }
        for (name, cache) in outputs.iter_mut() {
            // SAFETY: each output has a distinct allocation and the owner outlives the run.
            bindings.push(unsafe {
                session.device_binding_from_external_memory(ExternalMemorySpec::output(
                    name,
                    DataType::Float32,
                    cache.shape.clone(),
                    cache.shape.clone(),
                    cache.data.as_ptr().cast(),
                    cache.bytes,
                ))?
            });
        }
        let reads_before = self
            .previous
            .into_iter()
            .flat_map(|cache| cache.iter())
            .map(|(name, cache)| (name.clone(), cache.transfers().0))
            .collect();
        Ok(BoundSharedStep {
            bindings,
            outputs,
            previous: self.previous,
            reads_before,
        })
    }
}

pub(super) struct BoundSharedStep<'a> {
    bindings: Vec<DeviceIoBinding>,
    outputs: &'a mut Cache,
    previous: Option<&'a Cache>,
    reads_before: BTreeMap<String, u64>,
}

impl BoundSharedStep<'_> {
    pub(super) fn bindings(&mut self) -> &mut [DeviceIoBinding] {
        &mut self.bindings
    }

    pub(super) fn verify(&self, runs: u64) -> Result<()> {
        for (name, cache) in self.outputs.iter() {
            let writes = cache.transfers().1;
            if writes != runs {
                return Err(invalid(format!(
                    "shared cache {name:?} received {writes} Metal writes across {runs} runs"
                ))
                .into());
            }
        }
        if let Some(previous) = self.previous {
            for (name, cache) in previous {
                let reads = cache.transfers().0.saturating_sub(self.reads_before[name]);
                if reads < runs {
                    return Err(invalid(format!(
                        "shared cache {name:?} received only {reads} Metal reads across {runs} runs"
                    ))
                    .into());
                }
            }
        }
        if self
            .bindings
            .iter()
            .any(|binding| binding.transfer_stats() != Default::default())
        {
            return Err(invalid(
                "shared cache bindings unexpectedly performed explicit host transfers",
            )
            .into());
        }
        println!(
            "shared KV: {} GPU-written caches, {} GPU-read previous caches, no host binding transfers in {runs} runs",
            self.outputs.len(),
            self.reads_before.len()
        );
        Ok(())
    }
}
