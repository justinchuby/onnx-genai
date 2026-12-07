//! Own Metal shared allocations while Session borrows their dense tensor views.

use std::collections::BTreeMap;
use std::sync::Arc;

pub(super) use onnx_runtime_ep_drift_plugin::shared_tensor::SharedBackend;
use onnx_runtime_ep_drift_plugin::shared_tensor::SharedTensor;
use onnx_runtime_ir::{DataType, as_static_shape};
use onnx_runtime_session::{DeviceIoBinding, ExternalMemorySpec, InferenceSession, Tensor};

use super::{Result, invalid};

pub(super) type Cache = BTreeMap<String, SharedTensor>;

pub(super) fn materialize(cache: &SharedTensor) -> Result<Tensor> {
    // SAFETY: called only after synchronous Session runs and after bindings end.
    let view = unsafe { std::slice::from_raw_parts(cache.as_ptr(), cache.byte_len() / 4) };
    Ok(Tensor::from_f32(cache.shape(), view)?)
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
                if as_static_shape(&input.shape).as_deref() != Some(cache.shape())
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
                        cache.shape().to_vec(),
                        cache.shape().to_vec(),
                        cache.as_ptr().cast(),
                        cache.byte_len(),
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
                    cache.shape().to_vec(),
                    cache.shape().to_vec(),
                    cache.as_mut_ptr().cast(),
                    cache.byte_len(),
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
