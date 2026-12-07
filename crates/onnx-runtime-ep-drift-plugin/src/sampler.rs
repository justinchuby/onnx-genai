//! Tensor-distribution samplers using Drift's indexed GPU random stream.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView, random::CounterStream};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::{Backend, DeviceGraph, diagnostic, random::state_words};

pub(super) type Compile =
    unsafe extern "C" fn(i32, i32, i32, i32, i32, *mut c_char, usize) -> *mut c_void;

#[derive(Clone, Copy)]
pub(super) enum Sampler {
    Bernoulli,
    Multinomial { samples: usize, dtype: DataType },
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Geometry {
    rows: i32,
    classes: i32,
    samples: i32,
}

fn failure(op: &str, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {op}: {reason}"))
}

pub(super) fn matches(node: &Node) -> bool {
    node.is_default_domain() && matches!(node.op_type.as_str(), "Bernoulli" | "Multinomial")
}

impl Sampler {
    pub(super) fn parse(node: &Node, opset: u64, rank: usize) -> Result<Self> {
        let op = &node.op_type;
        let bernoulli = op == "Bernoulli";
        let (min_opset, default_dtype) = if bernoulli {
            (15, DataType::Float32)
        } else {
            (7, DataType::Int32)
        };
        if !matches(node)
            || opset < min_opset
            || !matches!(node.inputs.as_slice(), [Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node.attributes.keys().any(|name| {
                !matches!(name.as_str(), "dtype" | "seed") && (bernoulli || name != "sample_size")
            })
        {
            return Err(failure(
                op,
                format_args!(
                    "provide a standard opset-{min_opset} or newer node with supported attributes, one input and one output"
                ),
            ));
        }
        let dtype = match node.attr("dtype") {
            None => Some(default_dtype),
            Some(Attribute::Int(value)) => i32::try_from(*value).ok().and_then(DataType::from_onnx),
            _ => None,
        };
        if bernoulli {
            if dtype != Some(DataType::Float32) {
                return Err(failure(op, "set dtype to FLOAT or omit it for FP32 output"));
            }
            return Ok(Self::Bernoulli);
        }
        let dtype = dtype
            .filter(|dtype| {
                *dtype == DataType::Int32
                    || (*dtype == DataType::Int64 && cfg!(target_endian = "little"))
            })
            .ok_or_else(|| failure(op, "set dtype to INT32 or INT64"))?;
        let samples = match node.attr("sample_size") {
            None => Some(1),
            Some(Attribute::Int(value)) => usize::try_from(*value).ok(),
            _ => None,
        }
        .filter(|&samples| samples <= MAX_ELEMENTS)
        .ok_or_else(|| {
            failure(
                op,
                "set sample_size to a nonnegative GPU-addressable integer",
            )
        })?;
        if rank != 2 {
            return Err(failure(op, "bind rank-2 logits shaped [batch, classes]"));
        }
        Ok(Self::Multinomial { samples, dtype })
    }

    pub(super) fn prepare(self, node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(SamplingKernel {
            spec: self,
            stream: CounterStream::from_node(node)?,
            backend,
            graph: Mutex::new(None),
        }))
    }

    fn name(self) -> &'static str {
        match self {
            Self::Bernoulli => "Bernoulli",
            Self::Multinomial { .. } => "Multinomial",
        }
    }

    fn output_dtype(self) -> DataType {
        match self {
            Self::Bernoulli => DataType::Float32,
            Self::Multinomial { dtype, .. } => dtype,
        }
    }

    fn geometry(self, input: &TensorView<'_>, output: &TensorMut<'_>) -> Result<Geometry> {
        let error = |reason| failure(self.name(), reason);
        if input.dtype != DataType::Float32
            || output.dtype != self.output_dtype()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.device_type.is_host_accessible()
            || !output.device.device_type.is_host_accessible()
            || input.is_absent()
            || output.is_absent()
        {
            return Err(error(
                "bind a dense host FP32 input and the declared dense output",
            ));
        }
        let input_count = input.validate()?;
        let output_count = output.validate()?;
        let output_words = output_count.checked_mul(output.dtype.byte_size() / 4);
        if input_count > MAX_ELEMENTS || output_words.is_none_or(|words| words > MAX_ELEMENTS) {
            return Err(error(
                "tensor geometry exceeds GPU indexing limits; reduce its extents",
            ));
        }
        match self {
            Self::Bernoulli if input.shape == output.shape => Ok(Geometry {
                rows: input_count as i32,
                classes: 1,
                samples: 1,
            }),
            Self::Bernoulli => Err(error("output shape must match the probability tensor")),
            Self::Multinomial { samples, .. } => {
                let &[rows, classes] = input.shape else {
                    return Err(error("bind rank-2 logits shaped [batch, classes]"));
                };
                if output.shape != [rows, samples] {
                    return Err(error("output shape must be [batch, sample_size]"));
                }
                if output_count == 0 {
                    return Ok(Geometry {
                        rows: 0,
                        classes: 1,
                        samples: 0,
                    });
                }
                if classes == 0
                    || classes > MAX_ELEMENTS
                    || rows
                        .checked_mul(classes.div_ceil(4) * 4)
                        .is_none_or(|n| n > MAX_ELEMENTS)
                {
                    return Err(error(
                        "logits need a positive class count and a GPU-addressable padded row layout",
                    ));
                }
                Ok(Geometry {
                    rows: rows as i32,
                    classes: classes as i32,
                    samples: samples as i32,
                })
            }
        }
    }

    fn validate_values(self, data: &[f32], classes: usize) -> Result<()> {
        match self {
            Self::Bernoulli => {
                if let Some(index) = data.iter().position(|p| !(0.0..=1.0).contains(p)) {
                    return Err(failure(
                        self.name(),
                        format_args!(
                            "probability at flat index {index} is {}; provide values in [0, 1]",
                            data[index]
                        ),
                    ));
                }
            }
            Self::Multinomial { .. } => {
                for (row, logits) in data.chunks_exact(classes).enumerate() {
                    if logits.iter().any(|&x| x.is_nan() || x == f32::INFINITY)
                        || !logits.iter().any(|x| x.is_finite())
                    {
                        return Err(failure(
                            self.name(),
                            format_args!(
                                "logit row {row} contains NaN, +infinity, or no finite value; use finite scores and -infinity for excluded classes"
                            ),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

const MAX_ELEMENTS: usize = (i32::MAX - 3) as usize;

pub(super) struct SamplingKernel {
    spec: Sampler,
    stream: CounterStream,
    backend: Arc<Backend>,
    graph: Mutex<Option<(Geometry, DeviceGraph)>>,
}

impl Kernel for SamplingKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let op = self.spec.name();
        let ([input], [output]) = (inputs, outputs) else {
            return Err(failure(op, "bind exactly one input and one output"));
        };
        let geometry = self.spec.geometry(input, output)?;
        let count = geometry.rows as usize * geometry.samples as usize;
        if count == 0 {
            return Ok(());
        }
        let source = input.data_ptr::<f32>();
        let target = output.data_ptr_mut::<u32>();
        if source.is_null() || !source.is_aligned() || target.is_null() || !target.is_aligned() {
            return Err(failure(op, "bind nonnull word-aligned tensor buffers"));
        }
        // SAFETY: geometry validated the host-accessible, bounded dense FP32 tensor.
        let values = unsafe {
            std::slice::from_raw_parts(source, geometry.rows as usize * geometry.classes as usize)
        };
        self.spec
            .validate_values(values, geometry.classes as usize)?;
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| failure(op, "graph cache lock poisoned; recreate the session"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                let mode = i32::from(matches!(self.spec, Sampler::Multinomial { .. }));
                let result_words = (output.dtype.byte_size() / 4) as i32;
                // SAFETY: the geometry, output type and error buffer were validated.
                let handle = unsafe {
                    (self.backend.compile_sampler)(
                        mode,
                        geometry.rows,
                        geometry.classes,
                        geometry.samples,
                        result_words,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile sampler", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let (key, start) = self.stream.reserve_words(count as u64)?;
        let state = state_words(key, start);
        // SAFETY: the runtime word block and dense tensor buffers match the graph ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [state.as_ptr().cast(), source.cast()].as_ptr(),
                [target.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute sampler", &error));
        }
        Ok(())
    }
}
