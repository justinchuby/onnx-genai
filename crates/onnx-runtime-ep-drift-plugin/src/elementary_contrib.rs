//! GPU elementary com.microsoft operators with explicit reduced-precision rounding.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, *const i32, usize, *mut c_char, usize) -> *mut c_void;

#[derive(Clone, Copy)]
enum Op {
    QuickGelu { alpha: f32 },
    BiasAdd,
    IsAllFinite { flags: i32 },
    ScaledSiLU { alpha: f32 },
}

pub(super) struct Spec {
    op: Op,
    dtype: DataType,
    name: &'static str,
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        DataType::Float64 if cfg!(target_endian = "little") => Some(3),
        _ => None,
    }
}

impl Spec {
    pub(super) fn claim(node: &Node, graph: &Graph, opset: u64) -> Option<Self> {
        if node.domain != "com.microsoft" || opset < 1 {
            return None;
        }
        let [Some(output)] = node.outputs.as_slice() else {
            return None;
        };
        let x = graph.value(*node.inputs.first()?.as_ref()?);
        let output = graph.value(*output);
        let alpha = |default| match node.attr("alpha") {
            None => Some(default),
            Some(Attribute::Float(value)) => Some(*value),
            _ => None,
        };
        let flag = |name| match node.attr(name) {
            None => Some(false),
            Some(Attribute::Int(value)) => Some(*value != 0),
            _ => None,
        };
        let compatible = |a: &[Dim], b: &[Dim]| {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(a, b)| !matches!((a, b), (Dim::Static(a), Dim::Static(b)) if a != b))
        };
        let kind = storage(x.dtype)?;
        let (op, name) = match (node.op_type.as_str(), node.inputs.as_slice()) {
            ("QuickGelu", [Some(_)]) if kind < 3 => (
                Op::QuickGelu {
                    alpha: alpha(1.702)?,
                },
                "QuickGelu",
            ),
            ("BiasAdd", [Some(_), Some(bias), Some(skip)]) if kind < 2 => {
                let bias = graph.value(*bias);
                let skip = graph.value(*skip);
                if bias.dtype != x.dtype
                    || skip.dtype != x.dtype
                    || x.shape.len() != 3
                    || !compatible(&x.shape[2..], &bias.shape)
                    || !compatible(&x.shape, &skip.shape)
                {
                    return None;
                }
                (Op::BiasAdd, "BiasAdd")
            }
            ("IsAllFinite", inputs) if !inputs.is_empty() => {
                if inputs
                    .iter()
                    .any(|id| id.is_none_or(|id| graph.value(id).dtype != x.dtype))
                {
                    return None;
                }
                let nan = flag("isnan_only")?;
                let inf = flag("isinf_only")?;
                if nan && inf {
                    return None;
                }
                (
                    Op::IsAllFinite {
                        flags: i32::from(nan) + 2 * i32::from(inf),
                    },
                    "IsAllFinite",
                )
            }
            ("ScaledSiLU", [Some(_)] | [Some(_), None]) if kind < 3 => {
                (Op::ScaledSiLU { alpha: alpha(1.0)? }, "ScaledSiLU")
            }
            ("ScaledSiLU", [Some(_), Some(scale)]) if kind < 3 => {
                let scale = graph.value(*scale);
                if !scale.shape.is_empty() || storage(scale.dtype)? == 3 {
                    return None;
                }
                (Op::ScaledSiLU { alpha: alpha(1.0)? }, "ScaledSiLU")
            }
            _ => return None,
        };
        if node.attributes.keys().any(|attribute| match op {
            Op::QuickGelu { .. } | Op::ScaledSiLU { .. } => attribute != "alpha",
            Op::BiasAdd => true,
            Op::IsAllFinite { .. } => !matches!(attribute.as_str(), "isnan_only" | "isinf_only"),
        }) {
            return None;
        }
        match op {
            Op::IsAllFinite { .. } if output.dtype == DataType::Bool && output.shape.is_empty() => {
            }
            Op::IsAllFinite { .. } => return None,
            _ if output.dtype == x.dtype && compatible(&output.shape, &x.shape) => {}
            _ => return None,
        }
        Some(Self {
            op,
            dtype: x.dtype,
            name,
        })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(Elementary {
            spec: self,
            backend,
            compiled: Mutex::new(None),
        })
    }
}

#[derive(PartialEq, Eq)]
struct Geometry {
    config: [i32; 5],
    counts: Vec<i32>,
}

struct Elementary {
    spec: Spec,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Geometry, DeviceGraph)>>,
}

impl Elementary {
    fn fail(&self, detail: impl std::fmt::Display) -> EpError {
        EpError::KernelFailed(format!("ML Drift {}: {detail}", self.spec.name))
    }

    fn geometry(&self, inputs: &[TensorView], output: &TensorMut) -> Result<Geometry> {
        let x = inputs
            .first()
            .ok_or_else(|| self.fail("bind the input tensor"))?;
        let kind = storage(self.spec.dtype).ok_or_else(|| self.fail("unsupported storage type"))?;
        let mut counts = Vec::with_capacity(inputs.len());
        for input in inputs.iter().filter(|input| !input.is_absent()) {
            if !input.is_contiguous() || !input.device.is_host_accessible() {
                return Err(self.fail("bind dense host-accessible inputs"));
            }
            let count = input.validate()?;
            if count > (i32::MAX - 3) as usize / if kind == 3 { 2 } else { 1 } {
                return Err(self.fail("input exceeds signed GPU indexing limits"));
            }
            counts.push(count as i32);
        }
        if output.is_absent() || !output.is_contiguous() || !output.device.is_host_accessible() {
            return Err(self.fail("bind a dense host-accessible output"));
        }
        output.validate()?;
        let config = match self.spec.op {
            Op::IsAllFinite { flags } => {
                if output.dtype != DataType::Bool
                    || !output.shape.is_empty()
                    || inputs
                        .iter()
                        .any(|input| input.is_absent() || input.dtype != self.spec.dtype)
                {
                    return Err(
                        self.fail("bind homogeneous float inputs and one scalar BOOL output")
                    );
                }
                [3, kind, flags, 0, -1]
            }
            op => {
                if x.is_absent()
                    || output.dtype != self.spec.dtype
                    || output.shape != x.shape
                    || x.dtype != self.spec.dtype
                {
                    return Err(
                        self.fail("bind an output matching the first input's shape and dtype")
                    );
                }
                match op {
                    Op::QuickGelu { alpha } => [0, kind, alpha.to_bits() as i32, 0, -1],
                    Op::BiasAdd => {
                        let [_, bias, skip] = inputs else {
                            return Err(self.fail("bind X, bias and skip"));
                        };
                        if x.shape.len() != 3
                            || bias.shape != [x.shape[2]]
                            || skip.shape != x.shape
                            || bias.dtype != x.dtype
                            || skip.dtype != x.dtype
                        {
                            return Err(self.fail(
                                "bind X[N,S,C], bias[C] and skip[N,S,C] with matching types",
                            ));
                        }
                        let channels = i32::try_from(x.shape[2]).map_err(|_| {
                            self.fail("channel count exceeds signed GPU indexing limits")
                        })?;
                        [1, kind, 0, channels, -1]
                    }
                    Op::ScaledSiLU { alpha } => {
                        let scale = inputs.get(1).filter(|input| !input.is_absent());
                        let scale_kind = if let Some(scale) = scale {
                            if !scale.shape.is_empty() {
                                return Err(self.fail("bind scale as a scalar"));
                            }
                            storage(scale.dtype)
                                .filter(|&storage| storage < 3)
                                .ok_or_else(|| self.fail("bind FP32, FP16, or BF16 scale"))?
                        } else {
                            -1
                        };
                        [2, kind, alpha.to_bits() as i32, 0, scale_kind]
                    }
                    Op::IsAllFinite { .. } => unreachable!(),
                }
            }
        };
        Ok(Geometry { config, counts })
    }
}

impl Kernel for Elementary {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [output] = outputs else {
            return Err(self.fail("bind one output tensor"));
        };
        let mut geometry = self.geometry(inputs, output)?;
        let finite = matches!(self.spec.op, Op::IsAllFinite { .. });
        if finite {
            geometry.counts.retain(|&count| count != 0);
            if geometry.counts.is_empty() {
                // SAFETY: validated scalar BOOL host output has one writable byte.
                unsafe { output.data_ptr_mut::<u8>().write(1) };
                return Ok(());
            }
        } else if output.byte_size() == 0 {
            return Ok(());
        }
        let buffers: Vec<_> = inputs
            .iter()
            .filter(|input| !input.is_absent() && input.byte_size() > 0)
            .map(|input| {
                // SAFETY: dense nonempty storage has been validated and the input is borrowed.
                WordInput::new(unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                })
            })
            .collect();
        let pointers: Vec<_> = buffers.iter().map(|input| input.as_ptr().cast()).collect();
        let mut error = [0; 1024];
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| self.fail("compiled kernel cache unavailable; recreate the session"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                // SAFETY: descriptor, positive port lengths and diagnostics live through compilation.
                let handle = unsafe {
                    (self.backend.compile_elementary_contrib)(
                        geometry.config.as_ptr(),
                        geometry.counts.as_ptr(),
                        geometry.counts.len(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic(self.spec.name, &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let output_bytes = output.byte_size();
        // SAFETY: each buffer covers the corresponding port, and execution completes synchronously.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), output_bytes, |destination| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    pointers.as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    return Err(diagnostic(self.spec.name, &error));
                }
                Ok(())
            })
        }
    }
}
