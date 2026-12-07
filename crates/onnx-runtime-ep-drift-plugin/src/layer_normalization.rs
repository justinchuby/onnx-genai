//! Layer and instance normalization with single-precision GPU statistics.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Graph, Node, Shape, checked_numel, gemm::bias_broadcasts};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile =
    unsafe extern "C" fn(*const Descriptor, *mut c_char, usize) -> *mut c_void;

#[derive(PartialEq, Eq)]
#[repr(C)]
pub(super) struct Descriptor {
    input: [i32; 4],
    scale: [i32; 4],
    bias: [i32; 4],
    rows: i32,
    columns: i32,
    storage: i32,
    flags: i32,
    epsilon_bits: u32,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift LayerNormalization: {reason}"))
}

pub(super) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "LayerNormalization"
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) struct Spec {
    instance: bool,
    axis: usize,
    epsilon: f32,
    bias: bool,
    outputs: Vec<bool>,
}

impl Spec {
    fn new(node: &Node, opset: u64, rank: usize) -> Result<Self> {
        if opset < 17
            || !matches!(
                node.inputs.as_slice(),
                [Some(_), Some(_)] | [Some(_), Some(_), _]
            )
            || !matches!(
                node.outputs.as_slice(),
                [Some(_)] | [Some(_), _] | [Some(_), _, _]
            )
            || node
                .attributes
                .keys()
                .any(|key| !matches!(key.as_str(), "axis" | "epsilon" | "stash_type"))
        {
            return Err(failure(
                "use opset 17 or later with X, Scale, optional B, Y and optional statistics",
            ));
        }
        if let Some(stash) = node.attr("stash_type")
            && stash.as_int() != Some(1)
        {
            return Err(failure("stash_type must be FLOAT (1) on Drift"));
        }
        if !(1..=4).contains(&rank) {
            return Err(failure("bind X with rank 1 through 4"));
        }
        let axis = match node.attr("axis") {
            None => -1,
            Some(axis) => axis.as_int().ok_or_else(|| failure("axis must be INT"))?,
        };
        let axis = onnx_runtime_ir::squeeze::normalize_axes(&[axis], rank)
            .map_err(|_| failure(format_args!("axis {axis} is invalid for rank {rank}")))?[0];
        let epsilon = Self::epsilon(node)
            .ok_or_else(|| failure("epsilon must be a finite nonnegative FLOAT"))?;
        Ok(Self {
            instance: false,
            axis,
            epsilon,
            bias: node.inputs.get(2).is_some_and(Option::is_some),
            outputs: node.outputs.iter().map(Option::is_some).collect(),
        })
    }

    fn epsilon(node: &Node) -> Option<f32> {
        match node.attr("epsilon") {
            None => Some(1e-5),
            Some(value) => value.as_float().filter(|v| v.is_finite() && *v >= 0.0),
        }
    }

    pub(super) fn claim_instance(node: &Node, graph: &Graph, opset: u64) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "InstanceNormalization"
            || opset < 6
            || node.attributes.keys().any(|key| key != "epsilon")
        {
            return None;
        }
        let ([Some(x), Some(scale), Some(bias)], [Some(y)]) =
            (node.inputs.as_slice(), node.outputs.as_slice())
        else {
            return None;
        };
        let [x, scale, bias, y] = [x, scale, bias, y].map(|&id| graph.value(id));
        if !matches!(storage(x.dtype), Some(1 | 2))
            || (x.dtype == DataType::BFloat16 && opset < 22)
            || [scale, bias, y].iter().any(|value| value.dtype != x.dtype)
        {
            return None;
        }
        let [_, channels, _, ..] = x.shape.as_slice() else {
            return None;
        };
        let affine_matches = |shape: &Shape| {
            matches!(shape.as_slice(), [n]
                if !matches!((n.as_static(), channels.as_static()), (Some(a), Some(b)) if a != b))
        };
        if !affine_matches(&scale.shape) || !affine_matches(&bias.shape) {
            return None;
        }
        Some(Self {
            instance: true,
            axis: 2,
            epsilon: Self::epsilon(node)?,
            bias: true,
            outputs: vec![true],
        })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(Normalization {
            spec: self,
            backend,
            compiled: Mutex::new(None),
        })
    }

    fn op(&self) -> &'static str {
        if self.instance {
            "InstanceNormalization"
        } else {
            "LayerNormalization"
        }
    }

    fn failure(&self, reason: impl std::fmt::Display) -> EpError {
        EpError::KernelFailed(format!("ML Drift {}: {reason}", self.op()))
    }

    fn flags(&self) -> i32 {
        i32::from(self.bias)
            | i32::from(self.outputs.get(1) == Some(&true)) << 1
            | i32::from(self.outputs.get(2) == Some(&true)) << 2
    }
}

pub(super) fn admit(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let [x, scale, tail @ ..] = shapes else {
        return Err(failure("bind shapes for X and Scale"));
    };
    let spec = Spec::new(node, opset, x.len())?;
    let dtype = dtypes
        .first()
        .copied()
        .filter(|dtype| storage(*dtype).is_some())
        .ok_or_else(|| failure("bind FP32, FP16 or BF16 X"))?;
    if dtypes.get(1) != Some(&dtype) || (spec.bias && dtypes.get(2) != Some(&dtype)) {
        return Err(failure("Scale and B must have the same dtype as X"));
    }
    if !bias_broadcasts(scale, x, |dim| dim.as_static())
        || (spec.bias
            && tail
                .first()
                .is_none_or(|bias| !bias_broadcasts(bias, x, |dim| dim.as_static())))
    {
        return Err(failure("Scale and B must broadcast to X"));
    }
    Ok(())
}

pub(super) fn prepare(
    node: &Node,
    opset: u64,
    rank: usize,
    backend: Arc<Backend>,
) -> Result<Box<dyn Kernel>> {
    Ok(Spec::new(node, opset, rank)?.prepare(backend))
}

struct Normalization {
    spec: Spec,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Descriptor, DeviceGraph)>>,
}

impl Kernel for Normalization {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [x, scale, tail @ ..] = inputs else {
            return Err(self.spec.failure("bind X and Scale"));
        };
        let bias = tail.first().filter(|input| !input.is_absent());
        if bias.is_some() != self.spec.bias || tail.len() > 1 {
            return Err(self
                .spec
                .failure("runtime B slot differs from the compiled signature"));
        }
        let storage = storage(x.dtype)
            .filter(|&storage| !self.spec.instance || storage != 0)
            .ok_or_else(|| {
                self.spec
                    .failure("X dtype differs from the supported floating-point signature")
            })?;
        if outputs.len() != self.spec.outputs.len() {
            return Err(self
                .spec
                .failure("bind the requested Y and statistic slots"));
        }
        let data_inputs = [Some(x), Some(scale), bias];
        for input in data_inputs.into_iter().flatten() {
            if input.dtype != x.dtype
                || input.is_absent()
                || !input.is_contiguous()
                || !input.device.is_host_accessible()
            {
                return Err(self
                    .spec
                    .failure("bind matching dense host-accessible X, Scale and B"));
            }
            input.validate()?;
        }
        let mut stats_shape = x.shape.to_vec();
        stats_shape
            .get_mut(self.spec.axis..)
            .ok_or_else(|| self.spec.failure("runtime rank cannot resolve axis"))?
            .fill(1);
        for (slot, (output, &requested)) in outputs.iter_mut().zip(&self.spec.outputs).enumerate() {
            if !requested {
                if !output.is_absent() {
                    return Err(self
                        .spec
                        .failure("unexpected live output in an omitted statistic slot"));
                }
                continue;
            }
            let (dtype, shape) = if slot == 0 {
                (x.dtype, x.shape)
            } else {
                (DataType::Float32, stats_shape.as_slice())
            };
            if output.is_absent()
                || output.dtype != dtype
                || output.shape != shape
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
            {
                return Err(self.spec.failure(format_args!(
                    "output {slot} must be dense {dtype:?} with shape {shape:?}"
                )));
            }
            output.validate()?;
        }
        let concrete = |shape: &[usize]| {
            if shape.len() > 4 {
                return Err(self
                    .spec
                    .failure("tensor rank exceeds the GPU layout range"));
            }
            let mut padded = [1; 4];
            for (target, &extent) in padded[4 - shape.len()..].iter_mut().zip(shape) {
                *target = i32::try_from(extent).map_err(|_| {
                    self.spec
                        .failure("tensor extent exceeds signed GPU indexing limits")
                })?;
            }
            Ok(padded)
        };
        if self.spec.instance {
            let [_, channels, _, ..] = x.shape else {
                return Err(self.spec.failure("bind X with rank at least 3"));
            };
            if scale.shape != [*channels] || bias.is_none_or(|bias| bias.shape != [*channels]) {
                return Err(self
                    .spec
                    .failure(format_args!("Scale and B must have shape [{channels}]")));
            }
        } else if !bias_broadcasts(scale.shape, x.shape, |d| Some(*d))
            || bias.is_some_and(|bias| !bias_broadcasts(bias.shape, x.shape, |d| Some(*d)))
        {
            return Err(self.spec.failure("Scale and B must broadcast to X"));
        }
        if self.spec.instance && x.shape.contains(&0) {
            // The instance operator has no statistics to publish for an empty tensor.
            return Ok(());
        }
        let (outer, inner) = x.shape.split_at(self.spec.axis);
        let count = |shape| {
            checked_numel(shape)
                .and_then(|count| i32::try_from(count).ok())
                .filter(|&count| count <= i32::MAX - 3)
                .ok_or_else(|| {
                    self.spec
                        .failure("tensor exceeds signed GPU indexing limits")
                })
        };
        let rows = count(outer)?;
        let columns = count(inner)?;
        if rows == 0 || columns == 0 {
            // Empty suffix reductions produce NaN per surviving row.
            for (output, &requested) in outputs.iter_mut().zip(&self.spec.outputs).skip(1) {
                if requested && rows != 0 {
                    let pointer = output.data_ptr_mut::<f32>();
                    if !pointer.is_aligned() {
                        return Err(self
                            .spec
                            .failure("statistic output is not aligned for FLOAT storage"));
                    }
                    // SAFETY: the validated dense statistic output holds one FLOAT per row.
                    unsafe {
                        std::slice::from_raw_parts_mut(pointer, rows as usize).fill(f32::NAN)
                    };
                }
            }
            return Ok(());
        }
        let (input, scale_dims, bias_dims) = if self.spec.instance {
            let batch = count(&x.shape[..1])?;
            let channels = count(&x.shape[1..2])?;
            (
                [1, batch, channels, columns],
                [1, 1, channels, 1],
                [1, 1, channels, 1],
            )
        } else {
            (
                concrete(x.shape)?,
                concrete(scale.shape)?,
                bias.map_or(Ok([1; 4]), |bias| concrete(bias.shape))?,
            )
        };
        let descriptor = Descriptor {
            input,
            scale: scale_dims,
            bias: bias_dims,
            rows,
            columns,
            storage,
            flags: self.spec.flags(),
            epsilon_bits: self.spec.epsilon.to_bits(),
        };
        let mut sources = Vec::with_capacity(3);
        for input in data_inputs.into_iter().flatten() {
            count(input.shape)?;
            // SAFETY: dense validated host storage covers the checked extent.
            let bytes =
                unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
            sources.push(WordInput::new(bytes));
        }
        let source: Vec<_> = sources.iter().map(|input| input.as_ptr().cast()).collect();
        let mut stats = Vec::with_capacity(2);
        for (output, &requested) in outputs.iter_mut().zip(&self.spec.outputs).skip(1) {
            if requested {
                let pointer = output.data_ptr_mut::<f32>();
                if !pointer.is_aligned() {
                    return Err(self
                        .spec
                        .failure("statistic output is not aligned for FLOAT storage"));
                }
                stats.push(pointer.cast::<c_void>());
            }
        }
        let mut error = [0; 1024];
        let mut cache = self.compiled.lock().map_err(|_| {
            self.spec
                .failure("compiled graph cache is poisoned; recreate the Session")
        })?;
        let graph = match cache.as_ref() {
            Some((key, graph)) if *key == descriptor => graph,
            _ => {
                // SAFETY: descriptor and diagnostic writes are live for native compilation.
                let handle = unsafe {
                    let compile = if self.spec.instance {
                        self.backend.compile_instance_normalization
                    } else {
                        self.backend.compile_layer_normalization
                    };
                    compile(&descriptor, error.as_mut_ptr(), error.len())
                };
                &cache
                    .insert((
                        descriptor,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic(self.spec.op(), &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let y = &mut outputs[0];
        // SAFETY: all ports are disjoint validated views held for the synchronous call.
        unsafe {
            with_word_output(y.data_ptr_mut::<u8>(), y.byte_size(), |destination| {
                let outputs: Vec<_> = std::iter::once(destination.cast()).chain(stats).collect();
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    source.as_ptr(),
                    outputs.as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    return Err(diagnostic(self.spec.op(), &error));
                }
                Ok(())
            })
        }
    }
}
