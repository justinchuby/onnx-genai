//! Axis reductions and scans with FP32 accumulation for packed floats.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Graph, Node, checked_numel, standard_math::Math};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile =
    unsafe extern "C" fn(i32, i32, i32, i32, *mut c_char, usize) -> *mut c_void;

pub(super) type CompileLp =
    unsafe extern "C" fn(i32, i32, i32, i32, i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn matches_scan(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "LogCumSumExp"
}

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Scan(Math),
    Lp { axis: i64, power: i32 },
}

impl Operation {
    fn name(self) -> &'static str {
        match self {
            Self::Scan(_) => "LogCumSumExp",
            Self::Lp { .. } => "LpNormalization",
        }
    }

    fn axis(self, rank: usize) -> Result<usize> {
        let failure = |detail| failure(self.name(), detail);
        match self {
            Self::Scan(scan) => scan
                .axis(rank)
                .map_err(failure)?
                .ok_or_else(|| failure("scan axis is missing".into())),
            Self::Lp { axis, .. } => onnx_runtime_ir::squeeze::normalize_axes(&[axis], rank)
                .map(|axes| axes[0])
                .map_err(|error| failure(error.to_string())),
        }
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(AxisMath {
            op: self,
            backend,
            compiled: Mutex::new(None),
        })
    }
}

fn failure(op: &str, detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {op}: {detail}"))
}

pub(super) fn packed_lp(node: &Node, graph: &Graph, opset: u64) -> Option<Operation> {
    if !node.is_default_domain()
        || node.op_type != "LpNormalization"
        || opset < 1
        || node
            .attributes
            .keys()
            .any(|key| !matches!(key.as_str(), "axis" | "p"))
    {
        return None;
    }
    let ([Some(x)], [Some(y)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return None;
    };
    let x = graph.value(*x);
    if !matches!(storage(x.dtype), Some(1 | 2))
        || (x.dtype == DataType::BFloat16 && opset < 22)
        || x.dtype != graph.value(*y).dtype
    {
        return None;
    }
    let axis = match node.attr("axis") {
        Some(axis) => axis.as_int()?,
        None => -1,
    };
    let power = match node.attr("p") {
        Some(power) => i32::try_from(power.as_int()?).ok()?,
        None => 2,
    };
    if !matches!(power, 1 | 2) {
        return None;
    }
    let op = Operation::Lp { axis, power };
    op.axis(x.shape.len()).ok()?;
    Some(op)
}

fn scan(node: &Node, opset: u64, rank: usize) -> Result<Operation> {
    if opset < 29
        || node.attributes.keys().any(|key| key != "axis")
        || !matches!(node.inputs.as_slice(), [Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
    {
        return Err(failure(
            "LogCumSumExp",
            "use opset 29 or later with one input, one output and an optional INT axis",
        ));
    }
    let op =
        Operation::Scan(Math::from_node(node).map_err(|error| failure("LogCumSumExp", error))?);
    op.axis(rank)?;
    Ok(op)
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) fn validate_scan(
    node: &Node,
    opset: u64,
    rank: usize,
    dtypes: &[DataType],
) -> Result<()> {
    scan(node, opset, rank)?;
    if !matches!(dtypes, [dtype] if storage(*dtype).is_some()) {
        return Err(failure(
            "LogCumSumExp",
            "bind one FP32, FP16 or BF16 input for GPU accumulation",
        ));
    }
    Ok(())
}

pub(super) fn prepare_scan(
    node: &Node,
    opset: u64,
    rank: usize,
    backend: Arc<Backend>,
) -> Result<Box<dyn Kernel>> {
    Ok(scan(node, opset, rank)?.prepare(backend))
}

#[derive(PartialEq, Eq)]
struct Geometry {
    elements: i32,
    axis_length: i32,
    inner: i32,
    storage: i32,
}

struct AxisMath {
    op: Operation,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Geometry, DeviceGraph)>>,
}

impl Kernel for AxisMath {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let failure = |detail| failure(self.op.name(), detail);
        let ([input], [output]) = (inputs, outputs) else {
            return Err(failure("bind one input and one output"));
        };
        let storage = storage(input.dtype)
            .filter(|&storage| storage != 0 || matches!(self.op, Operation::Scan(_)))
            .ok_or_else(|| failure("use FP32, FP16 or BF16 input"))?;
        if input.is_absent()
            || output.is_absent()
            || input.dtype != output.dtype
            || input.shape != output.shape
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "bind matching dense host-accessible input and output tensors",
            ));
        }
        let axis = self.op.axis(input.shape.len())?;
        let count = input.validate()?;
        output.validate()?;
        if count == 0 {
            return Ok(());
        }
        let elements = i32::try_from(count)
            .ok()
            .filter(|&count| count <= i32::MAX - 3)
            .ok_or_else(|| failure("tensor size exceeds signed GPU indexing limits"))?;
        let inner = checked_numel(&input.shape[axis + 1..])
            .and_then(|count| i32::try_from(count).ok())
            .ok_or_else(|| failure("axis stride exceeds signed GPU indexing limits"))?;
        let geometry = Geometry {
            elements,
            axis_length: input.shape[axis] as i32,
            inner,
            storage,
        };

        let mut diagnostics = [0; 1024];
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned; recreate the Session"))?;
        let graph = match cache.as_ref() {
            Some((key, graph)) if *key == geometry => graph,
            _ => {
                // SAFETY: all geometry fits signed GPU indexing and diagnostics are writable.
                let handle = unsafe {
                    match self.op {
                        Operation::Scan(_) => (self.backend.compile_log_cum_sum_exp)(
                            geometry.elements,
                            geometry.axis_length,
                            geometry.inner,
                            geometry.storage,
                            diagnostics.as_mut_ptr(),
                            diagnostics.len(),
                        ),
                        Operation::Lp { power, .. } => (self.backend.compile_lp_normalization)(
                            geometry.elements,
                            geometry.axis_length,
                            geometry.inner,
                            geometry.storage,
                            power,
                            diagnostics.as_mut_ptr(),
                            diagnostics.len(),
                        ),
                    }
                };
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            handle: NonNull::new(handle).ok_or_else(|| {
                                diagnostic(&format!("compile {}", self.op.name()), &diagnostics)
                            })?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: the nonempty dense source was validated and its borrow covers execution.
        let source = WordInput::new(unsafe {
            std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
        });
        // SAFETY: the writable output does not alias the input, and execution is synchronous.
        unsafe {
            with_word_output(
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |destination| {
                    let status = (graph.backend.run)(
                        graph.handle.as_ptr(),
                        [source.as_ptr().cast()].as_ptr(),
                        [destination.cast()].as_ptr(),
                        diagnostics.as_mut_ptr(),
                        diagnostics.len(),
                    );
                    if status != 0 {
                        return Err(diagnostic(
                            &format!("execute {}", self.op.name()),
                            &diagnostics,
                        ));
                    }
                    Ok(())
                },
            )
        }
    }
}
