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
    region::builder,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type CompilePackedNormalization =
    unsafe extern "C" fn(i32, i32, i32, i32, i32, *mut c_char, usize) -> *mut c_void;

pub(super) fn matches_scan(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "LogCumSumExp"
}

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Scan(Math),
    Lp {
        axis: i64,
        power: i32,
    },
    Softmax {
        axis: i64,
        logarithmic: bool,
        flatten_suffix: bool,
    },
}

impl Operation {
    fn name(self) -> &'static str {
        match self {
            Self::Scan(_) => "LogCumSumExp",
            Self::Lp { .. } => "LpNormalization",
            Self::Softmax {
                logarithmic: false, ..
            } => "Softmax",
            Self::Softmax {
                logarithmic: true, ..
            } => "LogSoftmax",
        }
    }

    fn axis(self, rank: usize) -> Result<usize> {
        let failure = |detail| failure(self.name(), detail);
        match self {
            Self::Scan(scan) => scan
                .axis(rank)
                .map_err(failure)?
                .ok_or_else(|| failure("scan axis is missing".into())),
            Self::Lp { axis, .. } | Self::Softmax { axis, .. } => {
                onnx_runtime_ir::squeeze::normalize_axes(&[axis], rank)
                    .map(|axes| axes[0])
                    .map_err(|error| failure(error.to_string()))
            }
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

pub(super) fn packed_normalization(node: &Node, graph: &Graph, opset: u64) -> Option<Operation> {
    if !node.is_default_domain() || opset < 1 {
        return None;
    }
    let (softmax, bf16_opset) = match node.op_type.as_str() {
        "LpNormalization" => (false, 22),
        "Softmax" | "LogSoftmax" => (true, 13),
        _ => return None,
    };
    if node
        .attributes
        .keys()
        .any(|key| key != "axis" && (softmax || key != "p"))
    {
        return None;
    }
    let ([Some(x)], [Some(y)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return None;
    };
    let x = graph.value(*x);
    if !matches!(storage(x.dtype), Some(1 | 2))
        || (x.dtype == DataType::BFloat16 && opset < bf16_opset)
        || x.dtype != graph.value(*y).dtype
    {
        return None;
    }
    let flatten_suffix = softmax && opset < 13;
    let axis = match node.attr("axis") {
        Some(axis) => axis.as_int()?,
        None if flatten_suffix => 1,
        None => -1,
    };
    let op = if softmax {
        Operation::Softmax {
            axis,
            logarithmic: node.op_type == "LogSoftmax",
            flatten_suffix,
        }
    } else {
        let power = match node.attr("p") {
            Some(power) => i32::try_from(power.as_int()?).ok()?,
            None => 2,
        };
        if !matches!(power, 1 | 2) {
            return None;
        }
        Operation::Lp { axis, power }
    };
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
        let extent = |dims: &[usize]| {
            checked_numel(dims)
                .and_then(|count| i32::try_from(count).ok())
                .ok_or_else(|| failure("axis extent exceeds signed GPU indexing limits"))
        };
        let (axis_length, inner) = if matches!(
            self.op,
            Operation::Softmax {
                flatten_suffix: true,
                ..
            }
        ) {
            (extent(&input.shape[axis..])?, 1)
        } else {
            (input.shape[axis] as i32, extent(&input.shape[axis + 1..])?)
        };
        if matches!(self.op, Operation::Scan(_)) && axis_length == 1 {
            // A one-element prefix preserves the input representation.
            // SAFETY: both dense byte spans have been validated.
            unsafe {
                std::ptr::copy(
                    input.data_ptr::<u8>(),
                    output.data_ptr_mut::<u8>(),
                    input.byte_size(),
                )
            };
            return Ok(());
        }
        let geometry = Geometry {
            elements,
            axis_length,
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
                let handle = if matches!(self.op, Operation::Scan(_)) {
                    let packed = match geometry.storage {
                        1 => Some(builder::WordFormat::Float16),
                        2 => Some(builder::WordFormat::BFloat16),
                        _ => None,
                    };
                    builder::log_prefix(
                        &self.backend.builder_api,
                        geometry.elements,
                        geometry.axis_length,
                        packed,
                        |distance, tails| {
                            scan_shader(geometry.axis_length, geometry.inner, distance, tails)
                        },
                        SCAN_FINISH,
                    )?
                } else {
                    // SAFETY: all geometry fits signed GPU indexing and diagnostics are writable.
                    let raw = unsafe {
                        match self.op {
                            Operation::Scan(_) => unreachable!(),
                            Operation::Lp { power, .. } => (self.backend.compile_lp_normalization)(
                                geometry.elements,
                                geometry.axis_length,
                                geometry.inner,
                                geometry.storage,
                                power,
                                diagnostics.as_mut_ptr(),
                                diagnostics.len(),
                            ),
                            Operation::Softmax { logarithmic, .. } => {
                                (self.backend.compile_softmax)(
                                    geometry.elements,
                                    geometry.axis_length,
                                    geometry.inner,
                                    geometry.storage,
                                    i32::from(logarithmic),
                                    diagnostics.as_mut_ptr(),
                                    diagnostics.len(),
                                )
                            }
                        }
                    };
                    NonNull::new(raw).ok_or_else(|| {
                        diagnostic(&format!("compile {}", self.op.name()), &diagnostics)
                    })?
                };
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            handle,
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

// Keep the maximum and remaining shifted sum separate so a large running
// value does not erase small log1p corrections.
fn scan_shader(length: i32, inner: i32, distance: i32, has_tail: bool) -> String {
    let (right, left) = if has_tail {
        (
            "tail = args.src_tail.Read(0, 0, slice);",
            "left_tail = args.src_tail.Read(0, 0, offset / 4)[offset % 4];",
        )
    } else {
        ("", "")
    };
    r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<0>();
  if (slice >= args.dst.Slices()) return;

  float4 high = args.src.Read(0, 0, slice);
  float4 tail = ucl::Init<float4>(0.0f);

SCAN_RIGHT_TAIL

  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int position = (index / SCAN_INNER) % SCAN_LENGTH;
    if (position < SCAN_DISTANCE) continue;
    int offset = index - SCAN_DISTANCE * SCAN_INNER;
    float left = args.src.Read(0, 0, offset / 4)[offset % 4];
    float right = high[lane];
    float left_tail = 0.0f;
SCAN_LEFT_TAIL

    uint left_bits = ucl::Reinterpret<float, uint>(left);
    uint right_bits = ucl::Reinterpret<float, uint>(right);
    uint left_abs = left_bits & 0x7fffffffu;
    uint right_abs = right_bits & 0x7fffffffu;
    // Test the encodings so backend fast math cannot hide NaNs or infinities.
    if (left_abs > 0x7f800000u) {
      high[lane] = left;
      tail[lane] = 0.0f;
    } else if (right_abs > 0x7f800000u) {
      tail[lane] = 0.0f;
    } else if (left_bits == 0x7f800000u || right_bits == 0xff800000u) {
      high[lane] = left;
      tail[lane] = left_tail;
    } else if (right_bits == 0x7f800000u || left_bits == 0xff800000u) {
      continue;
    } else if (left >= right) {
      high[lane] = left;
      tail[lane] = left_tail + exp(right - left) * (1.0f + tail[lane]);
    } else {
      tail[lane] += exp(left - right) * (1.0f + left_tail);
    }
  }
  args.dst.Write(high, 0, 0, slice);
  args.dst_tail.Write(tail, 0, 0, slice);
}

"#
    .replace("SCAN_RIGHT_TAIL", right)
    .replace("SCAN_LEFT_TAIL", left)
    .replace("SCAN_LENGTH", &length.to_string())
    .replace("SCAN_INNER", &inner.to_string())
    .replace("SCAN_DISTANCE", &distance.to_string())
}

const SCAN_FINISH: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;

  float4 result = args.maximum.Read(0, 0, slice);
  float4 tails = args.tail.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    float x = tails[lane];
    if (x == 0.0f) continue;
    float correction;
    if (x <= 0.0625f) {
      correction = x * (1.0f + x * (-0.5f + x * (0.333333333333f +
          x * (-0.25f + x * (0.2f + x * (-0.166666666667f + x * 0.142857142857f))))));
    } else {
      float sum = 1.0f + x;
      correction = log(sum) + (x - (sum - 1.0f)) / sum;
    }
    result[lane] += correction;
  }
  args.output.Write(result, 0, 0, slice);
}

"#;
