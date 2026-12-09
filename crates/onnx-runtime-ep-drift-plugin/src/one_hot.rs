//! Dense OneHot generation with a runtime depth and bit-preserving values.

use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, checked_numel, squeeze::normalize_axes};

use super::{Backend, DeviceGraph, diagnostic, region::builder};

type Geometry = [i32; 4];

pub(super) struct OneHot {
    axis: usize,
}

impl OneHot {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let [indices, depth, values] = shapes else {
            return None;
        };
        if !node.is_default_domain()
            || node.op_type != "OneHot"
            || opset < 11
            || !depth.is_empty()
            || values.as_slice() != [2]
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node.attributes.keys().any(|key| key != "axis")
        {
            return None;
        }
        let axis = match node.attr("axis") {
            Some(axis) => axis.as_int()?,
            None => -1,
        };
        Some(Self {
            axis: normalize_axes(&[axis], indices.len() + 1).ok()?[0],
        })
    }

    pub(super) fn supports(dtypes: &[DataType]) -> bool {
        cfg!(target_endian = "little")
            && matches!(
                dtypes,
                [
                    DataType::Int32 | DataType::Int64,
                    DataType::Int32 | DataType::Int64,
                    DataType::Float32
                        | DataType::Float64
                        | DataType::Int32
                        | DataType::Uint32
                        | DataType::Int64
                        | DataType::Uint64,
                ]
            )
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(OneHotKernel {
            axis: self.axis,
            backend,
            graph: Mutex::new(None),
        })
    }
}

struct OneHotKernel {
    axis: usize,
    backend: Arc<Backend>,
    graph: Mutex<Option<(Geometry, DeviceGraph)>>,
}

fn failure(reason: &str) -> EpError {
    EpError::KernelFailed(format!("ML Drift OneHot: {reason}"))
}

fn read_index(input: &TensorView, index: usize) -> i64 {
    // SAFETY: the caller checked the dense host tensor, its dtype and index.
    unsafe {
        if input.dtype == DataType::Int64 {
            input.data_ptr::<i64>().add(index).read_unaligned()
        } else {
            i64::from(input.data_ptr::<i32>().add(index).read_unaligned())
        }
    }
}

impl Kernel for OneHotKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([indices, depth, values], [output]) = (inputs, outputs) else {
            return Err(failure(
                "expected indices, scalar depth, two values, and one output",
            ));
        };
        if !OneHot::supports(&[indices.dtype, depth.dtype, values.dtype])
            || !depth.shape.is_empty()
            || values.shape != [2]
            || self.axis > indices.shape.len()
            || inputs.iter().any(|tensor| {
                !tensor.is_contiguous() || !tensor.device.is_host_accessible() || tensor.is_absent()
            })
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
            || output.dtype != values.dtype
            || output.is_absent()
        {
            return Err(failure(
                "expected dense host tensors, integer indices and scalar depth, and matching 32- or 64-bit values and output",
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        output.validate()?;
        let depth_value = read_index(depth, 0);
        let depth = usize::try_from(depth_value)
            .ok()
            .filter(|&value| value > 0)
            .ok_or_else(|| failure("depth must be a positive integer"))?;
        let mut shape = indices.shape.to_vec();
        shape.insert(self.axis, depth);
        if output.shape != shape {
            return Err(failure(
                "output shape does not match indices, depth and insertion axis",
            ));
        }
        let count = checked_numel(indices.shape)
            .ok_or_else(|| failure("indices element count overflows"))?;
        if count == 0 {
            return Ok(());
        }
        let width = values.dtype.byte_size() / 4;
        let inner = checked_numel(&indices.shape[self.axis..])
            .ok_or_else(|| failure("inner index count overflows"))?;
        let words = count
            .checked_mul(depth)
            .and_then(|elements| elements.checked_mul(width))
            .filter(|&words| words <= (i32::MAX - 3) as usize)
            .ok_or_else(|| failure("output exceeds backend index limits"))?;
        let geometry = [count as i32, depth as i32, inner as i32, width as i32];
        let selection: Vec<i32> = (0..count)
            .map(|index| {
                let value = read_index(indices, index);
                match value {
                    valid if (0..depth_value).contains(&valid) => valid as i32,
                    negative if (-depth_value..0).contains(&negative) => {
                        (negative + depth_value) as i32
                    }
                    _ => -1,
                }
            })
            .collect();
        let mut raw_values = [0_u32; 4];
        // SAFETY: values has two validated elements of width one or two words.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.data_ptr::<u8>(),
                raw_values.as_mut_ptr().cast(),
                width * 8,
            );
        }
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                let [count, depth, inner, width] = geometry;
                let source = one_hot_shader(depth, inner, width);
                let handle = builder::word_shader(
                    &self.backend.builder_api,
                    [
                        (c"indices", [1, 1, 1, count]),
                        (c"values", [1, 1, 1, 2 * width]),
                    ],
                    [1, 1, 1, words as i32],
                    &source,
                )?;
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
        let destination = output.data_ptr_mut::<u8>();
        let mut staging = Vec::<u32>::new();
        let pointer = if destination.cast::<u32>().is_aligned() {
            destination.cast()
        } else {
            staging.resize(words, 0);
            staging.as_mut_ptr().cast()
        };
        // SAFETY: selection, raw values, and the output match the compiled dense ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [selection.as_ptr().cast(), raw_values.as_ptr().cast()].as_ptr(),
                [pointer].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute OneHot", &error));
        }
        if !staging.is_empty() {
            // SAFETY: the validated output and staging have the same logical byte count.
            unsafe {
                std::ptr::copy_nonoverlapping(staging.as_ptr().cast::<u8>(), destination, words * 4)
            };
        }
        Ok(())
    }
}

fn one_hot_shader(depth: i32, inner: i32, width: i32) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices()) return;
  int4 result = ucl::Init<int4>(0);
  int4 values = args.values.Read(0, 0, 0);
  for (int lane = 0; lane < 4; ++lane) {{
    int word = s * 4 + lane;
    if (word < args.output.Channels()) {{
      int element = word / {width};
      int group = element / {inner};
      int index = group / {depth} * {inner} + element % {inner};
      int4 choices = args.indices.Read(0, 0, index / 4);
      int offset = word % {width};
      if (choices[index % 4] == group % {depth}) offset += {width};
      result[lane] = values[offset];
    }}
  }}
  args.output.Write(result, 0, 0, s);
}}
"#
    )
}
