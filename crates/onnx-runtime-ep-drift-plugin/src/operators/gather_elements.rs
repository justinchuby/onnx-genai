use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{
    Backend, DeviceGraph, bhwc, diagnostic,
    drift::{
        builder::{Scalar, Tensor},
        session_graph::SessionGraph,
    },
    normalize_indices,
    region::builder,
    words_per_element,
};

pub(super) fn is_gather_elements(node: &Node, opset: u64) -> bool {
    node.op_type == "GatherElements" && node.is_default_domain() && opset >= 11
}

fn axis(node: &Node, rank: usize) -> Option<usize> {
    if !(1..=4).contains(&rank)
        || !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || node.attributes.keys().any(|key| key != "axis")
    {
        return None;
    }
    let raw = match node.attr("axis") {
        Some(axis) => axis.as_int()?,
        None => 0,
    };
    Some(onnx_runtime_ir::squeeze::normalize_axes(&[raw], rank).ok()?[0])
}

pub(super) fn supports(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    let ([source, indices], [data, DataType::Int32 | DataType::Int64]) = (shapes, dtypes) else {
        return false;
    };
    let Some(axis) = axis(node, source.len()) else {
        return false;
    };
    let Some(words) = words_per_element(*data) else {
        return false;
    };
    let fits = |shape: &Shape| {
        shape
            .iter()
            .filter_map(|dim| dim.as_static())
            .try_fold(words as usize, |count, extent| {
                count
                    .checked_mul(extent)
                    .filter(|&size| size <= (i32::MAX - 3) as usize)
            })
            .is_some()
    };
    source.len() == indices.len()
        && source
            .iter()
            .zip(indices)
            .enumerate()
            .all(|(dim, (source, index))| {
                dim == axis
                    || source
                        .as_static()
                        .zip(index.as_static())
                        .is_none_or(|(source, index)| index <= source)
            })
        && fits(source)
        && fits(indices)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GatherElements {
    data: [i32; 4],
    indices: [i32; 4],
    axis: usize,
}

impl GatherElements {
    fn new(axis: usize, data: &[usize], indices: &[usize]) -> Option<Self> {
        Some(Self {
            data: bhwc(data)?,
            indices: bhwc(indices)?,
            axis: axis + 4 - data.len(),
        })
    }

    fn words(&self, dtype: DataType) -> Option<i32> {
        let words = words_per_element(dtype)?;
        [self.data, self.indices]
            .iter()
            .all(|shape| {
                shape.iter().map(|&d| i64::from(d)).product::<i64>() * i64::from(words)
                    <= i64::from(i32::MAX - 3)
            })
            .then_some(words)
    }

    fn shader(&self, words: i32, grid: [i32; 3], checked: bool) -> String {
        let [_, input_h, input_w, input_c] = self.data;
        let [_, index_h, index_w, index_c] = self.indices;
        let [gx, gy, _] = grid;
        SHADER
            .replace(
                "RESULT_TYPE",
                if checked && words == 1 {
                    "float4"
                } else {
                    "int4"
                },
            )
            .replace(
                "INDEX_LIMIT",
                if checked {
                    "args.indices.Channels() / 2"
                } else {
                    "args.indices.Channels()"
                },
            )
            .replace(
                "INIT_CHECK",
                if checked {
                    "float4 failed = ucl::Init<float4>(0.0f);"
                } else {
                    ""
                },
            )
            .replace(
                "WRITE_CHECK",
                if checked {
                    "args.failed.Write(failed, 0, 0, slice);"
                } else {
                    ""
                },
            )
            .replace(
                "READ_INDEX",
                if checked {
                    CHECKED_INDEX
                } else {
                    "int selected = args.indices.Read(0, 0, element / 4)[element % 4];"
                },
            )
            .replace("AXIS_EXTENT", &self.data[self.axis].to_string())
            .replace("GRID_X", &gx.to_string())
            .replace("GRID_Y", &gy.to_string())
            .replace("GATHER_AXIS", &self.axis.to_string())
            .replace("ELEMENT_WORDS", &words.to_string())
            .replace("INDEX_HEIGHT", &index_h.to_string())
            .replace("INDEX_WIDTH", &index_w.to_string())
            .replace("INDEX_CHANNELS", &index_c.to_string())
            .replace(
                "INPUT_BATCH_STRIDE",
                &(input_h * input_w * input_c).to_string(),
            )
            .replace("INPUT_HEIGHT_STRIDE", &(input_w * input_c).to_string())
            .replace("INPUT_WIDTH_STRIDE", &input_c.to_string())
    }

    fn compile_graph(&self, backend: &Arc<Backend>, words: i32) -> Result<Compiled> {
        let input_words = self.data.iter().product::<i32>() * words;
        let output_elements = self.indices.iter().product::<i32>();
        let output_words = output_elements * words;
        let grid = builder::word_grid(output_words as usize);
        let shader = self.shader(words, grid, false);
        // Flat ports preserve the dense ONNX order independently of device packing.
        let data_shape = [1, 1, 1, input_words];
        let indices_shape = [1, 1, 1, output_elements];
        let output_shape = [1, 1, 1, output_words];
        let graph = SessionGraph::prepare(
            &backend.primitive_api,
            output_words as usize * size_of::<i32>(),
            |graph| {
                let data = graph.input(Tensor::new(data_shape, Scalar::I32)?)?;
                let indices = graph.input(Tensor::new(indices_shape, Scalar::I32)?)?;
                // SAFETY: grid/axis bounds guard the output, and Rust validates the
                // indices and dense word extent before executing the generated shader.
                let values = unsafe {
                    graph.shader(
                        &shader,
                        &[(c"data", &data), (c"indices", &indices)],
                        &[(c"output", Tensor::new(output_shape, Scalar::I32)?)],
                        Some(grid.map(|n| n as u32)),
                        None,
                    )?
                };
                values.into_iter().next().ok_or_else(|| {
                    EpError::KernelFailed(
                        "ML Drift GatherElements shader returned no output".into(),
                    )
                })
            },
        )?;
        if let Some(graph) = graph {
            return Ok(Compiled::Primitive(graph));
        }
        let handle = builder::word_shader_grid(
            &backend.builder_api,
            [(c"data", data_shape), (c"indices", indices_shape)],
            output_shape,
            Some(grid),
            &shader,
        )?;
        Ok(Compiled::Existing(DeviceGraph {
            handle,
            backend: Arc::clone(backend),
        }))
    }
}

pub(crate) fn emit_checked(
    builder: &mut crate::drift::builder::Builder,
    node: &Node,
    inputs: &[crate::drift::builder::Value],
    data_shape: &[usize],
    index_shape: &[usize],
    dtype: DataType,
    output: Tensor,
) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
    use crate::drift::builder::Reduction;
    let invalid = || {
        EpError::KernelFailed("Drift GatherElements requires matching nonempty FP32/INT64 data and INT64 index ranks, a valid axis, and bounded geometry".into())
    };
    let selected_axis = axis(node, data_shape.len()).ok_or_else(invalid)?;
    let [data, indices] = inputs else {
        return Err(invalid());
    };
    if data_shape.len() != index_shape.len()
        || data_shape
            .iter()
            .zip(index_shape)
            .enumerate()
            .any(|(axis, (data, indices))| axis != selected_axis && indices > data)
    {
        return Err(invalid());
    }
    let geometry =
        GatherElements::new(selected_axis, data_shape, index_shape).ok_or_else(invalid)?;
    let elements = |shape: &[usize], max| {
        onnx_runtime_ir::checked_numel(shape)
            .filter(|&n| n > 0 && n <= max)
            .map(|n| n as i32)
            .ok_or_else(invalid)
    };
    let (width, scalar) = match dtype {
        DataType::Float32 => (1, Scalar::F32),
        DataType::Int64 => (2, Scalar::I32),
        _ => return Err(invalid()),
    };
    let source = elements(data_shape, (i32::MAX - 3) as usize / width as usize)?;
    let count = elements(index_shape, (i32::MAX - 3) as usize / 2)?;
    let data = builder.reshape(data, [1, 1, 1, source * width])?;
    let indices = builder.reshape(indices, [1, 1, 1, count * 2])?;
    let flat = Tensor::new([1, 1, 1, count * width], scalar)?;
    let status = Tensor::new(flat.shape(), Scalar::F32)?;
    let grid = builder::word_grid((count * width) as usize);
    let shader = geometry.shader(width, grid, true);
    // SAFETY: geometry and port sizes are proven above and the shader bounds-checks
    // each signed index before calculating the source offset.
    let values = unsafe {
        builder.shader(
            &shader,
            &[(c"data", &data), (c"indices", &indices)],
            &[(c"output", flat), (c"failed", status)],
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    let result = builder.reshape(&values[0], output.shape())?;
    let failed = builder.reduce(Reduction::Max, &values[1], 1 << 3)?;
    Ok((result, failed))
}

pub(super) fn prepare(
    node: &Node,
    shapes: &[Vec<usize>],
    backend: Arc<Backend>,
) -> Result<Box<dyn Kernel>> {
    let [data, indices] = shapes else {
        return Err(EpError::KernelFailed(
            "ML Drift GatherElements requires two input shapes".into(),
        ));
    };
    let axis = axis(node, data.len()).filter(|_| data.len() == indices.len()).ok_or_else(|| {
        EpError::KernelFailed(
            format!("ML Drift GatherElements requires matching input ranks 1–4 and a valid axis, got {shapes:?}"),
        )
    })?;
    Ok(Box::new(GatherElementsKernel {
        backend,
        compiled: Mutex::new(None),
        axis,
    }))
}

enum Compiled {
    Primitive(SessionGraph),
    Existing(DeviceGraph),
}

struct GatherElementsKernel {
    backend: Arc<Backend>,
    compiled: Mutex<Option<(GatherElements, i32, Compiled)>>,
    axis: usize,
}

impl Kernel for GatherElementsKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([data, indices], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift GatherElements requires data, indices and one output".into(),
            ));
        };
        let valid = |input: &TensorView| {
            input.device.device_type.is_host_accessible()
                && input.is_contiguous()
                && !input.is_absent()
        };
        if !valid(data)
            || !valid(indices)
            || !(1..=4).contains(&data.shape.len())
            || self.axis >= data.shape.len()
            || data.shape.len() != indices.shape.len()
            || data
                .shape
                .iter()
                .zip(indices.shape)
                .enumerate()
                .any(|(dim, (&source, &index))| dim != self.axis && index > source)
            || !matches!(indices.dtype, DataType::Int32 | DataType::Int64)
            || words_per_element(data.dtype).is_none()
            || output.shape != indices.shape
            || output.dtype != data.dtype
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed("ML Drift GatherElements requires valid host buffer shapes and matching whole-word data and output types".into()));
        }
        data.validate()?;
        indices.validate()?;
        output.validate()?;
        if indices.shape.contains(&0) {
            return Ok(());
        }
        let geometry =
            GatherElements::new(self.axis, data.shape, indices.shape).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift GatherElements cannot bind shapes {:?} and {:?} to its device ports",
                    data.shape, indices.shape
                ))
            })?;
        let word_width = geometry.words(data.dtype).ok_or_else(|| {
            EpError::KernelFailed("ML Drift GatherElements exceeds backend word capacity".into())
        })?;
        let input_bytes = data.checked_byte_size().ok_or_else(|| {
            EpError::KernelFailed("ML Drift GatherElements input byte extent overflow".into())
        })?;
        let output_bytes = output.checked_byte_size().ok_or_else(|| {
            EpError::KernelFailed("ML Drift GatherElements output byte extent overflow".into())
        })?;
        let data = data.data_ptr::<u32>();
        let destination = output.data_ptr_mut::<u32>();
        if data.is_null()
            || !data.is_aligned()
            || destination.is_null()
            || !destination.is_aligned()
        {
            return Err(EpError::KernelFailed(
                "ML Drift GatherElements data or output is null or unaligned".into(),
            ));
        }
        let indices =
            normalize_indices(indices, geometry.data[geometry.axis]).map_err(|error| {
                EpError::KernelFailed(format!("ML Drift GatherElements indices: {error}"))
            })?;
        let sources = [data.cast(), indices.as_ptr().cast()];
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift GatherElements graph cache lock is poisoned".into())
        })?;
        if !compiled
            .as_ref()
            .is_some_and(|(shape, width, _)| *shape == geometry && *width == word_width)
        {
            let graph = geometry.compile_graph(&self.backend, word_width)?;
            *compiled = Some((geometry, word_width, graph));
        }
        let graph = &mut compiled.as_mut().expect("graph cached after compilation").2;
        let graph = match graph {
            Compiled::Primitive(graph) => {
                {
                    // SAFETY: tensor validation established the input extent and normalized
                    // indices are owned for the entire synchronous call.
                    let values = unsafe { std::slice::from_raw_parts(data.cast(), input_bytes) };
                    let indices = unsafe {
                        std::slice::from_raw_parts(
                            indices.as_ptr().cast(),
                            indices.len() * size_of::<i32>(),
                        )
                    };
                    graph.run(&[values, indices])?;
                }
                // SAFETY: the input borrows ended before writing the validated output span.
                let output =
                    unsafe { std::slice::from_raw_parts_mut(destination.cast(), output_bytes) };
                return graph.read_output(output);
            }
            Compiled::Existing(graph) => graph,
        };
        let mut error = [0; 1024];
        // SAFETY: validated dense tensors and the normalized indices remain live through the call.
        let status = unsafe {
            graph
                .handle
                .run(&sources, &[destination.cast()], &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute GatherElements", &error));
        }
        Ok(())
    }
}

const SHADER: &str = r#"
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= GRID_X || gy >= GRID_Y) return;
  int slice = (ucl::GetGlobalId<2>() * GRID_Y + gy) * GRID_X + gx;
  if (slice >= args.output.Slices()) return;

  RESULT_TYPE result = ucl::Init<RESULT_TYPE>(0);
  INIT_CHECK
  for (int lane = 0; lane < 4; lane += ELEMENT_WORDS) {
    int element = (slice * 4 + lane) / ELEMENT_WORDS;
    if (element >= INDEX_LIMIT) break;
    int remaining = element;
    int c = remaining % INDEX_CHANNELS;
    remaining /= INDEX_CHANNELS;
    int x = remaining % INDEX_WIDTH;
    remaining /= INDEX_WIDTH;
    int y = remaining % INDEX_HEIGHT;
    int b = remaining / INDEX_HEIGHT;
    READ_INDEX
    int source = (GATHER_AXIS == 0 ? selected : b) * INPUT_BATCH_STRIDE
               + (GATHER_AXIS == 1 ? selected : y) * INPUT_HEIGHT_STRIDE
               + (GATHER_AXIS == 2 ? selected : x) * INPUT_WIDTH_STRIDE
               + (GATHER_AXIS == 3 ? selected : c);
    int word = source * ELEMENT_WORDS;
    RESULT_TYPE packed_word = args.data.Read(0, 0, word / 4);
    for (int part = 0; part < ELEMENT_WORDS; ++part) {
      result[lane + part] = packed_word[word % 4 + part];
    }
  }
  args.output.Write(result, 0, 0, slice);
  WRITE_CHECK
}
"#;

pub(crate) const CHECKED_INDEX: &str = r#"
    int word_index = element * 2;
    int4 pair = args.indices.Read(0, 0, word_index / 4);
    int selected = pair[word_index % 4];
    int high = pair[word_index % 4 + 1];
    if (high != (selected < 0 ? -1 : 0) ||
        selected < -AXIS_EXTENT || selected >= AXIS_EXTENT) {
      failed[lane] = 1.0f;
      continue;
    }
    if (selected < 0) selected += AXIS_EXTENT;
"#;
