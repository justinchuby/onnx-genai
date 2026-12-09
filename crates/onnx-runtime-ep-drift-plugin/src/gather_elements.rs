use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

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

pub(super) struct GatherElements {
    data: [i32; 4],
    indices: [i32; 4],
    axis: usize,
}

impl GatherElements {
    pub(super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "GatherElements"
            || !node.is_default_domain()
            || opset < 11
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
            || node.outputs.len() != 1
            || node.attributes.keys().any(|key| key != "axis")
        {
            return None;
        }
        let [data, indices] = shapes else { return None };
        if data.len() != indices.len() {
            return None;
        }
        let raw_axis = match node.attr("axis") {
            Some(axis) => axis.as_int()?,
            None => 0,
        };
        let axis = onnx_runtime_ir::squeeze::normalize_axes(&[raw_axis], data.len()).ok()?[0];
        if data
            .iter()
            .zip(indices)
            .enumerate()
            .any(|(dim, (source, index))| dim != axis && index > source)
        {
            return None;
        }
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

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        matches!(dtypes, [data, DataType::Int32 | DataType::Int64] if self.words(*data).is_some())
    }

    fn compile_graph(&self, backend: &Arc<Backend>, words: i32) -> Result<Compiled> {
        let input_words = self.data.iter().product::<i32>() * words;
        let output_elements = self.indices.iter().product::<i32>();
        let output_words = output_elements * words;
        let [_, input_h, input_w, input_c] = self.data;
        let [_, index_h, index_w, index_c] = self.indices;
        let grid = builder::word_grid(output_words as usize);
        let [gx, gy, _] = grid;
        let shader = SHADER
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
            .replace("INPUT_WIDTH_STRIDE", &input_c.to_string());
        // Flat ports preserve the dense ONNX order independently of device packing.
        let data_shape = [1, 1, 1, input_words];
        let indices_shape = [1, 1, 1, output_elements];
        let output_shape = [1, 1, 1, output_words];
        if let Some(api) = &backend.primitive_api {
            let graph =
                SessionGraph::prepare(api, output_words as usize * size_of::<i32>(), |graph| {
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
                })?;
            if let Some(graph) = graph {
                return Ok(Compiled::Primitive(graph));
            }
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

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(GatherElementsKernel {
            backend: Arc::clone(backend),
            compiled: Mutex::new(None),
            spec: self,
            shapes: shapes.to_vec(),
        }))
    }
}

enum Compiled {
    Primitive(SessionGraph),
    Existing(DeviceGraph),
}

struct GatherElementsKernel {
    backend: Arc<Backend>,
    compiled: Mutex<Option<(i32, Compiled)>>,
    spec: GatherElements,
    shapes: Vec<Vec<usize>>,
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
            || data.shape != self.shapes[0]
            || indices.shape != self.shapes[1]
            || !matches!(indices.dtype, DataType::Int32 | DataType::Int64)
            || !self.spec.supports(&[data.dtype, indices.dtype])
            || output.shape != self.shapes[1]
            || output.dtype != data.dtype
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed("ML Drift GatherElements requires the compiled host buffer shapes and matching whole-word data and output types".into()));
        }
        let word_width = self.spec.words(data.dtype).ok_or_else(|| {
            EpError::KernelFailed("ML Drift GatherElements exceeds backend word capacity".into())
        })?;
        data.validate()?;
        indices.validate()?;
        output.validate()?;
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
            normalize_indices(indices, self.spec.data[self.spec.axis]).map_err(|error| {
                EpError::KernelFailed(format!("ML Drift GatherElements indices: {error}"))
            })?;
        let sources = [data.cast(), indices.as_ptr().cast()];
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift GatherElements graph cache lock is poisoned".into())
        })?;
        if !compiled
            .as_ref()
            .is_some_and(|(cached, _)| *cached == word_width)
        {
            let graph = self.spec.compile_graph(&self.backend, word_width)?;
            *compiled = Some((word_width, graph));
        }
        let graph = &mut compiled.as_mut().expect("graph cached after compilation").1;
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
            (graph.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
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

  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; lane += ELEMENT_WORDS) {
    int element = (slice * 4 + lane) / ELEMENT_WORDS;
    if (element >= args.indices.Channels()) break;
    int remaining = element;
    int c = remaining % INDEX_CHANNELS;
    remaining /= INDEX_CHANNELS;
    int x = remaining % INDEX_WIDTH;
    remaining /= INDEX_WIDTH;
    int y = remaining % INDEX_HEIGHT;
    int b = remaining / INDEX_HEIGHT;
    int selected = args.indices.Read(0, 0, element / 4)[element % 4];
    int source = (GATHER_AXIS == 0 ? selected : b) * INPUT_BATCH_STRIDE
               + (GATHER_AXIS == 1 ? selected : y) * INPUT_HEIGHT_STRIDE
               + (GATHER_AXIS == 2 ? selected : x) * INPUT_WIDTH_STRIDE
               + (GATHER_AXIS == 3 ? selected : c);
    int word = source * ELEMENT_WORDS;
    int4 packed = args.data.Read(0, 0, word / 4);
    for (int part = 0; part < ELEMENT_WORDS; ++part) {
      result[lane + part] = packed[word % 4 + part];
    }
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
