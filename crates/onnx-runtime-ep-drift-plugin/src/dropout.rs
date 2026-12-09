use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, checked_numel, dropout::*, static_shape};

use super::{Backend, DeviceGraph, diagnostic, region::builder};

fn compile(
    api: &builder::Api,
    words: i32,
    mask_elements: Option<i32>,
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let Some(elements) = mask_elements else {
        return builder::copy_words(api, words);
    };
    let mut graph = builder::Builder::new(api)?;
    let source = graph.word_input([1, 1, 1, words])?;
    let mask_words = (elements + 3) / 4;
    let [x, y, z] = builder::word_grid(mask_words as usize);
    let live_bytes = 1 + (elements - 1) % 4;
    let last_word = 0x01010101_u32 & (u32::MAX >> (32 - 8 * live_bytes));
    let code = format!(
        r#"
MAIN_FUNCTION($0) {{
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= {x} || gy >= {y}) return;
  int s = gx + {x} * (gy + {y} * ucl::GetGlobalId<2>());
  if (s >= args.output.Slices() || args.src.Channels() <= 0) return;
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {{
    int word = s * 4 + lane;
    if (word < args.output.Channels() - 1) {{
      result[lane] = 0x01010101;
    }} else if (word == args.output.Channels() - 1) {{
      result[lane] = {last_word};
    }}
  }}
  args.output.Write(result, 0, 0, s);
}}
"#
    );
    // The runtime input anchors the mask shader on backends that require a source.
    let mask = graph.named_word_shader(
        [(c"src", source)],
        [1, 1, 1, mask_words],
        Some([x, y, z]),
        &code,
    )?;
    graph.finish(&[source, mask])
}

pub(super) struct Dropout {
    node: Node,
    opset: u64,
    shapes: Vec<Vec<usize>>,
    elements: i32,
    mask: bool,
}

impl Dropout {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "Dropout"
            || opset < 13
            || !matches!(node.inputs.as_slice(), [Some(_), ..])
            || !(1..=3).contains(&node.inputs.len())
            || !matches!(node.outputs.as_slice(), [Some(_)] | [Some(_), _])
            || shapes.len() != node.inputs.len()
            || node
                .attributes
                .iter()
                .any(|(name, value)| name != "seed" || value.as_int().is_none())
        {
            return None;
        }
        let elements = i32::try_from(checked_numel(&shapes[0])?).ok()?;
        (elements <= i32::MAX - 3).then(|| Self {
            node: node.clone(),
            opset,
            shapes: shapes.to_vec(),
            elements,
            mask: node.outputs.get(1).is_some_and(Option::is_some),
        })
    }

    fn words(&self, dtype: DataType) -> Option<i32> {
        let size = dtype.checked_storage_bytes(self.elements as usize)?;
        let words = i32::try_from(size.div_ceil(4)).ok()?;
        (words <= i32::MAX - 3).then_some(words)
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        cfg!(target_endian = "little")
            && validate_claim(
                &self.node,
                self.opset,
                &self
                    .shapes
                    .iter()
                    .map(|shape| static_shape(shape.iter().copied()))
                    .collect::<Vec<_>>(),
                dtypes,
            )
            .is_ok()
            && dtypes
                .first()
                .is_some_and(|&dtype| self.words(dtype).is_some())
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(DropoutKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        })
    }
}

struct DropoutKernel {
    spec: Dropout,
    backend: Arc<Backend>,
    graph: Mutex<Option<(i32, DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift Dropout: {reason}"))
}

impl Kernel for DropoutKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() != self.spec.shapes.len() || outputs.len() != self.spec.node.outputs.len() {
            return Err(failure("tensor slots differ from the compiled signature"));
        }
        let data = &inputs[0];
        let ratio = inputs.get(1).filter(|v| !v.is_absent());
        let training = inputs.get(2).filter(|v| !v.is_absent());
        validate_data_type(self.spec.opset, data.dtype).map_err(failure)?;
        if let Some(ratio) = ratio {
            validate_ratio(self.spec.opset, ratio.dtype, ratio.shape.len()).map_err(failure)?;
        }
        if let Some(training) = training {
            validate_training_mode(training.dtype, training.shape.len()).map_err(failure)?;
            training.validate()?;
            if !training.device.device_type.is_host_accessible() {
                return Err(failure("training_mode must be host-accessible"));
            }
            // SAFETY: validated host Bool scalar.
            if unsafe { *training.data_ptr::<u8>() } != 0 {
                let Some(ratio) = ratio else {
                    return Err(failure(
                        "non-zero training dropout is unsupported; use evaluation mode or ratio=0",
                    ));
                };
                ratio.validate()?;
                if !ratio.device.device_type.is_host_accessible() {
                    return Err(failure("ratio must be host-accessible in training mode"));
                }
                let width = match ratio.dtype {
                    DataType::Float16 | DataType::BFloat16 => 2,
                    DataType::Float32 => 4,
                    DataType::Float64 => 8,
                    _ => {
                        return Err(failure(
                            "training ratio must be zero in a floating-point type of at least 16 bits",
                        ));
                    }
                };
                // SAFETY: validated host scalar spanning width bytes.
                let bits = unsafe { std::slice::from_raw_parts(ratio.data_ptr::<u8>(), width) };
                if bits[..width - 1].iter().any(|&x| x != 0) || bits[width - 1] & 0x7f != 0 {
                    return Err(failure(
                        "non-zero training dropout is unsupported; use evaluation mode or ratio=0",
                    ));
                }
            }
        }
        data.validate()?;
        if data.shape != self.spec.shapes[0]
            || !data.is_contiguous()
            || !data.device.device_type.is_host_accessible()
        {
            return Err(failure(
                "data must be a dense host tensor matching the compiled shape",
            ));
        }
        let valid_output = |output: &TensorMut, dtype| {
            output.dtype == dtype
                && output.shape == data.shape
                && output.is_contiguous()
                && output.device.device_type.is_host_accessible()
                && !output.is_absent()
        };
        let (primary, slots) = outputs.split_at_mut(1);
        let output = &mut primary[0];
        let mask = slots.first_mut().filter(|output| !output.is_absent());
        if !valid_output(output, data.dtype)
            || mask.is_some() != self.spec.mask
            || mask
                .as_ref()
                .is_some_and(|mask| !valid_output(mask, DataType::Bool))
        {
            return Err(failure(
                "output and optional Bool mask must match the input shape and compiled types",
            ));
        }
        output.validate()?;
        if let Some(mask) = mask.as_ref() {
            mask.validate()?;
        }
        if self.spec.elements == 0 {
            return Ok(());
        }
        let bytes = self.spec.elements as usize * data.dtype.byte_size();
        let words = self
            .spec
            .words(data.dtype)
            .ok_or_else(|| failure("data exceeds backend word capacity"))?;
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| failure("graph cache lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((count, graph)) if *count == words => graph,
            _ => {
                let handle = compile(
                    &self.backend.builder_api,
                    words,
                    self.spec.mask.then_some(self.spec.elements),
                )?;
                &cache
                    .insert((
                        words,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let source = data.data_ptr::<u8>();
        let mut staged_input = Vec::<u32>::new();
        let source = if bytes.is_multiple_of(4) && source.cast::<u32>().is_aligned() {
            source.cast::<c_void>()
        } else {
            staged_input.resize(words as usize, 0);
            // SAFETY: data covers the logical bytes and staging includes the last partial word.
            unsafe {
                std::ptr::copy_nonoverlapping(source, staged_input.as_mut_ptr().cast(), bytes)
            };
            staged_input.as_ptr().cast()
        };
        let mut destinations = [OutputWords::new(output, bytes), OutputWords::default()];
        if let Some(mask) = mask {
            destinations[1] = OutputWords::new(mask, self.spec.elements as usize);
        }
        let pointers = destinations.each_mut().map(OutputWords::pointer);
        // SAFETY: the input and each bound output span their compiled word counts.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [source].as_ptr(),
                pointers.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute Dropout", &error));
        }
        for buffer in destinations {
            buffer.finish();
        }
        Ok(())
    }
}

#[derive(Default)]
struct OutputWords {
    bytes: usize,
    output: *mut u8,
    words: Vec<u32>,
}

impl OutputWords {
    fn new(output: &mut TensorMut, bytes: usize) -> Self {
        let output = output.data_ptr_mut::<u8>();
        let words = if bytes.is_multiple_of(4) && output.cast::<u32>().is_aligned() {
            Vec::new()
        } else {
            vec![0; bytes.div_ceil(4)]
        };
        Self {
            bytes,
            output,
            words,
        }
    }

    fn pointer(&mut self) -> *mut c_void {
        if self.words.is_empty() {
            self.output.cast()
        } else {
            self.words.as_mut_ptr().cast()
        }
    }

    fn finish(self) {
        if !self.words.is_empty() {
            // SAFETY: the validated output is live and excludes any word padding.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.words.as_ptr().cast::<u8>(),
                    self.output,
                    self.bytes,
                )
            };
        }
    }
}
