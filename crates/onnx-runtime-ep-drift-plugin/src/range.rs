//! Construction of a Range with a runtime scalar extent.

use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    range::{float32_len, integer_len},
};

use super::{Backend, DeviceGraph, diagnostic, region::builder};

type Geometry = [i32; 2];

pub(super) fn matches(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> bool {
    node.is_default_domain()
        && node.op_type == "Range"
        && opset >= 11
        && matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_)])
        && matches!(node.outputs.as_slice(), [Some(_)])
        && node.attributes.iter().all(|(name, value)| {
            opset >= 27 && name == "stash_type" && matches!(value.as_int(), Some(1 | 11))
        })
        && matches!(shapes, [start, limit, delta] if start.is_empty() && limit.is_empty() && delta.is_empty())
}

pub(super) fn supports(dtypes: &[DataType]) -> bool {
    cfg!(target_endian = "little")
        && matches!(dtypes, [start @ (DataType::Float32 | DataType::Int32 | DataType::Int64), limit, delta]
        if start == limit && limit == delta)
}

pub(super) fn prepare(backend: Arc<Backend>, host: Box<dyn Kernel>) -> Box<dyn Kernel> {
    Box::new(RangeKernel {
        backend,
        host,
        compiled: Mutex::new(None),
    })
}

struct RangeKernel {
    backend: Arc<Backend>,
    host: Box<dyn Kernel>,
    compiled: Mutex<Option<(Geometry, DeviceGraph)>>,
}

impl Kernel for RangeKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let failure = |reason: &str| EpError::KernelFailed(format!("ML Drift Range: {reason}"));
        let ([start, limit, delta], [output]) = (inputs, outputs) else {
            return Err(failure("expected three scalars and one output"));
        };
        if !supports(&[start.dtype, limit.dtype, delta.dtype])
            || inputs.iter().any(|input| {
                !input.shape.is_empty() || !input.device.is_host_accessible() || input.is_absent()
            })
            || output.dtype != start.dtype
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(failure(
                "expected matching host FP32, INT32 or INT64 scalars and a dense output",
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        let (count, mode, parameters) = if start.dtype == DataType::Float32 {
            let read = |input: &TensorView| {
                // SAFETY: each validated host scalar has its full element backing.
                unsafe { input.data_ptr::<f32>().read_unaligned() }
            };
            let (start, limit, delta) = (read(start), read(limit), read(delta));
            if !start.is_finite() || !limit.is_finite() || !delta.is_finite() {
                return Err(failure("start, limit and delta must be finite FP32 values"));
            }
            (
                float32_len(start, limit, delta),
                0,
                [start.to_bits(), 0, delta.to_bits(), 0],
            )
        } else {
            let wide = start.dtype == DataType::Int64;
            let read = |input: &TensorView| {
                // SAFETY: each validated host scalar has its full element backing.
                unsafe {
                    if wide {
                        input.data_ptr::<i64>().read_unaligned()
                    } else {
                        i64::from(input.data_ptr::<i32>().read_unaligned())
                    }
                }
            };
            let (start, limit, delta) = (read(start), read(limit), read(delta));
            (
                integer_len(start, limit, delta),
                if wide { 2 } else { 1 },
                [
                    start as u32,
                    (start >> 32) as u32,
                    delta as u32,
                    (delta >> 32) as u32,
                ],
            )
        };
        let count = count.map_err(|reason| EpError::KernelFailed(reason.into()))?;
        if output.shape != [count] {
            return Err(failure(&format!(
                "expected output shape [{count}], got {:?}",
                output.shape
            )));
        }
        output.validate()?;
        if count == 0 {
            return Ok(());
        }
        // Small integer sequences already have host scalar inputs and can
        // become shape or index metadata without a device round trip.
        const MAX_HOST_RANGE_ELEMENTS: usize = 1024;
        if mode != 0 && count <= MAX_HOST_RANGE_ELEMENTS {
            return self.host.execute(inputs, std::slice::from_mut(output));
        }
        let count = i32::try_from(count)
            .ok()
            .filter(|&count| count <= (i32::MAX - 3) / mode.max(1))
            .ok_or_else(|| failure("output exceeds GPU word capacity; use a shorter range"))?;
        let geometry = [count, mode];
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| failure("graph cache lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                let handle = compile(&self.backend.builder_api, geometry)?;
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
        // SAFETY: parameters and output match the compiled word layout.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [parameters.as_ptr().cast()].as_ptr(),
                [output.data_ptr_mut::<u8>().cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute Range", &error));
        }
        Ok(())
    }
}

fn compile(
    api: &builder::Api,
    [count, mode]: Geometry,
) -> Result<std::ptr::NonNull<crate::NxrtDriftExecutable>> {
    let params_shape = [1, 1, 1, 4];
    let shape = [1, 1, 1, count * mode.max(1)];
    if mode == 0 {
        // Keep the rounded product in a separate dispatch before adding the
        // start value, matching CPU arithmetic on drivers that contract FMA.
        let mut graph = builder::Builder::new(api)?;
        let params = graph.word_input(params_shape)?;
        let product = graph.named_shader([(c"params", params)], shape, FLOAT_PRODUCT)?;
        let result = graph.named_shader(
            [(c"params", params), (c"product", product)],
            shape,
            FLOAT_ADD,
        )?;
        graph.finish(&[result])
    } else {
        let shader = INTEGER_RANGE.replace("WORDS_PER_VALUE", &mode.to_string());
        builder::word_shader(api, [(c"params", params_shape)], shape, &shader)
    }
}

const FLOAT_PRODUCT: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  float step = ucl::Reinterpret<int, float>(args.params.Read(0, 0, 0).z);
  float4 value = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    value[lane] = ucl::Convert<float>(index) * step;
  }
  args.output.Write(value, 0, 0, slice);
}
"#;

const FLOAT_ADD: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  float start = ucl::Reinterpret<int, float>(args.params.Read(0, 0, 0).x);
  float4 value = args.product.Read(0, 0, slice) + ucl::Init<float4>(start);
  args.output.Write(value, 0, 0, slice);
}
"#;

const INTEGER_RANGE: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int4 parameters = args.params.Read(0, 0, 0);
  uint start_low = ucl::Reinterpret<int, uint>(parameters.x);
  uint start_high = ucl::Reinterpret<int, uint>(parameters.y);
  uint step_low = ucl::Reinterpret<int, uint>(parameters.z);
  uint step_high = ucl::Reinterpret<int, uint>(parameters.w);
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word < args.output.Channels()) {
      uint index = ucl::Convert<uint>(word / WORDS_PER_VALUE);
      uint low = start_low + index * step_low;
      uint value = low;
      if (WORDS_PER_VALUE == 2 && (word & 1) != 0) {
        // Upper half of a 32-by-32 product using 16-bit limbs.
        uint index_low = index & 65535u;
        uint index_high = index >> 16u;
        uint delta_low = step_low & 65535u;
        uint delta_high = step_low >> 16u;
        uint middle = index_high * delta_low + ((index_low * delta_low) >> 16u);
        uint cross = index_low * delta_high + (middle & 65535u);
        uint high_product = index_high * delta_high + (middle >> 16u) + (cross >> 16u);
        value = start_high + index * step_high + high_product;
        if (low < start_low) value += 1u;
      }
      result[lane] = ucl::Reinterpret<uint, int>(value);
    }
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
