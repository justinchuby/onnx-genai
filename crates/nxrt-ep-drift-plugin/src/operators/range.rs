//! Construction of a Range with a runtime scalar extent.

use std::sync::{Arc, Mutex};

use nxrt_ep_api::tensor::host::write_dense_bytes;
use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::range::integer_values;
use nxrt_ir::{DataType, Node, range::float32_len};

use super::{Backend, DeviceGraph, diagnostic, region::builder};

type Geometry = [i32; 2];

pub(super) fn matches(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> bool {
    node.is_default_domain()
        && node.op_type == "Range"
        && opset >= 11
        && matches!(node.inputs(), [Some(_), Some(_), Some(_)])
        && matches!(node.outputs(), [Some(_)])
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

pub(super) fn prepare(backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(RangeKernel {
        backend,
        compiled: Mutex::new(None),
    })
}

struct RangeKernel {
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Geometry, DeviceGraph)>>,
}

#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_integer_range_keeps_the_host_cutoff() -> anyhow::Result<()> {
    use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let kernel = RangeKernel {
        backend: Arc::new(Backend::load(std::path::Path::new(&path))?),
        compiled: Mutex::new(None),
    };
    let input = |value: &i64| {
        TensorView::new(
            DevicePtr(std::ptr::from_ref(value).cast()),
            DataType::Int64,
            &[],
            &[],
            DeviceId::cpu(),
        )
    };
    for (limit, compiled) in [(1024_i64, false), (1025, true)] {
        let count = limit as usize;
        let mut output = vec![i64::MIN; count];
        kernel.execute(
            &[input(&0), input(&limit), input(&1)],
            &mut [TensorMut::new(
                DevicePtrMut(output.as_mut_ptr().cast()),
                DataType::Int64,
                &[count],
                &[1],
                DeviceId::cpu(),
            )],
        )?;
        assert_eq!(kernel.compiled.lock().unwrap().is_some(), compiled);
        assert!(output.into_iter().eq(0..limit));
    }
    Ok(())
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
        let range_error = |reason: &str| EpError::KernelFailed(reason.into());
        let (count, mode, parameters, integer) = if start.dtype == DataType::Float32 {
            let read = |input: &TensorView| {
                // SAFETY: each validated host scalar has its full element backing.
                unsafe { input.data_ptr::<f32>().read_unaligned() }
            };
            let (start, limit, delta) = (read(start), read(limit), read(delta));
            if !start.is_finite() || !limit.is_finite() || !delta.is_finite() {
                return Err(failure("start, limit and delta must be finite FP32 values"));
            }
            (
                float32_len(start, limit, delta).map_err(range_error)?,
                0,
                [start.to_bits(), 0, delta.to_bits(), 0],
                None,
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
            let sequence = integer_values(start, limit, delta).map_err(range_error)?;
            (
                sequence.len(),
                if wide { 2 } else { 1 },
                [
                    start as u32,
                    (start >> 32) as u32,
                    delta as u32,
                    (delta >> 32) as u32,
                ],
                Some(sequence),
            )
        };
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
        if let Some(sequence) = integer
            && count <= MAX_HOST_RANGE_ELEMENTS
        {
            let width = output.dtype.byte_size();
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(count * width).map_err(|error| {
                EpError::KernelFailed(format!(
                    "ML Drift Range: cannot stage {count} host elements: {error}; shorten the range"
                ))
            })?;
            for value in sequence {
                bytes.extend_from_slice(&value.to_le_bytes()[..width]);
            }
            return write_dense_bytes(output, &bytes);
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
            graph.handle.run(
                &[parameters.as_ptr().cast()],
                &[output.data_ptr_mut::<u8>().cast()],
                &mut error,
            )
        };
        if status != 0 {
            return Err(diagnostic("execute Range", &error));
        }
        Ok(())
    }
}

/// Lower a nonempty, statically sized INT64 range with immutable unit delta.
pub(crate) fn emit_unit_i64_graph(
    builder: &mut crate::drift::builder::Builder,
    start: &crate::drift::builder::Value,
    limit: &crate::drift::builder::Value,
    target: crate::drift::builder::Tensor,
    count: i32,
) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
    use crate::drift::builder::{Scalar, Tensor};

    let [x, y, z] = crate::region::builder::word_grid(2 * count as usize);
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= {x} || gy >= {y}) return;
  int slice = (ucl::GetGlobalId<2>() * {y} + gy) * {x} + gx;
  if (slice >= args.output.Slices()) return;
  int4 first = args.start.Read(0, 0, 0);
  uint lo = ucl::Reinterpret<int, uint>(first.x);
  uint hi = ucl::Reinterpret<int, uint>(first.y);
  int4 packed_range = ucl::Init<int4>(0);
  for (int lane = 0; lane < 2; ++lane) {{
    int index = slice * 2 + lane;
    if (index >= {count}) break;
    uint next_lo = lo + ucl::Convert<uint>(index);
    uint next_hi = hi + (next_lo < lo ? 1u : 0u);
    packed_range[lane * 2] = ucl::Reinterpret<uint, int>(next_lo);
    packed_range[lane * 2 + 1] = ucl::Reinterpret<uint, int>(next_hi);
  }}
  args.output.Write(packed_range, 0, 0, slice);
  if (slice == 0) {{
    int4 end = args.limit.Read(0, 0, 0);
    uint limit_lo = lo + {count}u;
    uint limit_hi = hi + (limit_lo < lo ? 1u : 0u);
    bool overflow = first.y >= 0 && ucl::Reinterpret<uint, int>(limit_hi) < 0;
    bool bad = overflow || end.x != ucl::Reinterpret<uint, int>(limit_lo) ||
        end.y != ucl::Reinterpret<uint, int>(limit_hi);
    args.failed.Write(ucl::Init<float4>(bad ? 1.0f : 0.0f), 0, 0, 0);
  }}
}}
"#
    );
    // SAFETY: every invocation owns a distinct pair of INT64 output
    // lanes. Slice zero also publishes the scalar shape check.
    let result = unsafe {
        builder.shader(
            &source,
            &[(c"start", start), (c"limit", limit)],
            &[
                (c"output", target),
                (c"failed", Tensor::new([1; 4], Scalar::F32)?),
            ],
            Some([x as u32, y as u32, z as u32]),
            None,
        )
    }?;
    Ok((result[0].clone(), result[1].clone()))
}

fn compile(api: &builder::Api, [count, mode]: Geometry) -> Result<crate::drift::HostExecutable> {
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
