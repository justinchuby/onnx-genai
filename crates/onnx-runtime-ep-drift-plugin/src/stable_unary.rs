use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph, diagnostic,
    region::builder,
    word_buffer::{WordInput, with_word_output},
};

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Expm1,
    Log1p,
}

pub(super) fn operation(node: &Node, opset: u64) -> Option<Operation> {
    if !node.is_default_domain()
        || opset < 29
        || !node.attributes.is_empty()
        || !matches!(node.inputs.as_slice(), [Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
    {
        return None;
    }
    match node.op_type.as_str() {
        "Expm1" => Some(Operation::Expm1),
        "Log1p" => Some(Operation::Log1p),
        _ => None,
    }
}

pub(super) fn supports(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    )
}

pub(super) fn prepare(op: Operation, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(StableUnary {
        op,
        backend,
        compiled: Mutex::new(None),
    })
}

struct StableUnary {
    op: Operation,
    backend: Arc<Backend>,
    compiled: Mutex<Option<((i32, DataType), DeviceGraph)>>,
}

impl Kernel for StableUnary {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
                "ML Drift Expm1/Log1p requires matching dense host FP32, FP16 or BF16 tensors"
                    .into(),
            )
        };
        let ([input], [output]) = (inputs, outputs) else {
            return Err(invalid());
        };
        let format = match input.dtype {
            DataType::Float32 => None,
            DataType::Float16 => Some(builder::WordFormat::Float16),
            DataType::BFloat16 => Some(builder::WordFormat::BFloat16),
            _ => return Err(invalid()),
        };
        if input.is_absent()
            || output.is_absent()
            || input.shape != output.shape
            || input.dtype != output.dtype
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(invalid());
        }
        let count = input.validate()?;
        output.validate()?;
        if count == 0 {
            return Ok(());
        }
        let elements = i32::try_from(count)
            .ok()
            .filter(|&count| count <= i32::MAX - 3)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "ML Drift Expm1/Log1p element count exceeds GPU indexing limits".into(),
                )
            })?;
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift Expm1/Log1p graph lock is poisoned; recreate the Session".into(),
            )
        })?;
        let key = (elements, input.dtype);
        let mut error = [0; 1024];
        if compiled.as_ref().is_none_or(|(cached, _)| *cached != key) {
            let handle = builder::flat_float_shader(
                &self.backend.builder_api,
                elements,
                format,
                &self.op.shader(),
            )?;
            *compiled = Some((
                key,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let graph = &compiled.as_ref().ok_or_else(invalid)?.1;
        // SAFETY: validated nonempty dense host buffers span the compiled port.
        let bytes =
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
        let source = WordInput::new(bytes);
        // SAFETY: output is validated and exclusively borrowed until synchronous completion.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), bytes.len(), |destination| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [source.as_ptr().cast()].as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    return Err(diagnostic("execute Expm1/Log1p", &error));
                }
                Ok(())
            })
        }
    }
}

impl Operation {
    fn shader(self) -> String {
        let body = match self {
            Self::Expm1 => {
                r#"
    if (magnitude == 0x7f800000u) {
      if ((bits & 0x80000000u) != 0u) items[lane] = -1.0f;
    } else if (fabs(x) <= 0.5f) {
      items[lane] = x * (1.0f + x * (0.5f + x * (0.166666666667f +
          x * (0.041666666667f + x * (0.008333333333f + x * (0.001388888889f +
          x * (0.000198412698f + x * (0.0000248015873f + x * 0.000002755732f))))))));
    } else {
      items[lane] = exp(x) - 1.0f;
    }
"#
            }
            Self::Log1p => {
                r#"
    if (x < -1.0f) {
      items[lane] = ucl::Reinterpret<uint, float>(0x7fc00000u);
    } else if (x == -1.0f) {
      // Some GPU log intrinsics saturate at the minimum finite input.
      items[lane] = ucl::Reinterpret<uint, float>(0xff800000u);
    } else if (magnitude == 0x7f800000u) {
      continue;
    } else if (fabs(x) <= 0.0625f) {
      items[lane] = x * (1.0f + x * (-0.5f + x * (0.333333333333f +
          x * (-0.25f + x * (0.2f + x * (-0.166666666667f + x * 0.142857142857f))))));
    } else {
      float sum = 1.0f + x;
      items[lane] = log(sum) + (x - (sum - 1.0f)) / sum;
    }
"#
            }
        };
        let head = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;

  float4 items = args.src.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    float x = items[lane];
    uint bits = ucl::Reinterpret<float, uint>(x);
    uint magnitude = bits & 0x7fffffffu;
    // Preserve signed zero, very small inputs, and NaN payloads.
    if (magnitude < 0x33000000u || magnitude > 0x7f800000u) continue;
"#;
        let tail = r#"
  }
  args.output.Write(items, 0, 0, slice);
}
"#;
        [head, body, tail].concat()
    }
}
