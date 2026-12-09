use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{Backend, DeviceGraph, diagnostic, region::builder};

pub(super) type Compile = unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void;

#[derive(Clone, Copy)]
pub(super) enum Kind {
    CDist,
    Inverse,
}

impl Kind {
    pub(super) fn of(node: &Node, opset: u64) -> Option<Self> {
        if node.domain != "com.microsoft" || opset != 1 {
            return None;
        }
        match node.op_type.as_str() {
            "CDist" => Some(Self::CDist),
            "Inverse" => Some(Self::Inverse),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::CDist => "CDist",
            Self::Inverse => "Inverse",
        }
    }

    fn error(self, reason: impl std::fmt::Display) -> EpError {
        EpError::KernelFailed(format!("ML Drift {}: {reason}", self.name()))
    }

    fn metric(self, node: &Node) -> Result<bool> {
        match onnx_runtime_ir::matrix_ops::MatrixOp::from_node(node)
            .map_err(|reason| self.error(reason))?
        {
            onnx_runtime_ir::matrix_ops::MatrixOp::CDist { euclidean } => Ok(euclidean),
            onnx_runtime_ir::matrix_ops::MatrixOp::Inverse => Ok(false),
        }
    }

    pub(super) fn admit(self, node: &Node, shapes: &[Shape], types: &[DataType]) -> Result<()> {
        self.metric(node)?;
        let equal = |a: &onnx_runtime_ir::Dim, b: &onnx_runtime_ir::Dim| match (
            a.as_static(),
            b.as_static(),
        ) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        };
        match (self, shapes, types) {
            (Self::CDist, [a, b], [DataType::Float32, DataType::Float32]) if matches!((a.as_slice(), b.as_slice()), ([_, x], [_, y]) if equal(x, y)) => {
                Ok(())
            }
            (Self::Inverse, [x], [DataType::Float32]) if matches!(x.as_slice(), [.., m, n] if equal(m, n)) => {
                Ok(())
            }
            (Self::CDist, _, _) => {
                Err(self
                    .error("expected FP32 matrices [M,N] and [K,N] with matching feature width"))
            }
            (Self::Inverse, _, _) => {
                Err(self.error("expected FP32 input [...,N,N] with square trailing dimensions"))
            }
        }
    }

    pub(super) fn prepare(self, node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(MatrixKernel {
            kind: self,
            euclidean: self.metric(node)?,
            backend,
            compiled: Mutex::new(None),
        }))
    }
}

struct MatrixKernel {
    kind: Kind,
    euclidean: bool,
    backend: Arc<Backend>,
    compiled: Mutex<Option<([i32; 4], DeviceGraph)>>,
}

fn product(shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        Some(0)
    } else {
        shape
            .iter()
            .try_fold(1usize, |size, &dim| size.checked_mul(dim))
    }
}

impl Kernel for MatrixKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let fail = |reason| self.kind.error(reason);
        let [output] = outputs else {
            return Err(fail("expected a single output"));
        };
        for input in inputs {
            if input.is_absent()
                || input.dtype != DataType::Float32
                || !input.device.is_host_accessible()
                || !input.is_contiguous()
            {
                return Err(fail("expected dense host-visible FP32 inputs"));
            }
            input.validate()?;
        }
        if output.is_absent()
            || output.dtype != DataType::Float32
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
        {
            return Err(fail("expected a dense host-visible FP32 output"));
        }
        output.validate()?;
        let [first, second, width] = match (self.kind, inputs) {
            (Kind::CDist, [a, b]) => match (a.shape, b.shape) {
                ([m, n], [k, other]) if n == other && output.shape == [*m, *k] => [*m, *k, *n],
                _ => {
                    return Err(fail(
                        "A and B feature dimensions must match and output must have shape [M,K]",
                    ));
                }
            },
            (Kind::Inverse, [x]) => match x.shape {
                [prefix @ .., m, n] if m == n && output.shape == x.shape => [
                    product(prefix).ok_or_else(|| fail("batch count overflows"))?,
                    *n,
                    0,
                ],
                _ => {
                    return Err(fail(
                        "input must be square [...,N,N] and output must have the same shape",
                    ));
                }
            },
            _ => return Err(fail("wrong input count")),
        };
        if output.byte_size() == 0 {
            return Ok(());
        }
        let addressable =
            |shape: &[usize]| product(shape).is_some_and(|n| n <= (i32::MAX - 3) as usize);
        let fits = match self.kind {
            Kind::CDist => {
                addressable(&[first, width])
                    && addressable(&[second, width])
                    && addressable(&[first, second])
            }
            Kind::Inverse => addressable(&[first, second, second, 2]) && addressable(&[first, 4]),
        };
        if !fits {
            return Err(fail(
                "matrix geometry exceeds GPU addressing limits; reduce matrix size or batch",
            ));
        }
        if matches!(self.kind, Kind::CDist) && width == 0 {
            // SAFETY: output validation established a writable dense span.
            unsafe { std::ptr::write_bytes(output.data_ptr_mut::<u8>(), 0, output.byte_size()) };
            return Ok(());
        }
        let key = [
            first as i32,
            second as i32,
            width as i32,
            i32::from(self.euclidean),
        ];
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| fail("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if cached == &key => graph,
            _ => {
                let handle = match self.kind {
                    Kind::CDist => builder::pairwise_distance(
                        &self.backend.builder_api,
                        key[0],
                        key[1],
                        key[2],
                        &distance_shader(key[1], key[2], self.euclidean),
                    )?,
                    Kind::Inverse => {
                        // SAFETY: the checked geometry and writable diagnostic buffer match the ABI.
                        let handle = unsafe {
                            (self.backend.compile_inverse)(
                                key.as_ptr(),
                                error.as_mut_ptr(),
                                error.len(),
                            )
                        };
                        NonNull::new(handle).ok_or_else(|| diagnostic(self.kind.name(), &error))?
                    }
                };
                &compiled
                    .insert((
                        key,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let mut sources = [std::ptr::null(); 2];
        for (source, input) in sources.iter_mut().zip(inputs) {
            let ptr = input.data_ptr::<f32>();
            if !ptr.is_aligned() {
                return Err(fail("FP32 input storage is not aligned"));
            }
            *source = ptr.cast();
        }
        let mut batch_status = Vec::<i32>::new();
        if matches!(self.kind, Kind::Inverse) {
            batch_status.try_reserve_exact(first).map_err(|e| {
                self.kind
                    .error(format_args!("cannot allocate inverse status: {e}"))
            })?;
            batch_status.resize(first, 0);
        }
        let destination = output.data_ptr_mut::<f32>();
        if !destination.is_aligned() {
            return Err(fail("FP32 output storage is not aligned"));
        }
        // SAFETY: all pointers span the corresponding ports and the device call is synchronous.
        let result = unsafe {
            (self.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                [destination.cast(), batch_status.as_mut_ptr().cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if result != 0 {
            return Err(diagnostic(self.kind.name(), &error));
        }
        if let Some((matrix, reason)) = batch_status
            .into_iter()
            .enumerate()
            .find(|&(_, status)| status != 0)
        {
            let reason = match reason {
                1 => "singular matrix",
                2 => "nonfinite input is unsupported",
                _ => "elimination exceeded finite FP32 range",
            };
            return Err(self
                .kind
                .error(format_args!("batch matrix {matrix}: {reason}")));
        }
        Ok(())
    }
}

fn distance_shader(columns: i32, features: i32, euclidean: bool) -> String {
    let head = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;

  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int pair = slice * 4 + lane;
    if (pair >= args.output.Channels()) continue;
    int ai = pair / DISTANCE_COLUMNS * DISTANCE_FEATURES;
    int bi = pair % DISTANCE_COLUMNS * DISTANCE_FEATURES;
    uint sum = 0u;
    for (int n = 0; n < DISTANCE_FEATURES; ++n) {
      int x = ai + n;
      int y = bi + n;
      float delta = args.a.Read(0, 0, x / 4)[x % 4] - args.b.Read(0, 0, y / 4)[y % 4];
      uint magnitude = ucl::Reinterpret<float, uint>(delta) & 0x7fffffffu;
      uint term = 0u;
      if (magnitude >= 0x20000000u) {
        term = ucl::Reinterpret<float, uint>(delta * delta);
      } else if (magnitude >= 0x1a000000u) {
        // |delta| in [2^-75, 2^-63): round its exact 48-bit significand
        // square directly in subnormal units (2^-149), independent of FTZ.
        uint sig = (magnitude & 0x007fffffu) | 0x00800000u;
        uint low = sig & 4095u;
        uint high = sig >> 12u;
        uint low_product = low * low;
        uint middle = 2u * low * high + (low_product >> 12u);
        uint lower = ((middle & 4095u) << 12u) | (low_product & 4095u);
        uint upper = high * high + (middle >> 12u);
        uint shift = 23u - 2u * ((magnitude >> 23u) - 52u);
        term = upper >> shift;
        uint halfway = 1u << (shift - 1u);
        uint trailing = upper & ((1u << shift) - 1u);
        if (trailing > halfway ||
            (trailing == halfway && (lower != 0u || (term & 1u) != 0u))) {
          term += 1u;
        }
      }
      if (sum == 0u) {
        sum = term;
      } else if (term != 0u) {
        if (sum >= 0x00800000u && term >= 0x00800000u) {
          sum = ucl::Reinterpret<float, uint>(
              ucl::Reinterpret<uint, float>(sum) + ucl::Reinterpret<uint, float>(term));
        } else if (sum >= 0x0d000000u || term >= 0x0d000000u) {
          // At this exponent a subnormal cannot change the rounded larger addend.
          sum = max(sum, term);
        } else {
          // Scale by 2^24 before adding so neither operand is flushed. A
          // subnormal sum is still an exact integer number of 2^-149 units.
          float unit = ucl::Reinterpret<uint, float>(0x01000000u);
          float a = ucl::Convert<float>(sum) * unit;
          float b = ucl::Convert<float>(term) * unit;
          if (sum >= 0x00800000u) a = ucl::Reinterpret<uint, float>(sum + 0x0c000000u);
          if (term >= 0x00800000u) b = ucl::Reinterpret<uint, float>(term + 0x0c000000u);
          float lifted = a + b;
          uint lifted_bits = ucl::Reinterpret<float, uint>(lifted);
          if (lifted_bits >= 0x0c800000u) {
            sum = lifted_bits - 0x0c000000u;
          } else {
            sum = ucl::Convert<uint>(lifted * ucl::Reinterpret<uint, float>(0x7e000000u));
          }
        }
      }
    }
"#;
    let write = if euclidean {
        r#"
    if (sum > 0u && sum < 0x00800000u) {
      float lifted = ucl::Convert<float>(sum) * ucl::Reinterpret<uint, float>(0x01000000u);
      result[lane] = sqrt(lifted) * 0.000244140625f;
    } else {
      result[lane] = sqrt(ucl::Reinterpret<uint, float>(sum));
    }
"#
    } else {
        "result[lane] = ucl::Reinterpret<uint, float>(sum);"
    };
    let tail = r#"
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
    [head, write, tail]
        .concat()
        .replace("DISTANCE_COLUMNS", &columns.to_string())
        .replace("DISTANCE_FEATURES", &features.to_string())
}
