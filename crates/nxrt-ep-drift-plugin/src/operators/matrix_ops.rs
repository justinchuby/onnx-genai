use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::linalg_ops::{self, LinalgOp};
use nxrt_ir::matrix_ops::MatrixOp;
use nxrt_ir::{DataType, Node, Shape};

use super::{Backend, DeviceGraph, diagnostic, packed_codecs::flat_program, region::builder};

#[derive(Clone, Copy)]
pub(super) struct Spec {
    operation: MatrixOp,
    name: &'static str,
}

fn error(name: &str, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {name}: {reason}"))
}

// Bound the host work of certifying one invocation, including all batch matrices.
const MAX_INVERSE_CERTIFICATE_TERMS: usize = 1 << 24;

impl Spec {
    pub(super) fn resolve(node: &Node, opset: u64) -> Result<Option<Self>> {
        let (operation, name) = match (node.domain(), node.op_type.as_str(), opset) {
            ("com.microsoft", "CDist" | "Inverse", 1) => {
                let operation =
                    MatrixOp::from_node(node).map_err(|why| error(&node.op_type, why))?;
                (operation, operation.name())
            }
            (linalg_ops::TORCH_ATEN_DOMAIN, "linalg_inv", linalg_ops::OPSET) => {
                const NAME: &str = "pkg.torch.aten::linalg_inv";
                let op = LinalgOp::from_node(node).map_err(|why| error(NAME, why))?;
                if op != (LinalgOp::Inv { complex: false }) {
                    return Err(error(
                        NAME,
                        "packed complex inputs are unsupported; select an EP that supports complex inverse",
                    ));
                }
                (MatrixOp::Inverse, NAME)
            }
            _ => return Ok(None),
        };
        Ok(Some(Self { operation, name }))
    }

    fn error(self, reason: impl std::fmt::Display) -> EpError {
        error(self.name, reason)
    }

    pub(super) fn admit(self, shapes: &[Shape], types: &[DataType]) -> Result<()> {
        let equal = |a: &nxrt_ir::Dim, b: &nxrt_ir::Dim| match (a.as_static(), b.as_static()) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        };
        match (self.operation, shapes, types) {
            (MatrixOp::CDist { .. }, [a, b], [DataType::Float32, DataType::Float32]) if matches!((a.as_slice(), b.as_slice()), ([_, x], [_, y]) if equal(x, y)) => {
                Ok(())
            }
            (MatrixOp::CDist { .. }, _, _) => {
                Err(self
                    .error("expected FP32 matrices [M,N] and [K,N] with matching feature width"))
            }
            (MatrixOp::Inverse, _, _) => {
                if let ([x], [DataType::Float32]) = (shapes, types)
                    && let [prefix @ .., m, n] = x.as_slice()
                    && equal(m, n)
                {
                    // A nonempty batch needs at least one entry on each
                    // unknown axis. Either square dimension can fix N.
                    let order = m.as_static().or_else(|| n.as_static()).unwrap_or(1);
                    return self
                        .check_certificate_work(prefix, order, |dim| dim.as_static().unwrap_or(1));
                }
                Err(self.error(format_args!(
                    "expected FP32 input [...,N,N] with square trailing dimensions, got {types:?} and {shapes:?}"
                )))
            }
        }
    }

    fn check_certificate_work<D: std::fmt::Debug>(
        self,
        batch_shape: &[D],
        order: usize,
        extent: impl Fn(&D) -> usize,
    ) -> Result<()> {
        if order == 0 || batch_shape.iter().any(|dim| extent(dim) == 0) {
            return Ok(());
        }
        let terms = order.checked_pow(3).and_then(|cube| {
            batch_shape
                .iter()
                .try_fold(cube, |terms, dim| terms.checked_mul(extent(dim)))
        });
        if terms.is_some_and(|terms| terms <= MAX_INVERSE_CERTIFICATE_TERMS) {
            return Ok(());
        }
        Err(self.error(format_args!(
            "cannot certify batch shape {batch_shape:?} and matrix order {order}: \
             exceeds {MAX_INVERSE_CERTIFICATE_TERMS} host residual products per invocation; \
             split the batch or select a different EP for larger matrices"
        )))
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(MatrixKernel {
            spec: self,
            backend,
            compiled: Mutex::new(None),
        })
    }
}

struct MatrixKernel {
    spec: Spec,
    backend: Arc<Backend>,
    compiled: Mutex<Option<([i32; 3], DeviceGraph)>>,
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

fn widen_f32(value: f32) -> f64 {
    let bits = value.to_bits();
    if bits & 0x7f80_0000 != 0 {
        return f64::from(value);
    }
    // Decode subnormals explicitly: a host configured to flush FP32 inputs
    // must not change the matrix being certified.
    let magnitude = f64::from(bits & 0x007f_ffff) * f64::from_bits((1023 - 149) << 52);
    if bits >> 31 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn certify_inverse(a: &[f32], b: &[f32], order: usize) -> std::result::Result<(), (usize, f64)> {
    // FP32 products are exact in FP64. For a residual entry, begin with -I
    // and add `order` products. With u=EPSILON and t=order*u, both the dot
    // error and the error in its sum of absolute terms are bounded by
    // gamma=t/(1-t) times the exact absolute sum. Expressed using the
    // computed absolute sum the bound is t/(1-2t) <= 2t (t <= 1/4 here).
    // Nonzero partial sums are multiples of 2^-298, far from FP64 underflow.
    let error_scale = 2.0 * f64::EPSILON * order as f64;
    for (row, left) in a.chunks_exact(order).enumerate() {
        let mut upper = 0.0;
        for col in 0..order {
            let mut residual = if row == col { -1.0_f64 } else { 0.0 };
            let mut abs_sum = residual.abs();
            for (&x, &y) in left.iter().zip(b[col..].iter().step_by(order)) {
                let term = widen_f32(x) * widen_f32(y);
                residual += term;
                abs_sum += term.abs();
            }
            let error = (error_scale * abs_sum).next_up();
            let entry = (residual.abs() + error).next_up();
            upper = (upper + entry).next_up();
        }
        // A right inverse exists when ||AB - I||_inf < 1 (Neumann series).
        if !upper.is_finite() || upper >= 1.0 {
            return Err((row, upper));
        }
    }
    Ok(())
}

impl Kernel for MatrixKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let operation = self.spec.operation;
        let fail = |reason| self.spec.error(reason);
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
        let output_elements = output.validate()?;
        let [first, second, width] = match (operation, inputs) {
            (MatrixOp::CDist { .. }, [a, b]) => match (a.shape, b.shape) {
                ([m, n], [k, other]) if n == other && output.shape == [*m, *k] => [*m, *k, *n],
                _ => {
                    return Err(fail(
                        "A and B feature dimensions must match and output must have shape [M,K]",
                    ));
                }
            },
            (MatrixOp::Inverse, [x]) => match x.shape {
                [prefix @ .., m, n] if m == n && output.shape == x.shape => {
                    self.spec.check_certificate_work(prefix, *n, |dim| *dim)?;
                    if output_elements == 0 {
                        return Ok(());
                    }
                    [
                        product(prefix).ok_or_else(|| fail("batch count overflows"))?,
                        *n,
                        0,
                    ]
                }
                _ => {
                    return Err(fail(
                        "input must be square [...,N,N] and output must have the same shape",
                    ));
                }
            },
            _ => return Err(fail("wrong input count")),
        };
        if output_elements == 0 {
            return Ok(());
        }
        let addressable =
            |shape: &[usize]| product(shape).is_some_and(|n| n <= (i32::MAX - 3) as usize);
        let fits = match operation {
            MatrixOp::CDist { .. } => {
                addressable(&[first, width])
                    && addressable(&[second, width])
                    && addressable(&[first, second])
            }
            MatrixOp::Inverse => {
                addressable(&[first, second, second, 4]) && addressable(&[first, 4])
            }
        };
        if !fits {
            return Err(fail(
                "matrix geometry exceeds GPU addressing limits; reduce matrix size or batch",
            ));
        }
        if matches!(operation, MatrixOp::CDist { .. }) && width == 0 {
            // SAFETY: output validation established a writable dense span.
            unsafe { std::ptr::write_bytes(output.data_ptr_mut::<u8>(), 0, output.byte_size()) };
            return Ok(());
        }
        let key = [first as i32, second as i32, width as i32];
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| fail("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if cached == &key => graph,
            _ => {
                let handle = match operation {
                    MatrixOp::CDist { euclidean } => builder::pairwise_distance(
                        &self.backend.builder_api,
                        key[0],
                        key[1],
                        key[2],
                        &distance_shader(key[1], key[2], euclidean),
                    )?,
                    MatrixOp::Inverse => {
                        compile_inverse(&self.backend.builder_api, key[0], key[1])?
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
        let mut inverse_stage = if matches!(operation, MatrixOp::Inverse) {
            let mut status = Vec::<i32>::new();
            status.try_reserve_exact(first).map_err(|e| {
                self.spec
                    .error(format_args!("cannot allocate inverse status: {e}"))
            })?;
            status.resize(first, 0);
            let mut values = Vec::<f32>::new();
            values.try_reserve_exact(output_elements).map_err(|e| {
                self.spec.error(format_args!(
                    "cannot stage {output_elements} inverse elements: {e}"
                ))
            })?;
            values.resize(output_elements, f32::NAN);
            Some((values, status))
        } else {
            None
        };
        let destination = output.data_ptr_mut::<f32>();
        if !destination.is_aligned() {
            return Err(fail("FP32 output storage is not aligned"));
        }
        let direct = [destination.cast()];
        let staged;
        let (sources, destinations) = match &mut inverse_stage {
            None => (&sources[..], &direct[..]),
            Some((values, status)) => {
                staged = [values.as_mut_ptr().cast(), status.as_mut_ptr().cast()];
                (&sources[..1], &staged[..])
            }
        };
        // SAFETY: all pointers span the corresponding ports and the device call is synchronous.
        let result = unsafe { graph.handle.run(sources, destinations, &mut error) };
        if result != 0 {
            return Err(diagnostic(self.spec.name, &error));
        }
        drop(compiled);
        if let Some((values, status)) = inverse_stage {
            // SAFETY: Inverse checked a dense, aligned, host-accessible FP32
            // input of the same shape as the output. The GPU call has completed.
            let input =
                unsafe { std::slice::from_raw_parts(sources[0].cast::<f32>(), output_elements) };
            let matrix_elements = second * second;
            for (matrix, (status, (a, b))) in status
                .into_iter()
                .zip(
                    input
                        .chunks_exact(matrix_elements)
                        .zip(values.chunks_exact(matrix_elements)),
                )
                .enumerate()
            {
                let reason = match status {
                    0 if b.iter().all(|value| value.is_finite()) => {
                        if let Err((row, upper)) = certify_inverse(a, b, second) {
                            return Err(self.spec.error(format_args!(
                                "batch matrix {matrix}: GPU inverse could not be certified \
                                 (residual upper bound for row {row}: {upper:.3e}, need < 1); \
                                 verify the input or try an FP64-capable EP"
                            )));
                        }
                        continue;
                    }
                    0 => {
                        "GPU solve did not produce a finite FP32 candidate; try an FP64-capable EP"
                    }
                    1 => {
                        "zero pivot in GPU elimination; the matrix may be singular, or may need an FP64-capable EP"
                    }
                    2 => "nonfinite input is unsupported",
                    _ => "elimination exceeded the GPU intermediate exponent range",
                };
                return Err(self
                    .spec
                    .error(format_args!("batch matrix {matrix}: {reason}")));
            }
            // SAFETY: the aligned contiguous output was validated for values.len()
            // elements, and staging is independent of the caller's storage.
            unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), destination, values.len()) };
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

// A cell stores sign and a 31-bit unsigned significand (seven guard bits
// beyond FP32) in one word and an extended exponent in the other. The
// significand's leading bit is bit 30. Zero is 0; 1 marks an invalid cell.
// Integer arithmetic avoids GPU floating-point contraction and flush-to-zero.
const WIDE_INVALID: i32 = 1;

const ROUND_INVERSE_ENTRY: &str = r#"
    if (remainder > halfway || (remainder == halfway && (significand & 1u) != 0u)) {
      significand += 1u;
    }
    if (significand == 0x80000000u) {
      significand >>= 1u;
      power += 1;
    }
    int limit = 1 << 28;
    if (power < -limit || power > limit) {
      WIDE_RESULT = ucl::Init<int2>(WIDE_INVALID, 0);
    } else {
      WIDE_RESULT = ucl::Init<int2>(ucl::Reinterpret<uint, int>(sign | significand), power);
    }
"#;

fn read_inverse_entry(port: &str, index: &str, name: &str) -> String {
    format!(
        "int4 {name}_words = args.{port}.Read(0, 0, ({index}) / 2);\n\
         int {name}_lane = 2 * (({index}) % 2);\n\
         int2 {name} = ucl::Init<int2>({name}_words[{name}_lane], {name}_words[{name}_lane + 1]);\n"
    )
}

const AUGMENT: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 2; ++lane) {
    int i = slice * 2 + lane;
    if (i >= args.output.Channels() / 2) continue;
    int width = 2 * args.order;
    int col = i % width;
    int row = i / width;
    uint bits = 0u;
    if (col < args.order) {
      int at = row * args.order + col;
      bits = ucl::Reinterpret<int, uint>(args.matrix.Read(0, 0, at / 4)[at % 4]);
    } else if (col - args.order == row % args.order) {
      bits = 0x3f800000u;
    }
    int2 entry = ucl::Init<int2>(0);
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) {
      entry.x = WIDE_INVALID;
    } else if (magnitude != 0u) {
      int power = ucl::Convert<int>(magnitude >> 23u) - 127;
      if (magnitude < 0x00800000u) {
        power = -126;
        while (magnitude < 0x00800000u) {
          magnitude <<= 1u;
          power -= 1;
        }
      }
      uint significand = 0x40000000u | ((magnitude & 0x007fffffu) << 7u);
      entry = ucl::Init<int2>(ucl::Reinterpret<uint, int>((bits & 0x80000000u) | significand), power);
    }
    result[2 * lane] = entry.x;
    result[2 * lane + 1] = entry.y;
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const FIRST_PIVOT: &str = r#"
  int4 pivot = ucl::Init<int4>(0);
  int count = args.order * args.order;
  int base = slice * count;
  for (int i = 0; i < count; ++i) {
    int at = base + i;
    int value = args.matrix.Read(0, 0, at / 4)[at % 4];
    if ((ucl::Reinterpret<int, uint>(value) & 0x7fffffffu) >= 0x7f800000u) {
      pivot.z = 2;
      break;
    }
  }
"#;

const SELECT_PIVOT: &str = r#"
  if (pivot.z == 0) {
    int width = 2 * args.order;
    int base = slice * args.order * width;
    uint largest = 0u;
    for (int row = args.step; row < args.order; ++row) {
      int at = base + row * width + args.step;
      READ_PIVOT
      uint magnitude = ucl::Reinterpret<int, uint>(entry.x) & 0x7fffffffu;
      if (entry.x == WIDE_INVALID) {
        pivot.z = 3;
        break;
      }
      if (magnitude != 0u && (largest == 0u || entry.y > pivot.w ||
          (entry.y == pivot.w && magnitude > largest))) {
        largest = magnitude;
        pivot.x = row;
        pivot.y = entry.x;
        pivot.w = entry.y;
      }
    }
    if (pivot.z == 0 && largest == 0u) pivot.z = 1;
  }
  args.output.Write(pivot, 0, 0, slice);
}
"#;

const NORMALIZE_PIVOT: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 2; ++lane) {
    int i = slice * 2 + lane;
    if (i >= args.output.Channels() / 2) continue;
    int width = 2 * args.order;
    int batch = i / width;
    int col = i % width;
    int4 pivot = args.pivots.Read(0, 0, batch);
    if (pivot.z != 0) continue;
    if (col == args.step) {
      result[2 * lane] = 0x40000000;
      continue;
    }
    int at = (batch * args.order + pivot.x) * width + col;
    READ_TOP
    int2 value = top;
    if (top.x != 0 && top.x != WIDE_INVALID) {
      uint numerator = ucl::Reinterpret<int, uint>(top.x);
      uint denominator = ucl::Reinterpret<int, uint>(pivot.y);
      uint sign = (numerator ^ denominator) & 0x80000000u;
      numerator &= 0x7fffffffu;
      denominator &= 0x7fffffffu;
      int power = top.y - pivot.w;
      if (numerator < denominator) {
        numerator <<= 1u;
        power -= 1;
      }
      // Restoring division: one leading bit, 30 fractional bits, then round
      // from the exact remainder. The remainder is below the 31-bit divisor.
      uint significand = 1u;
      uint remainder = numerator - denominator;
      for (int bit = 0; bit < 30; ++bit) {
        remainder <<= 1u;
        significand <<= 1u;
        if (remainder >= denominator) {
          remainder -= denominator;
          significand |= 1u;
        }
      }
      remainder <<= 1u;
      uint halfway = denominator;
      ROUND_VALUE
    }
    result[2 * lane] = value.x;
    result[2 * lane + 1] = value.y;
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const PIVOT_PRODUCT: &str = r#"
  {
    uint a = ucl::Reinterpret<int, uint>(factor.x);
    uint b = ucl::Reinterpret<int, uint>(top.x);
    // Include the subtraction's sign here. Multiply the magnitudes exactly
    // in two words using 16-bit limbs.
    uint sign = ((a ^ b) & 0x80000000u) ^ 0x80000000u;
    a &= 0x7fffffffu;
    b &= 0x7fffffffu;
    uint low = (a & 0xffffu) * (b & 0xffffu);
    uint mid = (a >> 16u) * (b & 0xffffu) + (low >> 16u);
    uint cross = (a & 0xffffu) * (b >> 16u) + (mid & 0xffffu);
    uint high = (a >> 16u) * (b >> 16u) + (mid >> 16u) + (cross >> 16u);
    low = (cross << 16u) | (low & 0xffffu);
    uint shift = (high & 0x20000000u) == 0u ? 30u : 31u;
    int power = factor.y + top.y + ucl::Convert<int>(shift) - 30;
    uint significand = (high << (32u - shift)) | (low >> shift);
    uint remainder = low & ((1u << shift) - 1u);
    uint halfway = 1u << (shift - 1u);
    ROUND_TERM
  }
"#;

const ADD_UPDATE: &str = r#"
  {
    uint a = ucl::Reinterpret<int, uint>(value.x);
    uint b = ucl::Reinterpret<int, uint>(term.x);
    uint large = a & 0x7fffffffu;
    uint small = b & 0x7fffffffu;
    uint sign = a & 0x80000000u;
    int power = value.y;
    int delta = value.y - term.y;
    if (delta < 0 || (delta == 0 && large < small)) {
      large = b & 0x7fffffffu;
      small = a & 0x7fffffffu;
      sign = b & 0x80000000u;
      power = term.y;
      delta = -delta;
    }
    // Beyond 32 exponent steps the smaller term is strictly below half an
    // ulp, including on the lower side of a power-of-two boundary.
    if (delta > 32) {
      value = ucl::Init<int2>(ucl::Reinterpret<uint, int>(sign | large), power);
    } else {
      uint small_high = small;
      uint small_low = 0u;
      if (delta == 32) {
        small_high = 0u;
        small_low = small;
      } else if (delta != 0) {
        uint shift = ucl::Convert<uint>(delta);
        small_high = small >> shift;
        small_low = small << (32u - shift);
      }
      uint significand;
      uint remainder;
      if (((a ^ b) & 0x80000000u) == 0u) {
        significand = large + small_high;
        remainder = small_low;
        if (significand >= 0x80000000u) {
          remainder = (significand << 31u) | (remainder >> 1u) | (remainder & 1u);
          significand >>= 1u;
          power += 1;
        }
      } else {
        significand = large - small_high - (small_low == 0u ? 0u : 1u);
        remainder = 0u - small_low;
      }
      if ((significand | remainder) == 0u) {
        value = ucl::Init<int2>(0);
      } else {
        while (significand < 0x40000000u) {
          significand = (significand << 1u) | (remainder >> 31u);
          remainder <<= 1u;
          power -= 1;
        }
        uint halfway = 0x80000000u;
        ROUND_VALUE
      }
    }
  }
"#;

const ELIMINATE: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 2; ++lane) {
    int i = slice * 2 + lane;
    if (i >= args.output.Channels() / 2) continue;
    int width = 2 * args.order;
    int row = (i / width) % args.order;
    int column = i % width;
    int batch = i / (width * args.order);
    int4 pivot = args.pivots.Read(0, 0, batch);
    if (pivot.z != 0) continue;
    int top_at = batch * width + column;
    READ_TOP
    int2 value = top;
    if (row != args.step) {
      if (column == args.step) continue;
      if (row == pivot.x) row = args.step;
      int start = (batch * args.order + row) * width;
      int at = start + column;
      READ_VALUE
      value = current;
      at = start + args.step;
      READ_FACTOR
      if (factor.x != 0 && top.x != 0) {
        if (value.x == WIDE_INVALID || factor.x == WIDE_INVALID || top.x == WIDE_INVALID) {
          value = ucl::Init<int2>(WIDE_INVALID, 0);
        } else {
          int2 term;
          PIVOT_PRODUCT
          if (term.x == WIDE_INVALID || value.x == 0) {
            value = term;
          } else {
            ADD_UPDATE
          }
        }
      }
    }
    result[2 * lane] = value.x;
    result[2 * lane + 1] = value.y;
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const EXTRACT: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.output.Channels()) continue;
    int at = (i / args.order) * (2 * args.order) + args.order + i % args.order;
    READ_RESULT
    if (entry.x == 0) continue;
    uint bits = ucl::Reinterpret<int, uint>(entry.x);
    uint sign = bits & 0x80000000u;
    uint encoded = sign;
    if (entry.x == WIDE_INVALID || entry.y > 127) {
      encoded |= 0x7f800000u;
    } else if (entry.y >= -150) {
      // Round once to IEEE FP32, including subnormal results. For a normal
      // result, adding the rounded significand includes the hidden bit and
      // carries into the exponent (or infinity) when rounding overflows.
      uint shift = ucl::Convert<uint>(7 + max(0, -126 - entry.y));
      uint significand = bits & 0x7fffffffu;
      uint rounded = significand >> shift;
      uint halfway = 1u << (shift - 1u);
      uint remainder = significand & ((1u << shift) - 1u);
      if (remainder > halfway || (remainder == halfway && (rounded & 1u) != 0u)) rounded += 1u;
      uint exponent = entry.y >= -126 ? ucl::Convert<uint>(entry.y + 126) << 23u : 0u;
      encoded |= exponent + rounded;
    }
    result[lane] = ucl::Reinterpret<uint, int>(encoded);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const GATHER_STATUS: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i < args.output.Channels()) result[lane] = args.pivots.Read(0, 0, i).z;
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

fn compile_inverse(
    api: &builder::Api,
    batch: i32,
    order: i32,
) -> Result<crate::drift::HostExecutable> {
    let mut builder = builder::Builder::new(api)?;
    let elements = batch * order * order;
    let matrix = [1, 1, 1, elements];
    let tableau_words = 4 * elements;
    let tableau_shape = [1, 1, 1, tableau_words];
    let normalized_words = 4 * batch * order;
    let normalized_shape = [1, 1, 1, normalized_words];
    let pivot_shape = [1, 1, 1, 4 * batch];
    let status_shape = [1, 1, 1, batch];
    let matrix_grid = builder::word_grid(elements as usize);
    let tableau_grid = builder::word_grid(tableau_words as usize);
    let normalized_grid = builder::word_grid(normalized_words as usize);
    let pivot_grid = builder::word_grid((4 * batch) as usize);
    let status_grid = builder::word_grid(batch as usize);
    let program = |grid, parts: &[&str], step: i32| {
        flat_program(grid, parts)
            .replace("args.order", &order.to_string())
            .replace("args.step", &step.to_string())
            .replace("WIDE_INVALID", &WIDE_INVALID.to_string())
    };
    let select_pivot =
        SELECT_PIVOT.replace("READ_PIVOT", &read_inverse_entry("tableau", "at", "entry"));
    let round_value = ROUND_INVERSE_ENTRY.replace("WIDE_RESULT", "value");
    let normalize = NORMALIZE_PIVOT
        .replace("READ_TOP", &read_inverse_entry("tableau", "at", "top"))
        .replace("ROUND_VALUE", &round_value);
    let eliminate = ELIMINATE
        .replace(
            "READ_TOP",
            &read_inverse_entry("normalized", "top_at", "top"),
        )
        .replace(
            "READ_VALUE",
            &read_inverse_entry("tableau", "at", "current"),
        )
        .replace(
            "READ_FACTOR",
            &read_inverse_entry("tableau", "at", "factor"),
        )
        .replace(
            "PIVOT_PRODUCT",
            &PIVOT_PRODUCT.replace(
                "ROUND_TERM",
                &ROUND_INVERSE_ENTRY.replace("WIDE_RESULT", "term"),
            ),
        )
        .replace(
            "ADD_UPDATE",
            &ADD_UPDATE.replace("ROUND_VALUE", &round_value),
        );
    let extract = EXTRACT.replace("READ_RESULT", &read_inverse_entry("tableau", "at", "entry"));
    let input = builder.word_input(matrix)?;
    let mut tableau = builder.named_word_shader(
        [(c"matrix", input)],
        tableau_shape,
        Some(tableau_grid),
        &program(tableau_grid, &[AUGMENT], 0),
    )?;
    let mut previous = None;
    for step in 0..order {
        let (port, value, initial) = match previous {
            Some(value) => (
                c"previous",
                value,
                "int4 pivot = args.previous.Read(0, 0, slice);\n",
            ),
            None => (c"matrix", input, FIRST_PIVOT),
        };
        let pivot = builder.named_word_shader(
            [(c"tableau", tableau), (port, value)],
            pivot_shape,
            Some(pivot_grid),
            &program(pivot_grid, &[initial, &select_pivot], step),
        )?;
        let normalized = builder.named_word_shader(
            [(c"tableau", tableau), (c"pivots", pivot)],
            normalized_shape,
            Some(normalized_grid),
            &program(normalized_grid, &[&normalize], step),
        )?;
        tableau = builder.named_word_shader(
            [
                (c"tableau", tableau),
                (c"pivots", pivot),
                (c"normalized", normalized),
            ],
            tableau_shape,
            Some(tableau_grid),
            &program(tableau_grid, &[&eliminate], step),
        )?;
        previous = Some(pivot);
    }
    let previous = previous.ok_or_else(|| error("Inverse", "matrix order must be positive"))?;
    let output = builder.named_word_shader(
        [(c"tableau", tableau)],
        matrix,
        Some(matrix_grid),
        &program(matrix_grid, &[&extract], 0),
    )?;
    let status = builder.named_word_shader(
        [(c"pivots", previous)],
        status_shape,
        Some(status_grid),
        &program(status_grid, &[GATHER_STATUS], 0),
    )?;
    builder.finish(&[output, status])
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{Attribute, DeviceId, Dim, NodeId, SymbolId, ValueId, static_shape};

    #[test]
    fn aten_inverse_claims_only_implemented_real_fp32_contract() {
        let mut node = Node::new(
            NodeId(0),
            "linalg_inv",
            vec![Some(ValueId(0))],
            vec![ValueId(1)],
        );
        node.set_domain(linalg_ops::TORCH_ATEN_DOMAIN);
        assert!(
            Spec::resolve(&node, linalg_ops::OPSET + 1)
                .unwrap()
                .is_none()
        );
        node.attributes.insert("complex".into(), Attribute::Int(0));
        let spec = Spec::resolve(&node, linalg_ops::OPSET).unwrap().unwrap();
        let shape = [static_shape([2, 2, 2])];
        spec.admit(&shape, &[DataType::Float32]).unwrap();
        let error = spec.admit(&shape, &[DataType::Float64]).unwrap_err();
        assert!(error.to_string().contains("expected FP32"));
        node.attributes.insert("complex".into(), Attribute::Int(1));
        let result = Spec::resolve(&node, linalg_ops::OPSET);
        assert!(
            matches!(result, Err(error) if error.to_string().contains("packed complex inputs"))
        );
    }

    #[test]
    fn inverse_certificate_bounds_roundoff_instead_of_trusting_the_computed_residual() {
        let a = [1., 1., 0., 1.];
        let inverse = [1., -1., 0., 1.];
        assert_eq!(certify_inverse(&a, &inverse, 2), Ok(()));

        // The first dot product has exact residual 1. Sequential FP64 loses
        // that unit when the middle product is added, then reports zero.
        let large = 2.0_f32.powi(100);
        let a = [2., large, -large, 0., 1., 0., 0., 0., 1.];
        let candidate = [1., 0., 0., 1., 1., 0., 1., 0., 1.];
        assert!(matches!(certify_inverse(&a, &candidate, 3), Err((0, bound)) if bound >= 1.0));
    }

    #[test]
    fn inverse_certificate_admits_only_possible_batch_geometry() {
        let spec = Spec {
            operation: MatrixOp::Inverse,
            name: "Inverse",
        };
        let dynamic = Dim::Symbolic(SymbolId(0));
        for shape in [
            static_shape([8, 128, 128]),
            vec![dynamic, 256.into(), 256.into()],
            vec![0.into(), dynamic, 257.into(), 257.into()],
        ] {
            spec.admit(&[shape], &[DataType::Float32]).unwrap();
        }
        for shape in [
            static_shape([9, 128, 128]),
            vec![9.into(), dynamic, 128.into(), 128.into()],
            vec![dynamic, 257.into(), 257.into()],
            vec![dynamic, 257.into(), dynamic],
        ] {
            let error = spec.admit(&[shape], &[DataType::Float32]).unwrap_err();
            assert!(error.to_string().contains("split the batch"));
        }
    }

    #[test]
    #[ignore = "requires the native Drift Metal backend"]
    fn inverse_preserves_destination_on_failed_batch() -> anyhow::Result<()> {
        let backend_path = std::env::var_os(crate::BACKEND_PATH).ok_or_else(|| {
            anyhow::anyhow!("set {} to the Drift Metal backend", crate::BACKEND_PATH)
        })?;
        let backend = Arc::new(Backend::load(std::path::Path::new(&backend_path))?);
        let kernel = Spec {
            operation: MatrixOp::Inverse,
            name: "Inverse",
        }
        .prepare(backend);
        let sentinel = f32::from_bits(0x7fc0_0001);
        let s = f32::MIN_POSITIVE;
        let p = 32.0 + 2.0_f32.powi(-11);
        let r = 32.0 - 2.0_f32.powi(-11);
        // The inverse of this triangular matrix has an exactly finite (0,2)
        // entry, even though the GPU's normalized solve rounds to infinity.
        let finite_inverse = [
            s,
            s * 16. * p,
            s * 1020.,
            0.,
            s * 256.,
            s * 16. * r,
            0.,
            0.,
            s,
        ];
        assert_eq!(
            (f64::from(p) * f64::from(r) - 1020.) / f64::from(s),
            f64::from(f32::MAX)
        );
        let nonfinite_candidate = "GPU solve did not produce a finite FP32 candidate";
        let cases: [(usize, &[f32], &str); 6] = [
            (2, &[1., 2., 2., 4.], "zero pivot in GPU elimination"),
            (2, &[f32::NAN, 0., 0., 1.], "nonfinite input"),
            (2, &[f32::from_bits(1), 0., 0., 1.], nonfinite_candidate),
            (3, &finite_inverse, nonfinite_candidate),
            (
                3,
                &[-1., -1., 0., 2., -2., -3., 3., -1., -3.],
                "GPU inverse could not be certified",
            ),
            (
                2,
                &[1., 2.0_f32.powi(100), 0., 1.],
                "GPU inverse could not be certified",
            ),
        ];
        for (order, bad, reason) in cases {
            let elements = order * order;
            let shape = [2, order, order];
            let strides = nxrt_ir::compute_contiguous_strides(&shape).unwrap();
            let mut input = vec![0.; 2 * elements];
            for row in 0..order {
                input[row * (order + 1)] = 1.;
            }
            input[elements..].copy_from_slice(bad);
            let mut destination = vec![sentinel; input.len()];
            let result = kernel.execute(
                &[TensorView::new(
                    DevicePtr(input.as_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                )],
                &mut [TensorMut::new(
                    DevicePtrMut(destination.as_mut_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                )],
            );
            let Err(error) = result else {
                panic!("expected batch matrix 1: {reason}, got output {destination:?}");
            };
            let expected = format!("batch matrix 1: {reason}");
            assert!(error.to_string().contains(&expected), "{error}");
            assert!(
                destination
                    .iter()
                    .all(|value| value.to_bits() == sentinel.to_bits()),
                "a failed {order}x{order} batch changed the destination: {destination:?}"
            );
        }
        Ok(())
    }
}
