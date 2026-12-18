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
            (MatrixOp::Inverse, [x], [DataType::Float32]) if matches!(x.as_slice(), [.., m, n] if equal(m, n)) => {
                Ok(())
            }
            (MatrixOp::CDist { .. }, _, _) => {
                Err(self
                    .error("expected FP32 matrices [M,N] and [K,N] with matching feature width"))
            }
            (MatrixOp::Inverse, _, _) => {
                Err(self.error(format_args!(
                    "expected FP32 input [...,N,N] with square trailing dimensions, got {types:?} and {shapes:?}"
                )))
            }
        }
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
        output.validate()?;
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
        let fits = match operation {
            MatrixOp::CDist { .. } => {
                addressable(&[first, width])
                    && addressable(&[second, width])
                    && addressable(&[first, second])
            }
            MatrixOp::Inverse => {
                addressable(&[first, second, second, 2]) && addressable(&[first, 4])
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
        let mut batch_status = Vec::<i32>::new();
        if matches!(operation, MatrixOp::Inverse) {
            batch_status.try_reserve_exact(first).map_err(|e| {
                self.spec
                    .error(format_args!("cannot allocate inverse status: {e}"))
            })?;
            batch_status.resize(first, 0);
        }
        let destination = output.data_ptr_mut::<f32>();
        if !destination.is_aligned() {
            return Err(fail("FP32 output storage is not aligned"));
        }
        let destinations = [destination.cast(), batch_status.as_mut_ptr().cast()];
        let (sources, destinations) = match operation {
            MatrixOp::CDist { .. } => (&sources[..], &destinations[..1]),
            MatrixOp::Inverse => (&sources[..1], &destinations[..]),
        };
        // SAFETY: all pointers span the corresponding ports and the device call is synchronous.
        let result = unsafe { graph.handle.run(sources, destinations, &mut error) };
        if result != 0 {
            return Err(diagnostic(self.spec.name, &error));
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
                .spec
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

const AUGMENT: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.output.Channels()) continue;
    int width = 2 * args.order;
    int col = i % width;
    int row = i / width;
    if (col < args.order) {
      int at = row * args.order + col;
      result[lane] = args.matrix.Read(0, 0, at / 4)[at % 4];
    } else if (col - args.order == row % args.order) {
      result[lane] = 1.0f;
    }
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
    float value = args.matrix.Read(0, 0, at / 4)[at % 4];
    if ((ucl::Reinterpret<float, uint>(value) & 0x7fffffffu) >= 0x7f800000u) {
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
      uint bits = ucl::Reinterpret<float, uint>(args.tableau.Read(0, 0, at / 4)[at % 4]);
      uint magnitude = bits & 0x7fffffffu;
      if (magnitude >= 0x7f800000u) {
        pivot.z = 3;
        break;
      }
      if (magnitude > largest) {
        largest = magnitude;
        pivot.x = row;
        pivot.y = ucl::Reinterpret<uint, int>(bits);
      }
    }
    if (pivot.z == 0 && largest == 0u) pivot.z = 1;
  }
  args.output.Write(pivot, 0, 0, slice);
}
"#;

const ELIMINATE: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.output.Channels()) continue;
    int width = 2 * args.order;
    int row = (i / width) % args.order;
    int column = i % width;
    int batch = i / (width * args.order);
    int4 pivot = args.pivots.Read(0, 0, batch);
    if (pivot.z != 0) continue;
    if (column == args.step) {
      if (row == args.step) result[lane] = 1.0f;
      continue;
    }
    int base = batch * width * args.order;
    int top_at = base + pivot.x * width + column;
    float top = args.tableau.Read(0, 0, top_at / 4)[top_at % 4];
    float diagonal = ucl::Reinterpret<int, float>(pivot.y);
    if (row == args.step) {
      result[lane] = top / diagonal;
    } else {
      if (row == pivot.x) row = args.step;
      int start = base + row * width;
      int at = start + column;
      float value = args.tableau.Read(0, 0, at / 4)[at % 4];
      at = start + args.step;
      float factor = args.tableau.Read(0, 0, at / 4)[at % 4];
      if (factor != 0.0f) value -= (factor / diagonal) * top;
      result[lane] = value;
    }
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const EXTRACT: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.output.Channels()) continue;
    int at = (i / args.order) * (2 * args.order) + args.order + i % args.order;
    result[lane] = args.tableau.Read(0, 0, at / 4)[at % 4];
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
    let tableau_shape = [1, 1, 1, 2 * elements];
    let pivot_shape = [1, 1, 1, 4 * batch];
    let status_shape = [1, 1, 1, batch];
    let matrix_grid = builder::word_grid(elements as usize);
    let tableau_grid = builder::word_grid((2 * elements) as usize);
    let pivot_grid = builder::word_grid((4 * batch) as usize);
    let status_grid = builder::word_grid(batch as usize);
    let program = |grid, parts: &[&str], step: i32| {
        flat_program(grid, parts)
            .replace("args.order", &order.to_string())
            .replace("args.step", &step.to_string())
    };
    let input = builder.float_input(matrix)?;
    let mut tableau = builder.named_shader_grid(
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
            &program(pivot_grid, &[initial, SELECT_PIVOT], step),
        )?;
        tableau = builder.named_shader_grid(
            [(c"tableau", tableau), (c"pivots", pivot)],
            tableau_shape,
            Some(tableau_grid),
            &program(tableau_grid, &[ELIMINATE], step),
        )?;
        previous = Some(pivot);
    }
    let previous = previous.ok_or_else(|| error("Inverse", "matrix order must be positive"))?;
    let output = builder.named_shader_grid(
        [(c"tableau", tableau)],
        matrix,
        Some(matrix_grid),
        &program(matrix_grid, &[EXTRACT], 0),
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
    use nxrt_ir::{Attribute, NodeId, ValueId, static_shape};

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
}
