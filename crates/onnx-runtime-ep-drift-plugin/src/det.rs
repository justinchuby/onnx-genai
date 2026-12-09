//! Batched FP16 and FP32 determinant with partial pivoting on the GPU.

use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView, det};
use onnx_runtime_ir::DataType;

use super::{
    Backend, DeviceGraph, diagnostic,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, WordFormat, word_grid},
    word_buffer::with_word_buffers,
};

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(super) enum Storage {
    F32,
    F16,
}

impl Storage {
    pub(super) fn from_dtype(dtype: DataType) -> Option<Self> {
        match dtype {
            DataType::Float32 => Some(Self::F32),
            DataType::Float16 => Some(Self::F16),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PlanKey {
    batch: i32,
    order: i32,
    storage: Storage,
}

pub(super) fn prepare(backend: Arc<Backend>, opset: i64) -> Box<dyn Kernel> {
    Box::new(DetKernel {
        backend,
        opset,
        compiled: Mutex::new(None),
    })
}

struct DetKernel {
    backend: Arc<Backend>,
    opset: i64,
    compiled: Mutex<Option<(PlanKey, DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift Det: {reason}"))
}

pub(super) fn checked_geometry(geometry: det::Geometry) -> Result<(i32, i32)> {
    if geometry.batch == 0 {
        return Ok((0, 0));
    }
    // ML Drift addresses tensors in four-element slices using signed indices.
    let max_elements = (i32::MAX - 3) as usize;
    if geometry.batch > max_elements / 4 || geometry.batch * geometry.matrix_elements > max_elements
    {
        return Err(failure(format_args!(
            "{} matrices of order {} exceed GPU addressing limits; reduce the batch size or matrix order",
            geometry.batch, geometry.order
        )));
    }
    Ok((geometry.batch as i32, geometry.order as i32))
}

impl Kernel for DetKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let (batch, order) = checked_geometry(det::validate(inputs, outputs, self.opset)?)?;
        let input = &inputs[0];
        let output = &mut outputs[0];
        let storage = Storage::from_dtype(input.dtype).ok_or_else(|| {
            failure(format_args!(
                "expected FP16 or FP32 input, got {:?}",
                input.dtype
            ))
        })?;
        if input.is_absent()
            || output.is_absent()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
            || !input.is_contiguous()
            || !output.is_contiguous()
        {
            return Err(failure("expected dense host-accessible input and output"));
        }
        input.validate()?;
        output.validate()?;
        if batch == 0 {
            return Ok(());
        }
        let key = PlanKey {
            batch,
            order,
            storage,
        };
        // SAFETY: validated host views have contiguous backing storage. Zero-order
        // graphs bind a placeholder instead of reading any bytes from the input.
        let source = if order == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) }
        };
        let output_bytes = output.byte_size();
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                let handle = compile(&self.backend.builder_api, key)?;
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
        let run = |source: *const u32, destination: *mut u32| {
            // SAFETY: the packed buffers match the compiled ports for the synchronous call.
            let status = unsafe {
                (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [source.cast()].as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if status != 0 {
                return Err(diagnostic("execute Det", &error));
            }
            Ok(())
        };
        // SAFETY: the validated writable host view covers the dense result,
        // and the kernel contract gives it separate storage from the input.
        unsafe { with_word_buffers(source, output.data_ptr_mut::<u8>(), output_bytes, run) }
    }
}

const FIRST_PIVOT: &str = r#"
  int4 saved = ucl::Init<int4>(0);
  saved.y = 0x3f800000;
  int base = slice * args.span * args.span;
  // A NaN anywhere in the input makes the determinant NaN, even if the
  // first column is identically zero or later elimination would skip it.
  for (int i = 0; i < args.span * args.span; ++i) {
    int offset = base + i;
    uint bits = ucl::Reinterpret<float, uint>(args.src.Read(0, 0, offset / 4)[offset % 4]);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
      saved.w = 2;
      break;
    }
  }
"#;

const NEXT_PIVOT: &str = r#"
  int4 saved = args.previous.Read(0, 0, slice);
  int base = slice * args.span * args.span;
"#;

const PIVOT: &str = r#"
  if (saved.w == 1 || saved.w == 2) {
    args.output.Write(saved, 0, 0, slice);
    return;
  }
  uint best = 0u;
  uint selected = 0u;
  int row = 0;
  for (int candidate = 0; candidate < args.span; ++candidate) {
    int offset = base + candidate * args.span;
    uint bits = ucl::Reinterpret<float, uint>(args.src.Read(0, 0, offset / 4)[offset % 4]);
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) {
      saved.w = 2;
      args.output.Write(saved, 0, 0, slice);
      return;
    }
    if (magnitude > best) {
      best = magnitude;
      selected = bits;
      row = candidate;
    }
  }
  saved.x = row;
  if (best == 0u) {
    if (saved.w == 3) { saved.w = 2; }
    else { saved.w = 1; }
  } else {
    uint sign = (ucl::Reinterpret<int, uint>(saved.y) ^ selected) & 0x80000000u;
    if (row != 0) { sign ^= 0x80000000u; }
    if (saved.w == 3 || best == 0x7f800000u) {
      saved.y = ucl::Reinterpret<uint, int>(sign | 0x7f800000u);
      saved.w = 3;
    } else {
      int power = ucl::Convert<int>(best >> 23u) - 127;
      if (best < 0x00800000u) {
        power = -126;
        while (best < 0x00800000u) {
          best <<= 1u;
          power -= 1;
        }
      }
      float a = ucl::Reinterpret<uint, float>(
          (ucl::Reinterpret<int, uint>(saved.y) & 0x007fffffu) | 0x3f800000u);
      float b = ucl::Reinterpret<uint, float>((best & 0x007fffffu) | 0x3f800000u);
      uint mantissa = ucl::Reinterpret<float, uint>(a * b);
      saved.y = ucl::Reinterpret<uint, int>(sign | (mantissa & 0x007fffffu) | 0x3f800000u);
      saved.z += power + ucl::Convert<int>(mantissa >> 23u) - 127;
    }
  }
  args.output.Write(saved, 0, 0, slice);
}
"#;

const ELIMINATE: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  int width = args.span - 1;
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.output.Channels()) continue;
    int matrix_index = i / (width * width);
    int4 saved = args.state.Read(0, 0, matrix_index);
    if (saved.w == 1 || saved.w == 2) continue;
    int row = (i / width) % width + 1;
    int column = i % width + 1;
    if (row == saved.x) row = 0;
    int base = matrix_index * args.span * args.span;
    int row_start = base + row * args.span;
    int pivot_start = base + saved.x * args.span;
    int current_offset = row_start + column;
    float current = args.src.Read(0, 0, current_offset / 4)[current_offset % 4];
    float left = args.src.Read(0, 0, row_start / 4)[row_start % 4];
    if (left != 0.0f) {
      float diagonal = args.src.Read(0, 0, pivot_start / 4)[pivot_start % 4];
      float factor = left / diagonal;
      if (factor != 0.0f) {
        int top_offset = pivot_start + column;
        float top = args.src.Read(0, 0, top_offset / 4)[top_offset % 4];
        current -= factor * top;
      }
    }
    result[lane] = current;
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const EMPTY_RESULT: &str = r#"
  int one_bits = args.src.Read(0, 0, 0).x | args.one_bits;
  args.output.Write(ucl::Init<int4>(one_bits), 0, 0, slice);
}
"#;

const SCALAR_HALF: &str = r#"
  args.output.Write(args.src.Read(0, 0, slice), 0, 0, slice);
}
"#;

const SCALAR_FLOAT: &str = r#"
  args.output.Write(ucl::Reinterpret<float4, int4>(args.src.Read(0, 0, slice)), 0, 0, slice);
}
"#;

const FINISH_HALF: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    uint packed_bits = 0u;
    for (int part = 0; part < 2; ++part) {
      int i = word * 2 + part;
      if (i >= args.batch_count) continue;
      int4 saved = args.state.Read(0, 0, i);
      uint bits = ucl::Reinterpret<int, uint>(saved.y);
      uint sign = (bits >> 16u) & 0x8000u;
      uint encoded = sign;
      if (saved.w == 2) { encoded = 0x7e00u; }
      else if (saved.w == 1) { encoded = 0u; }
      else if (saved.w == 3 || saved.z > 15) { encoded = sign | 0x7c00u; }
      else if (saved.z >= -25) {
        // One ties-to-even rounding directly from the scaled product avoids
        // a second rounding at the FP16 normal/subnormal boundary.
        uint shift = ucl::Convert<uint>(13 + max(0, -14 - saved.z));
        uint significand = (bits & 0x007fffffu) | 0x00800000u;
        uint halfway = 1u << (shift - 1u);
        uint truncated = significand >> shift;
        uint remainder = significand & ((1u << shift) - 1u);
        if (remainder > halfway || (remainder == halfway && (truncated & 1u) != 0u)) {
          truncated += 1u;
        }
        uint exponent_base = 0u;
        if (saved.z >= -14) { exponent_base = ucl::Convert<uint>(saved.z + 14) << 10u; }
        encoded = sign | (exponent_base + truncated);
      }
      packed_bits |= encoded << ucl::Convert<uint>(16 * part);
    }
    result[lane] = ucl::Reinterpret<uint, int>(packed_bits);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const FINISH_FLOAT: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.output.Channels()) continue;
    int4 saved = args.state.Read(0, 0, i);
    uint bits = ucl::Reinterpret<int, uint>(saved.y);
    uint sign = bits & 0x80000000u;
    uint fraction = bits & 0x007fffffu;
    uint encoded = sign;
    if (saved.w == 2) { encoded = 0x7fc00000u; }
    else if (saved.w == 1) { encoded = 0u; }
    else if (saved.w == 3 || saved.z > 127) { encoded = sign | 0x7f800000u; }
    else if (saved.z >= -126) {
      encoded = sign | (ucl::Convert<uint>(saved.z + 127) << 23u) | fraction;
    } else if (saved.z >= -150) {
      uint shift = ucl::Convert<uint>(-126 - saved.z);
      uint halfway = 1u << (shift - 1u);
      uint significand = fraction | 0x00800000u;
      uint truncated = significand >> shift;
      uint remainder = significand & ((1u << shift) - 1u);
      if (remainder > halfway || (remainder == halfway && (truncated & 1u) != 0u)) {
        truncated += 1u;
      }
      encoded = sign | truncated;
    }
    result[lane] = ucl::Reinterpret<uint, int>(encoded);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

fn compile(api: &Api, key: PlanKey) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let PlanKey {
        batch,
        order,
        storage,
    } = key;
    let fp16 = storage == Storage::F16;
    let elements = batch * order * order;
    let mut builder = Builder::new(api)?;
    let mut remaining = match (order, fp16) {
        (0, _) => builder.word_input([1; 4])?,
        (1, true) => builder.word_input([1, 1, 1, (batch + 1) / 2])?,
        (_, true) => builder.flat_float_input(elements, Some(WordFormat::Float16))?,
        (_, false) => builder.float_input([1, 1, 1, elements])?,
    };
    let mut state = None;
    if order > 1 {
        let pivot_shape = [1, 1, 1, batch * 4];
        let pivot_grid = word_grid((batch * 4) as usize);
        for span in (1..=order).rev() {
            let mut inputs = vec![(c"src", remaining)];
            let initial = if let Some(previous) = state {
                inputs.push((c"previous", previous));
                NEXT_PIVOT
            } else {
                FIRST_PIVOT
            };
            let shader =
                flat_program(pivot_grid, &[initial, PIVOT]).replace("args.span", &span.to_string());
            let next =
                builder.named_word_shader(&inputs, pivot_shape, Some(pivot_grid), &shader)?;
            state = Some(next);
            if span > 1 {
                let count = batch * (span - 1) * (span - 1);
                let grid = word_grid(count as usize);
                let shader =
                    flat_program(grid, &[ELIMINATE]).replace("args.span", &span.to_string());
                remaining = builder.named_shader_grid(
                    [(c"src", remaining), (c"state", next)],
                    [1, 1, 1, count],
                    Some(grid),
                    &shader,
                )?;
            }
        }
    }
    let count = if fp16 { (batch + 1) / 2 } else { batch };
    let grid = word_grid(count as usize);
    let (input, code) = match state {
        Some(state) => (
            (c"state", state),
            if fp16 { FINISH_HALF } else { FINISH_FLOAT },
        ),
        None => (
            (c"src", remaining),
            match (order, fp16) {
                (0, _) => EMPTY_RESULT,
                (_, true) => SCALAR_HALF,
                (_, false) => SCALAR_FLOAT,
            },
        ),
    };
    let one_bits = if fp16 { 0x3c003c00 } else { 0x3f800000 };
    let shader = flat_program(grid, &[code])
        .replace("args.one_bits", &one_bits.to_string())
        .replace("args.batch_count", &batch.to_string());
    let output = builder.named_word_shader([input], [1, 1, 1, count], Some(grid), &shader)?;
    builder.finish(&[output])
}
