//! FP32 sampling from runtime 2-D and volumetric grids.

use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{
    Backend, DriftKernel, diagnostic,
    region::builder::{Builder, word_grid},
};

#[derive(Clone, Copy, PartialEq)]
#[repr(i32)]
enum Mode {
    Nearest,
    Linear,
    Cubic,
}

#[derive(Clone, Copy)]
#[repr(i32)]
enum Padding {
    Zeros,
    Border,
    Reflection,
}

pub(super) struct GridSample {
    rank: usize,
    mode: Mode,
    padding: Padding,
    align_corners: bool,
}

impl GridSample {
    pub(super) fn parse(node: &Node, opset: u64, ranks: &[usize]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "GridSample"
            || opset < 16
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node
                .attributes
                .keys()
                .any(|key| !matches!(key.as_str(), "mode" | "padding_mode" | "align_corners"))
        {
            return None;
        }
        let rank = match ranks {
            [4, 4] => 2,
            [5, 5] if opset >= 20 => 3,
            _ => return None,
        };
        let mode = match node.attr("mode").map(|attr| attr.as_str()) {
            None => Mode::Linear,
            Some(Some("nearest")) => Mode::Nearest,
            Some(Some("bilinear")) if opset < 20 => Mode::Linear,
            Some(Some("linear")) if opset >= 20 => Mode::Linear,
            Some(Some("bicubic")) if rank == 2 && opset < 20 => Mode::Cubic,
            Some(Some("cubic")) if rank == 2 && opset >= 20 => Mode::Cubic,
            _ => return None,
        };
        let padding = match node.attr("padding_mode").map(|attr| attr.as_str()) {
            None | Some(Some("zeros")) => Padding::Zeros,
            Some(Some("border")) => Padding::Border,
            Some(Some("reflection")) => Padding::Reflection,
            _ => return None,
        };
        let align_corners = match node.attr("align_corners").map(|attr| attr.as_int()) {
            None | Some(Some(0)) => false,
            Some(Some(1)) => true,
            _ => return None,
        };
        Some(Self {
            rank,
            mode,
            padding,
            align_corners,
        })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(GridSampleKernel {
            spec: self,
            backend,
            compiled: Mutex::new(None),
        })
    }
}

struct GridSampleKernel {
    spec: GridSample,
    backend: Arc<Backend>,
    compiled: Mutex<Option<DriftKernel>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift GridSample: {reason}"))
}

impl Kernel for GridSampleKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input, grid], [output]) = (inputs, &mut *outputs) else {
            return Err(failure("expected X, grid and one sampled output"));
        };
        let rank = self.spec.rank;
        if input.shape.len() != rank + 2
            || grid.shape.len() != rank + 2
            || grid.shape[0] != input.shape[0]
            || grid.shape[rank + 1] != rank
        {
            return Err(failure(format_args!(
                "expected X [N,C,spatial...] and grid [N,spatial...,{rank}] with equal batch, got {:?} and {:?}",
                input.shape, grid.shape
            )));
        }
        let expected = [&input.shape[..2], &grid.shape[1..rank + 1]].concat();
        if output.shape != expected
            || input.dtype != DataType::Float32
            || grid.dtype != DataType::Float32
            || output.dtype != DataType::Float32
        {
            return Err(failure(format_args!(
                "expected FP32 inputs and output with shape {expected:?}"
            )));
        }
        for input in inputs {
            input.validate()?;
        }
        output.validate()?;
        if expected.contains(&0) {
            return Ok(());
        }
        if input.shape[2..].contains(&0) {
            return Err(failure(
                "input spatial extents must be positive for a nonempty output",
            ));
        }
        let product = |shape: &[usize]| {
            shape
                .iter()
                .try_fold(1usize, |value, &n| value.checked_mul(n))
                .filter(|&n| n <= (i32::MAX - 3) as usize)
                .map(|n| n as i32)
                .ok_or_else(|| failure("tensor shape exceeds signed GPU index range"))
        };
        let input_count = product(input.shape)?;
        let grid_count = product(grid.shape)?;
        let output_count = product(output.shape)?;
        let points = product(&grid.shape[1..rank + 1])?;
        let mut geometry = [1; 5];
        geometry[0] = input.shape[0] as i32;
        geometry[1] = input.shape[1] as i32;
        for (destination, &dimension) in geometry[5 - rank..].iter_mut().zip(&input.shape[2..]) {
            *destination = dimension as i32;
        }
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let kernel = match cache.as_ref() {
            Some(kernel)
                if kernel.input_shapes[0] == input.shape
                    && kernel.input_shapes[1] == grid.shape =>
            {
                kernel
            }
            _ => {
                let dispatch = word_grid(output_count as usize);
                let source = [
                    ("args.channels", geometry[1]),
                    ("args.depth", geometry[2]),
                    ("args.height", geometry[3]),
                    ("args.width", geometry[4]),
                    ("args.points", points),
                    ("args.rank", rank as i32),
                    ("args.mode", self.spec.mode as i32),
                    ("args.padding", self.spec.padding as i32),
                    ("args.align", i32::from(self.spec.align_corners)),
                    ("args.grid_x", dispatch[0]),
                    ("args.grid_y", dispatch[1]),
                ]
                .into_iter()
                .fold(SHADER.to_owned(), |text, (token, value)| {
                    text.replace(token, &value.to_string())
                });
                let mut builder = Builder::new(&self.backend.builder_api)?;
                let data = builder.float_input([1, 1, 1, input_count])?;
                let coordinates = builder.float_input([1, 1, 1, grid_count])?;
                let result = builder.named_shader_grid(
                    [(c"data", data), (c"coordinates", coordinates)],
                    [1, 1, 1, output_count],
                    Some(dispatch),
                    &source,
                )?;
                let handle = builder.finish(&[result])?;
                cache.insert(DriftKernel {
                    handle,
                    input_shapes: vec![input.shape.to_vec(), grid.shape.to_vec()],
                    output_shapes: vec![Some(expected)],
                    backend: Arc::clone(&self.backend),
                })
            }
        };
        kernel.execute(inputs, outputs)
    }
}

const SHADER: &str = r#"
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= args.grid_x || gy >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + gy) * args.grid_x + gx;
  if (slice >= args.output.Slices()) return;
  int4 extent = ucl::Init<int4>(1);
  extent.x = args.width;
  extent.y = args.height;
  extent.z = args.depth;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    int location = index % args.points;
    int batch_channel = index / args.points;
    int batch = batch_channel / args.channels;
    int grid_index = (batch * args.points + location) * args.rank;
    float4 position = ucl::Init<float4>(0.0f);
    bool in_range = true;
    for (int axis = 0; axis < args.rank; ++axis) {
      int offset = grid_index + axis;
      float coordinate = args.coordinates.Read(0, 0, offset / 4)[offset % 4];
      if (!(fabs(coordinate) <= 3.402823466e38f)) {
        in_range = false;
        break;
      }
      float size = ucl::Convert<float>(extent[axis]);
      if (args.padding == 2 && (coordinate < -1.0f || coordinate > 1.0f)) {
        // Reflect in normalized space to avoid overflow from scaling a distant coordinate.
        float cycle = coordinate + 1.0f;
        cycle -= 4.0f * floor(cycle * 0.25f);
        coordinate = min(cycle, 4.0f - cycle) - 1.0f;
      }
      if (args.padding == 1) coordinate = clamp(coordinate, -1.0f, 1.0f);
      float scale = 0.5f * (size - ucl::Convert<float>(args.align));
      float pixel = coordinate * scale + (size - 1.0f) * 0.5f;
      if (args.padding != 0) pixel = clamp(pixel, 0.0f, size - 1.0f);
      if (pixel < -2.0f || pixel > size + 1.0f) {
        in_range = false;
        break;
      }
      position[axis] = pixel;
    }
    if (!in_range) continue;
    int taps = 1;
    int first = 0;
    if (args.mode == 1) taps = 2;
    if (args.mode == 2) { taps = 4; first = -1; }
    int tap_count = taps * taps;
    if (args.rank == 3) tap_count *= taps;
    int base = batch_channel * args.depth * args.height * args.width;
    float sum = 0.0f;
    for (int tap = 0; tap < tap_count; ++tap) {
      int remaining = tap;
      int4 pixel_index = ucl::Init<int4>(0);
      float weight = 1.0f;
      bool valid = true;
      for (int axis = 0; axis < args.rank; ++axis) {
        float lower = floor(position[axis]);
        float fraction = position[axis] - lower;
        float pixel = lower;
        if (args.mode == 0) {
          float even = 2.0f * floor(0.5f * lower);
          if (fraction > 0.5f || (fraction == 0.5f && lower != even)) pixel += 1.0f;
        } else {
          int displacement = first + remaining % taps;
          remaining /= taps;
          pixel += ucl::Convert<float>(displacement);
          float distance = fabs(fraction - ucl::Convert<float>(displacement));
          if (args.mode == 1) {
            weight *= 1.0f - distance;
          } else if (distance <= 1.0f) {
            weight *= ((1.25f * distance - 2.25f) * distance) * distance + 1.0f;
          } else if (distance < 2.0f) {
            weight *= ((-0.75f * distance + 3.75f) * distance - 6.0f) * distance + 3.0f;
          } else {
            weight = 0.0f;
          }
        }
        float size = ucl::Convert<float>(extent[axis]);
        if (args.padding == 2 && extent[axis] > 1) {
          float low = -0.5f * ucl::Convert<float>(1 - args.align);
          float span = size - ucl::Convert<float>(args.align);
          float cycle = pixel - low;
          cycle -= (2.0f * span) * floor(cycle / (2.0f * span));
          pixel = low + min(cycle, 2.0f * span - cycle);
        }
        if (args.padding != 0) pixel = clamp(pixel, 0.0f, size - 1.0f);
        // Bound the conversion independently of rounded-up FP32 extents.
        if (pixel < 0.0f || pixel >= 2147483648.0f) { valid = false; break; }
        int coordinate = ucl::Convert<int>(pixel);
        if (coordinate >= extent[axis]) {
          if (args.padding == 0) { valid = false; break; }
          coordinate = extent[axis] - 1;
        }
        pixel_index[axis] = coordinate;
      }
      if (valid) {
        int source = base + (pixel_index.z * args.height + pixel_index.y) * args.width + pixel_index.x;
        float sampled_value = args.data.Read(0, 0, source / 4)[source % 4];
        if (args.mode == 0) {
          sum = sampled_value;
        } else {
          sum += weight * sampled_value;
        }
      }
    }
    result[lane] = sum;
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
