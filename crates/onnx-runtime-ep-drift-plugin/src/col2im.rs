//! N-dimensional Col2Im with runtime image and block geometry.

use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph, diagnostic,
    region::builder::{Builder, word_grid},
};

pub(super) struct Col2Im {
    // Each axis carries the begin/end padding, dilation and stride.
    axes: Vec<[i64; 4]>,
}

impl Col2Im {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "Col2Im"
            || opset < 18
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_), Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node
                .attributes
                .keys()
                .any(|key| !matches!(key.as_str(), "pads" | "strides" | "dilations"))
        {
            return None;
        }
        let [data, image, block] = shapes else {
            return None;
        };
        let [rank] = image.as_slice() else {
            return None;
        };
        if data.len() != 3 || block != image || *rank < 2 || *rank > (i32::MAX as usize / 8) - 1 {
            return None;
        }
        let rank = *rank;
        let attr = |name: &str, length, default| match node.attr(name) {
            Some(value) => value
                .as_ints()
                .filter(|values| values.len() == length)
                .map(<[i64]>::to_vec),
            None => Some(vec![default; length]),
        };
        let pads = attr("pads", rank * 2, 0)?;
        let dilations = attr("dilations", rank, 1)?;
        let strides = attr("strides", rank, 1)?;
        let mut axes = Vec::with_capacity(rank);
        for axis in 0..rank {
            let (begin, end, dilation, stride) = (
                pads[axis],
                pads[axis + rank],
                dilations[axis],
                strides[axis],
            );
            if begin < 0 || end < 0 || dilation <= 0 || stride <= 0 {
                return None;
            }
            axes.push([begin, end, dilation, stride]);
        }
        Some(Self { axes })
    }

    pub(super) fn supports(dtypes: &[DataType]) -> bool {
        dtypes == [DataType::Float32, DataType::Int64, DataType::Int64]
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(Col2ImKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        })
    }
}

struct Col2ImKernel {
    spec: Col2Im,
    backend: Arc<Backend>,
    graph: Mutex<Option<([i32; 2], DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift Col2Im: {reason}"))
}

fn gpu_product(extents: &[i32], name: &str) -> Result<i32> {
    if extents.contains(&0) {
        return Ok(0);
    }
    extents
        .iter()
        .try_fold(1i32, |product, extent| product.checked_mul(*extent))
        .filter(|&product| product <= i32::MAX - 3)
        .ok_or_else(|| failure(format_args!("{name} exceeds the GPU index range")))
}

impl Kernel for Col2ImKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([data, image, block], [output]) = (inputs, outputs) else {
            return Err(failure(
                "expected data, image_shape, block_shape, and one output",
            ));
        };
        let rank = self.spec.axes.len();
        let &[batch, folded_channels, columns] = data.shape else {
            return Err(failure("data must have shape [N,C*prod(block_shape),L]"));
        };
        if !Col2Im::supports(&[data.dtype, image.dtype, block.dtype])
            || image.shape != [rank]
            || block.shape != [rank]
            || inputs.iter().any(|input| {
                input.is_absent() || !input.device.is_host_accessible() || !input.is_contiguous()
            })
            || output.dtype != DataType::Float32
            || output.is_absent()
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
        {
            return Err(failure(
                "expected dense host FP32 data and output with matching INT64 spatial vectors",
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        output.validate()?;

        // The first vector holds global geometry. Each following axis occupies two vectors:
        // [image extent, block extent, dilation, stride], [pad begin, location extent, 0, 0].
        let mut metadata = vec![0; 4];
        let mut image_extents = Vec::with_capacity(rank);
        let mut block_extents = Vec::with_capacity(rank);
        let mut location_extents = Vec::with_capacity(rank);
        for (axis, &[begin, end, dilation, stride]) in self.spec.axes.iter().enumerate() {
            // SAFETY: the two dense validated vectors each contain rank INT64 entries.
            let (image, block) = unsafe {
                (
                    image.data_ptr::<i64>().add(axis).read_unaligned(),
                    block.data_ptr::<i64>().add(axis).read_unaligned(),
                )
            };
            if image < 0 || block <= 0 {
                return Err(failure(format_args!(
                    "axis {axis} requires image_shape >= 0 and block_shape > 0, got {image} and {block}"
                )));
            }
            let bound = i128::from(i32::MAX - 3);
            let receptive = i128::from(block - 1) * i128::from(dilation) + 1;
            let padded = i128::from(image) + i128::from(begin) + i128::from(end);
            if [image, block, dilation, stride, begin]
                .iter()
                .any(|&n| i128::from(n) > bound)
                || receptive > bound
                || padded > bound
            {
                return Err(failure(format_args!(
                    "axis {axis} geometry exceeds the GPU coordinate range"
                )));
            }
            let locations = if padded < receptive {
                0
            } else {
                ((padded - receptive) / i128::from(stride) + 1) as i32
            };
            metadata.extend([
                image as i32,
                block as i32,
                dilation as i32,
                stride as i32,
                begin as i32,
                locations,
                0,
                0,
            ]);
            image_extents.push(image as i32);
            block_extents.push(block as i32);
            location_extents.push(locations);
        }
        let block_count = gpu_product(&block_extents, "block volume")?;
        let locations = gpu_product(&location_extents, "column count")?;
        if !folded_channels.is_multiple_of(block_count as usize) || columns != locations as usize {
            return Err(failure(format_args!(
                "data shape {:?} must have a channel dimension divisible by block volume {block_count} and {locations} columns",
                data.shape
            )));
        }
        let channels = folded_channels / block_count as usize;
        let expected: Vec<_> = [batch, channels]
            .into_iter()
            .chain(image_extents.iter().map(|&d| d as usize))
            .collect();
        if output.shape != expected {
            return Err(failure(format_args!(
                "output shape {:?}, expected {expected:?}",
                output.shape
            )));
        }
        if expected.contains(&0) {
            return Ok(());
        }
        let image_count = gpu_product(&image_extents, "image volume")?;
        let count = |shape: &[usize]| {
            shape
                .iter()
                .try_fold(1usize, |count, &n| count.checked_mul(n))
                .filter(|&count| count <= (i32::MAX - 3) as usize)
                .ok_or_else(|| failure("data or output exceeds the GPU index range"))
        };
        let input_count = count(data.shape)?;
        let output_count = count(output.shape)?;
        metadata[..4].copy_from_slice(&[image_count, block_count, locations, 0]);

        let sizes = [input_count.max(1) as i32, output_count as i32];
        let mut error = [0; 1024];
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == sizes => graph,
            _ => {
                let grid = word_grid(output_count);
                let source = SHADER
                    .replace("GRID_X", &grid[0].to_string())
                    .replace("GRID_Y", &grid[1].to_string())
                    .replace("SPATIAL_RANK", &rank.to_string());
                let mut builder = Builder::new(&self.backend.builder_api)?;
                let columns = builder.float_input([1, 1, 1, sizes[0]])?;
                let geometry = builder.word_input([1, 1, 1, 4 + rank as i32 * 8])?;
                let output = builder.named_shader_grid(
                    [(c"columns", columns), (c"geometry", geometry)],
                    [1, 1, 1, sizes[1]],
                    Some(grid),
                    &source,
                )?;
                let handle = builder.finish(&[output])?;
                &cache
                    .insert((
                        sizes,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // ML Drift uses a one-word dummy input when there are no column locations.
        let zero = 0.0f32;
        let mut source = if input_count == 0 {
            &raw const zero
        } else {
            data.data_ptr::<f32>()
        };
        let mut staged_input = Vec::new();
        if !source.is_aligned() {
            // SAFETY: source spans input_count validated floats.
            staged_input
                .extend((0..input_count).map(|i| unsafe { source.add(i).read_unaligned() }));
            source = staged_input.as_ptr();
        }
        let output_ptr = output.data_ptr_mut::<f32>();
        let mut staged_output = Vec::new();
        let destination = if output_ptr.is_aligned() {
            output_ptr
        } else {
            staged_output.resize(output_count, 0.0f32);
            staged_output.as_mut_ptr()
        };
        // SAFETY: all pointers span the compiled ports for the synchronous call.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [source.cast(), metadata.as_ptr().cast()].as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute Col2Im", &error));
        }
        if !staged_output.is_empty() {
            // SAFETY: both nonoverlapping buffers span the validated output byte length.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    staged_output.as_ptr().cast::<u8>(),
                    output_ptr.cast(),
                    std::mem::size_of_val(staged_output.as_slice()),
                );
            }
        }
        Ok(())
    }
}

// Descending kernel offsets visit the contributing column locations in ascending order.
const SHADER: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= GRID_X || y >= GRID_Y) return;
  int slice = (ucl::GetGlobalId<2>() * GRID_Y + y) * GRID_X + x;
  if (slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  int4 totals = args.geometry.Read(0, 0, 0);
  if (totals.z > 0) {
    for (int lane = 0; lane < 4; ++lane) {
      int index = slice * 4 + lane;
      if (index >= args.output.Channels()) continue;
      int image = index % totals.x;
      int batch_channel = index / totals.x;
      float sum = 0.0f;
      for (int tap = totals.y - 1; tap >= 0; --tap) {
        int image_remaining = image;
        int kernel_remaining = tap;
        int location = 0;
        int location_stride = 1;
        bool valid = true;
        for (int axis = SPATIAL_RANK - 1; axis >= 0; --axis) {
          int4 extents = args.geometry.Read(0, 0, 1 + axis * 2);
          int4 positions = args.geometry.Read(0, 0, 2 + axis * 2);
          int image_coordinate = image_remaining % extents.x;
          int kernel_coordinate = kernel_remaining % extents.y;
          int origin = image_coordinate + positions.x - kernel_coordinate * extents.z;
          if (origin < 0 || origin % extents.w != 0 || origin / extents.w >= positions.y) {
            valid = false;
            break;
          }
          location += (origin / extents.w) * location_stride;
          location_stride *= positions.y;
          image_remaining /= extents.x;
          kernel_remaining /= extents.y;
        }
        if (valid) {
          int source = (batch_channel * totals.y + tap) * totals.z + location;
          sum += args.columns.Read(0, 0, source / 4)[source % 4];
        }
      }
      result[lane] = sum;
    }
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
