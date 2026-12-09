//! Shape-specialized FP32 AffineGrid for 2-D and 3-D sampling.

use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph, diagnostic,
    region::builder::{Builder, word_grid},
};

pub(super) struct AffineGrid {
    align_corners: bool,
}

impl AffineGrid {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "AffineGrid"
            || opset < 20
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || !matches!(shapes, [theta, size]
                if matches!((theta.as_slice(), size.as_slice()),
                    ([_, 2, 3], [4]) | ([_, 3, 4], [5])))
            || node.attributes.keys().any(|key| key != "align_corners")
        {
            return None;
        }
        let align_corners = match node.attr("align_corners").map(|attr| attr.as_int()) {
            None | Some(Some(0)) => false,
            Some(Some(1)) => true,
            _ => return None,
        };
        Some(Self { align_corners })
    }

    pub(super) fn supports(dtypes: &[DataType]) -> bool {
        dtypes == [DataType::Float32, DataType::Int64]
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(GridKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        })
    }
}

struct GridKernel {
    spec: AffineGrid,
    backend: Arc<Backend>,
    graph: Mutex<Option<([i32; 5], DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift AffineGrid: {reason}"))
}

impl Kernel for GridKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([theta, size], [output]) = (inputs, outputs) else {
            return Err(failure("expected theta, size, and one output grid"));
        };
        let (batch, rank) = match (theta.shape, size.shape) {
            ([batch, 2, 3], [4]) => (*batch, 2),
            ([batch, 3, 4], [5]) => (*batch, 3),
            _ => {
                return Err(failure(
                    "theta must be [N,2,3] or [N,3,4] with matching size rank",
                ));
            }
        };
        if !AffineGrid::supports(&[theta.dtype, size.dtype])
            || inputs.iter().any(|input| {
                input.is_absent() || !input.device.is_host_accessible() || !input.is_contiguous()
            })
            || output.dtype != DataType::Float32
            || output.is_absent()
            || !output.device.is_host_accessible()
            || !output.is_contiguous()
        {
            return Err(failure(
                "expected dense host FP32 theta and grid with INT64 size",
            ));
        }
        theta.validate()?;
        size.validate()?;
        output.validate()?;
        let mut extents = [0; 5];
        for (index, extent) in extents[..rank + 2].iter_mut().enumerate() {
            // SAFETY: size has a validated dense INT64 allocation of rank+2 elements.
            let value = unsafe { size.data_ptr::<i64>().add(index).read_unaligned() };
            *extent = usize::try_from(value).map_err(|_| {
                failure(format_args!(
                    "size[{index}] must be nonnegative, got {value}"
                ))
            })?;
        }
        let spatial = &extents[2..rank + 2];
        if extents[0] != batch {
            return Err(failure(format_args!(
                "theta batch {batch} does not match size batch {}",
                extents[0]
            )));
        }
        let expected = [std::slice::from_ref(&batch), spatial, &[rank]].concat();
        if output.shape != expected {
            return Err(failure(format_args!(
                "output shape {:?} does not match {expected:?}",
                output.shape
            )));
        }
        if batch == 0 || spatial.contains(&0) {
            return Ok(());
        }
        let count = |factors: &[usize]| {
            factors
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .filter(|&n| n <= (i32::MAX - 3) as usize)
                .ok_or_else(|| failure("theta or grid exceeds GPU index limits"))
        };
        let theta_count = count(theta.shape)?;
        let grid_count = count(output.shape)?;
        let width = spatial[rank - 1] as i32;
        let height = spatial[rank - 2] as i32;
        let depth = if rank == 3 { spatial[0] as i32 } else { 1 };
        let geometry = [batch as i32, rank as i32, depth, height, width];
        let mut error = [0; 1024];
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                let grid = word_grid(grid_count);
                let source = SHADER
                    .replace("GRID_X", &grid[0].to_string())
                    .replace("GRID_Y", &grid[1].to_string())
                    .replace("SPATIAL_RANK", &rank.to_string())
                    .replace("SPATIAL_WIDTH", &width.to_string())
                    .replace("SPATIAL_HEIGHT", &height.to_string())
                    .replace("SPATIAL_DEPTH", &depth.to_string())
                    .replace(
                        "ALIGN_CORNERS",
                        &i32::from(self.spec.align_corners).to_string(),
                    );
                let mut builder = Builder::new(&self.backend.builder_api)?;
                let theta = builder.float_input([1, 1, 1, theta_count as i32])?;
                let grid_value = builder.named_shader_grid(
                    [(c"theta", theta)],
                    [1, 1, 1, grid_count as i32],
                    Some(grid),
                    &source,
                )?;
                let handle = builder.finish(&[grid_value])?;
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
        let mut theta_ptr = theta.data_ptr::<f32>();
        let mut staged_theta = Vec::new();
        if !theta_ptr.is_aligned() {
            // SAFETY: theta_count is the full validated logical length.
            staged_theta
                .extend((0..theta_count).map(|i| unsafe { theta_ptr.add(i).read_unaligned() }));
            theta_ptr = staged_theta.as_ptr();
        }
        let output_ptr = output.data_ptr_mut::<f32>();
        let mut staged_output = Vec::new();
        let destination = if output_ptr.is_aligned() {
            output_ptr
        } else {
            staged_output.resize(grid_count, 0.0f32);
            staged_output.as_mut_ptr()
        };
        // SAFETY: both pointers span the compiled float ports for the synchronous call.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [theta_ptr.cast()].as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute AffineGrid", &error));
        }
        if !staged_output.is_empty() {
            // SAFETY: both nonoverlapping buffers span the validated output byte length.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    staged_output.as_ptr().cast::<u8>(),
                    output_ptr.cast::<u8>(),
                    std::mem::size_of_val(staged_output.as_slice()),
                );
            }
        }
        Ok(())
    }
}

const SHADER: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= GRID_X || y >= GRID_Y) return;
  int slice = (ucl::GetGlobalId<2>() * GRID_Y + y) * GRID_X + x;
  if (slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    int point = index / SPATIAL_RANK;
    int row = index % SPATIAL_RANK;
    int matrix_stride = SPATIAL_RANK * (SPATIAL_RANK + 1);
    int volume = SPATIAL_WIDTH * SPATIAL_HEIGHT * SPATIAL_DEPTH;
    int batch = point / volume;
    int coefficient = batch * matrix_stride + row * (SPATIAL_RANK + 1);
    float value = 0.0f;
    for (int axis = 0; axis < SPATIAL_RANK; ++axis) {
      int extent = SPATIAL_WIDTH;
      if (axis == 1) extent = SPATIAL_HEIGHT;
      if (axis == 2) extent = SPATIAL_DEPTH;
      float position = ucl::Convert<float>(point % extent);
      point /= extent;
      float coordinate = 0.0f;
      if (ALIGN_CORNERS == 0) {
        coordinate = (2.0f * position + 1.0f) / ucl::Convert<float>(extent) - 1.0f;
      } else if (extent > 1) {
        coordinate = 2.0f * position / ucl::Convert<float>(extent - 1) - 1.0f;
      }
      float weight = args.theta.Read(0, 0, coefficient / 4)[coefficient % 4];
      value += weight * coordinate;
      ++coefficient;
    }
    result[lane] = value + args.theta.Read(0, 0, coefficient / 4)[coefficient % 4];
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
