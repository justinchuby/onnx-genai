//! FP32 RoiAlign with GPU interpolation and reduction.

use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType,
    roi_align::{Pool, RoiAlign},
};

use super::{
    Backend, DeviceGraph, diagnostic,
    region::builder::{Api, Builder, word_grid},
};
use std::ptr::NonNull;

pub(super) enum RoiPoolKind {
    AlignAverage,
    AlignMax,
    MaxRoiPool,
}

pub(super) fn prepare(spec: RoiAlign, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(RoiAlignKernel {
        spec,
        backend,
        compiled: Mutex::new(None),
    })
}

struct RoiAlignKernel {
    spec: RoiAlign,
    backend: Arc<Backend>,
    compiled: Mutex<Option<([i32; 5], DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift RoiAlign: {reason}"))
}

fn checked_count(shape: &[usize], name: &str) -> Result<i32> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |count, &extent| count.checked_mul(extent))
        .filter(|&count| count <= (i32::MAX - 3) as usize)
        .map(|count| count as i32)
        .ok_or_else(|| failure(format_args!("{name} exceeds the GPU index range")))
}

impl RoiAlignKernel {
    fn metadata(&self, rois: &TensorView, indices: &TensorView, batch: usize) -> Result<Vec<i32>> {
        let spec = self.spec;
        let mut metadata = Vec::with_capacity(rois.shape[0] * 8);
        let scale = f64::from(spec.spatial_scale);
        let shift = if spec.half_pixel { 0.5 } else { 0.0 };
        for r in 0..rois.shape[0] {
            // SAFETY: the validated dense inputs contain one INT64 and four FP32 values per ROI.
            let (index, coords) = unsafe {
                (
                    indices.data_ptr::<i64>().add(r).read_unaligned(),
                    std::array::from_fn::<_, 4, _>(|j| {
                        rois.data_ptr::<f32>().add(r * 4 + j).read_unaligned()
                    }),
                )
            };
            let batch_index = usize::try_from(index)
                .ok()
                .filter(|&index| index < batch)
                .ok_or_else(|| {
                    failure(format_args!(
                        "batch_indices[{r}] is {index}; use an index in [0, {batch})"
                    ))
                })?;
            let scaled = coords.map(|value| f64::from(value) * scale - shift);
            let [x0, y0, x1, y1] = scaled;
            if scaled.iter().any(|&value| !(value as f32).is_finite()) {
                return Err(failure(format_args!(
                    "rois[{r}] has non-finite or non-FP32 scaled coordinates"
                )));
            }
            let axis = |start: f64, end: f64, bins: usize| -> Result<(f32, i32)> {
                let mut extent = end - start;
                if !spec.half_pixel {
                    extent = extent.max(1.0);
                }
                let bin = extent / bins as f64;
                let count = if spec.sampling_ratio == 0 {
                    bin.ceil().max(0.0)
                } else {
                    spec.sampling_ratio as f64
                };
                if !(bin as f32).is_finite() || count > f64::from(i32::MAX) {
                    return Err(failure(format_args!(
                        "rois[{r}] exceeds the GPU sampling range; reduce its extent or sampling_ratio"
                    )));
                }
                Ok((bin as f32, count as i32))
            };
            let (bin_x, nx) = axis(x0, x1, spec.output_width)?;
            let (bin_y, ny) = axis(y0, y1, spec.output_height)?;
            if nx.checked_mul(ny).is_none() {
                return Err(failure(format_args!(
                    "rois[{r}] sampling grid {ny}×{nx} exceeds GPU index limits"
                )));
            }
            metadata.extend([
                (x0 as f32).to_bits() as i32,
                (y0 as f32).to_bits() as i32,
                bin_x.to_bits() as i32,
                bin_y.to_bits() as i32,
                batch_index as i32,
                nx,
                ny,
                0,
            ]);
        }
        Ok(metadata)
    }
}

impl Kernel for RoiAlignKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([x, rois, indices], [output]) = (inputs, outputs) else {
            return Err(failure("expected X, rois, batch_indices, and one output"));
        };
        RoiAlign::validate_shapes(Some(x.shape), Some(rois.shape), Some(indices.shape), |&n| {
            Some(n)
        })
        .map_err(EpError::KernelFailed)?;
        if [x.dtype, rois.dtype, indices.dtype]
            != [DataType::Float32, DataType::Float32, DataType::Int64]
            || inputs.iter().any(|input| {
                input.is_absent() || !input.is_contiguous() || !input.device.is_host_accessible()
            })
            || output.dtype != DataType::Float32
            || output.is_absent()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "expected dense host FP32 X, rois and output, and INT64 batch_indices",
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        output.validate()?;
        let [batch, channels, height, width] =
            <[usize; 4]>::try_from(x.shape).expect("validated rank");
        let count = rois.shape[0];
        let expected = [
            count,
            channels,
            self.spec.output_height,
            self.spec.output_width,
        ];
        if output.shape != expected {
            return Err(failure(format_args!(
                "output shape {:?}, expected {expected:?}",
                output.shape
            )));
        }
        if count == 0 {
            return Ok(());
        }
        checked_count(&[count, 8], "ROI metadata")?;
        checked_count(x.shape, "X")?;
        let output_count = checked_count(output.shape, "output")?;
        let geometry: [i32; 5] =
            [batch, channels, height, width, count].map(|value| i32::try_from(value).unwrap_or(-1));
        if geometry.contains(&-1) {
            return Err(failure("an extent exceeds the GPU index range"));
        }
        let metadata = self.metadata(rois, indices, batch)?;
        if output_count == 0 {
            return Ok(());
        }
        let mut error = [0; 1024];
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                let kind = match self.spec.pool {
                    Pool::Average => RoiPoolKind::AlignAverage,
                    Pool::Max => RoiPoolKind::AlignMax,
                };
                let handle = compile(
                    &self.backend.builder_api,
                    geometry,
                    [
                        self.spec.output_height as i32,
                        self.spec.output_width as i32,
                    ],
                    kind,
                    output_count,
                )?;
                &compiled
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
        // Empty feature planes produce zero and never read the dummy input.
        let dummy = 0.0f32;
        let source = if height == 0 || width == 0 {
            &raw const dummy
        } else {
            x.data_ptr::<f32>()
        };
        let destination = output.data_ptr_mut::<f32>();
        if !source.is_aligned() || !destination.is_aligned() {
            return Err(failure(
                "FP32 input/output buffers must be naturally aligned",
            ));
        }
        // SAFETY: all pointers span the compiled ports and remain live during the synchronous call.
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
            return Err(diagnostic("execute RoiAlign", &error));
        }
        Ok(())
    }
}

pub(super) fn compile(
    api: &Api,
    [batch, channels, height, width, rois]: [i32; 5],
    [out_h, out_w]: [i32; 2],
    kind: RoiPoolKind,
    output: i32,
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let count = |extents: &[i32]| {
        extents
            .iter()
            .try_fold(1i32, |count, &extent| count.checked_mul(extent))
            .filter(|&count| (1..=i32::MAX - 3).contains(&count))
            .ok_or_else(|| failure("ROI graph exceeds the GPU index range"))
    };
    let inputs = if height == 0 || width == 0 {
        1
    } else {
        count(&[batch, channels, height, width])?
    };
    let integer_bins = matches!(kind, RoiPoolKind::MaxRoiPool);
    let bins = if integer_bins {
        out_h
            .checked_add(out_w)
            .ok_or_else(|| failure("too many bins per ROI"))?
    } else {
        2
    };
    let metadata = count(&[rois, bins, 4])?;
    let grid = word_grid(output as usize);
    let pooling = if integer_bins { MAX_POOL } else { ALIGN };
    let source = [START, pooling, END].concat();
    let source = [
        ("args.channels", channels),
        ("args.height", height),
        ("args.width", width),
        ("args.out_h", out_h),
        ("args.out_w", out_w),
        (
            "args.max_pool",
            i32::from(matches!(kind, RoiPoolKind::AlignMax)),
        ),
        ("args.grid_x", grid[0]),
        ("args.grid_y", grid[1]),
    ]
    .into_iter()
    .fold(source, |text, (token, value)| {
        text.replace(token, &value.to_string())
    });
    let mut builder = Builder::new(api)?;
    let data = builder.float_input([1, 1, 1, inputs])?;
    let boxes = builder.word_input([1, 1, 1, metadata])?;
    let output = builder.named_shader_grid(
        [(c"data", data), (c"boxes", boxes)],
        [1, 1, 1, output],
        Some(grid),
        &source,
    )?;
    builder.finish(&[output])
}

const START: &str = r#"
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= args.grid_x || gy >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + gy) * args.grid_x + gx;
  if (slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels() || args.height == 0 || args.width == 0) continue;
    int px = index % args.out_w;
    index /= args.out_w;
    int py = index % args.out_h;
    index /= args.out_h;
    int channel = index % args.channels;
    int roi = index / args.channels;
"#;

const MAX_POOL: &str = r#"
    int bin_base = roi * (args.out_h + args.out_w);
    int4 rows = args.boxes.Read(0, 0, bin_base + py);
    int4 cols = args.boxes.Read(0, 0, bin_base + args.out_h + px);
    if (rows.x >= rows.y || cols.x >= cols.y) continue;
    int base = ((rows.z * args.channels + channel) * args.height) * args.width;
    float best = ucl::Reinterpret<int, float>(rows.w);
    for (int iy = rows.x; iy < rows.y; ++iy) {
      for (int ix = cols.x; ix < cols.y; ++ix) {
        int offset = base + iy * args.width + ix;
        float value = args.data.Read(0, 0, offset / 4)[offset % 4];
        if (value > best) best = value;
      }
    }
    result[lane] = best;
"#;

const ALIGN: &str = r#"
    int4 bounds = args.boxes.Read(0, 0, 2 * roi);
    int4 sampling = args.boxes.Read(0, 0, 2 * roi + 1);
    int nx = sampling.y;
    int ny = sampling.z;
    if (nx == 0 || ny == 0) continue;
    float bin_x = ucl::Reinterpret<int, float>(bounds.z);
    float bin_y = ucl::Reinterpret<int, float>(bounds.w);
    float origin_x = ucl::Reinterpret<int, float>(bounds.x) + ucl::Convert<float>(px) * bin_x;
    float origin_y = ucl::Reinterpret<int, float>(bounds.y) + ucl::Convert<float>(py) * bin_y;
    int base = ((sampling.x * args.channels + channel) * args.height) * args.width;
    float sum = 0.0f;
    for (int iy = 0; iy < ny; ++iy) {
      float sy = origin_y + ((ucl::Convert<float>(iy) + 0.5f) / ucl::Convert<float>(ny)) * bin_y;
      for (int ix = 0; ix < nx; ++ix) {
        float sx = origin_x + ((ucl::Convert<float>(ix) + 0.5f) / ucl::Convert<float>(nx)) * bin_x;
        float sampled_value = 0.0f;
        if (sy >= -1.0f && sy <= ucl::Convert<float>(args.height) &&
            sx >= -1.0f && sx <= ucl::Convert<float>(args.width)) {
          float y = clamp(sy, 0.0f, ucl::Convert<float>(args.height - 1));
          float x = clamp(sx, 0.0f, ucl::Convert<float>(args.width - 1));
          int yl = args.height - 1;
          int xl = args.width - 1;
          if (y < 2147483648.0f) yl = min(yl, ucl::Convert<int>(y));
          if (x < 2147483648.0f) xl = min(xl, ucl::Convert<int>(x));
          int yh = min(yl + 1, args.height - 1);
          int xh = min(xl + 1, args.width - 1);
          float ly = y - ucl::Convert<float>(yl);
          float lx = x - ucl::Convert<float>(xl);
          float hy = 1.0f - ly;
          float hx = 1.0f - lx;
          int a = base + yl * args.width + xl;
          int b = base + yl * args.width + xh;
          int c = base + yh * args.width + xl;
          int d = base + yh * args.width + xh;
          float va = hy * hx * args.data.Read(0, 0, a / 4)[a % 4];
          float vb = hy * lx * args.data.Read(0, 0, b / 4)[b % 4];
          float vc = ly * hx * args.data.Read(0, 0, c / 4)[c % 4];
          float vd = ly * lx * args.data.Read(0, 0, d / 4)[d % 4];
          sampled_value = va + vb + vc + vd;
          if (args.max_pool != 0) {
            sampled_value = va;
            if (vb > sampled_value) sampled_value = vb;
            if (vc > sampled_value) sampled_value = vc;
            if (vd > sampled_value) sampled_value = vd;
          }
        } else {
          sampled_value = 0.0f * args.data.Read(0, 0, base / 4)[base % 4];
        }
        if (args.max_pool == 0) {
          sum += sampled_value;
        } else if ((iy == 0 && ix == 0) || sampled_value > sum) {
          sum = sampled_value;
        }
      }
    }
    if (args.max_pool == 0) {
      sum /= ucl::Convert<float>(nx) * ucl::Convert<float>(ny);
    }
    result[lane] = sum;
"#;

const END: &str = r#"
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
