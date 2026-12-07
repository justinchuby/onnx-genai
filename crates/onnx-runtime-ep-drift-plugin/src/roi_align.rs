//! FP32 RoiAlign with GPU interpolation and reduction.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType,
    roi_align::{Pool, RoiAlign},
};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, i32, i32, i32, i32, *mut c_char, usize) -> *mut c_void;

#[repr(i32)]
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
                // SAFETY: the input/output extents and metadata were checked against the ABI.
                let handle = unsafe {
                    (self.backend.compile_roi_pool)(
                        geometry.as_ptr(),
                        self.spec.output_height as i32,
                        self.spec.output_width as i32,
                        match self.spec.pool {
                            Pool::Average => RoiPoolKind::AlignAverage,
                            Pool::Max => RoiPoolKind::AlignMax,
                        } as i32,
                        output_count,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &compiled
                    .insert((
                        geometry,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile RoiAlign", &error))?,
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
