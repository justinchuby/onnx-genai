//! MaxRoiPool with exact integer bin edges and GPU reduction.

use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, max_roi_pool::Attributes};

use super::{Backend, DeviceGraph, diagnostic, roi_align::RoiPoolKind};

pub(super) fn prepare(attrs: Attributes, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(MaxRoiPool {
        attrs,
        backend,
        compiled: Mutex::new(None),
    })
}

struct MaxRoiPool {
    attrs: Attributes,
    backend: Arc<Backend>,
    compiled: Mutex<Option<([i32; 5], DeviceGraph)>>,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift MaxRoiPool: {reason}"))
}

fn gpu_count(shape: &[usize], name: &str) -> Result<i32> {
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

impl Kernel for MaxRoiPool {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([x, rois], [output]) = (inputs, outputs) else {
            return Err(failure("expected feature map, ROIs and one output"));
        };
        let expected = self
            .attrs
            .output_shape(x.shape, rois.shape)
            .map_err(EpError::KernelFailed)?;
        if output.shape != expected {
            return Err(failure(format_args!(
                "output shape {:?}, expected {expected:?}",
                output.shape
            )));
        }
        if inputs.iter().any(|input| {
            input.dtype != DataType::Float32
                || input.is_absent()
                || !input.is_contiguous()
                || !input.device.is_host_accessible()
        }) || output.dtype != DataType::Float32
            || output.is_absent()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "expected dense host FP32 feature map, ROIs and output",
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        output.validate()?;
        let output_count = gpu_count(&expected, "output")?;
        if output_count == 0 {
            return Ok(());
        }

        let [batch, channels, height, width] =
            <[usize; 4]>::try_from(x.shape).expect("validated rank");
        let [count, _, pooled_height, pooled_width] = expected;
        gpu_count(x.shape, "feature map")?;
        let words = gpu_count(&[count, pooled_height + pooled_width, 4], "bin table")?;
        let geometry =
            [batch, channels, height, width, count].map(|n| i32::try_from(n).unwrap_or(-1));
        if geometry.contains(&-1) {
            return Err(failure("feature or ROI extent exceeds the GPU index range"));
        }

        let mut metadata = Vec::with_capacity(words as usize);
        for r in 0..count {
            // SAFETY: ROI shape and dense allocation were validated above.
            let roi = unsafe {
                std::array::from_fn::<_, 5, _>(|i| {
                    rois.data_ptr::<f32>().add(r * 5 + i).read_unaligned()
                })
            };
            let batch_id = f64::from(roi[0]);
            if !batch_id.is_finite()
                || batch_id < 0.0
                || batch_id.fract() != 0.0
                || batch_id >= batch as f64
            {
                return Err(failure(format_args!(
                    "rois[{r}] batch_id {batch_id} must be an integer in [0, {batch})"
                )));
            }
            let mut corners = [0i64; 4];
            for (axis, (corner, coordinate)) in corners.iter_mut().zip(&roi[1..]).enumerate() {
                let rounded = f64::from(*coordinate * self.attrs.spatial_scale).round();
                if !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&rounded) {
                    return Err(failure(format_args!(
                        "rois[{r}] coordinate {axis} must round to a finite signed 32-bit index after scaling"
                    )));
                }
                *corner = rounded as i64;
            }
            let [x0, y0, x1, y1] = corners;
            for (start, end, pooled, limit) in [
                (y0, y1, pooled_height, height),
                (x0, x1, pooled_width, width),
            ] {
                let pooled = pooled as i64;
                let extent = (end - start + 1).max(1);
                let clip = |edge: i64| (start + edge).clamp(0, limit as i64) as i32;
                // i64 is sufficient for a full signed 32-bit inclusive extent times an i32 bin index.
                for bin in 0..pooled {
                    let low = clip(bin * extent / pooled);
                    let high = clip(((bin + 1) * extent + pooled - 1) / pooled);
                    metadata.extend([low, high, batch_id as i32, 0]);
                }
            }
        }

        let mut error = [0; 1024];
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                // SAFETY: feature, output and table extents satisfy the shared ROI GPU ABI.
                let handle = unsafe {
                    (self.backend.compile_roi_pool)(
                        geometry.as_ptr(),
                        pooled_height as i32,
                        pooled_width as i32,
                        RoiPoolKind::MaxRoiPool as i32,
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
                                .ok_or_else(|| diagnostic("compile MaxRoiPool", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let zero = 0.0f32;
        let source = if height == 0 || width == 0 {
            &raw const zero
        } else {
            x.data_ptr::<f32>()
        };
        let destination = output.data_ptr_mut::<f32>();
        if !source.is_aligned() || !destination.is_aligned() {
            return Err(failure(
                "FP32 input/output buffers must be naturally aligned",
            ));
        }
        // SAFETY: all buffers span the compiled ports and stay live through synchronous completion.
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
            return Err(diagnostic("execute MaxRoiPool", &error));
        }
        Ok(())
    }
}
