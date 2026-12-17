use std::borrow::Cow;
use std::mem::MaybeUninit;
use std::ops::Range;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::max_roi_pool::{Attributes, validate_types};
use onnx_runtime_ir::{DataType, Node};

use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    to_dense_f32_widen, validate_host_output, write_dense,
};

const OP: &str = "MaxRoiPool";
const MIN_PARALLEL_MAXROIPOOL_ELEMS: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const MAXROIPOOL_TASK_WORK_ELEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

pub struct Factory(pub u64);

struct MaxRoiPool {
    attrs: Attributes,
    version: u64,
}

fn fail(detail: String) -> EpError {
    EpError::KernelFailed(format!("{OP}: {detail}"))
}

impl KernelFactory for Factory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[onnx_runtime_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        onnx_runtime_ir::max_roi_pool::validate_claim(node, opset, shapes, input_dtypes)
            .err()
            .map(|reason| format!("{OP}: {reason}"))
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(MaxRoiPool {
            attrs: Attributes::parse(node).map_err(fail)?,
            version: self.0,
        }))
    }
}

// Exact floor/ceil of the rational bin edges, followed by clipping. The
// inclusive extent is at most 2^32 and the bin index at most i32::MAX.
fn bin(start: i64, end: i64, index: i64, pooled: i64, limit: usize) -> Range<usize> {
    let extent = (end - start + 1).max(1);
    let clip = |edge: i64| ((start + edge).max(0) as usize).min(limit);
    clip(index * extent / pooled)..clip(((index + 1) * extent + pooled - 1) / pooled)
}

#[derive(Clone, Copy)]
struct ParsedRoi {
    batch: usize,
    x1: i64,
    y1: i64,
    x2: i64,
    y2: i64,
}

fn parse_rois<T: Copy>(
    rois: &[T],
    batches: usize,
    spatial_scale: f32,
    scale: impl Fn(T, f32) -> f64,
) -> Result<Vec<ParsedRoi>> {
    let mut parsed = Vec::with_capacity(rois.len() / 5);
    for (r, roi) in rois.chunks_exact(5).enumerate() {
        let batch = scale(roi[0], 1.0);
        if !batch.is_finite() || batch < 0.0 || batch.fract() != 0.0 || batch >= batches as f64 {
            return Err(fail(format!(
                "rois row {r} batch_id {batch} must be an integer in [0,{batches})"
            )));
        }
        let mut corners = [0i64; 4];
        for (dst, (&v, name)) in corners
            .iter_mut()
            .zip(roi[1..].iter().zip(["x1", "y1", "x2", "y2"]))
        {
            let rounded = scale(v, spatial_scale).round();
            if !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&rounded) {
                return Err(fail(format!(
                    "rois row {r} {name} must have a finite scaled and rounded coordinate in the signed 32-bit range"
                )));
            }
            *dst = rounded as i64;
        }
        parsed.push(ParsedRoi {
            batch: batch as usize,
            x1: corners[0],
            y1: corners[1],
            x2: corners[2],
            y2: corners[3],
        });
    }
    Ok(parsed)
}

impl MaxRoiPool {
    #[allow(clippy::too_many_arguments)]
    fn execute_typed<T, OutT>(
        &self,
        x_view: &TensorView,
        y: &mut TensorMut,
        parsed_rois: &[ParsedRoi],
        out_len: usize,
        neg_inf: T,
        load_x: impl for<'a> FnOnce(&'a TensorView<'_>) -> Result<Cow<'a, [T]>>,
        narrow: impl Copy + Fn(T) -> OutT + Sync,
    ) -> Result<()>
    where
        T: Copy + Send + Sync + PartialOrd + Default,
        OutT: NumericElem + Copy + Send + Sync,
    {
        let [_, channels, height, width] =
            [x_view.shape[0], x_view.shape[1], x_view.shape[2], x_view.shape[3]];
        let [ph, pw] = self.attrs.pooled;
        let out_plane = (ph as usize) * (pw as usize);
        let total_planes = parsed_rois.len() * channels;

        let mut staged: Vec<OutT> = Vec::new();
        let direct;
        {
            let x_cow = load_x(x_view)?;
            let src_range = match &x_cow {
                Cow::Borrowed(s) => Some(slice_byte_range(s)),
                Cow::Owned(_) => None,
            };
            direct = output_direct_write_eligible_typed::<OutT>(y, out_len, src_range.as_slice());

            let fill = |dst_all: &mut [MaybeUninit<OutT>]| {
                if height == 0 || width == 0 {
                    let zero = narrow(T::default());
                    for slot in dst_all.iter_mut() {
                        slot.write(zero);
                    }
                    return;
                }
                let x: &[T] = &x_cow;
                let run_plane = |flat_plane: usize, dst: &mut [MaybeUninit<OutT>]| {
                    let r = flat_plane / channels;
                    let channel = flat_plane % channels;
                    let roi = parsed_rois[r];
                    let ch_base = (roi.batch * channels + channel) * height;
                    let mut slot = 0usize;
                    for iy in 0..ph {
                        let rows = bin(roi.y1, roi.y2, iy, ph, height);
                        for ix in 0..pw {
                            let columns = bin(roi.x1, roi.x2, ix, pw, width);
                            if rows.is_empty() || columns.is_empty() {
                                dst[slot].write(narrow(T::default()));
                                slot += 1;
                                continue;
                            }
                            let mut best = neg_inf;
                            for y_idx in rows.clone() {
                                let row = (ch_base + y_idx) * width;
                                for &value in &x[row + columns.start..row + columns.end] {
                                    if value > best {
                                        best = value;
                                    }
                                }
                            }
                            dst[slot].write(narrow(best));
                            slot += 1;
                        }
                    }
                };

                if total_planes >= 2
                    && out_len >= MIN_PARALLEL_MAXROIPOOL_ELEMS
                    && crate::task_runtime::caller_has_standard_fp_mode()
                {
                    let min_planes =
                        (MAXROIPOOL_TASK_WORK_ELEMS / out_plane.max(1)).clamp(1, total_planes);
                    if total_planes / min_planes >= 2 {
                        crate::task_runtime::chunk_runs_mut(
                            dst_all,
                            out_plane,
                            min_planes,
                            |start_p, run| {
                                let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                                for (local_p, dst) in run.chunks_exact_mut(out_plane).enumerate() {
                                    run_plane(start_p + local_p, dst);
                                }
                            },
                        );
                        return;
                    }
                }
                for (p, dst) in dst_all.chunks_exact_mut(out_plane).enumerate() {
                    run_plane(p, dst);
                }
            };

            if direct {
                // SAFETY: `output_direct_write_eligible_typed` proved aligned,
                // contiguous host storage of `out_len` `OutT`s disjoint from `x_cow`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(y.data_ptr_mut::<MaybeUninit<OutT>>(), out_len)
                };
                fill(dst);
            } else {
                staged.try_reserve_exact(out_len).map_err(|_| {
                    fail(format!(
                        "failed to allocate {out_len} output elements; reduce dimensions"
                    ))
                })?;
                fill(&mut staged.spare_capacity_mut()[..out_len]);
                // SAFETY: `fill` initializes every element in `0..out_len`.
                unsafe { staged.set_len(out_len) };
            }
        }
        if direct {
            return Ok(());
        }
        write_dense(y, &staged)
    }
}

impl Kernel for MaxRoiPool {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([x, rois], [y]) = (inputs, outputs) else {
            return Err(fail(
                "expected two inputs X and rois and one output Y".into(),
            ));
        };
        for (slot, input) in inputs.iter().enumerate() {
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "{OP}: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        input.device
                    ),
                });
            }
        }
        validate_host_output(OP, y)?;
        validate_types(
            self.version,
            [Some(x.dtype), Some(rois.dtype), Some(y.dtype)],
        )
        .map_err(fail)?;
        let shape = self.attrs.output_shape(x.shape, rois.shape).map_err(fail)?;
        if y.shape != shape {
            return Err(fail(format!("Y shape {:?}, expected {shape:?}", y.shape)));
        }
        if shape.contains(&0) {
            return Ok(());
        }
        let out_len = onnx_runtime_ir::checked_numel(&shape)
            .ok_or_else(|| fail("output element count overflows usize".into()))?;
        let batches = x.shape[0];
        let parsed_rois = if rois.dtype == DataType::Float64 {
            let rois_cow = to_dense_borrowed::<f64>(OP, rois)?;
            parse_rois(&rois_cow, batches, self.attrs.spatial_scale, |v, s| {
                v * f64::from(s)
            })?
        } else {
            let rois_cow = to_dense_f32_widen(OP, rois)?;
            parse_rois(&rois_cow, batches, self.attrs.spatial_scale, |v, s| {
                f64::from(v * s)
            })?
        };

        match x.dtype {
            DataType::Float64 => self.execute_typed::<f64, f64>(
                x,
                y,
                &parsed_rois,
                out_len,
                f64::NEG_INFINITY,
                |v| to_dense_borrowed::<f64>(OP, v),
                |v| v,
            ),
            DataType::Float32 => self.execute_typed::<f32, f32>(
                x,
                y,
                &parsed_rois,
                out_len,
                f32::NEG_INFINITY,
                |v| to_dense_borrowed::<f32>(OP, v),
                |v| v,
            ),
            DataType::Float16 => self.execute_typed::<f32, half::f16>(
                x,
                y,
                &parsed_rois,
                out_len,
                f32::NEG_INFINITY,
                |v| to_dense_f32_widen(OP, v),
                half::f16::from_f32,
            ),
            DataType::BFloat16 => self.execute_typed::<f32, half::bf16>(
                x,
                y,
                &parsed_rois,
                out_len,
                f32::NEG_INFINITY,
                |v| to_dense_f32_widen(OP, v),
                half::bf16::from_f32,
            ),
            other => Err(fail(format!("unsupported dtype {other:?}"))),
        }
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        input_idx < 2
    }
}
