use std::borrow::Cow;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    roi_align::{Pool, RoiAlign},
};

use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense, to_dense_borrowed,
    to_dense_f32_widen, validate_host_output, write_dense,
};

const MIN_PARALLEL_ROIALIGN_WORK: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const ROIALIGN_TASK_WORK_ITEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

#[cfg(test)]
static PARALLEL_ROIALIGN_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_roialign_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_ROIALIGN_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

pub(super) struct Factory(pub u64);

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Native(
            RoiAlign::parse(node, self.0).map_err(EpError::KernelFailed)?,
        )))
    }
}

struct Native(RoiAlign);

#[derive(Clone, Copy)]
struct ResolvedRoi {
    batch: usize,
    x0: f64,
    y0: f64,
    bin_x: f64,
    bin_y: f64,
    nx: i64,
    ny: i64,
}

fn load_f64_values<'a>(view: &'a TensorView<'_>) -> Result<Cow<'a, [f64]>> {
    if view.dtype == DataType::Float64 {
        to_dense_borrowed::<f64>("RoiAlign", view)
    } else {
        Ok(Cow::Owned(
            to_dense_f32_widen("RoiAlign", view)?
                .iter()
                .map(|&v| f64::from(v))
                .collect(),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_roi_align_typed<OutT>(
    params: RoiAlign,
    x_view: &TensorView,
    y: &mut TensorMut,
    resolved_rois: &[ResolvedRoi],
    channels: usize,
    height: usize,
    width: usize,
    out_len: usize,
    narrow: impl Copy + Fn(f64) -> OutT + Sync,
) -> Result<()>
where
    OutT: NumericElem + Copy + Send + Sync,
{
    let out_plane = params.output_height * params.output_width;
    let total_planes = resolved_rois.len() * channels;
    let mut staged: Vec<OutT> = Vec::new();
    let direct;
    {
        let x_cow = load_f64_values(x_view)?;
        let src_range = match &x_cow {
            Cow::Borrowed(s) => Some(slice_byte_range(s)),
            Cow::Owned(_) => None,
        };
        direct = output_direct_write_eligible_typed::<OutT>(y, out_len, src_range.as_slice());

        let fill = |dst_all: &mut [MaybeUninit<OutT>]| {
            if height == 0 || width == 0 {
                let zero = narrow(0.0);
                for slot in dst_all.iter_mut() {
                    slot.write(zero);
                }
                return;
            }
            let x: &[f64] = &x_cow;
            let run_plane = |flat_plane: usize, dst: &mut [MaybeUninit<OutT>]| {
                let r = flat_plane / channels;
                let c = flat_plane % channels;
                let roi = resolved_rois[r];
                let base = (roi.batch * channels + c) * height * width;
                let plane = &x[base..base + height * width];
                let mut slot = 0usize;
                for ph in 0..params.output_height {
                    for pw in 0..params.output_width {
                        let mut accum = 0.0;
                        if roi.nx != 0 && roi.ny != 0 {
                            for iy in 0..roi.ny {
                                let sy = roi.y0
                                    + ph as f64 * roi.bin_y
                                    + (iy as f64 + 0.5) * roi.bin_y / roi.ny as f64;
                                for ix in 0..roi.nx {
                                    let sx = roi.x0
                                        + pw as f64 * roi.bin_x
                                        + (ix as f64 + 0.5) * roi.bin_x / roi.nx as f64;
                                    let val = sample(plane, height, width, sy, sx, params.pool);
                                    if params.pool == Pool::Average {
                                        accum += val;
                                    } else if (iy == 0 && ix == 0) || val > accum {
                                        accum = val;
                                    }
                                }
                            }
                            if params.pool == Pool::Average {
                                accum /= roi.nx as f64 * roi.ny as f64;
                            }
                        }
                        dst[slot].write(narrow(accum));
                        slot += 1;
                    }
                }
            };

            if total_planes >= 2
                && out_len >= MIN_PARALLEL_ROIALIGN_WORK
                && crate::task_runtime::caller_has_standard_fp_mode()
            {
                let min_planes =
                    (ROIALIGN_TASK_WORK_ITEMS / out_plane.max(1)).clamp(1, total_planes);
                if total_planes / min_planes >= 2 {
                    let backend = crate::task_runtime::chunk_runs_mut(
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
                    record_parallel_roialign_dispatch(backend);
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
                EpError::KernelFailed(format!(
                    "RoiAlign: failed to allocate {out_len} output elements; reduce dimensions"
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

impl Kernel for Native {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [x, rois, indices] = inputs else {
            return Err(EpError::KernelFailed(
                "RoiAlign requires X, rois and batch_indices".into(),
            ));
        };
        let [y] = outputs else {
            return Err(EpError::KernelFailed("RoiAlign requires one output".into()));
        };
        for (slot, input) in inputs.iter().enumerate() {
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "RoiAlign: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        input.device
                    ),
                });
            }
        }
        validate_host_output("RoiAlign", y)?;
        let params = self.0;
        params
            .validate_dtypes(Some(x.dtype), Some(rois.dtype), Some(indices.dtype))
            .map_err(EpError::KernelFailed)?;
        RoiAlign::validate_shapes(Some(x.shape), Some(rois.shape), Some(indices.shape), |&n| {
            Some(n)
        })
        .map_err(EpError::KernelFailed)?;
        let [n, channels, height, width] = <[usize; 4]>::try_from(x.shape).expect("validated rank");
        let expected = [
            rois.shape[0],
            channels,
            params.output_height,
            params.output_width,
        ];
        if y.shape != expected || y.dtype != x.dtype {
            return Err(EpError::KernelFailed(format!(
                "RoiAlign Y has shape {:?} and dtype {:?}; expected {expected:?} and {:?}",
                y.shape, y.dtype, x.dtype
            )));
        }

        // Pre-validate every ROI's batch index and sampling grid before any output write.
        let batch = to_dense::<i64>(indices)?;
        let rois_f64 = load_f64_values(rois)?;
        let mut resolved = Vec::with_capacity(rois.shape[0]);
        let scale = f64::from(params.spatial_scale);
        let shift = if params.half_pixel { 0.5 } else { 0.0 };
        for (r, (coords, batch_id)) in rois_f64.chunks_exact(4).zip(batch).enumerate() {
            let b = usize::try_from(batch_id)
                .ok()
                .filter(|&b| b < n)
                .ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "RoiAlign batch_indices[{r}] is {batch_id}; use an index in [0, {n})"
                    ))
                })?;
            let [x0, y0, x1, y1] = <[f64; 4]>::try_from(coords)
                .expect("four coordinates")
                .map(|v| v * scale - shift);
            let axis = |start: f64, end: f64, bins| -> Option<_> {
                let mut extent = end - start;
                if !extent.is_finite() {
                    return None;
                }
                if !params.half_pixel {
                    extent = extent.max(1.0);
                }
                let bin = extent / bins as f64;
                let samples = if params.sampling_ratio > 0 {
                    params.sampling_ratio
                } else {
                    let samples = bin.ceil().max(0.0);
                    if samples >= i64::MAX as f64 {
                        return None;
                    }
                    samples as i64
                };
                Some((bin, samples))
            };
            let ((bin_x, nx), (bin_y, ny)) = axis(x0, x1, params.output_width)
                .zip(axis(y0, y1, params.output_height))
                .ok_or_else(|| EpError::KernelFailed(format!(
                    "RoiAlign rois[{r}] has non-finite scaled coordinates or an unrepresentable adaptive sampling grid; check rois and spatial_scale"
                )))?;
            resolved.push(ResolvedRoi {
                batch: b,
                x0,
                y0,
                bin_x,
                bin_y,
                nx,
                ny,
            });
        }
        drop(rois_f64);

        if expected.contains(&0) {
            return Ok(());
        }
        let out_len = onnx_runtime_ir::checked_numel(&expected).ok_or_else(|| {
            EpError::KernelFailed("RoiAlign: output element count overflows usize".into())
        })?;

        match y.dtype {
            DataType::Float64 => execute_roi_align_typed::<f64>(
                params, x, y, &resolved, channels, height, width, out_len, |v| v,
            ),
            DataType::Float32 => execute_roi_align_typed::<f32>(
                params,
                x,
                y,
                &resolved,
                channels,
                height,
                width,
                out_len,
                |v| v as f32,
            ),
            DataType::Float16 => execute_roi_align_typed::<half::f16>(
                params,
                x,
                y,
                &resolved,
                channels,
                height,
                width,
                out_len,
                |v| half::f16::from_f32(v as f32),
            ),
            DataType::BFloat16 => execute_roi_align_typed::<half::bf16>(
                params,
                x,
                y,
                &resolved,
                channels,
                height,
                width,
                out_len,
                |v| half::bf16::from_f32(v as f32),
            ),
            other => Err(EpError::KernelFailed(format!(
                "RoiAlign: unsupported dtype {other:?}"
            ))),
        }
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        input_idx < 3
    }
}

fn sample(plane: &[f64], height: usize, width: usize, y: f64, x: f64, pool: Pool) -> f64 {
    if height == 0 || width == 0 {
        return 0.0;
    }
    if !(-1.0..=height as f64).contains(&y) || !(-1.0..=width as f64).contains(&x) {
        // Pinned ONNX uses zero weights and corner index zero for padding.
        return 0.0 * plane[0];
    }
    let y = y.clamp(0.0, (height - 1) as f64);
    let x = x.clamp(0.0, (width - 1) as f64);
    let (yl, xl) = (y as usize, x as usize);
    let (yh, xh) = ((yl + 1).min(height - 1), (xl + 1).min(width - 1));
    let (ly, lx) = (y - yl as f64, x - xl as f64);
    let (hy, hx) = (1.0 - ly, 1.0 - lx);
    let terms = [
        (hy * hx) * plane[yl * width + xl],
        (hy * lx) * plane[yl * width + xh],
        (ly * hx) * plane[yh * width + xl],
        (ly * lx) * plane[yh * width + xh],
    ];
    match pool {
        Pool::Average => terms.into_iter().sum(),
        // The pinned ONNX reference takes the maximum of the weighted corners.
        Pool::Max => terms
            .into_iter()
            .reduce(|a, b| if b > a { b } else { a })
            .expect("four corners"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
    use std::sync::atomic::Ordering;

    #[test]
    fn roi_align_parallel_direct_write_aliased_and_miri() {
        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel RoiAlign Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        use onnx_runtime_ir::{Attribute, NodeId, ValueId};
        let mut node = Node::new(
            NodeId(0),
            "RoiAlign",
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            vec![ValueId(3)],
        );
        node.attributes
            .insert("output_height".into(), Attribute::Int(2));
        node.attributes
            .insert("output_width".into(), Attribute::Int(2));
        node.attributes
            .insert("sampling_ratio".into(), Attribute::Int(2));
        let kernel = Factory(16).create(&node, &[]).unwrap();

        // 1. Reject non-host devices cleanly.
        let gpu_x = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[1, 1, 4, 4],
            &[16, 16, 4, 1],
            DeviceId::cuda(0),
        );
        let r1 = Owned::f32(&[1, 4], &[0., 0., 3., 3.]);
        let bi1 = Owned::i64(&[1], &[0]);
        let mut y1 = Owned::zeros_f32(&[1, 1, 2, 2]);
        assert!(
            kernel
                .execute(&[gpu_x, r1.view(), bi1.view()], &mut [y1.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("non-host")
        );

        // 2. Parallel direct-write into uninitialized MaybeUninit<f32>.
        let (num_rois, channels) = if cfg!(miri) { (4, 4) } else { (64, 64) };
        let x_data: Vec<f32> = (0..channels * 16)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.25)
            .collect();
        let x = Owned::f32(&[1, channels, 4, 4], &x_data);
        let rois_data: Vec<f32> = (0..num_rois)
            .flat_map(|r| {
                let s = (r % 2) as f32 * 0.5;
                [s, s, 3.0 - s, 3.0 - s]
            })
            .collect();
        let rois = Owned::f32(&[num_rois, 4], &rois_data);
        let bidx = Owned::i64(&[num_rois], &vec![0i64; num_rois]);
        let out_shape = [num_rois, channels, 2, 2];
        let out_strides = [(channels * 4) as i64, 4, 2, 1];
        let mut uninit_y: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); num_rois * channels * 4];
        let mut y_mut = TensorMut::new(
            DevicePtrMut(uninit_y.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let before = PARALLEL_ROIALIGN_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        kernel
            .execute(
                &[x.view(), rois.view(), bidx.view()],
                std::slice::from_mut(&mut y_mut),
            )
            .unwrap();
        let after = PARALLEL_ROIALIGN_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "RoiAlign expected Backend::Native parallel dispatch"
            );
        }
        // Check first ROI channel 0 against serial single-ROI execution.
        let x0 = Owned::f32(&[1, 1, 4, 4], &x_data[..16]);
        let mut y0 = Owned::zeros_f32(&[1, 1, 2, 2]);
        kernel
            .execute(&[x0.view(), r1.view(), bi1.view()], &mut [y0.view_mut()])
            .unwrap();
        for (i, &want) in y0.to_f32().iter().enumerate() {
            let got = unsafe { uninit_y[i].assume_init() };
            assert_eq!(got.to_bits(), want.to_bits());
        }

        // 3. Aliased X/Y staging under Miri Stacked Borrows (Float64 zero-copy borrow).
        let mut alias = vec![1.0f64; 16];
        for (k, v) in alias.iter_mut().enumerate() {
            *v = (k + 1) as f64;
        }
        let base = alias.as_mut_ptr();
        let x_ov = TensorView::new(
            DevicePtr(base.cast_const().cast()),
            DataType::Float64,
            &[1, 1, 4, 4],
            &[16, 16, 4, 1],
            DeviceId::cpu(),
        );
        let mut y_ov = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Float64,
            &[1, 1, 2, 2],
            &[4, 4, 2, 1],
            DeviceId::cpu(),
        );
        let r64 = Owned::f64(&[1, 4], &[0., 0., 3., 3.]);
        kernel
            .execute(&[x_ov, r64.view(), bi1.view()], std::slice::from_mut(&mut y_ov))
            .unwrap();
        assert!(alias[..4].iter().all(|v| v.is_finite() && *v > 0.0));

        // 4. Empty input plane `[4, 1, i64::MAX, 0]` must zero-fill output without
        //    overflowing `batch * channels * height`.
        let huge_empty_x = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[4, 1, i64::MAX as usize, 0],
            &[0, 0, 0, 1],
            DeviceId::cpu(),
        );
        let bi3 = Owned::i64(&[1], &[3]);
        let mut empty_plane_y = Owned::f32(&[1, 1, 2, 2], &[-9.0; 4]);
        kernel
            .execute(
                &[huge_empty_x, r1.view(), bi3.view()],
                &mut [empty_plane_y.view_mut()],
            )
            .unwrap();
        assert_eq!(empty_plane_y.to_f32(), vec![0.0; 4]);

        // 5. BF16 midpoint rounding preserves low mantissa bits rather than truncating.
        let bf_x = Owned::bf16(&[1, 1, 2, 2], &[1.0, 2.0_f32.powi(-20), 1.0 + 2.0_f32.powi(-7), 0.0]);
        let mut bf_node = Node::new(
            NodeId(1),
            "RoiAlign",
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            vec![ValueId(3)],
        );
        bf_node
            .attributes
            .insert("output_height".into(), Attribute::Int(1));
        bf_node
            .attributes
            .insert("output_width".into(), Attribute::Int(1));
        bf_node
            .attributes
            .insert("sampling_ratio".into(), Attribute::Int(1));
        bf_node.attributes.insert(
            "coordinate_transformation_mode".into(),
            Attribute::String("output_half_pixel".into()),
        );
        let bf_k = Factory(22).create(&bf_node, &[]).unwrap();
        let bf_r = Owned::bf16(&[1, 4], &[0.0, 0.0, 1.0, 1.0]);
        let mut bf_y = Owned::zeros(DataType::BFloat16, &[1, 1, 1, 1]);
        bf_k.execute(&[bf_x.view(), bf_r.view(), bi1.view()], &mut [bf_y.view_mut()])
            .unwrap();
        assert_eq!(bf_y.to_u16_bits(), vec![0x3f01]);
    }
}
