//! `AffineGrid` sampling-grid generation.

use std::borrow::Cow;
use std::mem::MaybeUninit;
use std::ops::{Add, Div, Mul, Sub};
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::{check_arity, to_dense_i64};
use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    to_dense_f32_widen, validate_host_output, write_dense,
};

#[cfg(not(miri))]
const MIN_PARALLEL_AFFINE_GRID_ELEMS: usize = 16 * 1024;
#[cfg(miri)]
const MIN_PARALLEL_AFFINE_GRID_ELEMS: usize = 16;

#[cfg(not(miri))]
const AFFINE_GRID_TASK_WORK_ELEMS: usize = 8 * 1024;
#[cfg(miri)]
const AFFINE_GRID_TASK_WORK_ELEMS: usize = 8;

#[cfg(test)]
static PARALLEL_AFFINE_GRID_NATIVE_DISPATCHES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_parallel_affine_grid_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if backend == crate::task_runtime::Backend::Native {
        PARALLEL_AFFINE_GRID_NATIVE_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

pub struct AffineGridKernel {
    align_corners: bool,
}

pub struct AffineGridFactory;

impl KernelFactory for AffineGridFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let align_corners = match node.attr("align_corners") {
            None | Some(Attribute::Int(0)) => false,
            Some(Attribute::Int(1)) => true,
            Some(Attribute::Int(value)) => {
                return Err(EpError::KernelFailed(format!(
                    "AffineGrid: `align_corners` must be 0 or 1, got {value}"
                )));
            }
            Some(_) => {
                return Err(EpError::KernelFailed(
                    "AffineGrid: `align_corners` must be an integer attribute".into(),
                ));
            }
        };
        Ok(Box::new(AffineGridKernel { align_corners }))
    }
}

#[inline]
fn grid_coordinate<C>(index: usize, extent: usize, align_corners: bool, cast: fn(usize) -> C) -> C
where
    C: Copy + Add<Output = C> + Sub<Output = C> + Mul<Output = C> + Div<Output = C>,
{
    if align_corners {
        if extent <= 1 {
            cast(0)
        } else {
            cast(2) * cast(index) / cast(extent - 1) - cast(1)
        }
    } else {
        (cast(2) * cast(index) + cast(1)) / cast(extent) - cast(1)
    }
}

fn fill_sampling_grid<C, Out>(
    theta: &[C],
    batch: usize,
    dims: &[usize],
    align_corners: bool,
    cast: fn(usize) -> C,
    narrow: fn(C) -> Out,
    dst: &mut [MaybeUninit<Out>],
) where
    C: Copy + Send + Sync + Add<Output = C> + Sub<Output = C> + Mul<Output = C> + Div<Output = C>,
    Out: Copy + Send,
{
    let total_elems = dst.len();
    if let &[height, width] = dims {
        let row_elems = width * 2;
        let total_rows = batch * height;
        let write_row = |row_idx: usize, row_dst: &mut [MaybeUninit<Out>]| {
            let n = row_idx / height;
            let y_idx = row_idx % height;
            let t = &theta[n * 6..n * 6 + 6];
            let y = grid_coordinate(y_idx, height, align_corners, cast);
            for x_idx in 0..width {
                let x = grid_coordinate(x_idx, width, align_corners, cast);
                row_dst[x_idx * 2].write(narrow(t[0] * x + t[1] * y + t[2]));
                row_dst[x_idx * 2 + 1].write(narrow(t[3] * x + t[4] * y + t[5]));
            }
        };
        if total_elems >= MIN_PARALLEL_AFFINE_GRID_ELEMS && total_rows >= 2 {
            let min_rows = (AFFINE_GRID_TASK_WORK_ELEMS / row_elems.max(1)).clamp(1, total_rows);
            if total_rows / min_rows >= 2 {
                let backend = crate::task_runtime::chunk_runs_mut(
                    dst,
                    row_elems,
                    min_rows,
                    |start_row, run| {
                        for (offset, row_dst) in run.chunks_exact_mut(row_elems).enumerate() {
                            write_row(start_row + offset, row_dst);
                        }
                    },
                );
                record_parallel_affine_grid_dispatch(backend);
                return;
            }
        }
        for (row_idx, row_dst) in dst.chunks_exact_mut(row_elems).enumerate() {
            write_row(row_idx, row_dst);
        }
    } else if let &[depth, height, width] = dims {
        let row_elems = width * 3;
        let plane_rows = depth * height;
        let total_rows = batch * plane_rows;
        let write_row = |row_idx: usize, row_dst: &mut [MaybeUninit<Out>]| {
            let n = row_idx / plane_rows;
            let rem = row_idx % plane_rows;
            let z_idx = rem / height;
            let y_idx = rem % height;
            let t = &theta[n * 12..n * 12 + 12];
            let z = grid_coordinate(z_idx, depth, align_corners, cast);
            let y = grid_coordinate(y_idx, height, align_corners, cast);
            for x_idx in 0..width {
                let x = grid_coordinate(x_idx, width, align_corners, cast);
                row_dst[x_idx * 3].write(narrow(t[0] * x + t[1] * y + t[2] * z + t[3]));
                row_dst[x_idx * 3 + 1].write(narrow(t[4] * x + t[5] * y + t[6] * z + t[7]));
                row_dst[x_idx * 3 + 2].write(narrow(t[8] * x + t[9] * y + t[10] * z + t[11]));
            }
        };
        if total_elems >= MIN_PARALLEL_AFFINE_GRID_ELEMS && total_rows >= 2 {
            let min_rows = (AFFINE_GRID_TASK_WORK_ELEMS / row_elems.max(1)).clamp(1, total_rows);
            if total_rows / min_rows >= 2 {
                let backend = crate::task_runtime::chunk_runs_mut(
                    dst,
                    row_elems,
                    min_rows,
                    |start_row, run| {
                        for (offset, row_dst) in run.chunks_exact_mut(row_elems).enumerate() {
                            write_row(start_row + offset, row_dst);
                        }
                    },
                );
                record_parallel_affine_grid_dispatch(backend);
                return;
            }
        }
        for (row_idx, row_dst) in dst.chunks_exact_mut(row_elems).enumerate() {
            write_row(row_idx, row_dst);
        }
    }
}

fn execute_affine_grid<C, Out>(
    theta_view: &TensorView,
    output: &mut TensorMut,
    batch: usize,
    dims: &[usize],
    out_len: usize,
    align_corners: bool,
    load_theta: impl for<'a> FnOnce(&'a TensorView<'a>) -> Result<Cow<'a, [C]>>,
    cast: fn(usize) -> C,
    narrow: fn(C) -> Out,
) -> Result<()>
where
    C: Copy + Send + Sync + Add<Output = C> + Sub<Output = C> + Mul<Output = C> + Div<Output = C>,
    Out: NumericElem + Copy + Send,
{
    let mut staged: Vec<Out> = Vec::new();
    let direct;
    {
        let theta_cow = load_theta(theta_view)?;
        let mut read_ranges = Vec::with_capacity(1);
        if let Cow::Borrowed(s) = &theta_cow {
            read_ranges.push(slice_byte_range(s));
        }
        direct = output_direct_write_eligible_typed::<Out>(output, out_len, &read_ranges);
        if direct {
            // SAFETY: `output_direct_write_eligible_typed` proved aligned, contiguous
            // host storage of `out_len` `Out`s disjoint from borrowed reads.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<Out>>(), out_len)
            };
            fill_sampling_grid(&theta_cow, batch, dims, align_corners, cast, narrow, dst);
        } else {
            staged.try_reserve_exact(out_len).map_err(|_| {
                EpError::KernelFailed(format!(
                    "AffineGrid: failed to allocate {out_len} output elements; reduce grid size"
                ))
            })?;
            fill_sampling_grid(
                &theta_cow,
                batch,
                dims,
                align_corners,
                cast,
                narrow,
                &mut staged.spare_capacity_mut()[..out_len],
            );
            // SAFETY: `fill_sampling_grid` initialized all `out_len` slots.
            unsafe { staged.set_len(out_len) };
        }
    }
    if direct {
        return Ok(());
    }
    write_dense::<Out>(output, &staged)
}

impl Kernel for AffineGridKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("AffineGrid", inputs, outputs, 2, 2, 1)?;
        for (slot, input) in inputs.iter().enumerate() {
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "AffineGrid: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        input.device
                    ),
                });
            }
        }
        validate_host_output("AffineGrid", &outputs[0])?;

        let theta_shape = inputs[0].shape;
        if theta_shape.len() != 3 || !matches!(theta_shape[1..], [2, 3] | [3, 4]) {
            return Err(EpError::KernelFailed(
                "AffineGrid: theta must have shape [N,2,3] or [N,3,4]".into(),
            ));
        }
        if inputs[1].shape.len() != 1 {
            return Err(EpError::KernelFailed(format!(
                "AffineGrid: size must be a 1-D tensor, got shape {:?}",
                inputs[1].shape
            )));
        }
        if inputs[1].dtype != DataType::Int64 {
            return Err(EpError::KernelFailed(format!(
                "AffineGrid: size must have Int64 dtype, got {:?}",
                inputs[1].dtype
            )));
        }
        if !matches!(
            inputs[0].dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
        ) {
            return Err(crate::dtype::unsupported_dtype(
                "AffineGrid",
                inputs[0].dtype,
            ));
        }
        let size = to_dense_i64(&inputs[1])?;
        let spatial_rank = theta_shape[1];
        if size.len() != spatial_rank + 2 || size[0] < 0 || size[1] < 0 {
            return Err(EpError::KernelFailed(format!(
                "AffineGrid: size must contain N, C, and {spatial_rank} non-negative spatial dimensions"
            )));
        }
        let dims: Vec<usize> = size[2..]
            .iter()
            .map(|&d| {
                usize::try_from(d).map_err(|_| {
                    EpError::KernelFailed("AffineGrid: size dimensions must be non-negative".into())
                })
            })
            .collect::<Result<_>>()?;
        let batch = theta_shape[0];
        let size_batch = usize::try_from(size[0]).map_err(|_| {
            EpError::KernelFailed(format!(
                "AffineGrid: size batch {} overflows usize",
                size[0]
            ))
        })?;
        if size_batch != batch {
            return Err(EpError::KernelFailed(format!(
                "AffineGrid: theta batch {batch} does not match size batch {}",
                size[0]
            )));
        }
        let expected_shape = if spatial_rank == 2 {
            vec![batch, dims[0], dims[1], 2]
        } else {
            vec![batch, dims[0], dims[1], dims[2], 3]
        };
        if outputs[0].shape != expected_shape {
            return Err(EpError::KernelFailed(format!(
                "AffineGrid: output shape {:?}, expected {expected_shape:?}",
                outputs[0].shape
            )));
        }
        if outputs[0].dtype != inputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "AffineGrid: output dtype {:?} must match theta dtype {:?}",
                outputs[0].dtype, inputs[0].dtype
            )));
        }
        let out_len = onnx_runtime_ir::checked_numel(&expected_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "AffineGrid: output shape {expected_shape:?} overflows element count"
            ))
        })?;
        if out_len == 0 {
            return Ok(());
        }

        match inputs[0].dtype {
            DataType::Float64 => execute_affine_grid::<f64, f64>(
                &inputs[0],
                &mut outputs[0],
                batch,
                &dims,
                out_len,
                self.align_corners,
                |v| to_dense_borrowed::<f64>("AffineGrid", v),
                |i| i as f64,
                |x| x,
            ),
            DataType::Float32 => execute_affine_grid::<f32, f32>(
                &inputs[0],
                &mut outputs[0],
                batch,
                &dims,
                out_len,
                self.align_corners,
                |v| to_dense_borrowed::<f32>("AffineGrid", v),
                |i| i as f32,
                |x| x,
            ),
            DataType::Float16 => execute_affine_grid::<f32, half::f16>(
                &inputs[0],
                &mut outputs[0],
                batch,
                &dims,
                out_len,
                self.align_corners,
                |v| to_dense_f32_widen("AffineGrid", v),
                |i| i as f32,
                half::f16::from_f32,
            ),
            DataType::BFloat16 => execute_affine_grid::<f32, half::bf16>(
                &inputs[0],
                &mut outputs[0],
                batch,
                &dims,
                out_len,
                self.align_corners,
                |v| to_dense_f32_widen("AffineGrid", v),
                |i| i as f32,
                half::bf16::from_f32,
            ),
            other => Err(crate::dtype::unsupported_dtype("AffineGrid", other)),
        }
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        input_idx == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    #[test]
    fn affine_grid_f64_preserves_double_precision() {
        let scale = 1.0 + 2f64.powi(-30);
        let theta = Owned::f64(&[1, 2, 3], &[scale, 0., 0., 0., 1., scale]);
        let size = Owned::i64(&[4], &[1, 1, 1, 3]);
        let mut out = Owned::zeros(DataType::Float64, &[1, 1, 3, 2]);
        AffineGridKernel {
            align_corners: false,
        }
        .execute(&[theta.view(), size.view()], &mut [out.view_mut()])
        .unwrap();
        let expected = [
            -scale * (2.0 / 3.0),
            scale,
            0.0,
            scale,
            scale * (2.0 / 3.0),
            scale,
        ];
        for (index, (got, expected)) in out.to_f64().into_iter().zip(expected).enumerate() {
            assert!(
                (got - expected).abs() <= 1e-14,
                "AffineGrid FLOAT64 output {index}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn affine_grid_bf16_matches_widened_f32_reference() {
        let theta_vals = [1.0f32, 0.25, -0.5, 0.1, 1.0, 0.75];
        let theta_f32 = Owned::f32(&[1, 2, 3], &theta_vals);
        let size = Owned::i64(&[4], &[1, 1, 2, 3]);
        let mut ref_out = Owned::zeros_f32(&[1, 2, 3, 2]);
        AffineGridKernel {
            align_corners: true,
        }
        .execute(&[theta_f32.view(), size.view()], &mut [ref_out.view_mut()])
        .unwrap();

        let theta_bf16 = Owned::bf16(&[1, 2, 3], &theta_vals);
        let mut bf16_out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[1, 2, 3, 2]);
        AffineGridKernel {
            align_corners: true,
        }
        .execute(
            &[theta_bf16.view(), size.view()],
            &mut [bf16_out.view_mut()],
        )
        .unwrap();

        for (&r, &g) in ref_out
            .to_f32()
            .iter()
            .zip(bf16_out.to_bf16_as_f32().iter())
        {
            assert!(
                (r - g).abs() <= 0.03 * r.abs().max(1.0),
                "affine_grid bf16 {g} vs f32 {r}"
            );
        }
    }

    #[test]
    fn affine_grid_2d_honors_align_corners() {
        let theta = Owned::f32(&[1, 2, 3], &[1., 0., 0., 0., 1., 0.]);
        let size = Owned::i64(&[4], &[1, 1, 2, 3]);
        let mut out = Owned::zeros_f32(&[1, 2, 3, 2]);
        AffineGridKernel {
            align_corners: false,
        }
        .execute(&[theta.view(), size.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(
            out.to_f32(),
            vec![
                -0.6666666, -0.5, 0., -0.5, 0.6666666, -0.5, -0.6666666, 0.5, 0., 0.5, 0.6666666,
                0.5
            ]
        );

        let mut out = Owned::zeros_f32(&[1, 2, 3, 2]);
        AffineGridKernel {
            align_corners: true,
        }
        .execute(&[theta.view(), size.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(
            out.to_f32(),
            vec![-1., -1., 0., -1., 1., -1., -1., 1., 0., 1., 1., 1.]
        );
    }

    #[test]
    fn affine_grid_3d_applies_translation() {
        let theta = Owned::f32(
            &[1, 3, 4],
            &[1., 0., 0., 0.25, 0., 1., 0., -0.5, 0., 0., 1., 0.75],
        );
        let size = Owned::i64(&[5], &[1, 1, 2, 2, 2]);
        let mut out = Owned::zeros_f32(&[1, 2, 2, 2, 3]);
        AffineGridKernel {
            align_corners: true,
        }
        .execute(&[theta.view(), size.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(
            out.to_f32(),
            vec![
                -0.75, -1.5, -0.25, 1.25, -1.5, -0.25, -0.75, 0.5, -0.25, 1.25, 0.5, -0.25, -0.75,
                -1.5, 1.75, 1.25, -1.5, 1.75, -0.75, 0.5, 1.75, 1.25, 0.5, 1.75
            ]
        );
    }

    #[test]
    fn affine_grid_parallel_uninit_validation_and_host_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtrMut};

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel AffineGrid Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        let (batch, h, w) = if cfg!(miri) {
            (2usize, 4usize, 4usize)
        } else {
            (4usize, 64usize, 64usize)
        };
        let mut theta_vals = Vec::with_capacity(batch * 6);
        for _ in 0..batch {
            theta_vals.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0]);
        }
        let theta = Owned::f32(&[batch, 2, 3], &theta_vals);
        let size = Owned::i64(&[4], &[batch as i64, 1, h as i64, w as i64]);
        let out_shape = [batch, h, w, 2];
        let out_strides = [(h * w * 2) as i64, (w * 2) as i64, 2, 1];
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); batch * h * w * 2];
        let mut out_mut = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let before = PARALLEL_AFFINE_GRID_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        AffineGridKernel {
            align_corners: true,
        }
        .execute(&[theta.view(), size.view()], std::slice::from_mut(&mut out_mut))
        .unwrap();
        let after = PARALLEL_AFFINE_GRID_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "AffineGrid expected Backend::Native parallel dispatch"
            );
        }
        // Top-left corner of batch 0 must be (-1, -1), bottom-right must be (1, 1).
        assert_eq!(unsafe { uninit[0].assume_init() }, -1.0);
        assert_eq!(unsafe { uninit[1].assume_init() }, -1.0);
        let last = batch * h * w * 2 - 2;
        assert_eq!(unsafe { uninit[last].assume_init() }, 1.0);
        assert_eq!(unsafe { uninit[last + 1].assume_init() }, 1.0);

        // Reject 2D `size` tensor, Int32 `size`, non-float empty `theta`, bad `align_corners`,
        // and mismatched output dtype.
        let bad_size_2d = Owned::i64(&[2, 2], &[batch as i64, 1, h as i64, w as i64]);
        assert!(
            AffineGridKernel {
                align_corners: true,
            }
            .execute(
                &[theta.view(), bad_size_2d.view()],
                std::slice::from_mut(&mut out_mut)
            )
            .is_err()
        );
        let bad_size_i32 = Owned::i32(&[4], &[batch as i32, 1, h as i32, w as i32]);
        assert!(
            AffineGridKernel {
                align_corners: true,
            }
            .execute(
                &[theta.view(), bad_size_i32.view()],
                std::slice::from_mut(&mut out_mut)
            )
            .is_err()
        );
        let empty_i32_theta = Owned::i32(&[0, 2, 3], &[]);
        let empty_size = Owned::i64(&[4], &[0, 1, 2, 2]);
        let mut empty_i32_out = Owned::zeros(DataType::Int32, &[0, 2, 2, 2]);
        assert!(
            AffineGridKernel {
                align_corners: true,
            }
            .execute(
                &[empty_i32_theta.view(), empty_size.view()],
                &mut [empty_i32_out.view_mut()],
            )
            .is_err()
        );
        let mut bad_attr_node = Node::new(onnx_runtime_ir::NodeId(0), "AffineGrid", vec![], vec![]);
        bad_attr_node
            .attributes
            .insert("align_corners".into(), Attribute::Int(2));
        assert!(AffineGridFactory.create(&bad_attr_node, &[]).is_err());

        let mut wrong_dtype = Owned::zeros(DataType::Float16, &out_shape);
        assert!(
            AffineGridKernel {
                align_corners: true,
            }
            .execute(&[theta.view(), size.view()], &mut [wrong_dtype.view_mut()])
            .is_err()
        );
    }
}
