use std::borrow::Cow;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    ai_ggml::geometry::{Mode, Upscale, cubic_weights},
};

use crate::dtype::{
    output_direct_write_eligible_typed, slice_byte_range, to_dense_f32_widen, validate_host_output,
    write_dense,
};

const MIN_PARALLEL_UPSCALE_ELEMS: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const UPSCALE_TASK_WORK_ELEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

pub(super) struct Factory;
struct Resize(Upscale);

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ggml Upscale: {detail}"))
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let spec = Upscale::from_node(node).map_err(invalid)?;
        if spec.mode == Mode::Nearest {
            return Err(invalid(
                "lower nearest mode to Gather before CPU interpolation",
            ));
        }
        Ok(Box::new(Resize(spec)))
    }
}

struct Plane<'a> {
    values: &'a [f32],
    width: usize,
    height: usize,
}

impl Plane<'_> {
    fn pixel(&self, x: i64, y: i64) -> f32 {
        let x = x.clamp(0, self.width as i64 - 1) as usize;
        let y = y.clamp(0, self.height as i64 - 1) as usize;
        self.values[y * self.width + x]
    }

    fn bilinear(&self, x: f32, y: f32) -> f32 {
        let (x0, y0) = (x.floor() as i64, y.floor() as i64);
        let dx = (x - x0.max(0).min(self.width as i64 - 1) as f32).clamp(0.0, 1.0);
        let dy = (y - y0.max(0).min(self.height as i64 - 1) as f32).clamp(0.0, 1.0);
        self.pixel(x0, y0) * (1.0 - dx) * (1.0 - dy)
            + self.pixel(x0 + 1, y0) * dx * (1.0 - dy)
            + self.pixel(x0, y0 + 1) * (1.0 - dx) * dy
            + self.pixel(x0 + 1, y0 + 1) * dx * dy
    }

    fn bicubic(&self, x: f32, y: f32) -> f32 {
        let (x0, y0) = (x.floor() as i64, y.floor() as i64);
        let (wx, wy) = (cubic_weights(x - x0 as f32), cubic_weights(y - y0 as f32));
        let row = |y| {
            self.pixel(x0 - 1, y) * wx[0]
                + self.pixel(x0, y) * wx[1]
                + self.pixel(x0 + 1, y) * wx[2]
                + self.pixel(x0 + 2, y) * wx[3]
        };
        row(y0 - 1) * wy[0] + row(y0) * wy[1] + row(y0 + 1) * wy[2] + row(y0 + 2) * wy[3]
    }

    fn antialias(&self, x: f32, y: f32, sx: f32, sy: f32, offset: f32) -> f32 {
        let (rx, ry) = (sx.recip().max(1.0), sy.recip().max(1.0));
        let x_range =
            ((x - rx + offset) as i64).max(0)..((x + rx + offset) as i64).min(self.width as i64);
        let y_range =
            ((y - ry + offset) as i64).max(0)..((y + ry + offset) as i64).min(self.height as i64);
        let triangle = |x: f32| (1.0 - x.abs()).max(0.0);
        let (wx, wy) = (rx.recip(), ry.recip());
        let mut value = 0.0;
        let mut total = 0.0;
        for iy in y_range {
            let weight_y = triangle((iy as f32 - y + offset) * wy);
            for ix in x_range.clone() {
                let weight = triangle((ix as f32 - x + offset) * wx) * weight_y;
                if weight > 0.0 {
                    value += self.pixel(ix, iy) * weight;
                    total += weight;
                }
            }
        }
        if total > 0.0 { value / total } else { value }
    }
}

impl Kernel for Resize {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([x], [y]) = (inputs, outputs) else {
            return Err(invalid("bind one FLOAT input and output"));
        };
        validate_host_output("ggml Upscale", y)?;
        let spec = &self.0;
        let output = spec.output_shape(x.dtype, x.shape).map_err(invalid)?;
        if y.dtype != DataType::Float32 || y.shape != output {
            return Err(invalid(format!("bind FLOAT output with shape {output:?}")));
        }
        let mut source = [1; 4];
        let mut dest = [1; 4];
        let leading = 4 - output.len();
        source[leading..].copy_from_slice(x.shape);
        dest[leading..].copy_from_slice(output);
        let out_elems = onnx_runtime_ir::checked_numel(&dest)
            .ok_or_else(|| invalid("output shape overflows element count"))?;
        if out_elems == 0 {
            x.validate()?;
            if !x.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "ggml Upscale: input 0 is on non-host device {:?}; transfer it to CPU first",
                        x.device
                    ),
                });
            }
            return Ok(());
        }
        let scale = |axis: usize| {
            if axis < leading {
                1.0
            } else {
                spec.scale(axis - leading, source[axis])
            }
        };
        let [sb, sc, sh, sw] = source;
        let [db, dc, dh, dw] = dest;
        let (scale0, scale1, sh_scale, sw_scale) = (scale(0), scale(1), scale(2), scale(3));
        let offset = if spec.align_corners { 0.0 } else { 0.5 };
        let antialias = spec.antialias;
        let mode = spec.mode;
        let plane_elems = dh * dw;
        let total_planes = db * dc;

        let mut staged: Vec<f32> = Vec::new();
        let direct_out;
        {
            let values = to_dense_f32_widen("ggml Upscale", x)?;
            let slice: &[f32] = &values;
            let mut read_ranges = Vec::with_capacity(1);
            if let Cow::Borrowed(s) = &values {
                read_ranges.push(slice_byte_range(s));
            }
            #[cfg(target_endian = "little")]
            {
                direct_out = output_direct_write_eligible_typed::<f32>(y, out_elems, &read_ranges);
            }
            #[cfg(not(target_endian = "little"))]
            {
                let _ = &read_ranges;
                direct_out = false;
            }
            let render_plane = |plane_idx: usize, dst_plane: &mut [MaybeUninit<f32>]| {
                let b = plane_idx / dc;
                let c = plane_idx % dc;
                let src_b = ((b as f32 / scale0) as usize).min(sb - 1);
                let src_c = ((c as f32 / scale1) as usize).min(sc - 1);
                let base = (src_b * sc + src_c) * sh * sw;
                let plane = Plane {
                    values: &slice[base..base + sh * sw],
                    width: sw,
                    height: sh,
                };
                for row in 0..dh {
                    let py = (row as f32 + offset) / sh_scale;
                    let dst_row = &mut dst_plane[row * dw..(row + 1) * dw];
                    for (column, slot) in dst_row.iter_mut().enumerate() {
                        let px = (column as f32 + offset) / sw_scale;
                        let sample = if antialias {
                            plane.antialias(px, py, sw_scale, sh_scale, offset)
                        } else if mode == Mode::Bicubic {
                            plane.bicubic(px - offset, py - offset)
                        } else {
                            plane.bilinear(px - offset, py - offset)
                        };
                        slot.write(sample);
                    }
                }
            };
            let fill = |dst: &mut [MaybeUninit<f32>]| {
                if total_planes >= 2
                    && out_elems >= MIN_PARALLEL_UPSCALE_ELEMS
                    && crate::task_runtime::caller_has_standard_fp_mode()
                {
                    let min_planes =
                        (UPSCALE_TASK_WORK_ELEMS / plane_elems.max(1)).clamp(1, total_planes);
                    if total_planes / min_planes >= 2 {
                        crate::task_runtime::chunk_runs_mut(
                            dst,
                            plane_elems,
                            min_planes,
                            |start_plane, run| {
                                let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                                for (rel, dst_plane) in
                                    run.chunks_exact_mut(plane_elems).enumerate()
                                {
                                    render_plane(start_plane + rel, dst_plane);
                                }
                            },
                        );
                        return;
                    }
                }
                for (plane_idx, dst_plane) in dst.chunks_exact_mut(plane_elems).enumerate() {
                    render_plane(plane_idx, dst_plane);
                }
            };

            if direct_out {
                // SAFETY: disjoint aligned contiguous host FLOAT output of `out_elems` slots.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(y.data_ptr_mut::<MaybeUninit<f32>>(), out_elems)
                };
                fill(dst);
            } else {
                staged.try_reserve_exact(out_elems).map_err(|_| {
                    invalid("cannot allocate interpolation output; reduce output sizes")
                })?;
                fill(&mut staged.spare_capacity_mut()[..out_elems]);
                // SAFETY: `fill` initialized all `out_elems` slots.
                unsafe { staged.set_len(out_elems) };
            }
        }
        if direct_out {
            Ok(())
        } else {
            write_dense(y, &staged)
        }
    }
}
