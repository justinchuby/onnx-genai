use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    ai_ggml::geometry::{Mode, Upscale},
};

use crate::dtype::{to_dense_f32_widen, write_dense};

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

fn cubic_weights(x: f32) -> [f32; 4] {
    let a = -0.75;
    let inner = |x| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    let outer = |x| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    [outer(x + 1.0), inner(x), inner(1.0 - x), outer(2.0 - x)]
}

impl Kernel for Resize {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([x], [y]) = (inputs, outputs) else {
            return Err(invalid("bind one FLOAT input and output"));
        };
        let spec = &self.0;
        let output = spec.output_shape(x.dtype, x.shape).map_err(invalid)?;
        if y.dtype != DataType::Float32 || y.shape != output {
            return Err(invalid(format!("bind FLOAT output with shape {output:?}")));
        }
        let values = to_dense_f32_widen("ggml Upscale", x)?;
        let mut source = [1; 4];
        let mut dest = [1; 4];
        let leading = 4 - output.len();
        source[leading..].copy_from_slice(x.shape);
        dest[leading..].copy_from_slice(output);
        let scale = |axis: usize| {
            if axis < leading {
                1.0
            } else {
                spec.scale(axis - leading, source[axis])
            }
        };
        let [sb, sc, sh, sw] = source;
        let [db, dc, dh, dw] = dest;
        let (sw_scale, sh_scale) = (scale(3), scale(2));
        let offset = if spec.align_corners { 0.0 } else { 0.5 };
        let mut result = Vec::new();
        result
            .try_reserve_exact(dest.iter().product())
            .map_err(|_| invalid("cannot allocate interpolation output; reduce output sizes"))?;
        for b in 0..db {
            let src_b = ((b as f32 / scale(0)) as usize).min(sb - 1);
            for c in 0..dc {
                let src_c = ((c as f32 / scale(1)) as usize).min(sc - 1);
                let base = (src_b * sc + src_c) * sh * sw;
                let plane = Plane {
                    values: &values[base..base + sh * sw],
                    width: sw,
                    height: sh,
                };
                for row in 0..dh {
                    let y = (row as f32 + offset) / sh_scale;
                    for column in 0..dw {
                        let x = (column as f32 + offset) / sw_scale;
                        let sample = if spec.antialias {
                            plane.antialias(x, y, sw_scale, sh_scale, offset)
                        } else if spec.mode == Mode::Bicubic {
                            plane.bicubic(x - offset, y - offset)
                        } else {
                            plane.bilinear(x - offset, y - offset)
                        };
                        result.push(sample);
                    }
                }
            }
        }
        write_dense(y, &result)
    }
}
