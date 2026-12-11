use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, ai_ggml::im2col::Backward};

use crate::dtype::{to_dense_f32_widen, write_dense};

pub(super) struct Factory;
struct Im2ColBack(Backward);

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("Im2ColBack: {detail}"))
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Im2ColBack(
            Backward::from_node(node).map_err(invalid)?,
        )))
    }
}

impl Kernel for Im2ColBack {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([dy], [dx]) = (inputs, outputs) else {
            return Err(invalid("bind DY and DX"));
        };
        let spec = &self.0;
        if dy.dtype != DataType::Float32
            || dx.dtype != DataType::Float32
            || dy.shape != spec.gradient
            || dx.shape != spec.output
        {
            return Err(invalid(format!(
                "bind FLOAT DY {:?} and FLOAT DX {:?}",
                spec.gradient, spec.output,
            )));
        }
        let dy = to_dense_f32_widen("Im2ColBack", dy)?;
        let [batch, channels] = spec.batch_channels;
        let height = &spec.height;
        let width = &spec.width;
        let elements = batch * channels * height.input() * width.input();
        let mut grad = Vec::new();
        grad.try_reserve_exact(elements)
            .map_err(|_| invalid("cannot allocate DX; reduce the output shape"))?;
        let taps = height.kernel() * width.kernel();
        let patch_width = channels * taps;
        let positions = height.output() * width.output();
        for image in dy.chunks_exact(positions * patch_width) {
            for channel in 0..channels {
                for h in 0..height.input() {
                    for w in 0..width.input() {
                        let mut value = 0.0;
                        // Keep ggml's height-tap then width-tap summation order.
                        for (kh, oh) in height.contributing_windows(h) {
                            for (kw, ow) in width.contributing_windows(w) {
                                let patch = (oh * width.output() + ow) * patch_width;
                                value += image[patch + channel * taps + kh * width.kernel() + kw];
                            }
                        }
                        grad.push(value);
                    }
                }
            }
        }
        write_dense(dx, &grad)
    }
}
