use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    ai_ggml::unary::{Kind, Unary},
};

pub(super) struct Factory;

struct UnaryKernel {
    spec: Unary,
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let mut spec = Unary::from_node(node)
            .map_err(|e| EpError::KernelFailed(format!("{}: {e}", node.op_type)))?;
        if let Some([n, p, beta, eps]) = spec.xielu {
            spec.xielu = Some([beta + softplus(n), softplus(p), beta, eps]);
        }
        Ok(Box::new(UnaryKernel { spec }))
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn hard_sigmoid(x: f32) -> f32 {
    // C fmaxf ignores a NaN x, unlike f32::clamp.
    (0.0_f32.max((x + 3.0) / 6.0)).min(1.0)
}

fn apply(kind: Kind, x: f32) -> f32 {
    match kind {
        Kind::Abs => x.abs(),
        Kind::Sgn => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        Kind::Neg => -x,
        Kind::Step => f32::from(u8::from(x > 0.0)),
        Kind::Tanh => x.tanh(),
        Kind::Elu => {
            if x > 0.0 {
                x
            } else {
                x.exp_m1()
            }
        }
        Kind::Relu => {
            if x > 0.0 {
                x
            } else {
                0.0
            }
        }
        Kind::Sigmoid => (1.0 + (-x).exp()).recip(),
        Kind::Gelu => 0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044715 * x * x)).tanh()),
        Kind::GeluQuick => x * (1.0 + (-1.702 * x).exp()).recip(),
        Kind::Silu => x / (1.0 + (-x).exp()),
        Kind::HardSwish => x * hard_sigmoid(x),
        Kind::HardSigmoid => hard_sigmoid(x),
        Kind::Exp => x.exp(),
        Kind::Expm1 => x.exp() - 1.0,
        Kind::Softplus => softplus(x),
        Kind::GeluErf => 0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2)),
        Kind::Floor => x.floor(),
        Kind::Ceil => x.ceil(),
        Kind::Round => x.round(),
        Kind::Trunc => x.trunc(),
        Kind::Xielu => unreachable!("Xielu uses its validated parameters"),
    }
}

#[inline]
fn gelu_f32_fp16_table(x: f32) -> f32 {
    // The pinned ggml FLOAT path uses its FP16 GELU table
    // between the two exact saturation branches.
    if x <= -10.0 {
        0.0
    } else if x >= 10.0 {
        x
    } else {
        let lane = half::f16::from_f32(x).to_f32();
        half::f16::from_f32(apply(Kind::Gelu, lane)).to_f32()
    }
}

impl Kernel for UnaryKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let name = self.spec.kind.name();
        let invalid = |detail: &str| EpError::KernelFailed(format!("{name}: {detail}"));
        let ([x], [out]) = (inputs, outputs) else {
            return Err(invalid("bind one input X and one output"));
        };
        if !matches!(
            x.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) || out.dtype != x.dtype
            || out.shape != x.shape
        {
            return Err(invalid(
                "bind matching FLOAT, FLOAT16 or BFLOAT16 input and output shapes and dtypes",
            ));
        }

        let xielu = self.spec.xielu;
        let kind = self.spec.kind;
        let eval_common = move |v: f32| -> f32 {
            if let Some([alpha_n, alpha_p, beta, eps]) = xielu {
                if v > 0.0 {
                    alpha_p * v * v + beta * v
                } else {
                    (v.min(eps).exp_m1() - v) * alpha_n + beta * v
                }
            } else {
                apply(kind, v)
            }
        };

        match x.dtype {
            DataType::Float32 => {
                if xielu.is_none() && kind == Kind::Gelu {
                    super::unary_math::execute_typed_unary::<f32>(
                        name,
                        x,
                        out,
                        true,
                        gelu_f32_fp16_table,
                    )
                } else {
                    super::unary_math::execute_typed_unary::<f32>(name, x, out, true, eval_common)
                }
            }
            DataType::Float16 => {
                super::unary_math::execute_typed_unary::<half::f16>(name, x, out, true, move |v| {
                    half::f16::from_f32(eval_common(v.to_f32()))
                })
            }
            DataType::BFloat16 => {
                super::unary_math::execute_typed_unary::<half::bf16>(name, x, out, true, move |v| {
                    half::bf16::from_f32(eval_common(v.to_f32()))
                })
            }
            _ => unreachable!("dtype validated above"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
    use onnx_runtime_ir::DeviceId;
    use std::mem::MaybeUninit;

    #[test]
    fn ggml_unary_direct_uninit_inplace_parallel_and_host_miri() {
        let n = if cfg!(miri) { 80usize } else { 70_000usize };
        let vals: Vec<f32> = (0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.25).collect();
        let shape = [n];
        let strides = [1i64];

        // 1. Direct MaybeUninit<f32> + parallel dispatch on Silu and Xielu.
        for spec in [
            Unary {
                kind: Kind::Silu,
                xielu: None,
            },
            Unary {
                kind: Kind::Xielu,
                xielu: Some([0.5, 0.25, 0.5, 1.0e-4]),
            },
        ] {
            let kind = spec.kind;
            let xielu = spec.xielu;
            let kernel = UnaryKernel { spec };
            assert!(!kernel.uses_workspace());
            let mut uninit = vec![MaybeUninit::<f32>::uninit(); n];
            let iv = TensorView::new(
                DevicePtr(vals.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let ov = TensorMut::new(
                DevicePtrMut(uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            kernel.execute(&[iv], &mut [ov]).unwrap();
            let got: Vec<f32> = uninit
                .into_iter()
                .map(|s| unsafe { s.assume_init() })
                .collect();
            for (&x, &g) in vals.iter().zip(&got) {
                let w = if let Some([an, ap, b, e]) = xielu {
                    if x > 0.0 {
                        ap * x * x + b * x
                    } else {
                        (x.min(e).exp_m1() - x) * an + b * x
                    }
                } else {
                    apply(kind, x)
                };
                assert!(
                    (g - w).abs() <= 1e-5 * w.abs().max(1.0),
                    "x={x}: {g} vs {w}"
                );
            }
        }

        // 2. Exact same-origin in-place BFloat16 (pure Rust, Miri-safe).
        let mut bf_buf: Vec<half::bf16> = vals[..16]
            .iter()
            .map(|&v| half::bf16::from_f32(v))
            .collect();
        let expected_bf: Vec<u16> = bf_buf
            .iter()
            .map(|&v| half::bf16::from_f32(apply(Kind::Relu, v.to_f32())).to_bits())
            .collect();
        let ptr = bf_buf.as_mut_ptr();
        let iv_bf = TensorView::new(
            DevicePtr(ptr.cast_const().cast()),
            DataType::BFloat16,
            &[16],
            &[1],
            DeviceId::cpu(),
        );
        let ov_bf = TensorMut::new(
            DevicePtrMut(ptr.cast()),
            DataType::BFloat16,
            &[16],
            &[1],
            DeviceId::cpu(),
        );
        UnaryKernel {
            spec: Unary {
                kind: Kind::Relu,
                xielu: None,
            },
        }
        .execute(&[iv_bf], &mut [ov_bf])
        .unwrap();
        let got_bf: Vec<u16> = bf_buf.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bf, expected_bf);

        // 3. Non-host output rejected cleanly.
        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cuda(0),
        );
        let iv = TensorView::new(
            DevicePtr(vals.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(
            UnaryKernel {
                spec: Unary {
                    kind: Kind::Neg,
                    xielu: None,
                },
            }
            .execute(&[iv], std::slice::from_mut(&mut gpu_out))
            .is_err()
        );
    }
}
