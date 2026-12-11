use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    ai_ggml::unary::{Kind, Unary},
};

use crate::dtype::{to_dense_f32_widen, write_dense_f32_narrow};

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

impl Kernel for UnaryKernel {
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
        let input = to_dense_f32_widen(name, x)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(input.len())
            .map_err(|_| invalid("cannot allocate output staging; reduce tensor size"))?;
        if let Some([alpha_n, alpha_p, beta, eps]) = self.spec.xielu {
            values.extend(input.iter().map(|&x| {
                if x > 0.0 {
                    alpha_p * x * x + beta * x
                } else {
                    (x.min(eps).exp_m1() - x) * alpha_n + beta * x
                }
            }));
        } else if self.spec.kind == Kind::Gelu && x.dtype == DataType::Float32 {
            values.extend(input.iter().map(|&x| {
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
            }));
        } else {
            let kind = self.spec.kind;
            values.extend(input.iter().map(|&x| apply(kind, x)));
        }
        write_dense_f32_narrow(name, out, &values)
    }
}
