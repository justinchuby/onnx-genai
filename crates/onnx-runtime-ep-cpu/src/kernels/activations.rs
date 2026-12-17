//! Attribute-driven float activation kernels.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::check_arity;
use crate::dtype::{FloatElem, NumericElem, to_dense_f32_widen};

const SELU_ALPHA_DEFAULT: f32 = 1.673_263_2;
const SELU_GAMMA_DEFAULT: f32 = 1.050_701;

#[derive(Clone, Copy)]
enum Activation {
    Elu {
        alpha: f32,
    },
    LeakyRelu {
        alpha: f32,
    },
    HardSigmoid {
        alpha: f32,
        beta: f32,
    },
    Selu {
        alpha: f32,
        gamma: f32,
    },
    ThresholdedRelu {
        alpha: f32,
    },
    Swish {
        alpha: f32,
    },
    Silu,
    Celu {
        alpha: f32,
        require_same_dtype: bool,
    },
    Mish,
}

impl Activation {
    fn name(self) -> &'static str {
        match self {
            Self::Elu { .. } => "Elu",
            Self::LeakyRelu { .. } => "LeakyRelu",
            Self::HardSigmoid { .. } => "HardSigmoid",
            Self::Selu { .. } => "Selu",
            Self::ThresholdedRelu { .. } => "ThresholdedRelu",
            Self::Swish { .. } => "Swish",
            Self::Silu => "Silu",
            Self::Celu { .. } => "Celu",
            Self::Mish => "Mish",
        }
    }

    #[cfg(test)]
    fn apply(self, x: f32) -> f32 {
        match self {
            // `exp(x) - 1`, not `exp_m1`: shared with the AVX2 slice path, which
            // has no `expm1` to match `exp_m1` with, and with ORT, which spells
            // it the same way. See `elu_scalar`.
            Self::Elu { alpha } => crate::kernels::simd_activations::elu_scalar(x, alpha),
            // All four delegate to the slice module's scalars rather than
            // spelling the formula twice: that is the only way the scalar
            // fallback and the AVX2 kernel are guaranteed to answer the same
            // thing for NaN and for signed zero, which is where transcribing
            // an ONNX formula literally goes wrong.
            Self::LeakyRelu { alpha } => {
                crate::kernels::simd_activations::leaky_relu_scalar(x, alpha)
            }
            Self::HardSigmoid { alpha, beta } => {
                crate::kernels::simd_activations::hard_sigmoid_scalar(x, alpha, beta)
            }
            Self::Selu { alpha, gamma } => {
                crate::kernels::simd_activations::selu_scalar(x, alpha, gamma)
            }
            Self::ThresholdedRelu { alpha } => {
                crate::kernels::simd_activations::thresholded_relu_scalar(x, alpha)
            }
            // Swish-24: `Mul(X, Sigmoid(alpha * X))`, evaluated via the
            // numerically stable logistic while preserving exact IEEE final
            // multiplication semantics (`±Inf * 0 = NaN`, `-finite * +0 = -0`).
            Self::Swish { alpha } => {
                let z = alpha * x;
                let s = if z >= 0.0 {
                    1.0 / (1.0 + (-z).exp())
                } else {
                    let e = z.exp();
                    e / (1.0 + e)
                };
                x * s
            }
            Self::Silu => silu(x),
            // Shared with the slice path rather than transcribed again: the
            // literal ONNX formula loses NaN through `f32::max`/`min`, and one
            // copy of that guard is easier to keep true than two.
            Self::Celu { alpha, .. } => crate::kernels::simd_activations::celu_scalar(x, alpha),
            // Mish(x) = x * tanh(softplus(x)), with softplus in its stable
            // form so large `x` neither overflows nor loses the identity.
            Self::Mish => x * (x.max(0.0) + (-x.abs()).exp().ln_1p()).tanh(),
        }
    }

    fn apply_f64(self, x: f64) -> f64 {
        match self {
            Self::Elu { alpha } => {
                if x >= 0.0 {
                    x
                } else {
                    f64::from(alpha) * x.exp_m1()
                }
            }
            Self::LeakyRelu { alpha } => {
                if x >= 0.0 {
                    x
                } else {
                    f64::from(alpha) * x
                }
            }
            Self::HardSigmoid { alpha, beta } => {
                (f64::from(alpha) * x + f64::from(beta)).clamp(0.0, 1.0)
            }
            // `exp() - 1`, not `exp_m1`, for the same reason as the f32 path:
            // at `x = -0` the two disagree on the sign of the result, and ORT
            // answers `+0`. Keeping the f64 path on `exp_m1` would make the
            // sign depend on the tensor's dtype.
            Self::Selu { alpha, gamma } => {
                f64::from(gamma)
                    * if x > 0.0 {
                        x
                    } else {
                        f64::from(alpha) * (x.exp() - 1.0)
                    }
            }
            Self::ThresholdedRelu { alpha } => {
                if x > f64::from(alpha) {
                    x
                } else {
                    0.0
                }
            }
            Self::Swish { alpha } => {
                let z = f64::from(alpha) * x;
                let s = if z >= 0.0 {
                    1.0 / (1.0 + (-z).exp())
                } else {
                    let e = z.exp();
                    e / (1.0 + e)
                };
                x * s
            }
            Self::Silu => silu_f64(x),
            Self::Celu { alpha, .. } => {
                // See `simd_activations::celu_scalar`: `max`/`min` return the
                // other operand for NaN, so without this the f64 path -- which
                // every `Float64` tensor takes -- would answer `0.0` where ORT
                // and the f32 paths answer NaN.
                if x.is_nan() {
                    return x;
                }
                let a = f64::from(alpha);
                x.max(0.0) + (a * ((x / a).exp() - 1.0)).min(0.0)
            }
            Self::Mish => x * (x.max(0.0) + (-x.abs()).exp().ln_1p()).tanh(),
        }
    }
}

fn silu(x: f32) -> f32 {
    // CUDA's device exp is evaluated in f64. Match that precision before the
    // f32 operation-order boundary so 1-ulp exp differences cannot be amplified
    // by downstream accuracy-level-4 activation quantization.
    if x >= 0.0 {
        // Covers +0.0 and +Inf: +Inf / (1 + exp(-Inf)) = +Inf / 1 = +Inf.
        x / (1.0 + ((-x) as f64).exp() as f32)
    } else if x == f32::NEG_INFINITY {
        // sigmoid(-Inf) = 0 and x * 0 would be NaN, so pin the limit SiLU(-Inf)=0.
        0.0
    } else {
        // Includes NaN, which propagates through exp and the product.
        let e = (x as f64).exp() as f32;
        x * e / (1.0 + e)
    }
}

fn silu_f64(x: f64) -> f64 {
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else if x == f64::NEG_INFINITY {
        0.0
    } else {
        let e = x.exp();
        x * e / (1.0 + e)
    }
}

/// Both SIMD approximations are validated on this finite input band. Outside
/// it, use the stable scalar formula: MLAS clamps its logistic input and the
/// native exp(-x) reconstruction would otherwise distort negative tails.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const SILU_APPROX_SAFE_BOUND: f32 = 18.0;

pub struct ActivationKernel {
    activation: Activation,
}

pub struct EluFactory;
pub struct LeakyReluFactory;
pub struct HardSigmoidFactory;
pub struct SeluFactory;
pub struct ThresholdedReluFactory;
pub struct SwishFactory;
pub struct SiluFactory;
pub struct CeluFactory {
    pub require_same_dtype: bool,
}
pub struct Celu28Factory;
pub struct MishFactory;

impl KernelFactory for EluFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ActivationKernel {
            activation: Activation::Elu {
                alpha: node.attr("alpha").and_then(|a| a.as_float()).unwrap_or(1.0),
            },
        }))
    }
}

impl KernelFactory for LeakyReluFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ActivationKernel {
            activation: Activation::LeakyRelu {
                alpha: node
                    .attr("alpha")
                    .and_then(|a| a.as_float())
                    .unwrap_or(0.01),
            },
        }))
    }
}

impl KernelFactory for HardSigmoidFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ActivationKernel {
            activation: Activation::HardSigmoid {
                alpha: node.attr("alpha").and_then(|a| a.as_float()).unwrap_or(0.2),
                beta: node.attr("beta").and_then(|a| a.as_float()).unwrap_or(0.5),
            },
        }))
    }
}

impl KernelFactory for SeluFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ActivationKernel {
            activation: Activation::Selu {
                alpha: node
                    .attr("alpha")
                    .and_then(|a| a.as_float())
                    .unwrap_or(SELU_ALPHA_DEFAULT),
                gamma: node
                    .attr("gamma")
                    .and_then(|a| a.as_float())
                    .unwrap_or(SELU_GAMMA_DEFAULT),
            },
        }))
    }
}

impl KernelFactory for ThresholdedReluFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ActivationKernel {
            activation: Activation::ThresholdedRelu {
                alpha: node.attr("alpha").and_then(|a| a.as_float()).unwrap_or(1.0),
            },
        }))
    }
}

impl KernelFactory for SwishFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let alpha = node.attr("alpha").and_then(|a| a.as_float()).unwrap_or(1.0);
        // Swish(alpha=1) ≡ SiLU. Canonicalize to SiLU to enable the contiguous
        // fast path and (future) NEON vectorization.
        let activation = if alpha == 1.0 {
            Activation::Silu
        } else {
            Activation::Swish { alpha }
        };
        Ok(Box::new(ActivationKernel { activation }))
    }
}

impl KernelFactory for CeluFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let alpha = node.attr("alpha").and_then(|a| a.as_float()).unwrap_or(1.0);
        // ONNX requires alpha != 0 (the definition divides by it). A model that
        // ships 0 would otherwise reach a division by zero in the kernel, so
        // fall back to the documented default rather than produce Inf/NaN.
        let alpha = if alpha == 0.0 { 1.0 } else { alpha };
        Ok(Box::new(ActivationKernel {
            activation: Activation::Celu {
                alpha,
                require_same_dtype: self.require_same_dtype,
            },
        }))
    }
}

struct Celu28Kernel {
    alpha: f32,
}

impl KernelFactory for Celu28Factory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let alpha = match node.attr("alpha") {
            None => 1.0,
            Some(attr) => attr.as_float().ok_or_else(|| {
                EpError::KernelFailed("Celu-28: 'alpha' must be an ONNX FLOAT attribute".into())
            })?,
        };
        Ok(Box::new(Celu28Kernel { alpha }))
    }
}

fn celu28_f32<T: FloatElem + NumericElem + Copy + Send + Sync>(
    alpha: f32,
    input: &TensorView,
    output: &mut TensorMut,
) -> Result<()> {
    let round = |value| T::from_f32(value).to_f32();
    let alpha = round(alpha);
    super::unary_math::execute_typed_unary::<T>("Celu-28", input, output, true, move |x| {
        // The schema casts alpha and materializes Div, Exp, Sub and Mul
        // outputs in the tensor dtype. Do not fuse away those roundings.
        let scaled = round(x.to_f32() / alpha);
        let elu = if scaled < 0.0 {
            round(round(scaled.exp()) - 1.0)
        } else {
            scaled
        };
        T::from_f32(alpha * elu)
    })
}

impl Kernel for Celu28Kernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Celu-28", inputs, outputs, 1, 1, 1)?;
        let input = &inputs[0];
        let output = &mut outputs[0];
        if input.dtype != output.dtype || input.shape != output.shape {
            return Err(EpError::KernelFailed(format!(
                "Celu-28: output dtype and shape ({:?}, {:?}) must match X ({:?}, {:?})",
                output.dtype, output.shape, input.dtype, input.shape
            )));
        }
        match input.dtype {
            DataType::Float32 => celu28_f32::<f32>(self.alpha, input, output),
            DataType::Float16 => celu28_f32::<half::f16>(self.alpha, input, output),
            DataType::BFloat16 => celu28_f32::<half::bf16>(self.alpha, input, output),
            DataType::Float64 => {
                let alpha = f64::from(self.alpha);
                super::unary_math::execute_typed_unary::<f64>(
                    "Celu-28",
                    input,
                    output,
                    true,
                    move |x| {
                        let scaled = x / alpha;
                        alpha
                            * if scaled < 0.0 {
                                scaled.exp() - 1.0
                            } else {
                                scaled
                            }
                    },
                )
            }
            other => Err(EpError::KernelFailed(format!(
                "Celu-28: X dtype {other:?} is unsupported; use Float16, BFloat16, Float32, or Float64"
            ))),
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl KernelFactory for MishFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ActivationKernel {
            activation: Activation::Mish,
        }))
    }
}

impl KernelFactory for SiluFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ActivationKernel {
            activation: Activation::Silu,
        }))
    }
}

impl Kernel for ActivationKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity(self.activation.name(), inputs, outputs, 1, 1, 1)?;
        if matches!(
            self.activation,
            Activation::Celu {
                require_same_dtype: true,
                ..
            }
        ) && inputs[0].dtype != outputs[0].dtype
        {
            return Err(EpError::KernelFailed(format!(
                "Celu-12: output dtype {:?} must match X dtype {:?}",
                outputs[0].dtype, inputs[0].dtype
            )));
        }
        // Straight from the input tensor into the output tensor, for the
        // activations that have a slice kernel. The generic path below borrows
        // its input but still builds the result in a fresh `Vec` and copies
        // that into the output, which for a dense f32 tensor is one allocation
        // and 2n words of memory traffic that buy nothing.
        let ran = match self.activation {
            Activation::Silu => contiguous_f32(&inputs[0], &mut outputs[0], silu_f32_slice),
            Activation::Celu { alpha, .. } => {
                contiguous_f32(&inputs[0], &mut outputs[0], |i, o| {
                    crate::kernels::simd_activations::celu_f32_slice(i, o, alpha);
                })
            }
            Activation::Mish => contiguous_f32(
                &inputs[0],
                &mut outputs[0],
                crate::kernels::simd_activations::mish_f32_slice,
            ),
            Activation::Elu { alpha } => contiguous_f32(&inputs[0], &mut outputs[0], |i, o| {
                crate::kernels::simd_activations::elu_f32_slice(i, o, alpha);
            }),
            Activation::LeakyRelu { alpha } => {
                contiguous_f32(&inputs[0], &mut outputs[0], |i, o| {
                    crate::kernels::simd_activations::leaky_relu_f32_slice(i, o, alpha);
                })
            }
            Activation::HardSigmoid { alpha, beta } => {
                contiguous_f32(&inputs[0], &mut outputs[0], |i, o| {
                    crate::kernels::simd_activations::hard_sigmoid_f32_slice(i, o, alpha, beta);
                })
            }
            Activation::ThresholdedRelu { alpha } => {
                contiguous_f32(&inputs[0], &mut outputs[0], |i, o| {
                    crate::kernels::simd_activations::thresholded_relu_f32_slice(i, o, alpha);
                })
            }
            Activation::Selu { alpha, gamma } => {
                contiguous_f32(&inputs[0], &mut outputs[0], |i, o| {
                    crate::kernels::simd_activations::selu_f32_slice(i, o, alpha, gamma);
                })
            }
            // `Swish(alpha)` with alpha != 1 stays on its exact stable formula;
            // `SwishFactory` canonicalizes alpha == 1 to `Silu`.
            Activation::Swish { alpha } => contiguous_f32(&inputs[0], &mut outputs[0], |i, o| {
                crate::kernels::simd_activations::swish_f32_slice(i, o, alpha);
            }),
        };
        if ran {
            return Ok(());
        }
        if inputs[0].dtype == DataType::Float64 {
            let activation = self.activation;
            return super::unary_math::execute_typed_unary::<f64>(
                activation.name(),
                &inputs[0],
                &mut outputs[0],
                true,
                move |x| activation.apply_f64(x),
            );
        }
        let op = self.activation.name();
        let input = to_dense_f32_widen(op, &inputs[0])?;
        let prepared = match self.activation {
            Activation::Silu => crate::kernels::simd_activations::prepare_mapped_reading(
                op,
                &mut outputs[0],
                &input,
                &[],
                silu_f32_slice,
            )?,
            Activation::Celu { alpha, .. } => {
                crate::kernels::simd_activations::prepare_mapped_reading(
                    op,
                    &mut outputs[0],
                    &input,
                    &[],
                    |i, o| crate::kernels::simd_activations::celu_f32_slice(i, o, alpha),
                )?
            }
            Activation::Mish => crate::kernels::simd_activations::prepare_mapped_reading(
                op,
                &mut outputs[0],
                &input,
                &[],
                crate::kernels::simd_activations::mish_f32_slice,
            )?,
            Activation::Elu { alpha } => crate::kernels::simd_activations::prepare_mapped_reading(
                op,
                &mut outputs[0],
                &input,
                &[],
                |i, o| crate::kernels::simd_activations::elu_f32_slice(i, o, alpha),
            )?,
            Activation::LeakyRelu { alpha } => {
                crate::kernels::simd_activations::prepare_mapped_reading(
                    op,
                    &mut outputs[0],
                    &input,
                    &[],
                    |i, o| crate::kernels::simd_activations::leaky_relu_f32_slice(i, o, alpha),
                )?
            }
            Activation::HardSigmoid { alpha, beta } => {
                crate::kernels::simd_activations::prepare_mapped_reading(
                    op,
                    &mut outputs[0],
                    &input,
                    &[],
                    |i, o| {
                        crate::kernels::simd_activations::hard_sigmoid_f32_slice(i, o, alpha, beta)
                    },
                )?
            }
            Activation::ThresholdedRelu { alpha } => {
                crate::kernels::simd_activations::prepare_mapped_reading(
                    op,
                    &mut outputs[0],
                    &input,
                    &[],
                    |i, o| {
                        crate::kernels::simd_activations::thresholded_relu_f32_slice(i, o, alpha)
                    },
                )?
            }
            Activation::Selu { alpha, gamma } => {
                crate::kernels::simd_activations::prepare_mapped_reading(
                    op,
                    &mut outputs[0],
                    &input,
                    &[],
                    |i, o| crate::kernels::simd_activations::selu_f32_slice(i, o, alpha, gamma),
                )?
            }
            Activation::Swish { alpha } => {
                crate::kernels::simd_activations::prepare_mapped_reading(
                    op,
                    &mut outputs[0],
                    &input,
                    &[],
                    |i, o| crate::kernels::simd_activations::swish_f32_slice(i, o, alpha),
                )?
            }
        };
        drop(input);
        crate::kernels::simd_activations::finish_mapped(op, &mut outputs[0], prepared)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

/// Run an elementwise f32 slice kernel directly between the two tensors.
///
/// Returns `false` when that is not possible, leaving the caller to take the
/// general path: either tensor not dense f32, shapes or strides disagreeing,
/// or the two overlapping in memory. Overlap has to be refused even though the
/// kernels are elementwise and would compute the right answer in place --
/// forming `&[f32]` and `&mut [f32]` over the same bytes is undefined
/// behaviour in Rust regardless of what the machine code would do.
/// Run an elementwise f32 slice kernel directly between the two tensors using
/// L1-resident staging and raw-pointer stores so uninitialized `HostAllocator`
/// output buffers remain sound without forming `&mut [f32]` over `output`.
///
/// Returns `false` when that is not possible, leaving the caller to take the
/// general path: either tensor not forward dense aligned Host f32, shapes or
/// strides disagreeing, or the two overlapping in memory.
pub(super) fn contiguous_f32(
    input: &TensorView,
    output: &mut TensorMut,
    kernel: impl Fn(&[f32], &mut [f32]) + Sync,
) -> bool {
    if input.dtype != DataType::Float32
        || output.dtype != DataType::Float32
        || input.shape != output.shape
        || !input.device.is_host_accessible()
        || !output.device.is_host_accessible()
        || input.validate().is_err()
        || output.validate().is_err()
    {
        return false;
    }

    let n = output.numel();
    if n == 0 {
        return true;
    }
    let in_ptr = input.data_ptr::<f32>();
    let out_ptr = output.data_ptr_mut::<f32>();
    if in_ptr.is_null() || out_ptr.is_null() || !in_ptr.is_aligned() || !out_ptr.is_aligned() {
        return false;
    }
    let forward_dense =
        crate::strided::strides_match_nonunit(input.shape, input.strides, output.strides)
            && onnx_runtime_ir::is_dense(input.shape, input.strides)
            && !input
                .shape
                .iter()
                .zip(input.strides)
                .any(|(&dim, &stride)| dim > 1 && stride < 0);
    if forward_dense {
        let Some(bytes) = n.checked_mul(std::mem::size_of::<f32>()) else {
            return false;
        };
        let input_start = in_ptr as usize;
        let Some(input_end) = input_start.checked_add(bytes) else {
            return false;
        };
        let output_start = out_ptr as usize;
        let Some(output_end) = output_start.checked_add(bytes) else {
            return false;
        };
        if output_start < input_end && input_start < output_end {
            return false;
        }

        // SAFETY: validated forward dense aligned Host Float32 views spanning `n`
        // elements; the checked byte-range test proves output does not alias input.
        let input = unsafe { std::slice::from_raw_parts(in_ptr, n) };
        let out_uninit = unsafe {
            std::slice::from_raw_parts_mut(out_ptr.cast::<std::mem::MaybeUninit<f32>>(), n)
        };
        crate::kernels::simd_activations::write_f32_staged_uninit(input, out_uninit, kernel);
        return true;
    }

    // 2D row-strided input into contiguous output (e.g. `Swish(Slice(ffn_up))`
    // on Phi-4 prefill where `shape=[1, T, 17920]`, `strides=[35840*T, 35840, 1]`).
    if !output.is_contiguous() {
        return false;
    }
    let Some((rows, cols, row_stride)) =
        crate::strided::row_strided_layout(input.shape, input.strides)
    else {
        return false;
    };
    let Some(in_span_elems) = rows
        .checked_sub(1)
        .and_then(|r| r.checked_mul(row_stride))
        .and_then(|off| off.checked_add(cols))
    else {
        return false;
    };
    let Some(in_bytes) = in_span_elems.checked_mul(std::mem::size_of::<f32>()) else {
        return false;
    };
    let Some(out_bytes) = n.checked_mul(std::mem::size_of::<f32>()) else {
        return false;
    };
    let input_start = in_ptr as usize;
    let Some(input_end) = input_start.checked_add(in_bytes) else {
        return false;
    };
    let output_start = out_ptr as usize;
    let Some(output_end) = output_start.checked_add(out_bytes) else {
        return false;
    };
    if output_start < input_end && input_start < output_end {
        return false;
    }

    let in_sync = crate::strided::SyncConstPtr(in_ptr);
    // SAFETY: `output` is a validated contiguous aligned Host Float32 buffer of
    // `n = rows * cols` elements disjoint from the input span.
    let out_uninit =
        unsafe { std::slice::from_raw_parts_mut(out_ptr.cast::<std::mem::MaybeUninit<f32>>(), n) };
    let run_chunk = |first_row: usize, dst_run: &mut [std::mem::MaybeUninit<f32>]| {
        let base = in_sync;
        for (rel_r, dst) in dst_run.chunks_exact_mut(cols).enumerate() {
            let r = first_row + rel_r;
            // SAFETY: each live row `[r * row_stride .. r * row_stride + cols]`
            // lies within the validated input span and never touches inter-row gaps.
            let src = unsafe { std::slice::from_raw_parts(base.0.add(r * row_stride), cols) };
            crate::kernels::simd_activations::write_f32_staged_uninit(src, dst, &kernel);
        }
    };
    #[cfg(not(miri))]
    if rows > 1
        && n >= 65_536
        && !crate::task_runtime::in_task()
        && !crate::kernels::decoded_projection::in_explicit_rayon_pool()
    {
        let grain = (16_384 / cols.max(1)).max(1);
        crate::task_runtime::chunk_runs_mut(out_uninit, cols, grain, run_chunk);
        return true;
    }
    run_chunk(0, out_uninit);
    true
}

/// SiLU (`x * sigmoid(x)`) over equal-length contiguous f32 slices.
///
/// The runtime chunk scheduler uses NEON within a bounded numerical band on
/// aarch64, with the stable scalar formula outside it and on other CPUs.
/// Elements per computation + correction block.
///
/// 8192 f32 = 32 KiB, so a block and its input both stay inside L2 and the
/// correction scan reads what the kernel just touched rather than making a second
/// trip to DRAM.
#[cfg(all(target_arch = "aarch64", not(miri)))]
const SILU_CORRECTION_BLOCK: usize = 8192;

pub(crate) fn silu_f32_slice(input: &[f32], output: &mut [f32]) {
    crate::kernels::simd_activations::run_chunked_fn(input, output, silu_native_chunk);
}

/// Evaluate SiLU on a single worker-owned slice without spawning nested Rayon tasks.
/// Preserves bit-identical results with [`silu_f32_slice`].
#[inline]
pub(crate) fn silu_f32_chunk(input: &[f32], output: &mut [f32]) {
    silu_native_chunk(input, output);
}

fn silu_native_chunk(input: &[f32], output: &mut [f32]) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    for (xs, ys) in input
        .chunks(SILU_CORRECTION_BLOCK)
        .zip(output.chunks_mut(SILU_CORRECTION_BLOCK))
    {
        silu_f32_neon::<true, false>(xs, ys);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime verified avx512f + fma.
            unsafe {
                silu_f32_avx512(input, output);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime verified avx2 + fma.
            unsafe {
                silu_f32_avx2(input, output);
            }
            return;
        }
        for (output, &input) in output.iter_mut().zip(input) {
            *output = silu(input);
        }
    }
    #[cfg(not(any(all(target_arch = "aarch64", not(miri)), target_arch = "x86_64")))]
    for (output, &input) in output.iter_mut().zip(input) {
        *output = silu(input);
    }
}

/// AVX2+FMA 4-wide `f64` `exp(y)` for `y in [-18, 0]` rounded to `f32`.
///
/// Mirrors [`exp_f64x8_to_f32x8`]: since `y in [-18, 0]`, `n in [-26, 0]` so
/// `(n + 1023) << 52` constructs exact `2^n` in `f64` without overflow or
/// subnormals, giving bit-identical accuracy to AVX-512 on non-AVX-512 x86_64 CPUs.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_f64x4_to_f32x4(y_f32: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let y = _mm256_cvtps_pd(y_f32);
    let log2e = _mm256_set1_pd(std::f64::consts::LOG2_E);
    let ln2 = _mm256_set1_pd(std::f64::consts::LN_2);
    let one = _mm256_set1_pd(1.0);
    let p2 = _mm256_set1_pd(0.5);
    let p3 = _mm256_set1_pd(1.0 / 6.0);
    let p4 = _mm256_set1_pd(1.0 / 24.0);
    let p5 = _mm256_set1_pd(1.0 / 120.0);
    let p6 = _mm256_set1_pd(1.0 / 720.0);
    let p7 = _mm256_set1_pd(1.0 / 5040.0);
    let p8 = _mm256_set1_pd(1.0 / 40320.0);

    let n = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_pd(
        y, log2e,
    ));
    let r = _mm256_fnmadd_pd(n, ln2, y);
    let mut poly = _mm256_fmadd_pd(r, p8, p7);
    poly = _mm256_fmadd_pd(r, poly, p6);
    poly = _mm256_fmadd_pd(r, poly, p5);
    poly = _mm256_fmadd_pd(r, poly, p4);
    poly = _mm256_fmadd_pd(r, poly, p3);
    poly = _mm256_fmadd_pd(r, poly, p2);
    poly = _mm256_fmadd_pd(r, poly, one);
    poly = _mm256_fmadd_pd(r, poly, one);

    let n_i32 = _mm256_cvtpd_epi32(n);
    let n_i64 = _mm256_cvtepi32_epi64(n_i32);
    let scale = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
        n_i64,
        _mm256_set1_epi64x(1023),
    )));
    _mm256_cvtpd_ps(_mm256_mul_pd(poly, scale))
}

/// AVX2+FMA 8-wide SiLU: evaluates `e = exp(-|x|)` in `f64` (2×4-wide via
/// [`exp_f64x4_to_f32x4`]), then computes `x / (1 + e)` for `x >= 0` and
/// `(x * e) / (1 + e)` for `x < 0` in `f32`, repairing non-finite / `|x| > 18`
/// lanes with exact scalar [`silu`]. Partial tails use zero-padded stack lanes
/// so serial and parallel chunk splits are bit-identical.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_f32_avx2(input: &[f32], output: &mut [f32]) {
    use std::arch::x86_64::*;
    assert_eq!(
        input.len(),
        output.len(),
        "AVX2 SiLU input/output lengths must match"
    );
    let len = input.len();
    if len == 0 {
        return;
    }
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff_u32 as i32));
    let safe_bound = _mm256_set1_ps(SILU_APPROX_SAFE_BOUND);
    let one = _mm256_set1_ps(1.0_f32);
    let zero = _mm256_setzero_ps();

    let mut i = 0usize;
    while i < len {
        let rem = len - i;
        let (x, live_mask) = if rem >= 8 {
            // SAFETY: `rem >= 8` proves 8 initialized elements at `input[i..]`.
            (unsafe { _mm256_loadu_ps(input.as_ptr().add(i)) }, 0xffu32)
        } else {
            let mut lanes = [0.0f32; 8];
            lanes[..rem].copy_from_slice(&input[i..]);
            // SAFETY: stack buffer has 8 initialized elements.
            (
                unsafe { _mm256_loadu_ps(lanes.as_ptr()) },
                (1u32 << rem) - 1,
            )
        };

        let abs_x = _mm256_and_ps(x, abs_mask);
        let in_band = _mm256_cmp_ps::<_CMP_LE_OQ>(abs_x, safe_bound);
        let repair_mask = ((_mm256_movemask_ps(in_band) as u32) ^ 0xff) & live_mask;

        let safe_x = _mm256_and_ps(in_band, x);
        let safe_abs = _mm256_and_ps(in_band, abs_x);
        let neg_abs = _mm256_sub_ps(zero, safe_abs);
        // SAFETY: `safe_abs` is finite in `[0, 18]`.
        let e_lo = unsafe { exp_f64x4_to_f32x4(_mm256_castps256_ps128(neg_abs)) };
        let e_hi = unsafe { exp_f64x4_to_f32x4(_mm256_extractf128_ps::<1>(neg_abs)) };
        let e = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(e_lo), e_hi);
        let is_neg = _mm256_cmp_ps::<_CMP_LT_OQ>(safe_x, zero);
        let numer = _mm256_blendv_ps(safe_x, _mm256_mul_ps(safe_x, e), is_neg);
        let y = _mm256_div_ps(numer, _mm256_add_ps(one, e));

        if rem >= 8 {
            // SAFETY: `rem >= 8` proves 8 writable elements at `output[i..]`.
            unsafe { _mm256_storeu_ps(output.as_mut_ptr().add(i), y) };
        } else {
            let mut lanes = [0.0f32; 8];
            // SAFETY: stack buffer has 8 elements; only the live prefix is copied.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), y) };
            output[i..].copy_from_slice(&lanes[..rem]);
        }

        if repair_mask != 0 {
            let mut m = repair_mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                output[i + lane] = silu(input[i + lane]);
                m &= m - 1;
            }
        }
        i += 8;
    }
}

/// AVX-512 FMA 8-wide `f64` `exp(y)` for `y in [-18, 0]` rounded to `f32`.
///
/// Computing the range reduction and degree-8 Taylor polynomial in `f64`
/// provides >32 bits of accuracy (>8 guard bits beyond `f32`), matching
/// `f32::exp` bit-for-bit on nearly every `f32` value in `[-18, 0]`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn exp_f64x8_to_f32x8(y_f32: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let y = _mm512_cvtps_pd(y_f32);
    let log2e = _mm512_set1_pd(std::f64::consts::LOG2_E);
    let ln2 = _mm512_set1_pd(std::f64::consts::LN_2);
    let one = _mm512_set1_pd(1.0);
    let p2 = _mm512_set1_pd(0.5);
    let p3 = _mm512_set1_pd(1.0 / 6.0);
    let p4 = _mm512_set1_pd(1.0 / 24.0);
    let p5 = _mm512_set1_pd(1.0 / 120.0);
    let p6 = _mm512_set1_pd(1.0 / 720.0);
    let p7 = _mm512_set1_pd(1.0 / 5040.0);
    let p8 = _mm512_set1_pd(1.0 / 40320.0);

    let n = _mm512_roundscale_pd::<_MM_FROUND_TO_NEAREST_INT>(_mm512_mul_pd(y, log2e));
    let r = _mm512_fnmadd_pd(n, ln2, y);
    let mut poly = _mm512_fmadd_pd(r, p8, p7);
    poly = _mm512_fmadd_pd(r, poly, p6);
    poly = _mm512_fmadd_pd(r, poly, p5);
    poly = _mm512_fmadd_pd(r, poly, p4);
    poly = _mm512_fmadd_pd(r, poly, p3);
    poly = _mm512_fmadd_pd(r, poly, p2);
    poly = _mm512_fmadd_pd(r, poly, one);
    poly = _mm512_fmadd_pd(r, poly, one);
    _mm512_cvtpd_ps(_mm512_scalef_pd(poly, n))
}

/// AVX-512 FMA 16-wide SiLU: evaluates `e = exp(-|x|)` in `f64` (2×8-wide via
/// [`exp_f64x8_to_f32x8`]), then computes `x / (1 + e)` for `x >= 0` and
/// `(x * e) / (1 + e)` for `x < 0` in `f32`, matching scalar [`silu`].
///
/// Any lane that is non-finite or has `|x| > 18` is repaired with the exact
/// stable scalar [`silu`]. The partial tail (`len % 16 != 0`) runs through the
/// exact same masked AVX-512 polynomial so serial and parallel chunk splits are
/// bit-identical for every element position.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn silu_f32_avx512(input: &[f32], output: &mut [f32]) {
    use std::arch::x86_64::*;
    assert_eq!(
        input.len(),
        output.len(),
        "AVX-512 SiLU input/output lengths must match"
    );
    let len = input.len();
    if len == 0 {
        return;
    }
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff_u32 as i32);
    let safe_bound = _mm512_set1_ps(SILU_APPROX_SAFE_BOUND);
    let one = _mm512_set1_ps(1.0_f32);
    let zero = _mm512_setzero_ps();

    let mut i = 0usize;
    while i < len {
        let rem = len - i;
        let lane_mask: __mmask16 = if rem >= 16 {
            0xffff
        } else {
            ((1u32 << rem) - 1) as __mmask16
        };
        let x = if rem >= 16 {
            unsafe { _mm512_loadu_ps(input.as_ptr().add(i)) }
        } else {
            unsafe { _mm512_maskz_loadu_ps(lane_mask, input.as_ptr().add(i)) }
        };
        let abs_x = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), abs_mask));
        let in_band = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(abs_x, safe_bound);
        let repair_mask = lane_mask & !in_band;

        // Clamp out-of-band inputs to 0 before polynomial evaluation so Inf/NaN
        // lanes never trigger FP exceptions; they are overwritten by scalar `silu`.
        let safe_x = _mm512_mask_blend_ps(in_band, zero, x);
        let safe_abs = _mm512_mask_blend_ps(in_band, zero, abs_x);
        let neg_abs = _mm512_sub_ps(zero, safe_abs);
        let e_lo = unsafe { exp_f64x8_to_f32x8(_mm512_castps512_ps256(neg_abs)) };
        let neg_abs_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(neg_abs)));
        let e_hi = unsafe { exp_f64x8_to_f32x8(neg_abs_hi) };
        let e = _mm512_castpd_ps(_mm512_insertf64x4::<1>(
            _mm512_castps_pd(_mm512_castps256_ps512(e_lo)),
            _mm256_castps_pd(e_hi),
        ));
        let is_neg = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(safe_x, zero);
        let numer = _mm512_mask_blend_ps(is_neg, safe_x, _mm512_mul_ps(safe_x, e));
        let y = _mm512_div_ps(numer, _mm512_add_ps(one, e));

        if rem >= 16 {
            unsafe { _mm512_storeu_ps(output.as_mut_ptr().add(i), y) };
        } else {
            unsafe { _mm512_mask_storeu_ps(output.as_mut_ptr().add(i), lane_mask, y) };
        }

        if repair_mask != 0 {
            let mut m = repair_mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                output[i + lane] = silu(input[i + lane]);
                m &= m - 1;
            }
        }
        i += 16;
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
thread_local! {
    // Calling-thread observation only: tests use serial_scope, so other tests
    // and pool workers cannot make an ordinary block look repaired.
    static NATIVE_SILU_REPAIR_ELEMENTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static NATIVE_SILU_DENSE_REPAIR_BLOCKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// NEON-vectorized SiLU: `x / (1 + exp(-x))`, processing 4 floats per iteration.
///
/// Uses a Cephes-style exp polynomial with Cody-Waite range reduction. Measured
/// worst-case exp error ~28 ULP on the normal f32 range. Use this
/// approximation only for finite |x| <= 18: outside that band the stable
/// scalar formula preserves negative subnormal tails and positive limits.
#[cfg(target_arch = "aarch64")]
fn silu_f32_neon<const PRECISE_REPAIR_MASK: bool, const OBSERVE_REPAIRS: bool>(
    input: &[f32],
    output: &mut [f32],
) {
    use std::arch::aarch64::*;
    debug_assert_eq!(input.len(), output.len());
    let len = input.len();
    // No complete SIMD vector exists: preserve the direct stable scalar path
    // before setting up any repair bitmap or vector constants.
    if PRECISE_REPAIR_MASK && len < 4 {
        let output = &mut output[..len];
        for (out, &x) in output.iter_mut().zip(input) {
            *out = silu(x);
        }
        return;
    }
    let neon_end = len / 4 * 4;
    let mut i = 0;
    // One bit per vector, independently for each of the four SIMD lanes.
    // The 128-element group follows u32::BITS, not a model dimension.
    const MASK_ELEMENTS: usize = 4 * u32::BITS as usize;
    #[allow(clippy::excessive_precision)]
    unsafe {
        let safe_bound = vdupq_n_f32(SILU_APPROX_SAFE_BOUND);
        let log2ef = vdupq_n_f32(std::f32::consts::LOG2_E);
        let c1 = vdupq_n_f32(0.693359375_f32); // ln(2) high part (exact in f32)
        let c2 = vdupq_n_f32(-2.12194440e-4_f32); // ln(2) low part
        let one = vdupq_n_f32(1.0_f32);
        // Polynomial coefficients for exp(r) on [-ln2/2, ln2/2]:
        // exp(r) ≈ 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*c5))))
        let p2 = vdupq_n_f32(0.500000000_f32); // 1/2!
        let p3 = vdupq_n_f32(0.166666667_f32); // 1/3!
        let p4 = vdupq_n_f32(0.041666666_f32); // 1/4!
        let p5 = vdupq_n_f32(0.008333333_f32); // 1/5!
        // Clamp range to prevent overflow in 2^n reconstruction.
        let exp_lo = vdupq_n_f32(-87.3_f32);
        let exp_hi = vdupq_n_f32(88.7_f32);

        while i < neon_end {
            let first = i;
            let end = if PRECISE_REPAIR_MASK {
                (i + MASK_ELEMENTS).min(neon_end)
            } else {
                neon_end
            };
            let mut lane_bits = vdupq_n_u32(0);
            let mut bit = vdupq_n_u32(1);
            while i < end {
                let x = vld1q_f32(input.as_ptr().add(i));
                if PRECISE_REPAIR_MASK {
                    // Ordered <= rejects NaN and infinity too. Index bits
                    // identify exactly which input lanes need stable repair.
                    let bad = vmvnq_u32(vcleq_f32(vabsq_f32(x), safe_bound));
                    lane_bits = vorrq_u32(lane_bits, vandq_u32(bad, bit));
                    bit = vshlq_n_u32::<1>(bit);
                }
                let neg_x = vnegq_f32(x);

                // Clamp -x to prevent exp overflow/underflow.
                let clamped = vmaxq_f32(vminq_f32(neg_x, exp_hi), exp_lo);

                // Range reduction: n = round(clamped * log2(e))
                let nf = vrndnq_f32(vmulq_f32(clamped, log2ef));
                // r = clamped - n * ln(2), using Cody-Waite split for precision.
                let r = vsubq_f32(vsubq_f32(clamped, vmulq_f32(nf, c1)), vmulq_f32(nf, c2));

                // Horner's method: exp(r) ≈ 1 + r*(1 + r*(p2 + r*(p3 + r*(p4 + r*p5))))
                let poly = vfmaq_f32(p4, r, p5);
                let poly = vfmaq_f32(p3, r, poly);
                let poly = vfmaq_f32(p2, r, poly);
                let poly = vfmaq_f32(one, r, poly);
                let poly = vfmaq_f32(one, r, poly);

                // Reconstruct: exp(clamped) = poly * 2^n.
                // Add n to the IEEE754 exponent by adding n << 23 to the bit pattern.
                let ni = vcvtq_s32_f32(nf);
                let scale =
                    vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ni, vdupq_n_s32(127))));
                let exp_neg_x = vmulq_f32(poly, scale);

                // SiLU: x / (1 + exp(-x))
                let denom = vaddq_f32(one, exp_neg_x);
                let result = vdivq_f32(x, denom);

                // Repair values outside the validated numerical band below;
                // clamping protects the speculative SIMD exponent reconstruction.
                vst1q_f32(output.as_mut_ptr().add(i), result);
                i += 4;
            }
            if PRECISE_REPAIR_MASK && vmaxvq_u32(lane_bits) != 0 {
                // Every lane mask is a subset of these recorded-vector bits.
                // Their minimum equals valid_bits iff all lanes need repair.
                let vectors = ((end - first) / 4) as u32;
                let valid_bits = u32::MAX >> (u32::BITS - vectors);
                if vminvq_u32(lane_bits) == valid_bits {
                    #[cfg(test)]
                    if OBSERVE_REPAIRS {
                        NATIVE_SILU_REPAIR_ELEMENTS
                            .with(|count| count.set(count.get() + end - first));
                        NATIVE_SILU_DENSE_REPAIR_BLOCKS.with(|count| count.set(count.get() + 1));
                    }
                    for (out, &x) in output[first..end].iter_mut().zip(&input[first..end]) {
                        *out = silu(x);
                    }
                } else {
                    let mut masks = [0u32; 4];
                    vst1q_u32(masks.as_mut_ptr(), lane_bits);
                    #[cfg(test)]
                    if OBSERVE_REPAIRS {
                        let repaired: usize =
                            masks.iter().map(|bits| bits.count_ones() as usize).sum();
                        NATIVE_SILU_REPAIR_ELEMENTS.with(|count| count.set(count.get() + repaired));
                    }
                    for (lane, mut bits) in masks.into_iter().enumerate() {
                        while bits != 0 {
                            // At most 32 vectors were recorded, so every set bit
                            // maps to a lane in [first, end). No input rescan.
                            let index = first + bits.trailing_zeros() as usize * 4 + lane;
                            debug_assert!(index < end);
                            // SAFETY: bit j was recorded only for vector j of
                            // this group, so index < end <= neon_end <= len.
                            // Both slices have the caller-validated equal length.
                            *output.get_unchecked_mut(index) = silu(*input.get_unchecked(index));
                            bits &= bits - 1;
                        }
                    }
                }
            }
        }
    }
    // Test-only const-false counterfactual retains the previous whole-prefix
    // scan. Production always uses precise positions with observation disabled.
    if !PRECISE_REPAIR_MASK {
        for j in 0..neon_end {
            if !input[j].is_finite() || input[j].abs() > SILU_APPROX_SAFE_BOUND {
                output[j] = silu(input[j]);
            }
        }
    }
    while i < len {
        output[i] = silu(input[i]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_ir::{Attribute, NodeId, ValueId, static_shape};

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn silu_f32_avx2_matches_scalar_across_band_tails_and_specials() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        let mut x = vec![
            0.0,
            -0.0,
            1e-7,
            -1e-7,
            -18.0,
            -18.001,
            -50.0,
            -95.0,
            18.0,
            18.001,
            50.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7fa0_0001),
        ];
        for i in -200..=200 {
            x.push(i as f32 * 0.1);
        }
        for len in [0, 1, 3, 7, 8, 9, 15, 16, 17, x.len()] {
            let slice = &x[..len];
            let mut got = vec![f32::NAN; len];
            // SAFETY: runtime verified avx2 + fma above.
            unsafe { silu_f32_avx2(slice, &mut got) };
            for (idx, (&v, &y)) in slice.iter().zip(&got).enumerate() {
                let want = silu(v);
                if want.is_nan() {
                    assert!(
                        y.is_nan(),
                        "len={len} idx={idx} x={v}: expected NaN, got {y}"
                    );
                } else if v == 0.0 || v.abs() > SILU_APPROX_SAFE_BOUND || !v.is_finite() {
                    assert_eq!(
                        y.to_bits(),
                        want.to_bits(),
                        "len={len} idx={idx} x={v}: got {y} != {want}"
                    );
                } else {
                    let diff = (y - want).abs();
                    assert!(
                        diff <= 1e-6 * want.abs().max(1.0),
                        "len={len} idx={idx} x={v}: got {y} vs {want} (diff={diff})"
                    );
                }
            }
        }
    }

    #[test]
    fn celu_ort_cpu_preserves_legacy_registration_and_routing() {
        let (_, descriptors) = crate::build_cpu_registry_with_descriptors().unwrap();
        let entries: Vec<_> = descriptors
            .iter()
            .filter(|entry| entry.domain.is_empty() && entry.op_type == "Celu")
            .collect();
        assert_eq!(entries.len(), 1);
        let [entry] = entries.as_slice() else {
            unreachable!()
        };
        assert_eq!((entry.since_version, entry.end_version), (12, u64::MAX));
        assert_eq!(
            entry.supported_dtypes,
            &[
                DataType::Float32,
                DataType::Float16,
                DataType::BFloat16,
                DataType::Float64
            ]
        );
        assert!(entry.supports_raw_tensor_abi);

        let ep = crate::CpuExecutionProvider::for_ort_plugin().unwrap();
        let node = Node::new(NodeId(0), "Celu", vec![Some(ValueId(0))], vec![ValueId(1)]);
        let x = Owned::f64(&[2], &[-2.0, -0.0]);
        for opset in [12, 27, 28, 29] {
            assert!(
                ep.supports_op(&node, opset, &[static_shape([2])], &[x.dtype], &[])
                    .is_supported()
            );
            let mut y = Owned::zeros(x.dtype, &[2]);
            ep.get_kernel(&node, &[vec![2]], opset)
                .unwrap()
                .execute(&[x.view()], &mut [y.view_mut()])
                .unwrap();
            let y = y.to_f64();
            assert!((y[0] - (-0.864_664_716_763_387_3)).abs() < 1e-14);
            assert_eq!(
                y[1].to_bits(),
                0,
                "ORT uses legacy Celu even at opset {opset}"
            );
        }
    }

    #[test]
    fn celu28_native_cpu_matches_typed_schema() {
        let ep = crate::CpuExecutionProvider::new().unwrap();
        let mut node = Node::new(NodeId(0), "Celu", vec![Some(ValueId(0))], vec![ValueId(1)]);
        let run = |node: &Node, opset, x: Owned| {
            let claim = ep.supports_op(node, opset, &[static_shape([x.shape[0]])], &[x.dtype], &[]);
            assert!(
                claim.is_supported(),
                "Celu at opset {opset}: {:?}",
                claim.reason()
            );
            let mut y = Owned::zeros(x.dtype, &x.shape);
            ep.get_kernel(node, std::slice::from_ref(&x.shape), opset)
                .unwrap()
                .execute(&[x.view()], &mut [y.view_mut()])
                .unwrap();
            y
        };
        // Pinned ONNX 622adf94: Celu-28 expanded through Elu-22, via NumPy
        // with round-to-nearest-even after each typed node (not op_celu.py).
        node.attributes
            .insert("alpha".into(), Attribute::Float(1.3));
        let x = [-0.001, -0.01, -0.5, 100.125, -0.0, f32::NEG_INFINITY];
        for (x, expected) in [
            (
                Owned::f16(&[6], &x),
                [0x9533u16, 0xa133, 0xb6a4, 0x5641, 0x8000, 0xbd33],
            ),
            (
                Owned::bf16(&[6], &x),
                [0, 0xbc26, 0xbed5, 0x42c8, 0x8000, 0xbfa6],
            ),
        ] {
            let y = run(&node, 28, x);
            assert_eq!(
                y.bytes,
                expected
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>(),
                "{:?}",
                y.dtype
            );
        }
        let x = [-0.001, -0.01, -0.5, 100.125, -0.0, f64::INFINITY, f64::NAN];
        let y = run(&node, 28, Owned::f64(&[7], &x)).to_f64();
        for (got, expected) in y.iter().zip([
            -0.000999615483201602,
            -0.009961636890103128,
            -0.4150738794389706,
            100.12500000000001,
        ]) {
            assert!(
                (got - expected).abs() <= 2e-15,
                "got {got}, want {expected}"
            );
        }
        assert_eq!(y[4].to_bits(), (-0.0f64).to_bits());
        assert_eq!(y[5], f64::INFINITY);
        assert!(y[6].is_nan());
        node.attributes.clear();
        for opset in [12, 27, 28, 29] {
            let y = run(&node, opset, Owned::f32(&[2], &[-2.0, -0.0])).to_f32();
            assert!((y[0] - (-0.864_664_73)).abs() < 2e-7);
            assert_eq!(y[1].is_sign_negative(), opset >= 28);
        }
        for (alpha, expected) in [(-2.0, 1.264_241_2), (0.0, f32::NAN)] {
            node.attributes
                .insert("alpha".into(), Attribute::Float(alpha));
            let y = run(&node, 28, Owned::f32(&[1], &[2.0])).to_f32()[0];
            assert!(if expected.is_nan() {
                y.is_nan()
            } else {
                (y - expected).abs() < 2e-7
            });
        }
        node.attributes
            .insert("alpha".into(), Attribute::Float(1e-10));
        let y = run(&node, 28, Owned::f16(&[1], &[2.0]));
        assert!(half::f16::from_le_bytes(y.bytes.try_into().unwrap()).is_nan());

        node.attributes.insert("alpha".into(), Attribute::Int(1));
        let err = ep
            .get_kernel(&node, &[vec![1]], 28)
            .err()
            .expect("integer alpha must be rejected");
        assert!(err.to_string().contains("'alpha' must be an ONNX FLOAT"));
    }

    #[test]
    fn celu12_native_cpu_preserves_legacy_float_dtypes() {
        let ep = crate::CpuExecutionProvider::new().unwrap();
        let mut node = Node::new(NodeId(0), "Celu", vec![Some(ValueId(0))], vec![ValueId(1)]);
        node.attributes
            .insert("alpha".into(), Attribute::Float(-2.0));
        for opset in [12, 27] {
            for (x, expected) in [
                (
                    Owned::f16(&[3], &[2.0, -2.0, -0.0]),
                    Owned::f16(&[3], &[2.0, -3.436_563_7, 0.0]),
                ),
                (
                    Owned::bf16(&[3], &[2.0, -2.0, -0.0]),
                    Owned::bf16(&[3], &[2.0, -3.436_563_7, 0.0]),
                ),
                (
                    Owned::f64(&[3], &[16_777_217.0, -2.0, -0.0]),
                    Owned::f64(&[3], &[16_777_217.0, -3.436_563_656_918_09, 0.0]),
                ),
            ] {
                let claim = ep.supports_op(&node, opset, &[static_shape([3])], &[x.dtype], &[]);
                assert!(claim.is_supported(), "{:?}: {:?}", x.dtype, claim.reason());
                let kernel = ep.get_kernel(&node, &[vec![3]], opset).unwrap();
                let mut y = Owned::zeros(x.dtype, &[3]);
                kernel.execute(&[x.view()], &mut [y.view_mut()]).unwrap();
                if x.dtype == DataType::Float64 {
                    let y = y.to_f64();
                    assert_eq!(y[0], 16_777_217.0);
                    assert!((y[1] - expected.to_f64()[1]).abs() < 2e-15);
                    assert_eq!(y[2].to_bits(), 0);
                } else {
                    assert_eq!(y.bytes, expected.bytes, "{:?}", x.dtype);
                }
                let mut wrong_dtype = Owned::zeros(DataType::Float32, &[3]);
                let err = kernel
                    .execute(&[x.view()], &mut [wrong_dtype.view_mut()])
                    .unwrap_err();
                assert!(err.to_string().contains("must match X dtype"));
            }
        }
    }

    /// `Float64` tensors never touch the SIMD kernels, so `apply_f64` is the
    /// only implementation a `double` model sees. It has to agree with the
    /// other two about NaN -- `f64::max`/`min` drop it exactly as the f32 ones
    /// do, and ORT propagates it.
    /// `Selu(-0) = +0` in both dtypes, because ORT answers `+0`.
    ///
    /// The f32 path is pinned against ORT itself in the plugin's parity test;
    /// this is the f64 arm, which no ORT comparison reaches (the parity models
    /// are f32) and which used `exp_m1` -- the spelling that returns `-0` --
    /// until this was fixed. Without it the sign of the answer would depend on
    /// the tensor's dtype, which is not something a model author can see.
    #[test]
    fn selu_zero_sign_does_not_depend_on_dtype() {
        let act = Activation::Selu {
            alpha: 1.673_263_2,
            gamma: 1.050_701,
        };
        assert_eq!(act.apply(-0.0f32).to_bits(), 0, "f32 Selu(-0) is +0");
        assert_eq!(act.apply(0.0f32).to_bits(), 0, "f32 Selu(+0) is +0");
        assert_eq!(act.apply_f64(-0.0f64).to_bits(), 0, "f64 Selu(-0) is +0");
        assert_eq!(act.apply_f64(0.0f64).to_bits(), 0, "f64 Selu(+0) is +0");
        // `Elu` and `LeakyRelu` are selects on `x < 0`, so `-0` takes the
        // identity branch and keeps its sign in both dtypes. Pinned here so the
        // contrast with `Selu` is deliberate rather than accidental.
        for act in [
            Activation::Elu { alpha: 1.0 },
            Activation::LeakyRelu { alpha: 0.125 },
        ] {
            assert_eq!(
                act.apply(-0.0f32).to_bits(),
                0x8000_0000,
                "f32 {}(-0) stays -0",
                act.name()
            );
            assert_eq!(
                act.apply_f64(-0.0f64).to_bits(),
                0x8000_0000_0000_0000,
                "f64 {}(-0) stays -0",
                act.name()
            );
        }
    }

    #[test]
    fn celu_and_mish_propagate_nan_on_every_path() {
        for alpha in [0.5f32, 1.0, 3.0] {
            let act = Activation::Celu {
                alpha,
                require_same_dtype: false,
            };
            assert!(act.apply(f32::NAN).is_nan(), "f32 Celu(NaN), alpha={alpha}");
            assert!(
                act.apply_f64(f64::NAN).is_nan(),
                "f64 Celu(NaN), alpha={alpha}"
            );
        }
        assert!(Activation::Mish.apply(f32::NAN).is_nan(), "f32 Mish(NaN)");
        assert!(
            Activation::Mish.apply_f64(f64::NAN).is_nan(),
            "f64 Mish(NaN)"
        );
    }

    #[test]
    fn activation_formulas_and_defaults() {
        let x = Owned::f32(&[3], &[-1.0, 0.0, 1.0]);
        let mut out = Owned::zeros_f32(&[3]);
        ActivationKernel {
            activation: Activation::Elu { alpha: 1.0 },
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        assert!((out.to_f32()[0] - ((-1.0f32).exp() - 1.0)).abs() < 1e-6);
        ActivationKernel {
            activation: Activation::LeakyRelu { alpha: 0.1 },
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![-0.1, 0.0, 1.0]);
        ActivationKernel {
            activation: Activation::HardSigmoid {
                alpha: 0.2,
                beta: 0.5,
            },
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![0.3, 0.5, 0.7]);
    }

    #[test]
    fn selu_default_and_custom_parameters() {
        let x = Owned::f32(&[3], &[-1.0, 0.0, 2.0]);
        let mut out = Owned::zeros_f32(&[3]);
        let node = Node::new(NodeId(0), "Selu", vec![], vec![]);
        SeluFactory
            .create(&node, &[])
            .unwrap()
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        let expected = [
            SELU_GAMMA_DEFAULT * SELU_ALPHA_DEFAULT * (-1.0f32).exp_m1(),
            0.0,
            SELU_GAMMA_DEFAULT * 2.0,
        ];
        for (got, want) in out.to_f32().into_iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
        }

        let mut node = Node::new(NodeId(0), "Selu", vec![], vec![]);
        node.attributes
            .insert("alpha".into(), Attribute::Float(2.0));
        node.attributes
            .insert("gamma".into(), Attribute::Float(0.5));
        SeluFactory
            .create(&node, &[])
            .unwrap()
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        let expected = [(-1.0f32).exp_m1(), 0.0, 1.0];
        for (got, want) in out.to_f32().into_iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
        }
    }

    #[test]
    fn thresholded_relu_default_custom_and_boundary() {
        let x = Owned::f32(&[5], &[-1.0, 0.5, 1.0, 1.5, 2.0]);
        let mut out = Owned::zeros_f32(&[5]);
        let node = Node::new(NodeId(0), "ThresholdedRelu", vec![], vec![]);
        ThresholdedReluFactory
            .create(&node, &[])
            .unwrap()
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![0.0, 0.0, 0.0, 1.5, 2.0]);

        let mut node = Node::new(NodeId(0), "ThresholdedRelu", vec![], vec![]);
        node.attributes
            .insert("alpha".into(), Attribute::Float(0.5));
        ThresholdedReluFactory
            .create(&node, &[])
            .unwrap()
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![0.0, 0.0, 1.0, 1.5, 2.0]);
    }

    #[test]
    fn selu_supports_f16_f64_and_bf16() {
        let values = [-1.0f32, 0.0, 2.0];
        let expected: Vec<f32> = values
            .iter()
            .map(|&x| {
                Activation::Selu {
                    alpha: SELU_ALPHA_DEFAULT,
                    gamma: SELU_GAMMA_DEFAULT,
                }
                .apply(x)
            })
            .collect();
        let kernel = ActivationKernel {
            activation: Activation::Selu {
                alpha: SELU_ALPHA_DEFAULT,
                gamma: SELU_GAMMA_DEFAULT,
            },
        };

        let x16 = Owned::f16(&[3], &values);
        let mut out16 = Owned::zeros(DataType::Float16, &[3]);
        kernel
            .execute(&[x16.view()], &mut [out16.view_mut()])
            .unwrap();
        for (got, want) in out16.to_f16_as_f32().into_iter().zip(&expected) {
            assert!((got - want).abs() < 1e-3, "got {got}, want {want}");
        }

        let values64 = [-1.234_567_890_123_f64, 0.0, 2.345_678_901_234];
        let x64 = Owned::f64(&[3], &values64);
        let mut out64 = Owned::zeros(DataType::Float64, &[3]);
        kernel
            .execute(&[x64.view()], &mut [out64.view_mut()])
            .unwrap();
        let expected64 = values64.map(|x| {
            f64::from(SELU_GAMMA_DEFAULT)
                * if x > 0.0 {
                    x
                } else {
                    f64::from(SELU_ALPHA_DEFAULT) * x.exp_m1()
                }
        });
        for (got, want) in out64.to_f64().into_iter().zip(expected64) {
            assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
        }

        let xbf16 = Owned::bf16(&[3], &values);
        let mut outbf16 = Owned::zeros(DataType::BFloat16, &[3]);
        kernel
            .execute(&[xbf16.view()], &mut [outbf16.view_mut()])
            .unwrap();
        for (got, want) in outbf16.to_bf16_as_f32().into_iter().zip(&expected) {
            assert!((got - want).abs() < 1e-2, "got {got}, want {want}");
        }
    }

    #[test]
    fn thresholded_relu_supports_f16_f64_and_bf16() {
        let values = [-1.0f32, 1.0, 1.5];
        let expected = [0.0f32, 0.0, 1.5];
        let kernel = ActivationKernel {
            activation: Activation::ThresholdedRelu { alpha: 1.0 },
        };

        let x16 = Owned::f16(&[3], &values);
        let mut out16 = Owned::zeros(DataType::Float16, &[3]);
        kernel
            .execute(&[x16.view()], &mut [out16.view_mut()])
            .unwrap();
        assert_eq!(out16.to_f16_as_f32(), expected);

        let values64 = [-1.234_567_890_123_f64, 1.0, 1.234_567_890_123];
        let x64 = Owned::f64(&[3], &values64);
        let mut out64 = Owned::zeros(DataType::Float64, &[3]);
        kernel
            .execute(&[x64.view()], &mut [out64.view_mut()])
            .unwrap();
        let expected64 = [0.0, 0.0, values64[2]];
        for (got, want) in out64.to_f64().into_iter().zip(expected64) {
            assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
        }

        let xbf16 = Owned::bf16(&[3], &values);
        let mut outbf16 = Owned::zeros(DataType::BFloat16, &[3]);
        kernel
            .execute(&[xbf16.view()], &mut [outbf16.view_mut()])
            .unwrap();
        assert_eq!(outbf16.to_bf16_as_f32(), expected);
    }

    #[test]
    fn swish_default_and_alpha() {
        let x = Owned::f32(&[3], &[-1.0, 0.0, 2.0]);
        let mut out = Owned::zeros_f32(&[3]);
        // alpha=1 (SiLU): y = x·sigmoid(x).
        ActivationKernel {
            activation: Activation::Swish { alpha: 1.0 },
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        let sig = |z: f32| 1.0 / (1.0 + (-z).exp());
        let want = [-sig(-1.0), 0.0, 2.0 * sig(2.0)];
        for (g, w) in out.to_f32().iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "got {g}, want {w}");
        }
        // alpha=2: y = x·sigmoid(2x).
        ActivationKernel {
            activation: Activation::Swish { alpha: 2.0 },
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        let want2 = [-sig(-2.0), 0.0, 2.0 * sig(4.0)];
        for (g, w) in out.to_f32().iter().zip(&want2) {
            assert!((g - w).abs() < 1e-6, "got {g}, want {w}");
        }
    }

    #[test]
    fn silu_contiguous_matches_reference() {
        // Exact f64 reference SiLU used to pin the vectorized MLAS path.
        fn silu_ref(x: f64) -> f64 {
            if x >= 0.0 {
                x / (1.0 + (-x).exp())
            } else if x == f64::NEG_INFINITY {
                0.0
            } else {
                let e = x.exp();
                x * e / (1.0 + e)
            }
        }

        // Dense range spanning the MLAS clamp boundary plus extreme finite
        // magnitudes that fall well outside the [-18, 18] logistic clamp.
        let mut xs: Vec<f32> = Vec::new();
        let mut v = -50.0f32;
        while v <= 50.0 {
            xs.push(v);
            v += 0.25;
        }
        xs.extend_from_slice(&[
            1e30, -1e30, 1e-30, -1e-30, 18.0, -18.0, 18.5, -18.5, 17.5, -17.5, -0.0, 0.0,
        ]);

        let mut out = vec![0.0; xs.len()];
        silu_f32_slice(&xs, &mut out);

        for (got, input) in out.into_iter().zip(xs) {
            let want = silu_ref(input as f64);
            let abs_err = (got as f64 - want).abs();
            let rel_err = if want.abs() > 1.0 {
                abs_err / want.abs()
            } else {
                abs_err
            };
            // In-range region matches ORT's logistic approximation; extremes are
            // recomputed exactly. Both stay within a tight tolerance.
            assert!(
                abs_err <= 2e-6 || rel_err <= 2e-6,
                "silu({input}) = {got}, want {want}, abs_err {abs_err}, rel_err {rel_err}"
            );
        }
    }

    /// The zero-copy fast path forms `&[f32]` and `&mut [f32]` over raw tensor
    /// pointers, which is only sound when both tensors are dense f32, agree on
    /// shape and strides, and do not overlap in memory. This proves the guard
    /// declines every layout that would make that unsound -- and that a genuine
    /// dense, disjoint pair still takes it. Without the decline, aliasing would
    /// be undefined behaviour rather than a slower answer.
    #[test]
    fn contiguous_f32_fast_path_declines_every_unsafe_layout() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
        use onnx_runtime_ir::{DataType, DeviceId};

        let must_not_run =
            |_: &[f32], _: &mut [f32]| panic!("fast path ran on a layout it must decline");
        let shape = [4usize];
        let dense = [1i64];

        // 1. dtype mismatch: an f64 input can never be reinterpreted as f32.
        let in64 = [1.0f64, 2.0, 3.0, 4.0];
        let mut out32 = [0.0f32; 4];
        let iv = TensorView::new(
            DevicePtr(in64.as_ptr() as *const _),
            DataType::Float64,
            &shape,
            &dense,
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(out32.as_mut_ptr() as *mut _),
            DataType::Float32,
            &shape,
            &dense,
            DeviceId::cpu(),
        );
        assert!(
            !contiguous_f32(&iv, &mut ov, must_not_run),
            "dtype mismatch must decline the fast path"
        );

        // 2. non-dense strides (a broadcast stride of 0 is not a dense layout).
        let bcast = [0i64];
        let src = [1.0f32; 4];
        let mut dst = [0.0f32; 4];
        let iv = TensorView::new(
            DevicePtr(src.as_ptr() as *const _),
            DataType::Float32,
            &shape,
            &bcast,
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(dst.as_mut_ptr() as *mut _),
            DataType::Float32,
            &shape,
            &bcast,
            DeviceId::cpu(),
        );
        assert!(
            !contiguous_f32(&iv, &mut ov, must_not_run),
            "non-dense strides must decline the fast path"
        );

        // 3. aliasing: input and output over the very same buffer.
        let mut buf = [1.0f32, 2.0, 3.0, 4.0];
        let ptr = buf.as_mut_ptr();
        let iv = TensorView::new(
            DevicePtr(ptr as *const _),
            DataType::Float32,
            &shape,
            &dense,
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(ptr as *mut _),
            DataType::Float32,
            &shape,
            &dense,
            DeviceId::cpu(),
        );
        assert!(
            !contiguous_f32(&iv, &mut ov, must_not_run),
            "aliasing input/output must decline the fast path"
        );

        // 4. reversed dense strides (negative stride on non-unit axis): origin
        //    points at the end of storage, so forming a forward slice would OOB.
        let mut rev_out = [0.0f32; 4];
        let rev_strides = [-1i64];
        let rev_iv = TensorView::new(
            DevicePtr(unsafe { src.as_ptr().add(3).cast() }),
            DataType::Float32,
            &shape,
            &rev_strides,
            DeviceId::cpu(),
        );
        let mut rev_ov = TensorMut::new(
            DevicePtrMut(unsafe { rev_out.as_mut_ptr().add(3).cast() }),
            DataType::Float32,
            &shape,
            &rev_strides,
            DeviceId::cpu(),
        );
        assert!(
            !contiguous_f32(&rev_iv, &mut rev_ov, must_not_run),
            "negative-stride dense view must decline the fast path"
        );

        // 5. non-host device and unaligned pointers must decline.
        let cuda_iv = TensorView::new(
            DevicePtr(src.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &dense,
            DeviceId::cuda(0),
        );
        let mut host_ov = TensorMut::new(
            DevicePtrMut(dst.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &dense,
            DeviceId::cpu(),
        );
        assert!(
            !contiguous_f32(&cuda_iv, &mut host_ov, must_not_run),
            "non-host device must decline the fast path"
        );
        let mut raw_bytes = [0u32; 8];
        let mut unaligned_ov = TensorMut::new(
            DevicePtrMut(unsafe { raw_bytes.as_mut_ptr().cast::<u8>().add(1).cast() }),
            DataType::Float32,
            &shape,
            &dense,
            DeviceId::cpu(),
        );
        assert!(
            !contiguous_f32(
                &TensorView::new(
                    DevicePtr(src.as_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &dense,
                    DeviceId::cpu()
                ),
                &mut unaligned_ov,
                must_not_run
            ),
            "unaligned output must decline the fast path"
        );

        // 6. empty tensor: null pointers decline so `validate()` surfaces
        //    InvalidTensorView, while valid dangling pointers no-op safely.
        let empty_shape = [0usize];
        let null_iv = TensorView::new(
            DevicePtr(std::ptr::null()),
            DataType::Float32,
            &empty_shape,
            &dense,
            DeviceId::cpu(),
        );
        let mut null_ov = TensorMut::new(
            DevicePtrMut(std::ptr::null_mut()),
            DataType::Float32,
            &empty_shape,
            &dense,
            DeviceId::cpu(),
        );
        assert!(
            !contiguous_f32(&null_iv, &mut null_ov, must_not_run),
            "null pointer must decline the fast path even for empty shapes"
        );
        let empty_iv = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &empty_shape,
            &dense,
            DeviceId::cpu(),
        );
        let mut empty_ov = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &empty_shape,
            &dense,
            DeviceId::cpu(),
        );
        assert!(
            contiguous_f32(&empty_iv, &mut empty_ov, must_not_run),
            "valid empty dense view should no-op without calling kernel"
        );

        // Control: distinct dense f32 buffers of equal shape -- the fast path
        // must run, including on genuinely uninitialized output storage.
        let src = [1.0f32, 2.0, 3.0, 4.0];
        let mut dst = [std::mem::MaybeUninit::<f32>::uninit(); 4];
        let iv = TensorView::new(
            DevicePtr(src.as_ptr() as *const _),
            DataType::Float32,
            &shape,
            &dense,
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(dst.as_mut_ptr() as *mut _),
            DataType::Float32,
            &shape,
            &dense,
            DeviceId::cpu(),
        );
        let ran = std::sync::atomic::AtomicBool::new(false);
        let took = contiguous_f32(&iv, &mut ov, |i, o| {
            ran.store(true, std::sync::atomic::Ordering::Relaxed);
            o.copy_from_slice(i);
        });
        assert!(
            took && ran.load(std::sync::atomic::Ordering::Relaxed),
            "distinct dense f32 tensors must take the fast path"
        );
        let initialized: [f32; 4] = dst.map(|slot| unsafe { slot.assume_init() });
        assert_eq!(
            initialized, src,
            "the fast-path kernel must have written the output"
        );

        // End-to-end ActivationKernel::Silu on uninitialized output storage.
        let mut silu_uninit = [std::mem::MaybeUninit::<f32>::uninit(); 4];
        let mut silu_ov = TensorMut::new(
            DevicePtrMut(silu_uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &dense,
            DeviceId::cpu(),
        );
        ActivationKernel {
            activation: Activation::Silu,
        }
        .execute(&[iv], std::slice::from_mut(&mut silu_ov))
        .unwrap();
        let silu_got: [f32; 4] = silu_uninit.map(|slot| unsafe { slot.assume_init() });
        for (&g, &x) in silu_got.iter().zip(&src) {
            let want = silu(x);
            assert!((g - want).abs() <= 1e-5, "silu({x}): {g} vs {want}");
        }
    }

    #[test]
    fn bf16_and_aliased_activations_match_scalar_above_simd_threshold() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        let n = 64usize;
        let shape = [n];
        let strides = [1i64];
        let xs: Vec<f32> = (0..n).map(|i| -4.0 + i as f32 * 0.13).collect();
        let activations = [
            Activation::Silu,
            Activation::Elu { alpha: 1.2 },
            Activation::Selu {
                alpha: SELU_ALPHA_DEFAULT,
                gamma: SELU_GAMMA_DEFAULT,
            },
            Activation::LeakyRelu { alpha: 0.1 },
            Activation::HardSigmoid {
                alpha: 0.2,
                beta: 0.5,
            },
            Activation::ThresholdedRelu { alpha: 0.5 },
            Activation::Celu {
                alpha: 1.2,
                require_same_dtype: false,
            },
            Activation::Mish,
            Activation::Swish { alpha: 1.702 },
            Activation::Swish { alpha: -0.5 },
        ];
        for activation in activations {
            // BF16 fused narrowing onto uninitialized output storage.
            let x_bf16 = Owned::bf16(&shape, &xs);
            let rounded = x_bf16.to_bf16_as_f32();
            let mut uninit = vec![std::mem::MaybeUninit::<u16>::uninit(); n];
            let mut out_view = TensorMut::new(
                DevicePtrMut(uninit.as_mut_ptr().cast()),
                DataType::BFloat16,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            ActivationKernel { activation }
                .execute(&[x_bf16.view()], std::slice::from_mut(&mut out_view))
                .unwrap();
            let got_bf16: Vec<f32> = uninit
                .into_iter()
                .map(|slot| half::bf16::from_bits(unsafe { slot.assume_init() }).to_f32())
                .collect();
            for (idx, (&x, &g)) in rounded.iter().zip(&got_bf16).enumerate() {
                let want = half::bf16::from_f32(activation.apply(x)).to_f32();
                let tol = (want.abs() * 2e-2).max(1e-2);
                assert!(
                    (g - want).abs() <= tol,
                    "{} bf16 idx={idx} x={x}: got={g} want={want}",
                    activation.name()
                );
            }

            // Exact in-place aliased f32 storage.
            let mut aliased = xs.clone();
            let ptr = aliased.as_mut_ptr();
            let iv = TensorView::new(
                DevicePtr(ptr.cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let mut ov = TensorMut::new(
                DevicePtrMut(ptr.cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            ActivationKernel { activation }
                .execute(&[iv], std::slice::from_mut(&mut ov))
                .unwrap();
            for (idx, (&x, &g)) in xs.iter().zip(&aliased).enumerate() {
                let want = activation.apply(x);
                let tol = (want.abs() * 1e-5).max(1e-5);
                assert!(
                    (g - want).abs() <= tol,
                    "{} aliased f32 idx={idx} x={x}: got={g} want={want}",
                    activation.name()
                );
            }
        }
    }

    #[test]
    fn silu_in_range_region_is_bit_close() {
        // Pin the in-range band ([-18, 18]) against the exact reference. The MLAS
        // approximation is ORT's routine; hold it to a tight tolerance so future
        // regressions surface.
        let mut xs: Vec<f32> = Vec::new();
        let mut v = -18.0f32;
        while v <= 18.0 {
            xs.push(v);
            v += 0.1;
        }
        let n = xs.len();
        let x = Owned::f32(&[n], &xs);
        let mut out = Owned::zeros_f32(&[n]);
        ActivationKernel {
            activation: Activation::Silu,
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        for (got, input) in out.to_f32().into_iter().zip(xs) {
            let want = (input as f64) / (1.0 + (-input as f64).exp());
            let abs_err = (got as f64 - want).abs();
            let rel_err = if want.abs() > 1.0 {
                abs_err / want.abs()
            } else {
                abs_err
            };
            assert!(
                abs_err <= 1e-5 || rel_err <= 1e-5,
                "silu({input}) = {got}, want {want}, abs_err {abs_err}"
            );
        }
    }

    #[test]
    fn silu_handles_infinities_and_nan() {
        let xs = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        let x = Owned::f32(&[3], &xs);
        let mut out = Owned::zeros_f32(&[3]);
        ActivationKernel {
            activation: Activation::Silu,
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        let got = out.to_f32();
        assert_eq!(got[0], f32::INFINITY, "SiLU(+Inf) must be +Inf");
        assert_eq!(got[1], 0.0, "SiLU(-Inf) must be 0");
        assert!(got[2].is_nan(), "SiLU(NaN) must be NaN");
    }

    #[test]
    fn silu_f16_and_bf16_match_scalar_reference() {
        // 329 values exercise SIMD remainders and the MLAS clamp boundary.
        let mut xs = Vec::new();
        let mut value = -20.0f32;
        while value <= 20.0 {
            xs.push(value);
            value += 0.125;
        }
        xs.extend_from_slice(&[
            -1e4,
            1e4,
            -18.5,
            18.5,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
            -0.0,
        ]);
        let kernel = ActivationKernel {
            activation: Activation::Silu,
        };

        let f16_input = Owned::f16(&[xs.len()], &xs);
        let f16_reference_input = f16_input.to_f16_as_f32();
        let f16_reference_values: Vec<_> = f16_reference_input.into_iter().map(silu).collect();
        let f16_reference = Owned::f16(&[xs.len()], &f16_reference_values);
        let mut f16_output = Owned::zeros(DataType::Float16, &[xs.len()]);
        kernel
            .execute(&[f16_input.view()], &mut [f16_output.view_mut()])
            .unwrap();
        for (got, expected) in f16_output
            .to_f16_as_f32()
            .into_iter()
            .zip(f16_reference.to_f16_as_f32())
        {
            assert!(
                got == expected
                    || (got - expected).abs() <= 1e-3 * expected.abs().max(1.0)
                    || (got.is_nan() && expected.is_nan()),
                "f16 SiLU got {got}, expected {expected}"
            );
        }

        let bf16_input = Owned::bf16(&[xs.len()], &xs);
        let bf16_reference_input = bf16_input.to_bf16_as_f32();
        let bf16_reference_values: Vec<_> = bf16_reference_input.into_iter().map(silu).collect();
        let bf16_reference = Owned::bf16(&[xs.len()], &bf16_reference_values);
        let mut bf16_output = Owned::zeros(DataType::BFloat16, &[xs.len()]);
        kernel
            .execute(&[bf16_input.view()], &mut [bf16_output.view_mut()])
            .unwrap();
        for (got, expected) in bf16_output
            .to_bf16_as_f32()
            .into_iter()
            .zip(bf16_reference.to_bf16_as_f32())
        {
            assert!(
                got == expected
                    || (got - expected).abs() <= 1e-3 * expected.abs().max(1.0)
                    || (got.is_nan() && expected.is_nan()),
                "bf16 SiLU got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn silu_strided_falls_back_correctly() {
        let mut x = Owned::f32(&[2, 2], &[-2.0, -1.0, 1.0, 2.0]);
        x.strides = vec![1, 2];
        let mut out = Owned::zeros_f32(&[2, 2]);
        ActivationKernel {
            activation: Activation::Silu,
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        let logical = [-2.0f32, 1.0, -1.0, 2.0];
        for (got, input) in out.to_f32().into_iter().zip(logical) {
            let want = input * (1.0 / (1.0 + (-input).exp()));
            assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
        }
    }

    #[test]
    fn silu_unit_dim_and_row_strided_slices_hit_fast_path() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        // Simulates `Slice(ffn_up)` on Phi-4 decode (`[1, 1, 64]`, strides `[128, 128, 1]`)
        // and parallel prefill (`[1, 64, 1088]`, strides `[139264, 2176, 1]`, > 65,536 elems).
        for (rows, cols) in [(1usize, 64usize), (64, 1088)] {
            let row_stride = cols * 2;
            let backing: Vec<f32> = (0..rows * row_stride)
                .map(|i| (((i * 19) % 41) as f32 - 20.0) * 0.25)
                .collect();
            let shape = [1usize, rows, cols];
            let strides = [(rows * row_stride) as i64, row_stride as i64, 1];
            let in_view = TensorView::new(
                DevicePtr(backing.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let mut out_data = vec![f32::NAN; rows * cols];
            let out_strides = [(rows * cols) as i64, cols as i64, 1];
            let mut out_view = TensorMut::new(
                DevicePtrMut(out_data.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &out_strides,
                DeviceId::cpu(),
            );
            assert!(contiguous_f32(&in_view, &mut out_view, silu_f32_slice));
            let mut expected = vec![0.0f32; cols];
            for r in 0..rows {
                silu_f32_slice(
                    &backing[r * row_stride..r * row_stride + cols],
                    &mut expected,
                );
                assert_eq!(
                    &out_data[r * cols..(r + 1) * cols],
                    expected.as_slice(),
                    "rows={rows} row={r}"
                );
            }
        }
    }

    #[test]
    fn activations_f64_celu28_swish_parallel_inplace_and_host_miri() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        // 1. Float64 ActivationKernel: parallel direct uninit write + exact in-place + Swish ±Inf.
        let n = if cfg!(miri) { 80usize } else { 70_000usize };
        let vals: Vec<f64> = (0..n)
            .map(|i| match i {
                0 => f64::NEG_INFINITY,
                1 => f64::INFINITY,
                2 => f64::NAN,
                3 => -0.0,
                _ => ((i % 31) as f64 - 15.0) * 0.35,
            })
            .collect();
        let shape = [n];
        let strides = [1i64];
        for act in [
            Activation::Swish { alpha: 2.0 },
            Activation::Swish { alpha: -1.5 },
            Activation::Elu { alpha: 1.25 },
            Activation::Mish,
            Activation::Silu,
        ] {
            let mut uninit = vec![MaybeUninit::<f64>::uninit(); n];
            let iv = TensorView::new(
                DevicePtr(vals.as_ptr().cast()),
                DataType::Float64,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let ov = TensorMut::new(
                DevicePtrMut(uninit.as_mut_ptr().cast()),
                DataType::Float64,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let kernel = ActivationKernel { activation: act };
            assert!(!kernel.uses_workspace());
            kernel.execute(&[iv], &mut [ov]).unwrap();
            let got: Vec<f64> = uninit
                .into_iter()
                .map(|s| unsafe { s.assume_init() })
                .collect();
            for (&x, &g) in vals.iter().zip(&got) {
                let w = act.apply_f64(x);
                if w.is_nan() {
                    assert!(g.is_nan(), "{}: x={x} got={g}", act.name());
                } else if w.is_infinite() {
                    assert_eq!(g, w, "{}: x={x}", act.name());
                } else {
                    assert!(
                        (g - w).abs() <= 1e-13 * w.abs().max(1.0),
                        "{}: x={x} got={g} want={w}",
                        act.name()
                    );
                }
            }
            // ONNX Swish-24 preserves exact IEEE `Mul(X, Sigmoid(alpha * X))`
            // semantics (`±Inf * 0 = NaN`).
            if let Activation::Swish { alpha } = act {
                if alpha > 0.0 {
                    assert!(got[0].is_nan());
                    assert_eq!(got[1], f64::INFINITY);
                } else {
                    assert_eq!(got[0], f64::NEG_INFINITY);
                    assert!(got[1].is_nan());
                }
            }
        }

        // Exact same-origin in-place f64.
        let mut inplace = vals.clone();
        let ptr = inplace.as_mut_ptr();
        let iv = TensorView::new(
            DevicePtr(ptr.cast_const().cast()),
            DataType::Float64,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let ov = TensorMut::new(
            DevicePtrMut(ptr.cast()),
            DataType::Float64,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        ActivationKernel {
            activation: Activation::Swish { alpha: 1.5 },
        }
        .execute(&[iv], &mut [ov])
        .unwrap();
        assert!(inplace[0].is_nan());
        assert!(inplace[2].is_nan());

        // 2. Swish f32 contiguous fast path: preserves ONNX Swish-24 `±Inf * 0 = NaN`
        //    and `-finite * +0 = -0.0`.
        let swish_in = Owned::f32(&[4], &[f32::NEG_INFINITY, f32::INFINITY, -1.0e38, 2.0]);
        let mut swish_out = Owned::zeros_f32(&[4]);
        ActivationKernel {
            activation: Activation::Swish { alpha: 2.0 },
        }
        .execute(&[swish_in.view()], &mut [swish_out.view_mut()])
        .unwrap();
        assert!(swish_out.to_f32()[0].is_nan());
        assert_eq!(swish_out.to_f32()[1], f32::INFINITY);
        assert_eq!(swish_out.to_f32()[2].to_bits(), (-0.0f32).to_bits());

        // 3. Celu28Kernel: uses_workspace() == false, direct uninit bf16/f64, in-place, host guard.
        // (`half::f16::from_f32` emits aarch64 `fcvt` inline asm unsupported by Miri.)
        let celu28 = Celu28Kernel { alpha: 1.5 };
        assert!(!celu28.uses_workspace());
        let bf16_in: Vec<half::bf16> = [-2.0f32, -0.5, 0.0, 1.5]
            .into_iter()
            .map(half::bf16::from_f32)
            .collect();
        let mut bf16_uninit = [MaybeUninit::<half::bf16>::uninit(); 4];
        let iv_bf = TensorView::new(
            DevicePtr(bf16_in.as_ptr().cast()),
            DataType::BFloat16,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        let ov_bf = TensorMut::new(
            DevicePtrMut(bf16_uninit.as_mut_ptr().cast()),
            DataType::BFloat16,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        celu28.execute(&[iv_bf], &mut [ov_bf]).unwrap();
        let got_bf: Vec<f32> = bf16_uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() }.to_f32())
            .collect();
        assert_eq!(got_bf[2], 0.0);
        assert_eq!(got_bf[3], 1.5);

        let mut f64_uninit = vec![MaybeUninit::<f64>::uninit(); n];
        let iv64 = TensorView::new(
            DevicePtr(vals.as_ptr().cast()),
            DataType::Float64,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let ov64 = TensorMut::new(
            DevicePtrMut(f64_uninit.as_mut_ptr().cast()),
            DataType::Float64,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        celu28.execute(&[iv64], &mut [ov64]).unwrap();
        let got64: Vec<f64> = f64_uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert_eq!(got64[1], f64::INFINITY);
        assert!(got64[2].is_nan());

        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f64>::dangling().as_ptr().cast()),
            DataType::Float64,
            &shape,
            &strides,
            DeviceId::cuda(0),
        );
        assert!(
            celu28
                .execute(&[iv64], std::slice::from_mut(&mut gpu_out))
                .is_err()
        );
    }
}

/// SiLU numerical, lane-boundary and scheduling contracts.
#[cfg(test)]
mod native_silu_contract {
    use super::*;
    use crate::kernels::simd_activations::{PAR_MIN_LEN, parallel_dispatches, serial_scope};

    fn values(n: usize) -> Vec<f32> {
        let edges = [
            -104.0,
            -103.0,
            -100.0,
            -90.0,
            -88.7,
            -88.0,
            -87.5,
            -87.0,
            -80.0,
            -50.0,
            -20.0,
            -18.000002,
            -18.0,
            18.0,
            18.000002,
            50.0,
            f32::MIN,
            f32::MAX,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -0.0,
            0.0,
            -f32::from_bits(1),
            f32::from_bits(1),
            f32::NAN,
        ];
        (0..n).map(|i| edges[i % edges.len()]).collect()
    }

    #[test]
    fn native_silu_preserves_tails_special_values_and_lane_positions() {
        // Rotation puts every boundary in every SIMD lane and scalar tail.
        for n in [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 8191, 8192, 8193] {
            for rotation in 0..4 {
                let mut input = values(n + rotation);
                input.drain(..rotation);
                let mut storage = vec![123.0; n + 2];
                serial_scope(|| {
                    silu_f32_slice(&input, &mut storage[1..n + 1]);
                });
                assert_eq!(storage[0], 123.0);
                assert_eq!(storage[n + 1], 123.0);
                for (&x, &got) in input.iter().zip(&storage[1..n + 1]) {
                    if x.is_nan() {
                        assert!(got.is_nan());
                    } else if !x.is_finite() || x.abs() > 18.0 || x == 0.0 {
                        // Contract: staged f64 exp rounded to f32, followed by
                        // stable f32 arithmetic, matching the existing scalar EP.
                        let want = if x >= 0.0 {
                            x / (1.0 + (-(x as f64)).exp() as f32)
                        } else if x == f32::NEG_INFINITY {
                            0.0
                        } else {
                            let e = (x as f64).exp() as f32;
                            (x * e) / (1.0 + e)
                        };
                        assert_eq!(got.to_bits(), want.to_bits(), "n={n} x={x}");
                    } else {
                        let x64 = x as f64;
                        let want = x64 / (1.0 + (-x64).exp());
                        assert!(
                            (got as f64 - want).abs() <= 2e-6 * want.abs().max(1.0),
                            "n={n} x={x}: got {got}, want {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn native_silu_dense_band_agrees_with_independent_f64_formula() {
        let input: Vec<_> = (0..=36000)
            .map(|i| i as f32 / 1000.0 - 18.0)
            .chain([f32::from_bits(0xc003_911d), f32::from_bits(0xc10d_ae0c)])
            .collect();
        let mut output = vec![0.0; input.len()];
        silu_f32_slice(&input, &mut output);
        #[cfg(target_arch = "x86_64")]
        for &bits in &[0xc003_911d_u32, 0xc10d_ae0c_u32] {
            let x = f32::from_bits(bits);
            let mut got = [0.0f32];
            silu_f32_chunk(&[x], &mut got);
            assert_eq!(
                got[0].to_bits(),
                silu(x).to_bits(),
                "x=0x{bits:08x} must match scalar silu bit-for-bit"
            );
        }
        for (&x, &got) in input.iter().zip(&output) {
            let x = x as f64;
            let want = x / (1.0 + (-x).exp());
            assert!(
                (got as f64 - want).abs() <= 2e-6 * want.abs().max(1.0),
                "x={x}: got {got}, want {want}"
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn native_silu_repairs_only_exceptional_vector_lanes() {
        for n in [4usize, 7, 8, 17, 127, 128, 129, 8191, 8192, 8193] {
            let mut input = vec![0.5f32; n];
            let mut storage = vec![123.0; n + 2];
            let before = NATIVE_SILU_REPAIR_ELEMENTS.with(std::cell::Cell::get);
            silu_f32_neon::<true, true>(&input, &mut storage[1..n + 1]);
            assert_eq!(
                NATIVE_SILU_REPAIR_ELEMENTS.with(std::cell::Cell::get),
                before,
                "ordinary lanes must not trigger repairs"
            );
            let vector_end = n / 4 * 4;
            let mut slots: Vec<_> = (0..4).chain(vector_end.saturating_sub(4)..n).collect();
            if n == 128 {
                slots.extend(0..n);
            }
            slots.sort_unstable();
            slots.dedup();
            for slot in slots {
                for value in [
                    -103.0,
                    18.000002,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                ] {
                    input[slot] = value;
                    let before = NATIVE_SILU_REPAIR_ELEMENTS.with(std::cell::Cell::get);
                    silu_f32_neon::<true, true>(&input, &mut storage[1..n + 1]);
                    assert_eq!(
                        NATIVE_SILU_REPAIR_ELEMENTS.with(std::cell::Cell::get) - before,
                        usize::from(slot < vector_end),
                        "n={n} slot={slot}: only exceptional vector lanes need repair"
                    );
                    let want = silu(value);
                    if want.is_nan() {
                        assert!(storage[slot + 1].is_nan());
                    } else {
                        assert_eq!(storage[slot + 1].to_bits(), want.to_bits());
                    }
                    assert_eq!(storage[0], 123.0);
                    assert_eq!(storage[n + 1], 123.0);
                    input[slot] = 0.5;
                }
            }
            // A full repair set takes a contiguous walk rather than decoding
            // each bit; partial groups include exactly their live vector bits.
            input.fill(-20.0);
            let before = NATIVE_SILU_REPAIR_ELEMENTS.with(std::cell::Cell::get);
            let dense_before = NATIVE_SILU_DENSE_REPAIR_BLOCKS.with(std::cell::Cell::get);
            silu_f32_neon::<true, true>(&input, &mut storage[1..n + 1]);
            assert_eq!(
                NATIVE_SILU_REPAIR_ELEMENTS.with(std::cell::Cell::get) - before,
                vector_end
            );
            assert_eq!(
                NATIVE_SILU_DENSE_REPAIR_BLOCKS.with(std::cell::Cell::get) - dense_before,
                vector_end.div_ceil(4 * u32::BITS as usize)
            );
            assert!(
                storage[1..n + 1]
                    .iter()
                    .all(|x| x.to_bits() == silu(-20.0).to_bits())
            );
            assert_eq!(storage[0], 123.0);
            assert_eq!(storage[n + 1], 123.0);
        }
    }

    /// Pin the captured pre-optimization native output bits on Apple ARM64, where
    /// the staged scalar libm contract and NEON baseline were measured.
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn native_silu_matches_preoptimization_output_bits() {
        let mut digest = 0xcbf2_9ce4_8422_2325u64;
        for mixed in [false, true] {
            for n in [0usize, 1, 3, 4, 7, 8, 17, 8191, 8192, 8193, 65541] {
                let mut state = 0x6a09_e667u32;
                let input: Vec<f32> = (0..n)
                    .map(|i| {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        if mixed && i % 97 == 0 {
                            [
                                f32::NAN,
                                f32::INFINITY,
                                f32::NEG_INFINITY,
                                -0.0,
                                0.0,
                                f32::from_bits(1),
                                -f32::from_bits(1),
                                -103.0,
                                -18.000002,
                                18.000002,
                                -18.0,
                                18.0,
                            ][(i / 97) % 12]
                        } else if mixed {
                            f32::from_bits(state)
                        } else {
                            (state >> 8) as f32 * (36.0 / 16777216.0) - 18.0
                        }
                    })
                    .collect();
                let mut output = vec![0.0; n];
                serial_scope(|| silu_f32_slice(&input, &mut output));
                for bits in std::iter::once(n as u32).chain(
                    output
                        .iter()
                        .map(|x| if x.is_nan() { 0x7fc0_0000 } else { x.to_bits() }),
                ) {
                    for byte in bits.to_le_bytes() {
                        digest ^= u64::from(byte);
                        digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                }
            }
        }
        assert_eq!(
            digest, 0x2259_da81_05d9_ccf1,
            "native SiLU output bits differ from the captured pre-optimization Apple ARM64 baseline"
        );
    }

    #[test]
    fn native_silu_parallel_dispatch_is_reachable_and_bit_invariant() {
        let input = values(PAR_MIN_LEN + 4101);
        let mut reference = vec![0.0; input.len()];
        serial_scope(|| silu_f32_slice(&input, &mut reference));
        let mut parallel = vec![0.0; input.len()];
        let before = parallel_dispatches();
        silu_f32_slice(&input, &mut parallel);
        if crate::task_runtime::width() > 1 {
            assert!(
                parallel_dispatches() > before,
                "native SiLU must reach the scheduler"
            );
        }
        for (&got, &want) in parallel.iter().zip(&reference) {
            if want.is_nan() {
                assert!(got.is_nan());
            } else {
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }
        for width in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(width)
                .build()
                .unwrap();
            let mut output = vec![0.0; input.len()];
            pool.install(|| {
                let before = parallel_dispatches();
                silu_f32_slice(&input, &mut output);
                assert_eq!(
                    parallel_dispatches(),
                    before,
                    "nested Rayon calls must remain serial"
                );
            });
            for (i, (&got, &want)) in output.iter().zip(&reference).enumerate() {
                if want.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), want.to_bits(), "pool={width} index={i}");
                }
            }
        }
    }
}

mod gated {
    use crate::dtype::{
        output_direct_write_eligible, slice_byte_range, to_dense, to_dense_f32_widen, write_dense,
        write_dense_f32_narrow,
    };
    use onnx_runtime_ep_api::standard_math::validate;
    use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
    use onnx_runtime_ir::{DataType, Node, standard_math::Math};

    pub(in crate::kernels) struct GatedActivationFactory;

    impl KernelFactory for GatedActivationFactory {
        fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
            Ok(Box::new(GatedActivationKernel(
                Math::from_node(node).map_err(EpError::KernelFailed)?,
            )))
        }
    }

    struct GatedActivationKernel(Math);

    const GELU_TANH_SCALE: f64 = 0.797_884_560_802_865_4;

    macro_rules! evaluate {
        ($name:ident, $float:ty, $erf:path) => {
            fn $name(
                op: Math,
                data: &mut [$float],
                b: &[$float],
                round: impl Fn($float) -> $float,
            ) {
                match op {
                    Math::SwiGlu { alpha } => {
                        let alpha = round(alpha as $float);
                        for (a, &b) in data.iter_mut().zip(b) {
                            let z = round(alpha * *a);
                            let e = (-z.abs()).exp();
                            let sigmoid = round(if z >= 0. { 1. / (1. + e) } else { e / (1. + e) });
                            *a = round(*a * sigmoid) * b;
                        }
                    }
                    Math::GeGlu { tanh } => {
                        for (a, &b) in data.iter_mut().zip(b) {
                            let x = *a;
                            let v = if tanh {
                                ((GELU_TANH_SCALE as $float)
                                    * (x + (0.044715 as $float) * x * x * x))
                                    .tanh()
                            } else {
                                $erf(x / (std::f64::consts::SQRT_2 as $float))
                            };
                            *a = (0.5 * x * (1. + v)) * b;
                        }
                    }
                    _ => unreachable!("registered gated activation"),
                }
            }
        };
    }
    evaluate!(eval_f32, f32, libm::erff);
    evaluate!(eval_f64, f64, libm::erf);

    impl Kernel for GatedActivationKernel {
        fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
            validate(self.0, inputs, outputs)?;
            let op = self.0.name();
            let x = &inputs[0];
            if x.numel() == 0 {
                return Ok(());
            }

            if x.dtype == DataType::Float64 {
                let mut a = to_dense::<f64>(x)?;
                let b = inputs
                    .get(1)
                    .map(to_dense::<f64>)
                    .transpose()?
                    .unwrap_or_default();
                eval_f64(self.0, &mut a, &b, |x| x);
                write_dense(&mut outputs[0], &a)
            } else if x.dtype == DataType::Float32 {
                let a = to_dense_f32_widen(op, x)?;
                let b = inputs
                    .get(1)
                    .map(|b| to_dense_f32_widen(op, b))
                    .transpose()?;
                let b_slice: &[f32] = b.as_deref().unwrap_or(&[]);
                let read_ranges = [slice_byte_range(&a), slice_byte_range(b_slice)];
                let kind = self.0;
                if output_direct_write_eligible(&outputs[0], a.len(), &read_ranges) {
                    // SAFETY: `output_direct_write_eligible` verified host-accessible,
                    // aligned, contiguous Float32 storage of `a.len()` elements disjoint
                    // from both `a` and `b_slice`. Writing through `&mut [MaybeUninit<f32>]`
                    // stays sound on uninitialized `HostAllocator` outputs.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            outputs[0].data_ptr_mut::<std::mem::MaybeUninit<f32>>(),
                            a.len(),
                        )
                    };
                    let eval_pair =
                        |a_in: &[f32], b_in: &[f32], out: &mut [std::mem::MaybeUninit<f32>]| {
                            match kind {
                                Math::SwiGlu { alpha } => {
                                    for ((o, &av), &bv) in out.iter_mut().zip(a_in).zip(b_in) {
                                        let z = alpha * av;
                                        let e = (-z.abs()).exp();
                                        let sigmoid =
                                            if z >= 0. { 1. / (1. + e) } else { e / (1. + e) };
                                        o.write((av * sigmoid) * bv);
                                    }
                                }
                                Math::GeGlu { tanh } => {
                                    for ((o, &xv), &bv) in out.iter_mut().zip(a_in).zip(b_in) {
                                        let v = if tanh {
                                            ((GELU_TANH_SCALE as f32)
                                                * (xv + 0.044715_f32 * xv * xv * xv))
                                                .tanh()
                                        } else {
                                            libm::erff(xv / (std::f64::consts::SQRT_2 as f32))
                                        };
                                        o.write((0.5 * xv * (1. + v)) * bv);
                                    }
                                }
                                _ => unreachable!("registered gated activation"),
                            }
                        };
                    #[cfg(not(miri))]
                    if dst.len() >= 16 * 1024 {
                        crate::task_runtime::chunks_mut(dst, 4096, 4, |chunk, out_chunk| {
                            let start = chunk * 4096;
                            let end = start + out_chunk.len();
                            eval_pair(&a[start..end], &b_slice[start..end], out_chunk);
                        });
                        return Ok(());
                    }
                    eval_pair(&a, b_slice, dst);
                    return Ok(());
                }

                let mut owned = a.into_owned();
                #[cfg(not(miri))]
                if owned.len() >= 16 * 1024 {
                    crate::task_runtime::chunks_mut(&mut owned, 4096, 4, |chunk, out_chunk| {
                        let start = chunk * 4096;
                        let end = start + out_chunk.len();
                        eval_f32(kind, out_chunk, &b_slice[start..end], |v| v);
                    });
                    return write_dense_f32_narrow(op, &mut outputs[0], &owned);
                }
                eval_f32(kind, &mut owned, b_slice, |v| v);
                write_dense_f32_narrow(op, &mut outputs[0], &owned)
            } else {
                let mut a = to_dense_f32_widen(op, x)?.into_owned();
                let b = inputs
                    .get(1)
                    .map(|b| to_dense_f32_widen(op, b))
                    .transpose()?
                    .unwrap_or_default();
                eval_f32(self.0, &mut a, &b, |v| match x.dtype {
                    DataType::Float16 => half::f16::from_f32(v).to_f32(),
                    DataType::BFloat16 => half::bf16::from_f32(v).to_f32(),
                    _ => v,
                });
                write_dense_f32_narrow(op, &mut outputs[0], &a)
            }
        }

        fn supports_strided_input(&self, _: usize) -> bool {
            true
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::kernels::testutil::Owned;

        #[test]
        fn gated_activation_rejects_broadcasting_before_writing() {
            let a = Owned::f32(&[2, 1], &[1., 2.]);
            let b = Owned::f32(&[1, 2], &[1., 2.]);
            let mut y = Owned::zeros_f32(&[2, 1]);
            let err = GatedActivationKernel(Math::GeGlu { tanh: false })
                .execute(&[a.view(), b.view()], &mut [y.view_mut()])
                .unwrap_err();
            assert!(err.to_string().contains("no broadcasting"), "{err}");
            assert_eq!(y.to_f32(), &[0., 0.]);
        }

        #[test]
        fn swiglu_and_geglu_direct_write_and_parallel_chunks_match_reference() {
            use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
            use onnx_runtime_ir::DeviceId;

            // 8 full 4096-elem chunks + 137 tail elements -> 9 chunks over grain 4
            // = 2+ parallel worker tasks when `task_runtime::width() >= 2`.
            let n: usize = 8 * 4096 + 137;
            #[cfg(not(miri))]
            {
                let chunks = n.div_ceil(4096);
                if crate::task_runtime::width() >= 2 {
                    assert_ne!(
                        crate::task_runtime::testing::planned_backend(chunks, 4),
                        crate::task_runtime::Backend::Serial,
                        "9 chunks over grain 4 must fan out across multiple workers"
                    );
                }
            }
            let a_vals: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.0173).sin() * 4.0) - 0.5)
                .collect();
            let b_vals: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.0211).cos() * 2.0) + 0.25)
                .collect();
            let shape = [n];
            let strides = [1i64];
            let av = TensorView::new(
                DevicePtr(a_vals.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let bv = TensorView::new(
                DevicePtr(b_vals.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );

            for kind in [
                Math::SwiGlu { alpha: 1.0 },
                Math::GeGlu { tanh: false },
                Math::GeGlu { tanh: true },
            ] {
                let mut want = a_vals.clone();
                eval_f32(kind, &mut want, &b_vals, |v| v);

                // Typed f32 Vec guarantees 4-byte alignment so `output_direct_write_eligible`
                // deterministically fires; NaN poison proves every slot is overwritten.
                let mut out_buf = vec![f32::NAN; n];
                let ov = TensorMut::new(
                    DevicePtrMut(out_buf.as_mut_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                );
                GatedActivationKernel(kind)
                    .execute(&[av, bv], &mut [ov])
                    .unwrap();
                for (idx, (&g, &w)) in out_buf.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "{kind:?} mismatch at {idx}: got {g}, want {w}"
                    );
                }
            }
        }

        #[test]
        fn gated_activation_direct_write_accepts_uninitialized_output_buffer() {
            use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
            use onnx_runtime_ir::DeviceId;

            let a_vals = [-2.0f32, -0.5, 0.0, 0.5, 2.0, 3.5];
            let b_vals = [1.5f32, -1.0, 2.0, 0.25, -0.75, 1.25];
            let shape = [6usize];
            let strides = [1i64];
            let av = TensorView::new(
                DevicePtr(a_vals.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let bv = TensorView::new(
                DevicePtr(b_vals.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            for kind in [
                Math::SwiGlu { alpha: 1.0 },
                Math::GeGlu { tanh: false },
                Math::GeGlu { tanh: true },
            ] {
                let mut uninit = vec![std::mem::MaybeUninit::<f32>::uninit(); 6];
                let ov = TensorMut::new(
                    DevicePtrMut(uninit.as_mut_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                );
                GatedActivationKernel(kind)
                    .execute(&[av, bv], &mut [ov])
                    .unwrap();
                let got: Vec<f32> = uninit
                    .into_iter()
                    .map(|s| unsafe { s.assume_init() })
                    .collect();
                let mut want = a_vals.to_vec();
                eval_f32(kind, &mut want, &b_vals, |v| v);
                for (&g, &w) in got.iter().zip(&want) {
                    if cfg!(miri) {
                        assert!((g - w).abs() <= 1e-5, "{kind:?}: {g} vs {w}");
                    } else {
                        assert_eq!(g.to_bits(), w.to_bits(), "{kind:?}: {g} vs {w}");
                    }
                }
            }
        }
    }
}

pub(super) use gated::GatedActivationFactory;
