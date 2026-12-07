//! FP32 real and complex transforms with GPU radix-2 FFT and Bluestein convolution.

use std::sync::Arc;

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    dft::{self, DftMode},
};

use super::{
    Backend,
    fourier::{Fourier, Transform, checked_elements},
};

pub(super) struct Dft {
    mode: DftMode,
    default_axis: i64,
}

impl Dft {
    pub(super) fn parse(node: &Node, opset: u64, rank: usize) -> Option<Self> {
        let max_inputs = if opset >= 20 { 3 } else { 2 };
        if !node.is_default_domain()
            || node.op_type != "DFT"
            || opset < 17
            || rank < 2
            || !(1..=max_inputs).contains(&node.inputs.len())
            || !matches!(node.inputs.first(), Some(Some(_)))
            || !matches!(node.outputs.as_slice(), [Some(_)])
            || node
                .attributes
                .iter()
                .any(|(name, value)| match name.as_str() {
                    "inverse" | "onesided" => false,
                    "axis" if opset < 20 => value.as_int().is_none(),
                    _ => true,
                })
        {
            return None;
        }
        Some(Self {
            mode: DftMode::parse(node).ok()?,
            default_axis: dft::default_axis(node, opset),
        })
    }

    pub(super) fn supports(node: &Node, dtypes: &[DataType]) -> bool {
        dtypes.first() == Some(&DataType::Float32)
            && node.inputs.len() == dtypes.len()
            && node
                .inputs
                .iter()
                .zip(dtypes)
                .enumerate()
                .skip(1)
                .all(|(index, (slot, &dtype))| {
                    slot.is_none()
                        || if index == 1 {
                            dft::is_length_dtype(dtype)
                        } else {
                            dtype == DataType::Int64
                        }
                })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        let fourier = Fourier::new(self.mode, backend);
        Box::new(DftKernel {
            spec: self,
            fourier,
        })
    }
}

struct DftKernel {
    spec: Dft,
    fourier: Fourier,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift DFT: {reason}"))
}

pub(super) fn scalar(
    view: Option<&TensorView>,
    op: &str,
    name: &str,
    allow_i32: bool,
) -> Result<Option<i64>> {
    let Some(view) = view.filter(|view| !view.is_absent()) else {
        return Ok(None);
    };
    if !view.shape.is_empty()
        || !(view.dtype == DataType::Int64 || (allow_i32 && view.dtype == DataType::Int32))
    {
        return Err(EpError::KernelFailed(format!(
            "ML Drift {op}: {name} must be a supported integer scalar"
        )));
    }
    // SAFETY: the validated host scalar has the checked integer dtype.
    Ok(Some(unsafe {
        if view.dtype == DataType::Int32 {
            i64::from(view.data_ptr::<i32>().read_unaligned())
        } else {
            view.data_ptr::<i64>().read_unaligned()
        }
    }))
}

impl Kernel for DftKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([signal, controls @ ..], [output]) = (inputs, outputs) else {
            return Err(failure(
                "expected signal, optional scalar controls and one output",
            ));
        };
        if controls.len() > 2
            || signal.dtype != DataType::Float32
            || signal.is_absent()
            || inputs
                .iter()
                .filter(|input| !input.is_absent())
                .any(|input| !input.is_contiguous() || !input.device.is_host_accessible())
            || output.dtype != DataType::Float32
            || output.is_absent()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "expected dense host FP32 signal/output and host integer controls",
            ));
        }
        for input in inputs.iter().filter(|input| !input.is_absent()) {
            input.validate()?;
        }
        output.validate()?;
        let Some((&components, signal_shape)) = signal.shape.split_last() else {
            return Err(failure(
                "expected a signal axis and trailing real/imag dimension",
            ));
        };
        let mode = self.spec.mode;
        mode.validate_components(components)
            .map_err(EpError::KernelFailed)?;
        let axis = scalar(controls.get(1), "DFT", "axis", false)?.unwrap_or(self.spec.default_axis);
        let axis = dft::normalize_axis(axis, signal.shape.len()).map_err(EpError::KernelFailed)?;
        let signal_length = signal_shape[axis];
        let length = match scalar(controls.first(), "DFT", "dft_length", true)? {
            Some(length) => dft::explicit_length(length),
            None => mode.default_length(signal_length),
        }
        .map_err(EpError::KernelFailed)?;
        let mut expected = signal.shape.to_vec();
        expected[axis] = mode.output_length(length);
        *expected.last_mut().expect("trailing component dimension") = mode.output_components();
        if output.shape != expected {
            return Err(failure(format_args!(
                "output shape {:?}, expected {expected:?}",
                output.shape
            )));
        }
        if expected.contains(&0) {
            return Ok(());
        }
        checked_elements(signal.shape)?;
        checked_elements(output.shape)?;
        let outer = checked_elements(&signal_shape[..axis])?;
        let inner = checked_elements(&signal_shape[axis + 1..])?;
        self.fourier.run(
            Transform {
                outer,
                inner,
                signal_length,
                components,
                length,
            },
            None,
            signal,
            None,
            output,
        )
    }
}
