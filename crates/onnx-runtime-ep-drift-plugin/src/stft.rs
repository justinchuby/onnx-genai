//! FP32 STFT with device-side framing, windowing, and Fourier transforms.

use std::sync::Arc;

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    dft::{self, DftMode},
};

use super::{
    Backend,
    dft::scalar,
    fourier::{Fourier, Framing, Transform, checked_elements},
};

pub(super) fn parse(node: &Node, opset: u64, rank: usize) -> Option<DftMode> {
    if !node.is_default_domain()
        || node.op_type != "STFT"
        || opset < 17
        || rank != 3
        || !(2..=4).contains(&node.inputs.len())
        || !matches!(node.inputs[..2], [Some(_), Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || node.attributes.keys().any(|key| key != "onesided")
    {
        return None;
    }
    match node.attr("onesided").map(|value| value.as_int()) {
        None | Some(Some(1)) => Some(DftMode::RealForward),
        Some(Some(0)) => Some(DftMode::Forward),
        _ => None,
    }
}

pub(super) fn supports(node: &Node, dtypes: &[DataType]) -> bool {
    dtypes.first() == Some(&DataType::Float32)
        && dtypes.len() == node.inputs.len()
        && node
            .inputs
            .iter()
            .zip(dtypes)
            .enumerate()
            .skip(1)
            .all(|(index, (slot, &dtype))| {
                slot.is_none()
                    || if index == 2 {
                        dtype == DataType::Float32
                    } else {
                        dft::is_length_dtype(dtype)
                    }
            })
}

pub(super) fn prepare(mode: DftMode, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(Stft {
        mode,
        fourier: Fourier::new(mode, backend),
    })
}

struct Stft {
    mode: DftMode,
    fourier: Fourier,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift STFT: {reason}"))
}

impl Kernel for Stft {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([signal, step, optionals @ ..], [output]) = (inputs, outputs) else {
            return Err(failure(
                "expected signal, frame_step, optional window/frame_length and one output",
            ));
        };
        let &[batch, signal_length, components] = signal.shape else {
            return Err(failure(
                "signal must have shape [batch, length, components]",
            ));
        };
        if optionals.len() > 2
            || signal.dtype != DataType::Float32
            || signal.is_absent()
            || output.dtype != DataType::Float32
            || output.is_absent()
            || inputs
                .iter()
                .filter(|input| !input.is_absent())
                .any(|input| !input.is_contiguous() || !input.device.is_host_accessible())
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "expected dense host FP32 signal/output and host controls",
            ));
        }
        self.mode.validate_components(components).map_err(|error| {
            failure(format_args!(
                "signal last dimension {components} is incompatible with onesided={}: {error}",
                i32::from(self.mode == DftMode::RealForward)
            ))
        })?;
        for input in inputs.iter().filter(|input| !input.is_absent()) {
            input.validate()?;
        }
        output.validate()?;
        let step = scalar(Some(step), "STFT", "frame_step", true)?
            .and_then(|value| usize::try_from(value).ok())
            .filter(|&value| value > 0)
            .ok_or_else(|| failure("frame_step must be present and positive"))?;
        let window = optionals.first().filter(|input| !input.is_absent());
        if window.is_some_and(|input| input.dtype != DataType::Float32 || input.shape.len() != 1) {
            return Err(failure("window must be a rank-1 FP32 tensor"));
        }
        let length = match scalar(optionals.get(1), "STFT", "frame_length", true)? {
            Some(value) => usize::try_from(value)
                .ok()
                .filter(|&value| value > 0)
                .ok_or_else(|| {
                    failure(format_args!("frame_length must be positive, got {value}"))
                })?,
            None => window.map_or(signal_length, |input| input.shape[0]),
        };
        if length == 0 || length > signal_length {
            return Err(failure(format_args!(
                "frame length {length} must be in 1..={signal_length} for complete unpadded frames"
            )));
        }
        if let Some(window) = window
            && window.shape != [length]
        {
            return Err(failure(format_args!(
                "window length {} must equal frame_length {length}",
                window.shape[0]
            )));
        }
        let frames = (signal_length - length) / step + 1;
        let expected = [batch, frames, self.mode.output_length(length), 2];
        if output.shape != expected {
            return Err(failure(format_args!(
                "output shape {:?}, expected {expected:?}",
                output.shape
            )));
        }
        if batch == 0 {
            return Ok(());
        }
        checked_elements(signal.shape)?;
        checked_elements(output.shape)?;
        let outer = checked_elements(&[batch, frames])?;
        self.fourier.run(
            Transform {
                outer,
                inner: 1,
                signal_length,
                components,
                length,
            },
            Some(Framing { frames, step }),
            signal,
            window,
            output,
        )
    }
}
