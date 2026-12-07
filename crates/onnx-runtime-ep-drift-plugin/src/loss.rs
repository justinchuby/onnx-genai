//! GPU class gathering and reduction for ONNX classification losses.

use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView,
    negative_log_likelihood_loss::{self as contract, Dimensions, Loss, Reduction},
};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{Backend, DeviceGraph, diagnostic};

pub(super) type Compile =
    unsafe extern "C" fn(*const i32, i32, u32, *mut c_char, usize) -> *mut c_void;

pub(super) fn admit(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let loss = Loss::from_node(node, opset)?;
    if opset < 12
        || !matches!(node.inputs.as_slice(), [Some(_), Some(_), ..] if node.inputs.len() <= 3)
        || !matches!(node.outputs.as_slice(), [Some(_), ..]
            if node.outputs.len() <= 1 + usize::from(loss.is_softmax()))
        || !matches!(
            dtypes,
            [DataType::Float32, DataType::Int32 | DataType::Int64]
                | [
                    DataType::Float32,
                    DataType::Int32 | DataType::Int64,
                    DataType::Float32 | DataType::Undefined
                ]
        )
    {
        return Err(failure(
            loss,
            "requires opset 12+, FP32 scores and weights, INT32 or INT64 labels, and a loss output",
        ));
    }
    if let Some(reason) = contract::unsupported_reason(node, opset, shapes, dtypes) {
        return Err(EpError::KernelFailed(reason));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(LossKernel {
        loss: Loss::from_node(node, opset)?,
        backend,
        compiled: Mutex::new(None),
    }))
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Specialization {
    geometry: [i32; 3],
    // Bits 0–2: weighted, log-softmax input, and return log_prob.
    flags: u32,
}

struct LossKernel {
    loss: Loss,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Specialization, DeviceGraph)>>,
}

fn failure(loss: Loss, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {}: {reason}", loss.op()))
}

impl LossKernel {
    fn checked_key(
        &self,
        batch: usize,
        dimensions: &Dimensions,
        weighted: bool,
        log_prob: bool,
    ) -> Result<Specialization> {
        let limit = (i32::MAX - 3) as usize;
        let shape = [batch, dimensions.classes, dimensions.spatial];
        if shape.iter().any(|&d| d > limit)
            || dimensions.elements > limit
            || dimensions.elements * dimensions.classes > limit
        {
            return Err(failure(
                self.loss,
                format_args!(
                    "flattened scores {shape:?} exceed GPU addressing limits; reduce batch, spatial, or class dimensions"
                ),
            ));
        }
        Ok(Specialization {
            geometry: shape.map(|d| d as i32),
            flags: u32::from(weighted)
                | (u32::from(self.loss.is_softmax()) << 1)
                | (u32::from(log_prob) << 2),
        })
    }
}

impl Kernel for LossKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let loss = self.loss;
        let dims = loss.validate(inputs, outputs)?;
        let scores = &inputs[0];
        let labels = &inputs[1];
        let weight = contract::weight(inputs);
        if scores.dtype != DataType::Float32
            || inputs
                .iter()
                .filter(|t| !t.is_absent())
                .any(|t| !t.device.is_host_accessible() || !t.is_contiguous())
            || outputs
                .iter()
                .filter(|t| !t.is_absent())
                .any(|t| !t.device.is_host_accessible() || !t.is_contiguous())
        {
            return Err(failure(
                loss,
                "requires dense host-accessible FP32 scores, weights and outputs, and integer labels",
            ));
        }
        if dims.elements == 0 && loss.reduction == Reduction::None {
            return Ok(());
        }
        let has_scores = dims.elements != 0 && dims.classes != 0;
        let log_prob = has_scores && outputs.get(1).is_some_and(|t| !t.is_absent());
        let key = self.checked_key(
            scores.shape[0],
            &dims,
            has_scores && weight.is_some(),
            log_prob,
        )?;
        let mut classes = Vec::new();
        if has_scores {
            classes.try_reserve_exact(dims.elements).map_err(|error| {
                failure(
                    loss,
                    format_args!("cannot stage {} class labels: {error}", dims.elements),
                )
            })?;
        }
        for pos in 0..dims.elements {
            // SAFETY: the shared validator checked the dense integer view's
            // backing byte count before any label lookup.
            let value = unsafe {
                match labels.dtype {
                    DataType::Int32 => {
                        i64::from(labels.data_ptr::<i32>().add(pos).read_unaligned())
                    }
                    DataType::Int64 => labels.data_ptr::<i64>().add(pos).read_unaligned(),
                    _ => unreachable!("validated label dtype"),
                }
            };
            // Ignore values can be outside INT32. Resolve them before narrowing.
            let class = loss.class(value, pos, dims.classes)?;
            if has_scores {
                classes.push(class.map_or(-1, |class| class as i32));
            }
        }
        let dummy = 0i32;
        let mut sources = [
            (&raw const dummy).cast(),
            std::ptr::null(),
            std::ptr::null(),
        ];
        if has_scores {
            let score_ptr = scores.data_ptr::<f32>();
            let weight_ptr = weight.map_or(std::ptr::null(), TensorView::data_ptr::<f32>);
            if !score_ptr.is_aligned() || !weight_ptr.is_aligned() {
                return Err(failure(
                    loss,
                    "FP32 score and weight buffers must be naturally aligned",
                ));
            }
            sources = [classes.as_ptr().cast(), score_ptr.cast(), weight_ptr.cast()];
        }
        let loss_ptr = outputs[0].data_ptr_mut::<f32>();
        let log_prob_ptr = if log_prob {
            outputs[1].data_ptr_mut::<f32>()
        } else {
            std::ptr::null_mut()
        };
        if !loss_ptr.is_aligned() || !log_prob_ptr.is_aligned() {
            return Err(failure(
                loss,
                "FP32 loss and log_prob buffers must be naturally aligned",
            ));
        }

        let mut error = [0; 1024];
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| failure(loss, "compiled graph lock is poisoned"))?;
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                // SAFETY: checked geometry and diagnostic buffer live through compilation.
                let handle = unsafe {
                    (self.backend.compile_loss)(
                        key.geometry.as_ptr(),
                        loss.reduction as i32,
                        key.flags,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &compiled
                    .insert((
                        key,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic(loss.op(), &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: each live source and destination has a checked extent for its compiled port.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                [loss_ptr.cast(), log_prob_ptr.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic(loss.op(), &error));
        }
        Ok(())
    }
}
