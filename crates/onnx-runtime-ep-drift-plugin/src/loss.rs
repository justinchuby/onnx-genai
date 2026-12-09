//! GPU class gathering and reduction for ONNX classification losses.

use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView,
    negative_log_likelihood_loss::{self as contract, Dimensions, Loss, Reduction},
};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{
    Backend, DeviceGraph, LayoutOp, diagnostic,
    packed_codecs::flat_program,
    region::{
        axis_layout,
        builder::{Api, Builder, ReductionPrimitive, word_grid},
    },
};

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
                let handle = compile(
                    &self.backend.builder_api,
                    key.geometry,
                    loss.reduction,
                    key.flags,
                )?;
                &compiled
                    .insert((
                        key,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let input_count = if has_scores {
            2 + usize::from(weight.is_some())
        } else {
            1
        };
        let destinations = [loss_ptr.cast(), log_prob_ptr.cast()];
        let output_count = 1 + usize::from(log_prob);
        // SAFETY: each live source and destination has a checked extent for its compiled port.
        let status = unsafe {
            graph.handle.run(
                &sources[..input_count],
                &destinations[..output_count],
                &mut error,
            )
        };
        if status != 0 {
            return Err(diagnostic(loss.op(), &error));
        }
        Ok(())
    }
}

const EMPTY: &str = r#"
  int bits = args.labels.Read(0, 0, 0).x | args.fill_bits;
  args.output.Write(ucl::Init<int4>(bits), 0, 0, slice);
}
"#;

const GATHER: &str = r#"
  float4 values = ucl::Init<float4>(0.0f);
  int4 ids = args.labels.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    int item = slice * 4 + lane;
    int class_id = ids[lane];
    if (item >= args.output.Channels() || class_id < 0 ||
        class_id >= args.log_probs.Width()) continue;
    int b = item / args.spatial;
    int s = item % args.spatial;
    float log_prob = args.log_probs.Read(class_id, b, s / 4)[s % 4];
"#;

const DIVIDE: &str = r#"
  float numerator = args.numerator.Read(0, 0, 0).x;
  float denominator = args.denominator.Read(0, 0, 0).x;
  uint nbits = ucl::Reinterpret<float, uint>(numerator);
  uint dbits = ucl::Reinterpret<float, uint>(denominator);
  uint numerator_abs = nbits & 0x7fffffffu;
  uint denominator_abs = dbits & 0x7fffffffu;
  uint bits = 0u;
  // Write raw FP32 payloads so WGSL need not evaluate 0/0 or inf/inf.
  if (numerator_abs > 0x7f800000u || denominator_abs > 0x7f800000u ||
      (numerator_abs == 0x7f800000u && denominator_abs == 0x7f800000u)) {
    bits = 0x7fc00000u;
  } else if (denominator_abs == 0u) {
    if (numerator_abs == 0u) { bits = 0x7fc00000u; }
    else { bits = ((nbits ^ dbits) & 0x80000000u) | 0x7f800000u; }
  } else if (numerator_abs == 0x7f800000u) {
    bits = ((nbits ^ dbits) & 0x80000000u) | 0x7f800000u;
  } else if (denominator_abs == 0x7f800000u || numerator_abs == 0u) {
    bits = (nbits ^ dbits) & 0x80000000u;
  } else {
    bits = ucl::Reinterpret<float, uint>(numerator / denominator);
  }
  args.output.Write(ucl::Init<int4>(ucl::Reinterpret<uint, int>(bits)), 0, 0, slice);
}
"#;

fn compile(
    api: &Api,
    [batch, classes, spatial]: [i32; 3],
    reduction: Reduction,
    flags: u32,
) -> Result<crate::drift::HostExecutable> {
    use mldrift_sys::v5 as ffi;

    let weighted = flags & 1 != 0;
    let softmax = flags & 2 != 0;
    let return_log_prob = flags & 4 != 0;
    let mean = matches!(reduction, Reduction::Mean);
    let items = batch * spatial;
    let has_scores = items != 0 && classes != 0;
    let mut builder = Builder::new(api)?;
    let labels = builder.word_input([1, 1, 1, if has_scores { items } else { 1 }])?;
    if !has_scores {
        let count = if matches!(reduction, Reduction::None) {
            items
        } else {
            1
        };
        let grid = word_grid(count as usize);
        let shader = flat_program(grid, &[EMPTY])
            .replace("args.fill_bits", if mean { "0x7fc00000" } else { "0" });
        let result = builder.named_word_shader(
            [(c"labels", labels)],
            [1, 1, 1, count],
            Some(grid),
            &shader,
        )?;
        return builder.finish(&[result]);
    }
    let scores = builder.float_input([1, batch, classes, spatial])?;
    let log_prob = if softmax {
        axis_layout::emit(&mut builder, scores, LayoutOp::LogSoftmax, [2, 0, 0, 0])?
    } else {
        scores
    };

    let mut inputs = vec![(c"labels", labels), (c"log_probs", log_prob)];
    let init = if mean {
        "float4 scales = ucl::Init<float4>(0.0f);\n"
    } else {
        ""
    };
    let grid = word_grid(items as usize);
    let mut shader =
        flat_program(grid, &[init, GATHER]).replace("args.spatial", &spatial.to_string());
    if weighted {
        let weights = builder.float_input([1, 1, 1, classes])?;
        inputs.push((c"weights", weights));
        shader.push_str("float scale = args.weights.Read(0, 0, class_id / 4)[class_id % 4];\nvalues[lane] = -log_prob * scale;\n");
    } else {
        shader.push_str("values[lane] = -log_prob;\n");
    }
    if mean {
        shader.push_str(if weighted {
            "scales[lane] = scale;\n"
        } else {
            "scales[lane] = 1.0f;\n"
        });
    }
    shader.push_str("}\nargs.output.Write(values, 0, 0, slice);\n");
    if mean {
        shader.push_str("args.per_item_scale.Write(scales, 0, 0, slice);\n");
    }
    shader.push_str("}\n");

    let descriptor = |name: &'static std::ffi::CStr| ffi::NxrtDriftShaderOutputV1 {
        name: name.as_ptr(),
        tensor: ffi::NxrtDriftTensorDesc {
            bhwc: [1, 1, 1, items],
            scalar: ffi::NXRT_DRIFT_FFI_F32,
        },
    };
    let mut outputs = vec![descriptor(c"output")];
    if mean {
        outputs.push(descriptor(c"per_item_scale"));
    }
    let values = builder.shader(&inputs, &outputs, Some(grid), [0; 3], &shader)?;
    let result = match reduction {
        Reduction::None => values[0],
        Reduction::Sum => builder.reduce(values[0], ReductionPrimitive::Sum, 8)?,
        Reduction::Mean => {
            let numerator = builder.reduce(values[0], ReductionPrimitive::Sum, 8)?;
            let denominator = builder.reduce(values[1], ReductionPrimitive::Sum, 8)?;
            let shader = flat_program([1; 3], &[DIVIDE]);
            builder.named_word_shader(
                [(c"numerator", numerator), (c"denominator", denominator)],
                [1; 4],
                Some([1; 3]),
                &shader,
            )?
        }
    };
    if return_log_prob {
        builder.finish(&[result, log_prob])
    } else {
        builder.finish(&[result])
    }
}
