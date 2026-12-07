use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape,
    packed_ssm::{self, GATED_DELTA, GatedDelta, VARLEN_CONV, VarlenConv, activation_storage},
};

use super::{
    Backend, DeviceGraph, diagnostic, linear_attention::stage_outputs, word_buffer::WordInput,
};

pub(super) type Compile = unsafe extern "C" fn(*const i32, f32, *mut c_char, usize) -> *mut c_void;

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    packed_ssm::matches(node, opset, VARLEN_CONV) || packed_ssm::matches(node, opset, GATED_DELTA)
}

#[derive(Clone, Copy)]
enum Spec {
    Conv(VarlenConv),
    Delta(GatedDelta),
}

impl Spec {
    fn parse(node: &Node) -> Result<Self> {
        (if node.op_type == VARLEN_CONV {
            VarlenConv::parse(node).map(Self::Conv)
        } else {
            GatedDelta::parse(node).map(Self::Delta)
        })
        .map_err(|detail| error(&node.op_type, detail))
    }

    fn operation(self) -> &'static str {
        match self {
            Self::Conv(_) => VARLEN_CONV,
            Self::Delta(_) => GATED_DELTA,
        }
    }
}

fn error(op: &str, detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {op}: {detail}"))
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let spec = Spec::parse(node)?;
    let invalid = || {
        error(
            spec.operation(),
            "incompatible ranks or storage types for packed inputs",
        )
    };
    let dtype = dtypes.first().copied().ok_or_else(invalid)?;
    if activation_storage(dtype).is_none() {
        return Err(invalid());
    }
    let expected = |slot: usize, rank, allowed: &[DataType]| {
        node.inputs.get(slot).copied().flatten().is_none()
            || (shapes.get(slot).is_some_and(|s| s.len() == rank)
                && dtypes.get(slot).is_some_and(|d| allowed.contains(d)))
    };
    let ok = expected(0, 2, &[dtype])
        && match spec {
            Spec::Conv(_) => {
                expected(1, 3, &[dtype])
                    && expected(2, 1, &[DataType::Int32])
                    && expected(3, 1, &[dtype])
                    && expected(4, 3, &[dtype])
                    && expected(5, 1, &[DataType::Int32])
            }
            Spec::Delta(_) => {
                expected(3, 1, &[DataType::Int32])
                    && [4, 5]
                        .iter()
                        .all(|&slot| expected(slot, 2, &[dtype, DataType::Float32]))
                    && expected(6, 4, &[DataType::Float32])
                    && [7, 8]
                        .iter()
                        .all(|&slot| expected(slot, 1, &[DataType::Float32]))
                    && [9, 10]
                        .iter()
                        .all(|&slot| expected(slot, 1, &[DataType::Int32]))
            }
        };
    if ok { Ok(()) } else { Err(invalid()) }
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(PackedSsm {
        spec: Spec::parse(node)?,
        backend,
        cache: Mutex::new(None),
    }))
}

type Descriptor = [i32; 12];

struct PackedSsm {
    spec: Spec,
    backend: Arc<Backend>,
    cache: Mutex<Option<(Descriptor, DeviceGraph)>>,
}

type Inputs<'a, 'b> = Vec<&'a TensorView<'b>>;

struct Launch<'a, 'b> {
    descriptor: Descriptor,
    sources: Inputs<'a, 'b>,
    state: &'a TensorView<'b>,
    scale: f32,
}

fn valid_tensor(shape: &[usize]) -> bool {
    shape.iter().all(|&d| d < i32::MAX as usize)
        && onnx_runtime_ir::checked_numel(shape).is_some_and(|n| n <= (i32::MAX - 3) as usize)
}

fn input(view: &TensorView, shape: &[usize], dtype: DataType) -> Result<()> {
    if view.is_absent()
        || view.dtype != dtype
        || view.shape != shape
        || !valid_tensor(shape)
        || !view.is_contiguous()
        || !view.device.is_host_accessible()
    {
        return Err(EpError::KernelFailed(format!(
            "packed SSM wants dense host {dtype:?} {shape:?}"
        )));
    }
    view.validate()?;
    Ok(())
}

fn output(view: &TensorMut, shape: &[usize], dtype: DataType) -> Result<()> {
    if view.is_absent()
        || view.dtype != dtype
        || view.shape != shape
        || !valid_tensor(shape)
        || !view.is_contiguous()
        || !view.device.is_host_accessible()
    {
        return Err(EpError::KernelFailed(format!(
            "packed SSM wants writable dense host {dtype:?} {shape:?}"
        )));
    }
    view.validate()?;
    Ok(())
}

fn validate_offsets(offsets: &TensorView, batch: usize, tokens: usize) -> Result<()> {
    input(offsets, &[batch + 1], DataType::Int32)?;
    let mut previous = 0i32;
    for i in 0..=batch {
        // SAFETY: the validated contiguous INT32 array covers all batch boundaries.
        let here = unsafe { offsets.data_ptr::<i32>().add(i).read_unaligned() };
        if here < previous || (i == 0 && here != 0) || (i == batch && here != tokens as i32) {
            return Err(EpError::KernelFailed(
                "packed SSM offsets must be monotone, start at zero and end at the token count"
                    .into(),
            ));
        }
        previous = here;
    }
    Ok(())
}

fn load_conv<'a, 'b>(
    spec: VarlenConv,
    inputs: &'a [TensorView<'b>],
    outputs: &[TensorMut],
) -> Result<Launch<'a, 'b>> {
    let invalid = || error(VARLEN_CONV, "incompatible packed tensor geometry");
    let [x, w, offsets, bias, past, rest @ ..] = inputs else {
        return Err(invalid());
    };
    let [y, state, capture @ ..] = outputs else {
        return Err(invalid());
    };
    let &[tokens, channels] = x.shape else {
        return Err(invalid());
    };
    let &[batch, _, _] = past.shape else {
        return Err(invalid());
    };
    let &[_, _, kernel] = w.shape else {
        return Err(invalid());
    };
    let history = spec
        .dilation
        .history_usize(kernel)
        .map_err(|e| error(VARLEN_CONV, e))?;
    let dtype = x.dtype;
    let storage = activation_storage(dtype).ok_or_else(invalid)?;
    if channels == 0
        || history
            .checked_add(tokens)
            .is_none_or(|n| n >= i32::MAX as usize)
    {
        return Err(invalid());
    }
    input(x, x.shape, dtype)?;
    input(w, &[channels, 1, kernel], dtype)?;
    input(past, &[batch, channels, history], dtype)?;
    validate_offsets(offsets, batch, tokens)?;
    output(y, x.shape, dtype)?;
    output(state, past.shape, dtype)?;
    let mut sources = vec![x, w, offsets];
    if spec.bias {
        input(bias, &[channels], dtype)?;
        sources.push(bias);
    }
    if history != 0 {
        sources.push(past);
    }
    if spec.capacity != 0 {
        let count = rest.first().ok_or_else(invalid)?;
        input(count, &[batch], DataType::Int32)?;
        output(
            capture.first().ok_or_else(invalid)?,
            &[batch, spec.capacity, channels],
            dtype,
        )?;
        sources.push(count);
    }
    Ok(Launch {
        descriptor: [
            tokens as i32,
            batch as i32,
            channels as i32,
            kernel as i32,
            history as i32,
            spec.dilation.value() as i32,
            storage,
            spec.capacity as i32,
            i32::from(spec.bias),
            i32::from(spec.silu),
            0,
            0,
        ],
        sources,
        state: past,
        scale: 0.0,
    })
}

fn load_delta<'a, 'b>(
    spec: GatedDelta,
    inputs: &'a [TensorView<'b>],
    outputs: &[TensorMut],
) -> Result<Launch<'a, 'b>> {
    let invalid = || error(GATED_DELTA, "incompatible packed tensor geometry");
    let [x, _, _, offsets, decay, beta, past, ..] = inputs else {
        return Err(invalid());
    };
    let &[tokens, packed] = x.shape else {
        return Err(invalid());
    };
    let &[batch, heads, value, key] = past.shape else {
        return Err(invalid());
    };
    let (query_heads, capsule) = spec
        .head_geometry(packed, heads, value, key)
        .ok_or_else(invalid)?;
    let storage = activation_storage(x.dtype).ok_or_else(invalid)?;
    input(x, x.shape, x.dtype)?;
    input(past, past.shape, DataType::Float32)?;
    validate_offsets(offsets, batch, tokens)?;
    output(
        outputs.first().ok_or_else(invalid)?,
        &[tokens, heads, value],
        x.dtype,
    )?;
    if spec.state_output {
        output(
            outputs.get(1).ok_or_else(invalid)?,
            past.shape,
            DataType::Float32,
        )?;
    }
    let mut sources = vec![x, offsets, past];
    let gate = |view: &TensorView| {
        if view.dtype != x.dtype && view.dtype != DataType::Float32 {
            return Err(invalid());
        }
        input(view, &[tokens, heads], view.dtype)?;
        activation_storage(view.dtype).ok_or_else(invalid)
    };
    let mut flags = i32::from(spec.retrieve)
        | (i32::from(spec.norm) << 1)
        | (i32::from(spec.sigmoid) << 2)
        | (i32::from(spec.softplus) << 3)
        | (i32::from(spec.state_output) << 4)
        | (i32::from(spec.active) << 5);
    if spec.decay {
        flags |= (gate(decay)? + 1) << 6;
        sources.push(decay);
    }
    if spec.beta {
        flags |= (gate(beta)? + 1) << 8;
        sources.push(beta);
    }
    if spec.decay && spec.softplus {
        for slot in [7, 8] {
            let view = inputs.get(slot).ok_or_else(invalid)?;
            input(view, &[heads], DataType::Float32)?;
            sources.push(view);
        }
    }
    if spec.capacity != 0 {
        let count = inputs.get(9).ok_or_else(invalid)?;
        input(count, &[batch], DataType::Int32)?;
        sources.push(count);
        if spec.active {
            let active = inputs.get(10).ok_or_else(invalid)?;
            input(active, &[1], DataType::Int32)?;
            sources.push(active);
        }
        output(
            outputs.get(2).ok_or_else(invalid)?,
            &[batch, capsule],
            DataType::Float32,
        )?;
    }
    Ok(Launch {
        descriptor: [
            tokens as i32,
            batch as i32,
            heads as i32,
            query_heads as i32,
            value as i32,
            key as i32,
            packed as i32,
            storage,
            spec.capacity as i32,
            flags,
            capsule as i32,
            0,
        ],
        sources,
        state: past,
        scale: if spec.scale == 0.0 {
            1.0 / (key as f32).sqrt()
        } else {
            spec.scale
        },
    })
}

impl Kernel for PackedSsm {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let (launch, compile) = match self.spec {
            Spec::Conv(spec) => (
                load_conv(spec, inputs, outputs)?,
                self.backend.compile_varlen_conv,
            ),
            Spec::Delta(spec) => (
                load_delta(spec, inputs, outputs)?,
                self.backend.compile_gated_delta,
            ),
        };
        let op = self.spec.operation();
        if launch.descriptor[0] == 0 {
            if let Some(state) = outputs
                .get_mut(1)
                .filter(|out| !out.is_absent() && out.byte_size() > 0)
            {
                // SAFETY: the validated input and output state tensors have the same extents.
                unsafe {
                    std::ptr::copy(
                        launch.state.data_ptr::<u8>(),
                        state.data_ptr_mut::<u8>(),
                        state.byte_size(),
                    )
                };
            }
            if let Some(capsule) = outputs
                .get_mut(2)
                .filter(|out| !out.is_absent() && out.byte_size() > 0)
            {
                // SAFETY: the output capsule was validated and zero tokens generate no updates.
                unsafe {
                    std::ptr::write_bytes(capsule.data_ptr_mut::<u8>(), 0, capsule.byte_size())
                };
            }
            return Ok(());
        }
        let mut diagnostics = [0; 1024];
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| error(op, "compiled graph lock poisoned"))?;
        if !cache
            .as_ref()
            .is_some_and(|(key, _)| key == &launch.descriptor)
        {
            // SAFETY: native compilers accept this initialized descriptor and error buffer.
            let handle = unsafe {
                compile(
                    launch.descriptor.as_ptr(),
                    launch.scale,
                    diagnostics.as_mut_ptr(),
                    diagnostics.len(),
                )
            };
            let handle = NonNull::new(handle).ok_or_else(|| diagnostic(op, &diagnostics))?;
            *cache = Some((
                launch.descriptor,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cache
            .as_ref()
            .ok_or_else(|| error(op, "missing compiled graph"))?;
        let sources = launch
            .sources
            .iter()
            .map(|input| {
                // SAFETY: the dense validated host sources are nonempty for GPU work.
                WordInput::new(unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                })
            })
            .collect::<Vec<_>>();
        let source_ptrs = sources
            .iter()
            .map(|word| word.as_ptr().cast())
            .collect::<Vec<_>>();
        let destinations = outputs
            .iter_mut()
            .filter(|out| !out.is_absent() && out.byte_size() != 0)
            .map(|out| (out.data_ptr_mut::<u8>(), out.byte_size()))
            .collect::<Vec<_>>();
        stage_outputs(
            &destinations,
            &mut Vec::with_capacity(destinations.len()),
            &mut |targets| {
                // SAFETY: the ABI bindings are exact and live until the synchronous call completes.
                let status = unsafe {
                    (graph.backend.run)(
                        graph.handle.as_ptr(),
                        source_ptrs.as_ptr(),
                        targets.as_ptr(),
                        diagnostics.as_mut_ptr(),
                        diagnostics.len(),
                    )
                };
                if status == 0 {
                    Ok(())
                } else {
                    Err(diagnostic(op, &diagnostics))
                }
            },
        )
    }
}
