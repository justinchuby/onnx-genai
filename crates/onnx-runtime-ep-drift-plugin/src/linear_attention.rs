mod shader;

use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, RUNTIME_DOMAIN, Shape, as_static_shape, checked_numel,
    linear_attention::{Heads, READOUT_OP, gate_error, has_trajectory},
};

use super::{
    Backend, DeviceGraph, diagnostic,
    word_buffer::{WordInput, with_word_output},
};

const OP: &str = "LinearAttention";

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    is_readout(node, opset)
        || node.op_type == OP
            && ((node.domain == "com.microsoft" && opset >= 1)
                || (node.is_default_domain() && opset >= 27))
}

fn is_readout(node: &Node, opset: u64) -> bool {
    node.domain == RUNTIME_DOMAIN && node.op_type == READOUT_OP && opset == 1
}

#[derive(Clone, Copy)]
struct Readout {
    epsilon: f32,
    sigmoid: bool,
}

fn error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {OP}: {detail}"))
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

#[derive(Clone, Copy)]
pub(super) struct Spec {
    standard: bool,
    heads: Heads,
    scale: Option<f32>,
    decay: bool,
    beta: bool,
    past: bool,
    present: bool,
    trajectory: bool,
    window: usize,
    readout: Option<Readout>,
}

struct Geometry {
    output: [usize; 3],
    state: [usize; 4],
    window: usize,
    activation: DataType,
    state_type: DataType,
    descriptor: [i32; 15],
}

impl Geometry {
    fn state_shape(&self) -> Vec<usize> {
        let mut shape = Vec::with_capacity(5);
        if self.window != 0 {
            shape.push(self.window);
        }
        shape.extend(self.state);
        shape
    }

    fn trajectory_shape(&self) -> [usize; 5] {
        let [batch, heads, dk, dv] = self.state;
        [batch, self.output[1], heads, dk, dv]
    }
}

impl Spec {
    pub(super) fn parse(node: &Node, opset: u64) -> Result<Self> {
        let fused = is_readout(node, opset);
        let opset = if fused { 29 } else { opset };
        let standard = fused || node.is_default_domain();
        let slot = |index| node.inputs.get(index).is_some_and(Option::is_some);
        let output = |index| node.outputs.get(index).is_some_and(Option::is_some);
        let present = output(1);
        let trajectory = output(2);
        if !(fused || matches(node, opset))
            || if fused {
                node.inputs.len() != 8 || !slot(6) || !slot(7)
            } else {
                node.inputs.len() > 6
            }
            || !(slot(0) && slot(1) && slot(2) && output(0))
            || node.outputs.len()
                > if standard && has_trajectory(opset) {
                    3
                } else {
                    2
                }
            || (standard && !present)
        {
            return Err(error(
                "bind query, key, and value, optional state/decay/beta, and valid output slots",
            ));
        }
        for name in node.attributes.keys() {
            match name.as_str() {
                "q_num_heads" | "kv_num_heads" | "update_rule" | "scale" => {}
                "state_window" if !standard => {}
                "readout_epsilon" | "readout_gate" if fused => {}
                "v_num_heads" if standard && has_trajectory(opset) => {}
                _ => return Err(error(format_args!("unsupported attribute {name}"))),
            }
        }
        let rule = match node.attr("update_rule") {
            None => "gated_delta",
            Some(attr) => attr
                .as_str()
                .ok_or_else(|| error("update_rule must be a string"))?,
        };
        let (needs_decay, needs_beta) = match rule {
            "linear" => (false, false),
            "gated" => (true, false),
            "delta" => (false, true),
            "gated_delta" => (true, true),
            _ => return Err(error(format_args!("unsupported update_rule {rule:?}"))),
        };
        if standard {
            if let Some(detail) = gate_error(rule, slot(4), slot(5)) {
                return Err(error(detail));
            }
        } else if (needs_decay && !slot(4)) || (needs_beta && !slot(5)) {
            return Err(error(format_args!(
                "update_rule {rule:?} requires its decay/beta inputs"
            )));
        }
        let window = match node.attr("state_window") {
            None => 0,
            Some(attr) => attr
                .as_int()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| error("state_window must be a nonnegative integer"))?,
        };
        let scale = match node.attr("scale") {
            None => None,
            Some(attr) => {
                let value = attr
                    .as_float()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| error("scale must be finite FP32"))?;
                (value != 0.0).then_some(value)
            }
        };
        let readout = if fused {
            let epsilon = node
                .attr("readout_epsilon")
                .and_then(|v| v.as_float())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| error("readout epsilon must be finite and nonnegative"))?;
            let sigmoid = match node.attr("readout_gate").and_then(|v| v.as_int()) {
                Some(0) => false,
                Some(1) => true,
                _ => return Err(error("readout gate must select Swish or Sigmoid")),
            };
            Some(Readout { epsilon, sigmoid })
        } else {
            None
        };
        Ok(Self {
            standard,
            heads: Heads::from_node(node, standard.then_some(opset)).map_err(error)?,
            scale,
            decay: needs_decay,
            beta: needs_beta,
            past: slot(3),
            present,
            trajectory,
            window,
            readout,
        })
    }

    pub(super) fn validate(&self, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
        let actuator = dtypes.first().copied().unwrap_or(DataType::Undefined);
        for (slot, rank, required) in [
            (0, 3, true),
            (1, 3, true),
            (2, 3, true),
            (3, if self.window > 0 { 5 } else { 4 }, self.past),
            (4, 3, self.decay),
            (5, 3, self.beta),
        ] {
            if required
                && (shapes.get(slot).is_none_or(|s| s.len() != rank)
                    || dtypes.get(slot).is_none_or(|&dtype| {
                        storage(dtype).is_none()
                            || (dtype != actuator && !(slot == 3 && self.standard))
                    }))
            {
                return Err(error(format_args!(
                    "input {slot} must have rank {rank} and a compatible float dtype"
                )));
            }
        }
        if self.readout.is_some()
            && (actuator != DataType::Float32
                || shapes.get(6).is_none_or(|shape| shape.len() != 1)
                || shapes.get(7).is_none_or(|shape| shape.len() != 4)
                || dtypes.get(6..8) != Some(&[DataType::Float32; 2]))
        {
            return Err(error(
                "readout requires FP32 attention, vector scale and rank-four gate",
            ));
        }
        let ranks: Vec<_> = shapes.iter().map(|shape| as_static_shape(shape)).collect();
        let used: Vec<_> = (0..6)
            .map(|i| i < 3 || [self.past, self.decay, self.beta][i - 3])
            .collect();
        if used
            .iter()
            .enumerate()
            .all(|(i, required)| !required || ranks.get(i).is_some_and(Option::is_some))
        {
            let concrete = |slot| {
                ranks
                    .get(slot)
                    .and_then(|shape: &Option<Vec<usize>>| shape.as_deref())
            };
            let [Some(q), Some(k), Some(v)] = [concrete(0), concrete(1), concrete(2)] else {
                return Err(error("missing query/key/value shapes"));
            };
            let state_type = if self.past { dtypes[3] } else { actuator };
            self.geometry(
                q,
                k,
                v,
                concrete(3),
                concrete(4),
                concrete(5),
                actuator,
                state_type,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn geometry(
        &self,
        q: &[usize],
        k: &[usize],
        v: &[usize],
        past: Option<&[usize]>,
        decay: Option<&[usize]>,
        beta: Option<&[usize]>,
        activation: DataType,
        state_type: DataType,
    ) -> Result<Geometry> {
        let (&[batch, seq, q_hidden], &[kb, kt, k_hidden], &[vb, vt, v_hidden]) = (q, k, v) else {
            return Err(error(format_args!(
                "expected [B,T,hidden] for query/key/value, got {q:?}, {k:?}, {v:?}"
            )));
        };
        let heads = self.heads;
        if [kb, kt] != [batch, seq]
            || [vb, vt] != [batch, seq]
            || !q_hidden.is_multiple_of(heads.query)
            || !v_hidden.is_multiple_of(heads.state)
            || (self.trajectory && v_hidden == 0)
        {
            return Err(error(format_args!(
                "incompatible query/key/value dimensions {q:?}, {k:?}, {v:?} for {heads:?}"
            )));
        }
        let dk = q_hidden / heads.query;
        let dv = v_hidden / heads.state;
        let packed_keys = heads
            .packed_key_heads(k_hidden, dk, self.standard)
            .map_err(error)?;
        let output_hidden = heads
            .output
            .checked_mul(dv)
            .ok_or_else(|| error("output extent overflow"))?;
        let mut state = vec![batch, heads.state, dk, dv];
        if self.window != 0 {
            state.insert(0, self.window);
        }
        if self.past && past != Some(&state) {
            return Err(error(format_args!(
                "past_state must have shape {state:?}, got {past:?}"
            )));
        }
        let decay_mode = if self.decay {
            match decay {
                Some(&[b, t, width]) if [b, t] == [batch, seq] && width == heads.state => 1,
                Some(&[b, t, width])
                    if [b, t] == [batch, seq] && heads.state.checked_mul(dk) == Some(width) =>
                {
                    2
                }
                _ => {
                    return Err(error(format_args!(
                        "decay must have shape [B,T,Hstate] or [B,T,Hstate*Dk], got {decay:?}"
                    )));
                }
            }
        } else {
            0
        };
        let beta_mode = if self.beta {
            match beta {
                Some(&[b, t, 1]) if [b, t] == [batch, seq] => 1,
                Some(&[b, t, width]) if [b, t] == [batch, seq] && width == heads.state => 2,
                _ => {
                    return Err(error(format_args!(
                        "beta must have shape [B,T,1] or [B,T,Hstate], got {beta:?}"
                    )));
                }
            }
        } else {
            0
        };
        let cap = (i32::MAX - 3) as usize;
        let padded = |n: usize| n.checked_add(3).map(|p| p / 4 * 4).unwrap_or(usize::MAX);
        let state_batches = batch.saturating_mul(self.window.max(1));
        let products = [
            [batch, seq, heads.query, padded(dk)],
            [batch, seq, packed_keys, padded(dk)],
            [batch, seq, heads.state, padded(dv)],
            [batch, seq, heads.output, padded(dv)],
            [state_batches, heads.state, dk, padded(dv)],
            [
                batch,
                seq,
                heads.state,
                padded(if decay_mode == 2 { dk } else { 1 }),
            ],
            [batch, seq, if beta_mode == 2 { heads.state } else { 1 }, 4],
        ];
        if [
            batch,
            seq,
            heads.query,
            packed_keys,
            heads.state,
            dk,
            dv,
            self.window,
        ]
        .iter()
        .any(|&n| n > cap)
            || seq.checked_add(self.window).is_none_or(|n| n > cap)
            || products
                .iter()
                .any(|dims| checked_numel(dims).is_none_or(|n| n > cap))
            || (self.trajectory
                && checked_numel(&[batch, seq, heads.state, dk, padded(dv)])
                    .is_none_or(|n| n > cap))
        {
            return Err(error("tensor geometry exceeds the GPU indexing range"));
        }
        let activation_storage =
            storage(activation).ok_or_else(|| error("unsupported query dtype"))?;
        let state_storage =
            storage(state_type).ok_or_else(|| error("unsupported recurrent state dtype"))?;
        Ok(Geometry {
            output: [batch, seq, output_hidden],
            state: [batch, heads.state, dk, dv],
            window: self.window,
            activation,
            state_type,
            descriptor: [
                batch as i32,
                seq as i32,
                heads.query as i32,
                packed_keys as i32,
                heads.state as i32,
                dk as i32,
                dv as i32,
                decay_mode,
                beta_mode,
                i32::from(self.past),
                i32::from(self.present),
                i32::from(self.trajectory),
                self.window as i32,
                activation_storage,
                state_storage,
            ],
        })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(LinearAttention {
            spec: self,
            backend,
            cache: Mutex::new(None),
        })
    }
}

struct LinearAttention {
    spec: Spec,
    backend: Arc<Backend>,
    cache: Mutex<Option<([i32; 15], DeviceGraph)>>,
}

impl Kernel for LinearAttention {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [q, k, v, ..] = inputs else {
            return Err(error("bind query, key, and value"));
        };
        let input = |slot| {
            inputs
                .get(slot)
                .filter(|view: &&TensorView| !view.is_absent())
        };
        let (past, decay, beta) = (
            input(3),
            input(4).filter(|_| self.spec.decay),
            input(5).filter(|_| self.spec.beta),
        );
        let [y, state_outputs @ ..] = outputs else {
            return Err(error("bind output"));
        };
        let state_type = past.map_or(q.dtype, |view| view.dtype);
        if y.is_absent()
            || self.spec.past != past.is_some()
            || self.spec.present != state_outputs.first().is_some_and(|s| !s.is_absent())
            || self.spec.trajectory != state_outputs.get(1).is_some_and(|s| !s.is_absent())
            || (!self.spec.standard && q.dtype != state_type)
        {
            return Err(error(
                "runtime bindings disagree with recurrent state operands",
            ));
        }
        let geom = self.spec.geometry(
            q.shape,
            k.shape,
            v.shape,
            past.map(|v| v.shape),
            decay.map(|v| v.shape),
            beta.map(|v| v.shape),
            q.dtype,
            state_type,
        )?;
        let readout_inputs = if self.spec.readout.is_some() {
            let [Some(scale), Some(gate)] = [input(6), input(7)] else {
                return Err(error("readout is missing scale or gate"));
            };
            let [batch, seq, _] = geom.output;
            let width = geom.state[3];
            if q.dtype != DataType::Float32
                || scale.shape != [width]
                || gate.shape != [batch, seq, self.spec.heads.output, width]
            {
                return Err(error(
                    "readout scale and gate do not match the computed output heads",
                ));
            }
            [Some(scale), Some(gate)]
        } else {
            [None, None]
        };
        let mut sources = Vec::with_capacity(8);
        for view in [
            Some(q),
            Some(k),
            Some(v),
            past,
            decay,
            beta,
            readout_inputs[0],
            readout_inputs[1],
        ]
        .into_iter()
        .flatten()
        {
            let expected = if past.is_some_and(|p| std::ptr::eq(p, view)) {
                state_type
            } else {
                q.dtype
            };
            if view.dtype != expected
                || view.is_absent()
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
            {
                return Err(error(format_args!(
                    "bind a contiguous host input of type {expected:?}"
                )));
            }
            view.validate()?;
            // SAFETY: validated input spans the entire dense host byte range.
            let bytes =
                unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), view.byte_size()) };
            sources.push(WordInput::new(bytes));
        }
        let validate_output = |view: &TensorMut, dtype: DataType, shape: &[usize]| -> Result<()> {
            if view.dtype != dtype
                || view.shape != shape
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
            {
                return Err(error(format_args!(
                    "output requires contiguous host {dtype:?} and shape {shape:?}, got {:?} {:?}",
                    view.dtype, view.shape
                )));
            }
            view.validate()?;
            Ok(())
        };
        validate_output(y, geom.activation, &geom.output)?;
        if let Some(state) = state_outputs.first().filter(|s| !s.is_absent()) {
            validate_output(state, geom.state_type, &geom.state_shape())?;
        }
        if let Some(states) = state_outputs.get(1).filter(|s| !s.is_absent()) {
            validate_output(states, geom.state_type, &geom.trajectory_shape())?;
        }
        let [batch, seq, hidden] = geom.output;
        if batch == 0 || hidden == 0 {
            return Ok(());
        }
        if seq == 0 {
            if let Some(state) = state_outputs.first_mut().filter(|s| !s.is_absent()) {
                let dst = state.data_ptr_mut::<u8>();
                // SAFETY: the validated dense state bindings have identical extents.
                unsafe {
                    if let Some(initial) = past {
                        std::ptr::copy(initial.data_ptr::<u8>(), dst, state.byte_size());
                    } else {
                        std::ptr::write_bytes(dst, 0, state.byte_size());
                    }
                }
            }
            return Ok(());
        }
        let mut compiled = self
            .cache
            .lock()
            .map_err(|_| error("compiled graph lock is poisoned; recreate the session"))?;
        let mut failure = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((key, graph)) if key == &geom.descriptor => graph,
            _ => {
                let scale = self
                    .spec
                    .scale
                    .unwrap_or_else(|| 1.0 / (geom.state[2] as f32).sqrt());
                let handle = shader::compile(
                    &self.backend.builder_api,
                    geom.descriptor,
                    scale,
                    self.spec.readout,
                )?;
                &compiled
                    .insert((
                        geom.descriptor,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let source_ptrs = sources
            .iter()
            .map(|src| src.as_ptr().cast())
            .collect::<Vec<_>>();
        let mut destinations = vec![(y.data_ptr_mut::<u8>(), y.byte_size())];
        destinations.extend(
            state_outputs
                .iter_mut()
                .filter(|s| !s.is_absent())
                .map(|s| (s.data_ptr_mut::<u8>(), s.byte_size())),
        );
        stage_outputs(
            &destinations,
            &mut Vec::with_capacity(destinations.len()),
            &mut |target| {
                // SAFETY: staged pointers cover the live ABI tensor ports and the call is synchronous.
                let code = unsafe {
                    (self.backend.run)(
                        graph.handle.as_ptr(),
                        source_ptrs.as_ptr(),
                        target.as_ptr(),
                        failure.as_mut_ptr(),
                        failure.len(),
                    )
                };
                if code == 0 {
                    Ok(())
                } else {
                    Err(diagnostic("run LinearAttention", &failure))
                }
            },
        )
    }
}

pub(super) fn stage_outputs(
    buffers: &[(*mut u8, usize)],
    pointers: &mut Vec<*mut c_void>,
    run: &mut impl FnMut(&[*mut c_void]) -> Result<()>,
) -> Result<()> {
    let Some((&(ptr, bytes), remaining)) = buffers.split_first() else {
        return run(pointers);
    };
    // SAFETY: the caller validated the writable host tensor and keeps its owner alive.
    unsafe {
        with_word_output(ptr, bytes, |word| {
            pointers.push(word.cast());
            let result = stage_outputs(remaining, pointers, run);
            pointers.pop();
            result
        })
    }
}
