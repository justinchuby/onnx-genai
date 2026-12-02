//! Backend-neutral Multi-Token Prediction head state and explicit execution adapters.
//!
//! An MTP head is a small decoder module distinct from the target model. It
//! consumes a hidden state plus an embedded token and produces the next hidden
//! state (`mtp_hidden`).
//!
//! The MTP head graph exposes no `logits` output and no embedding/LM-head
//! weights. [`MtpDecodeSession`] owns only one head forward pass plus its KV
//! buffer state and rewind cursor. The engine owns embedding, LM-head
//! projection, token selection, and the multi-step proposal loop.

//! ## Head I/O (fixture `tests/fixtures/tiny-qwen35-mtp/`)
//!
//! Inputs:
//! - `inputs_embeds`         `f32 [B, T, H]`  — embedding of the previous token
//! - `hidden_states`         `f32 [B, T, H]`  — target/prev-step hidden state
//! - `attention_mask`        `i64 [B, P+T]`
//! - `position_ids`          `i64 [B, T]`
//! - `past_key_values.0.key` `f32 [B, KVH, P, D]`
//! - `past_key_values.0.value` `f32 [B, KVH, P, D]`
//!
//! Outputs:
//! - `mtp_hidden`            `f32 [B, T, H]`
//! - `present.0.key`         `f32 [B, KVH, P+T, D]`
//! - `present.0.value`       `f32 [B, KVH, P+T, D]`

#![allow(clippy::arc_with_non_send_sync)]
// ORT Values are session-owned handles. These Arcs provide shared ownership inside
// one decode session; they are not used to move Values across threads.

use std::collections::HashMap;
use std::sync::Arc;

use crate::session_owner::OrtSessionOwner;
use crate::{
    DataType, GraphIo, IoBinding, MemoryInfo, OrtError, Result, Session, TensorInfo, Value,
};

/// Introspected MTP-head graph signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpHeadSignature {
    /// Model hidden size `H` (last dim of `inputs_embeds` / `mtp_hidden`).
    pub hidden_size: usize,
    /// Number of key/value heads `KVH` in the head's own cache.
    pub kv_heads: usize,
    /// Per-head dimension `D` of the head's own cache.
    pub head_dim: usize,
    /// Number of KV layers in the head (single-layer for Qwen3.6 MTP).
    pub layers: usize,
    /// KV tensor element type.
    pub dtype: DataType,
    /// Element type shared by `inputs_embeds`, `hidden_states`, and MTP state.
    pub activation_dtype: DataType,
}

/// Strategy for the MTP head's own key/value cache while chaining `k` drafts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpDraftKvMode {
    /// Grow the head's cache across draft steps by rebinding each `present.*`
    /// output as the next step's `past_key_values.*` input (zero-copy). Correct
    /// for full-size MTP heads whose attention mask supports `P > 0`.
    GrowCache,
    /// Run every draft step with an empty past and a single token, threading
    /// state solely through the `hidden_states` input. Required by heads whose
    /// tiny/degenerate mask subgraph only executes for `past_len = 0, seq = 1`
    /// (the `tiny-qwen35-mtp` fixture, Mobius `da92170`).
    HiddenThreaded,
}

/// Options for [`MtpDecodeSession`].
#[derive(Debug, Clone)]
pub struct MtpDecodeOptions {
    /// Draft-cache strategy. Defaults to [`MtpDraftKvMode::HiddenThreaded`],
    /// which is safe for both the tiny fixture and any head that only needs the
    /// hidden state threaded forward.
    pub kv_mode: MtpDraftKvMode,
    /// Batch size for the head forward. Speculation uses 1.
    pub batch_size: i64,
    /// Number of Hyper-Connection lanes in `hidden_states`.
    pub hc_mult: usize,
    /// Bind `hidden_states` as rank 4 `[B,S,C,H]` instead of legacy rank 3.
    pub hidden_state_rank4: bool,
    /// Exact graph input receiving the previous token embedding.
    pub embedding_input: String,
    /// Exact graph input receiving target or recurrent hidden features.
    pub hidden_input: String,
    /// Exact sidecar output consumed by the target LM head.
    pub hidden_output: String,
    /// Exact recurrent HC-state output. Legacy `hc_mult == 1` heads may omit it.
    pub state_output: Option<String>,
}

impl Default for MtpDecodeOptions {
    fn default() -> Self {
        Self {
            kv_mode: MtpDraftKvMode::HiddenThreaded,
            batch_size: 1,
            hc_mult: 1,
            hidden_state_rank4: false,
            embedding_input: "inputs_embeds".into(),
            hidden_input: "hidden_states".into(),
            hidden_output: "mtp_hidden".into(),
            state_output: None,
        }
    }
}

/// Outputs from one MTP sidecar step.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpStepOutput {
    /// Collapsed `[B,S,H]` state consumed by the shared target LM head.
    pub hidden: Vec<f32>,
    /// Recurrent `[B,S,C,H]` HC state, flattened in row-major order.
    pub state: Vec<f32>,
}

#[derive(Debug, Clone)]
struct MtpKvPair {
    past: String,
    present: String,
    input: TensorInfo,
    seq_axis: usize,
}

/// Execute the declared head graph. KV and recurrent state remain owned by
/// the decode session, independently of the selected graph backend.
pub trait MtpHeadExecution: GraphIo {
    fn run(&mut self, inputs: &[(&str, &Value)]) -> Result<Vec<Value>>;
    /// Explicit host boundary required by the public proposal/projection API.
    /// Device executors materialize only requested hidden/state outputs here;
    /// KV values remain opaque and can stay on their original device.
    fn materialize_f32_on_host(&self, value: &Value) -> Result<Vec<f32>> {
        value.to_vec_f32_lossy()
    }
}

struct OrtMtpExecution<'a> {
    // The binding releases before its session owner.
    binding: IoBinding<'a>,
    session: OrtSessionOwner<'a>,
}
impl GraphIo for OrtMtpExecution<'_> {
    fn inputs(&self) -> &[TensorInfo] {
        self.session.inputs()
    }
    fn outputs(&self) -> &[TensorInfo] {
        self.session.outputs()
    }
    fn input_names(&self) -> &[String] {
        self.session.input_names()
    }
    fn output_names(&self) -> &[String] {
        self.session.output_names()
    }
}
impl MtpHeadExecution for OrtMtpExecution<'_> {
    fn run(&mut self, inputs: &[(&str, &Value)]) -> Result<Vec<Value>> {
        self.binding.clear()?;
        let result = (|| {
            for (name, value) in inputs {
                self.binding.bind_input(name, value)?;
            }
            for name in self.session.output_names() {
                self.binding
                    .bind_output_to_device(name, &MemoryInfo::cpu()?)?;
            }
            self.session.run_with_binding(&self.binding)?;
            self.binding.output_values()
        })();
        // Release references before the caller's temporary input storage drops,
        // including on errors. Returned output owners survive binding clear.
        let cleanup = self.binding.clear();
        match (result, cleanup) {
            (Ok(outputs), Ok(())) => Ok(outputs),
            (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
            (Err(source), Err(cleanup)) => Err(OrtError::Context {
                operation: format!(
                    "MTP execution failed and clearing its reference binding also failed: {cleanup}; rebuild the head runner"
                ),
                source: Box::new(source),
            }),
        }
    }
}

/// Stateful runner for an MTP-head ONNX graph.
///
/// Holds the head's own single-layer KV state (when growing) and runs one
/// forward step at a time. It does not select tokens or drive a proposal loop.
pub struct MtpDecodeSession<'a> {
    session: Box<dyn MtpHeadExecution + 'a>,
    signature: MtpHeadSignature,
    mode: MtpDraftKvMode,
    batch_size: i64,
    kv_pairs: Vec<MtpKvPair>,
    current_kv: HashMap<String, Arc<Value>>,
    kv_len: usize,
    embeds_input: String,
    hidden_input: String,
    mask_input: Option<String>,
    position_input: Option<String>,
    hidden_output: String,
    state_output: Option<String>,
    hc_mult: usize,
    hidden_state_rank4: bool,
}

impl<'a> MtpDecodeSession<'a> {
    /// Detect an MTP-head signature from graph I/O, if present.
    pub fn detect(session: &impl GraphIo) -> Result<Option<MtpHeadSignature>> {
        Ok(detect_mtp_head(
            session,
            "inputs_embeds",
            "hidden_states",
            "mtp_hidden",
            None,
        )?
        .map(|(signature, _, _)| signature))
    }

    /// Create an MTP decode session from a head graph.
    pub fn new(session: &'a Session, options: MtpDecodeOptions) -> Result<Self> {
        Self::new_with_owner(OrtSessionOwner::borrowed(session), options)
    }

    /// Create an MTP decode session that owns a shared session handle.
    pub fn new_owned(
        session: Arc<Session>,
        options: MtpDecodeOptions,
    ) -> Result<MtpDecodeSession<'static>> {
        MtpDecodeSession::new_with_owner(OrtSessionOwner::shared(session), options)
    }

    fn new_with_owner(
        session_owner: OrtSessionOwner<'a>,
        options: MtpDecodeOptions,
    ) -> Result<Self> {
        let binding = session_owner.binding()?;
        Self::from_executor(
            Box::new(OrtMtpExecution {
                binding,
                session: session_owner,
            }),
            options,
        )
    }

    /// Admit a backend executor against the same metadata/KV/state contract.
    pub fn from_executor(
        session: Box<dyn MtpHeadExecution + 'a>,
        options: MtpDecodeOptions,
    ) -> Result<Self> {
        if options.hc_mult == 0 {
            return Err(OrtError::InvalidArgument(
                "MTP hc_mult must be greater than zero".into(),
            ));
        }
        let (signature, kv_pairs, io) = detect_mtp_head(
            session.as_ref(),
            &options.embedding_input,
            &options.hidden_input,
            &options.hidden_output,
            options.state_output.as_deref(),
        )?
        .ok_or_else(|| {
            OrtError::InvalidArgument(format!(
                "MTP graph must declare embedding input '{}', hidden input '{}', and hidden output '{}'; check speculative.proposal_execution port bindings",
                options.embedding_input, options.hidden_input, options.hidden_output
            ))
        })?;
        if options.hidden_state_rank4 && io.hidden_rank != 4 {
            return Err(OrtError::InvalidArgument(format!(
                "MTP hidden_states input must be rank 4 for BSHC, got rank {}",
                io.hidden_rank
            )));
        }
        if !options.hidden_state_rank4 && io.hidden_rank != 3 {
            return Err(OrtError::InvalidArgument(format!(
                "legacy MTP hidden_states input must be rank 3, got rank {}",
                io.hidden_rank
            )));
        }
        Ok(Self {
            session,
            signature,
            mode: options.kv_mode,
            batch_size: options.batch_size,
            kv_pairs,
            current_kv: HashMap::new(),
            kv_len: 0,
            embeds_input: io.embeds_input,
            hidden_input: io.hidden_input,
            mask_input: io.mask_input,
            position_input: io.position_input,
            hidden_output: io.hidden_output,
            state_output: io.state_output,
            hc_mult: options.hc_mult,
            hidden_state_rank4: options.hidden_state_rank4,
        })
    }

    /// The introspected head signature.
    pub fn signature(&self) -> &MtpHeadSignature {
        &self.signature
    }

    /// Selected draft-cache strategy.
    pub fn mode(&self) -> MtpDraftKvMode {
        self.mode
    }

    /// Number of Hyper-Connection lanes bound in `hidden_states`.
    pub fn hc_mult(&self) -> usize {
        self.hc_mult
    }

    /// Current head KV length (always 0 in [`MtpDraftKvMode::HiddenThreaded`]).
    pub fn past_len(&self) -> usize {
        self.kv_len
    }

    /// Drop head KV state and reset the cursor.
    pub fn reset(&mut self) {
        self.current_kv.clear();
        self.kv_len = 0;
    }

    /// Rewind the head cache to `target_len` (verify/reject support).
    ///
    /// Only meaningful for [`MtpDraftKvMode::GrowCache`]; in
    /// [`MtpDraftKvMode::HiddenThreaded`] the cache is empty so this only
    /// validates `target_len == 0`.
    pub fn rewind(&mut self, target_len: usize) -> Result<()> {
        if target_len > self.kv_len {
            return Err(OrtError::InvalidArgument(format!(
                "cannot rewind MTP cache from {} to larger length {}",
                self.kv_len, target_len
            )));
        }
        if self.mode == MtpDraftKvMode::HiddenThreaded {
            self.kv_len = target_len;
            return Ok(());
        }
        if target_len == 0 {
            self.current_kv.clear();
            self.kv_len = 0;
            return Ok(());
        }
        let mut rewound = HashMap::with_capacity(self.current_kv.len());
        for pair in &self.kv_pairs {
            let value = self.current_kv.get(&pair.past).ok_or_else(|| {
                OrtError::InvalidArgument(format!("missing MTP KV tensor '{}'", pair.past))
            })?;
            let mut shape = value.shape().to_vec();
            shape[pair.seq_axis] = i64::try_from(target_len)
                .map_err(|_| OrtError::InvalidArgument("rewind length exceeds i64".into()))?;
            let prefix_is_contiguous = shape.iter().take(pair.seq_axis).all(|&dim| dim == 1);
            if !prefix_is_contiguous {
                return Err(OrtError::InvalidArgument(
                    "MTP KV rewind requires a leading batch of 1".into(),
                ));
            }
            rewound.insert(
                pair.past.clone(),
                Arc::new(Value::alias_with_shape(Arc::clone(value), &shape)?),
            );
        }
        self.current_kv = rewound;
        self.kv_len = target_len;
        Ok(())
    }

    /// Run one legacy MTP-head forward and return `mtp_hidden`.
    ///
    /// Use [`Self::step_with_state`] when the sidecar exposes recurrent
    /// Hyper-Connection state.
    pub fn step(
        &mut self,
        inputs_embeds: &[f32],
        hidden_states: &[f32],
        position_start: i64,
    ) -> Result<Vec<f32>> {
        Ok(self
            .step_with_state(inputs_embeds, hidden_states, position_start)?
            .hidden)
    }

    /// Run one MTP-head forward and return collapsed hidden plus recurrent state.
    ///
    /// `inputs_embeds` and `hidden_states` are row-major `[1, seq_len, H]`.
    /// `position_start` is the position id of the first token in the step.
    pub fn step_with_state(
        &mut self,
        inputs_embeds: &[f32],
        hidden_states: &[f32],
        position_start: i64,
    ) -> Result<MtpStepOutput> {
        let hidden = self.signature.hidden_size;
        if inputs_embeds.is_empty() || !inputs_embeds.len().is_multiple_of(hidden) {
            return Err(OrtError::InvalidArgument(format!(
                "inputs_embeds length {} must be a non-zero multiple of hidden {hidden}",
                inputs_embeds.len()
            )));
        }
        let expected_state_len = inputs_embeds
            .len()
            .checked_mul(self.hc_mult)
            .ok_or_else(|| OrtError::InvalidArgument("MTP hidden state length overflow".into()))?;
        if hidden_states.len() != expected_state_len {
            return Err(OrtError::InvalidArgument(format!(
                "hidden_states length {} must equal inputs_embeds length {} * hc_mult {}",
                hidden_states.len(),
                inputs_embeds.len(),
                self.hc_mult
            )));
        }
        let seq_len = inputs_embeds.len() / hidden;
        let seq_i64 = i64::try_from(seq_len)
            .map_err(|_| OrtError::InvalidArgument("seq_len exceeds i64".into()))?;

        let embeds = Value::from_f32_slice_as(
            inputs_embeds,
            &[self.batch_size, seq_i64, hidden as i64],
            self.signature.activation_dtype,
        )?;
        let hidden_shape = if self.hidden_state_rank4 {
            vec![self.batch_size, seq_i64, self.hc_mult as i64, hidden as i64]
        } else {
            vec![self.batch_size, seq_i64, hidden as i64]
        };
        let hidden_value = Value::from_f32_slice_as(
            hidden_states,
            &hidden_shape,
            self.signature.activation_dtype,
        )?;

        let past = if self.mode == MtpDraftKvMode::GrowCache {
            self.kv_len
        } else {
            0
        };
        let total = past + seq_len;
        let mask: Option<Value> = if self.mask_input.is_some() {
            let data = vec![1i64; self.batch_size as usize * total];
            Some(Value::from_slice_i64(
                &data,
                &[self.batch_size, total as i64],
            )?)
        } else {
            None
        };
        let positions: Option<Value> = if self.position_input.is_some() {
            let mut data = Vec::with_capacity(self.batch_size as usize * seq_len);
            for _ in 0..self.batch_size {
                for offset in 0..seq_len as i64 {
                    data.push(position_start + offset);
                }
            }
            Some(Value::from_slice_i64(&data, &[self.batch_size, seq_i64])?)
        } else {
            None
        };

        let kv = self.kv_inputs()?;
        let mut inputs = vec![
            (self.embeds_input.as_str(), &embeds),
            (self.hidden_input.as_str(), &hidden_value),
        ];
        if let (Some(name), Some(value)) = (self.mask_input.as_ref(), mask.as_ref()) {
            inputs.push((name.as_str(), value));
        }
        if let (Some(name), Some(value)) = (self.position_input.as_ref(), positions.as_ref()) {
            inputs.push((name.as_str(), value));
        }
        inputs.extend(
            kv.iter()
                .map(|(name, value)| (name.as_str(), value.as_ref())),
        );
        let outputs = self.session.run(&inputs)?;
        if outputs.len() != self.session.output_names().len() {
            return Err(OrtError::InvalidArgument(format!(
                "MTP executor returned {} values for {} declared outputs; repair the backend output mapping",
                outputs.len(),
                self.session.output_names().len()
            )));
        }
        let mut mtp_hidden = None;
        let mut mtp_state = None;
        let present_to_past = self
            .kv_pairs
            .iter()
            .map(|pair| (pair.present.as_str(), pair.past.as_str()))
            .collect::<HashMap<_, _>>();
        let mut next_kv = HashMap::with_capacity(self.kv_pairs.len());
        for (name, value) in self.session.output_names().iter().zip(outputs) {
            if *name == self.hidden_output {
                mtp_hidden = Some(self.session.materialize_f32_on_host(&value)?);
            } else if self.state_output.as_deref() == Some(name.as_str()) {
                mtp_state = Some(self.session.materialize_f32_on_host(&value)?);
            } else if let Some(past_name) = present_to_past.get(name.as_str()) {
                next_kv.insert((*past_name).to_string(), Arc::new(value));
            }
        }

        let hidden = mtp_hidden.ok_or_else(|| {
            OrtError::InvalidArgument(format!("MTP head did not produce '{}'", self.hidden_output))
        })?;
        let state = match mtp_state {
            Some(state) => state,
            None if self.hc_mult == 1 => hidden.clone(),
            None => {
                return Err(OrtError::InvalidArgument(format!(
                    "MTP head did not produce recurrent state '{}' for hc_mult {}",
                    self.state_output.as_deref().unwrap_or("mtp_state"),
                    self.hc_mult
                )));
            }
        };
        if hidden.len() != inputs_embeds.len() {
            return Err(OrtError::InvalidArgument(format!(
                "MTP hidden output length {} != expected {}",
                hidden.len(),
                inputs_embeds.len()
            )));
        }
        if state.len() != expected_state_len {
            return Err(OrtError::InvalidArgument(format!(
                "MTP state output length {} != expected {}",
                state.len(),
                expected_state_len
            )));
        }
        if self.mode == MtpDraftKvMode::GrowCache {
            self.current_kv = next_kv;
            self.kv_len = total;
        }
        Ok(MtpStepOutput { hidden, state })
    }

    fn kv_inputs(&self) -> Result<Vec<(String, Arc<Value>)>> {
        let mut inputs = Vec::with_capacity(self.kv_pairs.len());
        for pair in &self.kv_pairs {
            let value = if self.mode == MtpDraftKvMode::GrowCache
                && let Some(value) = self.current_kv.get(&pair.past)
            {
                Arc::clone(value)
            } else {
                Arc::new(empty_past_value(&pair.input)?)
            };
            inputs.push((pair.past.clone(), value));
        }
        Ok(inputs)
    }
}

struct MtpIo {
    embeds_input: String,
    hidden_input: String,
    mask_input: Option<String>,
    position_input: Option<String>,
    hidden_output: String,
    state_output: Option<String>,
    hidden_rank: usize,
}

fn detect_mtp_head<T: GraphIo + ?Sized>(
    session: &T,
    embedding_input_name: &str,
    hidden_input_name: &str,
    hidden_output_name: &str,
    state_output_name: Option<&str>,
) -> Result<Option<(MtpHeadSignature, Vec<MtpKvPair>, MtpIo)>> {
    let embeds_input = session
        .inputs()
        .iter()
        .find(|input| input.name == embedding_input_name);
    let hidden_input = session
        .inputs()
        .iter()
        .find(|input| input.name == hidden_input_name);
    let hidden_output = session
        .outputs()
        .iter()
        .find(|output| output.name == hidden_output_name);
    let (Some(embeds_input), Some(hidden_input), Some(hidden_output)) =
        (embeds_input, hidden_input, hidden_output)
    else {
        return Ok(None);
    };

    let hidden_size = last_positive_dim(&embeds_input.shape).ok_or_else(|| {
        OrtError::InvalidArgument("inputs_embeds must have a static hidden dimension".into())
    })?;
    if !matches!(
        embeds_input.dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || hidden_input.dtype != embeds_input.dtype
        || hidden_output.dtype != embeds_input.dtype
    {
        return Err(OrtError::InvalidArgument(format!(
            "MTP activation inputs/output must share Float32, Float16, or BFloat16 dtype; got embeds={:?}, hidden={:?}, output={:?}",
            embeds_input.dtype, hidden_input.dtype, hidden_output.dtype
        )));
    }
    let state_output = state_output_name
        .map(|name| {
            session
                .outputs()
                .iter()
                .find(|output| output.name == name)
                .ok_or_else(|| {
                    OrtError::InvalidArgument(format!(
                        "MTP recurrent state output '{name}' was not found"
                    ))
                })
        })
        .transpose()?;
    if let Some(state_output) = state_output
        && state_output.dtype != embeds_input.dtype
    {
        return Err(OrtError::InvalidArgument(format!(
            "MTP recurrent state output '{}' dtype {:?} does not match activation dtype {:?}",
            state_output.name, state_output.dtype, embeds_input.dtype
        )));
    }

    let kv_pairs = infer_mtp_kv_pairs(session)?;
    let (kv_heads, head_dim, dtype) = if let Some(pair) = kv_pairs.first() {
        let shape = &pair.input.shape;
        let kv_heads = usize::try_from(shape[1].max(1)).unwrap_or(1);
        let head_dim = usize::try_from(shape[shape.len() - 1].max(1)).unwrap_or(1);
        (kv_heads, head_dim, pair.input.dtype)
    } else {
        (0, 0, DataType::Float32)
    };

    let mask_input = session
        .inputs()
        .iter()
        .find(|input| matches_name(&input.name, "attention_mask"))
        .map(|input| input.name.clone());
    let position_input = session
        .inputs()
        .iter()
        .find(|input| matches_name(&input.name, "position_ids"))
        .map(|input| input.name.clone());

    let signature = MtpHeadSignature {
        hidden_size,
        kv_heads,
        head_dim,
        layers: kv_pairs
            .iter()
            .filter(|pair| {
                kv_suffix(&pair.present)
                    .map(|suffix| suffix.ends_with("key"))
                    .unwrap_or(false)
            })
            .count(),
        dtype,
        activation_dtype: embeds_input.dtype,
    };
    let io = MtpIo {
        embeds_input: embeds_input.name.clone(),
        hidden_input: hidden_input.name.clone(),
        mask_input,
        position_input,
        hidden_output: hidden_output.name.clone(),
        state_output: state_output.map(|output| output.name.clone()),
        hidden_rank: hidden_input.shape.len(),
    };
    Ok(Some((signature, kv_pairs, io)))
}

fn infer_mtp_kv_pairs<T: GraphIo + ?Sized>(session: &T) -> Result<Vec<MtpKvPair>> {
    let mut pairs = Vec::new();
    for output in session.outputs() {
        if !is_present_output(&output.name) {
            continue;
        }
        let Some(suffix) = kv_suffix(&output.name) else {
            continue;
        };
        let Some(input) = session
            .inputs()
            .iter()
            .find(|input| kv_suffix(&input.name).as_deref() == Some(suffix.as_str()))
        else {
            continue;
        };
        if input.dtype != DataType::Float32
            && input.dtype != DataType::Float16
            && input.dtype != DataType::BFloat16
        {
            return Err(OrtError::InvalidArgument(format!(
                "MTP KV input '{}' must be Float32, Float16, or BFloat16, got {:?}",
                input.name, input.dtype
            )));
        }
        if input.shape.len() < 3 {
            return Err(OrtError::InvalidArgument(format!(
                "MTP KV input '{}' has unsupported shape {:?}",
                input.name, input.shape
            )));
        }
        let seq_axis = input.shape.len() - 2;
        pairs.push(MtpKvPair {
            past: input.name.clone(),
            present: output.name.clone(),
            input: input.clone(),
            seq_axis,
        });
    }
    Ok(pairs)
}

fn empty_past_value(info: &TensorInfo) -> Result<Value> {
    let seq_axis = info.shape.len() - 2;
    let mut shape = Vec::with_capacity(info.shape.len());
    for (axis, &dim) in info.shape.iter().enumerate() {
        let value = if axis == 0 {
            1
        } else if axis == seq_axis {
            0
        } else if dim > 0 {
            dim
        } else {
            return Err(OrtError::InvalidArgument(format!(
                "cannot infer static dimension {axis} for empty MTP KV input '{}'",
                info.name
            )));
        };
        shape.push(value);
    }
    Value::empty(&shape, info.dtype)
}

fn matches_name(name: &str, target: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == target || lower.ends_with(&format!(".{target}"))
}

fn last_positive_dim(shape: &[i64]) -> Option<usize> {
    shape.last().and_then(|&dim| usize::try_from(dim).ok())
}

fn is_present_output(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("present") && (lower.contains("key") || lower.contains("value"))
}

fn kv_suffix(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    for prefix in [
        "past_key_values.",
        "present_key_values.",
        "past.",
        "present.",
    ] {
        if let Some(suffix) = lower.strip_prefix(prefix) {
            return Some(suffix.to_string());
        }
    }
    None
}

#[cfg(test)]
mod executor_contract_tests {
    use super::*;
    use crate::GraphIoMetadata;

    struct Head {
        io: GraphIoMetadata,
        runs: usize,
    }
    impl GraphIo for Head {
        fn inputs(&self) -> &[TensorInfo] {
            self.io.inputs()
        }
        fn outputs(&self) -> &[TensorInfo] {
            self.io.outputs()
        }
        fn input_names(&self) -> &[String] {
            self.io.input_names()
        }
        fn output_names(&self) -> &[String] {
            self.io.output_names()
        }
    }
    impl MtpHeadExecution for Head {
        fn run(&mut self, inputs: &[(&str, &Value)]) -> Result<Vec<Value>> {
            self.runs += 1;
            let past = inputs
                .iter()
                .find(|(n, _)| *n == "past_key_values.0.key")
                .unwrap()
                .1
                .shape()[2];
            // The second run violates the declared hidden contract. No cache
            // value or cursor from that failed step may become observable.
            let width = if self.runs == 2 { 1 } else { 2 };
            Ok(vec![
                Value::from_slice_f32(&vec![1.0; width], &[1, 1, width as i64])?,
                Value::from_slice_f32(&vec![1.0; (past as usize + 1) * 2], &[1, 1, past + 1, 2])?,
            ])
        }
    }
    fn head() -> Head {
        let tensor = |name: &str, shape: &[i64]| TensorInfo {
            name: name.into(),
            dtype: DataType::Float32,
            shape: shape.to_vec(),
        };
        Head {
            runs: 0,
            io: GraphIoMetadata::new(
                vec![
                    tensor("inputs_embeds", &[1, 1, 2]),
                    tensor("hidden_states", &[1, 1, 2]),
                    tensor("past_key_values.0.key", &[1, 1, -1, 2]),
                ],
                vec![
                    tensor("mtp_hidden", &[1, 1, 2]),
                    tensor("present.0.key", &[1, 1, -1, 2]),
                ],
            ),
        }
    }
    #[test]
    fn executor_failure_does_not_commit_draft_cache() -> Result<()> {
        let mut decode = MtpDecodeSession::from_executor(
            Box::new(head()),
            MtpDecodeOptions {
                kv_mode: MtpDraftKvMode::GrowCache,
                ..Default::default()
            },
        )?;
        decode.step(&[1.0, 2.0], &[0.0, 0.0], 0)?;
        assert_eq!(decode.past_len(), 1);
        let error = decode.step(&[1.0, 2.0], &[0.0, 0.0], 1).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("MTP hidden output length 1 != expected 2")
        );
        assert_eq!(decode.past_len(), 1);
        decode.step(&[1.0, 2.0], &[0.0, 0.0], 1)?;
        assert_eq!(decode.past_len(), 2);
        Ok(())
    }
}
