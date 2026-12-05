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
    DataType, GraphIo, OrtError, ProposerGraphExecution, Result, Session, TensorInfo, Value,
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

/// Stateful runner for an MTP-head ONNX graph.
///
/// Holds the head's own single-layer KV state (when growing) and runs one
/// forward step at a time. It does not select tokens or drive a proposal loop.
/// Immutable cache ownership captured from one actual head runner. Graph
/// kernels and recurrent hidden state require their own enclosing boundary.
#[derive(Clone)]
pub struct MtpPastSnapshot {
    origin: Arc<()>,
    kv: Arc<HashMap<String, Arc<Value>>>,
    len: usize,
}
/// A retained tensor view deliberately does not expose Value's mutable methods.
pub struct MtpTensorView<'a> {
    value: &'a Value,
}
impl MtpTensorView<'_> {
    pub fn shape(&self) -> &[i64] {
        self.value.shape()
    }
    pub fn dtype(&self) -> DataType {
        self.value.dtype()
    }
    pub fn as_raw_bytes(&self) -> Result<&[u8]> {
        self.value.as_raw_bytes().map_err(Into::into)
    }
}
impl MtpPastSnapshot {
    pub fn shares_runner_origin(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.origin, &other.origin)
    }
    pub fn shares_cache_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.origin, &other.origin) && Arc::ptr_eq(&self.kv, &other.kv)
    }
    pub fn tensors(&self) -> impl Iterator<Item = (&str, MtpTensorView<'_>)> {
        self.kv.iter().map(|(name, value)| {
            (
                name.as_str(),
                MtpTensorView {
                    value: value.as_ref(),
                },
            )
        })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn payload_bytes(&self) -> Result<u64> {
        self.kv.values().try_fold(0u64, |total, value| {
            let bytes = u64::try_from(value.as_raw_bytes()?.len()).map_err(|_| {
                OrtError::InvalidArgument(
                    "MTP retained tensor bytes exceed the portable byte range; use a smaller cache"
                        .into(),
                )
            })?;
            total.checked_add(bytes).ok_or_else(|| {
                OrtError::InvalidArgument(
                    "MTP retained cache byte count overflows; restore a smaller prefix".into(),
                )
            })
        })
    }
}

pub struct MtpDecodeSession<'a> {
    session: Box<dyn ProposerGraphExecution + 'a>,
    signature: MtpHeadSignature,
    mode: MtpDraftKvMode,
    batch_size: i64,
    kv_pairs: Vec<MtpKvPair>,
    current_kv: Arc<HashMap<String, Arc<Value>>>,
    empty_kv: Arc<HashMap<String, Arc<Value>>>,
    origin: Arc<()>,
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
            &[],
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
        Self::from_executor(
            Box::new(crate::proposer_graph::OrtProposerGraphExecution::new(
                session_owner,
            )?),
            options,
        )
    }

    /// Admit a backend executor against the same metadata/KV/state contract.
    pub fn from_executor(
        session: Box<dyn ProposerGraphExecution + 'a>,
        options: MtpDecodeOptions,
    ) -> Result<Self> {
        Self::from_executor_with_state_bindings(session, options, &[])
    }

    /// Declared separately owned full-state ports take precedence over legacy
    /// append-KV naming. The caller must retain and supply every such input and
    /// capture its corresponding output in one complete transactional owner.
    /// No indexed cursor or valid length is inferred from this runner's count.
    pub fn from_executor_with_state_bindings(
        session: Box<dyn ProposerGraphExecution + 'a>,
        options: MtpDecodeOptions,
        state_bindings: &[(String, String)],
    ) -> Result<Self> {
        for (index, (input, output)) in state_bindings.iter().enumerate() {
            if !session.inputs().iter().any(|port| &port.name == input)
                || !session.outputs().iter().any(|port| &port.name == output)
                || state_bindings[..index]
                    .iter()
                    .any(|(old_input, old_output)| old_input == input || old_output == output)
                || input == &options.embedding_input
                || input == &options.hidden_input
                || output == &options.hidden_output
                || options.state_output.as_ref() == Some(output)
            {
                return Err(OrtError::InvalidArgument(format!(
                    "MTP separate state binding '{input}' -> '{output}' is missing, duplicated or shadows an invocation/carry port; provide the exact loaded state owner"
                )));
            }
        }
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
            state_bindings,
        )?
        .ok_or_else(|| {
            OrtError::InvalidArgument(format!(
                "MTP graph must declare embedding input '{}', hidden input '{}', and hidden output '{}'; check speculative.proposal_execution port bindings",
                options.embedding_input, options.hidden_input, options.hidden_output
            ))
        })?;
        if !state_bindings.is_empty() && io.mask_input.is_some() {
            return Err(OrtError::InvalidArgument(
                "MTP separately owned indexed state cannot use the legacy forward-count attention_mask builder; derive its mask inside the graph from the declared logical-length input, or provide a complete indexed-mask binding capability".into(),
            ));
        }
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
        let empty_kv = Arc::new(HashMap::new());
        Ok(Self {
            session,
            signature,
            mode: options.kv_mode,
            batch_size: options.batch_size,
            kv_pairs,
            current_kv: Arc::clone(&empty_kv),
            empty_kv,
            origin: Arc::new(()),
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

    /// Recognize the exact declared cache binding already owned by this runner.
    pub fn owns_cache_binding(&self, input: &str, output: &str, axis: usize) -> bool {
        self.kv_pairs
            .iter()
            .any(|pair| pair.past == input && pair.present == output && pair.seq_axis == axis)
    }

    /// Inputs materialized from each actual MTP invocation. This does not
    /// include recurrent cache/fixed cells: their owners must be admitted
    /// separately against the loaded input/output inventory.
    pub fn supplies_invocation_input(&self, input: &str) -> bool {
        input == self.embeds_input
            || input == self.hidden_input
            || self.mask_input.as_deref() == Some(input)
            || self.position_input.as_deref() == Some(input)
    }

    /// Actual configured batch rows used by this head runner.
    pub fn batch_size(&self) -> i64 {
        self.batch_size
    }

    /// Conditioning geometry from the declared MTP layout and actual forward
    /// request. This is shared by execution and explicit conditioning cells.
    pub fn conditioning_shape(&self, sequence_len: usize) -> Result<Vec<i64>> {
        let sequence = i64::try_from(sequence_len).map_err(|_| {
            OrtError::InvalidArgument("MTP conditioning sequence exceeds signed dimensions".into())
        })?;
        let hidden = i64::try_from(self.signature.hidden_size).map_err(|_| {
            OrtError::InvalidArgument("MTP hidden width exceeds signed dimensions".into())
        })?;
        let lanes = i64::try_from(self.hc_mult).map_err(|_| {
            OrtError::InvalidArgument(
                "MTP conditioning lane count exceeds signed dimensions".into(),
            )
        })?;
        if sequence <= 0 || self.batch_size <= 0 {
            return Err(OrtError::InvalidArgument("MTP conditioning requires positive actual batch/sequence rows; supply a nonempty head input".into()));
        }
        Ok(if self.hidden_state_rank4 {
            vec![self.batch_size, sequence, lanes, hidden]
        } else {
            vec![self.batch_size, sequence, hidden]
        })
    }

    /// Exact loaded graph contracts for explicitly declared recurrence bindings.
    pub fn input_metadata(&self) -> &[TensorInfo] {
        self.session.inputs()
    }
    /// Exact loaded output contracts, including explicit recurrent outputs.
    pub fn output_metadata(&self) -> &[TensorInfo] {
        self.session.outputs()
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

    /// Temporary host storage needed by a valid declared head forward. Callers
    /// must keep this admission alive until returned hidden/state vectors drop
    /// or their backing is moved into another payload owner. Retained cache-map
    /// metadata uses ordinary ownership; tensors keep their original allocator owners.
    pub fn host_workspace_bytes(&self, sequence_len: usize) -> Result<u64> {
        let fail = || {
            OrtError::InvalidArgument("MTP host workspace overflows or has invalid batch/sequence geometry; reduce the declared dimensions/cache or use a nonempty forward".into())
        };
        let batch = usize::try_from(self.batch_size)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(fail)?;
        if sequence_len == 0 {
            return Err(fail());
        }
        let rows = batch.checked_mul(sequence_len).ok_or_else(fail)?;
        let embeds = rows
            .checked_mul(self.signature.hidden_size)
            .ok_or_else(fail)?;
        let hidden = embeds.checked_mul(self.hc_mult).ok_or_else(fail)?;
        let activation = embeds
            .checked_add(hidden)
            .and_then(|n| n.checked_mul(self.signature.activation_dtype.byte_size()))
            .ok_or_else(fail)?;
        let outputs = embeds
            .checked_add(hidden)
            .and_then(|n| n.checked_mul(2 * std::mem::size_of::<f32>()))
            .ok_or_else(fail)?;
        let past = if self.mode == MtpDraftKvMode::GrowCache {
            self.kv_len
        } else {
            0
        };
        let mask = if self.mask_input.is_some() {
            past.checked_add(sequence_len)
                .and_then(|n| n.checked_mul(batch))
                .ok_or_else(fail)?
        } else {
            0
        };
        let positions = if self.position_input.is_some() {
            rows
        } else {
            0
        };
        let integer_peak = mask.checked_mul(2).ok_or_else(fail)?.max(
            mask.checked_add(positions.checked_mul(2).ok_or_else(fail)?)
                .ok_or_else(fail)?,
        );
        let integers = integer_peak
            .checked_mul(std::mem::size_of::<i64>())
            .ok_or_else(fail)?;
        let ports = self
            .kv_pairs
            .len()
            .checked_add(
                2 + usize::from(self.mask_input.is_some())
                    + usize::from(self.position_input.is_some()),
            )
            .ok_or_else(fail)?;
        let input_descriptors = ports
            .checked_mul(2)
            .and_then(|n| n.checked_mul(std::mem::size_of::<(&str, &Value)>()))
            .ok_or_else(fail)?;
        let mut temporary_values = (3usize
            + 2 * if self.hidden_state_rank4 { 4 } else { 3 }
            + 2 * usize::from(self.mask_input.is_some())
            + 2 * usize::from(self.position_input.is_some()))
        .checked_mul(std::mem::size_of::<i64>())
        .ok_or_else(fail)?;
        for pair in &self.kv_pairs {
            temporary_values = temporary_values
                .checked_add(std::mem::size_of::<(String, Arc<Value>)>())
                .and_then(|n| n.checked_add(pair.past.len()))
                .and_then(|n| {
                    n.checked_add(std::mem::size_of::<Value>() + 2 * std::mem::size_of::<usize>())
                })
                .and_then(|n| {
                    n.checked_add(
                        pair.input
                            .shape
                            .len()
                            .checked_mul(std::mem::size_of::<i64>())?,
                    )
                })
                .ok_or_else(fail)?;
        }
        temporary_values = temporary_values
            .checked_add(
                self.session
                    .outputs()
                    .len()
                    .checked_mul(2)
                    .and_then(|n| n.checked_mul(std::mem::size_of::<Value>()))
                    .ok_or_else(fail)?,
            )
            .ok_or_else(fail)?;
        for output in self.session.outputs() {
            if !self.kv_pairs.iter().any(|pair| pair.present == output.name) {
                temporary_values = temporary_values
                    .checked_add(
                        output
                            .shape
                            .len()
                            .checked_mul(std::mem::size_of::<i64>())
                            .ok_or_else(fail)?,
                    )
                    .ok_or_else(fail)?;
            }
        }
        let pairs = self
            .kv_pairs
            .len()
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .and_then(usize::checked_next_power_of_two)
            .ok_or_else(fail)?;
        let lookup = pairs
            .checked_mul(std::mem::size_of::<(&str, &str)>() + std::mem::size_of::<usize>())
            .and_then(|n| n.checked_add(std::mem::size_of::<HashMap<&str, &str>>()))
            .ok_or_else(fail)?;
        let bytes = activation
            .checked_add(outputs)
            .and_then(|n| n.checked_add(integers))
            .and_then(|n| n.checked_add(input_descriptors))
            .and_then(|n| n.checked_add(temporary_values))
            .and_then(|n| n.checked_add(lookup))
            .ok_or_else(fail)?;
        u64::try_from(bytes).map_err(|_| fail())
    }

    /// Share immutable cache backing; this does not capture graph kernels.
    /// Native retained owners must retain the admission for this exact map.
    pub fn snapshot_past(&self) -> MtpPastSnapshot {
        MtpPastSnapshot {
            origin: Arc::clone(&self.origin),
            kv: Arc::clone(&self.current_kv),
            len: self.kv_len,
        }
    }

    /// Validate before modifying live state, using each declared cache port's
    /// actual dtype, rank and sequence axis rather than a fixed layout.
    pub fn validate_past(&self, snapshot: &MtpPastSnapshot) -> Result<()> {
        if !Arc::ptr_eq(&self.origin, &snapshot.origin) {
            return Err(OrtError::InvalidArgument("MTP cache belongs to another loaded head/provider; restore through its original runner or a complete validated portable import".into()));
        }
        if self.mode == MtpDraftKvMode::HiddenThreaded && snapshot.len != 0 {
            return Err(OrtError::InvalidArgument("MTP hidden-threaded cache has a nonzero retained cursor; restore its complete hidden/graph boundary instead".into()));
        }
        let expected = if snapshot.len == 0 || self.mode == MtpDraftKvMode::HiddenThreaded {
            0
        } else {
            self.kv_pairs.len()
        };
        if snapshot.kv.len() != expected {
            return Err(OrtError::InvalidArgument("MTP cache inventory differs from its materialized cursor; restore a complete cache boundary".into()));
        }
        let len = i64::try_from(snapshot.len).map_err(|_| {
            OrtError::InvalidArgument(
                "MTP cache cursor exceeds signed tensor dimensions; restore a smaller prefix"
                    .into(),
            )
        })?;
        for pair in &self.kv_pairs {
            if snapshot.len == 0 {
                continue;
            }
            let value = snapshot.kv.get(&pair.past).ok_or_else(|| OrtError::InvalidArgument(format!("MTP retained cache is missing declared tensor '{}'; restore the complete inventory", pair.past)))?;
            if value.dtype() != pair.input.dtype
                || value.shape().len() != pair.input.shape.len()
                || value.shape().get(pair.seq_axis) != Some(&len)
                || pair.input.shape.iter().enumerate().any(|(axis, &dim)| {
                    axis != pair.seq_axis && dim >= 0 && value.shape()[axis] != dim
                })
            {
                return Err(OrtError::InvalidArgument(format!(
                    "MTP cache '{}' shape/dtype/cursor differs from its declared head port; restore an intact boundary",
                    pair.past
                )));
            }
        }
        Ok(())
    }

    /// Exact loaded bindings for portable preflight; callers must not infer
    /// sequence axes or tensor names from naming conventions at import time.
    pub fn cache_inputs(&self) -> impl Iterator<Item = (&str, DataType, &[i64], usize)> {
        self.kv_pairs.iter().map(|pair| {
            (
                pair.past.as_str(),
                pair.input.dtype,
                pair.input.shape.as_slice(),
                pair.seq_axis,
            )
        })
    }
    /// Build a detached, validated same-runner snapshot without installing it.
    /// The caller retains admission for the map/Value descriptors; each Value
    /// must retain its actual immutable payload owner independently.
    pub fn import_past(
        &self,
        len: usize,
        tensors: HashMap<String, Arc<Value>>,
    ) -> Result<MtpPastSnapshot> {
        let snapshot = MtpPastSnapshot {
            origin: Arc::clone(&self.origin),
            kv: Arc::new(tensors),
            len,
        };
        self.validate_past(&snapshot)?;
        Ok(snapshot)
    }
    /// Same-runner restoration shares the original immutable map and Values.
    pub fn restore_past(&mut self, snapshot: &MtpPastSnapshot) -> Result<()> {
        self.validate_past(snapshot)?;
        self.current_kv = Arc::clone(&snapshot.kv);
        self.kv_len = snapshot.len;
        Ok(())
    }

    /// Current head KV length (always 0 in [`MtpDraftKvMode::HiddenThreaded`]).
    pub fn past_len(&self) -> usize {
        self.kv_len
    }

    /// Drop head KV state and reset the cursor.
    pub fn reset(&mut self) {
        self.current_kv = Arc::clone(&self.empty_kv);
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
            self.current_kv = Arc::clone(&self.empty_kv);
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
        self.current_kv = Arc::new(rewound);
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
        self.step_with_recurrence(inputs_embeds, hidden_states, position_start, &[], |_, _| {
            Ok(())
        })
    }

    /// Execute explicitly bound non-KV recurrent cells alongside the head's
    /// declared embedding/conditioning/cache ports. The caller captures outputs
    /// into its actual funded owner before this call returns, and must retain
    /// complete kernel/private undo if execution or capture fails.
    pub fn step_with_recurrence(
        &mut self,
        inputs_embeds: &[f32],
        hidden_states: &[f32],
        position_start: i64,
        cells: &[(&str, &Value)],
        mut capture: impl for<'view> FnMut(&str, MtpTensorView<'view>) -> Result<()>,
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
        let hidden_shape = self.conditioning_shape(seq_len)?;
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
        let total = past.checked_add(seq_len).ok_or_else(|| OrtError::InvalidArgument("MTP cache prefix plus forward sequence overflows; shorten or reset the retained prefix".into()))?;
        let total_i64 = i64::try_from(total).map_err(|_| OrtError::InvalidArgument("MTP cache prefix exceeds signed tensor dimensions; shorten or reset the retained prefix".into()))?;
        position_start.checked_add(seq_i64 - 1).ok_or_else(|| OrtError::InvalidArgument("MTP absolute position plus forward sequence overflows; shorten the prefix or correct its declared position".into()))?;
        let mask: Option<Value> = if self.mask_input.is_some() {
            let data = vec![1i64; self.batch_size as usize * total];
            Some(Value::from_slice_i64(&data, &[self.batch_size, total_i64])?)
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
        for &(name, value) in cells {
            if inputs.iter().any(|(bound, _)| *bound == name) {
                return Err(OrtError::InvalidArgument(format!(
                    "MTP recurrent input '{name}' shadows a reserved embedding/conditioning/KV binding; declare one unambiguous state owner"
                )));
            }
            let port = self.session.inputs().iter().find(|input| input.name == name)
                .ok_or_else(|| OrtError::InvalidArgument(format!("MTP recurrent input '{name}' is absent from the loaded graph; correct its explicit recurrence binding")))?;
            if value.dtype() != port.dtype
                || value.shape().len() != port.shape.len()
                || port
                    .shape
                    .iter()
                    .zip(value.shape())
                    .any(|(&declared, &actual)| declared >= 0 && declared != actual)
            {
                return Err(OrtError::InvalidArgument(format!(
                    "MTP recurrent input '{name}' shape/dtype differs from its declared graph port; restore the matching complete cell"
                )));
            }
            inputs.push((name, value));
        }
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
            capture(name, MtpTensorView { value: &value })?;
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
            let candidate = MtpPastSnapshot {
                origin: Arc::clone(&self.origin),
                kv: Arc::new(next_kv),
                len: total,
            };
            self.validate_past(&candidate)?;
            self.current_kv = candidate.kv;
            self.kv_len = candidate.len;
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
                Arc::new(empty_past_value(
                    &pair.input,
                    pair.seq_axis,
                    self.batch_size,
                )?)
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
    state_bindings: &[(String, String)],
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

    let kv_pairs = infer_mtp_kv_pairs(session, state_bindings)?;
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

fn infer_mtp_kv_pairs<T: GraphIo + ?Sized>(
    session: &T,
    state_bindings: &[(String, String)],
) -> Result<Vec<MtpKvPair>> {
    let mut pairs = Vec::new();
    for output in session.outputs() {
        if state_bindings
            .iter()
            .any(|(_, bound)| bound == &output.name)
        {
            continue;
        }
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
        // The explicit owner claims the input as well as its selected output;
        // another legacy-looking debug output must not create a second cache.
        if state_bindings.iter().any(|(bound, _)| bound == &input.name) {
            continue;
        }
        if input.dtype != DataType::Float32
            && input.dtype != DataType::Float16
            && input.dtype != DataType::BFloat16
        {
            return Err(OrtError::InvalidArgument(format!(
                "MTP KV input '{}' must be Float32, Float16, or BFloat16, got {:?}",
                input.name, input.dtype
            )));
        }
        if input.shape.len() < 2 {
            return Err(OrtError::InvalidArgument(format!(
                "MTP KV input '{}' has unsupported shape {:?}",
                input.name, input.shape
            )));
        }
        let seq_axis = declared_mtp_cache_axis(input, output)?;
        pairs.push(MtpKvPair {
            past: input.name.clone(),
            present: output.name.clone(),
            input: input.clone(),
            seq_axis,
        });
    }
    Ok(pairs)
}

fn declared_mtp_cache_axis(input: &TensorInfo, output: &TensorInfo) -> Result<usize> {
    if input.shape.len() != output.shape.len() || input.dtype != output.dtype {
        return Err(OrtError::InvalidArgument(format!(
            "MTP cache '{}' {:?}/{:?} and present '{}' {:?}/{:?} do not declare the same tensor rank/type; export matching cache input/output metadata",
            input.name, input.shape, input.dtype, output.name, output.shape, output.dtype
        )));
    }
    for info in [input, output] {
        if info.shape[0] == 0 || info.shape[0] > 1 {
            return Err(OrtError::InvalidArgument(format!(
                "MTP cache '{}' shape {:?} does not declare the selected single-sequence leading-batch ABI; export batch-first cache metadata for batch_size=1",
                info.name, info.shape
            )));
        }
    }
    let mut axes = input
        .shape
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, dim)| **dim <= 0);
    let first = axes.next();
    let second = axes.next();
    let Some((axis, _)) = first else {
        return Err(OrtError::InvalidArgument(format!(
            "MTP cache '{}' shape {:?} has no declared variable or initially-empty sequence dimension; export explicit cache sequence metadata and fixed remaining dimensions",
            input.name, input.shape
        )));
    };
    if second.is_some() {
        return Err(OrtError::InvalidArgument(format!(
            "MTP cache '{}' shape {:?} has ambiguous variable/empty sequence dimensions; export one explicit sequence dimension and fixed remaining cache geometry instead of relying on tensor rank",
            input.name, input.shape
        )));
    }
    for (index, (&past, &present)) in input.shape.iter().zip(&output.shape).enumerate().skip(1) {
        if index != axis && (past <= 0 || (present >= 0 && present != past)) {
            return Err(OrtError::InvalidArgument(format!(
                "MTP cache '{}' dimension {index} ({past}) differs from present '{}' ({present}); export matching fixed non-sequence cache geometry",
                input.name, output.name
            )));
        }
    }
    Ok(axis)
}

fn empty_past_value(info: &TensorInfo, seq_axis: usize, batch_size: i64) -> Result<Value> {
    let mut shape = Vec::with_capacity(info.shape.len());
    for (axis, &dim) in info.shape.iter().enumerate() {
        let value = if axis == 0 {
            batch_size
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
    Value::empty(&shape, info.dtype).map_err(Into::into)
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
    impl ProposerGraphExecution for Head {
        fn run(&mut self, inputs: &[(&str, &Value)]) -> onnx_genai_model_io::Result<Vec<Value>> {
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
