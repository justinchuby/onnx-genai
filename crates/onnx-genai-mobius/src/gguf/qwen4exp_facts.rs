//! Inspected GGUF facts/roles only. This is not a registered executable model.
//! Source: llama.cpp230c2d5 qwen4exp.cpp / conversion/qwen4exp.py + qwen.py.
use crate::{MobiusError, Result, component::TensorBinding};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
const ARCH: &str = "qwen4exp";
fn invalid(field: &str, reason: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "GGUF Qwen4Exp fact/role {field:?}: {reason}; repair the declared source contract or implement that explicit semantic profile before building"
    ))
}
fn checked_mul(a: usize, b: usize, field: &str) -> Result<usize> {
    a.checked_mul(b)
        .filter(|&n| i64::try_from(n).is_ok())
        .ok_or_else(|| invalid(field, "dimension product exceeds INT64"))
}
fn integer(value: M<'_>, key: &str) -> Result<i64> {
    match value {
        M::Uint8(v) => Ok(v.into()),
        M::Uint16(v) => Ok(v.into()),
        M::Uint32(v) => Ok(v.into()),
        M::Uint64(v) => i64::try_from(v).map_err(|_| invalid(key, "integer exceeds INT64")),
        M::Int8(v) => Ok(v.into()),
        M::Int16(v) => Ok(v.into()),
        M::Int32(v) => Ok(v.into()),
        M::Int64(v) => Ok(v),
        _ => Err(invalid(
            key,
            "expected an exact integer, never bool/float hash constants",
        )),
    }
}
struct Facts<'i, 'a> {
    index: &'i GgufIndex<'a>,
    consumed: BTreeSet<String>,
    max_array_values: usize,
}
impl<'i, 'a> Facts<'i, 'a> {
    fn take(&mut self, suffix: &str) -> Option<M<'a>> {
        let key = format!("{ARCH}.{suffix}");
        self.consumed.insert(key.clone());
        self.index.metadata.get(key.as_str()).copied()
    }
    fn n(&mut self, key: &str, default: Option<usize>) -> Result<usize> {
        match self.take(key) {
            None => default.ok_or_else(|| invalid(key, "required metadata missing")),
            Some(v) => {
                usize::try_from(integer(v, key)?).map_err(|_| invalid(key, "negative geometry"))
            }
        }
    }
    fn positive(&mut self, key: &str) -> Result<usize> {
        let n = self.n(key, None)?;
        if n == 0 {
            Err(invalid(key, "must be positive"))
        } else {
            Ok(n)
        }
    }
    fn real(&mut self, key: &str, default: Option<f64>) -> Result<f64> {
        let v = match self.take(key) {
            None => default.ok_or_else(|| invalid(key, "required number missing"))?,
            Some(M::Float32(v)) => v as f64,
            Some(M::Float64(v)) => v,
            Some(v) => integer(v, key)? as f64,
        };
        if v.is_finite() {
            Ok(v)
        } else {
            Err(invalid(key, "must be finite"))
        }
    }
    fn ints(&mut self, key: &str) -> Result<Option<Vec<i64>>> {
        self.take(key)
            .map(|v| match v {
                M::Array(a) if a.len() <= self.max_array_values => {
                    a.iter().map(|v| integer(v?, key)).collect()
                }
                M::Array(_) => Err(invalid(
                    key,
                    "array exceeds configured fact-value admission limit",
                )),
                _ => Err(invalid(key, "expected an integer array")),
            })
            .transpose()
    }
    fn layer_n(&mut self, key: &str, count: usize, default: Option<usize>) -> Result<Vec<usize>> {
        match self.take(key) {
            Some(M::Array(a)) => {
                if a.len() != count || a.len() > self.max_array_values {
                    return Err(invalid(
                        key,
                        "per-layer array must match stored block_count within the configured fact-value limit",
                    ));
                }
                let v = a
                    .iter()
                    .map(|v| {
                        usize::try_from(integer(v?, key)?)
                            .map_err(|_| invalid(key, "negative layer geometry"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                if v.len() != count {
                    return Err(invalid(
                        key,
                        "per-layer array length must equal stored block_count",
                    ));
                }
                Ok(v)
            }
            Some(v) => Ok(vec![
                usize::try_from(integer(v, key)?)
                    .map_err(|_| invalid(key, "negative geometry"))?;
                count
            ]),
            None => Ok(vec![
                default.ok_or_else(|| invalid(
                    key,
                    "required geometry missing"
                ))?;
                count
            ]),
        }
    }
    fn closure(&self) -> Result<()> {
        for key in self.index.metadata.keys() {
            if key.starts_with("qwen4exp.") && !self.consumed.contains(*key) {
                return Err(invalid(
                    key,
                    "unknown or unconsumed architecture semantic field",
                ));
            }
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug)]
pub struct FactLimits {
    pub max_layers: usize,
    pub max_tensors: usize,
    pub max_array_values: usize,
}
#[derive(Clone, Debug)]
pub struct Geometry {
    pub stored_layers: usize,
    pub trunk_layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub context: usize,
    pub streams: usize,
    pub lowrank: usize,
    pub epsilon: f32,
    pub rope_base: f64,
    pub rope_width: usize,
    pub rope_sections: Vec<usize>,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub key_width: usize,
    pub value_width: usize,
    pub linear_key_heads: usize,
    pub linear_value_heads: usize,
    pub linear_key_width: usize,
    pub linear_value_width: usize,
    pub convolution_kernel: usize,
    pub index_heads: usize,
    pub index_width: usize,
    pub index_budget: usize,
    pub compression: usize,
}
/// Inspected source geometry/range only, not permission to reopen or read a file.
/// Lowering must bind the caller's original admitted source through the canonical loader.
#[derive(Clone, Debug)]
pub struct OriginalTensor {
    binding: TensorBinding,
    offset: usize,
    bytes: usize,
}
impl OriginalTensor {
    pub fn binding(&self) -> &TensorBinding {
        &self.binding
    }
    pub fn byte_range(&self) -> (usize, usize) {
        (self.offset, self.bytes)
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum View {
    Reshape(Vec<usize>),
    Slice {
        axis: usize,
        start: usize,
        end: usize,
    },
    InterleavedHeadHalf {
        heads: usize,
        width: usize,
        half: usize,
    },
}
#[derive(Clone, Debug)]
pub struct TensorView {
    source: Arc<OriginalTensor>,
    steps: Vec<View>,
    shape: Vec<usize>,
}
impl TensorView {
    pub fn source(&self) -> &OriginalTensor {
        &self.source
    }
    pub fn steps(&self) -> &[View] {
        &self.steps
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueHeadOrder {
    TiledRepeatKey,
    GroupedKeyRepeat,
}
#[derive(Clone, Debug)]
pub struct ResidualRoles {
    pub effective_norm: TensorView,
    pub down: TensorView,
    pub up: TensorView,
    pub inject: Option<TensorView>,
}
#[derive(Clone, Debug)]
pub struct MoeRoles {
    pub router: TensorView,
    pub gate: TensorView,
    pub up: TensorView,
    pub down: TensorView,
    pub shared_gate: TensorView,
    pub shared_up: TensorView,
    pub shared_down: TensorView,
    pub shared_scalar_gate: TensorView,
    pub experts: usize,
    pub selected: usize,
    pub intermediate: usize,
    pub shared_intermediate: usize,
    pub normalize_selected: bool,
    pub routed_output_scale: f32,
}
#[derive(Clone, Debug)]
pub enum MixerRoles {
    GatedDelta {
        output_gate: crate::nn::GatedDeltaOutputGate,
        qkv: TensorView,
        z: TensorView,
        beta: TensorView,
        alpha: TensorView,
        negative_exp_a: TensorView,
        dt_bias: TensorView,
        conv: TensorView,
        direct_norm: TensorView,
        out: TensorView,
        stored_v: ValueHeadOrder,
        stored_out_v: ValueHeadOrder,
    },
    Qsa {
        query: TensorView,
        gate: TensorView,
        key: TensorView,
        value: TensorView,
        out: TensorView,
        effective_q_norm: TensorView,
        effective_k_norm: TensorView,
        index_q: TensorView,
        index_k: TensorView,
        effective_index_q_norm: TensorView,
        effective_index_k_norm: TensorView,
    },
}
#[derive(Clone, Debug)]
pub struct PleRoles {
    pub table: TensorView,
    pub table_scale: Option<TensorView>,
    pub key: TensorView,
    pub value: TensorView,
    pub effective_norm_key: TensorView,
    pub effective_norm_query: TensorView,
    pub effective_norm_conv: TensorView,
    pub conv: TensorView,
    pub size: usize,
    pub heads_per_order: usize,
    pub eos: i64,
    pub image_token: Option<i64>,
    /// GGUF zero/missing image-token metadata falls back to EOS, matching the saved frontend.
    pub embedding_only_token: i64,
    pub multipliers: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
}
#[derive(Clone, Debug)]
pub struct LayerDefinition {
    pub attention_residual: ResidualRoles,
    pub mixer: MixerRoles,
    pub ffn_residual: ResidualRoles,
    pub moe: MoeRoles,
    pub ple: Option<PleRoles>,
    pub mtp: bool,
}
#[derive(Clone, Debug)]
pub struct MtpRoles {
    pub layer: usize,
    pub embedding_hidden: TensorView,
    pub effective_embedding_norm: TensorView,
    pub effective_stream_norm: TensorView,
    pub head: ResidualRoles,
}
#[derive(Clone, Debug)]
pub enum StateGeometry {
    GatedDelta {
        layer: usize,
        value_heads: usize,
        key_width: usize,
        value_width: usize,
        conv_channels: usize,
        conv_history: usize,
    },
    Qsa {
        layer: usize,
        kv_heads: usize,
        key_width: usize,
        value_width: usize,
        index_heads: usize,
        index_width: usize,
        compression: usize,
        rope_width: usize,
    },
    Ple {
        layer: usize,
        token_history: usize,
        conv_channels: usize,
        conv_history: usize,
    },
}
/// An inspected source definition, intentionally no Graph/BuiltModel conversion.
pub struct Qwen4ExpDefinition {
    geometry: Geometry,
    embedding: TensorView,
    output: TensorView,
    head: ResidualRoles,
    layers: Vec<LayerDefinition>,
    mtp: Vec<MtpRoles>,
    states: Vec<StateGeometry>,
    sources: BTreeMap<String, Arc<OriginalTensor>>,
}
impl Qwen4ExpDefinition {
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }
    pub fn embedding(&self) -> &TensorView {
        &self.embedding
    }
    pub fn output(&self) -> &TensorView {
        &self.output
    }
    pub fn head(&self) -> &ResidualRoles {
        &self.head
    }
    pub fn layers(&self) -> &[LayerDefinition] {
        &self.layers
    }
    pub fn mtp(&self) -> &[MtpRoles] {
        &self.mtp
    }
    pub fn states(&self) -> &[StateGeometry] {
        &self.states
    }
    pub fn sources(&self) -> &BTreeMap<String, Arc<OriginalTensor>> {
        &self.sources
    }
}
struct Roles {
    sources: BTreeMap<String, Arc<OriginalTensor>>,
    used: BTreeSet<String>,
}
impl Roles {
    fn has(&self, name: &str) -> bool {
        self.sources.contains_key(name)
    }
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<TensorView> {
        let source = self
            .sources
            .get(name)
            .cloned()
            .ok_or_else(|| invalid(name, "required original tensor missing"))?;
        let actual = &source.binding.logical_shape;
        if actual != shape {
            return Err(invalid(
                name,
                format!("actual decoded shape {actual:?}, expected {shape:?}"),
            ));
        }
        if source.binding.packed_format.is_none() && !source.binding.storage_dtype.is_float() {
            return Err(invalid(
                name,
                "numeric parameter must retain actual floating-point or canonical packed storage",
            ));
        }
        self.used.insert(name.into());
        Ok(TensorView {
            source,
            steps: vec![],
            shape: shape.to_vec(),
        })
    }
    fn norm(&mut self, name: &str, width: usize, groups: usize) -> Result<TensorView> {
        let actual = self
            .sources
            .get(name)
            .ok_or_else(|| invalid(name, "required effective scale missing"))?
            .binding
            .logical_shape
            .clone();
        let mut v = if actual == [width] {
            self.tensor(name, &[width])?
        } else if width.is_multiple_of(groups) && actual == [groups, width / groups] {
            self.tensor(name, &actual)?
        } else {
            return Err(invalid(
                name,
                "effective scale must be flat width or actual [streams,hidden] with matching elements",
            ));
        };
        if v.shape != [width] {
            v.steps.push(View::Reshape(vec![width]));
            v.shape = vec![width];
        }
        Ok(v)
    }
    fn pair(
        &mut self,
        merged: &str,
        a: &str,
        b: &str,
        axis: usize,
        shape_a: &[usize],
        shape_b: &[usize],
    ) -> Result<(TensorView, TensorView)> {
        if self.has(merged) {
            let mut shape = shape_a.to_vec();
            shape[axis] = shape_a[axis]
                .checked_add(shape_b[axis])
                .ok_or_else(|| invalid(merged, "merged dimension overflow"))?;
            let mut first = self.tensor(merged, &shape)?;
            let mut second = first.clone();
            first.steps.push(View::Slice {
                axis,
                start: 0,
                end: shape_a[axis],
            });
            first.shape = shape_a.to_vec();
            second.steps.push(View::Slice {
                axis,
                start: shape_a[axis],
                end: shape[axis],
            });
            second.shape = shape_b.to_vec();
            Ok((first, second))
        } else {
            Ok((self.tensor(a, shape_a)?, self.tensor(b, shape_b)?))
        }
    }
    fn residual(&mut self, stem: &str, g: &Geometry, write: bool) -> Result<ResidualRoles> {
        let width = checked_mul(g.streams, g.hidden, stem)?;
        let norm = self.norm(&format!("{stem}_norm.weight"), width, g.streams)?;
        let up = self.tensor(&format!("{stem}_up.weight"), &[width, g.lowrank])?;
        let (down, inject) = if write {
            let (a, b) = self.pair(
                &format!("{stem}_down_inject.weight"),
                &format!("{stem}_down.weight"),
                &format!("{stem}_inject.weight"),
                0,
                &[g.lowrank, width],
                &[g.streams, width],
            )?;
            (a, Some(b))
        } else {
            (
                self.tensor(&format!("{stem}_down.weight"), &[g.lowrank, width])?,
                None,
            )
        };
        Ok(ResidualRoles {
            effective_norm: norm,
            down,
            up,
            inject,
        })
    }
}
impl Qwen4ExpDefinition {
    pub fn from_index(index: &GgufIndex<'_>, limits: FactLimits) -> Result<Self> {
        Self::parse_inner(index, limits, false)
    }

    /// Parse a standalone Qwen4Exp MTP sidecar GGUF (containing `token_embd`,
    /// optional `output`, and only the MTP layers `blk.(block_count - nextn)..`).
    pub fn mtp_sidecar_from_index(index: &GgufIndex<'_>, limits: FactLimits) -> Result<Self> {
        Self::parse_inner(index, limits, true)
    }

    fn parse_inner(
        index: &GgufIndex<'_>,
        limits: FactLimits,
        mtp_sidecar_only: bool,
    ) -> Result<Self> {
        if !matches!(
            index.metadata.get("general.architecture"),
            Some(M::String(ARCH))
        ) {
            return Err(invalid(
                "general.architecture",
                "expected the actual saved qwen4exp architecture",
            ));
        }
        if !matches!(
            index.metadata.get("general.type"),
            None | Some(M::String("model"))
        ) {
            return Err(invalid(
                "general.type",
                "adapter/companion-only source is not a base text definition",
            ));
        }
        if index.tensors.len() > limits.max_tensors {
            return Err(invalid(
                "tensor inventory",
                "exceeds configured source construction limit",
            ));
        }
        // A transformed output may retain GROUPED V while the other GDN tensors
        // remain tiled. Until its complete inverse/sign contract is represented,
        // refuse rather than silently permuting that source as an ordinary matrix.
        if let Some(key) = index
            .metadata
            .keys()
            .find(|key| key.starts_with("prism.hadamard."))
        {
            return Err(invalid(
                key,
                "Hadamard-folded sources require their complete signed inverse/weight-name contract, including the GDN output grouped-V exception; this facts slice does not discard or pretend to execute it",
            ));
        }
        let mut f = Facts {
            index,
            consumed: BTreeSet::new(),
            max_array_values: limits.max_array_values,
        };
        let stored = f.positive("block_count")?;
        let next = f.n("nextn_predict_layers", Some(0))?;
        if stored > limits.max_layers || next >= stored {
            return Err(invalid(
                "block_count/nextn_predict_layers",
                "need a nonempty trunk within the configured stored-layer bound",
            ));
        }
        let hidden = f.positive("embedding_length")?;
        let context = f.positive("context_length")?;
        let mut sources = BTreeMap::new();
        for (name, t) in &index.tensors {
            if t.storage.offset.checked_add(t.storage.bytes).is_none()
                || t.storage.dtype == DataType::Undefined
            {
                return Err(invalid(
                    name,
                    "invalid indexed physical extent/type; retain a canonical inspected source",
                ));
            }
            let logical = t.decoded_shape.as_ref().unwrap_or(&t.storage.shape).clone();
            if logical.contains(&0) || logical.iter().any(|&n| i64::try_from(n).is_err()) {
                return Err(invalid(
                    name,
                    "logical tensor dimensions must be positive and fit INT64",
                ));
            }
            sources.insert(
                name.clone(),
                Arc::new(OriginalTensor {
                    binding: TensorBinding {
                        name: name.clone(),
                        storage_dtype: t.storage.dtype,
                        storage_shape: t.storage.shape.clone(),
                        logical_shape: logical,
                        packed_format: t.packed_format.map(str::to_owned),
                    },
                    offset: t.storage.offset,
                    bytes: t.storage.bytes,
                }),
            );
        }
        let embedding_shape = sources
            .get("token_embd.weight")
            .ok_or_else(|| {
                invalid(
                    "token_embd.weight",
                    "base source embedding missing; MTP-only requires its admitted trunk companion",
                )
            })?
            .binding
            .logical_shape
            .clone();
        if embedding_shape.len() != 2 {
            return Err(invalid(
                "token_embd.weight",
                "expected actual [vocabulary,hidden] matrix",
            ));
        }
        let vocab = f.n("vocab_size", Some(embedding_shape[0]))?;
        let streams = f.positive("hyper_connection.count")?;
        let lowrank = f.positive("hyper_connection.low_rank")?;
        if streams <= 1 {
            return Err(invalid(
                "hyper_connection.count",
                "Qwen4Exp source contract needs more than one residual stream",
            ));
        }
        let epsilon = f.real("attention.layer_norm_rms_epsilon", None)?;
        if epsilon <= 0. || (epsilon as f32) <= 0. || epsilon > f32::MAX as f64 {
            return Err(invalid(
                "attention.layer_norm_rms_epsilon",
                "epsilon must be positive finite F32",
            ));
        }
        let qh = f.positive("attention.head_count")?;
        let kh = f.n("attention.head_count_kv", Some(qh))?;
        let kw = f.n("attention.key_length", Some(hidden / qh))?;
        let vw = f.n("attention.value_length", Some(kw))?;
        if kh == 0 || !qh.is_multiple_of(kh) || kw == 0 || vw != kw {
            return Err(invalid(
                "attention geometry",
                "need divisible Q/KV heads and equal positive Q/K/V head widths for this saved profile",
            ));
        }
        let rope_width = f.n("rope.dimension_count", Some(kw))?;
        let rope_base = f.real("rope.freq_base", Some(10000.))?;
        let sections = f
            .ints("rope.dimension_sections")?
            .ok_or_else(|| {
                invalid(
                    "rope.dimension_sections",
                    "required interleaved M-RoPE sections missing",
                )
            })?
            .into_iter()
            .map(|v| {
                usize::try_from(v)
                    .map_err(|_| invalid("rope.dimension_sections", "negative section"))
            })
            .collect::<Result<Vec<_>>>()?;
        let section_sum = sections.iter().try_fold(0usize, |a, &b| {
            a.checked_add(b)
                .ok_or_else(|| invalid("rope.dimension_sections", "sum overflow"))
        })?;
        if !matches!(sections.len(), 3 | 4)
            || rope_width == 0
            || rope_width > kw
            || rope_width % 2 != 0
            || section_sum.checked_mul(2) != Some(rope_width)
            || rope_base <= 0.
        {
            return Err(invalid(
                "rope geometry",
                "need positive partial rotary width and 3/4 sections summing to half that width",
            ));
        }
        if !matches!(f.take("rope.scaling.type"), None | Some(M::String("none"))) {
            return Err(invalid(
                "rope.scaling.type",
                "scaled rotary requires its explicit inverse-frequency contract; this inspected profile is unscaled",
            ));
        }
        if !matches!(f.take("attention.causal"), None | Some(M::Bool(true))) {
            return Err(invalid("attention.causal", "profile is causal"));
        }
        let conv = f.positive("ssm.conv_kernel")?;
        let dk = f.positive("ssm.state_size")?;
        let hk = f.positive("ssm.group_count")?;
        let hv = f.positive("ssm.time_step_rank")?;
        let inner = f.positive("ssm.inner_size")?;
        if !hv.is_multiple_of(hk) || !inner.is_multiple_of(hv) || inner / hv != dk {
            return Err(invalid(
                "ssm geometry",
                "value heads must divide inner width, be a multiple of key heads, and use the saved equal key/value head width",
            ));
        }
        let idxh = f.positive("attention.indexer.head_count")?;
        let idxw = f.positive("attention.indexer.key_length")?;
        let budget = f.positive("attention.indexer.top_k")?;
        let ratios = f.layer_n("attention.compress_ratios", stored, Some(0))?;
        let compression = ratios.iter().copied().find(|&n| n > 0).ok_or_else(|| {
            invalid(
                "attention.compress_ratios",
                "QSA requires a positive saved compression ratio",
            )
        })?;
        if compression <= 1
            || !budget.is_multiple_of(compression)
            || ratios.iter().any(|&n| n != 0 && n != compression)
        {
            return Err(invalid(
                "attention.compress_ratios/indexer.top_k",
                "saved QSA profile needs one ratio>1 dividing its token budget",
            ));
        }
        if rope_width > idxw {
            return Err(invalid(
                "rope.dimension_count",
                "rotary width exceeds indexer head width",
            ));
        }
        let interval = f.n("full_attention_interval", Some(4))?;
        if interval == 0 {
            return Err(invalid("full_attention_interval", "must be positive"));
        }
        let recurrent = match f.take("attention.recurrent_layers") {
            None => (0..stored)
                .map(|i| i < stored - next && (i + 1) % interval != 0)
                .collect::<Vec<_>>(),
            Some(M::Array(a)) if a.len() == stored && a.len() <= limits.max_array_values => a
                .iter()
                .map(|v| match v? {
                    M::Bool(b) => Ok(b),
                    _ => Err(invalid(
                        "attention.recurrent_layers",
                        "expected actual bool array",
                    )),
                })
                .collect::<Result<Vec<_>>>()?,
            Some(M::Array(_)) => {
                return Err(invalid(
                    "attention.recurrent_layers",
                    "bool array must match stored block_count within configured fact-value limit",
                ));
            }
            Some(_) => return Err(invalid("attention.recurrent_layers", "expected bool array")),
        };
        if recurrent.len() != stored
            || recurrent.iter().zip(&ratios).any(|(&r, &c)| r != (c == 0))
            || recurrent[stored - next..].iter().any(|&r| r)
        {
            return Err(invalid(
                "attention.recurrent_layers",
                "mixed layer kinds/compression and extra MTP QSA layers disagree",
            ));
        }
        let experts = f.positive("expert_count")?;
        let selected = f.positive("expert_used_count")?;
        if selected > experts {
            return Err(invalid(
                "expert_used_count",
                "exceeds actual expert bank count",
            ));
        }
        // Routed and shared experts have independently declared saved widths.
        // Official metadata-only shard zero does not declare feed_forward_length.
        let expert_widths = f.layer_n("expert_feed_forward_length", stored, None)?;
        if expert_widths.contains(&0) {
            return Err(invalid(
                "expert_feed_forward_length",
                "need positive per-stored-layer expert geometry",
            ));
        }
        let shared = f.positive("expert_shared_feed_forward_length")?;
        let scale = f.real("expert_weights_scale", Some(1.))?;
        if scale.abs() > f32::MAX as f64 {
            return Err(invalid(
                "expert_weights_scale",
                "routed output scale must fit the saved F32 arithmetic",
            ));
        }
        let ple_layers = f.ints("ple.layers")?.unwrap_or_default();
        let ple_row_width = f.n("embedding_length_per_layer_input", Some(0))?;
        let ple_config = if ple_layers.is_empty() {
            None
        } else {
            let size = f.positive("ple.ngram_size")?;
            let heads = f.positive("ple.heads_per_ngram")?;
            let pk = f.positive("ple.conv_kernel")?;
            let eos = integer(
                f.take("ple.eos_token_id")
                    .ok_or_else(|| invalid("ple.eos_token_id", "missing"))?,
                "ple.eos_token_id",
            )?;
            let image = f
                .take("ple.image_token_id")
                .map(|v| integer(v, "ple.image_token_id"))
                .transpose()?;
            let multipliers = f
                .ints("ple.layer_multipliers")?
                .ok_or_else(|| invalid("ple.layer_multipliers", "missing exact int64 array"))?;
            let offsets = f
                .ints("ple.head_offsets")?
                .ok_or_else(|| invalid("ple.head_offsets", "missing exact uint64/int64 array"))?;
            let sizes = f
                .ints("ple.head_vocab_sizes")?
                .ok_or_else(|| invalid("ple.head_vocab_sizes", "missing exact ranges"))?;
            let heads_total = size
                .checked_sub(1)
                .and_then(|n| n.checked_mul(heads))
                .ok_or_else(|| invalid("ple.ngram_size", "head count overflow"))?;
            if size < 2
                || !usize::try_from(eos).is_ok_and(|id| id < vocab)
                || image.is_some_and(|n| !usize::try_from(n).is_ok_and(|id| id < vocab))
                || multipliers.len() != size
                || offsets.len() != heads_total
                || sizes.len() != heads_total
                || ple_layers.len() != 1
            {
                return Err(invalid(
                    "ple constants",
                    "need one saved PLE layer, nonnegative IDs and complete exact integer hash arrays",
                ));
            }
            Some((size, heads, pk, eos, image, multipliers, offsets, sizes))
        };
        let g = Geometry {
            stored_layers: stored,
            trunk_layers: stored - next,
            hidden,
            vocab,
            context,
            streams,
            lowrank,
            epsilon: epsilon as f32,
            rope_base,
            rope_width,
            rope_sections: sections,
            query_heads: qh,
            kv_heads: kh,
            key_width: kw,
            value_width: vw,
            linear_key_heads: hk,
            linear_value_heads: hv,
            linear_key_width: dk,
            linear_value_width: inner / hv,
            convolution_kernel: conv,
            index_heads: idxh,
            index_width: idxw,
            index_budget: budget,
            compression,
        };
        let width = checked_mul(streams, hidden, "hyper width")?;
        let mut r = Roles {
            sources,
            used: BTreeSet::new(),
        };
        let embedding = r.tensor("token_embd.weight", &[vocab, hidden])?;
        let output = if r.has("output.weight") {
            r.tensor("output.weight", &[vocab, hidden])?
        } else {
            embedding.clone()
        };
        if mtp_sidecar_only && next == 0 {
            return Err(invalid(
                "nextn_predict_layers",
                "standalone MTP sidecar must declare nextn_predict_layers >= 1",
            ));
        }
        let head = if mtp_sidecar_only {
            None
        } else {
            Some(r.residual("output_hc", &g, false)?)
        };
        let mut layers = Vec::new();
        let mut states = Vec::new();
        let mut mtp = Vec::new();
        let layer_start = if mtp_sidecar_only { stored - next } else { 0 };
        for i in layer_start..stored {
            let stem = format!("blk.{i}");
            let qk = checked_mul(hk, dk, "linear key")?;
            let v = inner;
            let channels = qk
                .checked_mul(2)
                .and_then(|n| n.checked_add(v))
                .ok_or_else(|| invalid("linear channels", "overflow"))?;
            let mixer = if recurrent[i] {
                let (qkv, z) = r.pair(
                    &format!("{stem}.attn_qkv_gate.weight"),
                    &format!("{stem}.attn_qkv.weight"),
                    &format!("{stem}.attn_gate.weight"),
                    0,
                    &[channels, hidden],
                    &[v, hidden],
                )?;
                let (beta, alpha) = r.pair(
                    &format!("{stem}.ssm_beta_alpha.weight"),
                    &format!("{stem}.ssm_beta.weight"),
                    &format!("{stem}.ssm_alpha.weight"),
                    0,
                    &[hv, hidden],
                    &[hv, hidden],
                )?;
                states.push(StateGeometry::GatedDelta {
                    layer: i,
                    value_heads: hv,
                    key_width: dk,
                    value_width: inner / hv,
                    conv_channels: channels,
                    conv_history: conv - 1,
                });
                MixerRoles::GatedDelta {
                    output_gate: crate::nn::GatedDeltaOutputGate::Sigmoid,
                    qkv,
                    z,
                    beta,
                    alpha,
                    negative_exp_a: r.tensor(&format!("{stem}.ssm_a"), &[hv])?,
                    dt_bias: r.tensor(&format!("{stem}.ssm_dt.bias"), &[hv])?,
                    conv: r.tensor(&format!("{stem}.ssm_conv1d.weight"), &[channels, conv])?,
                    direct_norm: r.tensor(&format!("{stem}.ssm_norm.weight"), &[inner / hv])?,
                    out: r.tensor(&format!("{stem}.ssm_out.weight"), &[hidden, v])?,
                    stored_v: ValueHeadOrder::TiledRepeatKey,
                    stored_out_v: ValueHeadOrder::TiledRepeatKey,
                }
            } else {
                let q = checked_mul(qh, kw, "Q projection")?;
                let k = checked_mul(kh, kw, "K projection")?;
                let v = checked_mul(kh, vw, "V projection")?;
                let qgate = r.tensor(
                    &format!("{stem}.attn_q.weight"),
                    &[checked_mul(q, 2, "Q/gate")?, hidden],
                )?;
                let mut query = qgate.clone();
                query.steps.push(View::InterleavedHeadHalf {
                    heads: qh,
                    width: kw,
                    half: 0,
                });
                query.shape = vec![q, hidden];
                let mut gate = qgate;
                gate.steps.push(View::InterleavedHeadHalf {
                    heads: qh,
                    width: kw,
                    half: 1,
                });
                gate.shape = vec![q, hidden];
                states.push(StateGeometry::Qsa {
                    layer: i,
                    kv_heads: kh,
                    key_width: kw,
                    value_width: vw,
                    index_heads: idxh,
                    index_width: idxw,
                    compression,
                    rope_width,
                });
                MixerRoles::Qsa {
                    query,
                    gate,
                    key: r.tensor(&format!("{stem}.attn_k.weight"), &[k, hidden])?,
                    value: r.tensor(&format!("{stem}.attn_v.weight"), &[v, hidden])?,
                    out: r.tensor(&format!("{stem}.attn_output.weight"), &[hidden, q])?,
                    effective_q_norm: r.tensor(&format!("{stem}.attn_q_norm.weight"), &[kw])?,
                    effective_k_norm: r.tensor(&format!("{stem}.attn_k_norm.weight"), &[kw])?,
                    index_q: r.tensor(
                        &format!("{stem}.indexer.q_proj.weight"),
                        &[checked_mul(idxh, idxw, "index Q")?, hidden],
                    )?,
                    index_k: r.tensor(&format!("{stem}.indexer.k_proj.weight"), &[idxw, hidden])?,
                    effective_index_q_norm: r
                        .tensor(&format!("{stem}.indexer.q_norm.weight"), &[idxw])?,
                    effective_index_k_norm: r
                        .tensor(&format!("{stem}.indexer.k_norm.weight"), &[idxw])?,
                }
            };
            let ei = expert_widths[i];
            let (gate, up) = r.pair(
                &format!("{stem}.ffn_gate_up_exps.weight"),
                &format!("{stem}.ffn_gate_exps.weight"),
                &format!("{stem}.ffn_up_exps.weight"),
                1,
                &[experts, ei, hidden],
                &[experts, ei, hidden],
            )?;
            let mut shared_gate_scalar =
                r.tensor(&format!("{stem}.ffn_gate_inp_shexp.weight"), &[hidden])?;
            shared_gate_scalar
                .steps
                .push(View::Reshape(vec![1, hidden]));
            shared_gate_scalar.shape = vec![1, hidden];
            let moe = MoeRoles {
                router: r.tensor(&format!("{stem}.ffn_gate_inp.weight"), &[experts, hidden])?,
                gate,
                up,
                down: r.tensor(
                    &format!("{stem}.ffn_down_exps.weight"),
                    &[experts, hidden, ei],
                )?,
                shared_gate: r
                    .tensor(&format!("{stem}.ffn_gate_shexp.weight"), &[shared, hidden])?,
                shared_up: r.tensor(&format!("{stem}.ffn_up_shexp.weight"), &[shared, hidden])?,
                shared_down: r
                    .tensor(&format!("{stem}.ffn_down_shexp.weight"), &[hidden, shared])?,
                shared_scalar_gate: shared_gate_scalar,
                experts,
                selected,
                intermediate: ei,
                shared_intermediate: shared,
                normalize_selected: true,
                routed_output_scale: scale as f32,
            };
            let ple = if ple_layers.contains(&(i as i64)) {
                let (size, heads, pk, eos, image, multipliers, offsets, sizes) = ple_config
                    .as_ref()
                    .ok_or_else(|| invalid("ple.layers", "missing constants"))?;
                if !recurrent[i] {
                    return Err(invalid(
                        "ple.layers",
                        "pinned GGUF PLE storage participant must be a linear layer",
                    ));
                }
                let name = "per_layer_token_embd.weight";
                let shape = r
                    .sources
                    .get(name)
                    .ok_or_else(|| invalid(name, "original n-gram table missing"))?
                    .binding
                    .logical_shape
                    .clone();
                if shape.len() != 2 || (ple_row_width != 0 && ple_row_width != shape[1]) {
                    return Err(invalid(
                        name,
                        "expected original [rows,head_features] table matching embedding_length_per_layer_input when declared",
                    ));
                }
                for (&offset, &len) in offsets.iter().zip(sizes) {
                    if offset < 0
                        || len <= 0
                        || offset
                            .checked_add(len)
                            .is_none_or(|end| end > shape[0] as i64)
                    {
                        return Err(invalid(
                            "ple.head_offsets/head_vocab_sizes",
                            "invalid exact table row range",
                        ));
                    }
                }
                let lexical = checked_mul(
                    checked_mul(size - 1, *heads, "PLE head count")?,
                    shape[1],
                    "PLE embedding",
                )?;
                if lexical != hidden {
                    return Err(invalid(
                        name,
                        "saved Qwen4Exp PLE concatenated table feature width must equal hidden width",
                    ));
                }
                let history = checked_mul(pk - 1, *size, "PLE effective history")?;
                states.push(StateGeometry::Ple {
                    layer: i,
                    token_history: size - 1,
                    conv_channels: width,
                    conv_history: history,
                });
                let scale = if r.has("per_layer_token_embd.scale") {
                    let v = r.tensor("per_layer_token_embd.scale", &[1])?;
                    if v.source.binding.storage_dtype != DataType::Float32 {
                        return Err(invalid(
                            "per_layer_token_embd.scale",
                            "must retain original F32 scale",
                        ));
                    }
                    Some(v)
                } else {
                    None
                };
                Some(PleRoles {
                    table: r.tensor(name, &shape)?,
                    table_scale: scale,
                    key: r.tensor(&format!("{stem}.ple_key.weight"), &[width, hidden])?,
                    value: r.tensor(&format!("{stem}.ple_value.weight"), &[hidden, hidden])?,
                    effective_norm_key: r.norm(
                        &format!("{stem}.ple_norm_key.weight"),
                        width,
                        streams,
                    )?,
                    effective_norm_query: r.norm(
                        &format!("{stem}.ple_norm_query.weight"),
                        width,
                        streams,
                    )?,
                    effective_norm_conv: r.norm(
                        &format!("{stem}.ple_norm_conv.weight"),
                        width,
                        streams,
                    )?,
                    conv: r.tensor(&format!("{stem}.ple_conv1d.weight"), &[width, *pk])?,
                    size: *size,
                    heads_per_order: *heads,
                    eos: *eos,
                    image_token: *image,
                    embedding_only_token: image.filter(|&id| id != 0).unwrap_or(*eos),
                    multipliers: multipliers.clone(),
                    head_offsets: offsets.clone(),
                    head_vocab_sizes: sizes.clone(),
                })
            } else {
                None
            };
            layers.push(LayerDefinition {
                attention_residual: r.residual(&format!("{stem}.hc_attn"), &g, true)?,
                mixer,
                ffn_residual: r.residual(&format!("{stem}.hc_ffn"), &g, true)?,
                moe,
                ple,
                mtp: i >= stored - next,
            });
            if i >= stored - next {
                mtp.push(MtpRoles {
                    layer: i,
                    embedding_hidden: r.tensor(
                        &format!("{stem}.nextn.eh_proj.weight"),
                        &[hidden, checked_mul(2, hidden, "MTP embedding/hidden")?],
                    )?,
                    effective_embedding_norm: r
                        .tensor(&format!("{stem}.nextn.enorm.weight"), &[hidden])?,
                    effective_stream_norm: r.norm(
                        &format!("{stem}.nextn.hnorm.weight"),
                        width,
                        streams,
                    )?,
                    head: r.residual(&format!("{stem}.nextn.hc_head"), &g, false)?,
                });
            }
        }
        if ple_layers
            .iter()
            .any(|&i| !usize::try_from(i).is_ok_and(|layer| layer < stored - next))
        {
            return Err(invalid("ple.layers", "must refer to an actual trunk layer"));
        }
        f.closure()?;
        if let Some(name) = r.sources.keys().find(|name| !r.used.contains(*name)) {
            return Err(invalid(
                name,
                "source tensor has no consumed semantic role; do not silently drop companions/extra scales or heads",
            ));
        }
        let head = match head {
            Some(h) => h,
            None => mtp
                .first()
                .ok_or_else(|| invalid("nextn", "standalone MTP sidecar had no MTP layers"))?
                .head
                .clone(),
        };
        Ok(Self {
            geometry: g,
            embedding,
            output,
            head,
            layers,
            mtp,
            states,
            sources: r.sources,
        })
    }
}
