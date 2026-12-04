// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! Shared typed dense causal topology, independent of input container/name scheme.
//! Current structural contract is causal RMS/full declared-pairing RoPE with explicit gated activation and embedding gain.
use crate::{MobiusError, Result, graph_builder::GraphBuilder};
use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Shape, WeightRef};
use std::collections::{BTreeMap, BTreeSet};

fn invalid(field: &str, detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("dense model role {field:?}: {detail}"))
}
fn require(field: &str, condition: bool, detail: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid(field, detail))
    }
}
/// Original keyed initializer geometry. Storage and decoded logical dimensions
/// remain distinct; actual source offsets/authority belong to the input frontend
/// and canonical loader, not the shared topology builder.
#[derive(Clone, Debug)]
pub struct TensorBinding {
    pub name: String,
    pub storage_dtype: DataType,
    pub storage_shape: Vec<usize>,
    pub logical_shape: Vec<usize>,
    pub packed_format: Option<String>,
}
#[derive(Clone, Debug)]
pub struct LinearWeights {
    pub weight: String,
    pub bias: Option<String>,
}
#[derive(Clone, Debug)]
pub struct DenseWeights {
    pub embedding: String,
    pub output_norm: String,
    pub output: LinearWeights,
    pub rotary_factors: Option<String>,
}
/// Explicit per-head preprocessing of query/key projections, before RoPE.
/// Scales refer to original source tensors, never transformed or inferred names.
#[derive(Clone, Debug)]
pub enum QueryKeyNorm {
    None,
    PerHeadRms {
        query: String,
        key: String,
        epsilon: f32,
    },
}
#[derive(Clone, Debug)]
pub struct DenseLayerWeights {
    pub query_key_norm: QueryKeyNorm,
    pub attention_norm: String,
    pub query: LinearWeights,
    pub key: LinearWeights,
    pub value: LinearWeights,
    pub attention_output: LinearWeights,
    pub feed_forward_norm: String,
    pub gate: LinearWeights,
    pub up: LinearWeights,
    pub down: LinearWeights,
}
/// Mathematical pairing of features inside each rotary head. Input frontends
/// choose this from their actual source contract; model builders/kernels do not
/// infer it from architecture names or tensor-name spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotaryLayout {
    AdjacentPairs,
    SplitHalves,
}
impl RotaryLayout {
    fn interleaved(self) -> i64 {
        match self {
            Self::AdjacentPairs => 1,
            Self::SplitHalves => 0,
        }
    }
}
/// Activation on the gate branch, before multiplication by the up projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatedActivation {
    Silu,
    GeluTanh,
}
/// Input to the validated constructor, not an executable capability.
#[derive(Clone, Debug)]
pub struct DenseLayerDefinition {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub rotary_width: Option<usize>,
    pub declared_key_width: Option<usize>,
    pub declared_value_width: Option<usize>,
    pub declared_feed_forward: Option<usize>,
    pub weights: DenseLayerWeights,
}
#[derive(Clone, Debug)]
pub struct DenseDefinition {
    pub embedding_gain: f32,
    pub gated_activation: GatedActivation,
    pub hidden: usize,
    pub max_sequence_length: usize,
    pub declared_input_vocab: Option<usize>,
    pub epsilon: f32,
    pub rotary_base: f64,
    pub rotary_scale: f32,
    pub rotary_layout: RotaryLayout,
    pub attention_scale: Option<f32>,
    pub cache_dtype: DataType,
    pub weights: DenseWeights,
    pub layers: Vec<DenseLayerDefinition>,
    pub tensors: BTreeMap<String, TensorBinding>,
}
#[derive(Clone, Debug)]
struct DenseLayer {
    query_heads: usize,
    kv_heads: usize,
    head_width: usize,
    feed_forward: usize,
    weights: DenseLayerWeights,
}
/// Only resolve() constructs this private validated structural capability.
#[derive(Clone, Debug)]
pub struct ResolvedDenseModel {
    embedding_gain: f32,
    gated_activation: GatedActivation,
    hidden: usize,
    max_sequence_length: usize,
    input_vocab: usize,
    output_vocab: usize,
    layers: Vec<DenseLayer>,
    epsilon: f32,
    rotary_base: f64,
    rotary_scale: f32,
    rotary_layout: RotaryLayout,
    attention_scale: Option<f32>,
    cache_dtype: DataType,
    weights: DenseWeights,
    tensors: BTreeMap<String, TensorBinding>,
}
fn shape<'a>(tensors: &'a BTreeMap<String, TensorBinding>, key: &str) -> Result<&'a [usize]> {
    tensors
        .get(key)
        .map(|t| t.logical_shape.as_slice())
        .ok_or_else(|| invalid(key, "required semantic tensor role has no source binding"))
}
fn linear_shape(
    tensors: &BTreeMap<String, TensorBinding>,
    linear: &LinearWeights,
    used: &mut BTreeSet<String>,
) -> Result<(usize, usize)> {
    let dims = shape(tensors, &linear.weight)?;
    require(
        &linear.weight,
        dims.len() == 2,
        "projection must be a rank-two matrix",
    )?;
    used.insert(linear.weight.clone());
    if let Some(bias) = &linear.bias {
        require(
            bias,
            shape(tensors, bias)? == [dims[0]],
            "bias must have one value for each projection output feature",
        )?;
        used.insert(bias.clone());
    }
    Ok((dims[0], dims[1]))
}
/// The one geometry validator shared by all input frontends. Wire field typing,
/// semantic-field closure and container source ranges are frontend obligations.
pub fn resolve(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
) -> Result<ResolvedDenseModel> {
    require(
        "layers",
        !def.layers.is_empty() && def.layers.len() <= max_layers,
        "layer count must be positive and within the configured construction bound",
    )?;
    require(
        "tensor inventory",
        def.tensors.len() <= max_tensors,
        "tensor inventory exceeds configured construction bound",
    )?;
    require(
        "hidden/context",
        def.hidden > 0 && def.max_sequence_length > 0,
        "hidden width and context length must be positive",
    )?;
    require(
        "embedding gain",
        def.embedding_gain.is_finite() && def.embedding_gain > 0.,
        "lookup gain must be finite and positive; it never changes the raw tied output weights",
    )?;
    require(
        "norm/rotary",
        def.epsilon.is_finite()
            && def.epsilon > 0.
            && def.rotary_base.is_finite()
            && def.rotary_base > 0.
            && def.rotary_scale.is_finite()
            && def.rotary_scale > 0.,
        "norm and rotary parameters must be finite positive values representable by their compute types",
    )?;
    require(
        "attention scale",
        def.attention_scale.is_none_or(f32::is_finite),
        "attention scale must be finite",
    )?;
    require(
        "cache dtype",
        matches!(
            def.cache_dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ),
        "cache must be float32/float16/bfloat16",
    )?;
    for (name, t) in &def.tensors {
        require(
            name,
            *name == t.name,
            "map key must identify its exact initializer binding",
        )?;
        require(
            name,
            t.logical_shape
                .iter()
                .all(|&n| n > 0 && i64::try_from(n).is_ok()),
            "logical weight dimensions must be positive and fit graph dimension representation",
        )?;
        require(
            name,
            t.storage_shape
                .iter()
                .all(|&n| n > 0 && i64::try_from(n).is_ok()),
            "physical weight dimensions must be positive and fit graph dimension representation",
        )?;
        require(
            name,
            t.logical_shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .is_some()
                && t.storage_shape
                    .iter()
                    .try_fold(1usize, |n, &d| n.checked_mul(d))
                    .is_some(),
            "logical or physical weight element count overflows the host representation",
        )?;
        require(
            name,
            t.packed_format.is_some() || t.logical_shape == t.storage_shape,
            "unpacked logical and physical weight geometry must agree",
        )?;
    }
    let mut used = BTreeSet::new();
    let embedding = shape(&def.tensors, &def.weights.embedding)?;
    require(
        &def.weights.embedding,
        embedding.len() == 2 && embedding[1] == def.hidden,
        "embedding dimensions disagree with hidden width",
    )?;
    let input_vocab = embedding[0];
    used.insert(def.weights.embedding.clone());
    require(
        "input vocabulary",
        def.declared_input_vocab.is_none_or(|v| v == input_vocab),
        "declared vocabulary differs from actual embedding rows",
    )?;
    require(
        &def.weights.output_norm,
        shape(&def.tensors, &def.weights.output_norm)? == [def.hidden],
        "output normalization must have one scale per hidden feature",
    )?;
    used.insert(def.weights.output_norm.clone());
    let (output_vocab, output_width) = linear_shape(&def.tensors, &def.weights.output, &mut used)?;
    require(
        "output projection",
        output_width == def.hidden && output_vocab <= input_vocab,
        "output must project hidden width to actual admitted input IDs",
    )?;
    let mut layers = Vec::with_capacity(def.layers.len());
    for layer in def.layers {
        let w = &layer.weights;
        let qh = layer.query_heads;
        let kh = layer.kv_heads;
        require(
            "attention heads",
            qh > 0 && kh > 0 && qh % kh == 0,
            "query/KV heads must be positive and integrally grouped",
        )?;
        let (q, qi) = linear_shape(&def.tensors, &w.query, &mut used)?;
        let (k, ki) = linear_shape(&def.tensors, &w.key, &mut used)?;
        let (v, vi) = linear_shape(&def.tensors, &w.value, &mut used)?;
        require(
            "query/key/value",
            qi == def.hidden
                && ki == def.hidden
                && vi == def.hidden
                && q % qh == 0
                && k % kh == 0
                && v % kh == 0,
            "projection inputs or output/head grouping disagree",
        )?;
        let width = q / qh;
        require(
            "head width",
            width > 0 && width % 2 == 0 && k / kh == width && v / kh == width,
            "complete Q/K/V head widths must match and be positive/even",
        )?;
        if let QueryKeyNorm::PerHeadRms {
            query,
            key,
            epsilon,
        } = &w.query_key_norm
        {
            require(
                "query/key norm epsilon",
                epsilon.is_finite() && *epsilon > 0.,
                "per-head RMS epsilon must be finite and positive",
            )?;
            for role in [query, key] {
                require(
                    role,
                    shape(&def.tensors, role)? == [width],
                    "per-head query/key RMS scale must have exactly one value per head feature",
                )?;
                used.insert(role.clone());
            }
        }
        require(
            "rotary width",
            layer.rotary_width.is_none_or(|n| n == width),
            "partial rotary topology needs its actual structural implementation",
        )?;
        require(
            "declared head width",
            layer.declared_key_width.is_none_or(|n| n == width)
                && layer.declared_value_width.is_none_or(|n| n == width),
            "declared head geometry differs from source projections",
        )?;
        let (o, oi) = linear_shape(&def.tensors, &w.attention_output, &mut used)?;
        require(
            "attention output",
            o == def.hidden && oi == q,
            "attention projection does not match concatenated query heads/residual width",
        )?;
        for key in [&w.attention_norm, &w.feed_forward_norm] {
            require(
                key,
                shape(&def.tensors, key)? == [def.hidden],
                "normalization must have one scale per hidden feature",
            )?;
            used.insert(key.clone());
        }
        let (ff, fi) = linear_shape(&def.tensors, &w.gate, &mut used)?;
        let (up, ui) = linear_shape(&def.tensors, &w.up, &mut used)?;
        let (down, di) = linear_shape(&def.tensors, &w.down, &mut used)?;
        require(
            "feed forward",
            fi == def.hidden && up == ff && ui == def.hidden && down == def.hidden && di == ff,
            "SwiGLU projection dimensions disagree",
        )?;
        require(
            "declared feed forward",
            layer.declared_feed_forward.is_none_or(|n| n == ff),
            "declared feed-forward width differs from source projections",
        )?;
        if let Some(factors) = &def.weights.rotary_factors {
            require(
                factors,
                shape(&def.tensors, factors)? == [width / 2],
                "rotary factors must have one value per consuming pair",
            )?;
            used.insert(factors.clone());
        }
        layers.push(DenseLayer {
            query_heads: qh,
            kv_heads: kh,
            head_width: width,
            feed_forward: ff,
            weights: layer.weights,
        });
    }
    for key in def.tensors.keys() {
        require(
            key,
            used.contains(key),
            "initializer has no semantic role in the selected dense topology",
        )?;
    }
    Ok(ResolvedDenseModel {
        embedding_gain: def.embedding_gain,
        gated_activation: def.gated_activation,
        hidden: def.hidden,
        max_sequence_length: def.max_sequence_length,
        input_vocab,
        output_vocab,
        layers,
        epsilon: def.epsilon,
        rotary_base: def.rotary_base,
        rotary_scale: def.rotary_scale,
        rotary_layout: def.rotary_layout,
        attention_scale: def.attention_scale,
        cache_dtype: def.cache_dtype,
        weights: def.weights,
        tensors: def.tensors,
    })
}

/// Complete graph plus keyed initializer inventory. The caller binds these
/// descriptors to its original admitted sources through the canonical loader.
pub struct BuiltModel {
    pub graph: Graph,
    pub source_bindings: Vec<TensorBinding>,
    pub cache_bindings: Vec<(String, String)>,
    pub input_vocab: usize,
    pub output_vocab: usize,
    pub max_sequence_length: usize,
}
impl BuiltModel {
    /// Actual graph ports are authoritative; no ONNX serialization is involved.
    pub fn graph_info(&self) -> Result<crate::ModelGraphInfo> {
        crate::io::model_graph_info(&self.graph)
    }
    pub fn decoder_abi(&self) -> onnx_genai_metadata::DecoderAbi {
        use onnx_genai_metadata::{
            DecoderAbi, KvCacheLayout, KvNamedLayout, SequenceInputKind, StateAliasing,
        };
        DecoderAbi {
            sequence_source: Some(SequenceInputKind::TokenIds),
            token_input: Some("input_ids".into()),
            position_ids_input: Some("position_ids".into()),
            logits_output: Some("logits".into()),
            hidden_output: Some("last_hidden_state".into()),
            kv_layout: Some(KvCacheLayout::Named(KvNamedLayout::HeadMajorBnsh)),
            kv_inputs: Some(
                self.cache_bindings
                    .iter()
                    .map(|(input, _)| input.clone())
                    .collect(),
            ),
            kv_outputs: Some(
                self.cache_bindings
                    .iter()
                    .map(|(_, output)| output.clone())
                    .collect(),
            ),
            aliasing: Some(StateAliasing::Forbidden),
            ..DecoderAbi::default()
        }
    }
    /// Tokenizer artifacts, actual resolved special tokens and source labels are
    /// supplied separately by the Engine's prepared tokenizer/source product.
    pub fn metadata_facts(&self) -> serde_json::Map<String, serde_json::Value> {
        serde_json::Map::from_iter([
            ("schema_version".into(), serde_json::json!("v1.23")),
            (
                "model".into(),
                serde_json::json!({"max_sequence_length":self.max_sequence_length,"vocab_size":self.output_vocab}),
            ),
        ])
    }
}

fn wref(config: &ResolvedDenseModel, name: &str) -> String {
    let t = &config.tensors[name];
    if t.storage_dtype == DataType::Float32 && t.packed_format.is_none() {
        name.into()
    } else {
        format!("decoded.{name}")
    }
}
fn norm(
    b: &mut GraphBuilder,
    c: &ResolvedDenseModel,
    input: &str,
    stem: &str,
    out: &str,
    shape: Shape,
) -> Result<()> {
    b.op(
        "RMSNormalization",
        &[input, &wref(c, stem)],
        &[(out, DataType::Float32, shape)],
        vec![
            ("axis", Attribute::Int(-1)),
            ("epsilon", Attribute::Float(c.epsilon)),
        ],
    )
}
fn linear(
    b: &mut GraphBuilder,
    c: &ResolvedDenseModel,
    input: &str,
    binding: &LinearWeights,
    out: &str,
    mut shape: Shape,
) -> Result<()> {
    let name = &binding.weight;
    let weight = &c.tensors[name];
    let rows = weight.logical_shape[0];
    let cols = weight.logical_shape[1];
    let transpose = format!("transpose.{out}");
    b.unary(
        "Transpose",
        &wref(c, name),
        &transpose,
        DataType::Float32,
        vec![cols.into(), rows.into()],
        vec![("perm", Attribute::Ints(vec![1, 0]))],
    )?;
    *shape
        .last_mut()
        .ok_or_else(|| invalid(name, "linear input must have a feature axis"))? = rows.into();
    let has_bias = binding.bias.is_some();
    let matmul_out = if has_bias {
        format!("{out}.unbiased")
    } else {
        out.into()
    };
    b.op(
        "MatMul",
        &[input, &transpose],
        &[(&matmul_out, DataType::Float32, shape.clone())],
        vec![],
    )?;
    if let Some(bias) = &binding.bias {
        b.binary("Add", &matmul_out, &wref(c, bias), out, shape)?;
    }
    Ok(())
}
/// Build shared causal dense topology from a validated semantic role product.
/// Initializer keys are frontend-defined; only the canonical loader resolves
/// their original admitted sources. Unresolved weights are never executable.
pub fn build(
    config: &ResolvedDenseModel,
    max_nodes: usize,
    max_inline_bytes: usize,
) -> Result<BuiltModel> {
    require(
        "max_nodes",
        max_nodes > 0,
        "graph node limit must be positive",
    )?;
    // One coarse numeric-scratch preflight before any rotary buffer is built.
    let inline_bytes = config.layers.iter().try_fold(
        if config.embedding_gain == 1. {
            12usize
        } else {
            16usize
        },
        |total, layer| {
            (layer.head_width / 2)
                .checked_mul(4)
                .and_then(|bytes| {
                    let shapes = if matches!(
                        layer.weights.query_key_norm,
                        QueryKeyNorm::PerHeadRms { .. }
                    ) {
                        112
                    } else {
                        0
                    };
                    bytes
                        .checked_add(shapes)
                        .and_then(|bytes| total.checked_add(bytes))
                })
                .ok_or_else(|| invalid("rotary constants", "numeric scratch size overflows"))
        },
    )?;
    require(
        "rotary constants",
        inline_bytes <= max_inline_bytes,
        "inline numeric constants exceed configured graph-construction byte limit",
    )?;
    let mut b = GraphBuilder::new(max_nodes, max_inline_bytes);
    let batch = Dim::Symbolic(b.graph.intern_symbol("batch"));
    let tokens = Dim::Symbolic(b.graph.intern_symbol("tokens"));
    let past = Dim::Symbolic(b.graph.intern_symbol("past_tokens"));
    let total = Dim::Symbolic(b.graph.intern_symbol("total_tokens"));
    let hidden = vec![batch, tokens, config.hidden.into()];
    b.input("input_ids", DataType::Int64, vec![batch, tokens])?;
    b.input("position_ids", DataType::Int64, vec![batch, tokens])?;
    b.constant(
        "axes.last",
        DataType::Int64,
        vec![1],
        (-1i64).to_le_bytes().to_vec(),
    )?;
    b.constant(
        "rotary.scale",
        DataType::Float32,
        vec![],
        config.rotary_scale.to_le_bytes().to_vec(),
    )?;
    b.unary(
        "Cast",
        "position_ids",
        "positions.float",
        DataType::Float32,
        vec![batch, tokens],
        vec![("to", Attribute::Int(1))],
    )?;
    b.binary(
        "Div",
        "positions.float",
        "rotary.scale",
        "positions.scaled",
        vec![batch, tokens],
    )?;
    b.op(
        "Unsqueeze",
        &["positions.scaled", "axes.last"],
        &[(
            "positions.column",
            DataType::Float32,
            vec![batch, tokens, 1.into()],
        )],
        vec![],
    )?;
    for t in config.tensors.values() {
        let value = b.declare(
            &t.name,
            t.storage_dtype,
            t.storage_shape.iter().copied().map(Into::into).collect(),
        )?;
        b.graph.set_initializer(
            value,
            WeightRef::Unresolved {
                dtype: t.storage_dtype,
                dims: t.storage_shape.clone(),
            },
        );
        if let Some(format) = &t.packed_format {
            let logical = t
                .logical_shape
                .iter()
                .map(|&v| {
                    i64::try_from(v)
                        .map_err(|_| invalid(&t.name, "logical dimension exceeds ONNX int64"))
                })
                .collect::<Result<Vec<_>>>()?;
            b.unary(
                "DequantizePacked",
                &t.name,
                &format!("decoded.{}", t.name),
                DataType::Float32,
                t.logical_shape.iter().copied().map(Into::into).collect(),
                vec![
                    ("format", Attribute::String(format.as_bytes().to_vec())),
                    ("shape", Attribute::Ints(logical)),
                    ("output_dtype", Attribute::Int(1)),
                ],
            )?;
        } else if t.storage_dtype != DataType::Float32 {
            b.unary(
                "Cast",
                &t.name,
                &format!("decoded.{}", t.name),
                DataType::Float32,
                t.logical_shape.iter().copied().map(Into::into).collect(),
                vec![("to", Attribute::Int(1))],
            )?;
        }
    }
    b.op(
        "Gather",
        &[&wref(config, &config.weights.embedding), "input_ids"],
        &[(
            if config.embedding_gain == 1. {
                "layer.0.input"
            } else {
                "embedding.lookup"
            },
            DataType::Float32,
            hidden.clone(),
        )],
        vec![("axis", Attribute::Int(0))],
    )?;
    if config.embedding_gain != 1. {
        b.constant(
            "embedding.gain",
            DataType::Float32,
            vec![],
            config.embedding_gain.to_le_bytes().to_vec(),
        )?;
        b.binary(
            "Mul",
            "embedding.lookup",
            "embedding.gain",
            "layer.0.input",
            hidden.clone(),
        )?;
    }
    let mut cache_bindings = Vec::new();
    for (i, l) in config.layers.iter().enumerate() {
        let layer = format!("layer.{i}");
        let name = |suffix: &str| format!("{layer}.{suffix}");
        for kind in ["key", "value"] {
            let input = format!("past_key_values.{i}.{kind}");
            let output = format!("present.{i}.{kind}");
            b.input(
                &input,
                config.cache_dtype,
                vec![batch, l.kv_heads.into(), past, l.head_width.into()],
            )?;
            cache_bindings.push((input, output));
        }
        let mut frequencies = Vec::new();
        frequencies
            .try_reserve_exact(
                (l.head_width / 2)
                    .checked_mul(4)
                    .ok_or_else(|| invalid("rotary constants", "frequency byte count overflows"))?,
            )
            .map_err(|error| {
                invalid(
                    "rotary constants",
                    format!("allocate bounded numeric scratch: {error}"),
                )
            })?;
        frequencies.extend((0..l.head_width / 2).flat_map(|f| {
            (config
                .rotary_base
                .powf(-2. * f as f64 / l.head_width as f64) as f32)
                .to_le_bytes()
        }));
        b.constant(
            &name("inverse_frequencies"),
            DataType::Float32,
            vec![l.head_width / 2],
            frequencies,
        )?;
        let freq = if let Some(factors) = &config.weights.rotary_factors {
            b.binary(
                "Div",
                &name("inverse_frequencies"),
                &wref(config, factors),
                &name("factored_frequencies"),
                vec![(l.head_width / 2).into()],
            )?;
            name("factored_frequencies")
        } else {
            name("inverse_frequencies")
        };
        let angles = vec![batch, tokens, (l.head_width / 2).into()];
        b.binary(
            "Mul",
            "positions.column",
            &freq,
            &name("angles"),
            angles.clone(),
        )?;
        for (op, out) in [("Cos", "cos"), ("Sin", "sin")] {
            b.unary(
                op,
                &name("angles"),
                &name(out),
                DataType::Float32,
                angles.clone(),
                vec![],
            )?;
        }
        norm(
            &mut b,
            config,
            &name("input"),
            &l.weights.attention_norm,
            &name("normalized"),
            hidden.clone(),
        )?;
        for (kind, binding) in [
            ("q", &l.weights.query),
            ("k", &l.weights.key),
            ("v", &l.weights.value),
        ] {
            linear(
                &mut b,
                config,
                &name("normalized"),
                binding,
                &name(kind),
                hidden.clone(),
            )?;
        }
        for (kind, heads) in [("q", l.query_heads), ("k", l.kv_heads)] {
            let rotary_input = if let QueryKeyNorm::PerHeadRms {
                query,
                key,
                epsilon,
            } = &l.weights.query_key_norm
            {
                let scale = if kind == "q" { query } else { key };
                let heads_shape = name(&format!("{kind}.heads_shape"));
                b.constant(
                    &heads_shape,
                    DataType::Int64,
                    vec![4],
                    [0i64, 0, heads as i64, l.head_width as i64]
                        .into_iter()
                        .flat_map(i64::to_le_bytes)
                        .collect(),
                )?;
                let shaped = name(&format!("{kind}.heads"));
                let head_shape = vec![batch, tokens, heads.into(), l.head_width.into()];
                b.op(
                    "Reshape",
                    &[&name(kind), &heads_shape],
                    &[(&shaped, DataType::Float32, head_shape.clone())],
                    vec![],
                )?;
                let normalized = name(&format!("{kind}.head_norm"));
                b.op(
                    "RMSNormalization",
                    &[&shaped, &wref(config, scale)],
                    &[(&normalized, DataType::Float32, head_shape)],
                    vec![
                        ("axis", Attribute::Int(-1)),
                        ("epsilon", Attribute::Float(*epsilon)),
                    ],
                )?;
                let flat_shape = name(&format!("{kind}.flat_shape"));
                b.constant(
                    &flat_shape,
                    DataType::Int64,
                    vec![3],
                    [0i64, 0, (heads * l.head_width) as i64]
                        .into_iter()
                        .flat_map(i64::to_le_bytes)
                        .collect(),
                )?;
                let flat = name(&format!("{kind}.head_norm_flat"));
                b.op(
                    "Reshape",
                    &[&normalized, &flat_shape],
                    &[(
                        &flat,
                        DataType::Float32,
                        vec![batch, tokens, (heads * l.head_width).into()],
                    )],
                    vec![],
                )?;
                flat
            } else {
                name(kind)
            };
            b.op(
                "RotaryEmbedding",
                &[&rotary_input, &name("cos"), &name("sin")],
                &[(
                    &name(&format!("{kind}.rotated")),
                    DataType::Float32,
                    vec![batch, tokens, (heads * l.head_width).into()],
                )],
                vec![
                    ("num_heads", Attribute::Int(heads as i64)),
                    ("rotary_embedding_dim", Attribute::Int(l.head_width as i64)),
                    (
                        "interleaved",
                        Attribute::Int(config.rotary_layout.interleaved()),
                    ),
                ],
            )?;
        }
        if config.cache_dtype != DataType::Float32 {
            for (kind, current) in [("key", name("k.rotated")), ("value", name("v"))] {
                let current_shape = vec![batch, tokens, (l.kv_heads * l.head_width).into()];
                b.unary(
                    "Cast",
                    &current,
                    &name(&format!("{kind}.stored")),
                    config.cache_dtype,
                    current_shape.clone(),
                    vec![(
                        "to",
                        Attribute::Int(i64::from(config.cache_dtype.to_onnx())),
                    )],
                )?;
                b.unary(
                    "Cast",
                    &name(&format!("{kind}.stored")),
                    &name(&format!("{kind}.compute")),
                    DataType::Float32,
                    current_shape,
                    vec![("to", Attribute::Int(1))],
                )?;
                b.unary(
                    "Cast",
                    &format!("past_key_values.{i}.{kind}"),
                    &name(&format!("past.{kind}")),
                    DataType::Float32,
                    vec![batch, l.kv_heads.into(), past, l.head_width.into()],
                    vec![("to", Attribute::Int(1))],
                )?;
            }
        }
        let key = if config.cache_dtype == DataType::Float32 {
            name("k.rotated")
        } else {
            name("key.compute")
        };
        let value = if config.cache_dtype == DataType::Float32 {
            name("v")
        } else {
            name("value.compute")
        };
        let past_name = |kind: &str| {
            if config.cache_dtype == DataType::Float32 {
                format!("past_key_values.{i}.{kind}")
            } else {
                name(&format!("past.{kind}"))
            }
        };
        let present_name = |kind: &str| {
            if config.cache_dtype == DataType::Float32 {
                format!("present.{i}.{kind}")
            } else {
                name(&format!("present.{kind}"))
            }
        };
        let present_shape = vec![batch, l.kv_heads.into(), total, l.head_width.into()];
        let mut attrs = vec![
            ("is_causal", Attribute::Int(1)),
            ("q_num_heads", Attribute::Int(l.query_heads as i64)),
            ("kv_num_heads", Attribute::Int(l.kv_heads as i64)),
        ];
        if let Some(scale) = config.attention_scale {
            attrs.push(("scale", Attribute::Float(scale)));
        }
        b.op(
            "Attention",
            &[
                &name("q.rotated"),
                &key,
                &value,
                "",
                &past_name("key"),
                &past_name("value"),
            ],
            &[
                (
                    &name("attention"),
                    DataType::Float32,
                    vec![batch, tokens, (l.query_heads * l.head_width).into()],
                ),
                (
                    &present_name("key"),
                    DataType::Float32,
                    present_shape.clone(),
                ),
                (
                    &present_name("value"),
                    DataType::Float32,
                    present_shape.clone(),
                ),
            ],
            attrs,
        )?;
        if config.cache_dtype != DataType::Float32 {
            for kind in ["key", "value"] {
                b.unary(
                    "Cast",
                    &present_name(kind),
                    &format!("present.{i}.{kind}"),
                    config.cache_dtype,
                    present_shape.clone(),
                    vec![(
                        "to",
                        Attribute::Int(i64::from(config.cache_dtype.to_onnx())),
                    )],
                )?;
            }
        }
        linear(
            &mut b,
            config,
            &name("attention"),
            &l.weights.attention_output,
            &name("attention.output"),
            hidden.clone(),
        )?;
        b.binary(
            "Add",
            &name("input"),
            &name("attention.output"),
            &name("residual"),
            hidden.clone(),
        )?;
        norm(
            &mut b,
            config,
            &name("residual"),
            &l.weights.feed_forward_norm,
            &name("ffn.normalized"),
            hidden.clone(),
        )?;
        for (role, binding) in [("gate", &l.weights.gate), ("up", &l.weights.up)] {
            linear(
                &mut b,
                config,
                &name("ffn.normalized"),
                binding,
                &name(&format!("ffn.{role}")),
                hidden.clone(),
            )?;
        }
        let ffshape = vec![batch, tokens, l.feed_forward.into()];
        let (activation, attributes) = match config.gated_activation {
            GatedActivation::Silu => ("Swish", vec![]),
            GatedActivation::GeluTanh => (
                "Gelu",
                vec![("approximate", Attribute::String(b"tanh".to_vec()))],
            ),
        };
        b.unary(
            activation,
            &name("ffn.gate"),
            &name("ffn.activated"),
            DataType::Float32,
            ffshape.clone(),
            attributes,
        )?;
        b.binary(
            "Mul",
            &name("ffn.activated"),
            &name("ffn.up"),
            &name("ffn.product"),
            ffshape,
        )?;
        linear(
            &mut b,
            config,
            &name("ffn.product"),
            &l.weights.down,
            &name("ffn.output"),
            hidden.clone(),
        )?;
        b.binary(
            "Add",
            &name("residual"),
            &name("ffn.output"),
            &format!("layer.{}.input", i + 1),
            hidden.clone(),
        )?;
    }
    norm(
        &mut b,
        config,
        &format!("layer.{}.input", config.layers.len()),
        &config.weights.output_norm,
        "last_hidden_state",
        hidden.clone(),
    )?;
    linear(
        &mut b,
        config,
        "last_hidden_state",
        &config.weights.output,
        "logits",
        hidden,
    )?;
    b.output("logits")?;
    b.output("last_hidden_state")?;
    for (_, out) in &cache_bindings {
        b.output(out)?;
    }
    b.graph
        .validate()
        .map_err(|errors| invalid("constructed graph", format!("{errors:?}")))?;
    Ok(BuiltModel {
        graph: b.graph,
        source_bindings: config.tensors.values().cloned().collect(),
        cache_bindings,
        input_vocab: config.input_vocab,
        output_vocab: config.output_vocab,
        max_sequence_length: config.max_sequence_length,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tensor(tensors: &mut BTreeMap<String, TensorBinding>, key: &str, dims: &[usize]) -> String {
        tensors.insert(
            key.into(),
            TensorBinding {
                name: key.into(),
                storage_dtype: DataType::Float32,
                storage_shape: dims.into(),
                logical_shape: dims.into(),
                packed_format: None,
            },
        );
        key.into()
    }
    fn projection(
        tensors: &mut BTreeMap<String, TensorBinding>,
        key: &str,
        rows: usize,
        cols: usize,
    ) -> LinearWeights {
        LinearWeights {
            weight: tensor(tensors, key, &[rows, cols]),
            bias: None,
        }
    }
    fn definition() -> DenseDefinition {
        let mut tensors = BTreeMap::new();
        let embedding = tensor(&mut tensors, "checkpoint token table", &[13, 16]);
        let output_norm = tensor(&mut tensors, "final scale", &[16]);
        let output = projection(&mut tensors, "language projection", 7, 16);
        let w = DenseLayerWeights {
            query_key_norm: QueryKeyNorm::None,
            attention_norm: tensor(&mut tensors, "attention scale", &[16]),
            query: projection(&mut tensors, "query matrix", 16, 16),
            key: projection(&mut tensors, "key matrix", 8, 16),
            value: projection(&mut tensors, "value matrix", 8, 16),
            attention_output: projection(&mut tensors, "mix heads", 16, 16),
            feed_forward_norm: tensor(&mut tensors, "ff scale", &[16]),
            gate: projection(&mut tensors, "gate matrix", 24, 16),
            up: projection(&mut tensors, "expand matrix", 24, 16),
            down: projection(&mut tensors, "contract matrix", 16, 24),
        };
        DenseDefinition {
            embedding_gain: 1.,
            gated_activation: GatedActivation::Silu,
            hidden: 16,
            max_sequence_length: 64,
            declared_input_vocab: Some(13),
            epsilon: 1e-5,
            rotary_base: 10000.,
            rotary_scale: 1.,
            rotary_layout: RotaryLayout::AdjacentPairs,
            attention_scale: None,
            cache_dtype: DataType::Float32,
            weights: DenseWeights {
                embedding,
                output_norm,
                output,
                rotary_factors: None,
            },
            layers: vec![DenseLayerDefinition {
                query_heads: 4,
                kv_heads: 2,
                rotary_width: None,
                declared_key_width: None,
                declared_value_width: None,
                declared_feed_forward: Some(24),
                weights: w,
            }],
            tensors,
        }
    }
    #[test]
    fn shared_dense_semantic_roles_build_without_container_naming() -> Result<()> {
        let model = resolve(definition(), 4, 64)?;
        let built = build(&model, 1024, 4096)?;
        assert_eq!((built.input_vocab, built.output_vocab), (13, 7));
        assert!(
            built
                .source_bindings
                .iter()
                .any(|t| t.name == "checkpoint token table")
        );
        assert_eq!(
            built
                .source_bindings
                .iter()
                .map(|t| t.name.clone())
                .collect::<Vec<_>>(),
            model.tensors.keys().cloned().collect::<Vec<_>>()
        );
        assert_eq!(built.cache_bindings.len(), 2);
        assert!(
            built
                .graph
                .nodes
                .iter()
                .any(|(_, node)| node.op_type == "Attention")
        );
        Ok(())
    }
    #[test]
    fn shared_dense_geometry_is_validated_before_build_and_retries() -> Result<()> {
        let mut wrong = definition();
        wrong.tensors.get_mut("query matrix").unwrap().logical_shape[0] = 15;
        wrong.tensors.get_mut("query matrix").unwrap().storage_shape[0] = 15;
        assert!(resolve(wrong, 4, 64).is_err());
        let mut wrong = definition();
        wrong.layers[0].weights.key.bias = Some("missing scale".into());
        assert!(resolve(wrong, 4, 64).is_err());
        let mut wrong = definition();
        tensor(&mut wrong.tensors, "unclaimed semantic branch", &[16]);
        assert!(resolve(wrong, 4, 64).is_err());
        let model = resolve(definition(), 4, 64)?;
        assert!(build(&model, 1024, 1).is_err());
        assert!(build(&model, 1, 4096).is_err());
        assert!(build(&model, 1024, 4096).is_ok());
        Ok(())
    }
}
