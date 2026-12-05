//! Complete stateless CLIP tower and two-affine MLP. All weight keys and
//! geometry are semantic inputs; no container names, I/O or decoder ABI.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{GraphArtifact, LinearWeights, TensorBinding},
    nn::{self, Activation, LayerNorm, Linear, Mlp},
};
use onnx_runtime_ir::{Attribute, DataType};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub struct NormWeights {
    pub scale: String,
    pub bias: String,
}
#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub norm1: NormWeights,
    pub query: LinearWeights,
    pub key: LinearWeights,
    pub value: LinearWeights,
    pub attention_output: LinearWeights,
    pub norm2: NormWeights,
    pub up: LinearWeights,
    pub down: LinearWeights,
}
#[derive(Clone, Debug)]
pub struct ClipDefinition {
    pub image_size: usize,
    pub patch_size: usize,
    pub hidden: usize,
    pub heads: usize,
    pub feed_forward: usize,
    pub epsilon: f32,
    pub activation: Activation,
    pub projector_activation: Activation,
    /// None means every actually stored block. Some(k) is the exact hidden
    /// state after k blocks, not a subtraction from original HF depth.
    pub feature_tap: Option<usize>,
    pub patch_weight: String,
    pub patch_bias: Option<String>,
    pub class_token: String,
    pub positions: String,
    pub pre_norm: NormWeights,
    pub layers: Vec<LayerWeights>,
    pub projector_first: LinearWeights,
    pub projector_second: LinearWeights,
    pub declared_projection: Option<usize>,
    pub tensors: BTreeMap<String, TensorBinding>,
}
/// Private validated geometry cannot be forged through public field mutation.
pub struct ResolvedClip {
    definition: ClipDefinition,
    patches: usize,
    selected: usize,
    projected: usize,
}
pub struct BuiltClip {
    pub artifact: GraphArtifact,
    pub image_size: usize,
    pub patch_size: usize,
    pub patch_rows: usize,
    pub projected_width: usize,
    pub executed_layers: usize,
}
fn bad(field: &str, message: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("CLIP {field}: {message}"))
}
fn require(field: &str, ok: bool, message: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(bad(field, message)) }
}
fn shape<'a>(d: &'a ClipDefinition, key: &str) -> Result<&'a [usize]> {
    d.tensors
        .get(key)
        .map(|t| t.logical_shape.as_slice())
        .ok_or_else(|| bad(key, "missing required semantic weight"))
}
fn norm(d: &ClipDefinition, n: &NormWeights, used: &mut BTreeSet<String>) -> Result<()> {
    for key in [&n.scale, &n.bias] {
        require(
            key,
            shape(d, key)? == [d.hidden],
            "LayerNorm needs one scale/bias per hidden feature",
        )?;
        used.insert(key.clone());
    }
    Ok(())
}
fn linear(
    d: &ClipDefinition,
    w: &LinearWeights,
    used: &mut BTreeSet<String>,
) -> Result<(usize, usize)> {
    let dims = shape(d, &w.weight)?;
    require(
        &w.weight,
        dims.len() == 2,
        "affine weight must be a rank-two [output,input] matrix",
    )?;
    used.insert(w.weight.clone());
    if let Some(bias) = &w.bias {
        require(
            bias,
            shape(d, bias)? == [dims[0]],
            "bias must match actual affine output rows",
        )?;
        used.insert(bias.clone());
    }
    Ok((dims[0], dims[1]))
}
pub fn resolve(d: ClipDefinition, max_layers: usize, max_tensors: usize) -> Result<ResolvedClip> {
    require(
        "layers",
        !d.layers.is_empty() && d.layers.len() <= max_layers,
        "stored block inventory must be nonempty and within the construction bound",
    )?;
    require(
        "tensors",
        d.tensors.len() <= max_tensors,
        "tensor inventory exceeds construction bound",
    )?;
    require(
        "image/patch",
        d.image_size > 0 && d.patch_size > 0 && d.image_size.is_multiple_of(d.patch_size),
        "image must have a positive integral square patch grid",
    )?;
    require(
        "heads",
        d.hidden > 0 && d.heads > 0 && d.hidden.is_multiple_of(d.heads),
        "hidden features must divide into complete positive attention heads",
    )?;
    require(
        "epsilon",
        d.epsilon.is_finite() && d.epsilon > 0.,
        "LayerNorm epsilon must be finite and positive",
    )?;
    let grid = d.image_size / d.patch_size;
    let patches = grid
        .checked_mul(grid)
        .ok_or_else(|| bad("patches", "grid overflow"))?;
    let positions = patches
        .checked_add(1)
        .ok_or_else(|| bad("positions", "CLS extent overflow"))?;
    require(
        "positions",
        i64::try_from(positions).is_ok(),
        "position extent exceeds graph dimension range",
    )?;
    for (key, t) in &d.tensors {
        require(
            key,
            key == &t.name,
            "initializer binding key and actual source name differ",
        )?;
        require(
            key,
            t.packed_format.is_none() && t.logical_shape == t.storage_shape,
            "packed/transformed vision storage requires its actual implementation",
        )?;
        require(
            key,
            matches!(
                t.storage_dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            ),
            "vision weights must have actual supported floating storage",
        )?;
        require(
            key,
            t.logical_shape
                .iter()
                .all(|&v| v > 0 && i64::try_from(v).is_ok())
                && t.logical_shape
                    .iter()
                    .try_fold(1usize, |a, &v| a.checked_mul(v))
                    .is_some(),
            "weight extent is zero, unrepresentable or overflows",
        )?;
    }
    let mut used = BTreeSet::new();
    require(
        &d.patch_weight,
        shape(&d, &d.patch_weight)? == [d.hidden, 3, d.patch_size, d.patch_size],
        "patch convolution must be [hidden,RGB,patch,patch]",
    )?;
    used.insert(d.patch_weight.clone());
    if let Some(bias) = &d.patch_bias {
        require(
            bias,
            shape(&d, bias)? == [d.hidden],
            "patch bias width mismatch",
        )?;
        used.insert(bias.clone());
    }
    require(
        &d.class_token,
        shape(&d, &d.class_token)? == [d.hidden],
        "CLS must have one row of hidden features",
    )?;
    used.insert(d.class_token.clone());
    require(
        &d.positions,
        shape(&d, &d.positions)? == [positions, d.hidden],
        "position table must include the leading CLS row and every patch",
    )?;
    used.insert(d.positions.clone());
    norm(&d, &d.pre_norm, &mut used)?;
    for layer in &d.layers {
        norm(&d, &layer.norm1, &mut used)?;
        norm(&d, &layer.norm2, &mut used)?;
        for w in [
            &layer.query,
            &layer.key,
            &layer.value,
            &layer.attention_output,
        ] {
            require(
                &w.weight,
                linear(&d, w, &mut used)? == (d.hidden, d.hidden),
                "complete noncausal attention projection width mismatch",
            )?;
        }
        require(
            &layer.up.weight,
            linear(&d, &layer.up, &mut used)? == (d.feed_forward, d.hidden),
            "FFN expansion geometry mismatch",
        )?;
        require(
            &layer.down.weight,
            linear(&d, &layer.down, &mut used)? == (d.hidden, d.feed_forward),
            "FFN contraction geometry mismatch",
        )?;
    }
    let (middle, input) = linear(&d, &d.projector_first, &mut used)?;
    let (projected, second_input) = linear(&d, &d.projector_second, &mut used)?;
    require(
        "projector",
        input == d.hidden
            && middle == second_input
            && d.declared_projection.is_none_or(|n| n == projected),
        "two-affine projector or declared output width mismatch",
    )?;
    for key in d.tensors.keys() {
        require(
            key,
            used.contains(key),
            "source tensor is not declared by this complete CLIP/MLP topology",
        )?;
    }
    let selected = d.feature_tap.unwrap_or(d.layers.len());
    require(
        "feature tap",
        selected <= d.layers.len(),
        "hidden-state index exceeds actual stored block inventory",
    )?;
    Ok(ResolvedClip {
        definition: d,
        patches,
        selected,
        projected,
    })
}

fn parameter(d: &ClipDefinition, key: &str) -> Result<Parameter> {
    d.tensors
        .get(key)
        .cloned()
        .map(Parameter::new)
        .ok_or_else(|| bad(key, "validated parameter binding is absent"))
}
fn affine_module(d: &ClipDefinition, w: &LinearWeights) -> Result<Linear> {
    Linear::new(
        parameter(d, &w.weight)?,
        w.bias.as_ref().map(|n| parameter(d, n)).transpose()?,
        DataType::Float32,
    )
}
fn norm_module(d: &ClipDefinition, w: &NormWeights) -> Result<LayerNorm> {
    LayerNorm::new(
        parameter(d, &w.scale)?,
        Some(parameter(d, &w.bias)?),
        d.epsilon,
        DataType::Float32,
    )
}
#[derive(Clone)]
struct ClipAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    heads: i64,
    width: i64,
    hidden: i64,
}
impl Module for ClipAttention {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let q = self.query.forward(op, input.clone())?;
        let k = self.key.forward(op, input.clone())?;
        let v = self.value.forward(op, input)?;
        let q = op.reshape_to(&q, &[0, -1, self.heads, self.width])?;
        let q = op.transpose(&q, &[0, 2, 1, 3])?;
        let k = op.reshape_to(&k, &[0, -1, self.heads, self.width])?;
        let k = op.transpose(&k, &[0, 2, 3, 1])?;
        let v = op.reshape_to(&v, &[0, -1, self.heads, self.width])?;
        let v = op.transpose(&v, &[0, 2, 1, 3])?;
        let scores = op.matmul(&q, &k)?;
        let scores = op.onnx(
            "Mul",
            &[
                Input::Value(&scores),
                Input::F32(1. / (self.width as f32).sqrt()),
            ],
            &[],
        )?;
        let probabilities = op.onnx(
            "Softmax",
            &[Input::Value(&scores)],
            &[("axis", Attribute::Int(-1))],
        )?;
        let context = op.matmul(&probabilities, &v)?;
        let context = op.transpose(&context, &[0, 2, 1, 3])?;
        let context = op.reshape_to(&context, &[0, 0, self.hidden])?;
        self.output.forward(op, context)
    }
}
#[derive(Clone)]
struct ClipBlock {
    norm1: LayerNorm,
    attention: ClipAttention,
    norm2: LayerNorm,
    mlp: Mlp,
}
impl Module for ClipBlock {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        op.type_info(&input)?;
        let normalized = self.norm1.forward(op, input.clone())?;
        let attended = self.attention.forward(op, normalized)?;
        let residual = op.add(&input, &attended)?;
        let normalized = self.norm2.forward(op, residual.clone())?;
        let projected = self.mlp.forward(op, normalized)?;
        op.add(&residual, &projected)
    }
}
/// Semantic observations are returned edges, not recoverable SSA spellings.
pub struct ClipFeatures {
    pub encoder_input: Value,
    pub encoder_features: Value,
    pub patch_features: Value,
}
/// Reusable graph-independent encoder. All source names were resolved to
/// Parameters during construction; forward wires only actual Value handles.
#[derive(Clone)]
pub struct ClipEncoder {
    patch_weight: Parameter,
    patch_bias: Option<Parameter>,
    class_token: Parameter,
    positions: Parameter,
    pre_norm: LayerNorm,
    blocks: Vec<ClipBlock>,
    patch_size: i64,
    hidden: i64,
}
impl Module for ClipEncoder {
    type Inputs = Value;
    type Outputs = ClipFeatures;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<ClipFeatures> {
        op.type_info(&input)?;
        let weight = nn::read_parameter(op, &self.patch_weight, DataType::Float32)?;
        let bias = self
            .patch_bias
            .as_ref()
            .map(|p| nn::read_parameter(op, p, DataType::Float32))
            .transpose()?;
        let patches = op.onnx(
            "Conv",
            &[
                Input::Value(&input),
                Input::Value(&weight),
                bias.as_ref().map_or(Input::Missing, Input::Value),
            ],
            &[(
                "strides",
                Attribute::Ints(vec![self.patch_size, self.patch_size]),
            )],
        )?;
        let patches = op.reshape_to(&patches, &[0, self.hidden, -1])?;
        let patches = op.transpose(&patches, &[0, 2, 1])?;
        let cls = nn::read_parameter(op, &self.class_token, DataType::Float32)?;
        let cls = op.onnx(
            "Unsqueeze",
            &[Input::Value(&cls), Input::Ints(&[0, 1])],
            &[],
        )?;
        let patch_shape = op.shape(&patches)?;
        let batch = op.onnx(
            "Slice",
            &[
                Input::Value(&patch_shape),
                Input::Ints(&[0]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let cls_shape = op.onnx(
            "Concat",
            &[Input::Value(&batch), Input::Ints(&[1, self.hidden])],
            &[("axis", Attribute::Int(0))],
        )?;
        let cls = op.onnx(
            "Expand",
            &[Input::Value(&cls), Input::Value(&cls_shape)],
            &[],
        )?;
        let combined = op.onnx(
            "Concat",
            &[Input::Value(&cls), Input::Value(&patches)],
            &[("axis", Attribute::Int(1))],
        )?;
        let positions = nn::read_parameter(op, &self.positions, DataType::Float32)?;
        let positioned = op.add(&combined, &positions)?;
        let encoder_input = self.pre_norm.forward(op, positioned)?;
        let mut hidden = encoder_input.clone();
        for block in &self.blocks {
            hidden = block.forward(op, hidden)?;
        }
        let patch_features = op.onnx(
            "Slice",
            &[
                Input::Value(&hidden),
                Input::Ints(&[1]),
                Input::Ints(&[i64::MAX]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        Ok(ClipFeatures {
            encoder_input,
            encoder_features: hidden,
            patch_features,
        })
    }
}
/// Encoder plus actual two-affine projector. Neither owns public task ports.
#[derive(Clone)]
pub struct ClipModel {
    pub encoder: ClipEncoder,
    pub projector: Mlp,
    image_size: usize,
    patch_size: usize,
    patch_rows: usize,
    projected: usize,
    source_bindings: Vec<TensorBinding>,
}
pub struct VisionFeatures {
    pub encoder_input: Value,
    pub encoder_features: Value,
    pub patch_features: Value,
    pub image_features: Value,
}
impl ClipModel {
    pub fn new(c: ResolvedClip) -> Result<Self> {
        let d = &c.definition;
        let mut blocks = Vec::new();
        for layer in d.layers.iter().take(c.selected) {
            blocks.push(ClipBlock {
                norm1: norm_module(d, &layer.norm1)?,
                norm2: norm_module(d, &layer.norm2)?,
                attention: ClipAttention {
                    query: affine_module(d, &layer.query)?,
                    key: affine_module(d, &layer.key)?,
                    value: affine_module(d, &layer.value)?,
                    output: affine_module(d, &layer.attention_output)?,
                    heads: d.heads as i64,
                    width: (d.hidden / d.heads) as i64,
                    hidden: d.hidden as i64,
                },
                mlp: Mlp::new(
                    affine_module(d, &layer.up)?,
                    affine_module(d, &layer.down)?,
                    d.activation,
                )?,
            });
        }
        Ok(Self {
            encoder: ClipEncoder {
                patch_weight: parameter(d, &d.patch_weight)?,
                patch_bias: d.patch_bias.as_ref().map(|n| parameter(d, n)).transpose()?,
                class_token: parameter(d, &d.class_token)?,
                positions: parameter(d, &d.positions)?,
                pre_norm: norm_module(d, &d.pre_norm)?,
                blocks,
                patch_size: d.patch_size as i64,
                hidden: d.hidden as i64,
            },
            projector: Mlp::new(
                affine_module(d, &d.projector_first)?,
                affine_module(d, &d.projector_second)?,
                d.projector_activation,
            )?,
            image_size: d.image_size,
            patch_size: d.patch_size,
            patch_rows: c.patches,
            projected: c.projected,
            source_bindings: d.tensors.values().cloned().collect(),
        })
    }
}
impl Module for ClipModel {
    type Inputs = Value;
    type Outputs = VisionFeatures;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<VisionFeatures> {
        op.type_info(&input)?;
        let features = self.encoder.forward(op, input)?;
        let projected = self
            .projector
            .forward(op, features.patch_features.clone())?;
        Ok(VisionFeatures {
            encoder_input: features.encoder_input,
            encoder_features: features.encoder_features,
            patch_features: features.patch_features,
            image_features: projected,
        })
    }
}
/// Only the task binds ABI names, source input dtype/geometry and observation exports.
#[derive(Clone, Copy, Default)]
pub struct VisionTask {
    pub observations: bool,
}
impl VisionTask {
    pub fn build(self, model: &ClipModel, limits: Limits) -> Result<BuiltClip> {
        require(
            "node bound",
            limits.max_nodes > 0,
            "graph expansion bound must be positive",
        )?;
        let mut graph = GraphBuilder::new(limits);
        let input = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![
                1.into(),
                3.into(),
                model.image_size.into(),
                model.image_size.into(),
            ],
        )?;
        let features = model.forward(&mut graph.ops(), input)?;
        let projected = graph
            .ops()
            .reshape_to(&features.image_features, &[-1, model.projected as i64])?;
        graph.output("image_features", &projected)?;
        if self.observations {
            graph.output("encoder_input", &features.encoder_input)?;
            graph.output("encoder_features", &features.encoder_features)?;
            graph.output("patch_features", &features.patch_features)?;
        }
        Ok(BuiltClip {
            artifact: GraphArtifact {
                graph: graph.finish()?,
                source_bindings: model.source_bindings.clone(),
            },
            image_size: model.image_size,
            patch_size: model.patch_size,
            patch_rows: model.patch_rows,
            projected_width: model.projected,
            executed_layers: model.encoder.blocks.len(),
        })
    }
}
