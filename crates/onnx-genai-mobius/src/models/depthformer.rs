//! One bidirectional masked-codebook pass and its separate feedback embedding.
use super::lfm3::{Layer, Mixer};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, Parameter},
    component::{GraphArtifact, TensorBinding},
    nn::{self, ExpertLinear, Linear, RmsNorm},
};
use onnx_runtime_ir::{Attribute, DataType};

pub(crate) struct Depthformer {
    pub codebooks: usize,
    pub vocabulary: usize,
    pub hidden: usize,
    pub backbone: usize,
    pub epsilon: f32,
    pub codebook: Parameter,
    pub feedback: Parameter,
    pub projection: Linear,
    pub mask: Parameter,
    pub final_norm: RmsNorm,
    pub head_norm: Parameter,
    pub layers: Vec<Layer>,
    pub sources: Vec<TensorBinding>,
}

pub struct BuiltDepthformer {
    pub pass: GraphArtifact,
    pub feedback: GraphArtifact,
    pub codebooks: usize,
    pub vocabulary: usize,
    pub backbone_width: usize,
}

impl Depthformer {
    pub(crate) fn build(&self, limits: Limits) -> Result<BuiltDepthformer> {
        let offsets: Vec<_> = (0..self.codebooks)
            .map(|i| (i * self.vocabulary) as i64)
            .collect();
        let positions: Vec<_> = (0..self.codebooks as i64).collect();
        let mut graph = GraphBuilder::new(limits);
        let codes = graph.input(
            "codes",
            DataType::Int64,
            vec![1.into(), self.codebooks.into()],
        )?;
        let hidden = graph.input(
            "hidden_state",
            DataType::Float32,
            vec![1.into(), 1.into(), self.backbone.into()],
        )?;
        let mut op = graph.ops();
        let known = op.onnx("GreaterOrEqual", &[(&codes).into(), Input::I64(0)], &[])?;
        let safe = op.onnx("Max", &[(&codes).into(), Input::I64(0)], &[])?;
        let indices = op.onnx("Add", &[(&safe).into(), Input::Ints(&offsets)], &[])?;
        let embedded = nn::read_flattened_parameter_rows(
            &mut op,
            &self.codebook,
            &indices,
            DataType::Float32,
        )?;
        let mask = nn::read_parameter(&mut op, &self.mask, DataType::Float32)?;
        let known = op.onnx("Unsqueeze", &[(&known).into(), Input::Ints(&[-1])], &[])?;
        let embedded = op.onnx(
            "Where",
            &[(&known).into(), (&embedded).into(), (&mask).into()],
            &[],
        )?;
        let x = self.projection.forward(&mut op, hidden)?;
        let x = op.reshape_to(&x, &[1, self.codebooks as i64, self.hidden as i64])?;
        let mut x = op.add(&x, &embedded)?;
        let positions = op.onnx(
            "Reshape",
            &[
                Input::Ints(&positions),
                Input::Ints(&[1, self.codebooks as i64]),
            ],
            &[],
        )?;
        for layer in &self.layers {
            let normalized = layer.pre_mixer.forward(&mut op, x.clone())?;
            let Mixer::Attention(attention) = &layer.mixer else {
                return Err(MobiusError::InvalidArgument("bidirectional depthformer cannot contain a causal short convolution; supply the original attention-only depth configuration".into()));
            };
            let y = attention.forward_bidirectional(&mut op, normalized, &positions)?;
            x = op.add(&x, &y)?;
            let normalized = layer.pre_ffn.forward(&mut op, x.clone())?;
            let y = layer.ffn.forward(&mut op, normalized)?;
            x = op.add(&x, &y)?;
        }
        x = self.final_norm.forward(&mut op, x)?;
        let squared = op.mul(&x, &x)?;
        let mean = op.onnx(
            "ReduceMean",
            &[(&squared).into(), Input::Ints(&[-1])],
            &[("keepdims", Attribute::Int(1))],
        )?;
        let variance = op.onnx("Add", &[(&mean).into(), Input::F32(self.epsilon)], &[])?;
        let denominator = op.unary("Sqrt", &variance)?;
        let normalized = op.onnx("Div", &[(&x).into(), (&denominator).into()], &[])?;
        let scale = nn::read_parameter(&mut op, &self.head_norm, DataType::Float32)?;
        let x = op.mul(&normalized, &scale)?;
        let x = op.reshape_to(&x, &[self.codebooks as i64, self.hidden as i64])?;
        let routes = op.reshape_to(&positions, &[self.codebooks as i64, 1])?;
        let head = ExpertLinear::new(self.codebook.clone())?;
        let logits = head.forward(&mut op, (x, routes))?;
        let logits = op.reshape_to(&logits, &[1, self.codebooks as i64, self.vocabulary as i64])?;
        graph.output("logits", &logits)?;
        let pass = GraphArtifact {
            graph: graph.finish()?,
            source_bindings: self
                .sources
                .iter()
                .filter(|s| s.name != self.feedback.binding().name)
                .cloned()
                .collect(),
        };
        let mut graph = GraphBuilder::new(limits);
        let codes = graph.input(
            "codes",
            DataType::Int64,
            vec![1.into(), self.codebooks.into()],
        )?;
        let mut op = graph.ops();
        let indices = op.onnx("Add", &[(&codes).into(), Input::Ints(&offsets)], &[])?;
        let rows = nn::read_parameter_rows(&mut op, &self.feedback, &indices, DataType::Float32)?;
        let feedback = op.onnx(
            "ReduceSum",
            &[(&rows).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(1))],
        )?;
        graph.output("inputs_embeds", &feedback)?;
        Ok(BuiltDepthformer {
            pass,
            feedback: GraphArtifact {
                graph: graph.finish()?,
                source_bindings: vec![self.feedback.binding().clone()],
            },
            codebooks: self.codebooks,
            vocabulary: self.vocabulary,
            backbone_width: self.backbone,
        })
    }
}
