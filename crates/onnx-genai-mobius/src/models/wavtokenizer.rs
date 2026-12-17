//! WavTokenizer audio-codec decoder (`wavtokenizer-dec`):
//! Token embedding -> 7-tap Conv1D -> PosNet (4 GroupNorm+SiLU ResNet Conv1D
//! blocks + 1 single-head GroupNorm Self-Attention block + final GroupNorm) ->
//! LayerNorm -> N ConvNeXt 1D depthwise blocks (DWConv7 + LayerNorm + PW1 GELU
//! PW2 + gamma residual) -> output LayerNorm -> spectral head linear projection.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear, read_parameter, read_parameter_rows},
};
use onnx_runtime_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

fn bad(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("wavtokenizer decoder: {detail}"))
}

#[derive(Clone, Debug)]
pub enum PosNetLayer {
    ResNet {
        norm1_w: String,
        norm1_b: String,
        conv1_w: String,
        conv1_b: String,
        norm2_w: String,
        norm2_b: String,
        conv2_w: String,
        conv2_b: String,
    },
    Attention {
        norm_w: String,
        norm_b: String,
        q_w: String,
        q_b: String,
        k_w: String,
        k_b: String,
        v_w: String,
        v_b: String,
        o_w: String,
        o_b: String,
    },
    FinalNorm {
        norm_w: String,
        norm_b: String,
    },
}

#[derive(Clone, Debug)]
pub struct ConvNeXtLayer {
    pub dw_w: String,
    pub dw_b: String,
    pub norm_w: String,
    pub norm_b: String,
    pub pw1: LinearWeights,
    pub pw2: LinearWeights,
    pub gamma: String,
}

#[derive(Clone, Debug)]
pub struct WavTokenizerDefinition {
    pub input_vocab: usize,
    pub embd: usize,
    pub posnet_embd: usize,
    pub output_dim: usize,
    pub context: usize,
    pub norm_eps: f32,
    pub group_norm_eps: f32,
    pub norm_groups: usize,
    pub embedding: String,
    pub conv1d_w: String,
    pub conv1d_b: String,
    pub posnet_layers: Vec<PosNetLayer>,
    pub tok_norm_w: String,
    pub tok_norm_b: String,
    pub convnext_layers: Vec<ConvNeXtLayer>,
    pub output_norm_w: String,
    pub output_norm_b: String,
    pub output: LinearWeights,
    pub tensors: BTreeMap<String, TensorBinding>,
}

pub struct BuiltWavTokenizerModel {
    pub graph: Graph,
    pub source_bindings: Vec<TensorBinding>,
    pub input_vocab: usize,
    pub output_dim: usize,
    pub max_sequence_length: usize,
}

pub struct WavTokenizerDecoder {
    def: WavTokenizerDefinition,
}

impl WavTokenizerDecoder {
    pub fn new(def: WavTokenizerDefinition) -> Result<Self> {
        if def.embd == 0
            || def.posnet_embd == 0
            || def.norm_groups == 0
            || !def.posnet_embd.is_multiple_of(def.norm_groups)
        {
            return Err(bad(
                "wavtokenizer requires positive embedding widths and posnet_embd divisible by norm_groups",
            ));
        }
        Ok(Self { def })
    }

    pub fn source_context(&self) -> usize {
        self.def.context
    }

    fn param(&self, name: &str) -> Result<Parameter> {
        let b = self
            .def
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("missing required tensor {name:?}")))?
            .clone();
        Ok(Parameter::new(b))
    }

    fn read_1d(&self, op: &mut OpBuilder<'_>, name: &str) -> Result<Value> {
        let v = read_parameter(op, &self.param(name)?, DataType::Float32)?;
        op.reshape_to(&v, &[-1])
    }

    fn conv1d_same(
        &self,
        op: &mut OpBuilder<'_>,
        x_bct: &Value,
        w_key: &str,
        b_key: &str,
        groups: i64,
    ) -> Result<Value> {
        let p = self.param(w_key)?;
        let shape = &p.binding().logical_shape;
        if shape.len() != 3 {
            return Err(bad(format!(
                "conv1d weight {w_key:?} must be rank 3 [out_c, in_c/g, k], got {shape:?}"
            )));
        }
        let k = shape[2] as i64;
        let pad = k / 2;
        let w = read_parameter(op, &p, DataType::Float32)?;
        let b = self.read_1d(op, b_key)?;
        op.onnx(
            "Conv",
            &[x_bct.into(), (&w).into(), (&b).into()],
            &[
                ("group", Attribute::Int(groups)),
                ("pads", Attribute::Ints(vec![pad, pad])),
            ],
        )
    }

    fn group_norm(
        &self,
        op: &mut OpBuilder<'_>,
        x_bct: &Value,
        w_key: &str,
        b_key: &str,
    ) -> Result<Value> {
        let w = self.read_1d(op, w_key)?;
        let b = self.read_1d(op, b_key)?;
        op.onnx(
            "GroupNormalization",
            &[x_bct.into(), (&w).into(), (&b).into()],
            &[
                ("num_groups", Attribute::Int(self.def.norm_groups as i64)),
                ("epsilon", Attribute::Float(self.def.group_norm_eps)),
            ],
        )
    }

    fn make_linear(&self, w: &LinearWeights) -> Result<Linear> {
        Linear::new(
            self.param(&w.weight)?,
            w.bias.as_deref().map(|b| self.param(b)).transpose()?,
            DataType::Float32,
        )
    }

    pub fn build(
        &self,
        context_limit: Option<std::num::NonZeroUsize>,
        limits: Limits,
    ) -> Result<BuiltWavTokenizerModel> {
        let max_seq = context_limit.map_or(self.def.context, |l| self.def.context.min(l.get()));
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("sequence")?;
        let input_ids = graph.input("input_ids", DataType::Int64, vec![1usize.into(), tokens])?;

        let mut x_bct = graph.ops().with_scope("wavtokenizer/stem", |op| {
            let emb = read_parameter_rows(
                op,
                &self.param(&self.def.embedding)?,
                &input_ids,
                DataType::Float32,
            )?; // [1, T, embd]
            let bct = op.onnx(
                "Transpose",
                &[(&emb).into()],
                &[("perm", Attribute::Ints(vec![0, 2, 1]))],
            )?; // [1, embd, T]
            self.conv1d_same(op, &bct, &self.def.conv1d_w, &self.def.conv1d_b, 1)
        })?;

        // PosNet blocks
        for (i, layer) in self.def.posnet_layers.iter().enumerate() {
            x_bct =
                graph
                    .ops()
                    .with_scope(format!("wavtokenizer/posnet/{i}"), |op| match layer {
                        PosNetLayer::ResNet {
                            norm1_w,
                            norm1_b,
                            conv1_w,
                            conv1_b,
                            norm2_w,
                            norm2_b,
                            conv2_w,
                            conv2_b,
                        } => {
                            let h = self.group_norm(op, &x_bct, norm1_w, norm1_b)?;
                            let h = Activation::Silu.forward(op, h)?;
                            let h = self.conv1d_same(op, &h, conv1_w, conv1_b, 1)?;
                            let h = self.group_norm(op, &h, norm2_w, norm2_b)?;
                            let h = Activation::Silu.forward(op, h)?;
                            let h = self.conv1d_same(op, &h, conv2_w, conv2_b, 1)?;
                            op.add(&h, &x_bct)
                        }
                        PosNetLayer::Attention {
                            norm_w,
                            norm_b,
                            q_w,
                            q_b,
                            k_w,
                            k_b,
                            v_w,
                            v_b,
                            o_w,
                            o_b,
                        } => {
                            let h = self.group_norm(op, &x_bct, norm_w, norm_b)?;
                            let q = self.conv1d_same(op, &h, q_w, q_b, 1)?; // [1, C, T]
                            let k = self.conv1d_same(op, &h, k_w, k_b, 1)?;
                            let v = self.conv1d_same(op, &h, v_w, v_b, 1)?;
                            let to_4d = |op: &mut OpBuilder<'_>, t: Value| -> Result<Value> {
                                let btc = op.onnx(
                                    "Transpose",
                                    &[(&t).into()],
                                    &[("perm", Attribute::Ints(vec![0, 2, 1]))],
                                )?;
                                op.onnx("Unsqueeze", &[(&btc).into(), Input::Ints(&[1])], &[])
                            };
                            let q4 = to_4d(op, q)?;
                            let k4 = to_4d(op, k)?;
                            let v4 = to_4d(op, v)?;
                            let scale = 1.0f32 / (self.def.posnet_embd as f32).sqrt();
                            let ctx = op.onnx(
                                "Attention",
                                &[(&q4).into(), (&k4).into(), (&v4).into()],
                                &[
                                    ("is_causal", Attribute::Int(0)),
                                    ("scale", Attribute::Float(scale)),
                                ],
                            )?; // [1, 1, T, C]
                            let ctx3 =
                                op.onnx("Squeeze", &[(&ctx).into(), Input::Ints(&[1])], &[])?;
                            let ctx_bct = op.onnx(
                                "Transpose",
                                &[(&ctx3).into()],
                                &[("perm", Attribute::Ints(vec![0, 2, 1]))],
                            )?;
                            let out = self.conv1d_same(op, &ctx_bct, o_w, o_b, 1)?;
                            op.add(&out, &x_bct)
                        }
                        PosNetLayer::FinalNorm { norm_w, norm_b } => {
                            self.group_norm(op, &x_bct, norm_w, norm_b)
                        }
                    })?;
        }

        // Token norm before ConvNeXt
        x_bct = graph.ops().with_scope("wavtokenizer/tok_norm", |op| {
            let btc = op.onnx(
                "Transpose",
                &[(&x_bct).into()],
                &[("perm", Attribute::Ints(vec![0, 2, 1]))],
            )?;
            let normed = LayerNorm::new(
                self.param(&self.def.tok_norm_w)?,
                Some(self.param(&self.def.tok_norm_b)?),
                self.def.norm_eps,
                DataType::Float32,
            )?
            .forward(op, btc)?;
            op.onnx(
                "Transpose",
                &[(&normed).into()],
                &[("perm", Attribute::Ints(vec![0, 2, 1]))],
            )
        })?;

        // ConvNeXt 1D blocks
        for (i, layer) in self.def.convnext_layers.iter().enumerate() {
            x_bct = graph
                .ops()
                .with_scope(format!("wavtokenizer/convnext/{i}"), |op| {
                    let h = self.conv1d_same(
                        op,
                        &x_bct,
                        &layer.dw_w,
                        &layer.dw_b,
                        self.def.posnet_embd as i64,
                    )?;
                    let h_btc = op.onnx(
                        "Transpose",
                        &[(&h).into()],
                        &[("perm", Attribute::Ints(vec![0, 2, 1]))],
                    )?;
                    let h_norm = LayerNorm::new(
                        self.param(&layer.norm_w)?,
                        Some(self.param(&layer.norm_b)?),
                        self.def.norm_eps,
                        DataType::Float32,
                    )?
                    .forward(op, h_btc)?;
                    let h1 = self.make_linear(&layer.pw1)?.forward(op, h_norm)?;
                    let h1 = Activation::GeluTanh.forward(op, h1)?;
                    let h2 = self.make_linear(&layer.pw2)?.forward(op, h1)?;
                    let gamma = self.read_1d(op, &layer.gamma)?;
                    let scaled = op.mul(&h2, &gamma)?;
                    let out_bct = op.onnx(
                        "Transpose",
                        &[(&scaled).into()],
                        &[("perm", Attribute::Ints(vec![0, 2, 1]))],
                    )?;
                    op.add(&out_bct, &x_bct)
                })?;
        }

        // Output norm + spectral projection
        let out = graph.ops().with_scope("wavtokenizer/head", |op| {
            let btc = op.onnx(
                "Transpose",
                &[(&x_bct).into()],
                &[("perm", Attribute::Ints(vec![0, 2, 1]))],
            )?;
            let normed = LayerNorm::new(
                self.param(&self.def.output_norm_w)?,
                Some(self.param(&self.def.output_norm_b)?),
                self.def.norm_eps,
                DataType::Float32,
            )?
            .forward(op, btc)?;
            self.make_linear(&self.def.output)?.forward(op, normed)
        })?;

        graph.output("audio_features", &out)?;
        Ok(BuiltWavTokenizerModel {
            graph: graph.finish()?,
            source_bindings: self.def.tensors.values().cloned().collect(),
            input_vocab: self.def.input_vocab,
            output_dim: self.def.output_dim,
            max_sequence_length: max_seq,
        })
    }
}
