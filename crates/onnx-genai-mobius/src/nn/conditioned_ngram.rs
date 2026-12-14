//! Content-conditioned lexical injection with explicit token and numeric state.
use super::{
    CausalDepthwiseConv, GroupedRmsNorm, Linear, NGramInputs, NGramLookup, ScaleConvention,
    ShortConvActivation, ShortConvInputs, invalid,
};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
};
use onnx_runtime_ir::{Attribute, DataType};

pub struct ConditionedNGramWeights {
    pub key: Parameter,
    pub value: Parameter,
    pub norm_key: Parameter,
    pub norm_query: Parameter,
    pub norm_conv: Parameter,
    pub convolution: Parameter,
}
#[derive(Clone)]
pub struct ConditionedNGram {
    lookup: NGramLookup,
    key: Linear,
    value: Linear,
    norm_key: GroupedRmsNorm,
    norm_query: GroupedRmsNorm,
    norm_conv: GroupedRmsNorm,
    convolution: CausalDepthwiseConv,
    streams: usize,
    hidden: usize,
    width: usize,
}
pub struct ConditionedNGramInputs {
    pub hyper: Value,
    pub token_ids: Value,
    pub token_history: Value,
    pub convolution_history: Value,
}
pub struct ConditionedNGramOutputs {
    /// Add this injection to the original residual streams in the caller.
    pub additive: Value,
    pub token_history: Value,
    pub convolution_history: Value,
    /// Pre-convolution token-major normalized PLE tensor `[B, T, streams*hidden]`.
    pub raw_conv_in: Value,
}
impl ConditionedNGram {
    /// All scale descriptors are effective source scales (no implicit +1).
    /// Initial computation policy is explicit F32; original weights may use
    /// other canonical storage dtypes. Inputs are dense valid token sequences.
    pub fn new(
        lookup: NGramLookup,
        weights: ConditionedNGramWeights,
        streams: usize,
        hidden: usize,
        epsilon: f32,
    ) -> Result<Self> {
        if lookup.compute_dtype() != DataType::Float32 {
            return Err(invalid(
                "conditioned n-gram requires explicitly F32 lookup computation; original table storage may remain half or packed",
            ));
        }
        let width = streams.checked_mul(hidden).filter(|&n|n>0 && i64::try_from(n).is_ok())
            .ok_or_else(||invalid("conditioned n-gram needs positive stream/hidden widths whose product fits INT64"))?;
        let key = Linear::new(weights.key, None, DataType::Float32)?;
        let value = Linear::new(weights.value, None, DataType::Float32)?;
        if key.input_width() != lookup.embedding_width()?
            || value.input_width() != key.input_width()
            || key.output_width() != width
            || value.output_width() != hidden
        {
            return Err(invalid(
                "conditioned n-gram projection geometry must map the actual lookup width to stream*hidden keys and hidden values",
            ));
        }
        for scale in [&weights.norm_key, &weights.norm_query, &weights.norm_conv] {
            let matches_streams = match scale.binding().logical_shape.as_slice() {
                [flat] => *flat == width,
                [groups, group_width] => *groups == streams && *group_width == hidden,
                _ => false,
            };
            if !matches_streams {
                return Err(invalid(
                    "conditioned n-gram effective norm scales require original [stream*hidden] or [streams,hidden] geometry",
                ));
            }
        }
        let conv_shape = &weights.convolution.binding().logical_shape;
        if !matches!(conv_shape.as_slice(),[c,_]|[c,1,_] if *c==width) {
            return Err(invalid(
                "conditioned n-gram depthwise convolution channels must match stream*hidden width",
            ));
        }
        let norm_key = GroupedRmsNorm::new(
            weights.norm_key,
            hidden,
            epsilon,
            ScaleConvention::Effective,
        )?;
        let norm_query = GroupedRmsNorm::new(
            weights.norm_query,
            hidden,
            epsilon,
            ScaleConvention::Effective,
        )?;
        let norm_conv = GroupedRmsNorm::new(
            weights.norm_conv,
            hidden,
            epsilon,
            ScaleConvention::Effective,
        )?;
        let convolution = CausalDepthwiseConv::new(
            weights.convolution,
            None,
            DataType::Float32,
            ShortConvActivation::Silu,
            lookup.history_length() + 1,
        )?;
        Ok(Self {
            lookup,
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            convolution,
            streams,
            hidden,
            width,
        })
    }
    pub fn stream_count(&self) -> usize {
        self.streams
    }
    pub fn hidden_width(&self) -> usize {
        self.hidden
    }
    pub fn token_history_width(&self) -> usize {
        self.lookup.history_length()
    }
    pub fn convolution_history_width(&self) -> usize {
        self.convolution.history_width()
    }
}
impl Module for ConditionedNGram {
    type Inputs = ConditionedNGramInputs;
    type Outputs = ConditionedNGramOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Self::Inputs) -> Result<Self::Outputs> {
        self.forward_with_valid_tokens(op, input, None)
    }
}
impl ConditionedNGram {
    pub(crate) fn forward_with_valid_tokens(
        &self,
        op: &mut OpBuilder<'_>,
        input: ConditionedNGramInputs,
        valid_tokens: Option<&Value>,
    ) -> Result<ConditionedNGramOutputs> {
        let hyper = op.type_info(&input.hyper)?.cloned();
        let ids = op.type_info(&input.token_ids)?.cloned();
        let tokens = op.type_info(&input.token_history)?.cloned();
        let conv = op.type_info(&input.convolution_history)?.cloned();
        let (Some(hyper), Some(ids), Some(tokens), Some(conv)) = (hyper, ids, tokens, conv) else {
            return Err(invalid(
                "conditioned n-gram needs actual rank/type contracts for all four inputs",
            ));
        };
        if hyper.dtype != DataType::Float32
            || hyper.rank() != 3
            || hyper.shape[2].as_const() != Some(self.width as i64)
            || ids.dtype != DataType::Int64
            || ids.rank() != 2
            || ids.shape != hyper.shape[..2]
            || tokens.dtype != DataType::Int64
            || tokens.rank() != 2
            || tokens.shape[0] != hyper.shape[0]
            || tokens.shape[1].as_const() != Some(self.token_history_width() as i64)
            || conv.dtype != DataType::Float32
            || conv.rank() != 3
            || conv.shape[0] != hyper.shape[0]
            || conv.shape[1].as_const() != Some(self.width as i64)
            || conv.shape[2].as_const() != Some(self.convolution_history_width() as i64)
        {
            return Err(invalid(
                "conditioned n-gram expects F32 hyper[B,T,streams*hidden], Int64 ids[B,T]/raw token history[B,N-1], and F32 raw conv history[B,streams*hidden,(K-1)*N]; supply the actual task state, initially EOS/zero seeded",
            ));
        }
        let lexical = self.lookup.forward(
            op,
            NGramInputs {
                token_ids: input.token_ids.clone(),
                past_tokens: input.token_history.clone(),
            },
        )?;
        let token_history = if let Some(vt) = valid_tokens {
            let combined = op.onnx(
                "Concat",
                &[(&input.token_history).into(), (&input.token_ids).into()],
                &[("axis", Attribute::Int(1))],
            )?;
            let offsets: Vec<i64> = (0..self.token_history_width() as i64).collect();
            let indices = op.onnx("Add", &[vt.into(), Input::Ints(&offsets)], &[])?;
            let indices = op.onnx("Unsqueeze", &[(&indices).into(), Input::Ints(&[0])], &[])?;
            op.onnx(
                "GatherElements",
                &[(&combined).into(), (&indices).into()],
                &[("axis", Attribute::Int(1))],
            )?
        } else {
            lexical.present_tokens
        };
        let keys = self.key.forward(op, lexical.embeddings.clone())?;
        let keys = self.norm_key.forward(op, keys)?;
        let query = self.norm_query.forward(op, input.hyper)?;
        let split = [0, 0, self.streams as i64, self.hidden as i64];
        let keys = op.reshape_to(&keys, &split)?;
        let query = op.reshape_to(&query, &split)?;
        let dot = op.mul(&keys, &query)?;
        let dot = op.onnx(
            "ReduceSum",
            &[(&dot).into(), Input::Ints(&[-1])],
            &[("keepdims", Attribute::Int(1))],
        )?;
        let dot = op.onnx(
            "Div",
            &[(&dot).into(), Input::F32((self.hidden as f32).sqrt())],
            &[],
        )?;
        let sign = op.unary("Sign", &dot)?;
        let absolute = op.unary("Abs", &dot)?;
        let bounded = op.onnx("Max", &[(&absolute).into(), Input::F32(1e-6)], &[])?;
        let root = op.unary("Sqrt", &bounded)?;
        let signed_root = op.mul(&root, &sign)?;
        let gate = op.unary("Sigmoid", &signed_root)?;
        let values = self.value.forward(op, lexical.embeddings)?;
        let values = op.onnx("Unsqueeze", &[(&values).into(), Input::Ints(&[-2])], &[])?;
        let raw = op.mul(&gate, &values)?;
        let raw = op.reshape_to(&raw, &[0, 0, self.width as i64])?;
        let normalized = self.norm_conv.forward(op, raw.clone())?;
        let channels_first = op.transpose(&normalized, &[0, 2, 1])?;
        let conv = self.convolution.forward(
            op,
            ShortConvInputs {
                input: channels_first.clone(),
                past: Some(input.convolution_history.clone()),
            },
        )?;
        let convolution_history = if let Some(vt) = valid_tokens {
            let combined = op.onnx(
                "Concat",
                &[
                    (&input.convolution_history).into(),
                    (&channels_first).into(),
                ],
                &[("axis", Attribute::Int(2))],
            )?;
            let offsets: Vec<i64> = (0..self.convolution_history_width() as i64).collect();
            let indices = op.onnx("Add", &[vt.into(), Input::Ints(&offsets)], &[])?;
            op.onnx(
                "Gather",
                &[(&combined).into(), (&indices).into()],
                &[("axis", Attribute::Int(2))],
            )?
        } else {
            conv.present
        };
        let conv_output = op.transpose(&conv.output, &[0, 2, 1])?;
        let additive = op.add(&raw, &conv_output)?;
        Ok(ConditionedNGramOutputs {
            additive,
            token_history,
            convolution_history,
            raw_conv_in: normalized,
        })
    }
}
