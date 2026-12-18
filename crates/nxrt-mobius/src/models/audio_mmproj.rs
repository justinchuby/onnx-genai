//! Stateless Audio Encoder + Multimodal Projector builder for GGUF audio sidecars
//! (`whisper`, `ultravox`, `qwen2a`, `qwen3a`, `gemma4a`, `voxtral`, `conformer`,
//! `parakeet`, `granite_speech`, `cohere_asr_v2`, `higgs_audio`, `meralion`,
//! `musicflamingo`, `lfm2a`, `mimo_audio`, `glma`, `vibevoice_asr`, etc.).
//!
//! Accepts `[1, n_mel, frames]` log-mel spectrograms and produces `[audio_tokens, projected_width]`
//! embeddings ready for zero-copy splicing into any `InputsEmbeds` decoder.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{GraphArtifact, LinearWeights, TensorBinding},
    models::clip::{AttentionWeights, FfnWeights, NormKind, NormWeights},
    nn::{self, Activation, LayerNorm, Linear, Mlp, RmsNorm},
};
use nxrt_ir::{Attribute, DataType};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub enum AudioStem {
    /// Whisper-style 2-layer Conv1D stem (stride 1 + stride 2, pad 1, GELU-Erf).
    WhisperConv1d {
        conv1_weight: String,
        conv1_bias: Option<String>,
        conv2_weight: String,
        conv2_bias: Option<String>,
    },
    /// Conformer / Parakeet / Qwen3A / Gemma4A Conv2D subsampling stack + output linear.
    Conv2dSubsample {
        /// `(weight_key, bias_key, stride, optional_activation)` for each Conv2D layer.
        /// Depthwise stages in Conformer/Parakeet use `None` (identity before pointwise conv).
        convs: Vec<(String, Option<String>, usize, Option<Activation>)>,
        out_proj: LinearWeights,
        /// Optional fixed frame chunk size (e.g. `Some(100)` for Qwen3-Audio) so Conv2D
        /// subsampling and positional embeddings reset independently at each chunk boundary.
        chunk_size: Option<usize>,
    },
    /// Direct frame-wise linear projection from `[1, n_mel, frames]` -> `[1, frames, hidden]`.
    LinearStem { proj: LinearWeights },
}

#[derive(Clone, Debug)]
pub struct AudioLayerWeights {
    pub norm1: NormWeights,
    pub attention: AttentionWeights,
    pub attention_output: LinearWeights,
    pub norm2: NormWeights,
    pub ffn: FfnWeights,
    /// Optional Conformer macaron first half-step FFN (`0.5 * ffn1(norm(x))`).
    pub macaron_norm: Option<NormWeights>,
    pub macaron_ffn: Option<FfnWeights>,
    /// Optional Conformer depthwise Conv1D module (`pw1(GLU) -> dw_conv -> norm -> SiLU -> pw2`).
    pub conv_norm: Option<NormWeights>,
    pub conv_pw1: Option<LinearWeights>,
    pub conv_dw_weight: Option<String>,
    pub conv_dw_bias: Option<String>,
    pub conv_pw2: Option<LinearWeights>,
    pub final_norm: Option<NormWeights>,
}

#[derive(Clone, Debug)]
pub enum AudioProjector {
    /// Single linear projection (Qwen2A, Gemma4A, Conformer linear).
    SingleLinear {
        stack_factor: usize,
        norm: Option<NormWeights>,
        projection: LinearWeights,
    },
    /// Two-layer MLP with optional frame stacking, optional depthwise Conv1D downsample, and optional pre-norm.
    /// Covers Voxtral, Qwen3A, Music-Flamingo, Higgs-Audio, LFM2A, Parakeet, Granite-Speech,
    /// Cohere-ASR-V2, MiMo-Audio, GLM-Audio, VibeVoice-ASR.
    TwoLayerMlp {
        stack_factor: usize,
        downsample_conv_w: Option<String>,
        downsample_conv_b: Option<String>,
        pre_norm: Option<NormWeights>,
        first: LinearWeights,
        second: LinearWeights,
        activation: Activation,
    },
    /// Ultravox projector: StackAudioFrames -> RMSNorm -> Linear1 -> SwiGLU(swapped) -> RMSNorm -> Linear2.
    Ultravox {
        stack_factor: usize,
        pre_norm: NormWeights,
        first: LinearWeights,
        mid_norm: NormWeights,
        second: LinearWeights,
        swapped: bool,
    },
    /// MeraLion projector: Stack -> LN -> Linear0(SiLU) -> GateLinear(GLU) -> Linear2.
    MeraLion {
        stack_factor: usize,
        pre_norm: NormWeights,
        first: LinearWeights,
        gate_up: LinearWeights,
        second: LinearWeights,
    },
}

#[derive(Clone, Debug)]
pub struct AudioMmprojDefinition {
    pub n_mel: usize,
    pub hidden: usize,
    pub heads: usize,
    pub epsilon: f32,
    pub projector_epsilon: f32,
    pub stem: AudioStem,
    pub position_embedding: Option<String>,
    pub rope_theta: Option<f32>,
    pub post_norm: Option<NormWeights>,
    pub layers: Vec<AudioLayerWeights>,
    /// Apply a width-two, stride-two temporal average pool before final norm.
    pub average_pool_before_post_norm: bool,
    pub projector: AudioProjector,
    pub declared_projection: Option<usize>,
    pub tensors: BTreeMap<String, TensorBinding>,
    /// Prefixes belonging to another modality in a shared container (e.g. `v.` when
    /// `has_vision_encoder = true`). Unconsumed audio tensors fail closed.
    pub allowed_extra_prefixes: Vec<String>,
}

pub struct ResolvedAudioMmproj {
    definition: AudioMmprojDefinition,
    projected: usize,
}

pub struct BuiltAudioMmproj {
    pub artifact: GraphArtifact,
    pub n_mel: usize,
    pub projected_width: usize,
    pub executed_layers: usize,
}

fn bad(field: &str, message: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("AudioMmproj {field}: {message}"))
}
fn require(field: &str, ok: bool, message: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(bad(field, message)) }
}
fn shape<'a>(d: &'a AudioMmprojDefinition, key: &str) -> Result<&'a [usize]> {
    d.tensors
        .get(key)
        .map(|t| t.logical_shape.as_slice())
        .ok_or_else(|| bad(key, "missing required audio semantic weight"))
}
fn validate_norm(
    d: &AudioMmprojDefinition,
    n: &NormWeights,
    width: usize,
    used: &mut BTreeSet<String>,
) -> Result<()> {
    require(
        &n.scale,
        shape(d, &n.scale)? == [width],
        "audio norm scale width mismatch",
    )?;
    used.insert(n.scale.clone());
    if let Some(bias) = &n.bias {
        require(
            bias,
            shape(d, bias)? == [width],
            "audio norm bias width mismatch",
        )?;
        used.insert(bias.clone());
    }
    Ok(())
}
fn validate_linear(
    d: &AudioMmprojDefinition,
    w: &LinearWeights,
    used: &mut BTreeSet<String>,
) -> Result<(usize, usize)> {
    let dims = shape(d, &w.weight)?;
    require(
        &w.weight,
        dims.len() == 2,
        "audio affine weight must be rank-2 [output, input]",
    )?;
    used.insert(w.weight.clone());
    if let Some(bias) = &w.bias {
        require(
            bias,
            shape(d, bias)? == [dims[0]],
            "audio linear bias length mismatch",
        )?;
        used.insert(bias.clone());
    }
    Ok((dims[0], dims[1]))
}

fn conv2d_out_extent(
    in_len: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    field: &str,
) -> Result<usize> {
    require(
        field,
        kernel > 0 && stride > 0,
        "conv2d kernel and stride must be positive",
    )?;
    let padded = in_len
        .checked_add(
            pad.checked_mul(2)
                .ok_or_else(|| bad(field, "conv2d pad overflow"))?,
        )
        .ok_or_else(|| bad(field, "conv2d padded extent overflow"))?;
    let numer = padded.checked_sub(kernel).ok_or_else(|| {
        bad(
            field,
            &format!("conv2d kernel {kernel} exceeds padded extent {padded}"),
        )
    })?;
    Ok(numer / stride + 1)
}

pub fn resolve(
    d: AudioMmprojDefinition,
    max_layers: usize,
    max_tensors: usize,
) -> Result<ResolvedAudioMmproj> {
    require(
        "layers",
        !d.layers.is_empty() && d.layers.len() <= max_layers,
        "audio encoder block count must be positive and within bounds",
    )?;
    require(
        "tensors",
        d.tensors.len() <= max_tensors,
        "audio tensor inventory exceeds construction bound",
    )?;
    require(
        "geometry",
        d.n_mel > 0 && d.hidden > 0 && d.heads > 0 && d.hidden.is_multiple_of(d.heads),
        "audio n_mel/hidden/heads must be positive with hidden divisible by heads",
    )?;
    require(
        "epsilon",
        d.epsilon.is_finite()
            && d.epsilon > 0.
            && d.projector_epsilon.is_finite()
            && d.projector_epsilon > 0.,
        "audio norm epsilon must be finite and positive",
    )?;
    for (key, t) in &d.tensors {
        require(
            key,
            key == &t.name,
            "initializer binding key and actual source name differ",
        )?;
        if t.packed_format.is_none() {
            require(
                key,
                t.logical_shape == t.storage_shape,
                "unpacked audio tensor storage/logical shape mismatch",
            )?;
            require(
                key,
                matches!(
                    t.storage_dtype,
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16
                ),
                "unpacked audio weights must have floating storage",
            )?;
        }
    }

    let mut used = BTreeSet::new();
    match &d.stem {
        AudioStem::WhisperConv1d {
            conv1_weight,
            conv1_bias,
            conv2_weight,
            conv2_bias,
        } => {
            let s1 = shape(&d, conv1_weight)?;
            let s2 = shape(&d, conv2_weight)?;
            require(
                conv1_weight,
                s1.len() == 3 && s1[1] == d.n_mel && s1[0] == d.hidden,
                "whisper conv1d.0 must be [hidden, n_mel, k]",
            )?;
            require(
                conv2_weight,
                s2.len() == 3 && s2[1] == d.hidden && s2[0] == d.hidden,
                "whisper conv1d.1 must be [hidden, hidden, k]",
            )?;
            used.insert(conv1_weight.clone());
            used.insert(conv2_weight.clone());
            if let Some(b) = conv1_bias {
                let dims = shape(&d, b)?;
                require(
                    b,
                    dims == [d.hidden] || dims == [d.hidden, 1],
                    "first stem convolution bias must be [hidden] or [hidden, 1]",
                )?;
                used.insert(b.clone());
            }
            if let Some(b) = conv2_bias {
                let dims = shape(&d, b)?;
                require(
                    b,
                    dims == [d.hidden] || dims == [d.hidden, 1],
                    "second stem convolution bias must be [hidden] or [hidden, 1]",
                )?;
                used.insert(b.clone());
            }
        }
        AudioStem::Conv2dSubsample {
            convs,
            out_proj,
            chunk_size,
        } => {
            require(
                "stem.convs",
                !convs.is_empty(),
                "conv2d stem must be nonempty",
            )?;
            if let Some(cs) = *chunk_size {
                require(
                    "stem.chunk_size",
                    cs > 0,
                    "conv2d chunk_size must be positive",
                )?;
            }
            let mut cur_freq = d.n_mel;
            let mut cur_chunk_t = chunk_size.unwrap_or(0);
            let mut cur_c = 1usize;
            for (w, b, stride, _) in convs {
                let s = shape(&d, w)?;
                require(
                    w,
                    s.len() == 4 && s[2] > 0 && s[3] > 0 && (s[1] == cur_c || s[1] == 1),
                    "conv2d stem weight must be [out_c, in_c_or_1, kh>0, kw>0]",
                )?;
                used.insert(w.clone());
                if let Some(bk) = b {
                    require(bk, shape(&d, bk)? == [s[0]], "conv2d stem bias mismatch")?;
                    used.insert(bk.clone());
                }
                cur_c = s[0];
                let st = (*stride).max(1);
                let pad_h = (s[2] - 1) / 2;
                let pad_w = (s[3] - 1) / 2;
                cur_freq = conv2d_out_extent(cur_freq, s[2], st, pad_h, w)?;
                if chunk_size.is_some() {
                    cur_chunk_t = conv2d_out_extent(cur_chunk_t, s[3], st, pad_w, w)?;
                }
            }
            if chunk_size.is_some() {
                require(
                    "stem.chunk_size",
                    cur_chunk_t > 0,
                    "chunked conv2d subsampling produced zero output frames per chunk",
                )?;
            }
            let (po, pi) = validate_linear(&d, out_proj, &mut used)?;
            let expected_in = cur_c
                .checked_mul(cur_freq)
                .ok_or_else(|| bad(&out_proj.weight, "conv2d flattened width overflow"))?;
            require(
                &out_proj.weight,
                po == d.hidden && pi == expected_in,
                &format!(
                    "conv2d out_proj expected [{}, {}], got [{po}, {pi}]",
                    d.hidden, expected_in
                ),
            )?;
        }
        AudioStem::LinearStem { proj } => {
            require(
                &proj.weight,
                validate_linear(&d, proj, &mut used)? == (d.hidden, d.n_mel),
                "linear audio stem must be [hidden, n_mel]",
            )?;
        }
    }

    if let Some(pos) = &d.position_embedding {
        let ps = shape(&d, pos)?;
        require(
            pos,
            ps.len() == 2 && ps[1] == d.hidden,
            "audio position embedding must be [max_pos, hidden]",
        )?;
        used.insert(pos.clone());
    }
    if let Some(post) = &d.post_norm {
        validate_norm(&d, post, d.hidden, &mut used)?;
    }

    for layer in &d.layers {
        validate_norm(&d, &layer.norm1, d.hidden, &mut used)?;
        validate_norm(&d, &layer.norm2, d.hidden, &mut used)?;
        match &layer.attention {
            AttentionWeights::Separate { query, key, value } => {
                for w in [query, key, value] {
                    require(
                        &w.weight,
                        validate_linear(&d, w, &mut used)? == (d.hidden, d.hidden),
                        "audio attention projection mismatch",
                    )?;
                }
            }
            AttentionWeights::Fused { qkv } => {
                require(
                    &qkv.weight,
                    validate_linear(&d, qkv, &mut used)? == (3 * d.hidden, d.hidden),
                    "audio fused QKV weight mismatch",
                )?;
            }
        }
        require(
            &layer.attention_output.weight,
            validate_linear(&d, &layer.attention_output, &mut used)? == (d.hidden, d.hidden),
            "audio attention output projection mismatch",
        )?;
        validate_ffn(&d, &layer.ffn, d.hidden, &mut used)?;
        if let Some(mn) = &layer.macaron_norm {
            validate_norm(&d, mn, d.hidden, &mut used)?;
        }
        if let Some(mf) = &layer.macaron_ffn {
            validate_ffn(&d, mf, d.hidden, &mut used)?;
        }
        if let Some(cn) = &layer.conv_norm {
            validate_norm(&d, cn, d.hidden, &mut used)?;
        }
        if let Some(pw1) = &layer.conv_pw1 {
            require(
                &pw1.weight,
                validate_linear(&d, pw1, &mut used)? == (2 * d.hidden, d.hidden),
                "conformer conv pw1 mismatch",
            )?;
        }
        if let Some(dw) = &layer.conv_dw_weight {
            let s = shape(&d, dw)?;
            require(
                dw,
                s.len() == 3 && s[0] == d.hidden && s[1] == 1,
                "conformer depthwise conv must be [hidden, 1, k]",
            )?;
            used.insert(dw.clone());
        }
        if let Some(db) = &layer.conv_dw_bias {
            require(
                db,
                shape(&d, db)? == [d.hidden],
                "conformer dw bias mismatch",
            )?;
            used.insert(db.clone());
        }
        if let Some(pw2) = &layer.conv_pw2 {
            require(
                &pw2.weight,
                validate_linear(&d, pw2, &mut used)? == (d.hidden, d.hidden),
                "conformer conv pw2 mismatch",
            )?;
        }
        if let Some(fnorm) = &layer.final_norm {
            validate_norm(&d, fnorm, d.hidden, &mut used)?;
        }
    }

    let projected = match &d.projector {
        AudioProjector::SingleLinear {
            stack_factor,
            norm,
            projection,
        } => {
            let k = (*stack_factor).max(1);
            let in_w = d.hidden * k;
            if let Some(n) = norm {
                validate_norm(&d, n, in_w, &mut used)?;
            }
            let (po, pi) = validate_linear(&d, projection, &mut used)?;
            require(
                &projection.weight,
                pi == in_w,
                "audio linear projector input mismatch",
            )?;
            po
        }
        AudioProjector::TwoLayerMlp {
            stack_factor,
            downsample_conv_w,
            downsample_conv_b,
            pre_norm,
            first,
            second,
            ..
        } => {
            let k = (*stack_factor).max(1);
            let in_w = d.hidden * k;
            if let Some(cw) = downsample_conv_w {
                let s = shape(&d, cw)?;
                require(
                    cw,
                    s.len() == 3 && s[0] == in_w && (s[1] == 1 || s[1] == in_w),
                    "audio downsample conv must be [in_w, 1_or_in_w, k]",
                )?;
                used.insert(cw.clone());
            }
            if let Some(cb) = downsample_conv_b {
                require(
                    cb,
                    shape(&d, cb)? == [in_w],
                    "audio downsample conv bias mismatch",
                )?;
                used.insert(cb.clone());
            }
            if let Some(pn) = pre_norm {
                validate_norm(&d, pn, in_w, &mut used)?;
            }
            let (mid, in1) = validate_linear(&d, first, &mut used)?;
            let (proj, in2) = validate_linear(&d, second, &mut used)?;
            require(
                "audio.projector",
                in1 == in_w && mid == in2,
                "audio two-layer MLP projector width mismatch",
            )?;
            proj
        }
        AudioProjector::Ultravox {
            stack_factor,
            pre_norm,
            first,
            mid_norm,
            second,
            ..
        } => {
            let k = (*stack_factor).max(1);
            let in_w = d.hidden * k;
            validate_norm(&d, pre_norm, in_w, &mut used)?;
            let (f_out, f_in) = validate_linear(&d, first, &mut used)?;
            require(
                &first.weight,
                f_in == in_w && f_out.is_multiple_of(2),
                "ultravox first linear must have even SwiGLU output width",
            )?;
            let mid_w = f_out / 2;
            validate_norm(&d, mid_norm, mid_w, &mut used)?;
            let (proj, s_in) = validate_linear(&d, second, &mut used)?;
            require(
                &second.weight,
                s_in == mid_w,
                "ultravox second linear input mismatch",
            )?;
            proj
        }
        AudioProjector::MeraLion {
            stack_factor,
            pre_norm,
            first,
            gate_up,
            second,
        } => {
            let k = (*stack_factor).max(1);
            let in_w = d.hidden * k;
            validate_norm(&d, pre_norm, in_w, &mut used)?;
            let (m1, in1) = validate_linear(&d, first, &mut used)?;
            let (g_out, g_in) = validate_linear(&d, gate_up, &mut used)?;
            let (proj, s_in) = validate_linear(&d, second, &mut used)?;
            require(
                "meralion.projector",
                in1 == in_w && g_in == m1 && g_out == 2 * s_in,
                "meralion projector geometry mismatch",
            )?;
            proj
        }
    };

    require(
        "declared_projection",
        d.declared_projection.is_none_or(|n| n == projected),
        "audio projected width differs from declared projection_dim",
    )?;
    for key in d.tensors.keys() {
        let allowed_extra = d
            .allowed_extra_prefixes
            .iter()
            .any(|prefix| key.starts_with(prefix) && !key.starts_with("mm.a."));
        require(
            key,
            used.contains(key) || allowed_extra,
            "source tensor is not declared by this audio mmproj topology",
        )?;
    }

    Ok(ResolvedAudioMmproj {
        definition: d,
        projected,
    })
}

fn validate_ffn(
    d: &AudioMmprojDefinition,
    ffn: &FfnWeights,
    hidden: usize,
    used: &mut BTreeSet<String>,
) -> Result<()> {
    match ffn {
        FfnWeights::TwoLayer { up, down, .. } => {
            let (fo, fi) = validate_linear(d, up, used)?;
            let (do_, di) = validate_linear(d, down, used)?;
            require(
                &up.weight,
                fi == hidden && do_ == hidden && fo == di,
                "audio FFN geometry mismatch",
            )
        }
        FfnWeights::Gated { gate, up, down, .. } => {
            let (go, gi) = validate_linear(d, gate, used)?;
            let (uo, ui) = validate_linear(d, up, used)?;
            let (do_, di) = validate_linear(d, down, used)?;
            require(
                &gate.weight,
                gi == hidden && ui == hidden && do_ == hidden && go == uo && go == di,
                "audio gated FFN geometry mismatch",
            )
        }
    }
}

fn param(d: &AudioMmprojDefinition, key: &str) -> Result<Parameter> {
    d.tensors
        .get(key)
        .cloned()
        .map(Parameter::new)
        .ok_or_else(|| bad(key, "validated audio parameter binding absent"))
}
fn whisper_conv_bias(
    op: &mut OpBuilder<'_>,
    d: &AudioMmprojDefinition,
    key: &str,
) -> Result<Value> {
    let bias = nn::read_parameter(op, &param(d, key)?, DataType::Float32)?;
    if shape(d, key)?.len() == 2 {
        op.reshape_to(&bias, &[d.hidden as i64])
    } else {
        Ok(bias)
    }
}

fn linear_mod(d: &AudioMmprojDefinition, w: &LinearWeights) -> Result<Linear> {
    Linear::new(
        param(d, &w.weight)?,
        w.bias.as_ref().map(|b| param(d, b)).transpose()?,
        DataType::Float32,
    )
}

#[derive(Clone)]
enum AudioNorm {
    Layer(LayerNorm),
    Rms(RmsNorm),
}
impl AudioNorm {
    fn new(d: &AudioMmprojDefinition, w: &NormWeights, eps: f32) -> Result<Self> {
        let scale = param(d, &w.scale)?;
        match w.kind {
            NormKind::LayerNorm => {
                let bias = w.bias.as_ref().map(|b| param(d, b)).transpose()?;
                Ok(Self::Layer(LayerNorm::new(
                    scale,
                    bias,
                    eps,
                    DataType::Float32,
                )?))
            }
            NormKind::RmsNorm => Ok(Self::Rms(RmsNorm::new(scale, eps, DataType::Float32)?)),
        }
    }
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        match self {
            Self::Layer(l) => l.forward(op, input),
            Self::Rms(r) => r.forward(op, input),
        }
    }
}

#[derive(Clone)]
enum AudioFfnMod {
    TwoLayer(Mlp),
    Gated {
        gate: Linear,
        up: Linear,
        down: Linear,
        activation: Activation,
    },
}
impl AudioFfnMod {
    fn new(d: &AudioMmprojDefinition, ffn: &FfnWeights) -> Result<Self> {
        match ffn {
            FfnWeights::TwoLayer {
                up,
                down,
                activation,
            } => Ok(Self::TwoLayer(Mlp::new(
                linear_mod(d, up)?,
                linear_mod(d, down)?,
                *activation,
            )?)),
            FfnWeights::Gated {
                gate,
                up,
                down,
                activation,
            } => Ok(Self::Gated {
                gate: linear_mod(d, gate)?,
                up: linear_mod(d, up)?,
                down: linear_mod(d, down)?,
                activation: *activation,
            }),
        }
    }
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        match self {
            Self::TwoLayer(mlp) => mlp.forward(op, input),
            Self::Gated {
                gate,
                up,
                down,
                activation,
            } => {
                let g_raw = gate.forward(op, input.clone())?;
                let g = activation.forward(op, g_raw)?;
                let u = up.forward(op, input)?;
                let gu = op.mul(&g, &u)?;
                down.forward(op, gu)
            }
        }
    }
}

fn stack_audio_frames(
    op: &mut OpBuilder<'_>,
    x: Value,
    stack_factor: usize,
    hidden: i64,
) -> Result<Value> {
    if stack_factor <= 1 {
        return Ok(x);
    }
    let k = stack_factor as i64;
    let x_shape = op.shape(&x)?;
    let t_1d = op.onnx(
        "Slice",
        &[
            Input::Value(&x_shape),
            Input::Ints(&[1]),
            Input::Ints(&[2]),
            Input::Ints(&[0]),
        ],
        &[],
    )?;
    // Right-pad time axis so T % k == 0: rem = T % k; pad = (k - rem) % k.
    let rem = op.onnx("Mod", &[Input::Value(&t_1d), Input::Ints(&[k])], &[])?;
    let k_const = op.constant(&nxrt_ir::TensorData::from_raw(
        DataType::Int64,
        vec![1],
        k.to_le_bytes().to_vec(),
    ))?;
    let diff = op.sub(&k_const, &rem)?;
    let pad_t = op.onnx("Mod", &[Input::Value(&diff), Input::Ints(&[k])], &[])?;
    let pads = op.onnx(
        "Concat",
        &[
            Input::Ints(&[0, 0, 0, 0]),
            Input::Value(&pad_t),
            Input::Ints(&[0]),
        ],
        &[("axis", Attribute::Int(0))],
    )?;
    let padded = op.onnx("Pad", &[Input::Value(&x), Input::Value(&pads)], &[])?;
    op.reshape_to(&padded, &[0, -1, k * hidden])
}

fn apply_1d_rope(
    op: &mut OpBuilder<'_>,
    x: &Value,
    cos: &Value,
    sin: &Value,
    head_dim: i64,
) -> Result<Value> {
    let half = head_dim / 2;
    let x1 = op.onnx(
        "Slice",
        &[
            Input::Value(x),
            Input::Ints(&[0]),
            Input::Ints(&[half]),
            Input::Ints(&[3]),
        ],
        &[],
    )?;
    let x2 = op.onnx(
        "Slice",
        &[
            Input::Value(x),
            Input::Ints(&[half]),
            Input::Ints(&[head_dim]),
            Input::Ints(&[3]),
        ],
        &[],
    )?;
    let a = op.mul(&x1, cos)?;
    let b = op.mul(&x2, sin)?;
    let r1 = op.sub(&a, &b)?;
    let c = op.mul(&x2, cos)?;
    let d = op.mul(&x1, sin)?;
    let r2 = op.add(&c, &d)?;
    op.onnx(
        "Concat",
        &[Input::Value(&r1), Input::Value(&r2)],
        &[("axis", Attribute::Int(-1))],
    )
}

#[derive(Clone)]
pub struct AudioMmprojModel {
    def: AudioMmprojDefinition,
    projected: usize,
}

impl AudioMmprojModel {
    pub fn new(r: ResolvedAudioMmproj) -> Self {
        Self {
            def: r.definition,
            projected: r.projected,
        }
    }

    pub fn build(&self, limits: Limits) -> Result<BuiltAudioMmproj> {
        self.build_with_frames(limits, None)
    }

    pub(crate) fn build_with_frames(
        &self,
        limits: Limits,
        mel_frames: Option<usize>,
    ) -> Result<BuiltAudioMmproj> {
        require(
            "node bound",
            limits.max_nodes > 0,
            "audio graph expansion bound must be positive",
        )?;
        let d = &self.def;
        let hidden = d.hidden as i64;
        let heads = d.heads as i64;
        let head_dim = (d.hidden / d.heads) as i64;
        let kq_scale = 1.0f32 / (head_dim as f32).sqrt();

        let mut graph = GraphBuilder::new(limits);
        let frames_dim = match mel_frames {
            Some(frames) => frames.into(),
            None => graph.symbol("frames")?,
        };
        let input = graph.input(
            "input_features",
            DataType::Float32,
            vec![1.into(), d.n_mel.into(), frames_dim],
        )?;

        let mut x = graph.ops().with_scope("audio/stem", |op| match &d.stem {
            AudioStem::WhisperConv1d {
                conv1_weight,
                conv1_bias,
                conv2_weight,
                conv2_bias,
            } => {
                let w1 = nn::read_parameter(op, &param(d, conv1_weight)?, DataType::Float32)?;
                let b1 = conv1_bias
                    .as_ref()
                    .map(|key| whisper_conv_bias(op, d, key))
                    .transpose()?;
                let k1 = shape(d, conv1_weight)?[2] as i64;
                let p1 = (k1 - 1) / 2;
                let h1 = op.onnx(
                    "Conv",
                    &[
                        Input::Value(&input),
                        Input::Value(&w1),
                        b1.as_ref().map_or(Input::Missing, Input::Value),
                    ],
                    &[
                        ("strides", Attribute::Ints(vec![1])),
                        ("pads", Attribute::Ints(vec![p1, p1])),
                    ],
                )?;
                let h1 = Activation::GeluErf.forward(op, h1)?;
                let w2 = nn::read_parameter(op, &param(d, conv2_weight)?, DataType::Float32)?;
                let b2 = conv2_bias
                    .as_ref()
                    .map(|key| whisper_conv_bias(op, d, key))
                    .transpose()?;
                let k2 = shape(d, conv2_weight)?[2] as i64;
                let p2 = (k2 - 1) / 2;
                let h2 = op.onnx(
                    "Conv",
                    &[
                        Input::Value(&h1),
                        Input::Value(&w2),
                        b2.as_ref().map_or(Input::Missing, Input::Value),
                    ],
                    &[
                        ("strides", Attribute::Ints(vec![2])),
                        ("pads", Attribute::Ints(vec![p2, p2])),
                    ],
                )?;
                let h2 = Activation::GeluErf.forward(op, h2)?;
                op.transpose(&h2, &[0, 2, 1])
            }
            AudioStem::Conv2dSubsample {
                convs,
                out_proj,
                chunk_size,
            } => {
                let mut cur_c = 1usize;
                let mut cur_freq = d.n_mel;
                let mut cur = if let Some(cs) = *chunk_size {
                    // Pad time axis right to a multiple of `chunk_size` and reshape to
                    // `[n_chunks, 1, n_mel, chunk_size]` so each chunk convolves independently
                    // (matching Qwen3-Audio's 100-frame chunked Conv2D stem).
                    let cs_i64 = cs as i64;
                    let inp_shape = op.shape(&input)?;
                    let t_1d = op.onnx(
                        "Slice",
                        &[
                            Input::Value(&inp_shape),
                            Input::Ints(&[2]),
                            Input::Ints(&[3]),
                            Input::Ints(&[0]),
                        ],
                        &[],
                    )?;
                    let rem =
                        op.onnx("Mod", &[Input::Value(&t_1d), Input::Ints(&[cs_i64])], &[])?;
                    let cs_const = op.constant(&nxrt_ir::TensorData::from_raw(
                        DataType::Int64,
                        vec![1],
                        cs_i64.to_le_bytes().to_vec(),
                    ))?;
                    let diff = op.sub(&cs_const, &rem)?;
                    let pad_t =
                        op.onnx("Mod", &[Input::Value(&diff), Input::Ints(&[cs_i64])], &[])?;
                    let pads = op.onnx(
                        "Concat",
                        &[Input::Ints(&[0, 0, 0, 0, 0]), Input::Value(&pad_t)],
                        &[("axis", Attribute::Int(0))],
                    )?;
                    let padded =
                        op.onnx("Pad", &[Input::Value(&input), Input::Value(&pads)], &[])?;
                    // [1, n_mel, n_chunks * cs] -> [1, n_mel, n_chunks, cs] -> [n_chunks, 1, n_mel, cs]
                    let chunked = op.reshape_to(&padded, &[1, d.n_mel as i64, -1, cs_i64])?;
                    op.transpose(&chunked, &[2, 0, 1, 3])?
                } else {
                    op.onnx("Unsqueeze", &[Input::Value(&input), Input::Ints(&[1])], &[])?
                };
                for (w_key, b_key, stride, act) in convs {
                    let s = shape(d, w_key)?;
                    let w = nn::read_parameter(op, &param(d, w_key)?, DataType::Float32)?;
                    let b = b_key
                        .as_ref()
                        .map(|k| nn::read_parameter(op, &param(d, k)?, DataType::Float32))
                        .transpose()?;
                    let st = (*stride).max(1) as i64;
                    let pad_h = ((s[2] - 1) / 2) as i64;
                    let pad_w = ((s[3] - 1) / 2) as i64;
                    let group = if s[1] == 1 && cur_c > 1 {
                        cur_c as i64
                    } else {
                        1
                    };
                    cur = op.onnx(
                        "Conv",
                        &[
                            Input::Value(&cur),
                            Input::Value(&w),
                            b.as_ref().map_or(Input::Missing, Input::Value),
                        ],
                        &[
                            ("strides", Attribute::Ints(vec![st, st])),
                            ("pads", Attribute::Ints(vec![pad_h, pad_w, pad_h, pad_w])),
                            ("group", Attribute::Int(group)),
                        ],
                    )?;
                    if let Some(activation) = act {
                        cur = activation.forward(op, cur)?;
                    }
                    cur_c = s[0];
                    cur_freq =
                        conv2d_out_extent(cur_freq, s[2], (*stride).max(1), pad_h as usize, w_key)?;
                }
                // [B_chunks, C, F', T_chunk] -> [1, B_chunks * T_chunk, C * F']
                let cur = op.transpose(&cur, &[0, 3, 1, 2])?;
                let flat = op.reshape_to(&cur, &[1, -1, (cur_c * cur_freq) as i64])?;
                linear_mod(d, out_proj)?.forward(op, flat)
            }
            AudioStem::LinearStem { proj } => {
                let t = op.transpose(&input, &[0, 2, 1])?;
                linear_mod(d, proj)?.forward(op, t)
            }
        })?;

        // Dynamic positional embedding slice (or per-chunk reset for chunked Conv2D stems like Qwen3A).
        let chunk_out_len: Option<usize> = match &d.stem {
            AudioStem::Conv2dSubsample {
                convs,
                chunk_size: Some(cs),
                ..
            } => {
                let mut t = *cs;
                for (w_key, _, stride, _) in convs {
                    let s = shape(d, w_key)?;
                    let pad_w = (s[3] - 1) / 2;
                    t = conv2d_out_extent(t, s[3], (*stride).max(1), pad_w, w_key)?;
                }
                Some(t)
            }
            _ => None,
        };
        if let Some(pos_key) = &d.position_embedding {
            let pos_param = param(d, pos_key)?;
            x = graph.ops().with_scope("audio/pos_embd", |op| {
                let pos = nn::read_parameter(op, &pos_param, DataType::Float32)?;
                let xs = op.shape(&x)?;
                let t_len = op.onnx(
                    "Slice",
                    &[
                        Input::Value(&xs),
                        Input::Ints(&[1]),
                        Input::Ints(&[2]),
                        Input::Ints(&[0]),
                    ],
                    &[],
                )?;
                let pos_slice = if let Some(per_chunk) = chunk_out_len {
                    // Repeat `[0..per_chunk)` positions for each chunk via Gather(Range(0, T) % per_chunk).
                    let t_0d =
                        op.onnx("Squeeze", &[Input::Value(&t_len), Input::Ints(&[0])], &[])?;
                    let seq_idx = op.onnx(
                        "Range",
                        &[Input::I64(0), Input::Value(&t_0d), Input::I64(1)],
                        &[],
                    )?;
                    let mod_idx = op.onnx(
                        "Mod",
                        &[Input::Value(&seq_idx), Input::I64(per_chunk as i64)],
                        &[],
                    )?;
                    op.onnx(
                        "Gather",
                        &[Input::Value(&pos), Input::Value(&mod_idx)],
                        &[("axis", Attribute::Int(0))],
                    )?
                } else {
                    op.onnx(
                        "Slice",
                        &[
                            Input::Value(&pos),
                            Input::Ints(&[0]),
                            Input::Value(&t_len),
                            Input::Ints(&[0]),
                        ],
                        &[],
                    )?
                };
                op.add(&x, &pos_slice)
            })?;
        }

        // Dynamic 1D RoPE tables when configured
        let rope_pair = if let Some(theta) = d.rope_theta {
            Some(graph.ops().with_scope("audio/rope", |op| {
                let xs = op.shape(&x)?;
                let t_1d = op.onnx(
                    "Slice",
                    &[
                        Input::Value(&xs),
                        Input::Ints(&[1]),
                        Input::Ints(&[2]),
                        Input::Ints(&[0]),
                    ],
                    &[],
                )?;
                let t_0d = op.onnx("Squeeze", &[Input::Value(&t_1d), Input::Ints(&[0])], &[])?;
                let pos_i64 = op.onnx(
                    "Range",
                    &[Input::I64(0), Input::Value(&t_0d), Input::I64(1)],
                    &[],
                )?;
                let pos_f32 = op.cast(&pos_i64, DataType::Float32)?;
                let pos_col = op.onnx(
                    "Unsqueeze",
                    &[Input::Value(&pos_f32), Input::Ints(&[1])],
                    &[],
                )?;
                let half = (head_dim / 2) as usize;
                let inv_freq: Vec<f32> = (0..half)
                    .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / (head_dim as f32)))
                    .collect();
                let freq = op.constant(&nxrt_ir::TensorData::from_raw(
                    DataType::Float32,
                    vec![1, half],
                    inv_freq.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))?;
                let angles = op.mul(&pos_col, &freq)?;
                let cos_raw = op.unary("Cos", &angles)?;
                let cos = op.onnx(
                    "Unsqueeze",
                    &[Input::Value(&cos_raw), Input::Ints(&[0, 1])],
                    &[],
                )?;
                let sin_raw = op.unary("Sin", &angles)?;
                let sin = op.onnx(
                    "Unsqueeze",
                    &[Input::Value(&sin_raw), Input::Ints(&[0, 1])],
                    &[],
                )?;
                Ok((cos, sin))
            })?)
        } else {
            None
        };

        // Encoder Transformer / Conformer layers
        for (il, layer) in d.layers.iter().enumerate() {
            let scope_name = format!("audio/blk.{il}");
            x = graph.ops().with_scope(&scope_name, |op| {
                let mut cur = x.clone();
                let is_conformer = layer.macaron_ffn.is_some();

                // Optional Conformer first half-step FFN
                if let (Some(mn), Some(mf)) = (&layer.macaron_norm, &layer.macaron_ffn) {
                    let h = AudioNorm::new(d, mn, d.epsilon)?.forward(op, cur.clone())?;
                    let h = AudioFfnMod::new(d, mf)?.forward(op, h)?;
                    let h = op.onnx("Mul", &[Input::Value(&h), Input::F32(0.5)], &[])?;
                    cur = op.add(&cur, &h)?;
                }

                // Multi-head self-attention
                let h = AudioNorm::new(d, &layer.norm1, d.epsilon)?.forward(op, cur.clone())?;
                let (q, k, v) = match &layer.attention {
                    AttentionWeights::Separate { query, key, value } => (
                        linear_mod(d, query)?.forward(op, h.clone())?,
                        linear_mod(d, key)?.forward(op, h.clone())?,
                        linear_mod(d, value)?.forward(op, h)?,
                    ),
                    AttentionWeights::Fused { qkv } => {
                        let packed = linear_mod(d, qkv)?.forward(op, h)?;
                        let q = op.onnx(
                            "Slice",
                            &[
                                Input::Value(&packed),
                                Input::Ints(&[0]),
                                Input::Ints(&[hidden]),
                                Input::Ints(&[2]),
                            ],
                            &[],
                        )?;
                        let k = op.onnx(
                            "Slice",
                            &[
                                Input::Value(&packed),
                                Input::Ints(&[hidden]),
                                Input::Ints(&[2 * hidden]),
                                Input::Ints(&[2]),
                            ],
                            &[],
                        )?;
                        let v = op.onnx(
                            "Slice",
                            &[
                                Input::Value(&packed),
                                Input::Ints(&[2 * hidden]),
                                Input::Ints(&[3 * hidden]),
                                Input::Ints(&[2]),
                            ],
                            &[],
                        )?;
                        (q, k, v)
                    }
                };
                let q = op.reshape_to(&q, &[0, -1, heads, head_dim])?;
                let mut q = op.transpose(&q, &[0, 2, 1, 3])?;
                let k = op.reshape_to(&k, &[0, -1, heads, head_dim])?;
                let mut k = op.transpose(&k, &[0, 2, 1, 3])?;
                if let Some((cos, sin)) = &rope_pair {
                    q = apply_1d_rope(op, &q, cos, sin, head_dim)?;
                    k = apply_1d_rope(op, &k, cos, sin, head_dim)?;
                }
                let k_t = op.transpose(&k, &[0, 1, 3, 2])?;
                let v = op.reshape_to(&v, &[0, -1, heads, head_dim])?;
                let v = op.transpose(&v, &[0, 2, 1, 3])?;
                let qk = op.matmul(&q, &k_t)?;
                let scores = op.onnx("Mul", &[Input::Value(&qk), Input::F32(kq_scale)], &[])?;
                let probs = op.onnx(
                    "Softmax",
                    &[Input::Value(&scores)],
                    &[("axis", Attribute::Int(-1))],
                )?;
                let pv = op.matmul(&probs, &v)?;
                let pv_t = op.transpose(&pv, &[0, 2, 1, 3])?;
                let ctx = op.reshape_to(&pv_t, &[0, -1, hidden])?;
                let attn_out = linear_mod(d, &layer.attention_output)?.forward(op, ctx)?;
                cur = op.add(&cur, &attn_out)?;

                // Optional Conformer depthwise Conv1D module
                if let (Some(cn), Some(pw1), Some(dw_key), Some(pw2)) = (
                    &layer.conv_norm,
                    &layer.conv_pw1,
                    &layer.conv_dw_weight,
                    &layer.conv_pw2,
                ) {
                    let ch = AudioNorm::new(d, cn, d.epsilon)?.forward(op, cur.clone())?;
                    let ch = linear_mod(d, pw1)?.forward(op, ch)?;
                    let a = op.onnx(
                        "Slice",
                        &[
                            Input::Value(&ch),
                            Input::Ints(&[0]),
                            Input::Ints(&[hidden]),
                            Input::Ints(&[2]),
                        ],
                        &[],
                    )?;
                    let b = op.onnx(
                        "Slice",
                        &[
                            Input::Value(&ch),
                            Input::Ints(&[hidden]),
                            Input::Ints(&[2 * hidden]),
                            Input::Ints(&[2]),
                        ],
                        &[],
                    )?;
                    let sig_b = op.unary("Sigmoid", &b)?;
                    let glu = op.mul(&a, &sig_b)?;
                    let glu_t = op.transpose(&glu, &[0, 2, 1])?;
                    let dw = nn::read_parameter(op, &param(d, dw_key)?, DataType::Float32)?;
                    let db = layer
                        .conv_dw_bias
                        .as_ref()
                        .map(|k| nn::read_parameter(op, &param(d, k)?, DataType::Float32))
                        .transpose()?;
                    let kw = shape(d, dw_key)?[2] as i64;
                    let pad = (kw - 1) / 2;
                    let conv = op.onnx(
                        "Conv",
                        &[
                            Input::Value(&glu_t),
                            Input::Value(&dw),
                            db.as_ref().map_or(Input::Missing, Input::Value),
                        ],
                        &[
                            ("group", Attribute::Int(hidden)),
                            ("pads", Attribute::Ints(vec![pad, pad])),
                        ],
                    )?;
                    let conv = op.transpose(&conv, &[0, 2, 1])?;
                    let conv = Activation::Silu.forward(op, conv)?;
                    let conv_out = linear_mod(d, pw2)?.forward(op, conv)?;
                    cur = op.add(&cur, &conv_out)?;
                }

                // FFN
                let fh = AudioNorm::new(d, &layer.norm2, d.epsilon)?.forward(op, cur.clone())?;
                let mut ff_out = AudioFfnMod::new(d, &layer.ffn)?.forward(op, fh)?;
                if is_conformer {
                    ff_out = op.onnx("Mul", &[Input::Value(&ff_out), Input::F32(0.5)], &[])?;
                }
                cur = op.add(&cur, &ff_out)?;
                if let Some(fnorm) = &layer.final_norm {
                    cur = AudioNorm::new(d, fnorm, d.epsilon)?.forward(op, cur)?;
                }
                Ok(cur)
            })?;
        }

        if d.average_pool_before_post_norm {
            x = graph.ops().with_scope("audio/pool", |op| {
                let channels_first = op.transpose(&x, &[0, 2, 1])?;
                let pooled = op.onnx(
                    "AveragePool",
                    &[Input::Value(&channels_first)],
                    &[
                        ("kernel_shape", Attribute::Ints(vec![2])),
                        ("strides", Attribute::Ints(vec![2])),
                    ],
                )?;
                op.transpose(&pooled, &[0, 2, 1])
            })?;
        }

        if let Some(post) = &d.post_norm {
            x = graph.ops().with_scope("audio/post_norm", |op| {
                AudioNorm::new(d, post, d.epsilon)?.forward(op, x.clone())
            })?;
        }

        // Multimodal audio projector
        let projected = graph
            .ops()
            .with_scope("audio/projector", |op| match &d.projector {
                AudioProjector::SingleLinear {
                    stack_factor,
                    norm,
                    projection,
                } => {
                    let mut h = stack_audio_frames(op, x.clone(), *stack_factor, hidden)?;
                    if let Some(n) = norm {
                        h = AudioNorm::new(d, n, d.projector_epsilon)?.forward(op, h)?;
                    }
                    linear_mod(d, projection)?.forward(op, h)
                }
                AudioProjector::TwoLayerMlp {
                    stack_factor,
                    downsample_conv_w,
                    downsample_conv_b,
                    pre_norm,
                    first,
                    second,
                    activation,
                } => {
                    let mut h = stack_audio_frames(op, x.clone(), *stack_factor, hidden)?;
                    if let Some(cw_key) = downsample_conv_w {
                        let s = shape(d, cw_key)?;
                        let cw = nn::read_parameter(op, &param(d, cw_key)?, DataType::Float32)?;
                        let cb = downsample_conv_b
                            .as_ref()
                            .map(|k| nn::read_parameter(op, &param(d, k)?, DataType::Float32))
                            .transpose()?;
                        let kw = s[2] as i64;
                        let pad = (kw - 1) / 2;
                        let group = if s[1] == 1 { s[0] as i64 } else { 1 };
                        let ht = op.transpose(&h, &[0, 2, 1])?;
                        let c = op.onnx(
                            "Conv",
                            &[
                                Input::Value(&ht),
                                Input::Value(&cw),
                                cb.as_ref().map_or(Input::Missing, Input::Value),
                            ],
                            &[
                                ("strides", Attribute::Ints(vec![2])),
                                ("pads", Attribute::Ints(vec![pad, pad])),
                                ("group", Attribute::Int(group)),
                            ],
                        )?;
                        h = op.transpose(&c, &[0, 2, 1])?;
                    }
                    if let Some(pn) = pre_norm {
                        h = AudioNorm::new(d, pn, d.projector_epsilon)?.forward(op, h)?;
                    }
                    Mlp::new(linear_mod(d, first)?, linear_mod(d, second)?, *activation)?
                        .forward(op, h)
                }
                AudioProjector::Ultravox {
                    stack_factor,
                    pre_norm,
                    first,
                    mid_norm,
                    second,
                    swapped,
                } => {
                    let h = stack_audio_frames(op, x.clone(), *stack_factor, hidden)?;
                    let h = AudioNorm::new(d, pre_norm, d.projector_epsilon)?.forward(op, h)?;
                    let gu = linear_mod(d, first)?.forward(op, h)?;
                    let half_w = (shape(d, &first.weight)?[0] / 2) as i64;
                    let a = op.onnx(
                        "Slice",
                        &[
                            Input::Value(&gu),
                            Input::Ints(&[0]),
                            Input::Ints(&[half_w]),
                            Input::Ints(&[2]),
                        ],
                        &[],
                    )?;
                    let b = op.onnx(
                        "Slice",
                        &[
                            Input::Value(&gu),
                            Input::Ints(&[half_w]),
                            Input::Ints(&[2 * half_w]),
                            Input::Ints(&[2]),
                        ],
                        &[],
                    )?;
                    let gated = if *swapped {
                        let sb = Activation::Silu.forward(op, b)?;
                        op.mul(&sb, &a)?
                    } else {
                        let sa = Activation::Silu.forward(op, a)?;
                        op.mul(&sa, &b)?
                    };
                    let mid =
                        AudioNorm::new(d, mid_norm, d.projector_epsilon)?.forward(op, gated)?;
                    linear_mod(d, second)?.forward(op, mid)
                }
                AudioProjector::MeraLion {
                    stack_factor,
                    pre_norm,
                    first,
                    gate_up,
                    second,
                } => {
                    let h = stack_audio_frames(op, x.clone(), *stack_factor, hidden)?;
                    let h = AudioNorm::new(d, pre_norm, d.projector_epsilon)?.forward(op, h)?;
                    let h = linear_mod(d, first)?.forward(op, h)?;
                    let h = Activation::Silu.forward(op, h)?;
                    let gu = linear_mod(d, gate_up)?.forward(op, h)?;
                    let half_w = (shape(d, &gate_up.weight)?[0] / 2) as i64;
                    let a = op.onnx(
                        "Slice",
                        &[
                            Input::Value(&gu),
                            Input::Ints(&[0]),
                            Input::Ints(&[half_w]),
                            Input::Ints(&[2]),
                        ],
                        &[],
                    )?;
                    let b = op.onnx(
                        "Slice",
                        &[
                            Input::Value(&gu),
                            Input::Ints(&[half_w]),
                            Input::Ints(&[2 * half_w]),
                            Input::Ints(&[2]),
                        ],
                        &[],
                    )?;
                    let sig_b = op.unary("Sigmoid", &b)?;
                    let glu = op.mul(&a, &sig_b)?;
                    linear_mod(d, second)?.forward(op, glu)
                }
            })?;

        let flat = graph
            .ops()
            .reshape_to(&projected, &[-1, self.projected as i64])?;
        graph.output("audio_features", &flat)?;

        Ok(BuiltAudioMmproj {
            artifact: GraphArtifact {
                graph: graph.finish()?,
                source_bindings: d.tensors.values().cloned().collect(),
            },
            n_mel: d.n_mel,
            projected_width: self.projected,
            executed_layers: d.layers.len(),
        })
    }
}
