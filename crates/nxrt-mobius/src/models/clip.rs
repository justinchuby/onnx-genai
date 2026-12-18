//! Complete stateless Vision Transformer (ViT / SigLIP / Qwen-VL / Pixtral /
//! InternVL / Gemma3-4V / Llama4 / Idefics3 / MiniCPMV / GLM4V / LFM2-3VL / etc.)
//! encoder and multimodal projector builder.
//!
//! All weight keys and geometry are semantic inputs; no container names, file I/O,
//! or decoder ABI live here. Quantized (`pkg.gguf`) and floating weights both lower
//! cleanly through `nn::Linear`.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{GraphArtifact, LinearWeights, TensorBinding},
    nn::{self, Activation, LayerNorm, Linear, Mlp, RmsNorm},
};
use nxrt_ir::{Attribute, DataType, TensorData};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NormKind {
    LayerNorm,
    RmsNorm,
}

#[derive(Clone, Debug)]
pub struct NormWeights {
    pub scale: String,
    pub bias: Option<String>,
    pub kind: NormKind,
}

#[derive(Clone, Debug)]
pub enum AttentionWeights {
    Separate {
        query: LinearWeights,
        key: LinearWeights,
        value: LinearWeights,
    },
    Fused {
        qkv: LinearWeights,
    },
}

#[derive(Clone, Debug)]
pub enum FfnWeights {
    TwoLayer {
        up: LinearWeights,
        down: LinearWeights,
        activation: Activation,
    },
    Gated {
        gate: LinearWeights,
        up: LinearWeights,
        down: LinearWeights,
        activation: Activation,
    },
}

#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub norm1: NormWeights,
    pub attention: AttentionWeights,
    pub q_norm: Option<NormWeights>,
    pub k_norm: Option<NormWeights>,
    pub attention_output: LinearWeights,
    pub ls1: Option<String>,
    pub norm2: NormWeights,
    pub ffn: FfnWeights,
    pub ls2: Option<String>,
}

#[derive(Clone, Debug)]
pub enum ClassTokenPlacement {
    None,
    Prefix(String),
    Suffix(String),
}

#[derive(Clone, Debug)]
pub enum PositionEmbeddingKind {
    None,
    Table1D { key: String, resize_2d: bool },
    Separable2D { key: String },
}

#[derive(Clone, Copy, Debug)]
pub enum VisionRotary {
    None,
    /// GGML `GGML_ROPE_TYPE_VISION` with `n_dims = head_dim / 2` (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, etc.):
    /// pairs full-head halves `(i, i + head_dim / 2)` where `0..head_dim/4` uses height (row)
    /// frequencies and `head_dim/4..head_dim/2` uses width (col) frequencies.
    GgmlVision {
        theta: f32,
    },
    /// 2D rotary position embeddings over `(grid_h, grid_w)` patch coordinates.
    Rope2D {
        theta: f32,
        /// When true, each axis half uses independent split-half (NeoX) pairing (Gemma4V);
        /// otherwise interleaved pairs across full head_dim (Pixtral, Llama4).
        neox: bool,
        /// When true, first half rotates width (x) and second half rotates height (y).
        swap_hw: bool,
    },
}

#[derive(Clone, Debug)]
pub struct ResamplerWeights {
    pub query: String,
    pub kv_proj: LinearWeights,
    pub q_proj: LinearWeights,
    pub k_proj: LinearWeights,
    pub v_proj: LinearWeights,
    pub out_proj: LinearWeights,
    pub norm_q: NormWeights,
    pub norm_kv: NormWeights,
    pub post_norm: Option<NormWeights>,
    pub proj: Option<LinearWeights>,
    pub heads: usize,
}

#[derive(Clone, Debug)]
pub enum VisionProjector {
    /// Two-layer MLP with optional spatial patch merging (pixel-unshuffle) and optional pre-norm.
    /// Covers CLIP/LLaVA, Phi4, Janus-Pro, InternVL, Qwen2VL, Qwen2.5VL, Qwen3VL, LFM2, LFM3VL,
    /// D1-Omni, GLM4V/5V, KimiVL/K2.5, HunyuanVL, PaddleOCR, DotsOCR, DeepSeek4V, Nemotron-VL,
    /// Exaone4.5, Granite4-Vision, MiMoVL, MageVL, Step3VL, Ling3VL, YouTuVL, Minimax-M3, etc.
    Mlp {
        pre_norm: Option<NormWeights>,
        first: LinearWeights,
        second: LinearWeights,
        activation: Activation,
        spatial_merge: usize,
        merge_before_norm: bool,
    },
    /// 2D average pooling (`kernel = stride = kernel_size`) + RMS/LayerNorm + linear projection.
    /// Covers Gemma 3, Gemma 3nV, Gemma 4V, Gemma 4UV.
    AvgPool2dLinear {
        kernel_size: usize,
        norm: NormWeights,
        projection: LinearWeights,
        transpose_projection: bool,
    },
    /// Spatial merge (pixel-unshuffle) + optional norm + single linear projection.
    /// Covers Idefics3 / SmolVLM / DeepSeekOCR.
    SingleLinear {
        spatial_merge: usize,
        norm: Option<NormWeights>,
        projection: LinearWeights,
    },
    /// Spatial merge + optional norm + fused `[x, gate]` linear + SwiGLU + output linear.
    /// Covers Cohere2V / Llama4 pixel-shuffle SwiGLU projectors.
    SwiGlu {
        spatial_merge: usize,
        norm: Option<NormWeights>,
        gate_up: LinearWeights,
        down: LinearWeights,
        swapped: bool,
    },
    /// RMSNorm + `n_merge x n_merge` patch unfold linear + 2-affine GELU MLP.
    /// Covers Pixtral / Mistral Small 3.1.
    PatchMergerMlp {
        spatial_merge: usize,
        norm: NormWeights,
        merger: LinearWeights,
        first: LinearWeights,
        second: LinearWeights,
        activation: Activation,
    },
    /// Perceiver cross-attention resampler (`MiniCPMV`, `MiniCPMV4.6/4.7`, `MiniCPM-OCR`).
    Resampler(Box<ResamplerWeights>),
    /// Stride-`stride` 2D conv downsample + optional pre-norm + 2-affine MLP (`LDP`, `LDPv2`, `GLM-Edge`).
    ConvDownsampleMlp {
        conv_weight: String,
        conv_bias: Option<String>,
        stride: usize,
        pre_norm: Option<NormWeights>,
        first: LinearWeights,
        second: LinearWeights,
        activation: Activation,
    },
}

#[derive(Clone, Debug)]
pub struct ClipDefinition {
    pub image_size: usize,
    pub patch_size: usize,
    pub hidden: usize,
    pub heads: usize,
    pub feed_forward: usize,
    pub epsilon: f32,
    pub projector_epsilon: f32,
    /// Optional affine input transform `x * scale + bias` before patch conv (e.g. Gemma4V `2*x - 1`).
    pub input_scale_bias: Option<(f32, f32)>,
    /// Override attention scaling (default `1 / sqrt(d_head)`; Gemma4V uses `1.0`).
    pub kq_scale: Option<f32>,
    /// None means all stored layers. Some(k) takes hidden state after k layers.
    pub feature_tap: Option<usize>,
    /// Optional multi-layer feature concatenation indices (e.g. Granite-Vision).
    pub feature_layers: Vec<usize>,
    pub patch_weight: String,
    /// Optional second temporal patch kernel summed with `patch_weight` for static images
    /// (Qwen2VL / Qwen2.5VL / Qwen3VL / GLM4V 3D temporal-merge conv).
    pub patch_weight_temporal: Option<String>,
    pub patch_bias: Option<String>,
    pub class_token: ClassTokenPlacement,
    pub positions: PositionEmbeddingKind,
    pub rotary: VisionRotary,
    pub pre_norm: Option<NormWeights>,
    pub post_norm: Option<NormWeights>,
    pub layers: Vec<LayerWeights>,
    pub projector: VisionProjector,
    pub declared_projection: Option<usize>,
    pub tensors: BTreeMap<String, TensorBinding>,
    /// Optional prefixes of tensors belonging to a separate modality in a shared
    /// container (e.g. `a.` / `mm.a.` when `has_audio_encoder = true`) that are
    /// skipped by strict vision tensor validation. Vision tensors (`v.*` / `mm.*`)
    /// are NEVER silently ignored unless explicitly listed.
    pub allowed_extra_prefixes: Vec<String>,
}

/// Private validated geometry cannot be forged through public field mutation.
pub struct ResolvedClip {
    definition: ClipDefinition,
    output_tokens: usize,
    selected: usize,
    projected: usize,
}

pub struct BuiltClip {
    pub artifact: GraphArtifact,
    /// Pixel dimensions as `(width, height)`.
    pub pixel_dimensions: (usize, usize),
    pub patch_size: usize,
    /// Number of projected visual tokens emitted per image (after any spatial merge/pooling/resampling).
    pub patch_rows: usize,
    pub projected_width: usize,
    pub executed_layers: usize,
}

/// A batch-one projector graph with symbolic pixel height and width. Admit the
/// actual rectangle with `geometry` before decoding pixels or running the graph.
pub struct BuiltWindowedClip {
    pub artifact: GraphArtifact,
    pub geometry: WindowedVisionGeometry,
    pub projected_width: usize,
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
fn validate_norm(
    d: &ClipDefinition,
    n: &NormWeights,
    expected_width: usize,
    used: &mut BTreeSet<String>,
) -> Result<()> {
    require(
        &n.scale,
        shape(d, &n.scale)? == [expected_width],
        "normalization scale width mismatch",
    )?;
    used.insert(n.scale.clone());
    if let Some(bias) = &n.bias {
        require(
            bias,
            shape(d, bias)? == [expected_width],
            "normalization bias width mismatch",
        )?;
        used.insert(bias.clone());
    }
    Ok(())
}
fn validate_linear(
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
        d.epsilon.is_finite()
            && d.epsilon > 0.
            && d.projector_epsilon.is_finite()
            && d.projector_epsilon > 0.,
        "normalization epsilon must be finite and positive",
    )?;
    let grid = d.image_size / d.patch_size;
    let patches = grid
        .checked_mul(grid)
        .ok_or_else(|| bad("patches", "grid overflow"))?;
    let has_cls = !matches!(d.class_token, ClassTokenPlacement::None);
    let positions = patches
        .checked_add(usize::from(has_cls))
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
        if t.packed_format.is_none() {
            require(
                key,
                t.logical_shape == t.storage_shape,
                "unpacked vision tensor storage/logical shape mismatch",
            )?;
            require(
                key,
                matches!(
                    t.storage_dtype,
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16
                ),
                "unpacked vision weights must have floating storage",
            )?;
        }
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
    let patch_shape = shape(&d, &d.patch_weight)?;
    let patch_valid = patch_shape == [d.hidden, 3, d.patch_size, d.patch_size]
        || patch_shape == [d.hidden, 3 * d.patch_size * d.patch_size];
    require(
        &d.patch_weight,
        patch_valid,
        "patch convolution must be [hidden,3,patch,patch] or flattened [hidden,3*patch*patch]",
    )?;
    used.insert(d.patch_weight.clone());
    if let Some(t1) = &d.patch_weight_temporal {
        require(
            t1,
            shape(&d, t1)? == patch_shape,
            "temporal patch weight must match primary patch weight shape",
        )?;
        used.insert(t1.clone());
    }
    if let Some(bias) = &d.patch_bias {
        require(
            bias,
            shape(&d, bias)? == [d.hidden],
            "patch bias width mismatch",
        )?;
        used.insert(bias.clone());
    }
    match &d.class_token {
        ClassTokenPlacement::None => {}
        ClassTokenPlacement::Prefix(key) | ClassTokenPlacement::Suffix(key) => {
            let cs = shape(&d, key)?;
            require(
                key,
                cs == [d.hidden] || cs == [1, d.hidden] || cs == [1, 1, d.hidden],
                "CLS token must have one row of hidden features",
            )?;
            used.insert(key.clone());
        }
    }
    match &d.positions {
        PositionEmbeddingKind::None => {}
        PositionEmbeddingKind::Table1D { key, resize_2d } => {
            let ps = shape(&d, key)?;
            require(
                key,
                ps.len() == 2 && ps[1] == d.hidden,
                "1D position table must be [rows, hidden]",
            )?;
            if !*resize_2d {
                require(
                    key,
                    ps[0] == positions,
                    "position table must include every patch (and leading/trailing CLS if present)",
                )?;
            } else {
                let side = (ps[0] as f64).sqrt().round() as usize;
                require(
                    key,
                    ps[0] == positions || (side * side == ps[0] && side > 0),
                    "resizable 2D position table must be a perfect square grid or exact patch count",
                )?;
            }
            used.insert(key.clone());
        }
        PositionEmbeddingKind::Separable2D { key } => {
            let ps = shape(&d, key)?;
            require(
                key,
                (ps.len() == 3 && ps[0] == 2 && ps[1] >= grid && ps[2] == d.hidden)
                    || (ps.len() == 2
                        && ps[0] >= 2 * grid
                        && ps[0].is_multiple_of(2)
                        && ps[1] == d.hidden),
                "separable 2D position table must be [2, side, hidden] or [2*side, hidden]",
            )?;
            used.insert(key.clone());
        }
    }
    if let Some(pre) = &d.pre_norm {
        validate_norm(&d, pre, d.hidden, &mut used)?;
    }
    if let Some(post) = &d.post_norm {
        validate_norm(&d, post, d.hidden, &mut used)?;
    }

    let head_dim = d.hidden / d.heads;
    match d.rotary {
        VisionRotary::None => {}
        VisionRotary::GgmlVision { theta } | VisionRotary::Rope2D { theta, .. } => {
            require(
                "rotary",
                theta.is_finite() && theta > 0. && head_dim.is_multiple_of(4),
                "2D vision RoPE requires finite positive theta and head_dim divisible by 4",
            )?;
        }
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
                        "attention projection width mismatch",
                    )?;
                }
            }
            AttentionWeights::Fused { qkv } => {
                require(
                    &qkv.weight,
                    validate_linear(&d, qkv, &mut used)? == (3 * d.hidden, d.hidden),
                    "fused QKV weight must be [3*hidden, hidden]",
                )?;
            }
        }
        if let Some(qn) = &layer.q_norm {
            let w = shape(&d, &qn.scale)?[0];
            require(
                &qn.scale,
                w == head_dim || w == d.hidden,
                "q_norm width must be head_dim or hidden",
            )?;
            validate_norm(&d, qn, w, &mut used)?;
        }
        if let Some(kn) = &layer.k_norm {
            let w = shape(&d, &kn.scale)?[0];
            require(
                &kn.scale,
                w == head_dim || w == d.hidden,
                "k_norm width must be head_dim or hidden",
            )?;
            validate_norm(&d, kn, w, &mut used)?;
        }
        require(
            &layer.attention_output.weight,
            validate_linear(&d, &layer.attention_output, &mut used)? == (d.hidden, d.hidden),
            "attention output projection width mismatch",
        )?;
        for ls in [&layer.ls1, &layer.ls2].into_iter().flatten() {
            require(
                ls,
                shape(&d, ls)? == [d.hidden],
                "LayerScale width mismatch",
            )?;
            used.insert(ls.clone());
        }
        match &layer.ffn {
            FfnWeights::TwoLayer { up, down, .. } => {
                let (ff_out, ff_in) = validate_linear(&d, up, &mut used)?;
                let (d_out, d_in) = validate_linear(&d, down, &mut used)?;
                require(
                    &up.weight,
                    ff_in == d.hidden && d_out == d.hidden && ff_out == d_in,
                    "FFN expansion/contraction geometry mismatch",
                )?;
            }
            FfnWeights::Gated { gate, up, down, .. } => {
                let (g_out, g_in) = validate_linear(&d, gate, &mut used)?;
                let (u_out, u_in) = validate_linear(&d, up, &mut used)?;
                let (d_out, d_in) = validate_linear(&d, down, &mut used)?;
                require(
                    &gate.weight,
                    g_in == d.hidden
                        && u_in == d.hidden
                        && d_out == d.hidden
                        && g_out == u_out
                        && g_out == d_in,
                    "gated FFN geometry mismatch",
                )?;
            }
        }
    }

    let tap_mult = if d.feature_layers.is_empty() {
        1
    } else {
        d.feature_layers.len()
    };
    let trunk_out_width = d.hidden * tap_mult;

    let (output_tokens, projected) = match &d.projector {
        VisionProjector::Mlp {
            pre_norm,
            first,
            second,
            spatial_merge,
            merge_before_norm,
            ..
        } => {
            let m = (*spatial_merge).max(1);
            require(
                "spatial_merge",
                grid.is_multiple_of(m),
                "patch grid must be divisible by spatial_merge",
            )?;
            let merged_width = trunk_out_width * m * m;
            if let Some(pn) = pre_norm {
                let norm_w = if *merge_before_norm {
                    merged_width
                } else {
                    trunk_out_width
                };
                validate_norm(&d, pn, norm_w, &mut used)?;
            }
            let (mid, in1) = validate_linear(&d, first, &mut used)?;
            let (proj, in2) = validate_linear(&d, second, &mut used)?;
            require(
                "projector",
                in1 == merged_width && mid == in2,
                "two-affine MLP projector width mismatch",
            )?;
            (patches / (m * m), proj)
        }
        VisionProjector::AvgPool2dLinear {
            kernel_size,
            norm,
            projection,
            transpose_projection,
        } => {
            let k = (*kernel_size).max(1);
            require(
                "avg_pool_kernel",
                grid.is_multiple_of(k),
                "patch grid must be divisible by AvgPool2d kernel_size",
            )?;
            validate_norm(&d, norm, trunk_out_width, &mut used)?;
            let dims = shape(&d, &projection.weight)?;
            require(
                &projection.weight,
                dims.len() == 2,
                "AvgPool2d projection weight must be rank-2",
            )?;
            used.insert(projection.weight.clone());
            let (proj, inp) = if *transpose_projection {
                (dims[1], dims[0])
            } else {
                (dims[0], dims[1])
            };
            if let Some(bias) = &projection.bias {
                require(
                    bias,
                    shape(&d, bias)? == [proj],
                    "AvgPool2d projection bias must match resolved output width",
                )?;
                used.insert(bias.clone());
            }
            require(
                &projection.weight,
                inp == trunk_out_width,
                "AvgPool2d projector input width mismatch",
            )?;
            (patches / (k * k), proj)
        }
        VisionProjector::SingleLinear {
            spatial_merge,
            norm,
            projection,
        } => {
            let m = (*spatial_merge).max(1);
            require(
                "spatial_merge",
                grid.is_multiple_of(m),
                "patch grid must be divisible by spatial_merge",
            )?;
            let merged_width = trunk_out_width * m * m;
            if let Some(n) = norm {
                validate_norm(&d, n, merged_width, &mut used)?;
            }
            let (proj, inp) = validate_linear(&d, projection, &mut used)?;
            require(
                &projection.weight,
                inp == merged_width,
                "single-linear projector input width mismatch",
            )?;
            (patches / (m * m), proj)
        }
        VisionProjector::SwiGlu {
            spatial_merge,
            norm,
            gate_up,
            down,
            ..
        } => {
            let m = (*spatial_merge).max(1);
            require(
                "spatial_merge",
                grid.is_multiple_of(m),
                "patch grid must be divisible by spatial_merge",
            )?;
            let merged_width = trunk_out_width * m * m;
            if let Some(n) = norm {
                validate_norm(&d, n, merged_width, &mut used)?;
            }
            let (gu_out, gu_in) = validate_linear(&d, gate_up, &mut used)?;
            let (proj, d_in) = validate_linear(&d, down, &mut used)?;
            require(
                &gate_up.weight,
                gu_in == merged_width && gu_out == 2 * d_in,
                "SwiGLU projector geometry mismatch",
            )?;
            (patches / (m * m), proj)
        }
        VisionProjector::PatchMergerMlp {
            spatial_merge,
            norm,
            merger,
            first,
            second,
            ..
        } => {
            let m = (*spatial_merge).max(1);
            require(
                "spatial_merge",
                grid.is_multiple_of(m),
                "patch grid must be divisible by spatial_merge",
            )?;
            validate_norm(&d, norm, trunk_out_width, &mut used)?;
            let (m_out, m_in) = validate_linear(&d, merger, &mut used)?;
            let (mid, in1) = validate_linear(&d, first, &mut used)?;
            let (proj, in2) = validate_linear(&d, second, &mut used)?;
            require(
                &merger.weight,
                m_in == trunk_out_width * m * m && m_out == in1 && mid == in2,
                "PatchMerger MLP geometry mismatch",
            )?;
            (patches / (m * m), proj)
        }
        VisionProjector::Resampler(res) => {
            let ResamplerWeights {
                query,
                kv_proj,
                q_proj,
                k_proj,
                v_proj,
                out_proj,
                norm_q,
                norm_kv,
                post_norm,
                proj,
                heads,
            } = res.as_ref();
            let q_shape = shape(&d, query)?;
            require(
                query,
                q_shape.len() == 2 && q_shape[0] > 0 && q_shape[1] > 0,
                "resampler query must be [num_queries, resampler_dim]",
            )?;
            used.insert(query.clone());
            let (num_q, r_dim) = (q_shape[0], q_shape[1]);
            require(
                "resampler.heads",
                *heads > 0 && r_dim.is_multiple_of(*heads),
                "resampler dim must be divisible by resampler heads",
            )?;
            let (kv_out, kv_in) = validate_linear(&d, kv_proj, &mut used)?;
            require(
                &kv_proj.weight,
                kv_in == trunk_out_width && kv_out == r_dim,
                "resampler kv_proj geometry mismatch",
            )?;
            validate_norm(&d, norm_q, r_dim, &mut used)?;
            validate_norm(&d, norm_kv, r_dim, &mut used)?;
            for w in [q_proj, k_proj, v_proj, out_proj] {
                require(
                    &w.weight,
                    validate_linear(&d, w, &mut used)? == (r_dim, r_dim),
                    "resampler attention projection mismatch",
                )?;
            }
            if let Some(pn) = post_norm {
                validate_norm(&d, pn, r_dim, &mut used)?;
            }
            let out_w = if let Some(p) = proj {
                let (po, pi) = validate_linear(&d, p, &mut used)?;
                require(&p.weight, pi == r_dim, "resampler output proj mismatch")?;
                po
            } else {
                r_dim
            };
            (num_q, out_w)
        }
        VisionProjector::ConvDownsampleMlp {
            conv_weight,
            conv_bias,
            stride,
            pre_norm,
            first,
            second,
            ..
        } => {
            let s = (*stride).max(1);
            require(
                "conv_stride",
                grid.is_multiple_of(s),
                "patch grid must be divisible by conv downsample stride",
            )?;
            let cs = shape(&d, conv_weight)?;
            require(
                conv_weight,
                cs.len() == 4 && (cs[1] == trunk_out_width || cs[1] == 1),
                "conv downsample weight must be [out_c, in_c_or_1, kh, kw]",
            )?;
            used.insert(conv_weight.clone());
            let conv_out = cs[0];
            if let Some(cb) = conv_bias {
                require(cb, shape(&d, cb)? == [conv_out], "conv bias width mismatch")?;
                used.insert(cb.clone());
            }
            if let Some(pn) = pre_norm {
                validate_norm(&d, pn, conv_out, &mut used)?;
            }
            let (mid, in1) = validate_linear(&d, first, &mut used)?;
            let (proj, in2) = validate_linear(&d, second, &mut used)?;
            require(
                "projector",
                in1 == conv_out && mid == in2,
                "conv downsample MLP width mismatch",
            )?;
            (patches / (s * s), proj)
        }
    };

    require(
        "declared_projection",
        d.declared_projection.is_none_or(|n| n == projected),
        "projected output width differs from declared projection_dim",
    )?;
    for key in d.tensors.keys() {
        let allowed_extra = d
            .allowed_extra_prefixes
            .iter()
            .any(|prefix| key.starts_with(prefix));
        require(
            key,
            used.contains(key) || allowed_extra,
            "source tensor is not declared by this complete vision topology",
        )?;
    }
    let selected = if !d.feature_layers.is_empty() {
        let max_l = *d.feature_layers.iter().max().unwrap_or(&0);
        require(
            "feature_layers",
            max_l <= d.layers.len(),
            "feature_layers index exceeds stored block inventory",
        )?;
        max_l
    } else {
        let s = d.feature_tap.unwrap_or(d.layers.len());
        require(
            "feature tap",
            s <= d.layers.len(),
            "hidden-state index exceeds actual stored block inventory",
        )?;
        s
    };

    Ok(ResolvedClip {
        definition: d,
        output_tokens,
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

#[derive(Clone)]
enum NormLayer {
    Layer(LayerNorm),
    Rms(RmsNorm),
}
impl NormLayer {
    fn new(d: &ClipDefinition, w: &NormWeights, eps: f32) -> Result<Self> {
        let scale = parameter(d, &w.scale)?;
        match w.kind {
            NormKind::LayerNorm => {
                let bias = w.bias.as_ref().map(|b| parameter(d, b)).transpose()?;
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

#[derive(Clone, Copy)]
struct PatchGrid {
    height: usize,
    width: usize,
}

impl PatchGrid {
    fn square(edge: usize) -> Self {
        Self {
            height: edge,
            width: edge,
        }
    }

    fn count(self) -> usize {
        self.height * self.width
    }
}

fn build_2d_rope_tables(
    grid: PatchGrid,
    head_dim: usize,
    theta: f32,
    swap_hw: bool,
    cls_prefix: bool,
    cls_suffix: bool,
) -> (Vec<f32>, Vec<f32>) {
    let n_patches = grid.count();
    let total = n_patches + usize::from(cls_prefix) + usize::from(cls_suffix);
    let quarter = head_dim / 4;
    let half = head_dim / 2;
    let mut cos = vec![1.0f32; total * half];
    let mut sin = vec![0.0f32; total * half];
    let inv_freq = vision_inverse_frequencies(head_dim, theta);
    for p in 0..n_patches {
        let row = (p / grid.width) as f32;
        let col = (p % grid.width) as f32;
        let (a, b) = if swap_hw { (col, row) } else { (row, col) };
        let dst = (p + usize::from(cls_prefix)) * half;
        for (i, &freq) in inv_freq.iter().enumerate() {
            let ang_a = a * freq;
            cos[dst + i] = ang_a.cos();
            sin[dst + i] = ang_a.sin();
            let ang_b = b * freq;
            cos[dst + quarter + i] = ang_b.cos();
            sin[dst + quarter + i] = ang_b.sin();
        }
    }
    (cos, sin)
}

fn vision_inverse_frequencies(head_dim: usize, theta: f32) -> Vec<f32> {
    (0..head_dim / 4)
        .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / (head_dim / 2) as f32))
        .collect()
}

#[derive(Clone, Copy)]
enum RopeMode {
    /// GGML `GGML_ROPE_TYPE_VISION` (`n_dims = head_dim / 2`): pairs `(i, i + head_dim/2)`.
    GgmlVision,
    /// Two independent NeoX halves (`[0..D/2]` and `[D/2..D]`), e.g. Gemma 4V.
    SplitNeoX,
    /// Interleaved pairs across full head dim (`(2i, 2i+1)`), e.g. Pixtral / Llama 4.
    Interleaved,
}

fn apply_vision_rope(
    op: &mut OpBuilder<'_>,
    x: &Value,
    cos: &Value,
    sin: &Value,
    head_dim: i64,
    mode: RopeMode,
) -> Result<Value> {
    // x: [B, H, S, D], cos/sin: [1, 1, S, D/2]
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    match mode {
        RopeMode::GgmlVision => {
            // Pairs `(i, i + D/2)` across full head width D, matching GGML_ROPE_TYPE_VISION.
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
        RopeMode::SplitNeoX => {
            // Two independent NeoX halves: [0..half] (axis A) and [half..D] (axis B).
            let x_a = op.onnx(
                "Slice",
                &[
                    Input::Value(x),
                    Input::Ints(&[0]),
                    Input::Ints(&[half]),
                    Input::Ints(&[3]),
                ],
                &[],
            )?;
            let x_b = op.onnx(
                "Slice",
                &[
                    Input::Value(x),
                    Input::Ints(&[half]),
                    Input::Ints(&[head_dim]),
                    Input::Ints(&[3]),
                ],
                &[],
            )?;
            let cos_a = op.onnx(
                "Slice",
                &[
                    Input::Value(cos),
                    Input::Ints(&[0]),
                    Input::Ints(&[quarter]),
                    Input::Ints(&[3]),
                ],
                &[],
            )?;
            let sin_a = op.onnx(
                "Slice",
                &[
                    Input::Value(sin),
                    Input::Ints(&[0]),
                    Input::Ints(&[quarter]),
                    Input::Ints(&[3]),
                ],
                &[],
            )?;
            let cos_b = op.onnx(
                "Slice",
                &[
                    Input::Value(cos),
                    Input::Ints(&[quarter]),
                    Input::Ints(&[half]),
                    Input::Ints(&[3]),
                ],
                &[],
            )?;
            let sin_b = op.onnx(
                "Slice",
                &[
                    Input::Value(sin),
                    Input::Ints(&[quarter]),
                    Input::Ints(&[half]),
                    Input::Ints(&[3]),
                ],
                &[],
            )?;
            let rot_half =
                |op: &mut OpBuilder<'_>, seg: &Value, c: &Value, s: &Value| -> Result<Value> {
                    let s1 = op.onnx(
                        "Slice",
                        &[
                            Input::Value(seg),
                            Input::Ints(&[0]),
                            Input::Ints(&[quarter]),
                            Input::Ints(&[3]),
                        ],
                        &[],
                    )?;
                    let s2 = op.onnx(
                        "Slice",
                        &[
                            Input::Value(seg),
                            Input::Ints(&[quarter]),
                            Input::Ints(&[half]),
                            Input::Ints(&[3]),
                        ],
                        &[],
                    )?;
                    let a = op.mul(&s1, c)?;
                    let b = op.mul(&s2, s)?;
                    let r1 = op.sub(&a, &b)?;
                    let c2 = op.mul(&s2, c)?;
                    let d2 = op.mul(&s1, s)?;
                    let r2 = op.add(&c2, &d2)?;
                    op.onnx(
                        "Concat",
                        &[Input::Value(&r1), Input::Value(&r2)],
                        &[("axis", Attribute::Int(-1))],
                    )
                };
            let ra = rot_half(op, &x_a, &cos_a, &sin_a)?;
            let rb = rot_half(op, &x_b, &cos_b, &sin_b)?;
            op.onnx(
                "Concat",
                &[Input::Value(&ra), Input::Value(&rb)],
                &[("axis", Attribute::Int(-1))],
            )
        }
        RopeMode::Interleaved => {
            // Interleaved pairs across full D: (x[2i], x[2i+1]).
            let x_even = op.onnx(
                "Slice",
                &[
                    Input::Value(x),
                    Input::Ints(&[0]),
                    Input::Ints(&[head_dim]),
                    Input::Ints(&[3]),
                    Input::Ints(&[2]),
                ],
                &[],
            )?;
            let x_odd = op.onnx(
                "Slice",
                &[
                    Input::Value(x),
                    Input::Ints(&[1]),
                    Input::Ints(&[head_dim]),
                    Input::Ints(&[3]),
                    Input::Ints(&[2]),
                ],
                &[],
            )?;
            let ec = op.mul(&x_even, cos)?;
            let os = op.mul(&x_odd, sin)?;
            let r_even = op.sub(&ec, &os)?;
            let es = op.mul(&x_even, sin)?;
            let oc = op.mul(&x_odd, cos)?;
            let r_odd = op.add(&es, &oc)?;
            let r_even_u = op.onnx(
                "Unsqueeze",
                &[Input::Value(&r_even), Input::Ints(&[4])],
                &[],
            )?;
            let r_odd_u = op.onnx("Unsqueeze", &[Input::Value(&r_odd), Input::Ints(&[4])], &[])?;
            let stacked = op.onnx(
                "Concat",
                &[Input::Value(&r_even_u), Input::Value(&r_odd_u)],
                &[("axis", Attribute::Int(4))],
            )?;
            op.reshape_to(&stacked, &[0, 0, -1, head_dim])
        }
    }
}

#[derive(Clone)]
enum AttnProj {
    Separate {
        query: Linear,
        key: Linear,
        value: Linear,
    },
    Fused {
        qkv: Linear,
    },
}

#[derive(Clone)]
struct ClipAttention {
    proj: AttnProj,
    q_norm: Option<(NormLayer, bool)>,
    k_norm: Option<(NormLayer, bool)>,
    output: Linear,
    heads: i64,
    width: i64,
    hidden: i64,
    kq_scale: f32,
}
impl ClipAttention {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        input: Value,
        rope: Option<(&Value, &Value, RopeMode)>,
        visibility: Option<&Value>,
    ) -> Result<Value> {
        op.type_info(&input)?;
        let (mut q, mut k, v) = match &self.proj {
            AttnProj::Separate { query, key, value } => (
                query.forward(op, input.clone())?,
                key.forward(op, input.clone())?,
                value.forward(op, input)?,
            ),
            AttnProj::Fused { qkv } => {
                let packed = qkv.forward(op, input)?;
                let q = op.onnx(
                    "Slice",
                    &[
                        Input::Value(&packed),
                        Input::Ints(&[0]),
                        Input::Ints(&[self.hidden]),
                        Input::Ints(&[2]),
                    ],
                    &[],
                )?;
                let k = op.onnx(
                    "Slice",
                    &[
                        Input::Value(&packed),
                        Input::Ints(&[self.hidden]),
                        Input::Ints(&[2 * self.hidden]),
                        Input::Ints(&[2]),
                    ],
                    &[],
                )?;
                let v = op.onnx(
                    "Slice",
                    &[
                        Input::Value(&packed),
                        Input::Ints(&[2 * self.hidden]),
                        Input::Ints(&[3 * self.hidden]),
                        Input::Ints(&[2]),
                    ],
                    &[],
                )?;
                (q, k, v)
            }
        };
        if let Some((qn, true)) = &self.q_norm {
            q = qn.forward(op, q)?;
        }
        if let Some((kn, true)) = &self.k_norm {
            k = kn.forward(op, k)?;
        }
        let mut q = op.reshape_to(&q, &[0, -1, self.heads, self.width])?;
        let mut k = op.reshape_to(&k, &[0, -1, self.heads, self.width])?;
        if let Some((qn, false)) = &self.q_norm {
            q = qn.forward(op, q)?;
        }
        if let Some((kn, false)) = &self.k_norm {
            k = kn.forward(op, k)?;
        }
        let mut q = op.transpose(&q, &[0, 2, 1, 3])?;
        let mut k = op.transpose(&k, &[0, 2, 1, 3])?;
        if let Some((cos, sin, neox)) = rope {
            q = apply_vision_rope(op, &q, cos, sin, self.width, neox)?;
            k = apply_vision_rope(op, &k, cos, sin, self.width, neox)?;
        }
        let k_t = op.transpose(&k, &[0, 1, 3, 2])?;
        let v = op.reshape_to(&v, &[0, -1, self.heads, self.width])?;
        let v = op.transpose(&v, &[0, 2, 1, 3])?;
        let mut scores = op.matmul(&q, &k_t)?;
        if (self.kq_scale - 1.0).abs() > 1e-7 {
            scores = op.onnx(
                "Mul",
                &[Input::Value(&scores), Input::F32(self.kq_scale)],
                &[],
            )?;
        }
        if let Some(visibility) = visibility {
            scores = op.onnx(
                "Where",
                &[
                    Input::Value(visibility),
                    Input::Value(&scores),
                    Input::F32(f32::NEG_INFINITY),
                ],
                &[],
            )?;
        }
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
enum BlockFfn {
    TwoLayer(Mlp),
    Gated {
        gate: Linear,
        up: Linear,
        down: Linear,
        activation: Activation,
    },
}
impl BlockFfn {
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        match self {
            Self::TwoLayer(mlp) => mlp.forward(op, input),
            Self::Gated {
                gate,
                up,
                down,
                activation,
            } => {
                let g = gate.forward(op, input.clone())?;
                let g = activation.forward(op, g)?;
                let u = up.forward(op, input)?;
                let h = op.mul(&g, &u)?;
                down.forward(op, h)
            }
        }
    }
}

#[derive(Clone)]
struct ClipBlock {
    norm1: NormLayer,
    attention: ClipAttention,
    ls1: Option<Parameter>,
    norm2: NormLayer,
    ffn: BlockFfn,
    ls2: Option<Parameter>,
}
impl ClipBlock {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        input: Value,
        rope: Option<(&Value, &Value, RopeMode)>,
        visibility: Option<&Value>,
    ) -> Result<Value> {
        op.type_info(&input)?;
        let normalized = self.norm1.forward(op, input.clone())?;
        let mut attended = self.attention.forward(op, normalized, rope, visibility)?;
        if let Some(ls1) = &self.ls1 {
            let s = nn::read_parameter(op, ls1, DataType::Float32)?;
            attended = op.mul(&attended, &s)?;
        }
        let residual = op.add(&input, &attended)?;
        let normalized = self.norm2.forward(op, residual.clone())?;
        let mut projected = self.ffn.forward(op, normalized)?;
        if let Some(ls2) = &self.ls2 {
            let s = nn::read_parameter(op, ls2, DataType::Float32)?;
            projected = op.mul(&projected, &s)?;
        }
        op.add(&residual, &projected)
    }
}

/// Semantic observations are returned edges, not recoverable SSA spellings.
pub struct ClipFeatures {
    pub encoder_input: Value,
    pub encoder_features: Value,
    pub patch_features: Value,
}

#[derive(Clone)]
enum ClsModule {
    None,
    Prefix(Parameter),
    Suffix(Parameter),
}

#[derive(Clone)]
enum PosModule {
    None,
    Table1D { param: Parameter, resize_2d: bool },
    Separable2D { param: Parameter },
}

#[derive(Clone, Copy)]
struct WindowAttention {
    patch_edge: usize,
    full_every: std::num::NonZeroUsize,
}

// Coarse feasibility bound for this dense lowering, not a whole-graph budget.
const MAX_WINDOW_ATTENTION_BYTES: usize = 512 * 1024 * 1024;

/// Spatial and resource constraints for a batch-one Float32 windowed projector.
#[derive(Clone, Copy)]
pub struct WindowedVisionGeometry {
    patch: usize,
    merge: usize,
    window: WindowAttention,
    heads: usize,
}

impl WindowedVisionGeometry {
    pub fn patch_size(self) -> usize {
        self.patch
    }

    pub fn spatial_merge(self) -> usize {
        self.merge
    }

    /// Validate the planned rectangle and return its exact projected row count.
    pub fn feature_rows(self, pixels: (usize, usize)) -> Result<usize> {
        let grid = self.admit_grid(pixels)?;
        Ok(grid.count() / self.merge / self.merge)
    }

    fn admit_grid(self, (width, height): (usize, usize)) -> Result<PatchGrid> {
        let alignment = self.patch * self.merge;
        require(
            "window attention",
            [width, height]
                .into_iter()
                .all(|extent| extent > 0 && extent.is_multiple_of(alignment)),
            &format!(
                "image {width}x{height} and window edge {} must be positive multiples of the {alignment}-pixel patch/merge alignment",
                self.window.patch_edge * self.patch,
            ),
        )?;
        let grid = PatchGrid {
            height: height / self.patch,
            width: width / self.patch,
        };
        require(
            "window attention",
            width <= i64::MAX as usize
                && height <= i64::MAX as usize
                && grid
                    .height
                    .checked_mul(grid.width)
                    .is_some_and(|n| n <= i64::MAX as usize),
            "image grid exceeds the ONNX dimension range",
        )?;
        let visibility_bytes = if self.window.full_every.get() > 1 {
            size_of::<bool>()
        } else {
            0
        };
        // Scaled/masked scores and probabilities, plus one shared visibility plane.
        let bytes = grid.count().checked_mul(grid.count()).and_then(|cells| {
            self.heads
                .checked_mul(3 * size_of::<f32>())
                .and_then(|n| n.checked_add(visibility_bytes))
                .and_then(|bytes_per_cell| cells.checked_mul(bytes_per_cell))
        });
        if bytes.is_none_or(|n| n > MAX_WINDOW_ATTENTION_BYTES) {
            return Err(bad(
                "window attention",
                &format!(
                    "{width}x{height} pixels ({}x{} patches) with {} heads requires {} for dense FP32 scores and visibility at batch 1, exceeding the {MAX_WINDOW_ATTENTION_BYTES}-byte limit; reduce the resolved grid or use a bounded attention lowering",
                    grid.width,
                    grid.height,
                    self.heads,
                    bytes.map_or_else(
                        || "more bytes than the platform can address".to_owned(),
                        |n| format!("{n} bytes")
                    ),
                ),
            ));
        }
        Ok(grid)
    }
}

struct SymbolicPatchGrid {
    width: Value,
    index: Value,
    rows: Value,
    columns: Value,
}

impl SymbolicPatchGrid {
    fn from_conv(op: &mut OpBuilder<'_>, patches: &Value) -> Result<Self> {
        let shape = op.shape(patches)?;
        let height = op.onnx("Gather", &[(&shape).into(), Input::I64(2)], &[])?;
        let width = op.onnx("Gather", &[(&shape).into(), Input::I64(3)], &[])?;
        let count = op.mul(&height, &width)?;
        let index = op.onnx(
            "Range",
            &[Input::I64(0), (&count).into(), Input::I64(1)],
            &[],
        )?;
        let rows = op.onnx("Div", &[(&index).into(), (&width).into()], &[])?;
        let columns = op.onnx("Mod", &[(&index).into(), (&width).into()], &[])?;
        Ok(Self {
            width,
            index,
            rows,
            columns,
        })
    }

    fn rotary(
        &self,
        op: &mut OpBuilder<'_>,
        head_dim: usize,
        theta: f32,
    ) -> Result<(Value, Value)> {
        let freq = op.constant(&TensorData::from_raw(
            DataType::Float32,
            vec![head_dim / 4],
            vision_inverse_frequencies(head_dim, theta)
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ))?;
        let mut angles = |position: &Value| {
            let position = op.cast(position, DataType::Float32)?;
            let position = op.reshape_to(&position, &[-1, 1])?;
            op.mul(&position, &freq)
        };
        let row = angles(&self.rows)?;
        let column = angles(&self.columns)?;
        let angles = op.onnx(
            "Concat",
            &[(&row).into(), (&column).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let angles = op.reshape_to(&angles, &[1, 1, -1, (head_dim / 2) as i64])?;
        Ok((op.unary("Cos", &angles)?, op.unary("Sin", &angles)?))
    }

    fn merger_order(&self, op: &mut OpBuilder<'_>, merge: i64) -> Result<Value> {
        // Decompose a merged-order offset into (group_y, group_x, dy, dx),
        // then address the corresponding patch in the original raster.
        let m = Input::I64(merge);
        let groups_wide = op.onnx("Div", &[(&self.width).into(), m], &[])?;
        let strip = op.onnx("Div", &[(&self.index).into(), m], &[])?;
        let group = op.onnx("Div", &[(&strip).into(), m], &[])?;
        let y = op.onnx("Div", &[(&group).into(), (&groups_wide).into()], &[])?;
        let x = op.onnx("Mod", &[(&group).into(), (&groups_wide).into()], &[])?;
        let dy = op.onnx("Mod", &[(&strip).into(), m], &[])?;
        let dx = op.onnx("Mod", &[(&self.index).into(), m], &[])?;
        let y = op.onnx("Mul", &[(&y).into(), m], &[])?;
        let x = op.onnx("Mul", &[(&x).into(), m], &[])?;
        let y = op.add(&y, &dy)?;
        let x = op.add(&x, &dx)?;
        let row = op.mul(&y, &self.width)?;
        op.add(&row, &x)
    }
}

impl WindowAttention {
    fn visibility(self, op: &mut OpBuilder<'_>, grid: PatchGrid) -> Result<Value> {
        let columns = grid.width.div_ceil(self.patch_edge);
        let count = grid.count();
        let bytes = count
            .checked_mul(size_of::<i64>())
            .ok_or_else(|| bad("window attention", "window ID table size overflow"))?;
        op.check_inline_budget(bytes)?;
        // Equal IDs express the same visibility as a window-major permutation,
        // without changing raster-order rotary coordinates or merger rows.
        let ids = (0..count)
            .flat_map(|patch| {
                let row = patch / grid.width;
                let column = patch % grid.width;
                let window = (row / self.patch_edge) * columns + column / self.patch_edge;
                (window as i64).to_le_bytes()
            })
            .collect();
        let keys = op.constant(&TensorData::from_raw(DataType::Int64, vec![count], ids))?;
        let queries = op.reshape_to(&keys, &[count as i64, 1])?;
        op.onnx("Equal", &[Input::Value(&queries), Input::Value(&keys)], &[])
    }

    fn symbolic_visibility(
        self,
        op: &mut OpBuilder<'_>,
        grid: &SymbolicPatchGrid,
    ) -> Result<Value> {
        let edge = Input::I64(self.patch_edge as i64);
        let last = op.onnx("Sub", &[(&grid.width).into(), Input::I64(1)], &[])?;
        let last_window = op.onnx("Div", &[(&last).into(), edge], &[])?;
        let window_columns = op.onnx("Add", &[(&last_window).into(), Input::I64(1)], &[])?;
        let row = op.onnx("Div", &[(&grid.rows).into(), edge], &[])?;
        let column = op.onnx("Div", &[(&grid.columns).into(), edge], &[])?;
        let row_base = op.mul(&row, &window_columns)?;
        let ids = op.add(&row_base, &column)?;
        let queries = op.reshape_to(&ids, &[-1, 1])?;
        op.onnx("Equal", &[(&queries).into(), (&ids).into()], &[])
    }
}

/// Reusable graph-independent encoder. All source names were resolved to
/// Parameters during construction; forward wires only actual Value handles.
#[derive(Clone)]
pub struct ClipEncoder {
    patch_weight: Parameter,
    patch_weight_temporal: Option<Parameter>,
    patch_bias: Option<Parameter>,
    input_scale_bias: Option<(f32, f32)>,
    class_token: ClsModule,
    positions: PosModule,
    rotary: VisionRotary,
    pre_norm: Option<NormLayer>,
    post_norm: Option<NormLayer>,
    blocks: Vec<ClipBlock>,
    feature_layers: Vec<usize>,
    patch_size: i64,
    grid: PatchGrid,
    window_attention: Option<WindowAttention>,
    hidden: i64,
    head_dim: usize,
}

impl Module for ClipEncoder {
    type Inputs = Value;
    type Outputs = ClipFeatures;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<ClipFeatures> {
        Ok(self.encode(op, input, None)?.0)
    }
}

impl ClipEncoder {
    fn encode(
        &self,
        op: &mut OpBuilder<'_>,
        mut input: Value,
        symbolic_window: Option<WindowAttention>,
    ) -> Result<(ClipFeatures, Option<SymbolicPatchGrid>)> {
        let input_type = op.type_info(&input)?;
        if self.window_attention.is_some() {
            let height = self.grid.height as i64 * self.patch_size;
            let width = self.grid.width as i64 * self.patch_size;
            let expected = [1, 3, height, width];
            require(
                "window attention",
                input_type.is_some_and(|info| {
                    info.dtype == DataType::Float32
                        && info.shape.len() == expected.len()
                        && info
                            .shape
                            .iter()
                            .zip(expected)
                            .all(|(dim, size)| dim.as_const() == Some(size))
                }),
                &format!(
                    "expected Float32 NCHW {expected:?} for the resolved {width}x{height} pixel grid with batch 1, got {input_type:?}; bind the exact resolved input or build a matching graph"
                ),
            )?;
        }
        if let Some((scale, bias)) = self.input_scale_bias {
            input = op.onnx("Mul", &[Input::Value(&input), Input::F32(scale)], &[])?;
            if bias != 0.0 {
                input = op.onnx("Add", &[Input::Value(&input), Input::F32(bias)], &[])?;
            }
        }
        let mut weight = nn::read_parameter(op, &self.patch_weight, DataType::Float32)?;
        if let Some(t1) = &self.patch_weight_temporal {
            let w1 = nn::read_parameter(op, t1, DataType::Float32)?;
            weight = op.add(&weight, &w1)?;
        }
        if self.patch_weight.binding().logical_shape.len() == 2 {
            weight = op.reshape_to(&weight, &[self.hidden, 3, self.patch_size, self.patch_size])?;
        }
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
        let symbolic_grid = symbolic_window
            .map(|_| SymbolicPatchGrid::from_conv(op, &patches))
            .transpose()?;
        let patches = op.reshape_to(&patches, &[0, self.hidden, -1])?;
        let patches = op.transpose(&patches, &[0, 2, 1])?;

        let combined = match &self.class_token {
            ClsModule::None => patches,
            ClsModule::Prefix(cls_param) | ClsModule::Suffix(cls_param) => {
                let cls = nn::read_parameter(op, cls_param, DataType::Float32)?;
                let cls = op.reshape_to(&cls, &[1, 1, self.hidden])?;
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
                if matches!(self.class_token, ClsModule::Prefix(_)) {
                    op.onnx(
                        "Concat",
                        &[Input::Value(&cls), Input::Value(&patches)],
                        &[("axis", Attribute::Int(1))],
                    )?
                } else {
                    op.onnx(
                        "Concat",
                        &[Input::Value(&patches), Input::Value(&cls)],
                        &[("axis", Attribute::Int(1))],
                    )?
                }
            }
        };

        let n_patches = self.grid.count();
        let has_cls = !matches!(self.class_token, ClsModule::None);
        let positioned = match &self.positions {
            PosModule::None => combined,
            PosModule::Table1D { param, resize_2d } => {
                let pos = nn::read_parameter(op, param, DataType::Float32)?;
                let pos_rows = param.binding().logical_shape[0];
                let expected = n_patches + usize::from(has_cls);
                let pos = if *resize_2d && pos_rows != expected {
                    // Bilinear resize square 2D position table `[S*S, C]` -> `[grid*grid, C]`.
                    let side = (pos_rows as f64).sqrt().round() as i64;
                    let p4 = op.reshape_to(&pos, &[1, side, side, self.hidden])?;
                    let p4 = op.transpose(&p4, &[0, 3, 1, 2])?;
                    let target = [
                        1i64,
                        self.hidden,
                        self.grid.height as i64,
                        self.grid.width as i64,
                    ];
                    let resized = op.onnx(
                        "Resize",
                        &[
                            Input::Value(&p4),
                            Input::Missing,
                            Input::Missing,
                            Input::Ints(&target),
                        ],
                        &[
                            ("mode", Attribute::String("linear".into())),
                            (
                                "coordinate_transformation_mode",
                                Attribute::String("align_corners".into()),
                            ),
                        ],
                    )?;
                    let resized = op.transpose(&resized, &[0, 2, 3, 1])?;
                    op.reshape_to(&resized, &[n_patches as i64, self.hidden])?
                } else {
                    pos
                };
                op.add(&combined, &pos)?
            }
            PosModule::Separable2D { param } => {
                let tbl = nn::read_parameter(op, param, DataType::Float32)?;
                let pshape = param.binding().logical_shape.as_slice();
                let side = if pshape.len() == 3 {
                    pshape[1] as i64
                } else {
                    (pshape[0] / 2) as i64
                };
                let tbl3 = op.reshape_to(&tbl, &[2, side, self.hidden])?;
                let tbl_x = op.onnx(
                    "Gather",
                    &[Input::Value(&tbl3), Input::I64(0)],
                    &[("axis", Attribute::Int(0))],
                )?;
                let tbl_y = op.onnx(
                    "Gather",
                    &[Input::Value(&tbl3), Input::I64(1)],
                    &[("axis", Attribute::Int(0))],
                )?;
                let needed = n_patches
                    .checked_mul(16)
                    .ok_or_else(|| bad("positions", "separable 2D position table overflow"))?;
                op.check_inline_budget(needed)?;
                let mut px = Vec::with_capacity(n_patches);
                let mut py = Vec::with_capacity(n_patches);
                for r in 0..self.grid.height {
                    for c in 0..self.grid.width {
                        px.push(c as i64);
                        py.push(r as i64);
                    }
                }
                let idx_x = op.constant(&TensorData::from_raw(
                    DataType::Int64,
                    vec![n_patches],
                    px.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))?;
                let idx_y = op.constant(&TensorData::from_raw(
                    DataType::Int64,
                    vec![n_patches],
                    py.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))?;
                let ex = op.onnx(
                    "Gather",
                    &[Input::Value(&tbl_x), Input::Value(&idx_x)],
                    &[("axis", Attribute::Int(0))],
                )?;
                let ey = op.onnx(
                    "Gather",
                    &[Input::Value(&tbl_y), Input::Value(&idx_y)],
                    &[("axis", Attribute::Int(0))],
                )?;
                let pos = op.add(&ex, &ey)?;
                op.add(&combined, &pos)?
            }
        };

        let encoder_input = match &self.pre_norm {
            Some(norm) => norm.forward(op, positioned)?,
            None => positioned,
        };

        let rope_tensors = match self.rotary {
            VisionRotary::None => None,
            VisionRotary::GgmlVision { theta } if symbolic_grid.is_some() => {
                let grid = symbolic_grid.as_ref().expect("checked symbolic grid");
                let (cos, sin) = grid.rotary(op, self.head_dim, theta)?;
                Some((cos, sin, RopeMode::GgmlVision))
            }
            VisionRotary::GgmlVision { theta } => {
                let cls_prefix = matches!(self.class_token, ClsModule::Prefix(_));
                let cls_suffix = matches!(self.class_token, ClsModule::Suffix(_));
                let total = n_patches + usize::from(cls_prefix) + usize::from(cls_suffix);
                let half = self.head_dim / 2;
                let needed = total
                    .checked_mul(half)
                    .and_then(|n| n.checked_mul(8))
                    .ok_or_else(|| bad("rotary", "2D RoPE constant size overflow"))?;
                op.check_inline_budget(needed)?;
                let (cos_v, sin_v) = build_2d_rope_tables(
                    self.grid,
                    self.head_dim,
                    theta,
                    false,
                    cls_prefix,
                    cls_suffix,
                );
                let cos = op.constant(&TensorData::from_raw(
                    DataType::Float32,
                    vec![1, 1, total, half],
                    cos_v.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))?;
                let sin = op.constant(&TensorData::from_raw(
                    DataType::Float32,
                    vec![1, 1, total, half],
                    sin_v.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))?;
                Some((cos, sin, RopeMode::GgmlVision))
            }
            VisionRotary::Rope2D {
                theta,
                neox,
                swap_hw,
            } => {
                let cls_prefix = matches!(self.class_token, ClsModule::Prefix(_));
                let cls_suffix = matches!(self.class_token, ClsModule::Suffix(_));
                let total = n_patches + usize::from(cls_prefix) + usize::from(cls_suffix);
                let half = self.head_dim / 2;
                let needed = total
                    .checked_mul(half)
                    .and_then(|n| n.checked_mul(8))
                    .ok_or_else(|| bad("rotary", "2D RoPE constant size overflow"))?;
                op.check_inline_budget(needed)?;
                let (cos_v, sin_v) = build_2d_rope_tables(
                    self.grid,
                    self.head_dim,
                    theta,
                    swap_hw,
                    cls_prefix,
                    cls_suffix,
                );
                let cos = op.constant(&TensorData::from_raw(
                    DataType::Float32,
                    vec![1, 1, total, half],
                    cos_v.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))?;
                let sin = op.constant(&TensorData::from_raw(
                    DataType::Float32,
                    vec![1, 1, total, half],
                    sin_v.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))?;
                Some((
                    cos,
                    sin,
                    if neox {
                        RopeMode::SplitNeoX
                    } else {
                        RopeMode::Interleaved
                    },
                ))
            }
        };

        let mut hidden = encoder_input.clone();
        let mut tapped = Vec::new();
        let window_visibility = self
            .window_attention
            .or(symbolic_window)
            .filter(|window| window.full_every.get() > 1)
            .map(|window| -> Result<_> {
                let visibility = match &symbolic_grid {
                    Some(grid) => window.symbolic_visibility(op, grid)?,
                    None => window.visibility(op, self.grid)?,
                };
                Ok((window, visibility))
            })
            .transpose()?;
        for (idx, block) in self.blocks.iter().enumerate() {
            if self.feature_layers.contains(&idx) {
                tapped.push(hidden.clone());
            }
            let rope_ref = rope_tensors.as_ref().map(|(c, s, n)| (c, s, *n));
            let visibility = window_visibility
                .as_ref()
                .filter(|(window, _)| !(idx + 1).is_multiple_of(window.full_every.get()))
                .map(|(_, visibility)| visibility);
            hidden = block.forward(op, hidden, rope_ref, visibility)?;
        }
        if self.feature_layers.contains(&self.blocks.len()) {
            tapped.push(hidden.clone());
        }
        if !tapped.is_empty() {
            let refs: Vec<Input<'_>> = tapped.iter().map(Input::Value).collect();
            hidden = op.onnx("Concat", &refs, &[("axis", Attribute::Int(-1))])?;
        }
        if let Some(post) = &self.post_norm {
            hidden = post.forward(op, hidden)?;
        }

        let patch_features = match &self.class_token {
            ClsModule::None => hidden.clone(),
            ClsModule::Prefix(_) => op.onnx(
                "Slice",
                &[
                    Input::Value(&hidden),
                    Input::Ints(&[1]),
                    Input::Ints(&[i64::MAX]),
                    Input::Ints(&[1]),
                ],
                &[],
            )?,
            ClsModule::Suffix(_) => op.onnx(
                "Slice",
                &[
                    Input::Value(&hidden),
                    Input::Ints(&[0]),
                    Input::Ints(&[n_patches as i64]),
                    Input::Ints(&[1]),
                ],
                &[],
            )?,
        };
        Ok((
            ClipFeatures {
                encoder_input,
                encoder_features: hidden,
                patch_features,
            },
            symbolic_grid,
        ))
    }
}

#[derive(Clone, Copy)]
enum ProjectionGrid<'a> {
    Fixed(PatchGrid),
    Symbolic(&'a SymbolicPatchGrid),
}

fn spatial_merge_2d(
    op: &mut OpBuilder<'_>,
    x: Value,
    grid: ProjectionGrid<'_>,
    merge: usize,
    channels: usize,
) -> Result<Value> {
    if merge <= 1 {
        return Ok(x);
    }
    let m = merge as i64;
    let c = channels as i64;
    let (ordered, rows) = match grid {
        ProjectionGrid::Fixed(grid) => {
            let gh = (grid.height / merge) as i64;
            let gw = (grid.width / merge) as i64;
            let reshaped = op.reshape_to(&x, &[0, gh, m, gw, m, c])?;
            (op.transpose(&reshaped, &[0, 1, 3, 2, 4, 5])?, gh * gw)
        }
        ProjectionGrid::Symbolic(grid) => {
            let order = grid.merger_order(op, m)?;
            let gathered = op.onnx(
                "Gather",
                &[(&x).into(), (&order).into()],
                &[("axis", Attribute::Int(1))],
            )?;
            (gathered, -1)
        }
    };
    op.reshape_to(&ordered, &[0, rows, m * m * c])
}

fn spatial_unfold_nchw_2d(
    op: &mut OpBuilder<'_>,
    x: Value,
    grid: usize,
    merge: usize,
    channels: usize,
) -> Result<Value> {
    if merge <= 1 {
        return Ok(x);
    }
    // Channel-major NCHW unfold matching Pixtral/Mistral3 `F.unfold`:
    // `[B, gh, m, gw, m, C]` -> `[B, gh, gw, C, m, m]` -> `[B, gh*gw, C*m*m]`.
    let gh = (grid / merge) as i64;
    let m = merge as i64;
    let c = channels as i64;
    let reshaped = op.reshape_to(&x, &[0, gh, m, gh, m, c])?;
    let permuted = op.transpose(&reshaped, &[0, 1, 3, 5, 2, 4])?;
    op.reshape_to(&permuted, &[0, gh * gh, c * m * m])
}

fn build_2d_sin_cos_pos_embd(grid: usize, dim: usize) -> Vec<f32> {
    let n = grid * grid;
    let mut out = vec![0.0f32; n * dim];
    let half = dim / 2;
    let quarter = half / 2;
    if quarter == 0 {
        return out;
    }
    let omega: Vec<f32> = (0..quarter)
        .map(|i| 1.0f32 / 10_000.0f32.powf((i as f32) / (quarter as f32)))
        .collect();
    for p in 0..n {
        let r = (p / grid) as f32;
        let c = (p % grid) as f32;
        let base = p * dim;
        for (i, &w) in omega.iter().enumerate() {
            let ar = r * w;
            out[base + i] = ar.sin();
            out[base + quarter + i] = ar.cos();
            let ac = c * w;
            out[base + half + i] = ac.sin();
            out[base + half + quarter + i] = ac.cos();
        }
    }
    out
}

#[derive(Clone)]
enum AvgPoolProj {
    Standard(Linear),
    Transposed {
        weight: Parameter,
        bias: Option<Parameter>,
    },
}

#[derive(Clone)]
enum ProjectorModule {
    Mlp {
        pre_norm: Option<NormLayer>,
        mlp: Mlp,
        spatial_merge: usize,
        merge_before_norm: bool,
        in_channels: usize,
    },
    AvgPool2dLinear {
        kernel_size: usize,
        grid: usize,
        in_channels: usize,
        norm: NormLayer,
        projection: AvgPoolProj,
    },
    SingleLinear {
        spatial_merge: usize,
        grid: usize,
        in_channels: usize,
        norm: Option<NormLayer>,
        projection: Linear,
    },
    SwiGlu {
        spatial_merge: usize,
        grid: usize,
        in_channels: usize,
        norm: Option<NormLayer>,
        gate_up: Linear,
        down: Linear,
        half_width: i64,
        swapped: bool,
    },
    PatchMergerMlp {
        spatial_merge: usize,
        grid: usize,
        in_channels: usize,
        norm: NormLayer,
        merger: Linear,
        mlp: Mlp,
    },
    Resampler {
        query: Parameter,
        kv_proj: Linear,
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        out_proj: Linear,
        norm_q: NormLayer,
        norm_kv: NormLayer,
        post_norm: Option<NormLayer>,
        proj: Option<Linear>,
        grid: usize,
        heads: i64,
        head_dim: i64,
        r_dim: i64,
    },
    ConvDownsampleMlp {
        conv_weight: Parameter,
        conv_bias: Option<Parameter>,
        stride: usize,
        grid: usize,
        in_channels: usize,
        pre_norm: Option<NormLayer>,
        mlp: Mlp,
    },
}

impl ProjectorModule {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        mut x: Value,
        patch_grid: ProjectionGrid<'_>,
    ) -> Result<Value> {
        match self {
            Self::Mlp {
                pre_norm,
                mlp,
                spatial_merge,
                merge_before_norm,
                in_channels,
            } => {
                if *merge_before_norm {
                    x = spatial_merge_2d(op, x, patch_grid, *spatial_merge, *in_channels)?;
                }
                if let Some(norm) = pre_norm {
                    x = norm.forward(op, x)?;
                }
                if !*merge_before_norm {
                    x = spatial_merge_2d(op, x, patch_grid, *spatial_merge, *in_channels)?;
                }
                mlp.forward(op, x)
            }
            Self::AvgPool2dLinear {
                kernel_size,
                grid,
                in_channels,
                norm,
                projection,
            } => {
                let g = *grid as i64;
                let k = *kernel_size as i64;
                let c = *in_channels as i64;
                let nhwc_in = op.reshape_to(&x, &[0, g, g, c])?;
                let nchw = op.transpose(&nhwc_in, &[0, 3, 1, 2])?;
                let pooled = if *kernel_size > 1 {
                    op.onnx(
                        "AveragePool",
                        &[Input::Value(&nchw)],
                        &[
                            ("kernel_shape", Attribute::Ints(vec![k, k])),
                            ("strides", Attribute::Ints(vec![k, k])),
                        ],
                    )?
                } else {
                    nchw
                };
                let nhwc = op.transpose(&pooled, &[0, 2, 3, 1])?;
                let flat = op.reshape_to(&nhwc, &[0, (g / k) * (g / k), c])?;
                let normed = norm.forward(op, flat)?;
                match projection {
                    AvgPoolProj::Standard(linear) => linear.forward(op, normed),
                    AvgPoolProj::Transposed { weight, bias } => {
                        let w = nn::read_parameter(op, weight, DataType::Float32)?;
                        let mut out = op.matmul(&normed, &w)?;
                        if let Some(bp) = bias {
                            let b = nn::read_parameter(op, bp, DataType::Float32)?;
                            out = op.add(&out, &b)?;
                        }
                        Ok(out)
                    }
                }
            }
            Self::SingleLinear {
                spatial_merge,
                grid,
                in_channels,
                norm,
                projection,
            } => {
                x = spatial_merge_2d(
                    op,
                    x,
                    ProjectionGrid::Fixed(PatchGrid::square(*grid)),
                    *spatial_merge,
                    *in_channels,
                )?;
                if let Some(n) = norm {
                    x = n.forward(op, x)?;
                }
                projection.forward(op, x)
            }
            Self::SwiGlu {
                spatial_merge,
                grid,
                in_channels,
                norm,
                gate_up,
                down,
                half_width,
                swapped,
            } => {
                x = spatial_merge_2d(
                    op,
                    x,
                    ProjectionGrid::Fixed(PatchGrid::square(*grid)),
                    *spatial_merge,
                    *in_channels,
                )?;
                if let Some(n) = norm {
                    x = n.forward(op, x)?;
                }
                let gu = gate_up.forward(op, x)?;
                let a = op.onnx(
                    "Slice",
                    &[
                        Input::Value(&gu),
                        Input::Ints(&[0]),
                        Input::Ints(&[*half_width]),
                        Input::Ints(&[2]),
                    ],
                    &[],
                )?;
                let b = op.onnx(
                    "Slice",
                    &[
                        Input::Value(&gu),
                        Input::Ints(&[*half_width]),
                        Input::Ints(&[2 * *half_width]),
                        Input::Ints(&[2]),
                    ],
                    &[],
                )?;
                let gated = if *swapped {
                    let g = Activation::Silu.forward(op, b)?;
                    op.mul(&g, &a)?
                } else {
                    let g = Activation::Silu.forward(op, a)?;
                    op.mul(&g, &b)?
                };
                down.forward(op, gated)
            }
            Self::PatchMergerMlp {
                spatial_merge,
                grid,
                in_channels,
                norm,
                merger,
                mlp,
            } => {
                x = norm.forward(op, x)?;
                x = spatial_unfold_nchw_2d(op, x, *grid, *spatial_merge, *in_channels)?;
                x = merger.forward(op, x)?;
                mlp.forward(op, x)
            }
            Self::Resampler {
                query,
                kv_proj,
                q_proj,
                k_proj,
                v_proj,
                out_proj,
                norm_q,
                norm_kv,
                post_norm,
                proj,
                grid,
                heads,
                head_dim,
                r_dim,
            } => {
                let kv = kv_proj.forward(op, x)?;
                let kv = norm_kv.forward(op, kv)?;
                let q_raw = nn::read_parameter(op, query, DataType::Float32)?;
                let q_raw =
                    op.onnx("Unsqueeze", &[Input::Value(&q_raw), Input::Ints(&[0])], &[])?;
                let kv_shape = op.shape(&kv)?;
                let batch = op.onnx(
                    "Slice",
                    &[
                        Input::Value(&kv_shape),
                        Input::Ints(&[0]),
                        Input::Ints(&[1]),
                    ],
                    &[],
                )?;
                let num_q = query.binding().logical_shape[0] as i64;
                let q_shape = op.onnx(
                    "Concat",
                    &[Input::Value(&batch), Input::Ints(&[num_q, *r_dim])],
                    &[("axis", Attribute::Int(0))],
                )?;
                let q_exp = op.onnx(
                    "Expand",
                    &[Input::Value(&q_raw), Input::Value(&q_shape)],
                    &[],
                )?;
                let q_n = norm_q.forward(op, q_exp)?;
                // MiniCPM Resampler adds 2D sinusoidal spatial embeddings to K input only (not V).
                let r_dim_u = *r_dim as usize;
                let n_patches = (*grid) * (*grid);
                let pos_bytes = n_patches
                    .checked_mul(r_dim_u)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| bad("resampler", "2D sinusoidal table overflow"))?;
                op.check_inline_budget(pos_bytes)?;
                let pos_vals = build_2d_sin_cos_pos_embd(*grid, r_dim_u);
                let pos_2d = op.constant(&TensorData::from_raw(
                    DataType::Float32,
                    vec![1, n_patches, r_dim_u],
                    pos_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))?;
                let k_in = op.add(&kv, &pos_2d)?;
                let q = q_proj.forward(op, q_n)?;
                let k = k_proj.forward(op, k_in)?;
                let v = v_proj.forward(op, kv)?;
                let q = op.reshape_to(&q, &[0, -1, *heads, *head_dim])?;
                let q = op.transpose(&q, &[0, 2, 1, 3])?;
                let k = op.reshape_to(&k, &[0, -1, *heads, *head_dim])?;
                let k = op.transpose(&k, &[0, 2, 3, 1])?;
                let v = op.reshape_to(&v, &[0, -1, *heads, *head_dim])?;
                let v = op.transpose(&v, &[0, 2, 1, 3])?;
                let qk = op.matmul(&q, &k)?;
                let scores = op.onnx(
                    "Mul",
                    &[
                        Input::Value(&qk),
                        Input::F32(1.0 / (*head_dim as f32).sqrt()),
                    ],
                    &[],
                )?;
                let probs = op.onnx(
                    "Softmax",
                    &[Input::Value(&scores)],
                    &[("axis", Attribute::Int(-1))],
                )?;
                let pv = op.matmul(&probs, &v)?;
                let pv_t = op.transpose(&pv, &[0, 2, 1, 3])?;
                let ctx = op.reshape_to(&pv_t, &[0, 0, *r_dim])?;
                let mut out = out_proj.forward(op, ctx)?;
                if let Some(pn) = post_norm {
                    out = pn.forward(op, out)?;
                }
                if let Some(p) = proj {
                    out = p.forward(op, out)?;
                }
                Ok(out)
            }
            Self::ConvDownsampleMlp {
                conv_weight,
                conv_bias,
                stride,
                grid,
                in_channels,
                pre_norm,
                mlp,
            } => {
                let g = *grid as i64;
                let s = *stride as i64;
                let c = *in_channels as i64;
                let nhwc_in = op.reshape_to(&x, &[0, g, g, c])?;
                let nchw = op.transpose(&nhwc_in, &[0, 3, 1, 2])?;
                let cw = nn::read_parameter(op, conv_weight, DataType::Float32)?;
                let cb = conv_bias
                    .as_ref()
                    .map(|b| nn::read_parameter(op, b, DataType::Float32))
                    .transpose()?;
                let cs = conv_weight.binding().logical_shape.as_slice();
                let kh = cs[2] as i64;
                let kw = cs[3] as i64;
                let pad_h = (kh - 1) / 2;
                let pad_w = (kw - 1) / 2;
                let group = if cs[1] == 1 && *in_channels > 1 { c } else { 1 };
                let conv = op.onnx(
                    "Conv",
                    &[
                        Input::Value(&nchw),
                        Input::Value(&cw),
                        cb.as_ref().map_or(Input::Missing, Input::Value),
                    ],
                    &[
                        ("strides", Attribute::Ints(vec![s, s])),
                        ("pads", Attribute::Ints(vec![pad_h, pad_w, pad_h, pad_w])),
                        ("group", Attribute::Int(group)),
                    ],
                )?;
                let conv_out = cs[0] as i64;
                let nhwc = op.transpose(&conv, &[0, 2, 3, 1])?;
                let mut flat = op.reshape_to(&nhwc, &[0, -1, conv_out])?;
                if let Some(pn) = pre_norm {
                    flat = pn.forward(op, flat)?;
                }
                mlp.forward(op, flat)
            }
        }
    }
}

/// Encoder plus multimodal projector. Neither owns public task ports.
#[derive(Clone)]
pub struct ClipModel {
    pub encoder: ClipEncoder,
    projector: ProjectorModule,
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
        let grid = d.image_size / d.patch_size;
        let head_dim = d.hidden / d.heads;
        let kq_scale = d.kq_scale.unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());

        let mut blocks = Vec::new();
        for layer in d.layers.iter().take(c.selected) {
            let proj = match &layer.attention {
                AttentionWeights::Separate { query, key, value } => AttnProj::Separate {
                    query: affine_module(d, query)?,
                    key: affine_module(d, key)?,
                    value: affine_module(d, value)?,
                },
                AttentionWeights::Fused { qkv } => AttnProj::Fused {
                    qkv: affine_module(d, qkv)?,
                },
            };
            let q_norm = layer
                .q_norm
                .as_ref()
                .map(|n| {
                    let full_hidden = shape(d, &n.scale)?[0] == d.hidden && d.heads > 1;
                    Ok::<_, MobiusError>((NormLayer::new(d, n, d.epsilon)?, full_hidden))
                })
                .transpose()?;
            let k_norm = layer
                .k_norm
                .as_ref()
                .map(|n| {
                    let full_hidden = shape(d, &n.scale)?[0] == d.hidden && d.heads > 1;
                    Ok::<_, MobiusError>((NormLayer::new(d, n, d.epsilon)?, full_hidden))
                })
                .transpose()?;
            let ffn = match &layer.ffn {
                FfnWeights::TwoLayer {
                    up,
                    down,
                    activation,
                } => BlockFfn::TwoLayer(Mlp::new(
                    affine_module(d, up)?,
                    affine_module(d, down)?,
                    *activation,
                )?),
                FfnWeights::Gated {
                    gate,
                    up,
                    down,
                    activation,
                } => BlockFfn::Gated {
                    gate: affine_module(d, gate)?,
                    up: affine_module(d, up)?,
                    down: affine_module(d, down)?,
                    activation: *activation,
                },
            };
            blocks.push(ClipBlock {
                norm1: NormLayer::new(d, &layer.norm1, d.epsilon)?,
                attention: ClipAttention {
                    proj,
                    q_norm,
                    k_norm,
                    output: affine_module(d, &layer.attention_output)?,
                    heads: d.heads as i64,
                    width: head_dim as i64,
                    hidden: d.hidden as i64,
                    kq_scale,
                },
                ls1: layer.ls1.as_ref().map(|k| parameter(d, k)).transpose()?,
                norm2: NormLayer::new(d, &layer.norm2, d.epsilon)?,
                ffn,
                ls2: layer.ls2.as_ref().map(|k| parameter(d, k)).transpose()?,
            });
        }

        let tap_mult = if d.feature_layers.is_empty() {
            1
        } else {
            d.feature_layers.len()
        };
        let in_channels = d.hidden * tap_mult;

        let projector = match &d.projector {
            VisionProjector::Mlp {
                pre_norm,
                first,
                second,
                activation,
                spatial_merge,
                merge_before_norm,
            } => ProjectorModule::Mlp {
                pre_norm: pre_norm
                    .as_ref()
                    .map(|n| NormLayer::new(d, n, d.projector_epsilon))
                    .transpose()?,
                mlp: Mlp::new(
                    affine_module(d, first)?,
                    affine_module(d, second)?,
                    *activation,
                )?,
                spatial_merge: (*spatial_merge).max(1),
                merge_before_norm: *merge_before_norm,
                in_channels,
            },
            VisionProjector::AvgPool2dLinear {
                kernel_size,
                norm,
                projection,
                transpose_projection,
            } => {
                let proj_mod = if *transpose_projection {
                    AvgPoolProj::Transposed {
                        weight: parameter(d, &projection.weight)?,
                        bias: projection
                            .bias
                            .as_ref()
                            .map(|b| parameter(d, b))
                            .transpose()?,
                    }
                } else {
                    AvgPoolProj::Standard(affine_module(d, projection)?)
                };
                ProjectorModule::AvgPool2dLinear {
                    kernel_size: (*kernel_size).max(1),
                    grid,
                    in_channels,
                    norm: NormLayer::new(d, norm, d.projector_epsilon)?,
                    projection: proj_mod,
                }
            }
            VisionProjector::SingleLinear {
                spatial_merge,
                norm,
                projection,
            } => ProjectorModule::SingleLinear {
                spatial_merge: (*spatial_merge).max(1),
                grid,
                in_channels,
                norm: norm
                    .as_ref()
                    .map(|n| NormLayer::new(d, n, d.projector_epsilon))
                    .transpose()?,
                projection: affine_module(d, projection)?,
            },
            VisionProjector::SwiGlu {
                spatial_merge,
                norm,
                gate_up,
                down,
                swapped,
            } => {
                let half_width = (shape(d, &gate_up.weight)?[0] / 2) as i64;
                ProjectorModule::SwiGlu {
                    spatial_merge: (*spatial_merge).max(1),
                    grid,
                    in_channels,
                    norm: norm
                        .as_ref()
                        .map(|n| NormLayer::new(d, n, d.projector_epsilon))
                        .transpose()?,
                    gate_up: affine_module(d, gate_up)?,
                    down: affine_module(d, down)?,
                    half_width,
                    swapped: *swapped,
                }
            }
            VisionProjector::PatchMergerMlp {
                spatial_merge,
                norm,
                merger,
                first,
                second,
                activation,
            } => ProjectorModule::PatchMergerMlp {
                spatial_merge: (*spatial_merge).max(1),
                grid,
                in_channels,
                norm: NormLayer::new(d, norm, d.projector_epsilon)?,
                merger: affine_module(d, merger)?,
                mlp: Mlp::new(
                    affine_module(d, first)?,
                    affine_module(d, second)?,
                    *activation,
                )?,
            },
            VisionProjector::Resampler(res) => {
                let ResamplerWeights {
                    query,
                    kv_proj,
                    q_proj,
                    k_proj,
                    v_proj,
                    out_proj,
                    norm_q,
                    norm_kv,
                    post_norm,
                    proj,
                    heads,
                } = res.as_ref();
                let r_dim = shape(d, query)?[1];
                ProjectorModule::Resampler {
                    query: parameter(d, query)?,
                    kv_proj: affine_module(d, kv_proj)?,
                    q_proj: affine_module(d, q_proj)?,
                    k_proj: affine_module(d, k_proj)?,
                    v_proj: affine_module(d, v_proj)?,
                    out_proj: affine_module(d, out_proj)?,
                    norm_q: NormLayer::new(d, norm_q, d.projector_epsilon)?,
                    norm_kv: NormLayer::new(d, norm_kv, d.projector_epsilon)?,
                    post_norm: post_norm
                        .as_ref()
                        .map(|n| NormLayer::new(d, n, d.projector_epsilon))
                        .transpose()?,
                    proj: proj.as_ref().map(|p| affine_module(d, p)).transpose()?,
                    grid,
                    heads: *heads as i64,
                    head_dim: (r_dim / *heads) as i64,
                    r_dim: r_dim as i64,
                }
            }
            VisionProjector::ConvDownsampleMlp {
                conv_weight,
                conv_bias,
                stride,
                pre_norm,
                first,
                second,
                activation,
            } => ProjectorModule::ConvDownsampleMlp {
                conv_weight: parameter(d, conv_weight)?,
                conv_bias: conv_bias.as_ref().map(|b| parameter(d, b)).transpose()?,
                stride: (*stride).max(1),
                grid,
                in_channels,
                pre_norm: pre_norm
                    .as_ref()
                    .map(|n| NormLayer::new(d, n, d.projector_epsilon))
                    .transpose()?,
                mlp: Mlp::new(
                    affine_module(d, first)?,
                    affine_module(d, second)?,
                    *activation,
                )?,
            },
        };

        let class_token = match &d.class_token {
            ClassTokenPlacement::None => ClsModule::None,
            ClassTokenPlacement::Prefix(k) => ClsModule::Prefix(parameter(d, k)?),
            ClassTokenPlacement::Suffix(k) => ClsModule::Suffix(parameter(d, k)?),
        };
        let positions = match &d.positions {
            PositionEmbeddingKind::None => PosModule::None,
            PositionEmbeddingKind::Table1D { key, resize_2d } => PosModule::Table1D {
                param: parameter(d, key)?,
                resize_2d: *resize_2d,
            },
            PositionEmbeddingKind::Separable2D { key } => PosModule::Separable2D {
                param: parameter(d, key)?,
            },
        };

        Ok(Self {
            encoder: ClipEncoder {
                patch_weight: parameter(d, &d.patch_weight)?,
                patch_weight_temporal: d
                    .patch_weight_temporal
                    .as_ref()
                    .map(|k| parameter(d, k))
                    .transpose()?,
                patch_bias: d.patch_bias.as_ref().map(|n| parameter(d, n)).transpose()?,
                input_scale_bias: d.input_scale_bias,
                class_token,
                positions,
                rotary: d.rotary,
                pre_norm: d
                    .pre_norm
                    .as_ref()
                    .map(|n| NormLayer::new(d, n, d.epsilon))
                    .transpose()?,
                post_norm: d
                    .post_norm
                    .as_ref()
                    .map(|n| NormLayer::new(d, n, d.epsilon))
                    .transpose()?,
                blocks,
                feature_layers: d.feature_layers.clone(),
                patch_size: d.patch_size as i64,
                grid: PatchGrid::square(grid),
                window_attention: None,
                hidden: d.hidden as i64,
                head_dim,
            },
            projector,
            patch_size: d.patch_size,
            patch_rows: c.output_tokens,
            projected: c.projected,
            source_bindings: d.tensors.values().cloned().collect(),
        })
    }

    pub fn raw_patches(&self) -> usize {
        self.encoder.grid.count()
    }

    /// Specialize a raster-order MLP projector to one resolved image grid.
    /// `full_every` counts layers starting at one; other layers attend within
    /// non-overlapping, possibly clipped windows on the spatial patch grid.
    pub fn with_windowed_geometry(
        mut self,
        pixel_dimensions: (usize, usize),
        window_pixels: usize,
        full_every: std::num::NonZeroUsize,
    ) -> Result<Self> {
        let geometry = self.windowed_geometry(window_pixels, full_every)?;
        let grid = geometry.admit_grid(pixel_dimensions)?;
        self.patch_rows = grid.count() / geometry.merge / geometry.merge;
        self.encoder.grid = grid;
        self.encoder.window_attention = Some(geometry.window);
        Ok(self)
    }

    fn windowed_geometry(
        &self,
        window_pixels: usize,
        full_every: std::num::NonZeroUsize,
    ) -> Result<WindowedVisionGeometry> {
        let ProjectorModule::Mlp { spatial_merge, .. } = &self.projector else {
            return Err(bad(
                "window attention",
                "resolved grid requires a spatial MLP merger",
            ));
        };
        require(
            "window attention",
            matches!(self.encoder.class_token, ClsModule::None)
                && matches!(self.encoder.positions, PosModule::None)
                && matches!(self.encoder.rotary, VisionRotary::GgmlVision { .. }),
            "resolved grid requires patch-only GGML vision rotary coordinates without a fixed position table",
        )?;
        let merge_pixels = self
            .patch_size
            .checked_mul((*spatial_merge).max(1))
            .ok_or_else(|| {
                bad(
                    "window attention",
                    "pixel alignment exceeds the platform range",
                )
            })?;
        require(
            "window attention",
            window_pixels > 0
                && window_pixels.is_multiple_of(merge_pixels)
                && i64::try_from(window_pixels).is_ok(),
            &format!(
                "window edge {window_pixels} must be a positive INT64 multiple of the {merge_pixels}-pixel patch/merge alignment"
            ),
        )?;
        let first = self.encoder.blocks.first().ok_or_else(|| {
            bad(
                "window attention",
                "windowed vision requires at least one attention block",
            )
        })?;
        Ok(WindowedVisionGeometry {
            patch: self.patch_size,
            merge: *spatial_merge,
            window: WindowAttention {
                patch_edge: window_pixels / self.patch_size,
                full_every,
            },
            heads: first.attention.heads as usize,
        })
    }
}

impl Module for ClipModel {
    type Inputs = Value;
    type Outputs = VisionFeatures;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<VisionFeatures> {
        op.type_info(&input)?;
        let features = self.encoder.forward(op, input)?;
        self.project(op, features, ProjectionGrid::Fixed(self.encoder.grid))
    }
}

impl ClipModel {
    fn project(
        &self,
        op: &mut OpBuilder<'_>,
        features: ClipFeatures,
        grid: ProjectionGrid<'_>,
    ) -> Result<VisionFeatures> {
        let projected = self
            .projector
            .forward(op, features.patch_features.clone(), grid)?;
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
        self.build_with_batch(model, limits, false)
    }

    /// Build one reusable rectangular windowed projector. Pixel dimensions
    /// are symbolic, but callers must admit their exact grid with the returned
    /// shape budget before running this task.
    pub fn build_windowed(
        self,
        model: &ClipModel,
        limits: Limits,
        window_pixels: usize,
        full_every: std::num::NonZeroUsize,
    ) -> Result<BuiltWindowedClip> {
        require(
            "window attention",
            model.encoder.window_attention.is_none(),
            "symbolic task needs the unspecialized model; do not bind a fixed windowed grid first",
        )?;
        let geometry = model.windowed_geometry(window_pixels, full_every)?;
        let mut graph = GraphBuilder::new(limits);
        let height = graph.symbol("pixel_height")?;
        let width = graph.symbol("pixel_width")?;
        let input = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![1.into(), 3.into(), height, width],
        )?;
        let (features, grid) =
            model
                .encoder
                .encode(&mut graph.ops(), input, Some(geometry.window))?;
        let grid =
            grid.ok_or_else(|| bad("window attention", "symbolic patch grid was not emitted"))?;
        let projected =
            model.project(&mut graph.ops(), features, ProjectionGrid::Symbolic(&grid))?;
        self.emit_outputs(&mut graph, projected, model.projected)?;
        Ok(BuiltWindowedClip {
            artifact: GraphArtifact {
                graph: graph.finish()?,
                source_bindings: model.source_bindings.clone(),
            },
            geometry,
            projected_width: model.projected,
        })
    }

    /// Build the vision graph with either fixed batch=1 or dynamic multi-image batching.
    pub fn build_with_batch(
        self,
        model: &ClipModel,
        limits: Limits,
        dynamic_batch: bool,
    ) -> Result<BuiltClip> {
        require(
            "node bound",
            limits.max_nodes > 0,
            "graph expansion bound must be positive",
        )?;
        let mut graph = GraphBuilder::new(limits);
        let batch_dim = if dynamic_batch {
            graph.symbol("images")?
        } else {
            1.into()
        };
        let pixel_dimensions = (
            model.encoder.grid.width * model.patch_size,
            model.encoder.grid.height * model.patch_size,
        );
        let input = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![
                batch_dim,
                3.into(),
                pixel_dimensions.1.into(),
                pixel_dimensions.0.into(),
            ],
        )?;
        let features = model.forward(&mut graph.ops(), input)?;
        self.emit_outputs(&mut graph, features, model.projected)?;
        Ok(BuiltClip {
            artifact: GraphArtifact {
                graph: graph.finish()?,
                source_bindings: model.source_bindings.clone(),
            },
            pixel_dimensions,
            patch_size: model.patch_size,
            patch_rows: model.patch_rows,
            projected_width: model.projected,
            executed_layers: model.encoder.blocks.len(),
        })
    }

    fn emit_outputs(
        self,
        graph: &mut GraphBuilder,
        features: VisionFeatures,
        projected_width: usize,
    ) -> Result<()> {
        let projected = graph
            .ops()
            .reshape_to(&features.image_features, &[-1, projected_width as i64])?;
        graph.output("image_features", &projected)?;
        if self.observations {
            graph.output("encoder_input", &features.encoder_input)?;
            graph.output("encoder_features", &features.encoder_features)?;
            graph.output("patch_features", &features.patch_features)?;
        }
        Ok(())
    }
}
