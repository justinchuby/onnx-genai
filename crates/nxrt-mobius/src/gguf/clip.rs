//! GGUF Vision (`mmproj`) frontend covering all upstream `llama.cpp` `mtmd`
//! vision encoder and projector families (CLIP, SigLIP, Gemma 3/4V, Qwen2/2.5/3-VL,
//! Pixtral/Mistral3, InternVL, Llama4, Idefics3/SmolVLM, Cohere2V, LFM2/3-VL,
//! MiniCPMV, GLM4V/5V, Phi4, KimiVL, HunyuanVL, PaddleOCR, DeepSeek4V, etc.).
//!
//! Supports both floating (`F32`/`F16`/`BF16`) and quantized (`pkg.gguf`) weights,
//! standalone vision containers, and mixed vision+audio multimodal containers.
use crate::{
    MobiusError, Result,
    builder::Limits,
    component::{LinearWeights, TensorBinding},
    gguf::{mmproj::ProjectorRole, package_functions},
    models::clip::{
        self, AttentionWeights, ClassTokenPlacement, ClipDefinition, FfnWeights, LayerWeights,
        NormKind, NormWeights, PositionEmbeddingKind, ResamplerWeights, VisionProjector,
        VisionRotary, VisionTask,
    },
    nn::Activation,
};
use nxrt_loader::{GgufIndex, GgufMetadataValue as M};
use std::{collections::BTreeMap, num::NonZeroUsize};

#[derive(Clone, Copy, Debug)]
pub struct BuildOptions {
    pub max_layers: usize,
    pub max_tensors: usize,
    pub max_nodes: usize,
    pub max_inline_bytes: usize,
}

/// Numeric image boundary, lowered to the typed preprocessing program by a
/// package consumer. The vision graph itself accepts normalized NCHW `pixel_values`.
#[derive(Clone, Copy, Debug)]
pub enum ImageInterpolation {
    PillowBicubic,
}
impl ImageInterpolation {
    pub fn wire(self) -> &'static str {
        match self {
            Self::PillowBicubic => "pillow_bicubic",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum ImageFit {
    LongestEdgePadCeil,
}
impl ImageFit {
    pub fn wire(self) -> &'static str {
        match self {
            Self::LongestEdgePadCeil => "longest_edge_pad_ceil",
        }
    }
}

pub struct ImageContract {
    pub interpolation: ImageInterpolation,
    pub fit: ImageFit,
    pub pad_rgb: [u8; 3],
    pub image_size: usize,
    pub patch_size: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

pub struct ResolvedVision {
    pub module: clip::ClipModel,
    pub image: ImageContract,
    pub projector_type: String,
    /// Longest-edge, OpenCV float bicubic preprocessing, when declared by the source.
    pub unpadded: Option<UnpaddedImageContract>,
}

#[derive(Clone, Copy, Debug)]
pub struct UnpaddedImageContract {
    pub max_edge: u32,
    pub patch_size: usize,
    pub merge_size: usize,
    pub row_break: bool,
    pub end_marker: Option<&'static str>,
}

pub struct BuiltVision {
    pub model: clip::BuiltClip,
    pub image: ImageContract,
    pub unpadded: Option<UnpaddedImageContract>,
}

/// Opt-in windowed projector source and its no-padding pixel-area contract.
/// Resolving the source does not expose a graph or enable serving admission.
pub struct ResolvedWindowedVision {
    module: clip::ClipModel,
    limits: Limits,
    window_pixels: usize,
    full_every: NonZeroUsize,
    patch_size: usize,
    pixel_area: (usize, usize),
    pub interpolation: ImageInterpolation,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl ResolvedWindowedVision {
    pub fn patch_size(&self) -> usize {
        self.patch_size
    }

    pub fn spatial_merge(&self) -> usize {
        2
    }

    /// Inclusive pixel area bounds for the header-derived resize plan.
    pub fn pixel_area(&self) -> (usize, usize) {
        self.pixel_area
    }

    /// Compile for the plan's exact `(width, height)` before decoding pixels.
    /// The graph's input is fixed Float32 `[1, 3, height, width]`; reuse the
    /// compiled session only for this rectangle. No specializations are cached.
    pub fn build_for_pixels(&self, pixels: (usize, usize)) -> Result<clip::BuiltClip> {
        let module = self.module.clone().with_windowed_geometry(
            pixels,
            self.window_pixels,
            self.full_every,
        )?;
        let (width, height) = pixels;
        let (min, max) = self.pixel_area;
        if width
            .checked_mul(height)
            .is_none_or(|area| !(min..=max).contains(&area))
        {
            return Err(bad(
                "clip.vision.image_min_pixels / clip.vision.image_max_pixels",
                &format!(
                    "image {width}x{height} is outside the declared pixel area {min}..={max}; resize within the projector contract"
                ),
            ));
        }
        let mut built = VisionTask::default().build(&module, self.limits)?;
        package_functions::package_gguf_functions(&mut built.artifact.graph)?;
        Ok(built)
    }
}

fn bad(field: &str, detail: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("GGUF {field}: {detail}"))
}
fn integer(v: M<'_>, field: &str) -> Result<usize> {
    let n = match v {
        M::Uint8(n) => u64::from(n),
        M::Uint16(n) => u64::from(n),
        M::Uint32(n) => u64::from(n),
        M::Uint64(n) => n,
        M::Int8(n) => u64::try_from(n).map_err(|_| bad(field, "negative integer"))?,
        M::Int16(n) => u64::try_from(n).map_err(|_| bad(field, "negative integer"))?,
        M::Int32(n) => u64::try_from(n).map_err(|_| bad(field, "negative integer"))?,
        M::Int64(n) => u64::try_from(n).map_err(|_| bad(field, "negative integer"))?,
        _ => return Err(bad(field, "expected an actual integer, not bool/float")),
    };
    usize::try_from(n).map_err(|_| bad(field, "integer exceeds platform geometry"))
}
fn field<'a>(i: &GgufIndex<'a>, key: &str) -> Result<M<'a>> {
    i.metadata
        .get(key)
        .copied()
        .ok_or_else(|| bad(key, "required field is missing"))
}
fn size(i: &GgufIndex<'_>, key: &str) -> Result<usize> {
    integer(field(i, key)?, key)
}
fn opt_size(i: &GgufIndex<'_>, key: &str) -> Result<Option<usize>> {
    match i.metadata.get(key) {
        None => Ok(None),
        Some(v) => Ok(Some(integer(*v, key)?)),
    }
}
fn number(v: M<'_>, key: &str) -> Result<f32> {
    let n = match v {
        M::Float32(n) => n,
        M::Float64(n) => n as f32,
        _ => return Err(bad(key, "expected actual finite floating metadata")),
    };
    if n.is_finite() {
        Ok(n)
    } else {
        Err(bad(key, "value exceeds finite compute range"))
    }
}
fn opt_number(i: &GgufIndex<'_>, key: &str) -> Result<Option<f32>> {
    match i.metadata.get(key) {
        None => Ok(None),
        Some(v) => Ok(Some(number(*v, key)?)),
    }
}
fn boolean(i: &GgufIndex<'_>, key: &str, default: bool) -> Result<bool> {
    match i.metadata.get(key) {
        None => Ok(default),
        Some(M::Bool(v)) => Ok(*v),
        _ => Err(bad(key, "expected actual bool metadata")),
    }
}
fn rgb(i: &GgufIndex<'_>, key: &str, default: [f32; 3]) -> Result<[f32; 3]> {
    let Some(val) = i.metadata.get(key) else {
        return Ok(default);
    };
    let M::Array(a) = val else {
        return Err(bad(key, "expected three floating channels"));
    };
    let mut values = [0.; 3];
    let mut count = 0;
    for v in a.iter() {
        if count == 3 {
            return Err(bad(key, "expected exactly three channels"));
        }
        values[count] = number(v?, key)?;
        count += 1;
    }
    if count == 3 {
        Ok(values)
    } else {
        Err(bad(key, "expected exactly three channels"))
    }
}

fn opt_linear(t: &BTreeMap<String, TensorBinding>, stem: &str) -> Option<LinearWeights> {
    let w = format!("{stem}.weight");
    if !t.contains_key(&w) {
        return None;
    }
    let b = format!("{stem}.bias");
    Some(LinearWeights {
        weight: w,
        bias: t.contains_key(&b).then_some(b),
    })
}

fn req_linear(t: &BTreeMap<String, TensorBinding>, stem: &str) -> Result<LinearWeights> {
    opt_linear(t, stem)
        .ok_or_else(|| bad(&format!("{stem}.weight"), "required linear weight missing"))
}

fn opt_norm(
    t: &BTreeMap<String, TensorBinding>,
    stem: &str,
    default_kind: NormKind,
) -> Option<NormWeights> {
    let w = format!("{stem}.weight");
    if !t.contains_key(&w) {
        return None;
    }
    let b = format!("{stem}.bias");
    let has_bias = t.contains_key(&b);
    let kind = if has_bias {
        NormKind::LayerNorm
    } else {
        default_kind
    };
    Some(NormWeights {
        scale: w,
        bias: has_bias.then_some(b),
        kind,
    })
}

fn req_norm(
    t: &BTreeMap<String, TensorBinding>,
    stem: &str,
    default_kind: NormKind,
) -> Result<NormWeights> {
    opt_norm(t, stem, default_kind)
        .ok_or_else(|| bad(&format!("{stem}.weight"), "required norm scale missing"))
}

fn tensor_shape<'a>(t: &'a BTreeMap<String, TensorBinding>, key: &str) -> Result<&'a [usize]> {
    t.get(key)
        .map(|v| v.logical_shape.as_slice())
        .ok_or_else(|| bad(key, "required source tensor missing"))
}

fn default_norm_kind(proj_type: &str, hidden: usize, count: usize) -> NormKind {
    match proj_type {
        "qwen2.5vl_merger" | "pixtral" | "gemma4v" | "gemma4uv" | "lfm3vl" | "glm5v"
        | "deepseek4v" | "deepseek41v" => NormKind::RmsNorm,
        "internvl" if hidden == 3200 && count == 45 => NormKind::RmsNorm,
        _ => NormKind::LayerNorm,
    }
}

fn resolve_rotary(i: &GgufIndex<'_>, proj_type: &str, head_dim: usize) -> Result<VisionRotary> {
    let theta = opt_number(i, "clip.vision.rope.freq_base")?
        .or(opt_number(i, "clip.vision.rope_theta")?)
        .or(opt_number(i, "clip.rope.freq_base")?)
        .unwrap_or(10_000.0);
    if !head_dim.is_multiple_of(4) {
        return Ok(VisionRotary::None);
    }
    match proj_type {
        "qwen2vl_merger" | "qwen2.5vl_merger" | "qwen3vl_merger" | "glm4v" | "glm5v" | "kimivl"
        | "kimik25" | "kimik31" | "hunyuanvl" | "hy_v4_flash" | "paddleocr" | "lightonocr"
        | "dots_ocr" | "dots3note_v" | "exaone4_5" | "youtuvl" | "mimovl" | "magevl"
        | "step3vl" | "ling3vl" | "minimax_m3" | "granite4_vision" | "inkling2v" | "deepseek4v"
        | "deepseek41v" => Ok(VisionRotary::GgmlVision { theta }),
        "pixtral" => Ok(VisionRotary::Rope2D {
            theta,
            neox: false,
            swap_hw: false,
            interleave_freq: true,
        }),
        "llama4" => Ok(VisionRotary::Rope2D {
            theta,
            neox: false,
            swap_hw: true,
            interleave_freq: false,
        }),
        "gemma4v" | "gemma4uv" => Ok(VisionRotary::Rope2D {
            theta,
            neox: true,
            swap_hw: true,
            interleave_freq: false,
        }),
        _ => Ok(VisionRotary::None),
    }
}

fn resolve_projector(
    i: &GgufIndex<'_>,
    proj_type: &str,
    tensors: &BTreeMap<String, TensorBinding>,
    trunk_width: usize,
    default_norm: NormKind,
) -> Result<VisionProjector> {
    let spatial_merge = opt_size(i, "clip.vision.spatial_merge_size")?
        .or(opt_size(i, "clip.vision.projector.scale_factor")?)
        .or(opt_size(i, "clip.vision.n_merge")?)
        .unwrap_or(match proj_type {
            "gemma3" | "gemma3nv" => 4,
            "gemma4v" | "gemma4uv" => 3,
            "qwen2vl_merger" | "qwen2.5vl_merger" | "qwen3vl_merger" | "internvl" | "idefics3"
            | "llama4" | "lfm2" | "lfm3vl" | "d1omni_v" | "cohere2v" | "glm4v" | "glm5v"
            | "kimivl" | "kimik25" | "kimik31" | "hunyuanvl" | "paddleocr" | "dots_ocr"
            | "deepseek4v" | "deepseek41v" | "nemotron_v2_vl" | "exaone4_5" | "granite4_vision"
            | "mimovl" | "magevl" | "step3vl" | "ling3vl" | "youtuvl" | "minimax_m3"
            | "inkling2v" => 2,
            _ => 1,
        });

    // 1. Gemma 3 / Gemma 3nV / Gemma 4V / Gemma 4UV: AvgPool2d + RMSNorm + linear projection
    if matches!(proj_type, "gemma3" | "gemma3nv" | "gemma4v" | "gemma4uv")
        && let Some(proj) = opt_linear(tensors, "mm.input_projection")
            .or_else(|| opt_linear(tensors, "mm.soft_emb_proj"))
    {
        let norm = opt_norm(tensors, "mm.soft_emb_norm", NormKind::RmsNorm)
            .or_else(|| opt_norm(tensors, "mm.input_norm", NormKind::RmsNorm))
            .ok_or_else(|| bad("mm.soft_emb_norm.weight", "Gemma vision norm missing"))?;
        let pshape = tensor_shape(tensors, &proj.weight)?;
        let transpose = pshape.len() == 2 && pshape[0] == trunk_width && pshape[1] != trunk_width;
        return Ok(VisionProjector::AvgPool2dLinear {
            kernel_size: spatial_merge,
            norm,
            projection: proj,
            transpose_projection: transpose,
        });
    }

    // 2. MiniCPMV / Resampler family
    if tensors.contains_key("resampler.query") {
        let q_shape = tensor_shape(tensors, "resampler.query")?;
        if q_shape.len() != 2 || q_shape[1] == 0 {
            return Err(bad(
                "resampler.query",
                "expected rank-2 [num_queries, resampler_dim] tensor",
            ));
        }
        let r_dim = q_shape[1];
        let heads = opt_size(i, "clip.vision.resampler.head_count")?.unwrap_or_else(|| {
            if r_dim >= 128 && r_dim.is_multiple_of(128) {
                r_dim / 128
            } else if r_dim >= 64 && r_dim.is_multiple_of(64) {
                r_dim / 64
            } else {
                1
            }
        });
        return Ok(VisionProjector::Resampler(Box::new(ResamplerWeights {
            query: "resampler.query".into(),
            kv_proj: req_linear(tensors, "resampler.kv")?,
            q_proj: req_linear(tensors, "resampler.attn.q")?,
            k_proj: req_linear(tensors, "resampler.attn.k")?,
            v_proj: req_linear(tensors, "resampler.attn.v")?,
            out_proj: req_linear(tensors, "resampler.attn.out")?,
            norm_q: req_norm(tensors, "resampler.ln_q", NormKind::LayerNorm)?,
            norm_kv: req_norm(tensors, "resampler.ln_kv", NormKind::LayerNorm)?,
            post_norm: opt_norm(tensors, "resampler.ln_post", NormKind::LayerNorm),
            proj: opt_linear(tensors, "resampler.proj"),
            heads,
        })));
    }

    // 3. Pixtral / Mistral Small 3.1 PatchMerger + MLP
    if let Some(merger) = opt_linear(tensors, "mm.patch_merger") {
        let norm = opt_norm(tensors, "mm.input_norm", NormKind::RmsNorm)
            .ok_or_else(|| bad("mm.input_norm.weight", "Pixtral patch merger norm missing"))?;
        let first = opt_linear(tensors, "mm.1")
            .or_else(|| opt_linear(tensors, "mm.0"))
            .ok_or_else(|| bad("mm.1.weight", "Pixtral projector first linear missing"))?;
        let second = opt_linear(tensors, "mm.2")
            .ok_or_else(|| bad("mm.2.weight", "Pixtral projector second linear missing"))?;
        return Ok(VisionProjector::PatchMergerMlp {
            spatial_merge,
            norm,
            merger,
            first,
            second,
            activation: Activation::GeluTanh,
        });
    }

    // 4. Cohere2V SwiGLU-swapped projector
    if proj_type == "cohere2v"
        && let (Some(gu), Some(down)) = (opt_linear(tensors, "mm.1"), opt_linear(tensors, "mm.2"))
    {
        return Ok(VisionProjector::SwiGlu {
            spatial_merge,
            norm: opt_norm(tensors, "mm.input_norm", default_norm),
            gate_up: gu,
            down,
            swapped: true,
        });
    }

    // 5. Conv2d downsample adapter (LDP / LDPv2 / GLM-Edge)
    if let Some(conv_key) = ["mm.adapter.weight", "mm.conv.weight"]
        .into_iter()
        .find(|k| tensors.get(*k).is_some_and(|b| b.logical_shape.len() == 4))
    {
        let conv_stem = conv_key.strip_suffix(".weight").unwrap();
        let conv_bias = format!("{conv_stem}.bias");
        let first = opt_linear(tensors, "mm.0")
            .or_else(|| opt_linear(tensors, "mm.1"))
            .ok_or_else(|| bad("mm.0.weight", "conv adapter MLP first linear missing"))?;
        let second = opt_linear(tensors, "mm.2")
            .or_else(|| opt_linear(tensors, "mm.3"))
            .ok_or_else(|| bad("mm.2.weight", "conv adapter MLP second linear missing"))?;
        return Ok(VisionProjector::ConvDownsampleMlp {
            conv_weight: conv_key.into(),
            conv_bias: tensors.contains_key(&conv_bias).then_some(conv_bias),
            stride: spatial_merge.max(2),
            pre_norm: opt_norm(tensors, "mm.input_norm", NormKind::LayerNorm),
            first,
            second,
            activation: Activation::GeluErf,
        });
    }

    // 6. Single-linear projector (Idefics3 / SmolVLM / DeepSeekOCR / generic `mm.model.fc` or `mm.fc`)
    if let Some(fc) = opt_linear(tensors, "mm.model.fc")
        .or_else(|| opt_linear(tensors, "mm.fc"))
        .or_else(|| {
            if opt_linear(tensors, "mm.2").is_none() && opt_linear(tensors, "mm.1").is_none() {
                opt_linear(tensors, "mm.0")
            } else {
                None
            }
        })
    {
        let fc_shape = tensor_shape(tensors, &fc.weight)?;
        if fc_shape.len() != 2 {
            return Err(bad(&fc.weight, "expected rank-2 [out, in] linear weight"));
        }
        let fc_in = fc_shape[1];
        let inferred_merge = infer_spatial_merge(spatial_merge, trunk_width, fc_in);
        return Ok(VisionProjector::SingleLinear {
            spatial_merge: inferred_merge,
            norm: opt_norm(tensors, "mm.input_norm", default_norm),
            projection: fc,
        });
    }

    // 7. Standard & Spatial-Merge 2-Affine MLP (CLIP, SigLIP-MLP, InternVL, Qwen2VL, Qwen2.5VL,
    //    Qwen3VL, LFM2, LFM3VL, D1-Omni, Phi4, Janus-Pro, Llama4, GLM4V/5V, KimiVL, HunyuanVL, etc.)
    let pre_norm = opt_norm(tensors, "mm.input_norm", default_norm)
        .or_else(|| {
            opt_norm(tensors, "mm.0", default_norm).filter(|n| {
                tensors
                    .get(&n.scale)
                    .is_some_and(|b| b.logical_shape.len() == 1)
            })
        })
        .or_else(|| {
            opt_norm(tensors, "mm.model.mlp.0", default_norm).filter(|n| {
                tensors
                    .get(&n.scale)
                    .is_some_and(|b| b.logical_shape.len() == 1)
            })
        });

    let (first, second) = if let (Some(a), Some(b)) =
        (opt_linear(tensors, "mm.1"), opt_linear(tensors, "mm.3"))
    {
        (a, b)
    } else if let (Some(a), Some(b)) = (opt_linear(tensors, "mm.1"), opt_linear(tensors, "mm.2")) {
        (a, b)
    } else if let (Some(a), Some(b)) = (opt_linear(tensors, "mm.0"), opt_linear(tensors, "mm.2")) {
        (a, b)
    } else if let (Some(a), Some(b)) = (opt_linear(tensors, "mm.0"), opt_linear(tensors, "mm.1")) {
        (a, b)
    } else if let (Some(a), Some(b)) = (
        opt_linear(tensors, "mm.model.mlp.1"),
        opt_linear(tensors, "mm.model.mlp.3"),
    ) {
        (a, b)
    } else {
        return Err(bad(
            "mm.*",
            &format!("no supported vision projector linear weights found for '{proj_type}'"),
        ));
    };

    let first_shape = tensor_shape(tensors, &first.weight)?;
    if first_shape.len() != 2 {
        return Err(bad(
            &first.weight,
            "expected rank-2 [out, in] projector weight",
        ));
    }
    let first_in = first_shape[1];
    let inferred_merge = infer_spatial_merge(spatial_merge, trunk_width, first_in);
    let merge_before_norm = match &pre_norm {
        Some(pn) => {
            let ps = tensor_shape(tensors, &pn.scale)?;
            if ps.len() != 1 {
                return Err(bad(&pn.scale, "expected rank-1 projector norm scale"));
            }
            ps[0] == first_in
        }
        None => true,
    };
    let proj_act = match proj_type {
        "lfm2" | "lfm3vl" | "internvl" | "phi4" | "pixtral" => Activation::GeluTanh,
        "qwen2vl_merger" | "qwen2.5vl_merger" | "qwen3vl_merger" | "glm4v" | "glm5v"
        | "d1omni_v" | "mlp" | "mlp_norm" | "janus_pro" => Activation::GeluErf,
        "llama4" => Activation::GeluErf,
        _ => Activation::GeluErf,
    };
    Ok(VisionProjector::Mlp {
        pre_norm,
        first,
        second,
        activation: proj_act,
        spatial_merge: inferred_merge,
        merge_before_norm,
    })
}

fn infer_spatial_merge(declared: usize, trunk_width: usize, proj_in: usize) -> usize {
    if proj_in == trunk_width * declared * declared {
        return declared.max(1);
    }
    if proj_in == trunk_width {
        return 1;
    }
    if trunk_width > 0 && proj_in.is_multiple_of(trunk_width) {
        let ratio = proj_in / trunk_width;
        let m = (ratio as f64).sqrt().round() as usize;
        if m * m == ratio && m > 0 {
            return m;
        }
    }
    declared.max(1)
}

pub fn resolve(i: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedVision> {
    resolve_vision(i, options, false)
}

fn resolve_vision(
    i: &GgufIndex<'_>,
    options: BuildOptions,
    windowed: bool,
) -> Result<ResolvedVision> {
    if !matches!(
        i.metadata.get("general.architecture"),
        Some(M::String("clip"))
    ) {
        return Err(bad(
            "general.architecture",
            "requires actual clip container declaration",
        ));
    }
    if !boolean(i, "clip.has_vision_encoder", false)?
        || boolean(i, "clip.has_gen_audio_encoder", false)?
        || boolean(i, "clip.has_text_encoder", false)?
    {
        return Err(bad(
            "clip encoder roles",
            "vision frontend requires clip.has_vision_encoder=true without text or realtime speech-generation roles",
        ));
    }
    let has_audio = boolean(i, "clip.has_audio_encoder", false)?;
    if !boolean(i, "clip.has_llava_projector", true)? {
        return Err(bad(
            "clip.has_llava_projector",
            "requires the complete declared vision projector",
        ));
    }

    let proj_type = ProjectorRole::Vision.require(i)?.to_owned();
    let gelu = boolean(i, "clip.use_gelu", false)? || boolean(i, "clip.vision.use_gelu", false)?;
    let silu = boolean(i, "clip.use_silu", false)? || boolean(i, "clip.vision.use_silu", false)?;
    if gelu && silu {
        return Err(bad(
            "clip.use_silu",
            "contradictory activation flags: both use_gelu and use_silu are true",
        ));
    }

    let count = size(i, "clip.vision.block_count")?;
    if count == 0 || count > options.max_layers || i.tensors.len() > options.max_tensors {
        return Err(bad(
            "clip.vision.block_count",
            "stored blocks/tensors exceed positive construction bounds",
        ));
    }
    let hidden = size(i, "clip.vision.embedding_length")?;
    let ff = size(i, "clip.vision.feed_forward_length")?;
    let heads = size(i, "clip.vision.attention.head_count")?;
    if heads == 0 || !hidden.is_multiple_of(heads) {
        return Err(bad(
            "clip.vision.attention.head_count",
            "embedding_length must be divisible by positive head_count",
        ));
    }
    let head_dim = hidden / heads;

    let mut tensors = BTreeMap::new();
    for (name, t) in &i.tensors {
        tensors.insert(
            name.clone(),
            TensorBinding {
                name: name.clone(),
                storage_dtype: t.storage.dtype,
                storage_shape: t.storage.shape.clone(),
                logical_shape: t.decoded_shape.as_ref().unwrap_or(&t.storage.shape).clone(),
                packed_format: t.packed_format.map(String::from),
            },
        );
    }

    let default_norm = default_norm_kind(&proj_type, hidden, count);
    let block_activation = if silu {
        Activation::Silu
    } else if gelu
        || matches!(
            proj_type.as_str(),
            "gemma3"
                | "gemma3nv"
                | "gemma4v"
                | "gemma4uv"
                | "internvl"
                | "idefics3"
                | "lfm2"
                | "lfm3vl"
                | "d1omni_v"
                | "cohere2v"
                | "phi4"
                | "janus_pro"
                | "llama4"
                | "qwen3vl_merger"
        )
    {
        Activation::GeluTanh
    } else {
        Activation::QuickGelu
    };

    let mut layers = Vec::with_capacity(count);
    for layer in 0..count {
        let stem = format!("v.blk.{layer}");
        let norm1 = req_norm(&tensors, &format!("{stem}.ln1"), default_norm)?;
        let norm2 = req_norm(&tensors, &format!("{stem}.ln2"), default_norm)?;
        let attention = if let Some(qkv) = opt_linear(&tensors, &format!("{stem}.attn_qkv")) {
            AttentionWeights::Fused { qkv }
        } else {
            AttentionWeights::Separate {
                query: req_linear(&tensors, &format!("{stem}.attn_q"))?,
                key: req_linear(&tensors, &format!("{stem}.attn_k"))?,
                value: req_linear(&tensors, &format!("{stem}.attn_v"))?,
            }
        };
        let attention_output = opt_linear(&tensors, &format!("{stem}.attn_out"))
            .or_else(|| opt_linear(&tensors, &format!("{stem}.attn_output")))
            .ok_or_else(|| {
                bad(
                    &format!("{stem}.attn_out.weight"),
                    "required attention output projection missing",
                )
            })?;
        let ffn = if let Some(gate) = opt_linear(&tensors, &format!("{stem}.ffn_gate")) {
            let gated_act = if matches!(proj_type.as_str(), "gemma4v" | "gemma4uv") {
                Activation::GeluTanh
            } else {
                Activation::Silu
            };
            FfnWeights::Gated {
                gate,
                up: req_linear(&tensors, &format!("{stem}.ffn_up"))?,
                down: req_linear(&tensors, &format!("{stem}.ffn_down"))?,
                activation: gated_act,
            }
        } else {
            let up_key = format!("{stem}.ffn_up.weight");
            let down_key = format!("{stem}.ffn_down.weight");
            let up_s = tensor_shape(&tensors, &up_key)?;
            let down_s = tensor_shape(&tensors, &down_key)?;
            let conventional = up_s == [ff, hidden] && down_s == [hidden, ff];
            let legacy = down_s == [ff, hidden] && up_s == [hidden, ff];
            let (expand, contract) = if legacy && !conventional {
                ("ffn_down", "ffn_up")
            } else if conventional {
                ("ffn_up", "ffn_down")
            } else {
                return Err(bad(
                    &stem,
                    "FFN weight dimensions do not match [ff, hidden] / [hidden, ff]",
                ));
            };
            FfnWeights::TwoLayer {
                up: req_linear(&tensors, &format!("{stem}.{expand}"))?,
                down: req_linear(&tensors, &format!("{stem}.{contract}"))?,
                activation: block_activation,
            }
        };
        let ls1 = format!("{stem}.ls1");
        let ls2 = format!("{stem}.ls2");
        layers.push(LayerWeights {
            norm1,
            attention,
            q_norm: opt_norm(&tensors, &format!("{stem}.attn_q_norm"), default_norm),
            k_norm: opt_norm(&tensors, &format!("{stem}.attn_k_norm"), default_norm),
            attention_output,
            ls1: tensors.contains_key(&ls1).then_some(ls1),
            norm2,
            ffn,
            ls2: tensors.contains_key(&ls2).then_some(ls2),
        });
    }

    let mut feature_layers = Vec::new();
    let mut feature_tap = None;
    match i.metadata.get("clip.vision.feature_layer") {
        None => {}
        Some(M::Array(a)) => {
            for value in a.iter() {
                feature_layers.push(integer(value?, "clip.vision.feature_layer")?);
            }
            if feature_layers.is_empty() {
                return Err(bad(
                    "clip.vision.feature_layer",
                    "empty array has no selected hidden state",
                ));
            }
            if feature_layers.len() == 1 {
                feature_tap = Some(feature_layers.remove(0));
            }
        }
        Some(v) => {
            feature_tap = Some(integer(*v, "clip.vision.feature_layer")?);
        }
    }

    let image = ImageContract {
        interpolation: ImageInterpolation::PillowBicubic,
        fit: ImageFit::LongestEdgePadCeil,
        pad_rgb: [122, 116, 104],
        image_size: size(i, "clip.vision.image_size")?,
        patch_size: size(i, "clip.vision.patch_size")?,
        mean: rgb(
            i,
            "clip.vision.image_mean",
            [0.48145466, 0.4578275, 0.40821073],
        )?,
        std: rgb(
            i,
            "clip.vision.image_std",
            [0.26862954, 0.2613026, 0.2757771],
        )?,
    };
    if image.std.iter().any(|v| *v <= 0.) {
        return Err(bad(
            "clip.vision.image_std",
            "every channel scale must be positive",
        ));
    }

    let eps = opt_number(i, "clip.vision.attention.layer_norm_epsilon")?
        .or(opt_number(
            i,
            "clip.vision.attention.layer_norm_rms_epsilon",
        )?)
        .unwrap_or(1e-6);
    let projector_eps = match proj_type.as_str() {
        "internvl" | "lfm2" | "lfm3vl" | "d1omni_v" => 1e-5,
        _ => eps,
    };

    let patch_weight = if tensors.contains_key("v.patch_embd.weight") {
        "v.patch_embd.weight".to_string()
    } else if tensors.contains_key("v.patch_embd.weight.0") {
        "v.patch_embd.weight.0".to_string()
    } else {
        return Err(bad(
            "v.patch_embd.weight",
            "required patch embedding weight missing",
        ));
    };
    let patch_weight_temporal = tensors
        .contains_key("v.patch_embd.weight.1")
        .then(|| "v.patch_embd.weight.1".to_string());
    let patch_bias = tensors
        .contains_key("v.patch_embd.bias")
        .then(|| "v.patch_embd.bias".to_string());

    let class_token = if tensors.contains_key("v.class_embd") {
        if proj_type == "llama4" {
            ClassTokenPlacement::Suffix("v.class_embd".into())
        } else {
            ClassTokenPlacement::Prefix("v.class_embd".into())
        }
    } else {
        ClassTokenPlacement::None
    };

    let positions = if tensors.contains_key("v.position_embd.weight") {
        if matches!(proj_type.as_str(), "gemma4v" | "gemma4uv") {
            PositionEmbeddingKind::Separable2D {
                key: "v.position_embd.weight".into(),
            }
        } else {
            let resize_2d = matches!(
                proj_type.as_str(),
                "lfm2"
                    | "lfm3vl"
                    | "d1omni_v"
                    | "phi4"
                    | "qwen3vl_merger"
                    | "gemma3"
                    | "gemma3nv"
                    | "idefics3"
                    | "cohere2v"
            );
            PositionEmbeddingKind::Table1D {
                key: "v.position_embd.weight".into(),
                resize_2d,
            }
        }
    } else {
        PositionEmbeddingKind::None
    };

    let rotary = resolve_rotary(i, &proj_type, head_dim)?;
    let tap_mult = if feature_layers.is_empty() {
        1
    } else {
        feature_layers.len()
    };
    let trunk_width = hidden * tap_mult;
    let projector = resolve_projector(i, &proj_type, &tensors, trunk_width, default_norm)?;
    let unpadded = match (i.metadata.get("clip.vision.image_resize_algo"), &projector) {
        (
            Some(M::String("bicubic_opencv")),
            VisionProjector::PatchMergerMlp { spatial_merge, .. },
        ) => {
            let max_edge =
                opt_size(i, "clip.vision.preproc_image_size")?.unwrap_or(image.image_size);
            Some(UnpaddedImageContract {
                max_edge: u32::try_from(max_edge).map_err(|_| {
                    bad(
                        "clip.vision.preproc_image_size",
                        "longest edge exceeds uint32",
                    )
                })?,
                patch_size: image.patch_size,
                merge_size: (*spatial_merge).max(1),
                row_break: tensors.contains_key("v.token_embd.img_break"),
                end_marker: (proj_type == "pixtral").then_some("[IMG_END]"),
            })
        }
        _ => None,
    };
    // The legacy separate-projector container records CLIP's own projection
    // dimension here, not the output width of the decoder-side projector.
    let declared_projection = opt_size(i, "clip.vision.projection_dim")?
        .filter(|_| !i.metadata.contains_key("clip.has_llava_projector"));

    let input_scale_bias = if matches!(proj_type.as_str(), "gemma4v" | "gemma4uv") {
        Some((2.0, -1.0))
    } else {
        None
    };
    let kq_scale = if matches!(proj_type.as_str(), "gemma4v" | "gemma4uv") {
        Some(1.0)
    } else {
        None
    };

    // The ordinary API never replaces declared window attention with global attention.
    if !windowed
        && let Some(wa) = opt_size(i, "clip.vision.n_wa_pattern")?
        && wa > 0
    {
        return Err(bad(
            "clip.vision.n_wa_pattern",
            &format!(
                "windowed vision attention (n_wa_pattern={wa}) requires explicit window-mask permutation and is not yet lowered; refusing silent global-attention fallback"
            ),
        ));
    }

    let mut allowed_extra_prefixes = Vec::new();
    if has_audio {
        allowed_extra_prefixes.push("a.".to_string());
        allowed_extra_prefixes.push("mm.a.".to_string());
    }

    let row_break = tensors
        .contains_key("v.token_embd.img_break")
        .then(|| "v.token_embd.img_break".to_string());
    let definition = ClipDefinition {
        image_size: image.image_size,
        patch_size: image.patch_size,
        hidden,
        heads,
        feed_forward: ff,
        epsilon: eps,
        projector_epsilon: projector_eps,
        input_scale_bias,
        kq_scale,
        feature_tap,
        feature_layers,
        patch_weight,
        patch_weight_temporal,
        patch_bias,
        class_token,
        positions,
        rotary,
        pre_norm: opt_norm(&tensors, "v.pre_ln", default_norm),
        post_norm: opt_norm(&tensors, "v.post_ln", default_norm),
        layers,
        projector,
        declared_projection,
        tensors,
        allowed_extra_prefixes,
        row_break,
    };

    Ok(ResolvedVision {
        module: clip::ClipModel::new(clip::resolve(
            definition,
            options.max_layers,
            options.max_tensors,
        )?)?,
        image,
        projector_type: proj_type,
        unpadded,
    })
}

/// Resolve the Qwen2.5 projector for explicit, checked rectangle specialization.
/// `planner_max_pixels` is the hard ceiling of the caller's image planner
/// (for example `nxrt_preprocess::image::MAX_IMAGE_PIXELS`).
pub fn resolve_windowed(
    i: &GgufIndex<'_>,
    options: BuildOptions,
    planner_max_pixels: usize,
) -> Result<ResolvedWindowedVision> {
    if ProjectorRole::Vision.require(i)? != "qwen2.5vl_merger" {
        return Err(bad(
            "clip.vision.projector_type",
            "windowed task requires the Qwen2.5 spatial merger",
        ));
    }
    let full_every = opt_size(i, "clip.vision.n_wa_pattern")?
        .and_then(NonZeroUsize::new)
        .ok_or_else(|| {
            bad(
                "clip.vision.n_wa_pattern",
                "periodic window schedule must be positive",
            )
        })?;
    let window = opt_size(i, "clip.vision.window_size")?.unwrap_or(112);
    let resolved = resolve_vision(i, options, true)?;
    if resolved.module.mlp_spatial_merge() != Some(2) {
        return Err(bad(
            "clip.vision.spatial_merge_size",
            "Qwen2.5 windowed vision requires the source's 2x2 spatial merger",
        ));
    }
    let patch_size = resolved.image.patch_size;
    let alignment = patch_size
        .checked_mul(2)
        .ok_or_else(|| bad("clip.vision.patch_size", "merged pixel edge overflows"))?;
    let area = alignment
        .checked_mul(alignment)
        .ok_or_else(|| bad("clip.vision.patch_size", "merged pixel area overflows"))?;
    let default_area = |rows| {
        area.checked_mul(rows).ok_or_else(|| {
            bad(
                "clip.vision.patch_size",
                "aligned image area budget overflows",
            )
        })
    };
    let supported_max = default_area(46 * 46)?;
    let declared_max = opt_size(i, "clip.vision.image_max_pixels")?.unwrap_or(supported_max);
    let max = declared_max.min(planner_max_pixels);
    let min = opt_size(i, "clip.vision.image_min_pixels")?.unwrap_or(default_area(8)?);
    let min_groups = min.div_ceil(area);
    if min == 0 || min > max || min_groups > max / area || declared_max > supported_max {
        return Err(bad(
            "clip.vision.image_min_pixels / clip.vision.image_max_pixels",
            &format!(
                "declared pixel area {min}..={declared_max} must stay within the supported {supported_max}-pixel maximum, and its intersection with the {planner_max_pixels}-pixel planner ceiling must contain a complete {area}-pixel spatial group; correct the declared range or use a compatible planner"
            ),
        ));
    }
    // The score bound depends only on the patch count. Construct no graph
    // until the caller supplies the actual rectangle.
    let min_width = alignment.checked_mul(min_groups).ok_or_else(|| {
        bad(
            "clip.vision.image_min_pixels",
            "minimum aligned pixel extent overflows",
        )
    })?;
    resolved
        .module
        .clone()
        .with_windowed_geometry((min_width, alignment), window, full_every)
        .map_err(|error| {
            bad(
                "clip.vision.image_min_pixels / clip.vision.window_size",
                &format!("no windowed graph fits minimum area {min} with window {window}: {error}"),
            )
        })?;
    Ok(ResolvedWindowedVision {
        module: resolved.module,
        limits: Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        },
        window_pixels: window,
        full_every,
        patch_size,
        pixel_area: (min, max),
        interpolation: resolved.image.interpolation,
        mean: resolved.image.mean,
        std: resolved.image.std,
    })
}

pub fn build(i: &GgufIndex<'_>, options: BuildOptions) -> Result<BuiltVision> {
    build_with_batch(i, options, false)
}

/// Build the vision graph with optional dynamic multi-image batching and
/// packaged `pkg.gguf` model-local functions for quantized vision weights.
pub fn build_with_batch(
    i: &GgufIndex<'_>,
    options: BuildOptions,
    dynamic_batch: bool,
) -> Result<BuiltVision> {
    let resolved = resolve(i, options)?;
    let model = if resolved.unpadded.is_some() {
        if dynamic_batch {
            return Err(bad(
                "clip.vision.image_resize_algo",
                "unpadded image grids require a batch-one input",
            ));
        }
        let mut model = VisionTask::default().build_unpadded(
            &resolved.module,
            Limits {
                max_nodes: options.max_nodes,
                max_inline_bytes: options.max_inline_bytes,
            },
        )?;
        package_functions::package_gguf_functions(&mut model.artifact.graph)?;
        model
    } else {
        build_task(&resolved.module, options, dynamic_batch)?
    };
    Ok(BuiltVision {
        model,
        image: resolved.image,
        unpadded: resolved.unpadded,
    })
}

fn build_task(
    module: &clip::ClipModel,
    options: BuildOptions,
    dynamic_batch: bool,
) -> Result<clip::BuiltClip> {
    let mut model = VisionTask::default().build_with_batch(
        module,
        Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        },
        dynamic_batch,
    )?;
    package_functions::package_gguf_functions(&mut model.artifact.graph)?;
    Ok(model)
}
