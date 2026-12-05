//! GGUF CLIP+MLP frontend. It resolves original source roles; the shared
//! stateless builder owns all graph math. No file opens, decoder or fake ABI.
use crate::{
    MobiusError, Result,
    builder::Limits,
    component::{LinearWeights, TensorBinding},
    models::clip::{self, ClipDefinition, LayerWeights, NormWeights, VisionTask},
    nn::Activation,
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub struct BuildOptions {
    pub max_layers: usize,
    pub max_tensors: usize,
    pub max_nodes: usize,
    pub max_inline_bytes: usize,
}
/// Numeric image boundary, to be lowered to the existing typed preprocessing
/// program by a package consumer. This graph itself accepts normalized NCHW.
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
}
pub struct BuiltVision {
    pub model: clip::BuiltClip,
    pub image: ImageContract,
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
fn boolean(i: &GgufIndex<'_>, key: &str, default: bool) -> Result<bool> {
    match i.metadata.get(key) {
        None => Ok(default),
        Some(M::Bool(v)) => Ok(*v),
        _ => Err(bad(key, "expected actual bool metadata")),
    }
}
fn rgb(i: &GgufIndex<'_>, key: &str) -> Result<[f32; 3]> {
    let M::Array(a) = field(i, key)? else {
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
fn linear(stem: &str) -> LinearWeights {
    LinearWeights {
        weight: format!("{stem}.weight"),
        bias: Some(format!("{stem}.bias")),
    }
}
fn norm(stem: &str) -> NormWeights {
    NormWeights {
        scale: format!("{stem}.weight"),
        bias: format!("{stem}.bias"),
    }
}
fn tensor_shape<'a>(t: &'a BTreeMap<String, TensorBinding>, key: &str) -> Result<&'a [usize]> {
    t.get(key)
        .map(|v| v.logical_shape.as_slice())
        .ok_or_else(|| bad(key, "required source tensor missing"))
}
fn validate_fields(i: &GgufIndex<'_>) -> Result<()> {
    const ALLOWED: &[&str] = &[
        "clip.has_vision_encoder",
        "clip.has_audio_encoder",
        "clip.has_gen_audio_encoder",
        "clip.has_text_encoder",
        "clip.has_llava_projector",
        "clip.projector_type",
        "clip.vision.projector_type",
        "clip.use_gelu",
        "clip.use_silu",
        "clip.vision.image_size",
        "clip.vision.patch_size",
        "clip.vision.embedding_length",
        "clip.vision.feed_forward_length",
        "clip.vision.projection_dim",
        "clip.vision.attention.head_count",
        "clip.vision.attention.layer_norm_epsilon",
        "clip.vision.block_count",
        "clip.vision.feature_layer",
        "clip.vision.image_mean",
        "clip.vision.image_std",
    ];
    for key in i.metadata.keys() {
        if key.starts_with("clip.") && !ALLOWED.contains(key) {
            return Err(bad(
                key,
                "not consumed by fixed-size CLIP+MLP; implement its declared topology/preprocessing instead of ignoring it",
            ));
        }
    }
    Ok(())
}
pub fn resolve(i: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedVision> {
    if !matches!(
        i.metadata.get("general.architecture"),
        Some(M::String("clip"))
    ) {
        return Err(bad(
            "general.architecture",
            "requires actual clip container declaration",
        ));
    }
    validate_fields(i)?;
    if !boolean(i, "clip.has_vision_encoder", false)?
        || boolean(i, "clip.has_audio_encoder", false)?
        || boolean(i, "clip.has_gen_audio_encoder", false)?
        || boolean(i, "clip.has_text_encoder", false)?
    {
        return Err(bad(
            "clip encoder roles",
            "first cohort requires vision-only CLIP, not a mixed/decoder fallback",
        ));
    }
    if !boolean(i, "clip.has_llava_projector", true)? {
        return Err(bad(
            "clip.has_llava_projector",
            "requires the complete declared MLP projection",
        ));
    }
    let legacy = i.metadata.get("clip.projector_type");
    let canonical = i.metadata.get("clip.vision.projector_type");
    for v in [legacy, canonical].into_iter().flatten() {
        if !matches!(v, M::String("mlp")) {
            return Err(bad(
                "clip.vision.projector_type",
                "only complete two-affine mlp is implemented; no MLP_NORM/anyres/audio fallback",
            ));
        }
    }
    if legacy.is_none() && canonical.is_none() {
        return Err(bad(
            "clip.vision.projector_type",
            "required explicit mlp selector missing",
        ));
    }
    let gelu = boolean(i, "clip.use_gelu", false)?;
    let silu = boolean(i, "clip.use_silu", false)?;
    if silu {
        return Err(bad(
            "clip.use_silu",
            "SILU or contradictory activation is outside this CLIP profile",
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
    let mut tensors = BTreeMap::new();
    for (name, t) in &i.tensors {
        if t.packed_format.is_some()
            || !matches!(t.storage.dtype, DataType::Float32 | DataType::Float16)
        {
            return Err(bad(
                name,
                "first vision cohort requires actual F32/F16 source storage; packed vision needs its own implementation",
            ));
        }
        tensors.insert(
            name.clone(),
            TensorBinding {
                name: name.clone(),
                storage_dtype: t.storage.dtype,
                storage_shape: t.storage.shape.clone(),
                logical_shape: t.decoded_shape.as_ref().unwrap_or(&t.storage.shape).clone(),
                packed_format: None,
            },
        );
    }
    let mut layers = Vec::with_capacity(count);
    for layer in 0..count {
        let stem = format!("v.blk.{layer}");
        let up = format!("{stem}.ffn_up.weight");
        let down = format!("{stem}.ffn_down.weight");
        let conventional = tensor_shape(&tensors, &up)? == [ff, hidden]
            && tensor_shape(&tensors, &down)? == [hidden, ff];
        let legacy = tensor_shape(&tensors, &down)? == [ff, hidden]
            && tensor_shape(&tensors, &up)? == [hidden, ff];
        if conventional == legacy {
            return Err(bad(
                &stem,
                "FFN source direction is invalid or ambiguous at equal width; use explicit semantic roles rather than guessing",
            ));
        }
        let (expand, contract) = if legacy {
            ("ffn_down", "ffn_up")
        } else {
            ("ffn_up", "ffn_down")
        };
        layers.push(LayerWeights {
            norm1: norm(&format!("{stem}.ln1")),
            query: linear(&format!("{stem}.attn_q")),
            key: linear(&format!("{stem}.attn_k")),
            value: linear(&format!("{stem}.attn_v")),
            attention_output: linear(&format!("{stem}.attn_out")),
            norm2: norm(&format!("{stem}.ln2")),
            up: linear(&format!("{stem}.{expand}")),
            down: linear(&format!("{stem}.{contract}")),
        });
    }
    let tap = match i.metadata.get("clip.vision.feature_layer") {
        None => None,
        Some(M::Array(a)) => {
            let mut selected = None;
            for value in a.iter() {
                if selected.is_some() {
                    return Err(bad(
                        "clip.vision.feature_layer",
                        "multiple feature concatenation requires its actual topology",
                    ));
                }
                selected = Some(integer(value?, "clip.vision.feature_layer")?);
            }
            Some(selected.ok_or_else(|| {
                bad(
                    "clip.vision.feature_layer",
                    "empty array has no selected hidden state",
                )
            })?)
        }
        _ => {
            return Err(bad(
                "clip.vision.feature_layer",
                "requires one actual nonnegative integer array entry",
            ));
        }
    };
    let image = ImageContract {
        interpolation: ImageInterpolation::PillowBicubic,
        fit: ImageFit::LongestEdgePadCeil,
        pad_rgb: [122, 116, 104],
        image_size: size(i, "clip.vision.image_size")?,
        patch_size: size(i, "clip.vision.patch_size")?,
        mean: rgb(i, "clip.vision.image_mean")?,
        std: rgb(i, "clip.vision.image_std")?,
    };
    if image.std.iter().any(|v| *v <= 0.) {
        return Err(bad(
            "clip.vision.image_std",
            "every channel scale must be positive",
        ));
    }
    let definition = ClipDefinition {
        image_size: image.image_size,
        patch_size: image.patch_size,
        hidden,
        heads: size(i, "clip.vision.attention.head_count")?,
        feed_forward: ff,
        epsilon: number(
            field(i, "clip.vision.attention.layer_norm_epsilon")?,
            "clip.vision.attention.layer_norm_epsilon",
        )?,
        activation: if gelu {
            Activation::GeluTanh
        } else {
            Activation::QuickGelu
        },
        projector_activation: Activation::GeluErf,
        feature_tap: tap,
        patch_weight: "v.patch_embd.weight".into(),
        patch_bias: None,
        class_token: "v.class_embd".into(),
        positions: "v.position_embd.weight".into(),
        pre_norm: norm("v.pre_ln"),
        layers,
        projector_first: linear("mm.0"),
        projector_second: linear("mm.2"),
        declared_projection: Some(size(i, "clip.vision.projection_dim")?),
        tensors,
    };
    Ok(ResolvedVision {
        module: clip::ClipModel::new(clip::resolve(
            definition,
            options.max_layers,
            options.max_tensors,
        )?)?,
        image,
    })
}
pub fn build(i: &GgufIndex<'_>, options: BuildOptions) -> Result<BuiltVision> {
    let resolved = resolve(i, options)?;
    Ok(BuiltVision {
        model: VisionTask::default().build(
            &resolved.module,
            Limits {
                max_nodes: options.max_nodes,
                max_inline_bytes: options.max_inline_bytes,
            },
        )?,
        image: resolved.image,
    })
}
/// Framed compiler identity inputs for this component; no weights are re-read.
pub fn compiler_source_inputs() -> [(&'static str, &'static [u8]); 5] {
    [
        ("gguf/clip.rs", include_bytes!("clip.rs")),
        ("models/clip.rs", include_bytes!("../models/clip.rs")),
        ("component.rs", include_bytes!("../component.rs")),
        ("builder.rs", include_bytes!("../builder.rs")),
        ("nn.rs", include_bytes!("../nn.rs")),
    ]
}
