//! Ordinary GGUF LoRA source facts and canonical F32 factors. Callers authorize
//! the source, fund storage, and bind the factors to model geometry.
mod header;

use crate::ScalarFactorStorage;
use anyhow::{Context, ensure};
use nxrt_ir::{DataType, dequantize_packed::Format};
use nxrt_loader::{GgufIndex, GgufMetadataValue, GgufTensorMetadata, GgufViews, KeyedTensorView};
use nxrt_metadata::{
    AdapterFactorStorage as Storage, AdapterFactorStoragePair, AdapterScaleEncoding,
};
use std::{
    collections::{BTreeMap, HashSet},
    error::Error,
    fs::File,
};

const A_SUFFIX: &str = ".lora_a";
const B_SUFFIX: &str = ".lora_b";

fn source_alpha(metadata: &BTreeMap<&str, GgufMetadataValue<'_>>) -> anyhow::Result<Option<f64>> {
    let string = |key| match metadata.get(key) {
        Some(GgufMetadataValue::String(value)) => Ok(*value),
        Some(value) => anyhow::bail!(
            "GGUF LoRA metadata {key:?} must have STRING wire type, got {value:?}; repair the adapter container"
        ),
        None => anyhow::bail!(
            "GGUF LoRA metadata {key:?} is missing; supply an explicit adapter container rather than a base-model GGUF"
        ),
    };
    let general_type = string("general.type")?;
    ensure!(
        general_type == "adapter",
        "GGUF general.type must be 'adapter', got {general_type:?}; use a LoRA adapter rather than a model container"
    );
    let adapter_type = string("adapter.type")?;
    ensure!(
        adapter_type == "lora",
        "GGUF adapter.type must be 'lora', got {adapter_type:?}; other adapter algorithms require explicit support"
    );
    let alpha = match metadata.get("adapter.lora.alpha") {
        Some(GgufMetadataValue::Float32(alpha)) => Some(f64::from(*alpha)),
        Some(value) => anyhow::bail!(
            "GGUF adapter.lora.alpha must have FLOAT32 wire type, got {value:?}; re-export a typed alpha or omit it for explicit baked scaling"
        ),
        None => None,
    };
    for key in metadata.keys().filter(|key| key.starts_with("adapter.")) {
        ensure!(
            matches!(*key, "adapter.type" | "adapter.lora.alpha"),
            "GGUF adapter metadata {key:?} has unsupported semantics; aLoRA/DoRA and other numeric/activation variants cannot be silently treated as ordinary LoRA"
        );
    }
    Ok(alpha)
}

fn check_scale(alpha: Option<f64>, encoding: &AdapterScaleEncoding) -> anyhow::Result<()> {
    match encoding {
        AdapterScaleEncoding::AlphaOverRank => {
            let alpha = alpha.context("GGUF adapter.lora.alpha is missing; alpha_over_rank requires explicit finite nonzero FLOAT32 alpha, or declare baked for an upstream unity-scale source")?;
            ensure!(
                alpha.is_finite() && alpha != 0.0,
                "GGUF adapter.lora.alpha must be finite and nonzero for alpha_over_rank, got {alpha}; use baked only for zero/missing source alpha"
            );
        }
        AdapterScaleEncoding::Baked => ensure!(
            alpha.is_none_or(|a| a.is_finite() && a == 0.0),
            "GGUF baked scaling requires zero or missing adapter.lora.alpha, got {alpha:?}; use alpha_over_rank with matching signed manifest alpha for finite nonzero source alpha"
        ),
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Encoding {
    Scalar(ScalarFactorStorage),
    Packed(Format),
}

impl Encoding {
    fn wire(self) -> (DataType, Option<&'static str>) {
        match self {
            Self::Scalar(storage) => (storage.dtype(), None),
            Self::Packed(format) => (DataType::Uint8, Some(format.name())),
        }
    }
}

use Encoding::{Packed, Scalar};
use ScalarFactorStorage as Float;

// The same registration determines what discovery can report and what can be decoded.
const ENCODINGS: &[(Storage, Encoding)] = &[
    (Float::F32.manifest_storage(), Scalar(Float::F32)),
    (Float::F16.manifest_storage(), Scalar(Float::F16)),
    (Float::Bf16.manifest_storage(), Scalar(Float::Bf16)),
    (Storage::GgufQ4_0, Packed(Format::Q4_0)),
    (Storage::GgufQ4_1, Packed(Format::Q4_1)),
    (Storage::GgufQ5_0, Packed(Format::Q5_0)),
    (Storage::GgufQ5_1, Packed(Format::Q5_1)),
    (Storage::GgufQ8_0, Packed(Format::Q8_0)),
    (Storage::GgufQ2K, Packed(Format::Q2K)),
    (Storage::GgufQ3K, Packed(Format::Q3K)),
    (Storage::GgufQ4K, Packed(Format::Q4K)),
    (Storage::GgufQ5K, Packed(Format::Q5K)),
    (Storage::GgufQ6K, Packed(Format::Q6K)),
];

fn storage_from_header(tensor: &GgufTensorMetadata) -> anyhow::Result<Storage> {
    let wire = (tensor.storage.dtype, tensor.packed_format);
    ENCODINGS
        .iter()
        .find_map(|&(storage, encoding)| (encoding.wire() == wire).then_some(storage))
        .with_context(|| format!(
            "GGUF LoRA saved storage {:?}/{:?} has no implemented ordinary factor decoder; re-export supported scalar or GGML packed factors",
            wire.0, wire.1
        ))
}

fn logical_shape(tensor: &GgufTensorMetadata) -> &[usize] {
    tensor
        .decoded_shape
        .as_deref()
        .unwrap_or(&tensor.storage.shape)
}

/// Inspect only the header of an opened file at byte zero. `reserve` supplies
/// live grants for header staging and indexing; both outlive `inspect`.
pub fn inspect_header<L, E, T>(
    file: File,
    reserve: impl Fn(u64) -> Result<L, E>,
    inspect: impl FnOnce(Header<'_>) -> anyhow::Result<T>,
) -> anyhow::Result<T>
where
    E: Error + Send + Sync + 'static,
{
    header::with_index(file, reserve, |prefix, index| {
        let alpha = source_alpha(&index.metadata)?;
        inspect(Header {
            index,
            prefix,
            alpha,
        })
    })
}

/// Header-only source facts, not permission to read the payload or apply a target.
pub struct Header<'a> {
    index: GgufIndex<'a>,
    prefix: &'a [u8],
    alpha: Option<f64>,
}

/// Saved geometry and storage of a complete ordinary factor pair.
pub struct SavedPair<'a> {
    pub prefix: &'a str,
    pub rank: usize,
    pub input_features: usize,
    pub output_features: usize,
    pub storage: AdapterFactorStoragePair,
}

pub struct StartupFacts {
    pub rank: usize,
    pub alpha: f64,
    pub scale_encoding: AdapterScaleEncoding,
}

impl Header<'_> {
    pub fn prefix(&self) -> &[u8] {
        self.prefix
    }

    /// Validate declared scaling without losing the distinction between absent
    /// alpha and an explicitly saved zero.
    pub fn alpha(&self, encoding: &AdapterScaleEncoding) -> anyhow::Result<Option<f64>> {
        check_scale(self.alpha, encoding)?;
        Ok(self.alpha)
    }

    /// Seed a startup declaration. Full discovery must still prove every pair.
    pub fn startup_facts(&self) -> anyhow::Result<StartupFacts> {
        let (scale_encoding, alpha) = match self.alpha {
            Some(alpha) if alpha != 0.0 => (AdapterScaleEncoding::AlphaOverRank, alpha),
            _ => (AdapterScaleEncoding::Baked, 1.0),
        };
        check_scale(self.alpha, &scale_encoding)?;
        let rank = self.index.tensors.iter()
            .find(|(name, _)| name.ends_with(A_SUFFIX))
            .and_then(|(_, tensor)| logical_shape(tensor).first())
            .copied()
            .context("GGUF LoRA contains no ordinary .lora_a factor; export complete exact named low-rank factor pairs")?;
        Ok(StartupFacts {
            rank,
            alpha,
            scale_encoding,
        })
    }

    /// Return pair capacity and the byte budget to admit before copying source descriptors.
    pub fn inventory_budget(&self, bytes_per_tensor: usize) -> anyhow::Result<(usize, usize)> {
        let bytes = self
            .index
            .tensors
            .keys()
            .try_fold(0usize, |total, name| {
                name.len()
                    .checked_mul(2)
                    .and_then(|n| n.checked_add(bytes_per_tensor))
                    .and_then(|n| total.checked_add(n))
            })
            .context("GGUF discovered source descriptor byte budget overflow")?;
        Ok((self.index.tensors.len() / 2, bytes))
    }

    /// Visit exact ordinary pairs, borrowing the already admitted index.
    pub fn for_each_pair(&self, mut visit: impl FnMut(SavedPair<'_>)) -> anyhow::Result<()> {
        let mut paired = 0usize;
        for (name, a) in &self.index.tensors {
            let Some(prefix) = name.strip_suffix(A_SUFFIX) else {
                continue;
            };
            ensure!(
                !prefix.is_empty(),
                "GGUF factor {name:?} has an empty saved parameter prefix; export exact named linear factors"
            );
            let b_name = format!("{prefix}{B_SUFFIX}");
            let b = self.index.tensors.get(&b_name).with_context(|| format!(
                "GGUF factor {name:?} has no paired {b_name:?}; export complete ordinary linear factors"
            ))?;
            let a_shape = logical_shape(a);
            let b_shape = logical_shape(b);
            ensure!(
                a_shape.len() == 2
                    && b_shape.len() == 2
                    && a_shape.iter().chain(b_shape).all(|n| *n > 0)
                    && a_shape[0] == b_shape[1],
                "GGUF source {prefix:?} shapes {a_shape:?}/{b_shape:?} do not prove ordinary [rank,input]/[output,rank]; fused, embedding or composite factors require an explicit implemented contract"
            );
            visit(SavedPair {
                prefix,
                rank: a_shape[0],
                input_features: a_shape[1],
                output_features: b_shape[0],
                storage: AdapterFactorStoragePair {
                    a: storage_from_header(a)?,
                    b: storage_from_header(b)?,
                },
            });
            paired += 2; // The two names per prefix are distinct and in the index.
        }
        ensure!(
            paired != 0 && paired == self.index.tensors.len(),
            "GGUF LoRA discovery requires only complete exact .lora_a/.lora_b ordinary linear pairs; unknown, embedding and composite tensors cannot be silently ignored"
        );
        Ok(())
    }
}

/// One validated materialized source. Payloads borrow the caller's admitted bytes.
pub struct Source<'a> {
    views: GgufViews<'a>,
    alpha: Option<f64>,
    default_storage: AdapterFactorStoragePair,
    bound: HashSet<String>,
}

pub struct DecodedPair {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl<'a> Source<'a> {
    pub fn from_bytes(
        bytes: &'a [u8],
        scale_encoding: &AdapterScaleEncoding,
        uniform_storage: ScalarFactorStorage,
    ) -> anyhow::Result<Self> {
        let views = nxrt_loader::gguf_views(bytes)?;
        let alpha = source_alpha(&views.metadata)?;
        check_scale(alpha, scale_encoding)?;
        let default = uniform_storage.manifest_storage();
        Ok(Self {
            views,
            alpha,
            default_storage: AdapterFactorStoragePair {
                a: default,
                b: default,
            },
            bound: HashSet::new(),
        })
    }

    pub fn header_prefix(&self) -> &'a [u8] {
        self.views.header_prefix()
    }

    pub fn alpha(&self) -> Option<f64> {
        self.alpha
    }

    /// Decode into caller-admitted F32 backing, with no second decoded copy.
    pub fn decode_pair(
        &mut self,
        prefix: &str,
        a_shape: [usize; 2],
        b_shape: [usize; 2],
        storage: Option<AdapterFactorStoragePair>,
    ) -> anyhow::Result<DecodedPair> {
        let a_name = format!("{prefix}{A_SUFFIX}");
        ensure!(
            !self.bound.contains(prefix),
            "GGUF saved tensor {a_name:?} is bound more than once; provide unique exact source prefixes"
        );
        let storage = storage.unwrap_or(self.default_storage);
        let a = self.factor(&a_name, a_shape, storage.a)?;
        let b = self.factor(&format!("{prefix}{B_SUFFIX}"), b_shape, storage.b)?;
        self.bound.insert(prefix.to_owned());
        Ok(DecodedPair { a, b })
    }

    fn factor(&self, name: &str, shape: [usize; 2], storage: Storage) -> anyhow::Result<Vec<f32>> {
        let view = self.views.tensors.get(name).with_context(|| format!(
            "GGUF factor {name:?} is missing; binding.weight_key must be the exact saved parameter prefix for the standard .lora_a/.lora_b pair"
        ))?;
        decode_factor(view, shape, storage).with_context(|| format!(
            "decode GGUF factor {name:?}; correct factor_storage and exact rank/features in the binding"
        ))
    }

    /// Reject an incomplete binding rather than silently ignoring saved tensors.
    pub fn finish(self) -> anyhow::Result<()> {
        ensure!(
            self.bound.len() * 2 == self.views.tensors.len(),
            "GGUF LoRA contains tensors without exact manifest bindings; map every linear factor pair and reject embedding/norm/unknown tensor semantics"
        );
        Ok(())
    }
}

fn decode_factor(
    view: &KeyedTensorView<'_>,
    shape: [usize; 2],
    declared: Storage,
) -> anyhow::Result<Vec<f32>> {
    let elements = shape[0]
        .checked_mul(shape[1])
        .context("GGUF factor logical element count overflow; reduce rank/features")?;
    let encoding = ENCODINGS.iter().find_map(|&(storage, encoding)| {
        (storage == declared).then_some(encoding)
    }).with_context(|| format!(
        "GGUF declared factor storage {declared:?} has no implemented ordinary decoder; declare a supported scalar or GGML packed encoding"
    ))?;
    let matches_wire = encoding.wire() == (view.dtype, view.packed_format);
    match encoding {
        Scalar(storage) => {
            ensure!(
                matches_wire && view.decoded_shape.is_none(),
                "saved dtype {:?}/packing {:?} must exactly match the declared storage dtype {declared:?}; declare the actual scalar/packed factor storage instead of casting",
                view.dtype,
                view.packed_format
            );
            ensure!(
                view.shape == shape,
                "canonical row-major shape {:?} must be {shape:?}; correct the exact binding geometry",
                view.shape
            );
            let bytes = elements
                .checked_mul(storage.width())
                .context("GGUF scalar factor byte count overflow")?;
            ensure!(
                view.data.len() == bytes,
                "GGUF scalar span has {} bytes, expected {bytes}; provide the complete factor",
                view.data.len()
            );
        }
        Packed(format) => {
            ensure!(
                matches_wire,
                "saved dtype {:?}/packing {:?} must exactly match explicitly declared {:?}; declare the actual supported factor encoding",
                view.dtype,
                view.packed_format,
                format.name()
            );
            ensure!(
                view.decoded_shape.as_deref() == Some(shape.as_slice()),
                "packed canonical decoded shape {:?} must be {shape:?}; byte count alone does not prove matrix geometry",
                view.decoded_shape
            );
            ensure!(
                view.shape.as_slice() == [view.data.len()],
                "packed physical initializer shape {:?} must match its {}-byte span",
                view.shape,
                view.data.len()
            );
        }
    }
    let mut factor = Vec::new();
    factor.try_reserve_exact(elements).context(
        "allocate already-admitted F32 GGUF factor; free host memory or reduce rank/features",
    )?;
    match encoding {
        Scalar(storage) => {
            for bytes in view.data.chunks_exact(storage.width()) {
                factor.push(storage.decode(bytes)?);
            }
        }
        Packed(format) => {
            factor.resize(elements, 0.0);
            nxrt_quantization::dequantize_gguf_rows(
                format,
                view.data,
                shape[0],
                shape[1],
                &mut factor,
            )?;
        }
    }
    ensure!(
        factor.iter().all(|value| value.is_finite()),
        "GGUF factor contains nonfinite saved values; export finite ordinary LoRA factors"
    );
    Ok(factor)
}
