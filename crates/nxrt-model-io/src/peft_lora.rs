//! HF PEFT configuration and SafeTensors facts for ordinary linear LoRA.
//! Graph binding, source authorization, and live factor admission stay with the caller.
use crate::{DecodedPair, ScalarFactorStorage};
use anyhow::{Context, ensure};
use nxrt_ir::DataType;
use nxrt_loader::{
    KeyedTensorMetadata, KeyedTensorView, safetensors_header_end, safetensors_index,
    safetensors_views,
};
use nxrt_metadata::AdapterScaleEncoding;
use serde_json::Value;
use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashSet},
    fs::File,
    io::Read,
};
mod patterns;

const WRAPPER: &str = "base_model.model.";
const A_SUFFIX: &str = ".lora_A.weight";
const B_SUFFIX: &str = ".lora_B.weight";

pub fn validate_scaling(encoding: &AdapterScaleEncoding) -> anyhow::Result<()> {
    ensure!(
        *encoding == AdapterScaleEncoding::AlphaOverRank,
        "HF PEFT ordinary saved factors require scale_encoding alpha_over_rank; baked scales are a different artifact format and cannot be inferred"
    );
    Ok(())
}

/// The JSON object from the caller's admitted configuration bytes.
pub struct Config(serde_json::Map<String, Value>);

impl Config {
    pub fn parse(bytes: &[u8]) -> anyhow::Result<Self> {
        let value =
            serde_json::from_slice(bytes).context("invalid HF PEFT config; supply valid JSON")?;
        let Value::Object(object) = value else {
            anyhow::bail!(
                "HF PEFT config must be a JSON object; export an ordinary adapter_config.json"
            )
        };
        Ok(Self(object))
    }

    /// Validate saved configuration and fund each compiled pattern before allocating it.
    pub fn options<L>(
        &self,
        admit: impl Fn(u64) -> anyhow::Result<L>,
    ) -> anyhow::Result<Options<'_, L>> {
        options(&self.0, &admit)
    }
}

/// Validated ordinary LoRA configuration and its live pattern grants.
pub struct Options<'a, L> {
    rank: usize,
    alpha: f64,
    modules: &'a [Value],
    rank_patterns: patterns::Patterns<'a, usize, L>,
    alpha_patterns: patterns::Patterns<'a, f64, L>,
}
fn options<'a, L>(
    config: &'a serde_json::Map<String, Value>,
    admit: &impl Fn(u64) -> anyhow::Result<L>,
) -> anyhow::Result<Options<'a, L>> {
    ensure!(
        config.get("peft_type").and_then(Value::as_str) == Some("LORA"),
        "PEFT peft_type must be LORA; other adapter algorithms require an explicit implementation"
    );
    let rank = config
        .get("r")
        .and_then(Value::as_u64)
        .and_then(|r| usize::try_from(r).ok())
        .filter(|r| *r > 0)
        .context("PEFT r must be a positive supported integer")?;
    let alpha = config
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .filter(|a| a.is_finite() && *a != 0.0)
        .context("PEFT lora_alpha must be finite and nonzero; declare the exact signed source alpha and use zero request scale to disable an adapter")?;
    let modules=config.get("target_modules").and_then(Value::as_array).context("PEFT target_modules must be an explicit module-name list; regex/all-linear discovery is not supported")?;
    let rank_patterns =
        patterns::Patterns::parse(config.get("rank_pattern"), "rank_pattern", admit, |v| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|n| *n > 0)
        })?;
    let alpha_patterns =
        patterns::Patterns::parse(config.get("alpha_pattern"), "alpha_pattern", admit, |v| {
            v.as_f64().filter(|a| a.is_finite() && *a != 0.0)
        })?;
    ensure!(
        !modules.is_empty()
            && modules
                .iter()
                .all(|m| m.as_str().is_some_and(|s| !s.is_empty())),
        "PEFT target_modules must contain nonempty strings"
    );
    for (key, value) in config {
        let supported = match key.as_str() {
            "peft_type" | "r" | "lora_alpha" | "target_modules" | "rank_pattern"
            | "alpha_pattern" => true,
            "bias" => value.as_str() == Some("none"),
            "use_dora" | "use_rslora" | "lora_bias" | "use_qalora" | "ensure_weight_tying" => {
                value == false
            }
            "modules_to_save"
            | "layers_to_transform"
            | "layers_pattern"
            | "target_parameters"
            | "exclude_modules"
            | "layer_replication" => value.is_null() || value.as_array().is_some_and(Vec::is_empty),
            "loftq_config" | "runtime_config" => {
                value.as_object().is_some_and(serde_json::Map::is_empty)
            }
            "eva_config"
            | "corda_config"
            | "megatron_config"
            | "alora_invocation_tokens"
            | "trainable_token_indices"
            | "arrow_config"
            | "velora_config"
            | "kasa_config"
            | "astra_config"
            | "lora_ga_config"
            | "monteclora_config" => value.is_null(),
            "use_bdlora" => value.is_null() || value == false,
            "qalora_group_size" => value.as_u64().is_some_and(|size| size > 0),
            // Saved A/B always name logical input/output axes. Physical
            // ONNX storage orientation is separately proved by the target
            // contract; this source flag must never select a graph layout.
            "fan_in_fan_out" | "inference_mode" => value.is_boolean(),
            "init_lora_weights" => value.is_boolean() || value.as_str() == Some("gaussian"),
            "base_model_name_or_path" | "revision" | "task_type" | "peft_version" => {
                value.is_null() || value.is_string()
            }
            "auto_mapping" => {
                value.is_null()
                    || value.as_object().is_some_and(|map| {
                        map.iter().all(|(key, value)| {
                            matches!(key.as_str(), "base_model_class" | "parent_library")
                                && value.is_string()
                        })
                    })
            }
            "lora_dropout" => value
                .as_f64()
                .is_some_and(|p| p.is_finite() && (0.0..=1.0).contains(&p)),
            // These values have no inference effect unless the associated
            // unsupported algorithm is enabled; never silently enable it.
            "megatron_core" => value.as_str() == Some("megatron.core"),
            _ => false,
        };
        ensure!(
            supported,
            "PEFT configuration field {key:?}={value} is unsupported by ordinary floating-point linear LoRA; DoRA/RSLoRA, quantized/variant adapters, nonstandard bias and discovery require explicit support"
        );
    }
    Ok(Options {
        rank,
        alpha,
        modules,
        rank_patterns,
        alpha_patterns,
    })
}

fn original_module(prefix: &str) -> &str {
    prefix.strip_prefix(WRAPPER).unwrap_or(prefix)
}

impl<L> Options<'_, L> {
    pub fn defaults(&self) -> (usize, f64) {
        (self.rank, self.alpha)
    }

    /// Authored bindings match the whole saved prefix; patterns always use the original module.
    pub fn resolve_binding(&self, prefix: &str) -> anyhow::Result<(usize, f64)> {
        let values = self
            .resolve_patterns(original_module(prefix))
            .with_context(|| format!("resolve PEFT saved binding {prefix:?}"))?;
        self.check_module(prefix)?;
        Ok(values)
    }

    fn resolve_patterns(&self, module: &str) -> anyhow::Result<(usize, f64)> {
        Ok((
            self.rank_patterns
                .resolve(module, "rank_pattern", self.rank)?,
            self.alpha_patterns
                .resolve(module, "alpha_pattern", self.alpha)?,
        ))
    }

    fn check_module(&self, name: &str) -> anyhow::Result<()> {
        ensure!(
            self.modules.iter().any(|m| {
                let m = m.as_str().expect("validated module string");
                name == m || name.strip_suffix(m).is_some_and(|p| p.ends_with('.'))
            }),
            "PEFT module {name:?} is outside adapter_config target_modules; correct the configured module names and preserve exact saved factor prefixes"
        );
        Ok(())
    }
}

/// Read only the SafeTensors header from the caller's opened source at byte zero.
/// The staging and index grant remains live through `inspect`.
pub fn inspect_header<L, T>(
    mut file: File,
    admit: impl FnOnce(u64) -> anyhow::Result<L>,
    inspect: impl FnOnce(Header<'_>) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let metadata = file.metadata().context("inspect opened PEFT factor file")?;
    ensure!(
        metadata.is_file(),
        "PEFT factor source must be a regular file"
    );
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)
        .context("read PEFT SafeTensors header length; supply a complete factor container")?;
    let end = safetensors_header_end(&prefix)?;
    let input_len = u64::try_from(end)?;
    ensure!(
        input_len <= metadata.len(),
        "PEFT SafeTensors header ends at byte {end}, beyond opened file length {}; restore a complete factor container",
        metadata.len()
    );
    let staging_bytes = input_len
        .checked_mul(16)
        .context("PEFT header parsing reservation overflow")?;
    let _grant = admit(staging_bytes).with_context(|| format!(
        "admit PEFT header/index parsing before reading {end} header bytes; release Host owners or increase Host capacity"
    ))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(end)
        .context("allocate admitted PEFT discovery header")?;
    bytes.extend_from_slice(&prefix);
    bytes.resize(end, 0);
    file.read_exact(&mut bytes[8..]).context(
        "read complete admitted PEFT SafeTensors header; replace source files atomically",
    )?;
    let index = safetensors_index(&bytes, metadata.len())
        .context("validate PEFT factor header/ranges without reading payload")?;
    inspect(Header {
        index,
        prefix: &bytes,
    })
}

/// Validated header-only facts; these do not authorize a future payload read.
pub struct Header<'a> {
    index: BTreeMap<String, KeyedTensorMetadata>,
    prefix: &'a [u8],
}

pub struct SavedPair<'a> {
    pub prefix: &'a str,
    module: &'a str,
    pub input_features: usize,
    pub output_features: usize,
    pub rank: usize,
    pub alpha: f64,
}

impl SavedPair<'_> {
    pub fn source_parameter(&self) -> String {
        format!("{}.weight", self.module)
    }
}

/// Reproduce raw A-tensor header order after checking canonical identities.
pub fn saved_prefix_order(left: &str, right: &str) -> Ordering {
    left.bytes()
        .chain(A_SUFFIX.bytes())
        .cmp(right.bytes().chain(A_SUFFIX.bytes()))
}

impl Header<'_> {
    pub fn prefix(&self) -> &[u8] {
        self.prefix
    }

    /// Return pair capacity and the byte budget to admit before copying descriptors.
    pub fn inventory_budget(&self, bytes_per_tensor: usize) -> anyhow::Result<(usize, usize)> {
        let bytes = self
            .index
            .keys()
            .try_fold(0usize, |total, name| {
                name.len()
                    .checked_mul(2)
                    .and_then(|n| n.checked_add(".weight".len()))
                    .and_then(|n| n.checked_add(bytes_per_tensor))
                    .and_then(|n| total.checked_add(n))
            })
            .context("PEFT discovered descriptor byte budget overflow")?;
        Ok((self.index.len() / 2, bytes))
    }

    pub fn for_each_pair<L>(
        &self,
        options: &Options<'_, L>,
        storage: ScalarFactorStorage,
        mut visit: impl FnMut(SavedPair<'_>),
    ) -> anyhow::Result<()> {
        let mut paired = 0usize;
        for (name, a) in &self.index {
            let Some(prefix) = name.strip_suffix(A_SUFFIX) else {
                continue;
            };
            let module = original_module(prefix);
            ensure!(
                !module.is_empty(),
                "PEFT tensor {name:?} has an empty source module; export named ordinary linear factors"
            );
            options.check_module(module)?;
            let (rank, alpha) = options
                .resolve_patterns(module)
                .with_context(|| format!("resolve discovered PEFT module {module:?}"))?;
            let b_name = format!("{prefix}{B_SUFFIX}");
            let b = self.index.get(&b_name).with_context(|| format!(
                "PEFT tensor {name:?} has no paired {b_name:?}; export complete ordinary linear A/B factors"
            ))?;
            check_storage(name, a.dtype, storage)?;
            check_storage(&b_name, b.dtype, storage)?;
            ensure!(
                a.shape.len() == 2
                    && b.shape.len() == 2
                    && a.shape[0] == rank
                    && b.shape[1] == rank
                    && a.shape[1] > 0
                    && b.shape[0] > 0,
                "PEFT module {module:?} A/B shapes {:?}/{:?} do not prove positive ordinary linear [rank,input]/[output,rank] with configured rank {rank}; embedding/Conv/fused factor interpretations need an explicit implementation",
                a.shape,
                b.shape
            );
            visit(SavedPair {
                prefix,
                module,
                input_features: a.shape[1],
                output_features: b.shape[0],
                rank,
                alpha,
            });
            paired += 2;
        }
        ensure!(
            paired != 0 && paired == self.index.len(),
            "PEFT safetensors must contain only complete ordinary linear .lora_A.weight/.lora_B.weight pairs; embedding, named-adapter, modules_to_save or unknown source tensors require an explicit format contract"
        );
        Ok(())
    }
}

/// A checked SafeTensors source. Views borrow the caller's admitted bytes.
pub struct Source<'a> {
    tensors: BTreeMap<String, KeyedTensorView<'a>>,
    header_prefix: &'a [u8],
    storage: ScalarFactorStorage,
    bound: HashSet<String>,
}

impl<'a> Source<'a> {
    pub fn from_bytes(bytes: &'a [u8], storage: ScalarFactorStorage) -> anyhow::Result<Self> {
        let tensors = safetensors_views(bytes).context("parse HF PEFT safetensors factors")?;
        let header_prefix = &bytes[..safetensors_header_end(bytes)?];
        Ok(Self {
            tensors,
            header_prefix,
            storage,
            bound: HashSet::new(),
        })
    }

    pub fn header_prefix(&self) -> &'a [u8] {
        self.header_prefix
    }

    /// Normalize one exact pair into caller-admitted F32 backing.
    pub fn decode_pair(
        &mut self,
        prefix: &str,
        a_shape: [usize; 2],
        b_shape: [usize; 2],
    ) -> anyhow::Result<DecodedPair> {
        let a_name = format!("{prefix}{A_SUFFIX}");
        ensure!(
            !self.bound.contains(prefix),
            "PEFT saved tensor {a_name:?} is bound more than once"
        );
        let a = self.factor(&a_name, a_shape)?;
        let b = self.factor(&format!("{prefix}{B_SUFFIX}"), b_shape)?;
        self.bound.insert(prefix.to_owned());
        Ok(DecodedPair { a, b })
    }

    fn factor(&self, name: &str, shape: [usize; 2]) -> anyhow::Result<Vec<f32>> {
        let view = self.tensors.get(name).with_context(|| format!(
            "PEFT tensor {name:?} is missing; embedding/Conv or named-adapter tensor spellings are not supported"
        ))?;
        check_storage(name, view.dtype, self.storage)?;
        ensure!(
            view.shape == shape,
            "PEFT tensor {name:?} shape {:?} must equal {shape:?} from the manifest target and PEFT rank",
            view.shape
        );
        self.storage
            .decode_finite(view.data)
            .with_context(|| format!("normalize PEFT tensor {name:?}"))
    }

    pub fn finish(self) -> anyhow::Result<()> {
        ensure!(
            self.bound.len() * 2 == self.tensors.len(),
            "PEFT safetensors contains tensors without exact manifest bindings; map every saved linear module and reject modules_to_save/embedding/unknown tensor semantics"
        );
        Ok(())
    }
}

fn check_storage(name: &str, actual: DataType, storage: ScalarFactorStorage) -> anyhow::Result<()> {
    let declared = storage.dtype();
    ensure!(
        actual == declared,
        "PEFT tensor {name:?} storage dtype {actual:?} disagrees with declared dtype {declared:?}; export both A/B in the declared F32/F16/BF16 storage dtype or correct the manifest"
    );
    Ok(())
}
