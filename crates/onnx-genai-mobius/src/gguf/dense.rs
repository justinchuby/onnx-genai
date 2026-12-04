// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! GGUF dense-profile fact resolution and source-key to semantic-role binding.
//! No graph operation construction lives in this input frontend.
use crate::models::dense::{
    self, DenseDefinition, DenseLayerDefinition, DenseLayerWeights, DenseWeights, LinearWeights,
    ResolvedDenseModel, TensorBinding,
};
use crate::{MobiusError, Result};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;
fn invalid(field: &str, reason: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("GGUF dense field {field:?}: {reason}"))
}
fn require(field: &str, condition: bool, reason: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid(field, reason))
    }
}
fn integer(value: M<'_>, field: &str) -> Result<usize> {
    let value = match value {
        M::Uint8(v) => u64::from(v),
        M::Uint16(v) => u64::from(v),
        M::Uint32(v) => u64::from(v),
        M::Uint64(v) => v,
        M::Int8(v) => u64::try_from(v).map_err(|_| invalid(field, "negative geometry"))?,
        M::Int16(v) => u64::try_from(v).map_err(|_| invalid(field, "negative geometry"))?,
        M::Int32(v) => u64::try_from(v).map_err(|_| invalid(field, "negative geometry"))?,
        M::Int64(v) => u64::try_from(v).map_err(|_| invalid(field, "negative geometry"))?,
        _ => {
            return Err(invalid(
                field,
                "expected integer geometry, not boolean or float",
            ));
        }
    };
    usize::try_from(value).map_err(|_| invalid(field, "geometry exceeds host address space"))
}
fn numeric(value: M<'_>, field: &str) -> Result<f64> {
    let n = match value {
        M::Float32(v) => f64::from(v),
        M::Float64(v) => v,
        M::Bool(_) | M::String(_) | M::Array(_) => {
            return Err(invalid(field, "expected finite number"));
        }
        other => integer(other, field)? as f64,
    };
    require(field, n.is_finite(), "number must be finite")?;
    Ok(n)
}
fn scalar(index: &GgufIndex<'_>, key: &str) -> Result<usize> {
    integer(
        *index
            .metadata
            .get(key)
            .ok_or_else(|| invalid(key, "required metadata is missing"))?,
        key,
    )
}
fn layer_integer(
    index: &GgufIndex<'_>,
    key: &str,
    layer: usize,
    count: usize,
    default: Option<usize>,
) -> Result<usize> {
    match index.metadata.get(key) {
        None => default.ok_or_else(|| invalid(key, "required metadata is missing")),
        Some(M::Array(array)) => {
            let mut selected = None;
            let mut actual = 0;
            for value in array.iter() {
                let value = integer(value?, key)?;
                if actual == layer {
                    selected = Some(value);
                }
                actual += 1;
            }
            require(
                key,
                actual == count,
                "per-layer inventory must equal block_count",
            )?;
            selected.ok_or_else(|| invalid(key, "layer index is outside declared inventory"))
        }
        Some(value) => integer(*value, key),
    }
}
fn number(index: &GgufIndex<'_>, key: &str, default: Option<f64>) -> Result<f64> {
    index
        .metadata
        .get(key)
        .map(|v| numeric(*v, key))
        .unwrap_or_else(|| default.ok_or_else(|| invalid(key, "required metadata is missing")))
}

// This is the authored semantic fact contract for this one frontend profile.
// Every accepted key below is actually read/validated during resolution. Adding
// a new architecture fact requires implementing its graph behavior or an
// explicit supported-value check, not silently extending this list.
const LLAMA_DENSE_FACT_KEYS: &[&str] = &[
    "llama.block_count",
    "llama.embedding_length",
    "llama.context_length",
    "llama.vocab_size",
    "llama.feed_forward_length",
    "llama.attention.causal",
    "llama.attention.layer_norm_rms_epsilon",
    "llama.attention.head_count",
    "llama.attention.head_count_kv",
    "llama.attention.key_length",
    "llama.attention.value_length",
    "llama.attention.scale",
    "llama.attention.sliding_window",
    "llama.attention.sliding_window_pattern",
    "llama.expert_count",
    "llama.rope.freq_base",
    "llama.rope.dimension_count",
    "llama.rope.scaling.type",
    "llama.rope.scaling.factor",
    "llama.rope.scale_linear",
];
fn validate_dense_fact_closure(index: &GgufIndex<'_>) -> Result<()> {
    for key in index.metadata.keys() {
        require(
            key,
            !key.starts_with("llama.") || LLAMA_DENSE_FACT_KEYS.contains(key),
            "architecture metadata is not consumed by this dense topology; implement its declared semantics in the architecture frontend or select a matching builder, rather than dropping the field",
        )?;
    }
    Ok(())
}

fn optional_layer_integer(
    index: &GgufIndex<'_>,
    key: &str,
    layer: usize,
    count: usize,
) -> Result<Option<usize>> {
    if index.metadata.contains_key(key) {
        layer_integer(index, key, layer, count, None).map(Some)
    } else {
        Ok(None)
    }
}
fn projection(tensors: &BTreeMap<String, TensorBinding>, stem: &str) -> LinearWeights {
    let weight = format!("{stem}.weight");
    let bias = format!("{stem}.bias");
    LinearWeights {
        weight,
        bias: tensors.contains_key(&bias).then_some(bias),
    }
}
pub(crate) fn resolve_llama(
    index: &GgufIndex<'_>,
    cache_dtype: DataType,
    max_layers: usize,
    max_tensors: usize,
) -> Result<ResolvedDenseModel> {
    require(
        "tensor inventory",
        index.tensors.len() <= max_tensors,
        "tensor inventory exceeds configured construction bound",
    )?;
    require(
        "general.architecture",
        matches!(
            index.metadata.get("general.architecture"),
            Some(M::String("llama"))
        ),
        "frontend selection requires actual declared llama architecture",
    )?;
    require(
        "general.type",
        matches!(
            index.metadata.get("general.type"),
            None | Some(M::String("model"))
        ),
        "adapter containers are not base models",
    )?;
    require(
        "llama.attention.causal",
        matches!(
            index.metadata.get("llama.attention.causal"),
            None | Some(M::Bool(true))
        ),
        "noncausal topology requires its actual structural builder",
    )?;
    validate_dense_fact_closure(index)?;
    let count = scalar(index, "llama.block_count")?;
    require(
        "llama.block_count",
        count <= max_layers,
        "layer inventory exceeds configured construction bound",
    )?;
    for field in [
        "llama.expert_count",
        "llama.attention.sliding_window",
        "llama.attention.sliding_window_pattern",
    ] {
        if let Some(value) = index.metadata.get(field) {
            require(
                field,
                integer(*value, field)? == 0,
                "routed experts/sliding-window topology is not implemented by this profile",
            )?;
        }
    }
    require(
        "llama.rope.scaling.type",
        matches!(
            index.metadata.get("llama.rope.scaling.type"),
            None | Some(M::String("none" | "linear"))
        ),
        "rotary-scaling topology needs its actual structural implementation",
    )?;
    let mut tensors = BTreeMap::new();
    for (name, tensor) in &index.tensors {
        tensors.insert(
            name.clone(),
            TensorBinding {
                name: name.clone(),
                storage_dtype: tensor.storage.dtype,
                storage_shape: tensor.storage.shape.clone(),
                logical_shape: tensor
                    .decoded_shape
                    .as_ref()
                    .unwrap_or(&tensor.storage.shape)
                    .clone(),
                packed_format: tensor.packed_format.map(str::to_owned),
            },
        );
    }
    let mut layers = Vec::with_capacity(count);
    for i in 0..count {
        let stem = format!("blk.{i}");
        let qh = layer_integer(index, "llama.attention.head_count", i, count, None)?;
        let kh = layer_integer(index, "llama.attention.head_count_kv", i, count, Some(qh))?;
        layers.push(DenseLayerDefinition {
            query_heads: qh,
            kv_heads: kh,
            rotary_width: optional_layer_integer(index, "llama.rope.dimension_count", i, count)?,
            declared_key_width: optional_layer_integer(
                index,
                "llama.attention.key_length",
                i,
                count,
            )?,
            declared_value_width: optional_layer_integer(
                index,
                "llama.attention.value_length",
                i,
                count,
            )?,
            declared_feed_forward: optional_layer_integer(
                index,
                "llama.feed_forward_length",
                i,
                count,
            )?,
            weights: DenseLayerWeights {
                attention_norm: format!("{stem}.attn_norm.weight"),
                feed_forward_norm: format!("{stem}.ffn_norm.weight"),
                query: projection(&tensors, &format!("{stem}.attn_q")),
                key: projection(&tensors, &format!("{stem}.attn_k")),
                value: projection(&tensors, &format!("{stem}.attn_v")),
                attention_output: projection(&tensors, &format!("{stem}.attn_output")),
                gate: projection(&tensors, &format!("{stem}.ffn_gate")),
                up: projection(&tensors, &format!("{stem}.ffn_up")),
                down: projection(&tensors, &format!("{stem}.ffn_down")),
            },
        });
    }
    let output_stem = if tensors.contains_key("output.weight") {
        "output"
    } else {
        "token_embd"
    };
    let weights = DenseWeights {
        embedding: "token_embd.weight".into(),
        output_norm: "output_norm.weight".into(),
        output: if output_stem == "output" {
            projection(&tensors, output_stem)
        } else {
            LinearWeights {
                weight: "token_embd.weight".into(),
                bias: None,
            }
        },
        rotary_factors: tensors
            .contains_key("rope_freqs.weight")
            .then(|| "rope_freqs.weight".into()),
    };
    let def = DenseDefinition {
        hidden: scalar(index, "llama.embedding_length")?,
        max_sequence_length: scalar(index, "llama.context_length")?,
        declared_input_vocab: index
            .metadata
            .get("llama.vocab_size")
            .map(|v| integer(*v, "llama.vocab_size"))
            .transpose()?,
        epsilon: number(index, "llama.attention.layer_norm_rms_epsilon", None)? as f32,
        rotary_base: number(index, "llama.rope.freq_base", Some(10000.))?,
        rotary_scale: number(
            index,
            "llama.rope.scaling.factor",
            Some(number(index, "llama.rope.scale_linear", Some(1.))?),
        )? as f32,
        attention_scale: index
            .metadata
            .get("llama.attention.scale")
            .map(|v| numeric(*v, "llama.attention.scale").map(|n| n as f32))
            .transpose()?
            .filter(|v| *v != 0.),
        cache_dtype,
        weights,
        layers,
        tensors,
    };
    dense::resolve(def, max_layers, max_tensors)
}
#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, Dim, WeightRef};
    use onnx_runtime_loader::{GgufTensorMetadata, KeyedTensorMetadata};
    fn fixture(tied: bool, biases: bool) -> GgufIndex<'static> {
        let mut tensors = BTreeMap::new();
        let mut add = |name: &str, shape: &[usize]| {
            tensors.insert(
                name.into(),
                GgufTensorMetadata {
                    storage: KeyedTensorMetadata {
                        dtype: DataType::Float32,
                        shape: shape.into(),
                        offset: 0,
                        bytes: shape.iter().product::<usize>() * 4,
                    },
                    packed_format: None,
                    decoded_shape: None,
                },
            );
        };
        add("token_embd.weight", &[13, 16]);
        add("output_norm.weight", &[16]);
        if !tied {
            add("output.weight", &[7, 16]);
            if biases {
                add("output.bias", &[7]);
            }
        }
        for role in ["attn_norm", "ffn_norm"] {
            add(&format!("blk.0.{role}.weight"), &[16]);
        }
        for (role, rows, cols) in [
            ("attn_q", 16, 16),
            ("attn_k", 8, 16),
            ("attn_v", 8, 16),
            ("attn_output", 16, 16),
            ("ffn_gate", 24, 16),
            ("ffn_up", 24, 16),
            ("ffn_down", 16, 24),
        ] {
            add(&format!("blk.0.{role}.weight"), &[rows, cols]);
            if biases {
                add(&format!("blk.0.{role}.bias"), &[rows]);
            }
        }
        GgufIndex {
            tensors,
            metadata: BTreeMap::from([
                ("general.architecture", M::String("llama")),
                ("llama.block_count", M::Uint32(1)),
                ("llama.context_length", M::Uint32(64)),
                ("llama.embedding_length", M::Uint32(16)),
                ("llama.attention.head_count", M::Uint32(4)),
                ("llama.attention.head_count_kv", M::Uint32(2)),
                ("llama.attention.layer_norm_rms_epsilon", M::Float32(1e-5)),
            ]),
        }
    }
    #[test]
    fn direct_dense_builds_real_gqa_cache_bias_and_output_vocabulary_contracts() -> Result<()> {
        for cache in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let index = fixture(false, true);
            let config = resolve_llama(&index, cache, 4, 64)?;
            let model = dense::build(&config, 1024, 4096)?;
            assert_eq!((model.input_vocab, model.output_vocab), (13, 7));
            assert_eq!(model.cache_bindings.len(), 2);
            assert!(
                model
                    .graph
                    .initializers
                    .values()
                    .filter(|w| matches!(w, WeightRef::Unresolved { .. }))
                    .count()
                    == index.tensors.len()
            );
            let attention = model
                .graph
                .nodes
                .iter()
                .map(|(_, n)| n)
                .find(|n| n.op_type == "Attention")
                .expect("actual attention node");
            assert!(matches!(
                attention.attributes["q_num_heads"],
                Attribute::Int(4)
            ));
            assert!(matches!(
                attention.attributes["kv_num_heads"],
                Attribute::Int(2)
            ));
            assert_eq!(attention.inputs[3], None);
            for (past, present) in model.cache_bindings {
                for name in [past, present] {
                    let value = model
                        .graph
                        .values
                        .iter()
                        .map(|(_, v)| v)
                        .find(|v| v.name.as_deref() == Some(name.as_str()))
                        .expect("actual cache port");
                    assert_eq!(value.dtype, cache);
                    assert_eq!(value.shape[1], Dim::Static(2));
                    assert_eq!(value.shape[3], Dim::Static(4));
                }
            }
        }
        Ok(())
    }
    #[test]
    fn direct_dense_tied_output_keeps_single_original_embedding_source() -> Result<()> {
        let index = fixture(true, false);
        let config = resolve_llama(&index, DataType::Float32, 4, 64)?;
        let model = dense::build(&config, 1024, 4096)?;
        assert_eq!(model.output_vocab, 13);
        assert_eq!(
            model
                .source_bindings
                .iter()
                .filter(|t| t.name == "token_embd.weight")
                .count(),
            1
        );
        assert!(
            !model
                .source_bindings
                .iter()
                .any(|t| t.name == "output.weight")
        );
        Ok(())
    }
    #[test]
    fn direct_dense_rejects_false_geometry_and_unconsumed_tensor_semantics() {
        let mut index = fixture(false, false);
        index
            .metadata
            .insert("llama.attention.head_count", M::Bool(true));
        assert!(resolve_llama(&index, DataType::Float32, 4, 64).is_err());
        let mut index = fixture(false, false);
        index
            .metadata
            .insert("llama.rope.dimension_count", M::Uint32(2));
        assert!(resolve_llama(&index, DataType::Float32, 4, 64).is_err());
        index.metadata.remove("llama.rope.dimension_count");
        let extra = index.tensors.remove("output.weight").unwrap();
        index
            .tensors
            .insert("unmodeled.branch.weight".into(), extra);
        assert!(resolve_llama(&index, DataType::Float32, 4, 64).is_err());
    }
    #[test]
    fn direct_dense_unknown_architecture_facts_refuse_then_same_index_retries() -> Result<()> {
        let mut index = fixture(false, false);
        for field in [
            "llama.attention.logit_softcap",
            "llama.rope.scaling.future_method",
            "llama.new_residual_semantics",
        ] {
            index.metadata.insert(field, M::Float32(30.));
            let error = match resolve_llama(&index, DataType::Float32, 4, 64) {
                Ok(_) => panic!("unimplemented architecture field {field} unexpectedly admitted"),
                Err(error) => error,
            };
            let message = error.to_string();
            assert!(
                message.contains(field) && message.contains("not consumed"),
                "{message}"
            );
            index.metadata.remove(field);
            let config = resolve_llama(&index, DataType::Float32, 4, 64)?;
            let model = dense::build(&config, 1024, 4096)?;
            assert!(
                model
                    .graph
                    .nodes
                    .iter()
                    .any(|(_, node)| node.op_type == "Attention")
            );
        }
        Ok(())
    }
    #[test]
    fn direct_dense_expansion_is_bounded_before_graph_construction() {
        let index = fixture(false, false);
        let config = resolve_llama(&index, DataType::Float32, 4, 64).unwrap();
        assert!(dense::build(&config, 1, 4096).is_err());
        assert!(dense::build(&config, 1024, 4).is_err());
        assert!(resolve_llama(&index, DataType::Float32, 0, 64).is_err());
        assert!(resolve_llama(&index, DataType::Float32, 4, 1).is_err());
    }
}
