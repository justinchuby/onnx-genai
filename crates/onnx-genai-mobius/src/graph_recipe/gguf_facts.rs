//! Selected, bounded graph facts from the canonical GGUF header index. Neither
//! tensor payloads nor unrequested tokenizer vocabularies are copied here.
use crate::{MobiusError, Result};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue, GgufTensorMetadata};
use serde_json::{Map, Number, Value};
use std::collections::HashSet;

/// A declared recipe dependency, rather than a model-name or filename guess.
#[derive(Clone, Copy)]
pub struct FactSelection<'a> {
    pub key: &'a str,
    pub required: bool,
}

/// Logical metadata limits, separate from the caller's physical Host admission.
/// Values include objects, arrays and scalar leaves. Text includes copied keys,
/// string values and packed-format identifiers. No allocator/RSS claim is made.
#[derive(Clone, Copy)]
pub struct FactLimits {
    pub max_values: usize,
    pub max_text_bytes: usize,
}
struct Budget {
    limits: FactLimits,
    values: usize,
    text: usize,
}
impl Budget {
    fn charge(&mut self, values: usize, text: usize, field: &str) -> Result<()> {
        let values = self.values.checked_add(values);
        let text = self.text.checked_add(text);
        match (values, text) {
            (Some(values), Some(text))
                if values <= self.limits.max_values && text <= self.limits.max_text_bytes =>
            {
                self.values = values;
                self.text = text;
                Ok(())
            }
            _ => Err(invalid(
                field,
                format_args!(
                    "selected metadata exceeds max_values={} or max_text_bytes={}; reduce recipe dependencies or admit larger metadata limits",
                    self.limits.max_values, self.limits.max_text_bytes
                ),
            )),
        }
    }
}
fn invalid(field: &str, detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("GGUF graph fact {field:?}: {detail}"))
}
fn scalar(value: GgufMetadataValue<'_>, field: &str) -> Result<Value> {
    use GgufMetadataValue as G;
    Ok(match value {
        G::Uint8(n) => Value::from(n),
        G::Int8(n) => Value::from(n),
        G::Uint16(n) => Value::from(n),
        G::Int16(n) => Value::from(n),
        G::Uint32(n) => Value::from(n),
        G::Int32(n) => Value::from(n),
        G::Uint64(n) => Value::from(n),
        G::Int64(n) => Value::from(n),
        G::Bool(n) => Value::Bool(n),
        G::String(s) => Value::String(s.into()),
        G::Float32(n) => finite(f64::from(n), field)?,
        G::Float64(n) => finite(n, field)?,
        G::Array(_) => {
            return Err(invalid(
                field,
                "nested metadata arrays are not scalar facts; supply a canonical typed GGUF header",
            ));
        }
    })
}
fn finite(value: f64, field: &str) -> Result<Value> {
    Number::from_f64(value).map(Value::Number).ok_or_else(|| {
        invalid(
            field,
            "nonfinite numeric metadata cannot define an executable graph; repair the source value",
        )
    })
}
fn metadata(value: GgufMetadataValue<'_>, field: &str, budget: &mut Budget) -> Result<Value> {
    let GgufMetadataValue::Array(array) = value else {
        let text = match value {
            GgufMetadataValue::String(s) => s.len(),
            _ => 0,
        };
        budget.charge(1, text, field)?;
        return scalar(value, field);
    };
    let count = array
        .len()
        .checked_add(1)
        .ok_or_else(|| invalid(field, "array inventory overflows; reduce its source length"))?;
    // Check count before traversing an arbitrarily long source array. The first
    // borrowed pass totals text; only then may the destination allocate.
    budget.charge(count, 0, field)?;
    let mut text = 0usize;
    for element in array.iter() {
        let element = element.map_err(|error| invalid(field, error))?;
        if let GgufMetadataValue::String(s) = element {
            text = text.checked_add(s.len()).ok_or_else(|| {
                invalid(
                    field,
                    "array string bytes overflow; reduce its source length",
                )
            })?;
        }
    }
    budget.charge(0, text, field)?;
    let mut values = Vec::new();
    values.try_reserve_exact(array.len()).map_err(|error| {
        invalid(
            field,
            format_args!("reserve bounded array facts: {error}; release Host headroom"),
        )
    })?;
    for element in array.iter() {
        values.push(scalar(
            element.map_err(|error| invalid(field, error))?,
            field,
        )?);
    }
    Ok(Value::Array(values))
}
fn dimensions(shape: &[usize], field: &str) -> Result<Value> {
    let mut values = Vec::new();
    values.try_reserve_exact(shape.len()).map_err(|error| {
        invalid(
            field,
            format_args!("reserve tensor dimensions: {error}; release Host headroom"),
        )
    })?;
    for &dimension in shape {
        values.push(Value::from(u64::try_from(dimension).map_err(|_| {
            invalid(field, "tensor dimension exceeds the portable u64 range")
        })?));
    }
    Ok(Value::Array(values))
}
fn tensor(value: &GgufTensorMetadata, field: &str, budget: &mut Budget) -> Result<Value> {
    let logical = value
        .decoded_shape
        .as_deref()
        .unwrap_or(&value.storage.shape);
    let nodes = 6usize
        .checked_add(value.storage.shape.len())
        .and_then(|n| n.checked_add(logical.len()))
        .ok_or_else(|| invalid(field, "tensor descriptor count overflows"))?;
    let keys = [
        "storage_dtype",
        "storage_shape",
        "shape",
        "bytes",
        "packed_format",
    ];
    let text = keys
        .iter()
        .try_fold(value.packed_format.map_or(0, str::len), |n, key| {
            n.checked_add(key.len())
        })
        .ok_or_else(|| invalid(field, "tensor descriptor text overflows"))?;
    budget.charge(nodes, text, field)?;
    let mut result = Map::new();
    result.insert(
        "storage_dtype".into(),
        Value::from(value.storage.dtype.to_onnx()),
    );
    result.insert(
        "storage_shape".into(),
        dimensions(&value.storage.shape, field)?,
    );
    result.insert("shape".into(), dimensions(logical, field)?);
    result.insert(
        "bytes".into(),
        Value::from(
            u64::try_from(value.storage.bytes).map_err(|_| {
                invalid(field, "tensor storage bytes exceed the portable u64 range")
            })?,
        ),
    );
    result.insert(
        "packed_format".into(),
        value
            .packed_format
            .map_or(Value::Null, |s| Value::String(s.into())),
    );
    Ok(Value::Object(result))
}

fn validate_selections(keys: &[FactSelection<'_>], limits: FactLimits) -> Result<()> {
    if keys.len() > limits.max_values {
        return Err(invalid(
            "recipe dependencies",
            "requested dependency count exceeds max_values; reduce the selection or admit larger metadata limits",
        ));
    }
    let mut seen = HashSet::new();
    seen.try_reserve(keys.len()).map_err(|error| {
        invalid(
            "recipe dependencies",
            format_args!("reserve dependency validation: {error}; release Host headroom"),
        )
    })?;
    for selection in keys {
        if !seen.insert(selection.key) {
            return Err(invalid(
                selection.key,
                "duplicate dependency; declare each selected key once",
            ));
        }
    }
    Ok(())
}

/// Resolve only the recipe's declared dependencies from an already validated
/// header. Packed storage and logical tensor shape remain distinct facts.
/// Missing optional facts stay absent, so the recipe must declare any default.
/// The caller retains physical admission for these standard metadata containers.
pub fn gguf_graph_facts(
    index: &GgufIndex<'_>,
    metadata_keys: &[FactSelection<'_>],
    tensor_keys: &[FactSelection<'_>],
    limits: FactLimits,
) -> Result<Value> {
    validate_selections(metadata_keys, limits)?;
    validate_selections(tensor_keys, limits)?;
    let mut budget = Budget {
        limits,
        values: 0,
        text: 0,
    };
    budget.charge(3, "metadatatensors".len(), "recipe context")?;
    let mut facts = Map::new();
    for selection in metadata_keys {
        match index.metadata.get(selection.key) {
            Some(value) => {
                budget.charge(0, selection.key.len(), selection.key)?;
                facts.insert(
                    selection.key.into(),
                    metadata(*value, selection.key, &mut budget)?,
                );
            }
            None if selection.required => {
                return Err(invalid(
                    selection.key,
                    "required metadata is missing; supply a source satisfying the declared recipe",
                ));
            }
            None => {}
        }
    }
    let mut tensors = Map::new();
    for selection in tensor_keys {
        match index.tensors.get(selection.key) {
            Some(value) => {
                budget.charge(0, selection.key.len(), selection.key)?;
                tensors.insert(
                    selection.key.into(),
                    tensor(value, selection.key, &mut budget)?,
                );
            }
            None if selection.required => {
                return Err(invalid(
                    selection.key,
                    "required tensor is missing; supply the complete source inventory for this recipe",
                ));
            }
            None => {}
        }
    }
    let mut context = Map::new();
    context.insert("metadata".into(), Value::Object(facts));
    context.insert("tensors".into(), Value::Object(tensors));
    Ok(Value::Object(context))
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_loader::gguf_index;
    use std::collections::BTreeMap;
    const LIMITS: FactLimits = FactLimits {
        max_values: 128,
        max_text_bytes: 1024,
    };
    fn required(key: &str) -> FactSelection<'_> {
        FactSelection {
            key,
            required: true,
        }
    }

    #[test]
    fn selected_facts_preserve_u64_and_packed_physical_vs_logical_geometry() {
        fn text(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        text(&mut bytes, "count");
        bytes.extend(10u32.to_le_bytes());
        bytes.extend(u64::MAX.to_le_bytes());
        text(&mut bytes, "general.quantization_version");
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(2u32.to_le_bytes());
        text(&mut bytes, "unselected");
        bytes.extend(12u32.to_le_bytes());
        bytes.extend(f64::NAN.to_le_bytes());
        text(&mut bytes, "w");
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(32u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend([0; 18]);
        let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
        let facts =
            gguf_graph_facts(&index, &[required("count")], &[required("w")], LIMITS).unwrap();
        assert_eq!(facts["metadata"]["count"].as_u64(), Some(u64::MAX));
        assert!(facts["metadata"].get("unselected").is_none());
        assert_eq!(
            facts["tensors"]["w"]["storage_shape"],
            serde_json::json!([18])
        );
        assert_eq!(facts["tensors"]["w"]["shape"], serde_json::json!([1, 32]));
        assert_eq!(facts["tensors"]["w"]["storage_dtype"], 2);
    }

    #[test]
    fn canonical_typed_arrays_are_bounded_before_destination_allocation() {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(5u64.to_le_bytes());
        bytes.extend(b"heads");
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        for value in [5u32, 7, 11] {
            bytes.extend(value.to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
        let exact = FactLimits {
            max_values: 7,
            max_text_bytes: 20,
        };
        let facts = gguf_graph_facts(&index, &[required("heads")], &[], exact).unwrap();
        assert_eq!(facts["metadata"]["heads"], serde_json::json!([5, 7, 11]));
        for limits in [
            FactLimits {
                max_values: 6,
                ..exact
            },
            FactLimits {
                max_text_bytes: 19,
                ..exact
            },
        ] {
            assert!(gguf_graph_facts(&index, &[required("heads")], &[], limits).is_err());
        }
    }

    #[test]
    fn missing_optional_facts_stay_absent_and_invalid_selected_facts_name_the_key() {
        let index = GgufIndex {
            metadata: BTreeMap::from([("bad", GgufMetadataValue::Float32(f32::INFINITY))]),
            tensors: BTreeMap::new(),
        };
        let optional = FactSelection {
            key: "absent",
            required: false,
        };
        let facts = gguf_graph_facts(&index, &[optional], &[], LIMITS).unwrap();
        assert!(facts["metadata"].get("absent").is_none());
        assert!(
            gguf_graph_facts(&index, &[optional, optional], &[], LIMITS)
                .unwrap_err()
                .to_string()
                .contains("duplicate")
        );
        for keys in [vec![required("missing")], vec![required("bad")]] {
            let error = gguf_graph_facts(&index, &keys, &[], LIMITS)
                .unwrap_err()
                .to_string();
            assert!(error.contains(keys[0].key), "{error}");
        }
        let valid = GgufIndex {
            metadata: BTreeMap::from([("n", GgufMetadataValue::Uint8(1))]),
            tensors: BTreeMap::new(),
        };
        assert!(
            gguf_graph_facts(&valid, &[required("n"), required("n")], &[], LIMITS)
                .unwrap_err()
                .to_string()
                .contains("duplicate")
        );
    }
}
