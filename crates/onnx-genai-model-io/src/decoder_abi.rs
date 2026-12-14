//! Decoder ABI derived from the actual declared ONNX graph interface.
use crate::{ModelIoError, Result};
use onnx_runtime_ir::graph_io::{GraphTensorInfo, ModelGraphInfo};
use std::collections::{BTreeMap, BTreeSet};

struct DecoderStateMetadata {
    kv_inputs: Vec<String>,
    kv_outputs: Vec<String>,
    state_pairs: Vec<onnx_genai_metadata::LoopStatePair>,
}
fn shapes_pair(input: &[Option<usize>], output: &[Option<usize>]) -> bool {
    input.len() == output.len()
        && input.iter().zip(output).all(|(a, b)| match (a, b) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        })
}
fn incomplete(message: impl Into<String>) -> ModelIoError {
    ModelIoError::InvalidArgument(message.into())
}

fn require_same_dtype(
    left: &GraphTensorInfo,
    right: &GraphTensorInfo,
    description: &str,
) -> Result<()> {
    if left.dtype == right.dtype {
        Ok(())
    } else {
        Err(incomplete(format!(
            "{description} dtype agreement: '{}' is {}, but '{}' is {}",
            left.name, left.dtype, right.name, right.dtype
        )))
    }
}

fn split_indexed_pattern(pattern: &str) -> Result<(&str, &str)> {
    let Some((prefix, suffix)) = pattern.split_once("%d") else {
        return Err(incomplete(format!(
            "indexed tensor pattern '{pattern}' must contain %d"
        )));
    };
    if suffix.contains("%d") {
        return Err(incomplete(format!(
            "indexed tensor pattern '{pattern}' must contain exactly one %d"
        )));
    }
    Ok((prefix, suffix))
}

fn match_indexed_tensors<'a>(
    tensors: &'a [GraphTensorInfo],
    pattern: &str,
) -> Result<BTreeMap<usize, &'a GraphTensorInfo>> {
    let (prefix, suffix) = split_indexed_pattern(pattern)?;
    let mut matched = BTreeMap::new();
    for tensor in tensors {
        let Some(index) = tensor
            .name
            .strip_prefix(prefix)
            .and_then(|name| name.strip_suffix(suffix))
        else {
            continue;
        };
        let index = index.parse::<usize>().map_err(|_| {
            incomplete(format!(
                "ONNX tensor '{}' matches pattern '{pattern}' but has a non-numeric index",
                tensor.name
            ))
        })?;
        if matched.insert(index, tensor).is_some() {
            return Err(incomplete(format!(
                "ONNX graph has duplicate tensors for pattern '{pattern}' index {index}"
            )));
        }
    }
    Ok(matched)
}

fn exact_index_set(
    maps: &[&BTreeMap<usize, &GraphTensorInfo>],
    description: &str,
) -> Result<Vec<usize>> {
    let Some(first) = maps.first() else {
        return Ok(Vec::new());
    };
    let expected = first.keys().copied().collect::<Vec<_>>();
    if maps
        .iter()
        .skip(1)
        .all(|map| map.keys().copied().eq(expected.iter().copied()))
    {
        Ok(expected)
    } else {
        Err(incomplete(format!(
            "{description} do not have identical layer indices"
        )))
    }
}

fn common_pattern_prefix<'a>(first: &'a str, second: &'a str) -> Result<&'a str> {
    let (first_prefix, _) = split_indexed_pattern(first)?;
    let (second_prefix, _) = split_indexed_pattern(second)?;
    if first_prefix == second_prefix {
        Ok(first_prefix)
    } else {
        Err(incomplete(format!(
            "key/value patterns '{first}' and '{second}' must share the same state prefix"
        )))
    }
}

fn suffix_tensor_map<'a>(
    tensors: &'a [GraphTensorInfo],
    prefix: &str,
    excluded: &BTreeSet<&str>,
    description: &str,
) -> Result<BTreeMap<String, &'a GraphTensorInfo>> {
    let mut matched = BTreeMap::new();
    for tensor in tensors {
        if excluded.contains(tensor.name.as_str()) {
            continue;
        }
        let Some(suffix) = tensor.name.strip_prefix(prefix) else {
            continue;
        };
        if suffix.is_empty() {
            return Err(incomplete(format!(
                "{description} contains an empty suffix for '{}'",
                tensor.name
            )));
        }
        if matched.insert(suffix.to_owned(), tensor).is_some() {
            return Err(incomplete(format!(
                "{description} contains duplicate suffix '{suffix}'"
            )));
        }
    }
    Ok(matched)
}

fn decoder_state_from_patterns(
    graph: &ModelGraphInfo,
    past_key: &str,
    past_value: &str,
    present_key: &str,
    present_value: &str,
) -> Result<DecoderStateMetadata> {
    let past_key_names = match_indexed_tensors(&graph.inputs, past_key)?;
    let past_value_names = match_indexed_tensors(&graph.inputs, past_value)?;
    let present_key_names = match_indexed_tensors(&graph.outputs, present_key)?;
    let present_value_names = match_indexed_tensors(&graph.outputs, present_value)?;
    let indices = exact_index_set(
        &[
            &past_key_names,
            &past_value_names,
            &present_key_names,
            &present_value_names,
        ],
        "actual sparse key/value graph ports",
    )?;
    if indices.is_empty() {
        return Err(incomplete(
            "at least one actual decoder key/value graph-port pair",
        ));
    }

    let mut kv_inputs = Vec::with_capacity(indices.len() * 2);
    let mut kv_outputs = Vec::with_capacity(indices.len() * 2);
    let mut kv_dtype = None;
    for index in indices {
        let past_key = past_key_names[&index];
        let past_value = past_value_names[&index];
        let present_key = present_key_names[&index];
        let present_value = present_value_names[&index];
        require_same_dtype(past_key, present_key, "key cache input/output")?;
        require_same_dtype(past_value, present_value, "value cache input/output")?;
        require_same_dtype(past_key, past_value, "key/value cache")?;
        if let Some(canonical_dtype) = kv_dtype.as_deref() {
            if canonical_dtype != past_key.dtype {
                return Err(incomplete(format!(
                    "all decoder key/value cache tensors must use one dtype: canonical dtype is {canonical_dtype}, but '{}' is {}",
                    past_key.name, past_key.dtype
                )));
            }
        } else {
            kv_dtype = Some(past_key.dtype.clone());
        }
        kv_inputs.extend([past_key.name.clone(), past_value.name.clone()]);
        kv_outputs.extend([present_key.name.clone(), present_value.name.clone()]);
    }

    let past_prefix = common_pattern_prefix(past_key, past_value)?;
    let present_prefix = common_pattern_prefix(present_key, present_value)?;
    let kv_input_names = kv_inputs
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let kv_output_names = kv_outputs
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let state_inputs = suffix_tensor_map(
        &graph.inputs,
        past_prefix,
        &kv_input_names,
        "fixed-state inputs",
    )?;
    let state_outputs = suffix_tensor_map(
        &graph.outputs,
        present_prefix,
        &kv_output_names,
        "fixed-state outputs",
    )?;
    if state_inputs.keys().collect::<Vec<_>>() != state_outputs.keys().collect::<Vec<_>>() {
        return Err(incomplete(format!(
            "fixed-state input/output suffixes do not pair exactly (inputs: {:?}, outputs: {:?})",
            state_inputs.keys().collect::<Vec<_>>(),
            state_outputs.keys().collect::<Vec<_>>()
        )));
    }
    let mut state_pairs = Vec::with_capacity(state_inputs.len());
    for (suffix, input) in state_inputs {
        let output = state_outputs[&suffix];
        require_same_dtype(input, output, "fixed-state input/output")?;
        if !shapes_pair(&input.dimensions, &output.dimensions) {
            return Err(incomplete(format!(
                "fixed-state pair '{}'/'{}' has different ONNX shapes",
                input.name, output.name
            )));
        }
        state_pairs.push(onnx_genai_metadata::LoopStatePair {
            input: input.name.clone(),
            output: output.name.clone(),
        });
    }

    Ok(DecoderStateMetadata {
        kv_inputs,
        kv_outputs,
        state_pairs,
    })
}

/// Derive conventional decoder KV/state ports from the actual graph interface.
/// Returns `None` when key/value indices or dtypes disagree, recurrent states
/// do not pair, or no KV ports exist. Symbolic recurrent dimensions may match
/// concrete dimensions; differing concrete dimensions are rejected. Aliasing
/// remains undeclared because port shapes do not prove legal buffer aliasing.
pub fn derive_decoder_abi_from_graph(
    graph: &ModelGraphInfo,
) -> Option<onnx_genai_metadata::DecoderAbi> {
    use onnx_genai_metadata::DecoderAbi;

    let derived = decoder_state_from_patterns(
        graph,
        "past_key_values.%d.key",
        "past_key_values.%d.value",
        "present.%d.key",
        "present.%d.value",
    )
    .ok()?;
    let input_names: BTreeSet<&str> = graph.inputs.iter().map(|t| t.name.as_str()).collect();
    let output_names: BTreeSet<&str> = graph.outputs.iter().map(|t| t.name.as_str()).collect();
    let present_input = |name: &str| input_names.contains(name).then(|| name.to_owned());
    let present_output = |name: &str| output_names.contains(name).then(|| name.to_owned());
    let state_pairs = derived.state_pairs;
    // A dense decoder has no recurrent state; say so with `None` rather than
    // an empty list, so downstream cannot read "declared, and empty" as
    // different from "not applicable".
    let state_pairs = (!state_pairs.is_empty()).then_some(state_pairs);
    Some(DecoderAbi {
        sequence_source: None,
        kv_ownership: None,
        kv_layout: None,
        token_input: present_input("input_ids"),
        inputs_embeds_input: None,
        attention_mask_input: present_input("attention_mask"),
        position_ids_input: present_input("position_ids"),
        logits_indices_input: None,
        valid_tokens_input: None,
        logits_output: present_output("logits"),
        hidden_output: None,
        kv_inputs: (!derived.kv_inputs.is_empty()).then_some(derived.kv_inputs),
        kv_outputs: (!derived.kv_outputs.is_empty()).then_some(derived.kv_outputs),
        // Alias legality is an author's statement about the graph ABI, not
        // something the graph interface reveals: identically-shaped past and
        // present tensors do not prove the graph tolerates them being the
        // same buffer. This derivation sees only shapes, so it stays silent
        // (= forbidden) and leaves the declaration to native metadata.
        aliasing: None,
        encoder_hidden_states_input: None,
        audio_features_input: None,
        cross_kv_inputs: None,
        cross_kv_outputs: None,
        state_pairs,
        optional_inputs: std::collections::BTreeMap::new(),
        static_cache: None,
        state_groups: Vec::new(),
        auxiliary_outputs: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tensor(name: &str, dtype: &str, dimensions: &[Option<usize>]) -> GraphTensorInfo {
        GraphTensorInfo {
            name: name.into(),
            dtype: dtype.into(),
            dimensions: dimensions.into(),
        }
    }
    fn graph() -> ModelGraphInfo {
        let mut graph = ModelGraphInfo {
            inputs: vec![tensor("input_ids", "int64", &[Some(1), None])],
            outputs: vec![tensor("logits", "float32", &[Some(1), None, Some(128)])],
        };
        for layer in [0, 3] {
            for kind in ["key", "value"] {
                graph.inputs.push(tensor(
                    &format!("past_key_values.{layer}.{kind}"),
                    "float16",
                    &[Some(1), Some(2), None, Some(16)],
                ));
                graph.outputs.push(tensor(
                    &format!("present.{layer}.{kind}"),
                    "float16",
                    &[Some(1), Some(2), None, Some(16)],
                ));
            }
        }
        graph
    }
    #[test]
    fn dense_graph_derives_exact_sparse_ports_without_state_or_alias_permission() {
        let abi = derive_decoder_abi_from_graph(&graph()).unwrap();
        assert_eq!(abi.token_input.as_deref(), Some("input_ids"));
        assert_eq!(abi.logits_output.as_deref(), Some("logits"));
        assert_eq!(
            abi.kv_inputs.unwrap(),
            [
                "past_key_values.0.key",
                "past_key_values.0.value",
                "past_key_values.3.key",
                "past_key_values.3.value"
            ]
        );
        assert_eq!(
            abi.kv_outputs.unwrap(),
            [
                "present.0.key",
                "present.0.value",
                "present.3.key",
                "present.3.value"
            ]
        );
        assert!(abi.state_pairs.is_none());
        assert!(abi.aliasing.is_none());
    }
    #[test]
    fn recurrent_graph_requires_paired_dtype_and_concrete_shape_agreement() {
        let mut graph = graph();
        graph.inputs.push(tensor(
            "past_key_values.1.conv_state",
            "float32",
            &[Some(1), Some(8), Some(4)],
        ));
        graph.outputs.push(tensor(
            "present.1.conv_state",
            "float32",
            &[None, None, None],
        ));
        let abi = derive_decoder_abi_from_graph(&graph).unwrap();
        let pair = &abi.state_pairs.unwrap()[0];
        assert_eq!(pair.input, "past_key_values.1.conv_state");
        assert_eq!(pair.output, "present.1.conv_state");
        graph.outputs.last_mut().unwrap().dimensions = vec![Some(1), Some(9), Some(4)];
        assert!(derive_decoder_abi_from_graph(&graph).is_none());
        graph.outputs.last_mut().unwrap().dimensions = vec![None, None, None];
        graph.outputs.last_mut().unwrap().dtype = "float16".into();
        assert!(derive_decoder_abi_from_graph(&graph).is_none());
        graph.outputs.pop();
        assert!(derive_decoder_abi_from_graph(&graph).is_none());
    }
    #[test]
    fn invalid_cache_inventory_is_not_guessed_and_retry_is_pure() {
        let healthy = graph();
        let mut graph = healthy.clone();
        graph.outputs.pop();
        assert!(derive_decoder_abi_from_graph(&graph).is_none());
        graph = healthy.clone();
        graph.inputs[1].dtype = "float32".into();
        assert!(derive_decoder_abi_from_graph(&graph).is_none());
        graph = healthy.clone();
        graph.inputs.push(graph.inputs[1].clone());
        assert!(derive_decoder_abi_from_graph(&graph).is_none());
        assert!(
            derive_decoder_abi_from_graph(&ModelGraphInfo {
                inputs: vec![],
                outputs: vec![]
            })
            .is_none()
        );
        assert!(derive_decoder_abi_from_graph(&healthy).is_some());
    }
}
