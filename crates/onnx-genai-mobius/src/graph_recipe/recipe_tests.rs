use super::*;
use crate::{ModelGraphInfo, io::model_graph_info_from_bytes};
use onnx_runtime_loader::proto::{decode_model, textproto_to_binary};
use serde_json::{Value, json};

const RECIPE: &str = include_str!("recipes/llama-dense.textproto.jinja");
fn fixture() -> Value {
    fn tensor(shape: &[usize]) -> Value {
        json!({"storage_dtype":1, "storage_shape":shape, "shape":shape,
            "bytes":shape.iter().product::<usize>() * 4, "packed_format":null})
    }
    let mut weights = serde_json::Map::new();
    weights.insert("token_embd.weight".into(), tensor(&[16, 96]));
    weights.insert("output_norm.weight".into(), tensor(&[96]));
    weights.insert("output.weight".into(), tensor(&[16, 96]));
    for (layer, head_dim) in [8, 12, 16].into_iter().enumerate() {
        for name in ["attn_norm", "ffn_norm"] {
            weights.insert(format!("blk.{layer}.{name}.weight"), tensor(&[96]));
        }
        for (name, shape) in [
            ("attn_q", [96, 96]),
            ("attn_k", [head_dim, 96]),
            ("attn_v", [head_dim, 96]),
            ("attn_output", [96, 96]),
            ("ffn_gate", [192, 96]),
            ("ffn_up", [192, 96]),
            ("ffn_down", [96, 192]),
        ] {
            weights.insert(format!("blk.{layer}.{name}.weight"), tensor(&shape));
        }
    }
    json!({"metadata":{
        "general.architecture":"llama", "llama.block_count":3,
        "llama.embedding_length":96, "llama.attention.head_count":[12,8,6],
        "llama.attention.head_count_kv":1,
        "llama.attention.layer_norm_rms_epsilon":0.00001
    }, "tensors":weights, "policy":{"cache_dtype":1}})
}
fn compile(facts: &Value) -> Result<Vec<u8>> {
    let mut scratch = vec![0; 256 * 1024];
    let length = render_graph_recipe_into(
        RECIPE,
        facts,
        NonZeroU64::new(1_000_000).unwrap(),
        &mut scratch,
    )?;
    textproto_to_binary(
        std::str::from_utf8(&scratch[..length]).unwrap(),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )
    .map_err(|error| MobiusError::InvalidArgument(error.to_string()))
}

#[test]
fn companion_product_builds_canonical_workflow_from_actual_mixed_geometry_ports() {
    use onnx_genai_metadata::TensorDimension;
    for (code, dtype) in [(1, "float32"), (10, "float16"), (16, "bfloat16")] {
        let mut facts = fixture();
        facts["metadata"]["llama.context_length"] = 128.into();
        facts["metadata"]["tokenizer.ggml.eos_token_id"] = 15.into();
        facts["metadata"]["tokenizer.ggml.bos_token_id"] = 1.into();
        facts["policy"] = json!({
            "cache_dtype":code,
            "graph_artifact":"decoder.onnx",
            "source_artifact":"source.gguf",
            "tokenizer_format":"gguf_vocabulary",
            "tokenizer_byte_level":false,"tokenizer_vocab_size":16,"special_tokens":{"eos_token_id":[15,14],"bos_token_id":1,"eot_token_id":14,"sep_token_id":2}
        });
        let io = model_graph_info_from_bytes(
            &compile(&facts).unwrap(),
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )
        .unwrap();
        let mut recipe_scratch = vec![0; 65536];
        let mut output = vec![0; 256 * 1024];
        let (metadata, written) = metadata::render_decoder_metadata_into(
            LLAMA_DENSE_METADATA_RECIPE,
            &facts,
            NonZeroU64::new(1_000_000).unwrap(),
            &io,
            "decoder.onnx",
            &mut recipe_scratch,
            &mut output,
        )
        .unwrap();
        let abi = metadata.decoder_io().unwrap();
        assert_eq!(abi.token_input.as_deref(), Some("input_ids"));
        assert_eq!(abi.position_ids_input.as_deref(), Some("position_ids"));
        assert_eq!(abi.hidden_output.as_deref(), Some("last_hidden_state"));
        assert_eq!(abi.kv_inputs.as_ref().unwrap().len(), 6);
        let component = &metadata.pipeline.as_ref().unwrap().workflow.components["decoder"];
        for (layer, width) in [8, 12, 16].into_iter().enumerate() {
            for half in ["key", "value"] {
                let contract = &component.ports.inputs[&format!("past_key_values.{layer}.{half}")];
                assert_eq!(contract.dtype, dtype);
                assert_eq!(
                    contract.shape,
                    [
                        TensorDimension::Any,
                        TensorDimension::Fixed(1),
                        TensorDimension::Any,
                        TensorDimension::Fixed(width)
                    ]
                );
            }
        }
        let document: Value = serde_json::from_slice(&output[..written]).unwrap();
        assert_eq!(
            document["package"]["tokenizer"]["special_tokens"]["eos_token_id"],
            json!([15, 14])
        );
        assert_eq!(
            document["package"]["tokenizer"]["special_tokens"]["bos_token_id"],
            1
        );
        assert_eq!(document["model"]["max_sequence_length"], 128);
        assert_eq!(
            document["graph_weights"]["decoder.onnx"][0]["path"],
            "source.gguf"
        );
        assert!(document.get("decoder").is_none());
        assert!(document["model"].get("io").is_none());
    }
}

#[test]
fn companion_product_refuses_missing_semantics_extra_graph_ports_and_output_overflow() {
    let mut facts = fixture();
    facts["metadata"]["llama.context_length"] = 128.into();
    facts["metadata"]["tokenizer.ggml.eos_token_id"] = 15.into();
    facts["policy"] = json!({"cache_dtype":1,"graph_artifact":"decoder.onnx","source_artifact":"source.gguf","tokenizer_format":"gguf_vocabulary","tokenizer_byte_level":false,"tokenizer_vocab_size":16,"special_tokens":{"eos_token_id":[15,14],"bos_token_id":1,"eot_token_id":14,"sep_token_id":2}});
    let io = model_graph_info_from_bytes(
        &compile(&facts).unwrap(),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut scratch = vec![0; 65536];
    let mut output = vec![0; 256 * 1024];
    let run = |source: &str,
               facts: &Value,
               io: &ModelGraphInfo,
               scratch: &mut [u8],
               output: &mut [u8]| {
        metadata::render_decoder_metadata_into(
            source,
            facts,
            NonZeroU64::new(1_000_000).unwrap(),
            io,
            "decoder.onnx",
            scratch,
            output,
        )
    };
    let mut missing_eos = facts.clone();
    missing_eos["policy"]["special_tokens"]["eos_token_id"] = json!([]);
    assert!(
        run(
            LLAMA_DENSE_METADATA_RECIPE,
            &missing_eos,
            &io,
            &mut scratch,
            &mut output
        )
        .unwrap_err()
        .to_string()
        .contains("policy.special_tokens.eos_token_id")
    );
    let wrong_port = LLAMA_DENSE_METADATA_RECIPE.replace(
        "\"token_input\": \"input_ids\"",
        "\"token_input\": \"invented_input\"",
    );
    assert!(
        run(&wrong_port, &facts, &io, &mut scratch, &mut output)
            .unwrap_err()
            .to_string()
            .contains("input inventory disagrees")
    );
    let mut inputs = io.inputs.clone();
    inputs.push(crate::GraphTensorInfo {
        name: "undeclared_state".into(),
        dtype: "float32".into(),
        dimensions: vec![None, Some(5)],
    });
    let extra = ModelGraphInfo {
        inputs,
        outputs: io.outputs.clone(),
    };
    assert!(
        run(
            LLAMA_DENSE_METADATA_RECIPE,
            &facts,
            &extra,
            &mut scratch,
            &mut output
        )
        .unwrap_err()
        .to_string()
        .contains("undeclared_state")
    );
    assert!(
        run(
            LLAMA_DENSE_METADATA_RECIPE,
            &facts,
            &io,
            &mut scratch,
            &mut [0; 8]
        )
        .unwrap_err()
        .to_string()
        .contains("admitted metadata output")
    );
}

#[test]
fn dense_recipe_resolves_three_head_sizes_and_explicit_cache_storage_types() {
    for (code, dtype) in [(1, "float32"), (10, "float16"), (16, "bfloat16")] {
        let mut facts = fixture();
        facts["policy"]["cache_dtype"] = code.into();
        let binary = compile(&facts).unwrap();
        let io =
            model_graph_info_from_bytes(&binary, &onnx_runtime_loader::OnnxLoadLimits::default())
                .unwrap();
        let caches = io
            .inputs
            .iter()
            .filter(|port| port.name.starts_with("past_key_values."))
            .collect::<Vec<_>>();
        assert_eq!(
            caches
                .iter()
                .map(|port| port.dimensions[3].unwrap())
                .collect::<Vec<_>>(),
            [8, 8, 12, 12, 16, 16]
        );
        assert!(caches.iter().all(|port| port.dtype == dtype
            && port.dimensions[0].is_none()
            && port.dimensions[2].is_none()));
        let model = decode_model(&binary, &onnx_runtime_loader::OnnxLoadLimits::default()).unwrap();
        let graph = model.graph.unwrap();
        assert_eq!(
            graph
                .node
                .iter()
                .filter(|node| node.op_type == "Attention")
                .count(),
            3
        );
        assert_eq!(
            graph
                .node
                .iter()
                .filter(|node| node.op_type == "RotaryEmbedding")
                .count(),
            6
        );
        assert!(
            graph
                .initializer
                .iter()
                .filter(|value| value.name.ends_with(".weight"))
                .all(|value| value.raw_data.is_empty() && value.float_data.is_empty())
        );
    }
}

#[test]
fn dense_recipe_uses_existing_packed_decode_bias_and_tied_embedding_contracts() {
    let mut facts = fixture();
    let tensors = facts["tensors"].as_object_mut().unwrap();
    tensors.remove("output.weight");
    tensors.insert(
        "blk.1.attn_q.weight".into(),
        json!({
            "storage_dtype":2,"storage_shape":[5184],"shape":[96,96],
            "bytes":5184,"packed_format":"gguf:q4_0"
        }),
    );
    tensors.insert(
        "blk.0.ffn_up.bias".into(),
        json!({
            "storage_dtype":1,"storage_shape":[192],"shape":[192],"bytes":768,"packed_format":null
        }),
    );
    let binary = compile(&facts).unwrap();
    let model = decode_model(&binary, &onnx_runtime_loader::OnnxLoadLimits::default()).unwrap();
    let graph = model.graph.unwrap();
    assert_eq!(
        graph
            .initializer
            .iter()
            .filter(|value| value.name == "token_embd.weight")
            .count(),
        1
    );
    assert!(
        !graph
            .initializer
            .iter()
            .any(|value| value.name == "output.weight")
    );
    assert!(
        graph
            .node
            .iter()
            .any(|node| node.op_type == "DequantizePacked"
                && node.input == ["blk.1.attn_q.weight"]
                && node.output == ["decoded.blk.1.attn_q.weight"])
    );
    assert!(
        graph.node.iter().any(|node| node.op_type == "Add"
            && node.input.iter().any(|name| name == "blk.0.ffn_up.bias"))
    );
    assert!(graph.node.iter().any(|node| node.op_type == "Transpose"
        && node.output == ["transpose.token_embd"]
        && node.input == ["token_embd.weight"]));
}

#[test]
fn dense_recipe_rejects_wrong_architecture_and_inconsistent_or_unimplemented_semantics() {
    for (key, value, diagnostic) in [
        (
            "general.architecture",
            json!("unregistered"),
            "general.architecture",
        ),
        ("llama.block_count", json!(0), "block_count"),
        ("llama.embedding_length", json!(97), "embedding geometry"),
        ("llama.attention.head_count", json!(5), "query.head_size"),
        ("llama.rope.dimension_count", json!(3), "attention geometry"),
        (
            "llama.rope.scaling.type",
            json!("yarn"),
            "rope.scaling.type",
        ),
        ("llama.expert_count", json!(8), "expert_count"),
        (
            "llama.attention.key_length",
            json!(99),
            "attention.key_length",
        ),
        (
            "llama.attention.value_length",
            json!([8, 13, 16]),
            "attention.value_length",
        ),
        (
            "llama.feed_forward_length",
            json!(191),
            "feed_forward_length",
        ),
        ("llama.attention.sliding_window", json!(8), "sliding_window"),
        (
            "llama.attention.sliding_window_pattern",
            json!([true, false, true]),
            "sliding_window",
        ),
    ] {
        let mut facts = fixture();
        facts["metadata"][key] = value;
        let error = compile(&facts).unwrap_err().to_string();
        assert!(error.contains(diagnostic), "{key}: {error}");
    }
}

#[test]
fn dense_recipe_applies_global_rotary_factors_to_every_consuming_layer() {
    for (dtype, bytes, reference) in [
        (1, 16, "rope_freqs.weight"),
        (10, 8, "decoded.rope_freqs.weight"),
    ] {
        let mut facts = fixture();
        facts["metadata"]["llama.attention.head_count"] = json!(12);
        for layer in 0..3 {
            for kind in ["k", "v"] {
                facts["tensors"][format!("blk.{layer}.attn_{kind}.weight")] = json!({
                    "storage_dtype":1,"storage_shape":[8,96],"shape":[8,96],"bytes":3072,"packed_format":null
                });
            }
        }
        facts["tensors"]["rope_freqs.weight"] = json!({
            "storage_dtype":dtype,"storage_shape":[4],"shape":[4],"bytes":bytes,"packed_format":null
        });
        let graph = decode_model(
            &compile(&facts).unwrap(),
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )
        .unwrap()
        .graph
        .unwrap();
        for layer in 0..3 {
            let frequency = format!("layer.{layer}.factored_frequencies");
            assert!(graph.node.iter().any(|node| node.op_type == "Div"
                && node.input
                    == [
                        format!("layer.{layer}.inverse_frequencies"),
                        reference.into()
                    ]
                && node.output == [frequency.clone()]));
            assert!(graph.node.iter().any(|node| node.op_type == "Mul"
                && node.input == ["positions.column".to_owned(), frequency.clone()]
                && node.output == [format!("layer.{layer}.angles")]));
        }
        facts["tensors"]["rope_freqs.weight"]["shape"] = json!([3]);
        assert!(
            compile(&facts)
                .unwrap_err()
                .to_string()
                .contains("rope_freqs.weight")
        );
    }
}

#[test]
fn dense_recipe_rejects_unconsumed_tensor_roles_and_inconsistent_projection_geometry() {
    for (name, shape, diagnostic) in [
        ("blk.1.attn_q.weight", vec![96, 95], "blk.1.attn_q.weight"),
        (
            "blk.1.attn_output.weight",
            vec![96, 95],
            "blk.1.attn_output.weight",
        ),
        ("blk.1.ffn_norm.weight", vec![95], "blk.1.ffn_norm.weight"),
        (
            "blk.1.ffn_down.weight",
            vec![96, 191],
            "feed-forward geometry",
        ),
        ("blk.1.attn_q.bias", vec![95], "blk.1.attn_q.bias"),
        (
            "blk.1.attn_q_norm.weight",
            vec![12],
            "consumes this source tensor role",
        ),
        ("output.weight", vec![17, 96], "output tensor geometry"),
    ] {
        let mut facts = fixture();
        facts["tensors"][name] = json!({"storage_dtype":1,"storage_shape":shape,
            "shape":shape,"bytes":shape.iter().product::<usize>()*4,"packed_format":null});
        let error = compile(&facts).unwrap_err().to_string();
        assert!(error.contains(diagnostic), "{name}: {error}");
    }
    let mut facts = fixture();
    facts["tensors"]
        .as_object_mut()
        .unwrap()
        .remove("output.weight");
    facts["tensors"]["output.bias"] = json!({"storage_dtype":1,"storage_shape":[16],
        "shape":[16],"bytes":64,"packed_format":null});
    assert!(
        compile(&facts)
            .unwrap_err()
            .to_string()
            .contains("output.bias")
    );
    let mut facts = fixture();
    facts["metadata"]["llama.attention.head_count"] = json!([12, 8]);
    assert!(
        compile(&facts)
            .unwrap_err()
            .to_string()
            .contains("head-count layer inventory")
    );
}
