//! Independent ordinary decode-core oracle for authored processor fixtures.
//! Scores and vocabulary come from each fixture; no runtime architecture rule.
use onnx_genai_engine::{Engine, EngineConfig, EngineDecodeBackend};
use onnx_genai_metadata::decoder_workflow::{DecoderFacts, decoder_workflow};
use onnx_genai_metadata::{DecoderAbi, TensorContract};
use std::path::Path;

pub fn plain_engine(
    scores: &[f32],
    tokenizer: &Path,
) -> anyhow::Result<(tempfile::TempDir, Engine)> {
    let root = tempfile::tempdir()?;
    let mut tokenizer_json: serde_json::Value = serde_json::from_slice(&std::fs::read(tokenizer)?)?;
    let algorithm = match tokenizer_json["model"]["type"].as_str() {
        Some("BPE") => "bpe",
        Some("WordLevel") => "word_level",
        other => anyhow::bail!(
            "oracle fixture tokenizer algorithm {other:?} must be explicitly declared"
        ),
    };
    let eos = scores.len();
    tokenizer_json["model"]["vocab"]["<oracle-eos>"] = serde_json::json!(eos);
    std::fs::write(
        root.path().join("tokenizer.json"),
        serde_json::to_vec_pretty(&tokenizer_json)?,
    )?;
    let scores = scores
        .iter()
        .copied()
        .chain(std::iter::once(-1e30))
        .collect::<Vec<f32>>();
    let abi = DecoderAbi {
        token_input: Some("ids".into()),
        logits_output: Some("scores".into()),
        kv_inputs: Some(vec!["past_key".into(), "past_value".into()]),
        kv_outputs: Some(vec!["present_key".into(), "present_value".into()]),
        ..Default::default()
    };
    let facts = DecoderFacts {
        max_sequence_length: Some(32),
        port_contracts: std::collections::BTreeMap::from([
            (
                "past_key".into(),
                serde_json::from_value(
                    serde_json::json!({"dtype":"float32","shape":[1,1,"past",1],"batch_layout":{"kind":"request_aligned","axis":0}}),
                )?,
            ),
            (
                "past_value".into(),
                serde_json::from_value(
                    serde_json::json!({"dtype":"float32","shape":[1,1,"past",1],"batch_layout":{"kind":"request_aligned","axis":0}}),
                )?,
            ),
            (
                "present_key".into(),
                serde_json::from_value(
                    serde_json::json!({"dtype":"float32","shape":[1,1,"total",1],"batch_layout":{"kind":"request_aligned","axis":0}}),
                )?,
            ),
            (
                "present_value".into(),
                serde_json::from_value(
                    serde_json::json!({"dtype":"float32","shape":[1,1,"total",1],"batch_layout":{"kind":"request_aligned","axis":0}}),
                )?,
            ),
            (
                "ids".into(),
                serde_json::from_value::<TensorContract>(
                    serde_json::json!({"dtype":"int64","shape":[1,"sequence"],"batch_layout":{"kind":"request_aligned","axis":0}}),
                )?,
            ),
            (
                "scores".into(),
                serde_json::from_value::<TensorContract>(
                    serde_json::json!({"dtype":"float32","shape":[1,1,scores.len()],"batch_layout":{"kind":"request_aligned","axis":0}}),
                )?,
            ),
        ]),
    };
    let mut workflow = serde_json::to_value(decoder_workflow(
        &abi,
        onnx_genai_metadata::ComponentImplementation::Onnx {
            artifact: "oracle.onnx.textproto".into(),
        },
        &facts,
    )?)?;
    workflow["publication_mode"] = serde_json::json!("commit_only");
    for output in workflow["outputs"]
        .as_object_mut()
        .expect("authored outputs")
        .values_mut()
    {
        output["family"] = serde_json::json!({"kind":"materialized"});
    }
    let metadata = serde_json::json!({"schema_version":"v1.14","package":{"tokenizer":{"algorithm":algorithm,"vocab_size":scores.len(),"special_tokens":{"eos_token_id":[eos]},"artifacts":[{"location":"tokenizer.json"}]}},"pipeline":{"workflow":workflow}});
    std::fs::write(
        root.path().join("inference_metadata.yaml"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    let data = scores
        .iter()
        .map(|score| format!("float_data: {score}"))
        .collect::<Vec<_>>()
        .join(" ");
    std::fs::write(
        root.path().join("oracle.onnx.textproto"),
        format!(
            r#"ir_version: 10
opset_import {{ domain: "" version: 21 }}
graph {{ name: "ordinary_canonical_selection_oracle"
 node {{ input: "ids" output: "ids_float" op_type: "Cast" attribute {{name: "to" i: 1 type: INT}} }}
 node {{ input: "ids_float" input: "kv_axes" output: "step_kv" op_type: "Unsqueeze" }}
 node {{ input: "past_key" input: "step_kv" output: "present_key" op_type: "Concat" attribute {{name: "axis" i: 2 type: INT}} }}
 node {{ input: "past_value" input: "step_kv" output: "present_value" op_type: "Concat" attribute {{name: "axis" i: 2 type: INT}} }}
 initializer {{name: "kv_axes" data_type: 7 dims: 2 int64_data: 1 int64_data: 3}}
 input {{ name: "past_key" type {{tensor_type {{elem_type: 1 shape {{dim {{dim_value: 1}} dim {{dim_value: 1}} dim {{dim_param: "past"}} dim {{dim_value: 1}}}}}}}}}}
 input {{ name: "past_value" type {{tensor_type {{elem_type: 1 shape {{dim {{dim_value: 1}} dim {{dim_value: 1}} dim {{dim_param: "past"}} dim {{dim_value: 1}}}}}}}}}}
 output {{ name: "present_key" type {{tensor_type {{elem_type: 1 shape {{dim {{dim_value: 1}} dim {{dim_value: 1}} dim {{dim_param: "total"}} dim {{dim_value: 1}}}}}}}}}}
 output {{ name: "present_value" type {{tensor_type {{elem_type: 1 shape {{dim {{dim_value: 1}} dim {{dim_value: 1}} dim {{dim_param: "total"}} dim {{dim_value: 1}}}}}}}}}}
 node {{ output: "scores" op_type: "Constant" attribute {{ name: "value" type: TENSOR t {{ data_type: 1 dims: 1 dims: 1 dims: {} {} }} }} }}
 input {{ name: "ids" type {{ tensor_type {{ elem_type: 7 shape {{ dim {{ dim_value: 1 }} dim {{ dim_param: "sequence" }} }} }} }} }}
 output {{ name: "scores" type {{ tensor_type {{ elem_type: 1 shape {{ dim {{ dim_value: 1 }} dim {{ dim_value: 1 }} dim {{ dim_value: {} }} }} }} }} }}
}}
"#,
            scores.len(),
            data,
            scores.len()
        ),
    )?;
    let engine = Engine::from_dir(
        root.path(),
        EngineConfig {
            #[cfg(feature = "native-backend")]
            decode_backend: EngineDecodeBackend::Native,
            #[cfg(feature = "native-backend")]
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            #[cfg(not(feature = "native-backend"))]
            decode_backend: EngineDecodeBackend::Ort,
            ..Default::default()
        },
    )?;
    Ok((root, engine))
}

pub fn byte_tokenizer(root: &Path, vocabulary: usize) -> anyhow::Result<()> {
    let pieces = ["<0xC3>", "<0xA9>", "END", "TAIL", "OPEN", "other"];
    anyhow::ensure!(
        vocabulary <= pieces.len(),
        "byte-boundary fixture must explicitly supply its vocabulary"
    );
    let vocab = serde_json::Map::from_iter(
        pieces[..vocabulary]
            .iter()
            .enumerate()
            .map(|(id, piece)| ((*piece).into(), serde_json::json!(id))),
    );
    let tokenizer = serde_json::json!({"version":"1.0","added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,
        "decoder":{"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"}]},
        "model":{"type":"BPE","vocab":vocab,"merges":[],"unk_token":pieces[vocabulary-1],"byte_fallback":true}});
    std::fs::write(
        root.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tokenizer)?,
    )?;
    Ok(())
}
