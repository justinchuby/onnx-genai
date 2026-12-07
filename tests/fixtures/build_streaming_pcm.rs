// Shared authored Native waveform fixture; not a speech model or recognition claim.
use serde_json::json;
use std::path::Path;

#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    pub nonfinite_second: bool,
    pub empty_first: bool,
}

pub fn build(root: &Path, fixtures: &Path, options: Options) {
    std::fs::create_dir_all(root.join("pcm")).unwrap();
    for name in [
        "model.onnx.textproto",
        "tokenizer.json",
        "inference_metadata.yaml",
    ] {
        std::fs::copy(
            fixtures.join("tiny-native-engine").join(name),
            root.join(name),
        )
        .unwrap();
    }
    let select = if options.nonfinite_second {
        r#"node { input:"iteration_f" input:"one" output:"late" op_type:"GreaterOrEqual" }
node { input:"late" input:"bad_coefficients" input:"coefficients" output:"selected_coefficients" op_type:"Where" }"#
    } else {
        r#"node { input:"coefficients" output:"selected_coefficients" op_type:"Identity" }"#
    };
    let publish = if options.empty_first {
        r#"initializer { name:"zero_i" data_type:7 dims:1 int64_data:0 }
initializer { name:"three_i" data_type:7 dims:1 int64_data:3 }
initializer { name:"sample_axis" data_type:7 dims:1 int64_data:2 }
initializer { name:"sample_step" data_type:7 dims:1 int64_data:1 }
node { input:"iteration" input:"zero_i" output:"first" op_type:"Equal" }
node { input:"first" input:"zero_i" input:"three_i" output:"sample_end" op_type:"Where" }
node { input:"full_pcm" input:"zero_i" input:"sample_end" input:"sample_axis" input:"sample_step" output:"pcm" op_type:"Slice" }"#
    } else {
        r#"node { input:"full_pcm" output:"pcm" op_type:"Identity" }"#
    };
    let bad = [f32::NAN; 6]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .map(|byte| format!("\\{byte:03o}"))
        .collect::<String>();
    let model = format!(
        r#"ir_version:11
opset_import {{ domain:"" version:18 }}
graph {{
 name:"authored_incremental_waveform"
 initializer {{ name:"one" data_type:1 dims:1 float_data:1 }}
 initializer {{ name:"coefficients" data_type:1 dims:1 dims:2 dims:3 float_data:0.03125 float_data:-0.0625 float_data:0.125 float_data:-0.25 float_data:0.0625 float_data:-0.03125 }}
 initializer {{ name:"bad_coefficients" data_type:1 dims:1 dims:2 dims:3 raw_data:"{bad}" }}
 node {{ input:"token" output:"token_f" op_type:"Cast" attribute {{ name:"to" type:INT i:1 }} }}
 node {{ input:"iteration" output:"iteration_f" op_type:"Cast" attribute {{ name:"to" type:INT i:1 }} }}
 node {{ input:"token_f" input:"iteration_f" output:"sum" op_type:"Add" }}
 node {{ input:"sum" input:"one" output:"summary" op_type:"Add" }}
 {select}
 node {{ input:"summary" input:"selected_coefficients" output:"full_pcm" op_type:"Mul" }}
 {publish}
 input {{ name:"token" type {{ tensor_type {{ elem_type:7 shape {{ dim {{ dim_value:1 }} dim {{ dim_value:1 }} }} }} }} }}
 input {{ name:"iteration" type {{ tensor_type {{ elem_type:7 shape {{ dim {{ dim_value:1 }} }} }} }} }}
 output {{ name:"pcm" type {{ tensor_type {{ elem_type:1 shape {{ dim {{ dim_value:1 }} dim {{ dim_value:2 }} dim {{ dim_param:"chunk_samples" }} }} }} }} }}
 output {{ name:"summary" type {{ tensor_type {{ elem_type:1 shape {{ dim {{ dim_value:1 }} dim {{ dim_value:1 }} }} }} }} }}
}}
"#
    );
    std::fs::write(root.join("pcm/model.onnx.textproto"), model).unwrap();
    let path = root.join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    metadata["schema_version"] = serde_yaml::to_value("v1.7").unwrap();
    // The inherited generation_eos loop requires package-owned tokenizer facts.
    // Derive its real EOS ids from the copied tokenizer's declared processor;
    // token 1 remains an ordinary selectable token in the waveform fixtures.
    let tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("tokenizer.json")).unwrap()).unwrap();
    let eos_ids = tokenizer["post_processor"]["special_tokens"]["<eos>"]["ids"]
        .as_array()
        .expect("maintained tiny tokenizer declares EOS ids");
    assert_eq!(eos_ids, &vec![json!(3)]);
    metadata["package"]["tokenizer"]["special_tokens"]["eos_token_id"] =
        serde_yaml::to_value(eos_ids).unwrap();

    let workflow = &mut metadata["pipeline"]["workflow"];
    for (_, output) in workflow["outputs"].as_mapping_mut().unwrap() {
        output["family"] = serde_yaml::to_value(json!({"kind":"materialized"})).unwrap();
    }
    workflow["publication_mode"] = serde_yaml::to_value("commit_only").unwrap();
    // Structured execution must initialize the state the Native physical host
    // otherwise supplies. Author the same real empty-state/sequence-input graphs
    // as the maintained mixed_media_decoder, using this decoder's original IO.
    use onnx_genai_model_io::GraphIo as _;
    let io = onnx_genai_model_io::graph_io_from_model_path(
        &root.join("model.onnx.textproto"),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let key = io
        .inputs()
        .iter()
        .find(|port| port.name == "past_key_values.0.key")
        .unwrap();
    let value = io
        .inputs()
        .iter()
        .find(|port| port.name == "past_key_values.0.value")
        .unwrap();
    assert_eq!(key.dtype, onnx_genai_model_io::DataType::Float32);
    assert_eq!(value.dtype, key.dtype);
    assert_eq!(key.shape.len(), 4);
    assert_eq!(key.shape, value.shape);
    let (heads, width) = (key.shape[1], key.shape[3]);
    assert!(heads > 0 && width > 0);
    std::fs::write(root.join("pcm/initialize_state.onnx.textproto"),format!(r#"ir_version:11
opset_import {{domain:"" version:18}}
graph {{name:"declared_empty_state"
 initializer {{name:"batch_axis" data_type:7 dims:1 int64_data:0}}
 initializer {{name:"tail" data_type:7 dims:3 int64_data:{heads} int64_data:0 int64_data:{width}}}
 node {{input:"tokens" output:"token_shape" op_type:"Shape"}}
 node {{input:"token_shape" input:"batch_axis" output:"batch" op_type:"Gather" attribute {{name:"axis" type:INT i:0}}}}
 node {{input:"batch" input:"tail" output:"empty_shape" op_type:"Concat" attribute {{name:"axis" type:INT i:0}}}}
 node {{input:"empty_shape" output:"cache_0" op_type:"ConstantOfShape" attribute {{name:"value" type:TENSOR t {{data_type:1 dims:1 float_data:0}}}}}}
 node {{input:"cache_0" output:"cache_1" op_type:"Identity"}}
 input {{name:"tokens" type {{tensor_type {{elem_type:7 shape {{dim {{dim_param:"batch"}} dim {{dim_param:"sequence"}}}}}}}}}}
 output {{name:"cache_0" type {{tensor_type {{elem_type:1 shape {{dim {{dim_param:"batch"}} dim {{dim_value:{heads}}} dim {{dim_value:0}} dim {{dim_value:{width}}}}}}}}}}}
 output {{name:"cache_1" type {{tensor_type {{elem_type:1 shape {{dim {{dim_param:"batch"}} dim {{dim_value:{heads}}} dim {{dim_value:0}} dim {{dim_value:{width}}}}}}}}}}}
}}
"#)).unwrap();
    std::fs::write(root.join("pcm/sequence_inputs.onnx.textproto"),format!(r#"ir_version:11
opset_import {{domain:"" version:18}}
graph {{name:"declared_sequence_inputs"
 initializer {{name:"axis0" data_type:7 int64_data:0}}
 initializer {{name:"axis1" data_type:7 int64_data:1}}
 initializer {{name:"axis2" data_type:7 int64_data:2}}
 initializer {{name:"vector_axis" data_type:7 dims:1 int64_data:0}}
 initializer {{name:"one" data_type:7 int64_data:1}}
 node {{input:"tokens" output:"token_shape" op_type:"Shape"}}
 node {{input:"past" output:"past_shape" op_type:"Shape"}}
 node {{input:"token_shape" input:"axis0" output:"batch" op_type:"Gather" attribute {{name:"axis" type:INT i:0}}}}
 node {{input:"token_shape" input:"axis1" output:"sequence" op_type:"Gather" attribute {{name:"axis" type:INT i:0}}}}
 node {{input:"past_shape" input:"axis2" output:"past_length" op_type:"Gather" attribute {{name:"axis" type:INT i:0}}}}
 node {{input:"past_length" input:"sequence" output:"total" op_type:"Add"}}
 node {{input:"batch" input:"vector_axis" output:"batch_vector" op_type:"Unsqueeze"}}
 node {{input:"total" input:"vector_axis" output:"total_vector" op_type:"Unsqueeze"}}
 node {{input:"batch_vector" input:"total_vector" output:"mask_shape" op_type:"Concat" attribute {{name:"axis" type:INT i:0}}}}
 node {{input:"mask_shape" output:"attention_mask" op_type:"ConstantOfShape" attribute {{name:"value" type:TENSOR t {{data_type:7 dims:1 int64_data:1}}}}}}
 node {{input:"past_length" input:"total" input:"one" output:"positions" op_type:"Range"}}
 node {{input:"positions" input:"vector_axis" output:"position_row" op_type:"Unsqueeze"}}
 node {{input:"position_row" input:"token_shape" output:"position_ids" op_type:"Expand"}}
 input {{name:"tokens" type {{tensor_type {{elem_type:7 shape {{dim {{dim_param:"batch"}} dim {{dim_param:"sequence"}}}}}}}}}}
 input {{name:"past" type {{tensor_type {{elem_type:1 shape {{dim {{dim_param:"batch"}} dim {{dim_value:{heads}}} dim {{dim_param:"past_sequence"}} dim {{dim_value:{width}}}}}}}}}}}
 output {{name:"attention_mask" type {{tensor_type {{elem_type:7 shape {{dim {{dim_param:"batch"}} dim {{dim_param:"context"}}}}}}}}}}
 output {{name:"position_ids" type {{tensor_type {{elem_type:7 shape {{dim {{dim_param:"batch"}} dim {{dim_param:"sequence"}}}}}}}}}}
}}
"#)).unwrap();
    let tensor = |dtype: &str, shape: serde_json::Value| json!({"dtype":dtype,"shape":shape,"optional":false,"batch_layout":{"kind":"request_aligned","axis":0}});
    let tokens = tensor("int64", json!(["batch", "sequence"]));
    let past = tensor("float32", json!(["batch", heads, "past_sequence", width]));
    let empty = tensor("float32", json!(["batch", heads, 0, width]));
    workflow["components"]["initialize_state"]=serde_yaml::to_value(json!({"implementation":{"kind":"onnx","artifact":"pcm/initialize_state.onnx.textproto"},"ports":{"inputs":{"tokens":tokens.clone()},"outputs":{"cache_0":empty.clone(),"cache_1":empty}},"contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"state_initialization","state_history":"empty"}}})).unwrap();
    workflow["components"]["sequence_inputs"]=serde_yaml::to_value(json!({"implementation":{"kind":"onnx","artifact":"pcm/sequence_inputs.onnx.textproto"},"ports":{"inputs":{"tokens":tokens.clone(),"past":past.clone()},"outputs":{"attention_mask":tensor("int64",json!(["batch","context"])),"position_ids":tokens}},"contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"input_preparation"}}})).unwrap();
    workflow["steps"][0]["setup"]=serde_yaml::to_value(json!([{"kind":"invoke","component":"initialize_state","inputs":{"tokens":"request.input_ids"},"outputs":{"cache_0":"initialized.decoder_kv.0000","cache_1":"initialized.decoder_kv.0001"}}])).unwrap();
    for cell in ["decoder_kv.0000", "decoder_kv.0001"] {
        workflow["state"][cell]["initializer"] =
            serde_yaml::to_value(format!("initialized.{cell}")).unwrap();
        workflow["state"][cell]["contract"] = serde_yaml::to_value(past.clone()).unwrap();
        workflow["state"][cell]["recurrence"] = serde_yaml::to_value(
            json!({"kind":"bounded","axis":2,"max":"package.sequence_capacity"}),
        )
        .unwrap();
    }
    let body = workflow["steps"][0]["steps"].as_sequence_mut().unwrap();
    for node in body.iter_mut() {
        if node["component"].as_str() == Some("decoder") {
            // Each iteration must feed the same actual carried token extent as
            // its sequence-derived mask and positions, not the original prompt.
            node["inputs"]["input_ids"] = serde_yaml::to_value("sequence").unwrap();
            node["inputs"]["attention_mask"] =
                serde_yaml::to_value("context.attention_mask").unwrap();
            node["inputs"]["position_ids"] = serde_yaml::to_value("context.position_ids").unwrap();
        }
    }
    body.insert(0,serde_yaml::to_value(json!({"kind":"invoke","component":"sequence_inputs","inputs":{"tokens":"sequence","past":"decoder_kv.0000"},"outputs":{"attention_mask":"context.attention_mask","position_ids":"context.position_ids"}})).unwrap());
    for input in ["application.attention_mask", "application.position_ids"] {
        workflow["inputs"]
            .as_mapping_mut()
            .unwrap()
            .remove(serde_yaml::Value::String(input.into()));
    }
    workflow["outputs"]["audio"] = serde_yaml::to_value(json!({
        "contract":{"dtype":"float32","shape":[1,2,"Any"],"optional":false,"batch_layout":{"kind":"request_aligned","axis":0}},
        "role":"audio","family":{"kind":"materialized"},"stage":"pre_adapter",
        "media":{"container":"raw","encoding":"pcm_f32_le","sample_rate_hz":16000,"channels":2,"delivery":"streaming"}
    })).unwrap();
    workflow["outputs"]["summary"] = serde_yaml::to_value(json!({
        "contract":{"dtype":"float32","shape":[1,1],"optional":false,"batch_layout":{"kind":"request_aligned","axis":0}},
        "role":"tensor","family":{"kind":"materialized"},"stage":"pre_adapter"
    })).unwrap();
    workflow["components"]["waveform"] = serde_yaml::to_value(json!({
        "implementation":{"kind":"onnx","artifact":"pcm/model.onnx.textproto"},
        "contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"feature_encoding"}},
        "ports":{"inputs":{
            "token":{"dtype":"int64","shape":[1,1],"optional":false,"batch_layout":{"kind":"request_aligned","axis":0}},
            "iteration":{"dtype":"int64","shape":[1],"optional":false,"batch_layout":{"kind":"request_aligned","axis":0}}
        },"outputs":{
            "pcm":{"dtype":"float32","shape":[1,2,"Any"],"optional":false,"batch_layout":{"kind":"request_aligned","axis":0}},
            "summary":{"dtype":"float32","shape":[1,1],"optional":false,"batch_layout":{"kind":"request_aligned","axis":0}}
        }}
    })).unwrap();
    let body = workflow["steps"][0]["steps"].as_sequence_mut().unwrap();
    for node in [
        json!({"kind":"invoke","component":"waveform","inputs":{"token":"step.token","iteration":"loop.iteration"},"outputs":{"pcm":"step.pcm","summary":"step.summary"}}),
        json!({"kind":"emit","value":"step.pcm","output":"audio","mode":"append","axis":2}),
        json!({"kind":"emit","value":"step.summary","output":"summary","mode":"replace"}),
    ] {
        body.push(serde_yaml::to_value(node).unwrap());
    }
    std::fs::write(path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
}

/// Independent scalar source formula, interleaved by frame (not transport code).
pub fn expected_f32(selected_token: u32, iterations: usize) -> Vec<f32> {
    let left = [1.0_f32 / 32.0, -1.0 / 16.0, 1.0 / 8.0];
    let right = [-1.0_f32 / 4.0, 1.0 / 16.0, -1.0 / 32.0];
    let mut samples = Vec::new();
    for iteration in 0..iterations {
        let base = selected_token as f32 + iteration as f32 + 1.0;
        for sample in 0..3 {
            samples.push(left[sample] * base);
            samples.push(right[sample] * base);
        }
    }
    samples
}
