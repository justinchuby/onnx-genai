// Test-only ordinary decoder: explicit provenance, real low-rank source, no map.
use anyhow::Context;
use onnx_runtime_loader::proto::onnx;
use prost::Message;
use serde_json::json;
use std::path::Path;

pub struct FixtureTokens {
    pub positive: u32,
    pub negative: u32,
}
pub fn build(root: &Path, source: &Path) -> anyhow::Result<FixtureTokens> {
    fn copy_tree(source: &Path, target: &Path) -> anyhow::Result<()> {
        std::fs::create_dir_all(target)?;
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                copy_tree(&entry.path(), &target.join(entry.file_name()))?;
            } else {
                std::fs::copy(entry.path(), target.join(entry.file_name()))?;
            }
        }
        Ok(())
    }
    copy_tree(source, root)?;
    let metadata_path = root.join("inference_metadata.yaml");
    let mut doc: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata_path)?)?;
    let metadata: onnx_genai_metadata::InferenceMetadata = serde_yaml::from_value(doc.clone())?;
    let workflow = &metadata
        .pipeline
        .as_ref()
        .context("fixture requires an authored workflow")?
        .workflow;
    let component = onnx_genai_metadata::classify_workflow(workflow)
        .contracted_single_decoder()
        .context("fixture must declare one contracted decoder")?
        .to_owned();
    let logits = metadata
        .decoder_io()
        .and_then(|io| io.logits_output.as_ref())
        .context("fixture must declare its logits output")?
        .clone();
    let artifact =
        doc["pipeline"]["workflow"]["components"][&component]["implementation"]["artifact"]
            .as_str()
            .context("fixture requires its declared ONNX artifact")?
            .to_owned();
    let bytes = onnx_runtime_loader::read_model_binary(
        root.join(&artifact),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )?;
    let mut model = onnx::ModelProto::decode(bytes.as_slice())?;
    let graph = model.graph.as_mut().context("fixture has no graph")?;
    let vocab: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("tokenizer.json"))?)?;
    let vocab = vocab["model"]["vocab"]
        .as_object()
        .context("fixture requires explicit vocabulary")?;
    let width = vocab.len();
    let positive = u32::try_from(
        vocab["hello"]
            .as_u64()
            .context("fixture vocabulary requires hello")?,
    )?;
    let negative = u32::try_from(
        vocab["world"]
            .as_u64()
            .context("fixture vocabulary requires world")?,
    )?;
    anyhow::ensure!(
        graph
            .node
            .iter()
            .filter(|node| node.output.contains(&logits))
            .count()
            == 1,
        "fixture requires exactly one logits producer"
    );
    anyhow::ensure!(
        !graph.node.iter().any(|node| node.input.contains(&logits)),
        "fixture logits must be a terminal graph output"
    );
    for node in &mut graph.node {
        for name in &mut node.output {
            if name == &logits {
                *name = "discovery.base_logits".into();
            }
        }
    }
    let tensor = |name: &str, dims: Vec<i64>, values: Vec<f32>| onnx::TensorProto {
        name: name.into(),
        dims,
        data_type: onnx::tensor_proto::DataType::Float as i32,
        float_data: values,
        ..Default::default()
    };
    graph.initializer.extend([
        tensor("discovery.zero", vec![], vec![0.]),
        tensor("discovery.one", vec![], vec![1.]),
        onnx::TensorProto {
            name: "discovery.last_axis".into(),
            dims: vec![1],
            data_type: onnx::tensor_proto::DataType::Int64 as i32,
            int64_data: vec![-1],
            ..Default::default()
        },
    ]);
    let mut values = vec![0f32; (width + 1) * width];
    for i in 0..width {
        values[i * width + i] = 1.;
    }
    let mut weight = tensor(
        "exported.opaque.matrix",
        vec![i64::try_from(width + 1)?, i64::try_from(width)?],
        values,
    );
    weight.metadata_props.extend([
        onnx::StringStringEntryProto {
            key: "fixture.original_parameter".into(),
            value: "literal.projection.weight".into(),
        },
        onnx::StringStringEntryProto {
            key: "fixture.storage_axes".into(),
            value: "in_out".into(),
        },
    ]);
    graph.initializer.push(weight);
    let node = |op: &str, inputs: &[&str], output: &str| onnx::NodeProto {
        name: format!("fixture.{output}"),
        op_type: op.into(),
        input: inputs.iter().map(|v| (*v).into()).collect(),
        output: vec![output.into()],
        ..Default::default()
    };
    let mut sum = node(
        "ReduceSum",
        &["discovery.base_logits", "discovery.last_axis"],
        "discovery.sum",
    );
    sum.attribute.push(onnx::AttributeProto {
        name: "keepdims".into(),
        r#type: onnx::attribute_proto::AttributeType::Int as i32,
        i: Some(1),
        ..Default::default()
    });
    let mut concat = node(
        "Concat",
        &["discovery.base_logits", "discovery.constant"],
        "discovery.activation",
    );
    concat.attribute.push(onnx::AttributeProto {
        name: "axis".into(),
        r#type: onnx::attribute_proto::AttributeType::Int as i32,
        i: Some(-1),
        ..Default::default()
    });
    graph.node.extend([
        sum,
        node(
            "Mul",
            &["discovery.sum", "discovery.zero"],
            "discovery.zeros",
        ),
        node(
            "Add",
            &["discovery.zeros", "discovery.one"],
            "discovery.constant",
        ),
        concat,
        node(
            "MatMul",
            &["discovery.activation", "exported.opaque.matrix"],
            &logits,
        ),
    ]);
    std::fs::write(root.join("model.onnx"), model.encode_to_vec())?;
    doc["pipeline"]["workflow"]["components"][&component]["implementation"]["artifact"] =
        serde_yaml::to_value("model.onnx")?;
    if root.join(&artifact) != root.join("model.onnx") {
        std::fs::remove_file(root.join(&artifact))?;
    }
    let mut artifacts = serde_json::Map::new();
    for (index, alias, magnitude) in [(0, "red", 30f32), (1, "blue", -30f32)] {
        let config = format!("adapters/{alias}/adapter_config.json");
        let file = format!("adapters/{alias}/adapter_model.safetensors");
        std::fs::create_dir_all(root.join(format!("adapters/{alias}")))?;
        std::fs::write(
            root.join(&config),
            serde_json::to_vec(
                &json!({"peft_type":"LORA","r":1,"lora_alpha":1.0,"target_modules":["projection"],"bias":"none","fan_in_fan_out":false}),
            )?,
        )?;
        let prefix = "base_model.model.literal.projection";
        let mut header = serde_json::to_vec(
            &json!({format!("{prefix}.lora_A.weight"):{"dtype":"F32","shape":[1,width+1],"data_offsets":[0,(width+1)*4]},format!("{prefix}.lora_B.weight"):{"dtype":"F32","shape":[width,1],"data_offsets":[(width+1)*4,(2*width+1)*4]}}),
        )?;
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut body = (header.len() as u64).to_le_bytes().to_vec();
        body.extend_from_slice(&header);
        let mut a = vec![0f32; width + 1];
        a[width] = 1.;
        let mut b = vec![0f32; width];
        b[positive as usize] = magnitude;
        b[negative as usize] = -magnitude;
        for v in a.iter().chain(&b) {
            body.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(root.join(&file), body)?;
        artifacts.insert(alias.into(),json!({"index":index,"identity":alias,"version":"1","rank":1,"alpha":1.0,"dtype":"float32","weights":[{"location":file,"config_location":config,"loader_capability":"onnx-genai.adapters.hf-peft@1","scale_encoding":"alpha_over_rank","format":"hf_peft"}]}));
    }
    doc["pipeline"]["workflow"]["publication_mode"] = serde_yaml::to_value("commit_only")?;
    for output in doc["pipeline"]["workflow"]["outputs"]
        .as_mapping_mut()
        .context("fixture requires declared outputs")?
        .values_mut()
    {
        output["family"] = serde_yaml::to_value(json!({"kind":"materialized"}))?;
    }
    let eos = vocab["<eos>"]
        .as_u64()
        .context("fixture declares its vocabulary EOS spelling")?;
    if doc["package"].is_null() {
        doc["package"] = serde_yaml::to_value(json!({}))?;
    }
    if doc["package"]["tokenizer"].is_null() {
        doc["package"]["tokenizer"] = serde_yaml::to_value(
            json!({"algorithm":"word_level","vocab_size":width,"artifacts":[{"location":"tokenizer.json"}]}),
        )?;
    }
    if doc["package"]["tokenizer"]["special_tokens"].is_null() {
        doc["package"]["tokenizer"]["special_tokens"] = serde_yaml::to_value(json!({}))?;
    }
    doc["package"]["tokenizer"]["special_tokens"]["eos_token_id"] =
        serde_yaml::to_value(json!([eos]))?;
    doc["schema_version"] = serde_yaml::to_value("v1")?;
    doc["adapters"] = serde_yaml::to_value(
        json!({"targets":{"kind":"discover","component":component,"source_identity":{"kind":"original_parameter_names","metadata_property":"fixture.original_parameter"},"source_storage":{"kind":"metadata_property","metadata_property":"fixture.storage_axes"}},"selection":{"kind":"request","max_adapters":2},"application_capability":"onnx-genai.adapters@1","artifacts":artifacts}),
    )?;
    std::fs::write(metadata_path, serde_yaml::to_string(&doc)?)?;
    Ok(FixtureTokens { positive, negative })
}
