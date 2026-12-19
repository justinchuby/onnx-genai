use nxrt_engine::{EngineConfig, EngineDecodeBackend};
use std::path::PathBuf;
pub(crate) fn external_weight_mtp_worker_fixture() -> tempfile::TempDir {
    use nxrt_loader::proto::onnx;
    use prost::Message;
    let source =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("mtp")).unwrap();
    for file in [
        "tokenizer.json",
        "embedding.f32",
        "lm_head.f32",
        "mtp/model.onnx.textproto",
    ] {
        std::fs::copy(source.join(file), root.path().join(file)).unwrap();
    }
    let metadata = std::fs::read_to_string(source.join("inference_metadata.yaml")).unwrap();
    std::fs::write(
        root.path().join("inference_metadata.yaml"),
        metadata.replace("artifact: model.onnx.textproto", "artifact: model.onnx"),
    )
    .unwrap();
    let bytes = nxrt_loader::read_model_binary(
        source.join("model.onnx.textproto"),
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut model = onnx::ModelProto::decode(bytes.as_slice()).unwrap();
    let tensor = model
        .graph
        .as_mut()
        .unwrap()
        .initializer
        .iter_mut()
        .find(|tensor| tensor.name == "transformer.wte.weight")
        .unwrap();
    let payload = std::mem::take(&mut tensor.raw_data);
    assert!(!payload.is_empty());
    // The exact original tensor payload is unchanged. Padding is real mapped
    // backing whose full capacity must be preadmitted, not a guessed model bill.
    let referenced = payload.len();
    let mut backing = payload;
    backing.resize(backing.len().max(64 * 1024), 0);
    std::fs::write(root.path().join("weights.bin"), backing).unwrap();
    tensor.data_location = onnx::tensor_proto::DataLocation::External as i32;
    tensor.external_data = [
        ("location", "weights.bin".to_owned()),
        ("offset", "0".to_owned()),
        ("length", referenced.to_string()),
    ]
    .into_iter()
    .map(|(key, value)| onnx::StringStringEntryProto {
        key: key.into(),
        value,
    })
    .collect();
    std::fs::write(root.path().join("model.onnx"), model.encode_to_vec()).unwrap();
    root
}

#[cfg(feature = "native-backend")]
pub(crate) fn explicit_native_mtp_worker_config(path: &std::path::Path) -> EngineConfig {
    // Opt into the existing canonical MTP loader without altering the fixture's
    // false distribution-preserving declaration or the production defaults.
    let metadata: serde_yaml::Value =
        serde_yaml::from_slice(&std::fs::read(path.join("inference_metadata.yaml")).unwrap())
            .unwrap();
    assert_eq!(
        metadata["speculative"]["distribution_preserving"].as_bool(),
        Some(false)
    );
    let proposer = metadata["speculative"]["proposer"].as_str().unwrap();
    let execution = &metadata["speculative"]["proposal_execution"];
    let head =
        metadata["pipeline"]["workflow"]["components"][proposer]["implementation"]["artifact"]
            .as_str()
            .unwrap();
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
        speculative_mode: nxrt_engine::SpeculativeMode::Mtp(nxrt_engine::MtpConfig {
            head_model: path.join(head),
            target_hidden_output: execution["target_hidden"]["output"]
                .as_str()
                .unwrap()
                .into(),
            embedding_weights: path.join("embedding.f32"),
            lm_head_weights: path.join("lm_head.f32"),
            vocab_size: usize::try_from(metadata["model"]["vocab_size"].as_u64().unwrap()).unwrap(),
            hidden_size: usize::try_from(execution["hidden_size"].as_u64().unwrap()).unwrap(),
            kv_mode: nxrt_ort::MtpDraftKvMode::HiddenThreaded,
            num_speculative_tokens: EngineConfig::default().num_speculative_tokens,
        }),
        ..Default::default()
    }
}
