//! Actual converted GGUF versus independently executed HF CLIP + affine MLP.
use nxrt_loader::{KeyedWeightFile, OpenedWeightSource};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_mobius::gguf::clip::{self, BuildOptions};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, path::Path, sync::Arc};
#[derive(Debug)]
struct OriginalMapping;
impl ExternalMappingAdmission for OriginalMapping {
    fn reserve(
        &self,
        _: &Path,
        _: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(()))
    }
}
#[test]
fn clip_mlp_native_matches_actual_hf_all_saved_blocks_and_original_mapping() {
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/clip_mlp_legacy_f32_golden.json")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("source.gguf"),
        include_bytes!("fixtures/clip_mlp_legacy_f32.gguf"),
    )
    .unwrap();
    let admission = Arc::new(OriginalMapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "source.gguf", "source.gguf")
        .unwrap()
        .admit_and_map(admission.clone(), || Ok(()))
        .unwrap();
    let digest = source
        .digest()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    assert_eq!(golden["source_sha256"].as_str().unwrap(), digest);
    let index = source.gguf_index().unwrap();
    let product = clip::resolve(
        &index,
        BuildOptions {
            max_layers: 8,
            max_tensors: 128,
            max_nodes: 1024,
            max_inline_bytes: 65536,
        },
    )
    .unwrap();
    let model = nxrt_mobius::models::clip::VisionTask { observations: true }
        .build(
            &product.module,
            nxrt_mobius::builder::Limits {
                max_nodes: 1024,
                max_inline_bytes: 65536,
            },
        )
        .unwrap();
    assert_eq!(
        (
            model.executed_layers,
            model.patch_rows,
            model.projected_width
        ),
        (2, 4, 4)
    );
    assert_eq!(product.image.mean, [0.; 3]);
    assert_eq!(product.image.std, [1.; 3]);
    let graph = model.artifact.graph;
    let identity = source.mapping().identity();
    let pointer = source.mapping().bytes().as_ptr();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph, vec![KeyedWeightFile::gguf_source(source.clone())])
        .external_weight_mapping_admission(admission)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let mappings = session
        .initializer_store()
        .retained_external_mappings()
        .collect::<Vec<_>>();
    assert_eq!(mappings.len(), 1);
    assert_eq!(mappings[0].identity(), identity);
    assert_eq!(mappings[0].bytes().as_ptr(), pointer);
    drop(mappings);
    drop(index);
    drop(source);
    // Actual worker session owns the original backing after prepared source is gone.
    let raw = include_bytes!("fixtures/clip_mlp_pixels_rgb_f32.bin");
    let rgb = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    let mut nchw = vec![0.; 48];
    for pixel in 0..16 {
        for channel in 0..3 {
            nchw[channel * 16 + pixel] = rgb[pixel * 3 + channel];
        }
    }
    let input = Tensor::from_f32(&[1, 3, 4, 4], &nchw).unwrap();
    let names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    let outputs = names
        .into_iter()
        .zip(session.run(&[("pixel_values", &input)]).unwrap())
        .collect::<BTreeMap<_, _>>();
    let references = golden["outputs"].as_object().unwrap();
    assert_eq!(outputs.len(), references.len());
    for (name, reference) in references {
        let actual = &outputs[name];
        let shape = reference["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        assert_eq!(actual.shape, shape, "{name}");
        let values = actual.to_vec_f32();
        let expected = reference["values"].as_array().unwrap();
        assert_eq!(values.len(), expected.len());
        for (i, (&a, b)) in values.iter().zip(expected).enumerate() {
            let b = b.as_f64().unwrap() as f32;
            assert!(
                a.is_finite() && (a - b).abs() <= 5e-5 * (1. + b.abs()),
                "{name}[{i}]: Native={a}, actualHF={b}"
            );
        }
    }
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        1,
        "no emitted ONNX/cache files"
    );
}

#[test]
fn clip_frontend_rejects_geometry_and_resource_limits_then_healthy_retry() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("source.gguf"),
        include_bytes!("fixtures/clip_mlp_legacy_f32.gguf"),
    )
    .unwrap();
    let source = OpenedWeightSource::open_confined(dir.path(), "source.gguf", "source.gguf")
        .unwrap()
        .admit_and_map(Arc::new(OriginalMapping), || Ok(()))
        .unwrap();
    let index = source.gguf_index().unwrap();
    let options = || BuildOptions {
        max_layers: 8,
        max_tensors: 128,
        max_nodes: 1024,
        max_inline_bytes: 65536,
    };
    let mut facts = nxrt_loader::gguf_index(
        source.mapping().bytes(),
        u64::try_from(source.mapping().bytes().len()).unwrap(),
    )
    .unwrap();
    // Malformed facts never reach the canonical weight binder or a session.
    facts.tensors.remove("v.class_embd");
    assert!(clip::build(&facts, options()).is_err());
    let mut limited = options();
    limited.max_layers = 1;
    assert!(clip::build(&index, limited).is_err());
    let mut limited = options();
    limited.max_nodes = 0;
    assert!(clip::build(&index, limited).is_err());
    let mut limited = options();
    limited.max_inline_bytes = 0;
    assert!(clip::build(&index, limited).is_err());
    assert_eq!(
        clip::build(&index, options())
            .unwrap()
            .model
            .executed_layers,
        2
    );
}

#[test]
fn legacy_clip_projection_dim_is_not_the_decoder_projector_width() {
    use nxrt_loader::GgufMetadataValue;

    let bytes = include_bytes!("fixtures/clip_mlp_legacy_f32.gguf");
    let mut index = nxrt_loader::gguf_index(bytes, bytes.len().try_into().unwrap()).unwrap();
    assert!(matches!(
        index.metadata.get("clip.has_llava_projector"),
        Some(GgufMetadataValue::Bool(true))
    ));
    index
        .metadata
        .insert("clip.vision.projection_dim", GgufMetadataValue::Uint32(3));
    let options = BuildOptions {
        max_layers: 8,
        max_tensors: 128,
        max_nodes: 1024,
        max_inline_bytes: 65536,
    };
    assert_eq!(
        clip::build(&index, options).unwrap().model.projected_width,
        4
    );

    index.metadata.remove("clip.has_llava_projector");
    let Err(error) = clip::build(&index, options) else {
        panic!("without the legacy role, the declared decoder projector width must match");
    };
    assert!(error.to_string().contains("declared_projection"));
}

#[test]
fn clip_modules_reuse_parameters_within_a_graph_and_across_graphs() {
    use nxrt_mobius::builder::{GraphBuilder, Limits, Module};
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/clip_mlp_legacy_f32_golden.json")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("source.gguf"),
        include_bytes!("fixtures/clip_mlp_legacy_f32.gguf"),
    )
    .unwrap();
    let admission = Arc::new(OriginalMapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "source.gguf", "source.gguf")
        .unwrap()
        .admit_and_map(admission.clone(), || Ok(()))
        .unwrap();
    let index = source.gguf_index().unwrap();
    let resolved = clip::resolve(
        &index,
        BuildOptions {
            max_layers: 8,
            max_tensors: 128,
            max_nodes: 2048,
            max_inline_bytes: 65536,
        },
    )
    .unwrap();
    let raw = include_bytes!("fixtures/clip_mlp_pixels_rgb_f32.bin");
    let rgb = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    let mut nchw = vec![0.; 48];
    for pixel in 0..16 {
        for channel in 0..3 {
            nchw[channel * 16 + pixel] = rgb[pixel * 3 + channel];
        }
    }
    let image = Tensor::from_f32(&[1, 3, 4, 4], &nchw).unwrap();
    // One actual module instance lowers twice in one task, then into another
    // graph. No parameter/source descriptor is rebuilt for a new graph origin.
    for copies in [2, 1] {
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 2048,
            max_inline_bytes: 65536,
        });
        for copy in 0..copies {
            let input = graph
                .input(
                    &format!("image_{copy}"),
                    nxrt_ir::DataType::Float32,
                    vec![1.into(), 3.into(), 4.into(), 4.into()],
                )
                .unwrap();
            let features = resolved.module.forward(&mut graph.ops(), input).unwrap();
            let projected = graph
                .ops()
                .reshape_to(&features.image_features, &[-1, 4])
                .unwrap();
            for (name, value) in [
                ("encoder_input", features.encoder_input),
                ("encoder_features", features.encoder_features),
                ("patch_features", features.patch_features),
                ("image_features", projected),
            ] {
                graph.output(&format!("copy{copy}_{name}"), &value).unwrap();
            }
        }
        let graph = graph.finish().unwrap();
        let original_parameters = graph
            .initializers()
            .keys()
            .filter_map(|&id| graph.try_value(id).and_then(|v| v.name.as_deref()))
            .filter(|name| index.tensors.contains_key(*name))
            .count();
        assert_eq!(
            original_parameters,
            index.tensors.len(),
            "repeated module calls retain one original parameter per source key, not duplicated learned weights"
        );
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(admission.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let bindings = session
            .initializer_store()
            .retained_external_mappings()
            .collect::<Vec<_>>();
        assert_eq!(bindings.len(), 1);
        assert_eq!(
            bindings[0].bytes().as_ptr(),
            source.mapping().bytes().as_ptr()
        );
        drop(bindings);
        let input_names = (0..copies)
            .map(|n| format!("image_{n}"))
            .collect::<Vec<_>>();
        let inputs = input_names
            .iter()
            .map(|name| (name.as_str(), &image))
            .collect::<Vec<_>>();
        let names = session
            .outputs()
            .iter()
            .map(|p| p.name.clone())
            .collect::<Vec<_>>();
        let outputs = names
            .into_iter()
            .zip(session.run(&inputs).unwrap())
            .collect::<BTreeMap<_, _>>();
        assert_eq!(outputs.len(), copies * 4);
        for copy in 0..copies {
            for (name, reference) in golden["outputs"].as_object().unwrap() {
                let value = &outputs[&format!("copy{copy}_{name}")];
                let shape = reference["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect::<Vec<_>>();
                assert_eq!(value.shape, shape);
                let actual = value.to_vec_f32();
                let expected = reference["values"].as_array().unwrap();
                assert_eq!(actual.len(), expected.len());
                for (&a, b) in actual.iter().zip(expected) {
                    let b = b.as_f64().unwrap() as f32;
                    assert!(
                        a.is_finite() && (a - b).abs() <= 5e-5 * (1. + b.abs()),
                        "copy{copy}/{name}: Native={a}, independent HF={b}"
                    );
                }
            }
        }
    }
}
