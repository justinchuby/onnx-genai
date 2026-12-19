//! In-memory paired graph product. Component keys bind actual admitted sources.
use super::prepared_import::PreparedImport;
use super::*;
use crate::pipeline::{NativeComponentGraph, PreparedWorkflow};
use nxrt_ir::graph_io::GraphTensorInfo;
use nxrt_metadata::*;
use nxrt_mobius::models::embedding;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub(super) fn contract(port: &GraphTensorInfo, request: bool) -> anyhow::Result<TensorContract> {
    Ok(TensorContract {
        dtype: port.dtype.clone(),
        shape: port
            .dimensions
            .iter()
            .map(|d| match d {
                None => Ok(TensorDimension::Any),
                Some(n) => i64::try_from(*n)
                    .map(TensorDimension::Fixed)
                    .with_context(|| {
                        format!(
                            "actual graph port {:?} dimension {n} exceeds INT64",
                            port.name
                        )
                    }),
            })
            .collect::<anyhow::Result<Vec<_>>>()?,
        optional: false,
        batch_layout: if request {
            BatchLayout::RequestAligned { axis: 0 }
        } else {
            BatchLayout::Shared
        },
        padding: vec![],
    })
}

pub(super) fn component(
    graph: &nxrt_ir::Graph,
    purpose: &str,
    request_aligned_ports: &[&str],
) -> anyhow::Result<WorkflowComponent> {
    graph_component(graph, Some(purpose), request_aligned_ports)
}

pub(super) fn graph_component(
    graph: &nxrt_ir::Graph,
    purpose: Option<&str>,
    request_aligned_ports: &[&str],
) -> anyhow::Result<WorkflowComponent> {
    let info = nxrt_mobius::io::model_graph_info(graph)?;
    for name in request_aligned_ports {
        anyhow::ensure!(
            info.inputs
                .iter()
                .chain(&info.outputs)
                .any(|port| port.name == *name),
            "prepared task {:?} declares request-aligned port {name:?} absent from its actual graph; update its task interface contract",
            purpose.unwrap_or("ordinary graph")
        );
    }
    Ok(WorkflowComponent {
        implementation: ComponentImplementation::Graph,
        ports: ComponentPorts {
            inputs: info
                .inputs
                .iter()
                .map(|p| {
                    Ok((
                        p.name.clone(),
                        contract(p, request_aligned_ports.contains(&p.name.as_str()))?,
                    ))
                })
                .collect::<anyhow::Result<BTreeMap<_, _>>>()?,
            outputs: info
                .outputs
                .iter()
                .map(|p| {
                    Ok((
                        p.name.clone(),
                        contract(p, request_aligned_ports.contains(&p.name.as_str()))?,
                    ))
                })
                .collect::<anyhow::Result<BTreeMap<_, _>>>()?,
            roles: BTreeMap::new(),
        },
        contract: purpose.map(|purpose| ComponentContract {
            id: extensions::AUXILIARY_COMPUTE_V1.identity.into(),
            version: "1.0".into(),
            equivalence: Default::default(),
            bindings: BTreeMap::new(),
            parameters: BTreeMap::from([("purpose".into(), ScalarValue::String(purpose.into()))]),
        }),
        application_overridable: false,
        effects: vec![],
        row_scope: None,
        cache_affects_state: BTreeSet::new(),
        batch_capacity: None,
        extensions: Default::default(),
    })
}
pub(super) fn invoke(
    component: &str,
    inputs: &[(&str, &str)],
    outputs: &[(&str, &str)],
) -> WorkflowStep {
    WorkflowStep::Invoke {
        component: component.into(),
        inputs: inputs
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect(),
        outputs: outputs
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect(),
        state_groups: Default::default(),
    }
}
pub(super) fn application(name: &str, contract: TensorContract, media: bool) -> WorkflowInput {
    WorkflowInput {
        contract,
        role: if media {
            SemanticInputRole::Runtime {
                version: "1.0".into(),
                role: RuntimeInputRole::Media,
            }
        } else {
            SemanticInputRole::Opaque
        },
        source: if media {
            WorkflowInputSource::Request
        } else {
            WorkflowInputSource::Application { name: name.into() }
        },
        required: true,
        default: None,
        present_as: None,
        externally_suppliable: false,
        prompt_template: None,
    }
}
pub(super) fn attach(
    imported: &mut PreparedImport,
    decoder: nxrt_mobius::gguf::BuiltModel,
    metadata_document: serde_json::Value,
    group: &nxrt_loader::AdmittedGgufGroup<'_>,
    config: &EngineConfig,
    control: &crate::ModelLoadControl,
) -> anyhow::Result<()> {
    attach_multimodal(
        imported,
        decoder,
        metadata_document,
        group,
        config,
        control,
        true,
        false,
    )
}

pub(super) fn attach_audio(
    imported: &mut PreparedImport,
    decoder: nxrt_mobius::gguf::BuiltModel,
    metadata_document: serde_json::Value,
    group: &nxrt_loader::AdmittedGgufGroup<'_>,
    config: &EngineConfig,
    control: &crate::ModelLoadControl,
) -> anyhow::Result<()> {
    attach_multimodal(
        imported,
        decoder,
        metadata_document,
        group,
        config,
        control,
        false,
        true,
    )
}

pub(super) fn attach_vision_and_audio(
    imported: &mut PreparedImport,
    decoder: nxrt_mobius::gguf::BuiltModel,
    metadata_document: serde_json::Value,
    group: &nxrt_loader::AdmittedGgufGroup<'_>,
    config: &EngineConfig,
    control: &crate::ModelLoadControl,
) -> anyhow::Result<()> {
    attach_multimodal(
        imported,
        decoder,
        metadata_document,
        group,
        config,
        control,
        true,
        true,
    )
}

pub(super) fn attach_windowed_image(
    imported: &mut PreparedImport,
    decoder: nxrt_mobius::gguf::BuiltModel,
    metadata_document: serde_json::Value,
    worker: crate::multimodal::windowed_image::WindowedImageWorker,
    config: &EngineConfig,
) -> anyhow::Result<()> {
    let graph_info = decoder.graph_info()?;
    let graph_contracts = graph_info
        .inputs
        .iter()
        .chain(&graph_info.outputs)
        .map(|port| {
            Ok((
                port.name.clone(),
                contract(port, port.name != "position_ids")?,
            ))
        })
        .collect::<anyhow::Result<BTreeMap<_, _>>>()?;
    let embedding = crate::multimodal::windowed_embedding::build_windowed_embedding(
        decoder.input_embedding.clone(),
        nxrt_mobius::builder::Limits {
            max_nodes: config.onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: config.gguf_import.graph_bytes.get(),
        },
    )?;
    let producer = nxrt_metadata::decoder_workflow::EmbeddingProducer {
        name: "embedding".into(),
        component: component(
            &embedding.graph,
            "input_preparation",
            &["token_ids", "inputs_embeds"],
        )?,
        token_input: "token_ids".into(),
        iteration_input: Some("iteration".into()),
        embeddings_output: "inputs_embeds".into(),
        inputs: BTreeMap::from([
            ("features".into(), "image.features".into()),
            ("insert_at".into(), "image.insert_at".into()),
            ("prefill_position_ids".into(), "image.positions".into()),
            ("position_offset".into(), "image.rotary".into()),
        ]),
        outputs: BTreeMap::from([
            ("inputs_embeds".into(), "image.embeddings".into()),
            ("position_ids".into(), "image.step_positions".into()),
            ("next_position".into(), "image.next_rotary".into()),
        ]),
        decoder_inputs: BTreeMap::from([("position_ids".into(), "position_ids".into())]),
    };
    let mut workflow = nxrt_metadata::decoder_workflow::decoder_workflow_with_embedding_producer(
        &decoder.decoder_abi(),
        ComponentImplementation::Graph,
        &nxrt_metadata::decoder_workflow::DecoderFacts {
            max_sequence_length: Some(decoder.max_sequence_length),
            port_contracts: graph_contracts,
        },
        producer,
    )?;
    workflow.inputs.remove("application.position_ids");
    let embedding = NativeComponentGraph {
        graph: embedding.graph,
        weights: imported.keyed_files.clone(),
    };
    let component = &workflow.components["embedding"];
    let scalar = component.ports.inputs["position_offset"].clone();
    for (input, contract) in [
        ("image.features", component.ports.inputs["features"].clone()),
        (
            "image.insert_at",
            component.ports.inputs["insert_at"].clone(),
        ),
        (
            "image.positions",
            component.ports.inputs["prefill_position_ids"].clone(),
        ),
        ("image.initial_rotary", scalar.clone()),
    ] {
        workflow
            .inputs
            .insert(input.into(), application(input, contract, false));
    }
    workflow.state.insert(
        "image.rotary".into(),
        WorkflowStateCell {
            contract: scalar,
            class: WorkflowStateClass::Semantic,
            scope: WorkflowStateScope::Invocation,
            initializer: "image.initial_rotary".into(),
            recurrence: ShapeRecurrence::Invariant,
            management: StateManagement::Workflow,
            release_boundary: None,
            service_group: None,
            session: None,
        },
    );
    let carried = workflow
        .steps
        .iter_mut()
        .find_map(|step| match step {
            WorkflowStep::Loop { carried, .. } => Some(carried),
            _ => None,
        })
        .context("windowed worker decoder lost its declared generation loop")?;
    carried.push(WorkflowCarry {
        cell: "image.rotary".into(),
        initial: None,
        next: "image.next_rotary".into(),
    });
    let graphs = BTreeMap::from([
        ("embedding".into(), embedding),
        (
            "decoder".into(),
            NativeComponentGraph {
                graph: decoder.graph.clone(),
                weights: imported.keyed_files.clone(),
            },
        ),
    ]);
    finish_paired_workflow(
        imported,
        decoder.graph,
        metadata_document,
        workflow,
        &graph_info,
        graphs,
        serde_json::Map::new(),
        config,
    )?;
    imported.windowed_image = Some(worker);
    Ok(())
}

fn build_audio_preprocessing(
    audio: &nxrt_mobius::gguf::audio_mmproj::AudioContract,
    mel_contract: &TensorContract,
) -> anyhow::Result<AudioPreprocessingProgram> {
    use nxrt_mobius::gguf::audio_mmproj::AudioPreprocessKind;
    match audio.kind {
        AudioPreprocessKind::RawWaveform => anyhow::bail!(
            "audio mmproj requires framed raw-waveform preprocessing, which is not yet wired for the paired workflow adapter; refusing silent log-mel substitution"
        ),
        AudioPreprocessKind::WhisperLogMel | AudioPreprocessKind::HtkNaturalLogMel => {}
    }
    let mut decode = AudioTransform::new("decode");
    decode.outputs = Some(vec!["samples".into()]);
    let mut resample = AudioTransform::new("resample");
    resample.inputs = Some(vec!["samples".into()]);
    resample.outputs = Some(vec!["resampled".into()]);
    resample.sample_rate = Some(audio.sample_rate);
    let mut log_mel = AudioTransform::new("log_mel");
    log_mel.inputs = Some(vec!["resampled".into()]);
    log_mel.outputs = Some(vec!["mel".into()]);
    log_mel.num_mel_bins = Some(audio.n_mel);
    log_mel.n_fft = Some(audio.n_fft);
    log_mel.hop_length = Some(audio.hop_length);
    log_mel.window = Some("hann".into());
    log_mel.sample_rate = Some(audio.sample_rate);
    let mut transforms = vec![decode, resample];
    let output_source = match audio.kind {
        AudioPreprocessKind::WhisperLogMel => {
            log_mel.mel_scale = Some("slaney".into());
            transforms.push(log_mel);
            let mut norm = AudioTransform::new("normalize");
            norm.inputs = Some(vec!["mel".into()]);
            norm.outputs = Some(vec!["features".into()]);
            norm.mode = Some("whisper_log_mel".into());
            transforms.push(norm);
            "features"
        }
        AudioPreprocessKind::HtkNaturalLogMel => {
            log_mel.mel_scale = Some("htk".into());
            log_mel.projection = Some("magnitude".into());
            log_mel.log_base = Some("natural".into());
            transforms.push(log_mel);
            "mel"
        }
        AudioPreprocessKind::RawWaveform => unreachable!(),
    };
    Ok(AudioPreprocessingProgram {
        transforms,
        outputs: vec![AudioOutputBinding {
            name: "input_features".into(),
            source: output_source.into(),
            content: "audio_features".into(),
            dtype: "float32".into(),
            contract: Some(mel_contract.clone()),
            pad_value: None,
            optional: None,
        }],
    })
}

#[allow(clippy::too_many_arguments)]
fn attach_multimodal(
    imported: &mut PreparedImport,
    decoder: nxrt_mobius::gguf::BuiltModel,
    metadata_document: serde_json::Value,
    group: &nxrt_loader::AdmittedGgufGroup<'_>,
    config: &EngineConfig,
    control: &crate::ModelLoadControl,
    enable_vision: bool,
    enable_audio: bool,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        enable_vision || enable_audio,
        "multimodal attachment requires at least one enabled vision or audio sidecar"
    );
    let index = &group.index().index;
    let companion_files = group.keyed_files();
    let bounds = || nxrt_mobius::gguf::clip::BuildOptions {
        max_layers: config.onnx_load_limits.expanded_nodes.get(),
        max_tensors: config.gguf_import.max_fact_values.get(),
        max_nodes: config.onnx_load_limits.expanded_nodes.get(),
        max_inline_bytes: config.gguf_import.graph_bytes.get(),
    };
    anyhow::ensure!(
        decoder.decoder.sequence_source == Some(SequenceInputKind::InputsEmbeds),
        "paired preparation requires the already built InputsEmbeds task; do not replace it with a token graph or rebuild the model"
    );
    let decoder_hidden = decoder.input_embedding.logical_shape[1];

    let vision = if enable_vision {
        let built = nxrt_mobius::gguf::clip::build(index, bounds())?;
        anyhow::ensure!(
            decoder_hidden == built.model.projected_width,
            "mmproj vision projected width {} does not match decoder embedding width {}; use the companion trained for this decoder instead of reshaping its output",
            built.model.projected_width,
            decoder_hidden
        );
        if let Some(marker) = built.unpadded.and_then(|profile| profile.end_marker) {
            let ids = imported.tokenizer.encode_with_options(
                marker,
                nxrt_model_io::TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )?;
            anyhow::ensure!(
                ids.len() == 1
                    && imported.tokenizer.inner().token_to_id(marker) == ids.first().copied(),
                "mmproj image boundary {marker:?} is not a single declared decoder token; use the companion trained for this tokenizer"
            );
        }
        Some(built)
    } else {
        None
    };

    let audio = if enable_audio {
        let built = nxrt_mobius::gguf::audio_mmproj::build(index, bounds())?;
        anyhow::ensure!(
            decoder_hidden == built.model.projected_width,
            "mmproj audio projected width {} does not match decoder embedding width {}; use the companion trained for this decoder instead of reshaping its output",
            built.model.projected_width,
            decoder_hidden
        );
        Some(built)
    } else {
        None
    };

    let assembly = match (enable_vision, enable_audio) {
        (true, true) => embedding::SequenceAssembly::InsertTwoDynamicFeatures,
        _ => embedding::SequenceAssembly::InsertDynamicFeatures,
    };
    let embedding_module = embedding::EmbeddingAssembler::new(
        nxrt_mobius::builder::Parameter::new(decoder.input_embedding.clone()),
        assembly,
    )?;
    let embedding = embedding::EmbeddingTask.build(
        &embedding_module,
        nxrt_mobius::builder::Limits {
            max_nodes: config.onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: config.gguf_import.graph_bytes.get(),
        },
    )?;

    control.check(crate::ModelLoadPhase::BuildGraph)?;
    imported.verify_sources_unchanged()?;
    let empty_module = embedding::EmptyFeatures::new(decoder_hidden)?;
    let empty_features = embedding::EmptyFeaturesTask.build(
        &empty_module,
        nxrt_mobius::builder::Limits {
            max_nodes: config.onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: config.gguf_import.graph_bytes.get(),
        },
    )?;

    let mut preprocessing_map = serde_json::Map::new();
    let pixel_contract = if let Some(vision) = &vision {
        let size = vision.image.image_size;
        let size_i64 =
            i64::try_from(size).context("mmproj image edge exceeds INT64 tensor contracts")?;
        let edge = if vision.unpadded.is_some() {
            TensorDimension::Any
        } else {
            TensorDimension::Fixed(size_i64)
        };
        let contract = TensorContract {
            dtype: "float32".into(),
            shape: vec![
                TensorDimension::Fixed(1),
                TensorDimension::Fixed(3),
                edge.clone(),
                edge,
            ],
            optional: false,
            batch_layout: BatchLayout::RequestAligned { axis: 0 },
            padding: vec![],
        };
        let mut decode = VisionTransform::new("decode_rgb");
        decode.outputs = Some(vec!["decoded".into()]);
        let mut resize = VisionTransform::new("resize");
        resize.outputs = Some(vec!["resized".into()]);
        if let Some(profile) = vision.unpadded {
            resize.size = Some(VisionSizeSpec::Square(profile.max_edge));
            resize.mode = Some("longest_edge_align".into());
            resize.interpolation = Some("bicubic_opencv".into());
            resize.patch_size = Some(profile.patch_size);
            resize.merge_size = Some(profile.merge_size);
        } else {
            resize.size = Some(VisionSizeSpec::Square(
                u32::try_from(size).context("vision image edge exceeds uint32")?,
            ));
            resize.mode = Some(vision.image.fit.wire().into());
            resize.interpolation = Some(vision.image.interpolation.wire().into());
            resize.resize_pad_rgb = Some(vision.image.pad_rgb);
        }
        let mut rescale = VisionTransform::new("rescale");
        rescale.outputs = Some(vec!["scaled".into()]);
        rescale.scale = Some(1.0 / 255.0);
        let mut normalize = VisionTransform::new("normalize");
        normalize.outputs = Some(vec!["pixels".into()]);
        normalize.mean = Some(vision.image.mean.to_vec());
        normalize.std = Some(vision.image.std.to_vec());
        let program = VisionPreprocessingProgram {
            transforms: vec![decode, resize, rescale, normalize],
            outputs: vec![VisionOutputBinding {
                source: "pixels".into(),
                name: "pixel_values".into(),
                content: "pixels".into(),
                dtype: "float32".into(),
                contract: Some(contract.clone()),
                pad_value: None,
                optional: None,
            }],
        };
        preprocessing_map.insert(
            "image".into(),
            serde_json::to_value(&program)
                .context("bind typed vision preprocessing into paired model identity")?,
        );
        Some(contract)
    } else {
        None
    };

    let mel_contract = if let Some(audio) = &audio {
        let mel_i64 =
            i64::try_from(audio.audio.n_mel).context("mmproj n_mel exceeds INT64 contracts")?;
        let contract = TensorContract {
            dtype: "float32".into(),
            shape: vec![
                TensorDimension::Fixed(1),
                TensorDimension::Fixed(mel_i64),
                TensorDimension::Any,
            ],
            optional: false,
            batch_layout: BatchLayout::RequestAligned { axis: 0 },
            padding: vec![],
        };
        let program = build_audio_preprocessing(&audio.audio, &contract)?;
        preprocessing_map.insert(
            "audio".into(),
            serde_json::to_value(&program)
                .context("bind typed audio preprocessing into paired model identity")?,
        );
        Some(contract)
    } else {
        None
    };

    let graph_info = decoder.graph_info()?;
    let graph_contracts = graph_info
        .inputs
        .iter()
        .chain(&graph_info.outputs)
        .map(|port| Ok((port.name.clone(), contract(port, true)?)))
        .collect::<anyhow::Result<BTreeMap<_, _>>>()?;

    let pos_cell = if enable_vision {
        "image.position"
    } else {
        "audio.position"
    };
    let pos_zero = if enable_vision {
        "image.zero"
    } else {
        "audio.zero"
    };
    let emb_out = if enable_vision {
        "image.embeddings"
    } else {
        "audio.embeddings"
    };
    let pos_out = if enable_vision {
        "image.positions"
    } else {
        "audio.positions"
    };
    let next_pos_out = if enable_vision {
        "image.next_position"
    } else {
        "audio.next_position"
    };

    let mut producer_inputs = BTreeMap::from([("position_offset".into(), pos_cell.into())]);
    match (enable_vision, enable_audio) {
        (true, false) => {
            producer_inputs.insert("insert_at".into(), "image.insert_at".into());
            producer_inputs.insert("features".into(), "image.features".into());
        }
        (false, true) => {
            producer_inputs.insert("insert_at".into(), "audio.insert_at".into());
            producer_inputs.insert("features".into(), "audio.features".into());
        }
        (true, true) => {
            producer_inputs.insert("insert_at".into(), "image.insert_at".into());
            producer_inputs.insert("features".into(), "image.features".into());
            producer_inputs.insert("secondary_insert_at".into(), "audio.insert_at".into());
            producer_inputs.insert("secondary_features".into(), "audio.features".into());
        }
        (false, false) => unreachable!(),
    }

    let producer = nxrt_metadata::decoder_workflow::EmbeddingProducer {
        name: "embedding".into(),
        component: component(
            &embedding.graph,
            "input_preparation",
            &["token_ids", "inputs_embeds", "position_ids"],
        )?,
        token_input: "token_ids".into(),
        iteration_input: Some("iteration".into()),
        embeddings_output: "inputs_embeds".into(),
        inputs: producer_inputs,
        outputs: BTreeMap::from([
            ("inputs_embeds".into(), emb_out.into()),
            ("position_ids".into(), pos_out.into()),
            ("next_position".into(), next_pos_out.into()),
        ]),
        decoder_inputs: BTreeMap::from([("position_ids".into(), "position_ids".into())]),
    };
    let mut workflow = nxrt_metadata::decoder_workflow::decoder_workflow_with_embedding_producer(
        &decoder.decoder_abi(),
        nxrt_metadata::ComponentImplementation::Graph,
        &nxrt_metadata::decoder_workflow::DecoderFacts {
            max_sequence_length: Some(decoder.max_sequence_length),
            port_contracts: graph_contracts,
        },
        producer,
    )?;
    let mut components = workflow
        .components
        .iter()
        .map(|(name, definition)| (name.clone(), definition.clone()))
        .collect::<BTreeMap<_, _>>();
    workflow.inputs.remove("application.position_ids");
    let scalar = TensorContract {
        dtype: "int64".into(),
        shape: vec![TensorDimension::Fixed(1)],
        optional: false,
        batch_layout: BatchLayout::Shared,
        padding: vec![],
    };
    workflow.inputs.insert(
        pos_zero.into(),
        WorkflowInput {
            contract: scalar.clone(),
            role: SemanticInputRole::Opaque,
            source: WorkflowInputSource::Literal,
            required: false,
            default: Some(LiteralValue::Scalar(ScalarValue::Integer(0))),
            present_as: None,
            externally_suppliable: false,
            prompt_template: None,
        },
    );
    workflow.state.insert(
        pos_cell.into(),
        WorkflowStateCell {
            contract: scalar.clone(),
            class: WorkflowStateClass::Semantic,
            scope: WorkflowStateScope::Invocation,
            initializer: pos_zero.into(),
            recurrence: ShapeRecurrence::Invariant,
            management: StateManagement::Workflow,
            release_boundary: None,
            service_group: None,
            session: None,
        },
    );

    let mut empty_component = component(&empty_features.graph, "input_preparation", &[])?;
    empty_component
        .ports
        .outputs
        .get_mut("features")
        .context("empty feature graph lost its output")?
        .shape[0] = TensorDimension::Any;
    components.insert("empty_features".into(), empty_component);

    let mut graphs = BTreeMap::from([
        (
            "empty_features".into(),
            NativeComponentGraph {
                graph: empty_features.graph,
                weights: vec![],
            },
        ),
        (
            "decoder".into(),
            NativeComponentGraph {
                graph: decoder.graph.clone(),
                weights: imported.keyed_files.clone(),
            },
        ),
        (
            "embedding".into(),
            NativeComponentGraph {
                graph: embedding.graph,
                weights: imported.keyed_files.clone(),
            },
        ),
    ]);

    let mut setup_branches = Vec::new();
    let mut image_geometry = None;
    let audio_contract_copy = audio.as_ref().map(|a| a.audio);

    if let (Some(vision), Some(pixel_contract)) = (vision, pixel_contract) {
        image_geometry = Some(super::prepared_import::ImageInputContract::paired(
            vision.model.patch_rows,
            decoder.max_sequence_length,
            vision.unpadded,
        ));
        workflow.inputs.insert(
            "image.encoded".into(),
            application(
                "image.encoded",
                TensorContract {
                    dtype: "uint8".into(),
                    shape: vec![TensorDimension::Any],
                    optional: false,
                    batch_layout: BatchLayout::Shared,
                    padding: vec![],
                },
                true,
            ),
        );
        {
            let encoded = workflow
                .inputs
                .get_mut("image.encoded")
                .context("paired workflow lost encoded image input")?;
            encoded.required = false;
            encoded.present_as = Some("image.present".into());
        }
        workflow.inputs.insert(
            "image.insert_at".into(),
            application("image.insert_at", scalar.clone(), false),
        );
        {
            let boundary = workflow
                .inputs
                .get_mut("image.insert_at")
                .context("paired workflow lost image insertion input")?;
            boundary.required = false;
            boundary.default = Some(LiteralValue::Scalar(ScalarValue::Integer(0)));
        }
        components.insert(
            "image_preprocess".into(),
            WorkflowComponent {
                implementation: ComponentImplementation::Adapter {
                    abi: "onnx-genai.image-preprocess".into(),
                    version: "2".into(),
                    artifact: None,
                },
                ports: ComponentPorts {
                    inputs: BTreeMap::from([(
                        "encoded".into(),
                        workflow.inputs["image.encoded"].contract.clone(),
                    )]),
                    outputs: BTreeMap::from([("pixel_values".into(), pixel_contract)]),
                    roles: BTreeMap::new(),
                },
                contract: None,
                application_overridable: false,
                effects: vec![],
                row_scope: None,
                cache_affects_state: BTreeSet::new(),
                batch_capacity: None,
                extensions: Default::default(),
            },
        );
        let mut vision_component = component(
            &vision.model.artifact.graph,
            "feature_encoding",
            &["pixel_values"],
        )?;
        vision_component
            .ports
            .outputs
            .get_mut("image_features")
            .context("vision graph lost image feature output")?
            .shape[0] = TensorDimension::Any;
        components.insert("vision".into(), vision_component);
        workflow
            .manifest
            .adapter_abis
            .insert("onnx-genai.image-preprocess".into(), "2".into());
        graphs.insert(
            "vision".into(),
            NativeComponentGraph {
                graph: vision.model.artifact.graph,
                weights: companion_files.clone(),
            },
        );
        setup_branches.push(WorkflowStep::Branch {
            predicate: "image.present".into(),
            cases: BTreeMap::from([
                (
                    "true".into(),
                    WorkflowStep::Sequence {
                        steps: vec![
                            invoke(
                                "image_preprocess",
                                &[("encoded", "image.encoded")],
                                &[("pixel_values", "image.pixels")],
                            ),
                            invoke(
                                "vision",
                                &[("pixel_values", "image.pixels")],
                                &[("image_features", "image.features.present")],
                            ),
                        ],
                    },
                ),
                (
                    "false".into(),
                    invoke(
                        "empty_features",
                        &[],
                        &[("features", "image.features.absent")],
                    ),
                ),
            ]),
            default: None,
            outputs: BTreeMap::from([(
                "image.features".into(),
                WorkflowBranchOutput {
                    cases: BTreeMap::from([
                        ("true".into(), "image.features.present".into()),
                        ("false".into(), "image.features.absent".into()),
                    ]),
                    default: None,
                },
            )]),
        });
    }

    if let (Some(audio), Some(mel_contract)) = (audio, mel_contract) {
        workflow.inputs.insert(
            "audio.encoded".into(),
            application(
                "audio.encoded",
                TensorContract {
                    dtype: "uint8".into(),
                    shape: vec![TensorDimension::Any],
                    optional: false,
                    batch_layout: BatchLayout::Shared,
                    padding: vec![],
                },
                true,
            ),
        );
        {
            let encoded = workflow
                .inputs
                .get_mut("audio.encoded")
                .context("paired workflow lost encoded audio input")?;
            encoded.required = false;
            encoded.present_as = Some("audio.present".into());
        }
        workflow.inputs.insert(
            "audio.insert_at".into(),
            application("audio.insert_at", scalar, false),
        );
        {
            let boundary = workflow
                .inputs
                .get_mut("audio.insert_at")
                .context("paired workflow lost audio insertion input")?;
            boundary.required = false;
            boundary.default = Some(LiteralValue::Scalar(ScalarValue::Integer(0)));
        }
        components.insert(
            "audio_preprocess".into(),
            WorkflowComponent {
                implementation: ComponentImplementation::Adapter {
                    abi: "onnx-genai.audio-preprocess".into(),
                    version: "2".into(),
                    artifact: None,
                },
                ports: ComponentPorts {
                    inputs: BTreeMap::from([(
                        "encoded".into(),
                        workflow.inputs["audio.encoded"].contract.clone(),
                    )]),
                    outputs: BTreeMap::from([("input_features".into(), mel_contract)]),
                    roles: BTreeMap::new(),
                },
                contract: None,
                application_overridable: false,
                effects: vec![],
                row_scope: None,
                cache_affects_state: BTreeSet::new(),
                batch_capacity: None,
                extensions: Default::default(),
            },
        );
        let mut audio_component = component(
            &audio.model.artifact.graph,
            "feature_encoding",
            &["input_features"],
        )?;
        audio_component
            .ports
            .outputs
            .get_mut("audio_features")
            .context("audio graph lost audio_features output")?
            .shape[0] = TensorDimension::Any;
        components.insert("audio".into(), audio_component);
        workflow
            .manifest
            .adapter_abis
            .insert("onnx-genai.audio-preprocess".into(), "2".into());
        graphs.insert(
            "audio".into(),
            NativeComponentGraph {
                graph: audio.model.artifact.graph,
                weights: companion_files,
            },
        );
        setup_branches.push(WorkflowStep::Branch {
            predicate: "audio.present".into(),
            cases: BTreeMap::from([
                (
                    "true".into(),
                    WorkflowStep::Sequence {
                        steps: vec![
                            invoke(
                                "audio_preprocess",
                                &[("encoded", "audio.encoded")],
                                &[("input_features", "audio.mel")],
                            ),
                            invoke(
                                "audio",
                                &[("input_features", "audio.mel")],
                                &[("audio_features", "audio.features.present")],
                            ),
                        ],
                    },
                ),
                (
                    "false".into(),
                    invoke(
                        "empty_features",
                        &[],
                        &[("features", "audio.features.absent")],
                    ),
                ),
            ]),
            default: None,
            outputs: BTreeMap::from([(
                "audio.features".into(),
                WorkflowBranchOutput {
                    cases: BTreeMap::from([
                        ("true".into(), "audio.features.present".into()),
                        ("false".into(), "audio.features.absent".into()),
                    ]),
                    default: None,
                },
            )]),
        });
    }

    let loop_step = workflow
        .steps
        .iter_mut()
        .find(|s| matches!(s, WorkflowStep::Loop { .. }))
        .context("canonical decoder has no generation loop")?;
    let WorkflowStep::Loop { setup, carried, .. } = loop_step else {
        unreachable!()
    };
    setup.extend(setup_branches);
    carried.push(WorkflowCarry {
        cell: pos_cell.into(),
        initial: None,
        next: next_pos_out.into(),
    });
    workflow.components = components.into();
    let context = decoder.max_sequence_length;
    finish_paired_workflow(
        imported,
        decoder.graph,
        metadata_document,
        workflow,
        &graph_info,
        graphs,
        preprocessing_map,
        config,
    )?;
    imported.image_geometry = image_geometry;
    if let Some(ac) = audio_contract_copy {
        imported.audio_geometry = Some(super::prepared_import::PreparedAudioGeometry {
            max_context: context,
            sample_rate: ac.sample_rate,
            hop_length: ac.hop_length.max(1),
            total_frame_stride: ac.total_frame_stride.max(1),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finish_paired_workflow(
    imported: &mut PreparedImport,
    decoder: nxrt_ir::Graph,
    metadata_document: serde_json::Value,
    workflow: WorkflowSpec,
    graph_info: &nxrt_ir::graph_io::ModelGraphInfo,
    graphs: BTreeMap<String, NativeComponentGraph>,
    preprocessing_map: serde_json::Map<String, serde_json::Value>,
    config: &EngineConfig,
) -> anyhow::Result<()> {
    let preprocessing_identity = serde_json::Value::Object(preprocessing_map.clone());
    let mut facts = metadata_document
        .as_object()
        .cloned()
        .context("paired source metadata document must be an object")?;
    facts.insert(
        "schema_version".into(),
        serde_json::Value::String(nxrt_metadata::SUPPORTED_SCHEMA_VERSION.to_string()),
    );
    facts.insert(
        "preprocessing".into(),
        serde_json::Value::Object(preprocessing_map),
    );
    facts.remove("graph_weights");
    facts.remove("pipeline");
    let tokens = imported
        .metadata
        .package
        .as_ref()
        .and_then(|p| p.tokenizer.as_ref())
        .and_then(|t| t.special_tokens.as_ref())
        .context("paired metadata lost actual tokenizer special-token facts")?
        .clone();
    let metadata =
        nxrt_mobius::metadata::workflow_metadata(workflow, graph_info, "decoder", facts, &tokens)?;
    metadata.check_json_size(config.gguf_import.metadata_bytes.get())?;
    let final_metadata_document = metadata.document().clone();
    imported.metadata = metadata.into_metadata();
    let directory = nxrt_model_io::PipelineModelDirectory {
        root: imported.directory.root.clone(),
        metadata_path: None,
        spec: imported
            .metadata
            .pipeline
            .clone()
            .context("paired product lost its validated canonical workflow")?,
        adapters: None,
        metadata: Some(imported.metadata.clone()),
        preprocessing: imported.metadata.preprocessing.clone(),
        model_paths: BTreeMap::new(),
        tokenizer_assets: nxrt_model_io::PipelineTokenizerAssets {
            shared: None,
            per_component: BTreeMap::new(),
        },
    };
    let source_bytes = imported
        .sources
        .iter()
        .chain(imported.companion_sources.iter())
        .try_fold(0u64, |total, source| {
            total
                .checked_add(source.source().length())
                .context("paired admitted source lengths overflow")
        })?;
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    crate::state_identity::part(&mut hash, b"nxrt.paired-gguf.v3");
    crate::state_identity::part(&mut hash, &imported.identity);
    super::prepared_import::hash_gguf_components(&mut hash, &graphs)?;
    crate::state_identity::canonical(&mut hash, &final_metadata_document)?;
    crate::state_identity::canonical(&mut hash, &preprocessing_identity)?;
    crate::state_identity::part(&mut hash, b"native-cpu/model-precision");
    imported.identity = hash.finalize().into();
    imported.graph = decoder;
    imported.paired_workflow = Some(Arc::new(PreparedWorkflow {
        directory,
        graphs,
        tokenizer: imported.tokenizer.clone(),
        mapping: Arc::clone(&imported.mapping),
        source_bytes,
    }));
    Ok(())
}

impl PreparedModel {
    /// Bind one encoded image between two actual model text chunks. Each chunk
    /// is tokenized independently at the media boundary; BOS/special processing
    /// runs only on the first chunk. No marker string or sentinel is gathered.
    pub fn image_request(
        &self,
        before: &str,
        after: &str,
        encoded: &[u8],
        options: crate::GenerateOptions,
    ) -> anyhow::Result<crate::PipelineGenerateRequest> {
        let image_contract = self.image_input_contract().context(
            "image_request requires a prepared decoder with an admitted mmproj companion; configure EngineConfig.mmproj at load time"
        )?;
        let tokenizer = self.tokenizer()?;
        let mut ids = tokenizer
            .encode(before)
            .context("tokenize text preceding the structured image span")?;
        let insert = ids.len();
        ids.extend(
            tokenizer
                .encode_with_options(
                    &image_contract.suffix_with_end_marker(after),
                    nxrt_model_io::TokenizationOptions {
                        add_special: false,
                        parse_special: true,
                    },
                )
                .context(
                    "tokenize text following the structured image span without adding BOS again",
                )?,
        );
        let mut request = crate::PipelineGenerateRequest::new(crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(ids),
            options,
        })
        .with_input(
            "image.insert_at",
            nxrt_model_io::Value::from_slice_i64(&[i64::try_from(insert)?], &[1])?,
        )
        .with_input(
            "image.encoded",
            nxrt_model_io::Value::from_raw_bytes(
                encoded.to_vec(),
                &[i64::try_from(encoded.len())?],
                nxrt_model_io::DataType::Uint8,
            )?,
        );
        self.admit_image_request(&mut request)?;
        Ok(request)
    }

    /// Bind one encoded audio clip (WAV/FLAC/MP3/etc.) between two text chunks
    /// for an audio or vision+audio GGUF `mmproj` companion.
    pub fn audio_request(
        &self,
        before: &str,
        after: &str,
        encoded: &[u8],
        options: crate::GenerateOptions,
    ) -> anyhow::Result<crate::PipelineGenerateRequest> {
        anyhow::ensure!(
            self.import()
                .and_then(|imported| imported.audio_geometry)
                .is_some(),
            "audio_request requires a prepared decoder with an admitted audio or vision+audio mmproj companion; configure EngineConfig.mmproj at load time"
        );
        let tokenizer = self.tokenizer()?;
        let mut ids = tokenizer
            .encode(before)
            .context("tokenize text preceding the structured audio span")?;
        let insert = ids.len();
        ids.extend(
            tokenizer
                .encode_with_options(
                    after,
                    nxrt_model_io::TokenizationOptions {
                        add_special: false,
                        parse_special: true,
                    },
                )
                .context(
                    "tokenize text following the structured audio span without adding BOS again",
                )?,
        );
        let mut request = crate::PipelineGenerateRequest::new(crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(ids),
            options,
        })
        .with_input(
            "audio.insert_at",
            nxrt_model_io::Value::from_slice_i64(&[i64::try_from(insert)?], &[1])?,
        )
        .with_input(
            "audio.encoded",
            nxrt_model_io::Value::from_raw_bytes(
                encoded.to_vec(),
                &[i64::try_from(encoded.len())?],
                nxrt_model_io::DataType::Uint8,
            )?,
        );
        self.admit_image_request(&mut request)?;
        Ok(request)
    }

    /// Bind both an encoded image and an encoded audio clip at structured text
    /// boundaries `[before_image] <IMAGE> [between] <AUDIO> [after_audio]` for a
    /// combined vision+audio GGUF `mmproj` companion.
    pub fn multimodal_request(
        &self,
        before_image: &str,
        between: &str,
        after_audio: &str,
        image: &[u8],
        audio: &[u8],
        options: crate::GenerateOptions,
    ) -> anyhow::Result<crate::PipelineGenerateRequest> {
        let imported = self.import().context(
            "multimodal_request requires a prepared bare GGUF decoder with an admitted vision+audio mmproj companion",
        )?;
        anyhow::ensure!(
            imported.image_geometry.is_some() && imported.audio_geometry.is_some(),
            "multimodal_request requires a combined vision+audio mmproj companion; use image_request or audio_request for single-modality companions"
        );
        let tokenizer = self.tokenizer()?;
        let mut ids = tokenizer
            .encode(before_image)
            .context("tokenize text preceding image span")?;
        let img_insert = ids.len();
        let image_contract = self
            .image_input_contract()
            .context("combined workflow lost its image contract")?;
        ids.extend(
            tokenizer
                .encode_with_options(
                    &image_contract.suffix_with_end_marker(between),
                    nxrt_model_io::TokenizationOptions {
                        add_special: false,
                        parse_special: true,
                    },
                )
                .context("tokenize text between image and audio spans")?,
        );
        let aud_insert = ids.len();
        ids.extend(
            tokenizer
                .encode_with_options(
                    after_audio,
                    nxrt_model_io::TokenizationOptions {
                        add_special: false,
                        parse_special: true,
                    },
                )
                .context("tokenize text following audio span")?,
        );
        let mut request = crate::PipelineGenerateRequest::new(crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(ids),
            options,
        })
        .with_input(
            "image.insert_at",
            nxrt_model_io::Value::from_slice_i64(&[i64::try_from(img_insert)?], &[1])?,
        )
        .with_input(
            "image.encoded",
            nxrt_model_io::Value::from_raw_bytes(
                image.to_vec(),
                &[i64::try_from(image.len())?],
                nxrt_model_io::DataType::Uint8,
            )?,
        )
        .with_input(
            "audio.insert_at",
            nxrt_model_io::Value::from_slice_i64(&[i64::try_from(aud_insert)?], &[1])?,
        )
        .with_input(
            "audio.encoded",
            nxrt_model_io::Value::from_raw_bytes(
                audio.to_vec(),
                &[i64::try_from(audio.len())?],
                nxrt_model_io::DataType::Uint8,
            )?,
        );
        self.admit_image_request(&mut request)?;
        Ok(request)
    }

    pub(super) fn admit_image_request(
        &self,
        request: &mut crate::PipelineGenerateRequest,
    ) -> anyhow::Result<()> {
        let Some(imported) = self.import() else {
            return Ok(());
        };
        let image_geom = imported.image_geometry;
        let audio_bound = imported.audio_geometry;
        if image_geom.is_none() && audio_bound.is_none() {
            return Ok(());
        }
        let bound = image_geom
            .map(|image| image.context_limit)
            .or_else(|| audio_bound.map(|g| g.max_context))
            .expect("media bound checked");
        anyhow::ensure!(
            request.session_id.is_none(),
            "paired media workflow currently consumes one complete structured media request; cached media conversation history has no declared span continuation yet, so send a stateless complete request"
        );
        let has_image = request.inputs.contains_key("image.encoded");
        let has_audio = request.inputs.contains_key("audio.encoded");
        let tokenizer = self.tokenizer()?;
        if let crate::GeneratePrompt::Text(text) = &request.request.prompt {
            anyhow::ensure!(
                !has_image && !has_audio,
                "paired media text needs a structured media boundary; use image_request/audio_request/multimodal_request rather than scanning a marker"
            );
            request.request.prompt = crate::GeneratePrompt::TokenIds(tokenizer.encode(text)?);
        }
        let crate::GeneratePrompt::TokenIds(ids) = &request.request.prompt else {
            anyhow::bail!(
                "paired workflow currently accepts one text row; use a structured media span or a single text request"
            )
        };
        anyhow::ensure!(
            ids.iter()
                .all(|&id| tokenizer.token_id_inventory().contains(id)),
            "paired media prompt contains IDs absent from its actual decoder tokenizer; never send a virtual media sentinel to the token-table Gather"
        );
        if has_image {
            anyhow::ensure!(
                image_geom.is_some(),
                "image.encoded supplied to a companion without a vision encoder"
            );
            let insertion = request.inputs.get("image.insert_at").context("paired image request needs its structured insertion boundary; use image_request instead of scanning a marker string")?;
            anyhow::ensure!(
                insertion.dtype() == nxrt_model_io::DataType::Int64 && insertion.shape() == [1],
                "image.insert_at must be an int64 [1] token boundary, got {:?} {:?}",
                insertion.dtype(),
                insertion.shape()
            );
            let insertion = usize::try_from(insertion.to_vec_i64()?[0])
                .context("image insertion boundary cannot be negative")?;
            anyhow::ensure!(
                insertion <= ids.len(),
                "image insertion boundary {insertion} exceeds the {} genuine prompt token IDs",
                ids.len()
            );
            let image = request
                .inputs
                .get("image.encoded")
                .context("paired image request lost encoded image bytes")?;
            anyhow::ensure!(
                image.dtype() == nxrt_model_io::DataType::Uint8
                    && matches!(image.shape(), [n] if *n > 0),
                "image.encoded must be one nonempty uint8 byte vector, got {:?} {:?}",
                image.dtype(),
                image.shape()
            );
        } else {
            anyhow::ensure!(
                !request.inputs.contains_key("image.insert_at"),
                "an image insertion boundary was supplied without encoded image bytes; send both structured span edges or a plain text request"
            );
        }
        let mut audio_tokens = 0usize;
        if has_audio {
            let audio_geom = audio_bound
                .context("audio.encoded supplied to a companion without an audio encoder")?;
            let insertion = request.inputs.get("audio.insert_at").context(
                "paired audio request needs its structured insertion boundary; use audio_request",
            )?;
            anyhow::ensure!(
                insertion.dtype() == nxrt_model_io::DataType::Int64 && insertion.shape() == [1],
                "audio.insert_at must be an int64 [1] token boundary, got {:?} {:?}",
                insertion.dtype(),
                insertion.shape()
            );
            let insertion = usize::try_from(insertion.to_vec_i64()?[0])
                .context("audio insertion boundary cannot be negative")?;
            anyhow::ensure!(
                insertion <= ids.len(),
                "audio insertion boundary {insertion} exceeds the {} genuine prompt token IDs",
                ids.len()
            );
            let audio = request
                .inputs
                .get("audio.encoded")
                .context("paired audio request lost encoded audio bytes")?;
            anyhow::ensure!(
                audio.dtype() == nxrt_model_io::DataType::Uint8
                    && matches!(audio.shape(), [n] if *n > 0),
                "audio.encoded must be one nonempty uint8 byte vector, got {:?} {:?}",
                audio.dtype(),
                audio.shape()
            );
            let decoded = nxrt_preprocess::audio::decode_audio(
                audio.as_raw_bytes()?,
                nxrt_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
            )
            .context("decode audio clip at admission to bound projected audio positions")?;
            let resampled_len = ((decoded.samples.len() as u128)
                .saturating_mul(u128::from(audio_geom.sample_rate))
                .div_ceil(u128::from(decoded.sample_rate.max(1))))
                as usize;
            let mel_frames = resampled_len / audio_geom.hop_length + 1;
            audio_tokens = mel_frames.div_ceil(audio_geom.total_frame_stride).max(1);
        } else {
            anyhow::ensure!(
                !request.inputs.contains_key("audio.insert_at"),
                "an audio insertion boundary was supplied without encoded audio bytes; send both structured span edges or a plain text request"
            );
        }
        let patches = self.image_feature_positions(request)?;
        let positions = ids
            .len()
            .checked_add(patches)
            .and_then(|n| n.checked_add(audio_tokens))
            .context("expanded media prompt position count overflow")?;
        let maximum = request
            .request
            .options
            .effective_context_limit(Some(bound), None)
            .context("prepared media decoder has no authoritative context bound")?;
        if positions >= maximum {
            return Err(anyhow::Error::new(crate::ContextLimitError::ExceededPrompt {
                maximum,
                prompt_tokens: positions,
            }).context(format!(
                "structured media prompt expands {} text positions + {patches} image features + {audio_tokens} audio features to {positions} decoder positions",
                ids.len()
            )));
        }
        request.request.options.max_context = Some(maximum);
        Ok(())
    }

    pub(super) fn image_feature_positions(
        &self,
        request: &crate::PipelineGenerateRequest,
    ) -> anyhow::Result<usize> {
        let Some(contract) = self.image_input_contract() else {
            return Ok(0);
        };
        match request.inputs.get(contract.encoded_input) {
            Some(encoded) => contract.feature_positions_for(encoded.as_raw_bytes()?),
            None => Ok(0),
        }
    }
}
impl Engine {
    /// Construct a tensor-bearing image request for this prepared paired model.
    pub fn image_request(
        &self,
        before: &str,
        after: &str,
        encoded: &[u8],
        options: crate::GenerateOptions,
    ) -> anyhow::Result<crate::PipelineGenerateRequest> {
        self._prepared_model
            .as_ref()
            .context(
                "image_request requires a prepared GGUF decoder with an explicit mmproj companion",
            )?
            .image_request(before, after, encoded, options)
    }

    /// Construct a tensor-bearing audio request for this prepared audio or vision+audio paired model.
    pub fn audio_request(
        &self,
        before: &str,
        after: &str,
        encoded: &[u8],
        options: crate::GenerateOptions,
    ) -> anyhow::Result<crate::PipelineGenerateRequest> {
        self._prepared_model
            .as_ref()
            .context(
                "audio_request requires a prepared GGUF decoder with an explicit audio mmproj companion",
            )?
            .audio_request(before, after, encoded, options)
    }

    /// Construct a combined image+audio request for a vision+audio GGUF paired model.
    pub fn multimodal_request(
        &self,
        before_image: &str,
        between: &str,
        after_audio: &str,
        image: &[u8],
        audio: &[u8],
        options: crate::GenerateOptions,
    ) -> anyhow::Result<crate::PipelineGenerateRequest> {
        self._prepared_model
            .as_ref()
            .context(
                "multimodal_request requires a prepared GGUF decoder with a vision+audio mmproj companion",
            )?
            .multimodal_request(before_image, between, after_audio, image, audio, options)
    }
}

#[cfg(test)]
mod task_contract_tests {
    use super::*;

    #[test]
    fn batch_layout_follows_task_roles_instead_of_dimension_value() -> anyhow::Result<()> {
        use nxrt_ir::{DataType, Dim, Graph};
        let mut graph = Graph::new();
        let batch = graph.intern_symbol("batch");
        let tokens = graph.intern_symbol("tokens");
        let ids = graph.create_named_value(
            "token_ids",
            DataType::Int64,
            vec![Dim::Symbolic(batch), Dim::Symbolic(tokens)],
        );
        let features = graph.create_named_value(
            "features",
            DataType::Float32,
            vec![Dim::Static(1), Dim::Static(4)],
        );
        graph.add_input(ids);
        graph.add_input(features);
        graph.add_output(features);
        graph
            .validate()
            .map_err(|error| anyhow::anyhow!("task-role fixture graph is invalid: {error:?}"))?;
        let declaration = component(&graph, "task contract test", &["token_ids"])?;
        assert_eq!(
            declaration.ports.inputs["token_ids"].batch_layout,
            BatchLayout::RequestAligned { axis: 0 },
            "symbolic batch remains request-aligned by its actual task role"
        );
        assert_eq!(
            declaration.ports.inputs["features"].batch_layout,
            BatchLayout::Shared
        );
        assert_eq!(
            declaration.ports.outputs["features"].batch_layout,
            BatchLayout::Shared,
            "one feature row is a sequence extent, not evidence of a batch axis"
        );
        assert!(
            component(&graph, "task contract test", &["missing"])
                .unwrap_err()
                .to_string()
                .contains("missing")
        );
        Ok(())
    }
}
