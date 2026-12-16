//! Assemble an executable realtime workflow from the admitted audio source roles.
use super::prepared_import::{HF_CONFIG, PreparedImport, hash_compiler_source};
use crate::pipeline::{NativeComponentGraph, PreparedWorkflow};
use anyhow::{Context, ensure};
use onnx_genai_metadata::{
    ProfileRequirement, RealtimeInputs, RealtimeMode, RealtimeSelections, RealtimeSpec, TaskProfile,
};
use onnx_genai_mobius::{
    builder::{Limits, Parameter},
    gguf::{self, CompanionModelConfig, omni},
    models::embedding::{EmbeddingAssembler, EmbeddingTask, SequenceAssembly},
};
use onnx_runtime_loader::AdmittedGgufGroup;
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

const PROCESSOR: &str = "processor";
const CODEC: &str = "audio_codec";
const CODEC_MATH: &str = "audio_codec_math";
const AUXILIARY: [&str; 3] = [PROCESSOR, CODEC, CODEC_MATH];

pub(super) fn validate_config_roles(
    selections: &BTreeMap<String, PathBuf>,
    realtime_audio: bool,
) -> anyhow::Result<()> {
    for (role, path) in selections {
        ensure!(
            role == HF_CONFIG || (realtime_audio && AUXILIARY.contains(&role.as_str())),
            "GGUF source configuration role {role:?} at {} is not consumed by the selected frontend; remove its --gguf-source-config option{}",
            path.display(),
            if realtime_audio {
                " or use one of processor, audio_codec, audio_codec_math"
            } else {
                " or select the realtime audio mmproj frontend"
            }
        );
    }
    if realtime_audio {
        if !selections.contains_key(HF_CONFIG) {
            anyhow::bail!(
                "realtime audio mmproj requires --hf-config FILE pointing to the original model config.json; no configuration is inferred or downloaded"
            );
        }
        for role in AUXILIARY {
            ensure!(
                selections.contains_key(role),
                "realtime audio mmproj requires an explicit --gguf-source-config {role}=FILE{}; no configuration is inferred or downloaded",
                if role == CODEC_MATH {
                    " supplying the codec recipe's rope_base and epsilon JSON fields"
                } else {
                    ""
                }
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn realtime_source_requires_matching_explicit_config_roles_without_fallback() {
        let mut selected = BTreeMap::from([(HF_CONFIG.into(), PathBuf::from("config.json"))]);
        let error = validate_config_roles(&selected, true)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("--gguf-source-config processor=FILE"),
            "{error}"
        );
        selected.insert(PROCESSOR.into(), "processor_config.json".into());
        let error = validate_config_roles(&selected, false)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("processor_config.json") && error.contains("not consumed"),
            "{error}"
        );
        selected.insert(CODEC.into(), "audio_tokenizer/config.json".into());
        let error = validate_config_roles(&selected, true)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("--gguf-source-config audio_codec_math=FILE"),
            "{error}"
        );
        selected.insert(CODEC_MATH.into(), "codec-math.json".into());
        validate_config_roles(&selected, true).unwrap();
        selected.insert("typo".into(), "never-read.json".into());
        assert!(
            validate_config_roles(&selected, true)
                .unwrap_err()
                .to_string()
                .contains("never-read.json")
        );
    }

    #[test]
    fn realtime_source_incremental_prompt_keeps_the_trained_turn_edges() {
        let prompt =
            onnx_genai_model_io::ChatTemplate::from_source(PROMPT.replace("__BOS__", r#""<s>""#));
        let render = |operation: &str, modalities: serde_json::Value| {
            prompt.render_with_kwargs(
                &[],
                None,
                false,
                None,
                &BTreeMap::from([
                    ("operation".into(), serde_json::json!(operation)),
                    ("instructions".into(), serde_json::json!("Explain.")),
                    ("text".into(), serde_json::json!("Question?")),
                    (
                        "session".into(),
                        serde_json::json!({"output_modalities": modalities}),
                    ),
                ]),
            )
        };
        assert_eq!(
            render("session_start", serde_json::json!(["audio"])).unwrap(),
            "<s><|im_start|>system\nExplain.<|im_end|>\n"
        );
        assert_eq!(
            render("user_text", serde_json::json!(["audio"])).unwrap(),
            "<|im_start|>user\nQuestion?<|im_end|>\n"
        );
        for (modalities, marker) in [
            (serde_json::Value::Null, ""),
            (serde_json::json!(["text"]), ""),
            (serde_json::json!(["audio"]), "<|audio_start|>"),
            (serde_json::json!(["text", "audio"]), "<|mixed_start|>"),
            (serde_json::json!(["audio", "text"]), "<|mixed_start|>"),
        ] {
            assert_eq!(
                render("response_start", modalities).unwrap(),
                format!("<|im_start|>assistant\n<think></think>{marker}"),
            );
        }
        let error = render("tool_result", serde_json::Value::Null).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("does not accept external tool results"),
            "{error}"
        );
    }
}

// Incremental fragments of the source GGUF chat template: the workflow owns
// the audio span boundary and inserts projected rows instead of marker IDs.
const AUDIO_OPEN: &str = "<|im_start|>user\n<|vision_start|>";
const AUDIO_CLOSE: &str = "<|vision_end|><|im_end|>\n";
const PROMPT: &str = r#"{%- if operation == "session_start" -%}
    {{- __BOS__ -}}
    {%- if instructions -%}
        {{- "<|im_start|>system\n" + instructions + "<|im_end|>\n" -}}
    {%- endif -%}
{%- elif operation == "user_text" -%}
    {{- "<|im_start|>user\n" + text + "<|im_end|>\n" -}}
{%- elif operation == "tool_result" -%}
    {{- raise_exception("This realtime profile does not accept external tool results; select a profile with a tool protocol.") -}}
{%- elif operation == "response_start" -%}
    {{- "<|im_start|>assistant\n<think></think>" -}}
    {%- set modalities = session.output_modalities -%}
    {%- if modalities and "audio" in modalities -%}
        {{- "<|mixed_start|>" if "text" in modalities else "<|audio_start|>" -}}
    {%- endif -%}
{%- endif -%}"#;

fn profile(
    bos: &str,
    mel: omni::PcmMel,
    output_rate: u32,
    max_sequence_length: usize,
) -> anyhow::Result<TaskProfile> {
    Ok(TaskProfile {
        kind: "realtime".into(),
        version: "1".into(),
        requirement: ProfileRequirement::Required,
        outputs: [
            "tokens",
            "audio",
            "done",
            "needs_input",
            "prompt_tokens",
            "output_tokens",
            "output_limit_reached",
        ]
        .into_iter()
        .map(|name| (name.into(), name.into()))
        .collect(),
        pooling: None,
        decoding: None,
        reranking: None,
        decision: None,
        realtime: Some(RealtimeSpec {
            text_framing: None,
            default_mode: RealtimeMode::Realtime,
            prompt_template: PROMPT.replace("__BOS__", &serde_json::to_string(bos)?),
            voices: RealtimeSelections::Unsupported,
            languages: RealtimeSelections::Unsupported,
            modes: vec![RealtimeMode::Realtime],
            input_sample_rate_hz: mel.sample_rate,
            input_frame_samples: turn_audio_chunk_samples(&mel, max_sequence_length)?,
            output_sample_rate_hz: Some(output_rate),
            inputs: RealtimeInputs {
                operation: "request.operation".into(),
                audio: "request.audio".into(),
                tokens: "request.tokens".into(),
                output_token_budget: "request.output_token_budget".into(),
                token_mask: Some("request.token_mask".into()),
            },
        }),
        generation_affecting: true,
        config: Default::default(),
    })
}

pub(super) fn turn_audio_chunk_samples(
    mel: &omni::PcmMel,
    max_sequence_length: usize,
) -> anyhow::Result<usize> {
    let frame_stride = mel
        .hop_length
        .checked_mul(mel.encoder_stride)
        .context("processor mel hop length × encoder stride overflows PCM frame extent")?;
    anyhow::ensure!(
        frame_stride > 0,
        "processor mel hop length × encoder stride must be positive"
    );
    let target_four_sec = usize::try_from(mel.sample_rate)
        .context("processor mel sample rate exceeds host address space")?
        .saturating_mul(4);
    let max_tokens = (max_sequence_length / 4).clamp(1, 64);
    let max_by_context = frame_stride.saturating_mul(max_tokens);
    let target = target_four_sec.min(max_by_context).max(frame_stride);
    let frames = (target / frame_stride).max(1);
    Ok(frames * frame_stride)
}

pub(super) fn graph_component(
    graph: &onnx_runtime_ir::Graph,
) -> anyhow::Result<onnx_genai_metadata::WorkflowComponent> {
    super::prepared_image::graph_component(graph, None, &[])
}

fn projection_region(
    graph: &onnx_runtime_ir::Graph,
    outputs: &[onnx_runtime_ir::ValueId],
    stop: Option<onnx_runtime_ir::ValueId>,
) -> anyhow::Result<onnx_runtime_ir::Graph> {
    use std::collections::BTreeSet;
    let captures = graph.captured_inputs_by_node();
    let mut pending = outputs.to_vec();
    let mut nodes = BTreeSet::new();
    let mut boundary = BTreeSet::new();
    while let Some(value) = pending.pop() {
        let producer = graph.value(value).producer();
        if Some(value) == stop || producer.is_none() {
            boundary.insert(value);
        } else if let Some(node) = producer.filter(|node| nodes.insert(*node)) {
            pending.extend(graph.node(node).input_values());
            pending.extend(captures.get(&node).into_iter().flatten().copied());
        }
    }
    let mut region = graph.isolate_region(
        &nodes.into_iter().collect::<Vec<_>>(),
        &boundary.into_iter().collect::<Vec<_>>(),
        outputs,
    )?;
    region.set_inputs(
        region
            .inputs()
            .iter()
            .copied()
            .filter(|value| {
                !region.initializers().contains_key(value)
                    && !region.sparse_initializers().contains_key(value)
            })
            .collect(),
    );
    region.validate().map_err(onnx_runtime_ir::IrError::GraphInvalid)
        .context("source projection region is invalid; preserve its complete input and initializer boundary")?;
    Ok(region)
}

pub(super) fn attach(
    imported: &mut PreparedImport,
    mut decoder: gguf::BuiltModel,
    metadata_document: serde_json::Value,
    group: &AdmittedGgufGroup<'_>,
    configs: &BTreeMap<String, CompanionModelConfig>,
    options: gguf::BuildOptions,
    metadata_bytes: usize,
) -> anyhow::Result<()> {
    let config = |role| {
        configs
            .get(role)
            .with_context(|| format!("missing admitted GGUF realtime configuration role {role:?}"))
    };
    let semantics = omni::resolve(
        config(HF_CONFIG)?,
        config(PROCESSOR)?,
        config(CODEC)?,
        &group.index().index,
        Some(omni::CodecMath::from_config(config(CODEC_MATH)?)?),
    )
    .context("resolve admitted realtime audio encoder, depthformer, codec and PCM semantics")?;
    let bos = imported
        .tokenizer
        .inner()
        .id_to_token(u32::try_from(semantics.tokens.bos)?)
        .context("original Omni BOS ID is absent from the admitted decoder tokenizer")?;
    let token_ids = |prompt: &str| -> anyhow::Result<Vec<i64>> {
        let ids = imported
            .tokenizer
            .encode_with_options(
                prompt,
                onnx_genai_model_io::TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )
            .with_context(|| {
                format!("tokenize recorded realtime audio span edge {prompt:?} without BOS")
            })?;
        ensure!(
            !ids.is_empty(),
            "realtime audio span edge {prompt:?} has no admitted tokenizer IDs"
        );
        Ok(ids.into_iter().map(i64::from).collect())
    };
    for (piece, id) in [
        ("<|audio|>", semantics.tokens.audio_input),
        ("<|audio_out|>", semantics.tokens.audio_output),
        ("<|audio_start|>", semantics.tokens.audio_start),
        ("<|mixed_start|>", semantics.tokens.mixed_start),
        ("<|text_end|>", semantics.tokens.text_end),
        ("<|im_end|>", semantics.tokens.text_eos),
    ] {
        ensure!(
            token_ids(piece)? == [id],
            "GGUF tokenizer and original realtime configuration disagree for {piece:?}: expected special token ID {id}; select original matching decoder and JSON sources"
        );
    }
    for piece in [
        bos.as_str(),
        "<|im_start|>",
        "<|vision_start|>",
        "<|vision_end|>",
    ] {
        let id = imported.tokenizer.inner().token_to_id(piece)
            .with_context(|| format!("trained realtime turn boundary {piece:?} is absent from the GGUF tokenizer; select the original matching decoder"))?;
        ensure!(
            token_ids(piece)? == [i64::from(id)],
            "trained realtime turn boundary {piece:?} is not emitted as its original tokenizer ID {id}; select the original matching decoder"
        );
    }
    let audio_open = token_ids(AUDIO_OPEN)?;
    let audio_close = token_ids(AUDIO_CLOSE)?;
    let limits = Limits {
        max_nodes: options.max_nodes,
        max_inline_bytes: options.max_inline_bytes,
    };
    let audio_options = gguf::causal_audio::BuildOptions {
        max_layers: options.max_layers,
        max_tensors: options.max_tensors,
        limits,
    };
    let encoder =
        gguf::causal_audio::build_encoder(group, semantics.encoder.clone(), audio_options)
            .context("build the Native realtime audio encoder from admitted mmproj tensors")?;
    let codec = gguf::audio_codec::build_codec(group, semantics.codec, audio_options)
        .context("build the Native realtime audio codec from admitted mmproj tensors")?;
    let depth = gguf::depthformer::build_depthformer(group, semantics.depthformer, audio_options)
        .context(
        "build the Native realtime depthformer and feedback from admitted mmproj tensors",
    )?;
    let hidden = decoder.input_embedding.logical_shape[1];
    ensure!(
        encoder.projected_width == hidden
            && depth.backbone_width == hidden
            && decoder.output_vocab == semantics.tokens.text_vocabulary,
        "realtime mmproj/config and decoder disagree: encoder width {}, depthformer width {}, decoder width {hidden}; config text vocabulary {}, decoder logits vocabulary {}; select matching original sources",
        encoder.projected_width,
        depth.backbone_width,
        semantics.tokens.text_vocabulary,
        decoder.output_vocab,
    );
    let module = EmbeddingAssembler::new(
        Parameter::new(decoder.input_embedding.clone()),
        SequenceAssembly::Tokens,
    )?;
    let embedding = EmbeddingTask
        .build(&module, limits)
        .context("build token-only Native embedding graph from the original decoder table")?;
    let output = |name| {
        decoder.graph.outputs().iter().copied().find(|value| {
        decoder.graph.value(*value).name.as_deref() == Some(name)
    }).with_context(|| format!("source decoder has no {name} output; retain the explicit hidden-state and vocabulary projection boundary"))
    };
    let logits = output("logits")?;
    let hidden = output("last_hidden_state")?;
    let text_head = projection_region(&decoder.graph, &[logits], Some(hidden))?;
    let recurrent_outputs = decoder
        .graph
        .outputs()
        .iter()
        .copied()
        .filter(|value| *value != logits)
        .collect::<Vec<_>>();
    decoder.graph = projection_region(&decoder.graph, &recurrent_outputs, None)?;
    decoder.decoder.logits_output = None;
    let workflow = super::prepared_audio_workflow::build(
        &decoder,
        &encoder,
        &codec,
        &depth,
        &embedding.graph,
        &text_head,
        &semantics,
        super::prepared_audio_workflow::TurnBoundaries {
            audio_open: &audio_open,
            audio_close: &audio_close,
            assistant_close: &token_ids("<|im_end|>\n")?,
            assistant_line: &token_ids("\n")?,
        },
    )
    .context("assemble the realtime session workflow over the Native audio and decoder graphs")?;
    let mut facts = metadata_document
        .as_object()
        .cloned()
        .context("staged realtime source metadata must be an object")?;
    facts.insert(
        "profiles".into(),
        serde_json::json!({
            "realtime": profile(&bos, semantics.mel, semantics.synthesis.sample_rate, decoder.max_sequence_length)?,
        }),
    );
    let tokens = imported
        .metadata
        .package
        .as_ref()
        .and_then(|p| p.tokenizer.as_ref())
        .and_then(|t| t.special_tokens.as_ref())
        .context("realtime metadata lost actual tokenizer special-token facts")?;
    let metadata = onnx_genai_mobius::metadata::workflow_metadata(
        workflow,
        &decoder.graph_info()?,
        "decoder",
        facts,
        tokens,
    )
    .context("seal the Native realtime workflow and its actual decoder graph ports")?;
    metadata.check_json_size(metadata_bytes)?;
    let document = metadata.document().clone();
    imported.metadata = metadata.into_metadata();
    onnx_genai_metadata::realtime::realtime_contract(&imported.metadata)
        .map_err(anyhow::Error::msg)?
        .context("sealed realtime product lost its required realtime profile")?;
    let directory = onnx_genai_model_io::PipelineModelDirectory {
        root: imported.directory.root.clone(),
        metadata_path: None,
        spec: imported
            .metadata
            .pipeline
            .clone()
            .context("realtime product lost its validated canonical workflow")?,
        adapters: None,
        metadata: Some(imported.metadata.clone()),
        preprocessing: imported.metadata.preprocessing.clone(),
        model_paths: BTreeMap::new(),
        tokenizer_assets: onnx_genai_model_io::PipelineTokenizerAssets {
            shared: None,
            per_component: BTreeMap::new(),
        },
    };
    let source_bytes = imported
        .sources
        .iter()
        .chain(&imported.companion_sources)
        .try_fold(0u64, |total, source| {
            total
                .checked_add(source.source().length())
                .context("realtime admitted GGUF source lengths overflow")
        })?;
    let companion = group.keyed_files();
    let graphs = [
        (
            "decoder",
            decoder.graph.clone(),
            imported.keyed_files.clone(),
        ),
        ("embedding", embedding.graph, imported.keyed_files.clone()),
        ("text_head", text_head, imported.keyed_files.clone()),
        ("encoder", encoder.artifact.graph, companion.clone()),
        ("codec", codec.artifact.graph, companion.clone()),
        ("depthformer", depth.pass.graph, companion.clone()),
        ("feedback", depth.feedback.graph, companion),
    ]
    .into_iter()
    .map(|(name, graph, weights)| (name.into(), NativeComponentGraph { graph, weights }))
    .collect();
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    crate::state_identity::part(&mut hash, b"nxrt.paired-gguf.realtime.v1");
    crate::state_identity::part(&mut hash, &imported.identity);
    for source in &imported.companion_sources {
        crate::state_identity::part(&mut hash, &source.digest());
    }
    for (label, bytes) in [
        (
            "gguf/omni.rs",
            include_bytes!("../../../onnx-genai-mobius/src/gguf/omni.rs").as_slice(),
        ),
        (
            "gguf/causal_audio.rs",
            include_bytes!("../../../onnx-genai-mobius/src/gguf/causal_audio.rs"),
        ),
        (
            "gguf/audio_codec.rs",
            include_bytes!("../../../onnx-genai-mobius/src/gguf/audio_codec.rs"),
        ),
        (
            "gguf/depthformer.rs",
            include_bytes!("../../../onnx-genai-mobius/src/gguf/depthformer.rs"),
        ),
        (
            "models/causal_audio.rs",
            include_bytes!("../../../onnx-genai-mobius/src/models/causal_audio.rs"),
        ),
        (
            "models/causal_stack.rs",
            include_bytes!("../../../onnx-genai-mobius/src/models/causal_stack.rs"),
        ),
        (
            "models/audio_codec.rs",
            include_bytes!("../../../onnx-genai-mobius/src/models/audio_codec.rs"),
        ),
        (
            "models/depthformer.rs",
            include_bytes!("../../../onnx-genai-mobius/src/models/depthformer.rs"),
        ),
        (
            "models/embedding.rs",
            include_bytes!("../../../onnx-genai-mobius/src/models/embedding.rs"),
        ),
        (
            "engine/prepared_audio.rs",
            include_bytes!("prepared_audio.rs"),
        ),
        (
            "engine/prepared_audio_workflow.rs",
            include_bytes!("prepared_audio_workflow.rs"),
        ),
        (
            "engine/prepared_image.rs",
            include_bytes!("prepared_image.rs"),
        ),
        (
            "engine/prepared_import.rs",
            include_bytes!("prepared_import.rs"),
        ),
        (
            "pipeline/streaming_audio.rs",
            include_bytes!("../pipeline/streaming_audio.rs"),
        ),
        (
            "preprocess/audio/streaming.rs",
            include_bytes!("../../../onnx-genai-preprocess/src/audio/streaming.rs"),
        ),
    ] {
        hash_compiler_source(&mut hash, label, bytes);
    }
    crate::state_identity::canonical(&mut hash, &document)?;
    imported.identity = hash.finalize().into();
    imported.graph = decoder.graph;
    imported.paired_workflow = Some(Arc::new(PreparedWorkflow {
        directory,
        graphs,
        tokenizer: imported.tokenizer.clone(),
        mapping: Arc::clone(&imported.mapping),
        source_bytes,
    }));
    Ok(())
}
#[test]
fn vocabulary_projection_is_lazy_without_dropping_recurrent_outputs_or_weight_owners() {
    use onnx_runtime_ir::{DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([1, 2]));
    graph.add_input(input);
    let hidden =
        graph.create_named_value("last_hidden_state", DataType::Float32, static_shape([1, 2]));
    let trunk = graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(input)],
        vec![hidden],
    ));
    let cache = graph.create_named_value("present", DataType::Float32, static_shape([1, 2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(hidden)],
        vec![cache],
    ));
    let weight = graph.create_named_value("weight", DataType::Float32, static_shape([2, 3]));
    let owner = Arc::new(TensorData::from_raw(
        DataType::Float32,
        vec![2, 3],
        vec![0; 24],
    ));
    graph.set_initializer(weight, WeightRef::Inline(Arc::clone(&owner)));
    let logits = graph.create_named_value("logits", DataType::Float32, static_shape([1, 3]));
    let head = graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(hidden), Some(weight)],
        vec![logits],
    ));
    graph.set_outputs(vec![logits, hidden, cache]);
    let recurrent = projection_region(&graph, &[hidden, cache], None).unwrap();
    let projection = projection_region(&graph, &[logits], Some(hidden)).unwrap();
    assert!(recurrent.try_node(head).is_none());
    assert_eq!(recurrent.outputs(), [hidden, cache]);
    assert!(recurrent.initializers().is_empty());
    assert!(projection.try_node(trunk).is_none());
    assert_eq!(projection.inputs(), [hidden]);
    let WeightRef::Inline(retained) = &projection.initializers()[&weight] else {
        panic!("projection lost its immutable original weight")
    };
    assert!(Arc::ptr_eq(&owner, retained));
    assert_eq!(graph.outputs(), [logits, hidden, cache]);
}
