//! In-memory paired graph product. Component keys bind actual admitted sources.
use super::prepared_import::PreparedImport;
use super::*;
use crate::pipeline::{NativeComponentGraph, PreparedWorkflow};
use onnx_genai_metadata::*;
use onnx_genai_mobius::models::embedding;
use onnx_runtime_ir::graph_io::GraphTensorInfo;
use onnx_genai_ort::OrtValueExt as _;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

fn contract(port: &GraphTensorInfo, request: bool) -> anyhow::Result<TensorContract> {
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

fn component(
    graph: &onnx_runtime_ir::Graph,
    purpose: &str,
    request_aligned_ports: &[&str],
) -> anyhow::Result<WorkflowComponent> {
    let info = onnx_genai_mobius::io::model_graph_info(graph)?;
    for name in request_aligned_ports {
        anyhow::ensure!(
            info.inputs
                .iter()
                .chain(&info.outputs)
                .any(|port| port.name == *name),
            "prepared task {purpose:?} declares request-aligned port {name:?} absent from its actual graph; update its task interface contract"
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
        contract: Some(ComponentContract {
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
    })
}
fn invoke(component: &str, inputs: &[(&str, &str)], outputs: &[(&str, &str)]) -> WorkflowStep {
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
    }
}
fn application(name: &str, contract: TensorContract, media: bool) -> WorkflowInput {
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
    }
}
pub(super) fn attach(
    imported: &mut PreparedImport,
    decoder: onnx_genai_mobius::gguf::BuiltModel,
    metadata_document: serde_json::Value,
    selection: &crate::GgufSourceSelection,
    config: &EngineConfig,
    control: &crate::ModelLoadControl,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        matches!(config.speculative_mode, crate::SpeculativeMode::None)
            && config.draft_model.is_none(),
        "paired image workflow has no authored speculative propose/verify branch; remove the draft/speculative override or use a package declaring that combined workflow"
    );
    anyhow::ensure!(
        matches!(config.kv_connector.backend, crate::KvConnectorBackend::Null),
        "paired image workflow has no declared external KV transfer participant; select the null connector instead of silently bypassing it"
    );
    let requested_selection = selection.absolute()?;
    let sources = super::gguf_sources::admit(
        selection,
        &imported.mapping,
        &config.gguf_import,
        control,
        "mmproj.gguf",
    )?;
    let group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        &sources,
        config.gguf_import.max_shards.get(),
        config.gguf_import.header_bytes.get(),
        || {
            control
                .check(crate::ModelLoadPhase::BuildGraph)
                .map_err(|e| Box::new(e) as onnx_runtime_loader::SourceCheckError)
        },
    )?;
    super::gguf_sources::validate_source_order(selection, &group)?;
    let index = &group.index().index;
    let companion_files = group.keyed_files();
    let bounds = || onnx_genai_mobius::gguf::clip::BuildOptions {
        max_layers: config.onnx_load_limits.expanded_nodes.get(),
        max_tensors: config.gguf_import.max_fact_values.get(),
        max_nodes: config.onnx_load_limits.expanded_nodes.get(),
        max_inline_bytes: config.gguf_import.graph_bytes.get(),
    };
    let vision = onnx_genai_mobius::gguf::clip::build(index, bounds())?;
    anyhow::ensure!(
        decoder.decoder.sequence_source == Some(SequenceInputKind::InputsEmbeds),
        "paired preparation requires the already built InputsEmbeds task; do not replace it with a token graph or rebuild the model"
    );
    anyhow::ensure!(
        decoder.input_embedding.logical_shape[1] == vision.model.projected_width,
        "mmproj projected width {} does not match decoder embedding width {}; use the companion trained for this decoder instead of reshaping its output",
        vision.model.projected_width,
        decoder.input_embedding.logical_shape[1]
    );
    let embedding_module = embedding::EmbeddingAssembler::new(
        onnx_genai_mobius::builder::Parameter::new(decoder.input_embedding.clone()),
        embedding::SequenceAssembly::InsertFeatures {
            rows: vision.model.patch_rows,
        },
    )?;
    let embedding = embedding::EmbeddingTask.build(
        &embedding_module,
        onnx_genai_mobius::builder::Limits {
            max_nodes: config.onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: config.gguf_import.graph_bytes.get(),
        },
    )?;

    control.check(crate::ModelLoadPhase::BuildGraph)?;
    for source in sources.iter().chain(imported.sources.iter()) {
        source.verify_unchanged()?;
    }
    let empty_module = embedding::EmptyFeatures::new(decoder.input_embedding.logical_shape[1])?;
    let empty_features = embedding::EmptyFeaturesTask.build(
        &empty_module,
        onnx_genai_mobius::builder::Limits {
            max_nodes: config.onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: config.gguf_import.graph_bytes.get(),
        },
    )?;
    let size = vision.image.image_size;
    let size_i64 =
        i64::try_from(size).context("mmproj image edge exceeds INT64 tensor contracts")?;
    let pixel_contract = TensorContract {
        dtype: "float32".into(),
        shape: vec![
            TensorDimension::Fixed(1),
            TensorDimension::Fixed(3),
            TensorDimension::Fixed(size_i64),
            TensorDimension::Fixed(size_i64),
        ],
        optional: false,
        batch_layout: BatchLayout::RequestAligned { axis: 0 },
        padding: vec![],
    };
    let mut decode = VisionTransform::new("decode_rgb");
    decode.outputs = Some(vec!["decoded".into()]);
    let mut resize = VisionTransform::new("resize");
    resize.outputs = Some(vec!["resized".into()]);
    resize.size = Some(VisionSizeSpec::Square(
        u32::try_from(size).context("vision image edge exceeds uint32")?,
    ));
    resize.mode = Some(vision.image.fit.wire().into());
    resize.interpolation = Some(vision.image.interpolation.wire().into());
    resize.resize_pad_rgb = Some(vision.image.pad_rgb);
    let mut rescale = VisionTransform::new("rescale");
    rescale.outputs = Some(vec!["scaled".into()]);
    rescale.scale = Some(1.0 / 255.0);
    let mut normalize = VisionTransform::new("normalize");
    normalize.outputs = Some(vec!["pixels".into()]);
    normalize.mean = Some(vision.image.mean.to_vec());
    normalize.std = Some(vision.image.std.to_vec());
    let preprocessing = VisionPreprocessingProgram {
        transforms: vec![decode, resize, rescale, normalize],
        outputs: vec![VisionOutputBinding {
            source: "pixels".into(),
            name: "pixel_values".into(),
            content: "pixels".into(),
            dtype: "float32".into(),
            contract: Some(pixel_contract.clone()),
            pad_value: None,
            optional: None,
        }],
    };
    let preprocessing_identity = serde_json::to_value(&preprocessing)
        .context("bind exact typed vision preprocessing parameters into paired model identity")?;
    let graph_info = decoder.graph_info()?;
    let graph_contracts = graph_info
        .inputs
        .iter()
        .chain(&graph_info.outputs)
        .map(|port| Ok((port.name.clone(), contract(port, true)?)))
        .collect::<anyhow::Result<BTreeMap<_, _>>>()?;
    let producer = onnx_genai_metadata::decoder_workflow::EmbeddingProducer {
        name: "embedding".into(),
        component: component(
            &embedding.graph,
            "input_preparation",
            &["token_ids", "inputs_embeds", "position_ids"],
        )?,
        token_input: "token_ids".into(),
        iteration_input: Some("iteration".into()),
        embeddings_output: "inputs_embeds".into(),
        inputs: BTreeMap::from([
            ("position_offset".into(), "image.position".into()),
            ("insert_at".into(), "image.insert_at".into()),
            ("features".into(), "image.features".into()),
        ]),
        outputs: BTreeMap::from([
            ("inputs_embeds".into(), "image.embeddings".into()),
            ("position_ids".into(), "image.positions".into()),
            ("next_position".into(), "image.next_position".into()),
        ]),
        decoder_inputs: BTreeMap::from([("position_ids".into(), "position_ids".into())]),
    };
    let mut workflow =
        onnx_genai_metadata::decoder_workflow::decoder_workflow_with_embedding_producer(
            &decoder.decoder_abi(),
            onnx_genai_metadata::ComponentImplementation::Graph,
            &onnx_genai_metadata::decoder_workflow::DecoderFacts {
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
        "image.zero".into(),
        WorkflowInput {
            contract: scalar.clone(),
            role: SemanticInputRole::Opaque,
            source: WorkflowInputSource::Literal,
            required: false,
            default: Some(LiteralValue::Scalar(ScalarValue::Integer(0))),
            present_as: None,
            externally_suppliable: false,
        },
    );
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
        application(
            "image.insert_at",
            TensorContract {
                dtype: "int64".into(),
                shape: vec![TensorDimension::Fixed(1)],
                optional: false,
                batch_layout: BatchLayout::Shared,
                padding: vec![],
            },
            false,
        ),
    );
    {
        let boundary = workflow
            .inputs
            .get_mut("image.insert_at")
            .context("paired workflow lost image insertion input")?;
        boundary.required = false;
        boundary.default = Some(LiteralValue::Scalar(ScalarValue::Integer(0)));
    }
    workflow.state.insert(
        "image.position".into(),
        WorkflowStateCell {
            contract: scalar,
            class: WorkflowStateClass::Semantic,
            scope: WorkflowStateScope::Invocation,
            initializer: "image.zero".into(),
            recurrence: ShapeRecurrence::Invariant,
            management: StateManagement::Workflow,
            release_boundary: None,
            service_group: None,
            session: None,
        },
    );
    let preprocess = WorkflowComponent {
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
    };
    components.insert("image_preprocess".into(), preprocess);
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
    let mut empty_component = component(&empty_features.graph, "input_preparation", &[])?;
    empty_component
        .ports
        .outputs
        .get_mut("features")
        .context("empty feature graph lost its output")?
        .shape[0] = TensorDimension::Any;
    components.insert("empty_features".into(), empty_component);
    workflow
        .manifest
        .adapter_abis
        .insert("onnx-genai.image-preprocess".into(), "2".into());
    let loop_step = workflow
        .steps
        .iter_mut()
        .find(|s| matches!(s, WorkflowStep::Loop { .. }))
        .context("canonical decoder has no generation loop")?;
    let WorkflowStep::Loop { setup, carried, .. } = loop_step else {
        unreachable!()
    };
    setup.push(WorkflowStep::Branch {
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
    carried.push(WorkflowCarry {
        cell: "image.position".into(),
        initial: None,
        next: "image.next_position".into(),
    });
    workflow.components = components.into();
    let mut facts = metadata_document
        .as_object()
        .cloned()
        .context("paired source metadata document must be an object")?;
    facts.insert(
        "schema_version".into(),
        serde_json::Value::String(onnx_genai_metadata::SUPPORTED_SCHEMA_VERSION.to_string()),
    );
    facts.insert(
        "preprocessing".into(),
        serde_json::json!({"image": preprocessing_identity.clone()}),
    );
    facts.remove("graph_weights");
    facts.remove("pipeline");
    let graphs = BTreeMap::from([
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
                weights: imported
                    .sources
                    .iter()
                    .cloned()
                    .map(onnx_runtime_session::KeyedWeightFile::gguf_source)
                    .collect(),
            },
        ),
        (
            "embedding".into(),
            NativeComponentGraph {
                graph: embedding.graph,
                weights: imported
                    .sources
                    .iter()
                    .cloned()
                    .map(onnx_runtime_session::KeyedWeightFile::gguf_source)
                    .collect(),
            },
        ),
        (
            "vision".into(),
            NativeComponentGraph {
                graph: vision.model.artifact.graph,
                weights: companion_files,
            },
        ),
    ]);
    let tokens = imported
        .metadata
        .package
        .as_ref()
        .and_then(|p| p.tokenizer.as_ref())
        .and_then(|t| t.special_tokens.as_ref())
        .context("paired metadata lost actual tokenizer special-token facts")?
        .clone();
    let metadata = onnx_genai_mobius::metadata::workflow_metadata(
        workflow,
        &graph_info,
        "decoder",
        facts,
        &tokens,
    )?;
    metadata.check_json_size(config.gguf_import.metadata_bytes.get())?;
    let final_metadata_document = metadata.document().clone();
    imported.metadata = metadata.into_metadata();
    let directory = onnx_genai_model_io::PipelineModelDirectory {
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
        tokenizer_assets: onnx_genai_model_io::PipelineTokenizerAssets {
            shared: None,
            per_component: BTreeMap::new(),
        },
    };
    let source_bytes =
        imported
            .sources
            .iter()
            .chain(sources.iter())
            .try_fold(0u64, |total, source| {
                total
                    .checked_add(source.source().length())
                    .context("paired admitted source lengths overflow")
            })?;
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    crate::state_identity::part(&mut hash, b"nxrt.paired-gguf.v1");
    crate::state_identity::part(&mut hash, &imported.identity);
    for &ordinal in &group.index().source_order {
        crate::state_identity::part(&mut hash, &sources[ordinal].digest());
    }
    for (label, bytes) in onnx_genai_mobius::gguf::clip::compiler_source_inputs() {
        super::prepared_import::hash_compiler_source(&mut hash, label, bytes);
    }
    super::prepared_import::hash_compiler_source(
        &mut hash,
        "models/embedding.rs",
        include_bytes!("../../../onnx-genai-mobius/src/models/embedding.rs"),
    );
    super::prepared_import::hash_compiler_source(
        &mut hash,
        "engine/prepared_image.rs",
        include_bytes!("prepared_image.rs"),
    );
    crate::state_identity::canonical(&mut hash, &final_metadata_document)?;
    crate::state_identity::canonical(&mut hash, &preprocessing_identity)?;
    crate::state_identity::part(&mut hash, b"native-cpu/model-precision");
    imported.identity = hash.finalize().into();
    imported.graph = decoder.graph;
    imported.paired_workflow = Some(Arc::new(PreparedWorkflow {
        directory,
        graphs,
        tokenizer: imported.tokenizer.clone(),
        mapping: Arc::clone(&imported.mapping),
        source_bytes,
    }));
    imported.image_geometry = Some((vision.model.patch_rows, decoder.max_sequence_length));
    imported.companion_sources = group
        .index()
        .source_order
        .iter()
        .map(|&i| sources[i].clone())
        .collect();
    imported.companion_selection = Some(requested_selection);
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
        anyhow::ensure!(
            self.import()
                .and_then(|imported| imported.image_geometry)
                .is_some(),
            "image_request requires a prepared decoder with an admitted mmproj companion; configure EngineConfig.mmproj at load time"
        );
        let tokenizer = self.tokenizer()?;
        let mut ids = tokenizer
            .encode(before)
            .context("tokenize text preceding the structured image span")?;
        let insert = ids.len();
        ids.extend(
            tokenizer
                .encode_with_options(
                    after,
                    onnx_genai_model_io::TokenizationOptions {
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
            onnx_genai_model_io::Value::from_slice_i64(&[i64::try_from(insert)?], &[1])?,
        )
        .with_input(
            "image.encoded",
            onnx_genai_model_io::Value::from_raw_bytes(
                encoded.to_vec(),
                &[i64::try_from(encoded.len())?],
                onnx_genai_model_io::DataType::Uint8,
            )?,
        );
        self.admit_image_request(&mut request)?;
        Ok(request)
    }
    pub(super) fn admit_image_request(
        &self,
        request: &mut crate::PipelineGenerateRequest,
    ) -> anyhow::Result<()> {
        let Some((patches, bound)) = self.import().and_then(|imported| imported.image_geometry)
        else {
            return Ok(());
        };
        anyhow::ensure!(
            request.session_id.is_none(),
            "paired image workflow currently consumes one complete structured image request; cached media conversation history has no declared span continuation yet, so send a stateless complete request"
        );
        let has_image = request.inputs.contains_key("image.encoded");
        let tokenizer = self.tokenizer()?;
        if let crate::GeneratePrompt::Text(text) = &request.request.prompt {
            anyhow::ensure!(
                !has_image,
                "paired image text needs a structured media boundary; use image_request rather than scanning a marker"
            );
            request.request.prompt = crate::GeneratePrompt::TokenIds(tokenizer.encode(text)?);
        }
        let crate::GeneratePrompt::TokenIds(ids) = &request.request.prompt else {
            anyhow::bail!(
                "paired workflow currently accepts one text row; use one structured image span or a single text request"
            )
        };
        anyhow::ensure!(
            ids.iter()
                .all(|&id| tokenizer.inner().id_to_token(id).is_some()),
            "paired image prompt contains IDs absent from its actual decoder tokenizer; never send a virtual image sentinel to the token-table Gather"
        );
        if has_image {
            let insertion=request.inputs.get("image.insert_at").context("paired image request needs its structured insertion boundary; use image_request instead of scanning a marker string")?;
            anyhow::ensure!(
                insertion.dtype() == onnx_genai_model_io::DataType::Int64
                    && insertion.shape() == [1],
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
                image.dtype() == onnx_genai_model_io::DataType::Uint8
                    && matches!(image.shape(),[n] if *n>0),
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
        let patches = if has_image { patches } else { 0 };
        let positions = ids
            .len()
            .checked_add(patches)
            .context("expanded image prompt position count overflow")?;
        let maximum = request
            .request
            .options
            .effective_context_limit(Some(bound), None)
            .context("prepared image decoder has no authoritative context bound")?;
        anyhow::ensure!(
            positions < maximum,
            "structured image prompt executes {positions} positions ({} text + {patches} image), leaving no generation room in the {maximum}-position decoder context; shorten the text or select a compatible smaller-image profile",
            ids.len()
        );
        request.request.options.max_context = Some(maximum);
        Ok(())
    }
}
impl Engine {
    /// Construct a tensor-bearing request for this prepared paired model.
    /// Call `generate_with_pipeline_request` to execute it with ordinary cancellation,
    /// sampling, Native component resources and transaction publication.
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
}

#[cfg(test)]
mod task_contract_tests {
    use super::*;

    #[test]
    fn batch_layout_follows_task_roles_instead_of_dimension_value() -> anyhow::Result<()> {
        use onnx_runtime_ir::{DataType, Dim, Graph};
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
