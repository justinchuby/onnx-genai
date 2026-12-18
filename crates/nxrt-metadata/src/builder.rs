//! Fluent, self-contained builder API for generating validated `v1` inference
//! metadata documents.
//!
//! Every document built through this module produces ordinary, explicit
//! [`InferenceMetadata`] and [`WorkflowSpec`] IR (zero hidden runtime
//! assumptions) and validates against the exact same rules as hand-authored
//! YAML/JSON packages.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use crate::schema::{
    AdapterServiceContract, BatchLayout, ComponentContract, ComponentImplementation,
    ComponentPorts, CompressedRecordFormat, CompressionRatio, CompressionRecurrence,
    GenerationContract, HardwareRequirements, InferenceMetadata, KeyedWeightFileSpec, LayerIndices,
    LiteralValue, MediaOutputContract, ModelCapabilities, OutputStage, OwnershipLevel,
    PackageFacts, PaddedDimension, PipelineSpec, PortRole, PreprocessingSpec, QuantizationIntent,
    RuntimeInputRole, ScalarValue, SemanticInputRole, ServingServiceContract, ShapeRecurrence,
    SpeculativeContract, StateAliasing, StateGroupCapabilities, StateGroupContract,
    StateGroupProperties, StateKind, StatePortAccess, StatePortAlias, StatePortRole,
    StatePortTemplate, StateQuantizationContract, StateReleaseBoundary, StateReuse,
    StateServiceContract, StateUpdate, TaskProfile, TensorContract, TensorDimension, WorkflowCarry,
    WorkflowComponent, WorkflowEmitMode, WorkflowInput, WorkflowInputSource,
    WorkflowLoopTermination, WorkflowManifest, WorkflowOutput, WorkflowOutputFamily,
    WorkflowOutputRole, WorkflowPublicationMode, WorkflowSpec, WorkflowStateCell,
    WorkflowStateScope, WorkflowStep, WorkflowStoragePolicy,
};
use crate::{MetadataError, SCHEMA_VERSION};

/// Construct a fixed-extent tensor dimension.
pub const fn dim_fixed(extent: i64) -> TensorDimension {
    TensorDimension::Fixed(extent)
}

/// Construct a named symbolic tensor dimension (e.g. `"batch"`, `"sequence"`).
pub fn dim_sym(name: impl Into<String>) -> TensorDimension {
    TensorDimension::Symbol(name.into())
}

/// Construct an independently unconstrained `Any` tensor dimension.
pub const fn dim_any() -> TensorDimension {
    TensorDimension::Any
}

impl TensorContract {
    /// Construct a `shared` tensor contract with the given canonical ONNX dtype
    /// and complete shape (rank = `shape.len()`).
    pub fn new(dtype: impl Into<String>, shape: impl IntoIterator<Item = TensorDimension>) -> Self {
        Self {
            dtype: dtype.into(),
            shape: shape.into_iter().collect(),
            optional: false,
            batch_layout: BatchLayout::Shared,
            padding: Vec::new(),
        }
    }

    /// Mark this tensor as request-aligned along `axis`.
    pub fn request_aligned(mut self, axis: usize) -> Self {
        self.batch_layout = BatchLayout::RequestAligned { axis };
        self
    }

    /// Mark this tensor as request-expanded along `axis` with contiguous `factor` rows per request.
    pub fn request_expanded(mut self, axis: usize, factor: usize) -> Self {
        self.batch_layout = BatchLayout::RequestExpanded { axis, factor };
        self
    }

    /// Mark this tensor as token-packed along `axis` with explicit ownership levels.
    pub fn token_packed(mut self, axis: usize, levels: Vec<OwnershipLevel>) -> Self {
        self.batch_layout = BatchLayout::TokenPacked { axis, levels };
        self
    }

    /// Mark this tensor as runtime-owned sequence state.
    pub fn runtime_sequence_state(mut self) -> Self {
        self.batch_layout = BatchLayout::RuntimeSequenceState;
        self
    }

    /// Mark this tensor as optional at a component boundary.
    pub fn optional(mut self) -> Self {
        self.optional = true;
        self
    }

    /// Declare one padded dimension and the companion value bounding its valid prefix.
    pub fn padded(
        mut self,
        dimension: impl Into<String>,
        valid_lengths: impl Into<String>,
    ) -> Self {
        self.padding.push(PaddedDimension {
            dimension: dimension.into(),
            valid_lengths: valid_lengths.into(),
        });
        self
    }
}

/// Fluent builder for one semantic [`StateGroupContract`].
#[derive(Debug, Clone)]
pub struct StateGroupBuilder {
    group: StateGroupContract,
}

impl StateGroupBuilder {
    /// Start a full-context causal attention KV group (`sequence_axis = Some(2)`).
    pub fn full_attention(layout: impl Into<String>) -> Self {
        Self::new(StateKind::FullAttention, layout, Some(2))
    }

    /// Start a sliding-window attention KV group with explicit per-group window
    /// size and optional attention-sink token count (`sequence_axis = Some(2)`).
    pub fn sliding_attention(
        layout: impl Into<String>,
        window_size: NonZeroUsize,
        sink_tokens: usize,
    ) -> Self {
        let mut builder = Self::new(StateKind::SlidingAttention, layout, Some(2));
        builder.group.properties = Some(StateGroupProperties::SlidingAttention {
            window_size,
            sink_tokens,
        });
        builder
    }

    /// Start a multi-latent attention (MLA) state group (`sequence_axis = Some(2)`).
    pub fn multi_latent_attention(layout: impl Into<String>) -> Self {
        Self::new(StateKind::MultiLatentAttention, layout, Some(2))
    }

    /// Start a block-compressed attention state group with open integer ratio
    /// and explicit record format / index-state flag (`sequence_axis = Some(2)`).
    pub fn compressed_attention(
        layout: impl Into<String>,
        ratio: CompressionRatio,
        record_format: CompressedRecordFormat,
        indexed: bool,
    ) -> Self {
        let mut builder = Self::new(StateKind::CompressedAttention, layout, Some(2));
        builder.group.properties = Some(StateGroupProperties::CompressedAttention {
            ratio,
            record_format,
            indexed,
            recurrence: CompressionRecurrence::Standard,
        });
        builder
    }

    /// Start a fixed-shape recurrent / SSM / causal-conv state group updated by
    /// replacement (`sequence_axis = None`).
    pub fn recurrent(layout: impl Into<String>) -> Self {
        let mut builder = Self::new(StateKind::Recurrent, layout, None);
        builder.group.update = Some(StateUpdate::Replace);
        builder
    }

    /// Start a cross-attention state group (`sequence_axis = Some(2)`).
    pub fn cross_attention(layout: impl Into<String>) -> Self {
        Self::new(StateKind::CrossAttention, layout, Some(2))
    }

    /// Start a retained encoder-output state group (`sequence_axis = Some(1)`).
    pub fn encoder(layout: impl Into<String>) -> Self {
        Self::new(StateKind::Encoder, layout, Some(1))
    }

    fn new(kind: StateKind, layout: impl Into<String>, sequence_axis: Option<usize>) -> Self {
        Self {
            group: StateGroupContract {
                kind,
                properties: None,
                sequence_axis,
                layout: layout.into(),
                logical_lengths: None,
                aliasing: StateAliasing::Forbidden,
                update: None,
                total_length: None,
                reuse: StateReuse::default(),
                capabilities: StateGroupCapabilities::default(),
                checkpoint: None,
                quantization: None,
                ports: BTreeMap::new(),
                port_templates: BTreeMap::new(),
            },
        }
    }

    pub fn sequence_axis(mut self, axis: Option<usize>) -> Self {
        self.group.sequence_axis = axis;
        self
    }

    pub fn aliasing(mut self, aliasing: StateAliasing) -> Self {
        self.group.aliasing = aliasing;
        self
    }

    pub fn update(mut self, update: StateUpdate) -> Self {
        self.group.update = Some(update);
        self
    }

    pub fn logical_lengths(mut self, cell: impl Into<String>) -> Self {
        self.group.logical_lengths = Some(cell.into());
        self
    }

    pub fn total_length(mut self, value: impl Into<String>) -> Self {
        self.group.total_length = Some(value.into());
        self
    }

    pub fn reuse(mut self, prefix_reusable: bool, evictable_prefix: bool) -> Self {
        self.group.reuse = StateReuse {
            prefix_reusable,
            evictable_prefix,
        };
        self
    }

    pub fn rollback_positions(mut self, positions: usize) -> Self {
        self.group.capabilities.rollback_positions = Some(positions);
        self
    }

    pub fn snapshot(mut self, enabled: bool) -> Self {
        self.group.capabilities.snapshot = enabled;
        self
    }

    pub fn fork(mut self, enabled: bool) -> Self {
        self.group.capabilities.fork = enabled;
        self
    }

    pub fn cascade(mut self, group_name: impl Into<String>) -> Self {
        self.group.capabilities.cascade.insert(group_name.into());
        self
    }

    pub fn quantization(mut self, quantization: StateQuantizationContract) -> Self {
        self.group.quantization = Some(quantization);
        self
    }

    /// Add one explicit state port alias for `component`.
    pub fn port(
        mut self,
        component: impl Into<String>,
        cell: impl Into<String>,
        alias: StatePortAlias,
    ) -> Self {
        self.group
            .ports
            .entry(component.into())
            .or_default()
            .insert(cell.into(), alias);
        self
    }

    /// Add one compact layer-indexed [`StatePortTemplate`] for `component`.
    pub fn port_template(
        mut self,
        component: impl Into<String>,
        template: StatePortTemplate,
    ) -> Self {
        self.group
            .port_templates
            .entry(component.into())
            .or_default()
            .push(template);
        self
    }

    /// Convenience helper for standard split Key/Value attention layers with
    /// auto-synthesized zero initializers.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_pair_templates(
        self,
        component: impl Into<String>,
        layers: LayerIndices,
        key_input: impl Into<String>,
        key_output: impl Into<String>,
        value_input: impl Into<String>,
        value_output: impl Into<String>,
        contract: TensorContract,
        recurrence: ShapeRecurrence,
    ) -> Self {
        let component = component.into();
        let key_template = StatePortTemplate {
            input: key_input.into(),
            output: Some(key_output.into()),
            contract: contract.clone(),
            initializer: None,
            recurrence: recurrence.clone(),
            scope: WorkflowStateScope::Invocation,
            release_boundary: StateReleaseBoundary::Invocation,
            access: StatePortAccess::ReadWrite,
            role: Some(StatePortRole::Key),
            layers: layers.clone(),
        };
        let value_template = StatePortTemplate {
            input: value_input.into(),
            output: Some(value_output.into()),
            contract,
            initializer: None,
            recurrence,
            scope: WorkflowStateScope::Invocation,
            release_boundary: StateReleaseBoundary::Invocation,
            access: StatePortAccess::ReadWrite,
            role: Some(StatePortRole::Value),
            layers,
        };
        self.port_template(component.clone(), key_template)
            .port_template(component, value_template)
    }

    /// Finish constructing the [`StateGroupContract`].
    pub fn build(self) -> StateGroupContract {
        self.group
    }
}

/// Fluent builder for one executable [`WorkflowSpec`].
#[derive(Debug, Clone, Default)]
pub struct WorkflowBuilder {
    spec: WorkflowSpec,
    pending_component_extensions: Vec<(String, String, crate::MetadataExtension)>,
}

impl WorkflowBuilder {
    /// Start an empty [`WorkflowSpec`] builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a canonical single-component ONNX workflow (suitable for encoders,
    /// embeddings, classifiers, rerankers, vision/audio feature extractors).
    pub fn single_onnx_component(
        component_name: impl Into<String>,
        artifact: impl Into<String>,
        inputs: impl IntoIterator<Item = (String, WorkflowInput)>,
        outputs: impl IntoIterator<Item = (String, WorkflowOutput)>,
    ) -> Self {
        let component_name = component_name.into();
        let mut builder = Self::new();
        let mut port_inputs = BTreeMap::new();
        let mut port_outputs = BTreeMap::new();
        let mut invoke_inputs = BTreeMap::new();
        let mut invoke_outputs = BTreeMap::new();
        let mut emit_steps = Vec::new();

        for (name, input) in inputs {
            port_inputs.insert(name.clone(), input.contract.clone());
            invoke_inputs.insert(name.clone(), name.clone());
            builder = builder.input(name, input);
        }
        for (name, output) in outputs {
            port_outputs.insert(name.clone(), output.contract.clone());
            let ssa = format!("out.{name}");
            invoke_outputs.insert(name.clone(), ssa.clone());
            emit_steps.push(WorkflowStep::Emit {
                value: ssa,
                when: None,
                valid_length: None,
                output: name.clone(),
                stream: None,
                mode: WorkflowEmitMode::Replace,
                axis: None,
            });
            builder = builder.output_raw(name, output);
        }

        builder = builder.onnx_component(
            component_name.clone(),
            artifact,
            ComponentPorts {
                inputs: port_inputs,
                outputs: port_outputs,
                roles: BTreeMap::new(),
            },
        );
        builder = builder.invoke(component_name, invoke_inputs, invoke_outputs);
        for emit in emit_steps {
            builder = builder.step(emit);
        }
        builder
    }

    /// Build a canonical autoregressive decoder workflow with one ONNX
    /// `decoder` component, an `onnx-genai.token-policy@1.0` binding, and any
    /// number of state-service groups (full KV, sliding-window, hybrid,
    /// recurrent/SSM, compressed, or quantized KV).
    pub fn autoregressive_decoder(
        decoder_artifact: impl Into<String>,
        logits_dtype: impl Into<String>,
        state_groups: impl IntoIterator<Item = (String, StateGroupContract)>,
    ) -> Self {
        let logits_dtype = logits_dtype.into();
        let batch_bool = TensorContract::new("bool", [dim_sym("batch")]).request_aligned(0);
        let batch_i64 = TensorContract::new("int64", [dim_sym("batch")]).request_aligned(0);
        let token_seq = TensorContract::new("int64", [dim_sym("batch"), dim_sym("sequence")])
            .request_aligned(0);
        let logits_contract = TensorContract::new(
            logits_dtype,
            [dim_sym("batch"), dim_sym("sequence"), dim_sym("vocab")],
        )
        .request_aligned(0);

        let mut builder = Self::new()
            .runtime_input(
                "request.input_ids",
                RuntimeInputRole::PromptTokens,
                token_seq.clone(),
            )
            .runtime_input_with_default(
                "request.max_iterations",
                RuntimeInputRole::MaxIterations,
                TensorContract::new("int64", [dim_fixed(1)]),
                LiteralValue::Scalar(ScalarValue::Integer(256)),
            )
            .literal_input(
                "package.sequence_capacity",
                TensorContract::new("int64", [dim_fixed(1)]),
                LiteralValue::Scalar(ScalarValue::Integer(4096)),
            )
            .literal_input(
                "package.active",
                batch_bool.clone(),
                LiteralValue::Scalar(ScalarValue::Bool(true)),
            )
            .literal_input(
                "package.done",
                batch_bool.clone(),
                LiteralValue::Scalar(ScalarValue::Bool(false)),
            )
            .literal_input(
                "package.accepted_len",
                batch_i64.clone(),
                LiteralValue::Scalar(ScalarValue::Integer(0)),
            )
            .output("tokens", WorkflowOutputRole::Tokens, token_seq.clone())
            .component(
                "decoder",
                WorkflowComponent {
                    implementation: ComponentImplementation::Onnx {
                        artifact: decoder_artifact.into(),
                    },
                    ports: ComponentPorts {
                        inputs: BTreeMap::from([("input_ids".to_string(), token_seq.clone())]),
                        outputs: BTreeMap::from([("logits".to_string(), logits_contract.clone())]),
                        roles: BTreeMap::from([
                            ("input_ids".to_string(), PortRole::TokenIds),
                            ("logits".to_string(), PortRole::Logits),
                        ]),
                    },
                    contract: Some(ComponentContract {
                        id: crate::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT.to_string(),
                        version: "1.0".to_string(),
                        equivalence: Default::default(),
                        bindings: BTreeMap::new(),
                        parameters: BTreeMap::new(),
                    }),
                    application_overridable: false,
                    effects: Vec::new(),
                    row_scope: None,
                    cache_affects_state: BTreeSet::new(),
                    batch_capacity: None,
                    extensions: Default::default(),
                },
            )
            .binding_component(
                "token_policy",
                ComponentContract {
                    id: "onnx-genai.token-policy".to_string(),
                    version: "1.0".to_string(),
                    equivalence: Default::default(),
                    bindings: BTreeMap::new(),
                    parameters: BTreeMap::new(),
                },
                ComponentPorts {
                    inputs: BTreeMap::from([("logits".to_string(), logits_contract)]),
                    outputs: BTreeMap::from([
                        ("token".to_string(), token_seq.clone()),
                        ("active".to_string(), batch_bool.clone()),
                        ("done".to_string(), batch_bool.clone()),
                        ("accepted_len".to_string(), batch_i64.clone()),
                    ]),
                    roles: BTreeMap::new(),
                },
            )
            .state(
                "sequence",
                WorkflowStateCell {
                    contract: token_seq,
                    class: Default::default(),
                    scope: WorkflowStateScope::Invocation,
                    initializer: "request.input_ids".to_string(),
                    recurrence: ShapeRecurrence::Bounded {
                        axis: 1,
                        max: "package.sequence_capacity".to_string(),
                    },
                    management: Default::default(),
                    release_boundary: None,
                    service_group: None,
                    session: None,
                },
            )
            .state(
                "active",
                WorkflowStateCell {
                    contract: batch_bool.clone(),
                    class: Default::default(),
                    scope: WorkflowStateScope::Invocation,
                    initializer: "package.active".to_string(),
                    recurrence: ShapeRecurrence::Invariant,
                    management: Default::default(),
                    release_boundary: None,
                    service_group: None,
                    session: None,
                },
            )
            .state(
                "done",
                WorkflowStateCell {
                    contract: batch_bool,
                    class: Default::default(),
                    scope: WorkflowStateScope::Invocation,
                    initializer: "package.done".to_string(),
                    recurrence: ShapeRecurrence::Invariant,
                    management: Default::default(),
                    release_boundary: None,
                    service_group: None,
                    session: None,
                },
            )
            .state(
                "accepted_len",
                WorkflowStateCell {
                    contract: batch_i64,
                    class: Default::default(),
                    scope: WorkflowStateScope::Invocation,
                    initializer: "package.accepted_len".to_string(),
                    recurrence: ShapeRecurrence::Invariant,
                    management: Default::default(),
                    release_boundary: None,
                    service_group: None,
                    session: None,
                },
            )
            .serving("active", "done", Some("accepted_len".to_string()));

        let mut group_names = Vec::new();
        let mut group_set = BTreeSet::new();
        for (name, group) in state_groups {
            group_names.push(name.clone());
            group_set.insert(name.clone());
            builder = builder.state_group(name, group);
        }

        builder.step(WorkflowStep::Loop {
            setup: Vec::new(),
            steps: vec![
                WorkflowStep::Invoke {
                    component: "decoder".to_string(),
                    inputs: BTreeMap::from([("input_ids".to_string(), "sequence".to_string())]),
                    outputs: BTreeMap::from([("logits".to_string(), "step.logits".to_string())]),
                    state_groups: group_set,
                },
                WorkflowStep::Invoke {
                    component: "token_policy".to_string(),
                    inputs: BTreeMap::from([("logits".to_string(), "step.logits".to_string())]),
                    outputs: BTreeMap::from([
                        ("token".to_string(), "step.token".to_string()),
                        ("active".to_string(), "body.active".to_string()),
                        ("done".to_string(), "body.done".to_string()),
                        ("accepted_len".to_string(), "body.accepted_len".to_string()),
                    ]),
                    state_groups: BTreeSet::new(),
                },
                WorkflowStep::Emit {
                    value: "step.token".to_string(),
                    when: Some("active".to_string()),
                    valid_length: None,
                    output: "tokens".to_string(),
                    stream: None,
                    mode: WorkflowEmitMode::Append,
                    axis: None,
                },
            ],
            continue_when: "active".to_string(),
            max_iterations: "request.max_iterations".to_string(),
            termination: WorkflowLoopTermination::GenerationEos,
            iteration: None,
            carried: vec![
                WorkflowCarry {
                    cell: "sequence".to_string(),
                    initial: None,
                    next: "step.token".to_string(),
                },
                WorkflowCarry {
                    cell: "active".to_string(),
                    initial: None,
                    next: "body.active".to_string(),
                },
                WorkflowCarry {
                    cell: "done".to_string(),
                    initial: None,
                    next: "body.done".to_string(),
                },
                WorkflowCarry {
                    cell: "accepted_len".to_string(),
                    initial: None,
                    next: "body.accepted_len".to_string(),
                },
            ],
            carried_groups: group_names,
        })
    }

    pub fn storage_policy(mut self, policy: WorkflowStoragePolicy) -> Self {
        self.spec.storage_policy = policy;
        self
    }

    pub fn publication_mode(mut self, mode: WorkflowPublicationMode) -> Self {
        self.spec.publication_mode = mode;
        self
    }

    pub fn adapter_abi(mut self, abi: impl Into<String>, version: impl Into<String>) -> Self {
        self.spec
            .manifest
            .adapter_abis
            .insert(abi.into(), version.into());
        self
    }

    pub fn input(mut self, name: impl Into<String>, input: WorkflowInput) -> Self {
        self.spec.inputs.insert(name.into(), input);
        self
    }

    /// Declare a required runtime-role request-sourced input (`version: "1.0"`).
    pub fn runtime_input(
        mut self,
        name: impl Into<String>,
        role: RuntimeInputRole,
        contract: TensorContract,
    ) -> Self {
        self.spec.inputs.insert(
            name.into(),
            WorkflowInput {
                contract,
                role: SemanticInputRole::Runtime {
                    version: "1.0".to_string(),
                    role,
                },
                source: WorkflowInputSource::Request,
                required: true,
                default: None,
                present_as: None,
                externally_suppliable: false,
                prompt_template: None,
            },
        );
        self
    }

    /// Declare an optional runtime-role request-sourced input with an explicit default literal.
    pub fn runtime_input_with_default(
        mut self,
        name: impl Into<String>,
        role: RuntimeInputRole,
        contract: TensorContract,
        default: LiteralValue,
    ) -> Self {
        self.spec.inputs.insert(
            name.into(),
            WorkflowInput {
                contract,
                role: SemanticInputRole::Runtime {
                    version: "1.0".to_string(),
                    role,
                },
                source: WorkflowInputSource::Request,
                required: false,
                default: Some(default),
                present_as: None,
                externally_suppliable: false,
                prompt_template: None,
            },
        );
        self
    }

    /// Declare a required application-supplied input.
    pub fn application_input(
        mut self,
        name: impl Into<String>,
        app_name: impl Into<String>,
        contract: TensorContract,
    ) -> Self {
        self.spec.inputs.insert(
            name.into(),
            WorkflowInput {
                contract,
                role: SemanticInputRole::Opaque,
                source: WorkflowInputSource::Application {
                    name: app_name.into(),
                },
                required: true,
                default: None,
                present_as: None,
                externally_suppliable: false,
                prompt_template: None,
            },
        );
        self
    }

    /// Declare an inline literal input (e.g. scalar constants or zero seeds).
    pub fn literal_input(
        mut self,
        name: impl Into<String>,
        contract: TensorContract,
        default: LiteralValue,
    ) -> Self {
        self.spec.inputs.insert(
            name.into(),
            WorkflowInput {
                contract,
                role: SemanticInputRole::Opaque,
                source: WorkflowInputSource::Literal,
                required: false,
                default: Some(default),
                present_as: None,
                externally_suppliable: false,
                prompt_template: None,
            },
        );
        self
    }

    pub fn output_raw(mut self, name: impl Into<String>, output: WorkflowOutput) -> Self {
        self.spec.outputs.insert(name.into(), output);
        self
    }

    /// Declare a `materialized`, `pre_adapter` workflow output.
    pub fn output(
        mut self,
        name: impl Into<String>,
        role: WorkflowOutputRole,
        contract: TensorContract,
    ) -> Self {
        self.spec.outputs.insert(
            name.into(),
            WorkflowOutput {
                contract,
                role,
                family: WorkflowOutputFamily::Materialized,
                value_range: None,
                stage: OutputStage::PreAdapter,
                media: None,
            },
        );
        self
    }

    /// Declare a discrete `events`, `pre_adapter` workflow output.
    pub fn event_output(
        mut self,
        name: impl Into<String>,
        role: WorkflowOutputRole,
        contract: TensorContract,
    ) -> Self {
        self.spec.outputs.insert(
            name.into(),
            WorkflowOutput {
                contract,
                role,
                family: WorkflowOutputFamily::Events,
                value_range: None,
                stage: OutputStage::PreAdapter,
                media: None,
            },
        );
        self
    }

    /// Declare a media-bearing workflow output (audio waveform/WAV, etc.).
    pub fn media_output(
        mut self,
        name: impl Into<String>,
        role: WorkflowOutputRole,
        stage: OutputStage,
        contract: TensorContract,
        media: MediaOutputContract,
    ) -> Self {
        self.spec.outputs.insert(
            name.into(),
            WorkflowOutput {
                contract,
                role,
                family: WorkflowOutputFamily::Materialized,
                value_range: None,
                stage,
                media: Some(media),
            },
        );
        self
    }

    pub fn component(mut self, name: impl Into<String>, component: WorkflowComponent) -> Self {
        self.spec.components.insert(name.into(), component);
        self
    }

    /// Attach a reverse-DNS, versioned extension onto a component. If the
    /// component has not been declared yet, the attachment is resolved during
    /// [`WorkflowBuilder::build`] and fails closed if the component does not
    /// exist.
    pub fn component_extension(
        mut self,
        component_name: impl Into<String>,
        id: impl Into<String>,
        extension: crate::MetadataExtension,
    ) -> Self {
        let component_name = component_name.into();
        let id = id.into();
        if let Some(component) = self.spec.components.get_mut(&component_name) {
            component.extensions.insert(id, extension);
        } else {
            self.pending_component_extensions
                .push((component_name, id, extension));
        }
        self
    }

    pub fn onnx_component(
        self,
        name: impl Into<String>,
        artifact: impl Into<String>,
        ports: ComponentPorts,
    ) -> Self {
        self.component(
            name,
            WorkflowComponent {
                implementation: ComponentImplementation::Onnx {
                    artifact: artifact.into(),
                },
                ports,
                contract: None,
                application_overridable: false,
                effects: Vec::new(),
                row_scope: None,
                cache_affects_state: BTreeSet::new(),
                batch_capacity: None,
                extensions: Default::default(),
            },
        )
    }

    pub fn binding_component(
        self,
        name: impl Into<String>,
        contract: ComponentContract,
        ports: ComponentPorts,
    ) -> Self {
        self.component(
            name,
            WorkflowComponent {
                implementation: ComponentImplementation::Binding,
                ports,
                contract: Some(contract),
                application_overridable: false,
                effects: Vec::new(),
                row_scope: None,
                cache_affects_state: BTreeSet::new(),
                batch_capacity: None,
                extensions: Default::default(),
            },
        )
    }

    pub fn state(mut self, name: impl Into<String>, cell: WorkflowStateCell) -> Self {
        self.spec.state.insert(name.into(), cell);
        self
    }

    pub fn serving(
        mut self,
        active: impl Into<String>,
        done: impl Into<String>,
        accepted_len: Option<String>,
    ) -> Self {
        let existing_groups = self
            .spec
            .serving
            .take()
            .map(|s| s.state_service.groups)
            .unwrap_or_default();
        self.spec.serving = Some(ServingServiceContract {
            active: active.into(),
            done: done.into(),
            accepted_len,
            state_service: StateServiceContract {
                groups: existing_groups,
            },
        });
        self
    }

    pub fn state_group(mut self, name: impl Into<String>, group: StateGroupContract) -> Self {
        let serving = self
            .spec
            .serving
            .get_or_insert_with(|| ServingServiceContract {
                active: "active".to_string(),
                done: "done".to_string(),
                accepted_len: None,
                state_service: StateServiceContract {
                    groups: BTreeMap::new(),
                },
            });
        serving.state_service.groups.insert(name.into(), group);
        self
    }

    pub fn step(mut self, step: WorkflowStep) -> Self {
        self.spec.steps.push(step);
        self
    }

    pub fn invoke(
        self,
        component: impl Into<String>,
        inputs: BTreeMap<String, String>,
        outputs: BTreeMap<String, String>,
    ) -> Self {
        self.step(WorkflowStep::Invoke {
            component: component.into(),
            inputs,
            outputs,
            state_groups: BTreeSet::new(),
        })
    }

    pub fn emit(
        self,
        output: impl Into<String>,
        value: impl Into<String>,
        mode: WorkflowEmitMode,
    ) -> Self {
        self.step(WorkflowStep::Emit {
            value: value.into(),
            when: None,
            valid_length: None,
            output: output.into(),
            stream: None,
            mode,
            axis: None,
        })
    }

    /// Expand any compact state-group templates into canonical explicit IR and
    /// return the finished [`WorkflowSpec`].
    pub fn build(mut self) -> Result<WorkflowSpec, MetadataError> {
        for (component_name, id, ext) in self.pending_component_extensions {
            let component = self
                .spec
                .components
                .get_mut(&component_name)
                .ok_or_else(|| {
                    MetadataError::Parse(format!(
                        "component_extension '{id}' targets undeclared component '{component_name}'"
                    ))
                })?;
            component.extensions.insert(id, ext);
        }
        self.spec
            .expand_state_groups()
            .map_err(MetadataError::Parse)?;
        Ok(self.spec)
    }

    /// Return the unexpanded [`WorkflowSpec`] (useful when embedding as an
    /// `additional_workflow` whose `port_templates` expand against the root
    /// workflow's component registry).
    pub fn build_unexpanded(self) -> WorkflowSpec {
        self.spec
    }
}

/// Top-level fluent builder for a self-contained `v1` [`InferenceMetadata`]
/// document.
#[derive(Debug, Clone)]
pub struct MetadataBuilder {
    metadata: InferenceMetadata,
}

impl Default for MetadataBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl MetadataBuilder {
    /// Start a new `v1` [`InferenceMetadata`] builder.
    pub fn new() -> Self {
        let mut metadata = InferenceMetadata::default();
        metadata.schema_version = Some(SCHEMA_VERSION.to_string());
        Self { metadata }
    }

    pub fn model(mut self, model: ModelCapabilities) -> Self {
        self.metadata.model = Some(model);
        self
    }

    pub fn quantization(mut self, quantization: QuantizationIntent) -> Self {
        self.metadata.quantization = Some(quantization);
        self
    }

    pub fn graph_weights(
        mut self,
        onnx_path: impl Into<String>,
        weights: Vec<KeyedWeightFileSpec>,
    ) -> Self {
        self.metadata
            .graph_weights
            .insert(onnx_path.into(), weights);
        self
    }

    pub fn adapters(mut self, adapters: AdapterServiceContract) -> Self {
        self.metadata.adapters = Some(adapters);
        self
    }

    pub fn hardware_requirements(mut self, hardware: HardwareRequirements) -> Self {
        self.metadata.hardware_requirements = Some(hardware);
        self
    }

    pub fn preprocessing(mut self, preprocessing: PreprocessingSpec) -> Self {
        self.metadata.preprocessing = Some(preprocessing);
        self
    }

    pub fn package(mut self, package: PackageFacts) -> Self {
        self.metadata.package = Some(package);
        self
    }

    pub fn generation(mut self, generation: GenerationContract) -> Self {
        self.metadata.generation = Some(generation);
        self
    }

    pub fn profile(mut self, name: impl Into<String>, profile: TaskProfile) -> Self {
        self.metadata.profiles.insert(name.into(), profile);
        self
    }

    pub fn speculative(mut self, speculative: SpeculativeContract) -> Self {
        self.metadata.speculative = Some(speculative);
        self
    }

    /// Attach a reverse-DNS, versioned package extension (`required` or `ignorable`).
    pub fn extension(mut self, id: impl Into<String>, extension: crate::MetadataExtension) -> Self {
        self.metadata.extensions.insert(id.into(), extension);
        self
    }

    /// Attach a `requirement: required` reverse-DNS package extension.
    pub fn required_extension(
        self,
        id: impl Into<String>,
        version: impl Into<String>,
        config: BTreeMap<String, serde_json::Value>,
    ) -> Self {
        self.extension(
            id,
            crate::MetadataExtension {
                version: version.into(),
                requirement: crate::ExtensionRequirement::Required,
                config,
            },
        )
    }

    /// Attach a `requirement: ignorable` reverse-DNS package extension.
    pub fn ignorable_extension(
        self,
        id: impl Into<String>,
        version: impl Into<String>,
        config: BTreeMap<String, serde_json::Value>,
    ) -> Self {
        self.extension(
            id,
            crate::MetadataExtension {
                version: version.into(),
                requirement: crate::ExtensionRequirement::Ignorable,
                config,
            },
        )
    }

    /// Set the primary executable workflow.
    pub fn workflow(mut self, workflow: WorkflowSpec) -> Self {
        match &mut self.metadata.pipeline {
            Some(pipeline) => pipeline.workflow = workflow,
            None => {
                self.metadata.pipeline = Some(PipelineSpec {
                    workflow,
                    additional_workflows: BTreeMap::new(),
                });
            }
        }
        self
    }

    /// Add a named secondary workflow sharing the root component registry.
    pub fn additional_workflow(mut self, name: impl Into<String>, workflow: WorkflowSpec) -> Self {
        let pipeline = self.metadata.pipeline.get_or_insert_with(|| PipelineSpec {
            workflow: WorkflowSpec {
                manifest: WorkflowManifest::default(),
                ..WorkflowSpec::default()
            },
            additional_workflows: BTreeMap::new(),
        });
        pipeline.additional_workflows.insert(name.into(), workflow);
        self
    }

    /// Expand all compact state-group templates (root and additional workflows)
    /// and return the self-contained [`InferenceMetadata`].
    pub fn build(mut self) -> Result<InferenceMetadata, MetadataError> {
        if let Some(pipeline) = &mut self.metadata.pipeline {
            pipeline
                .workflow
                .expand_state_groups()
                .map_err(MetadataError::Parse)?;
            for program in pipeline.additional_workflows.values_mut() {
                program
                    .expand_state_groups_with_registry(Some(&mut pipeline.workflow.components))
                    .map_err(MetadataError::Parse)?;
            }
        }
        Ok(self.metadata)
    }

    /// Expand templates and run full semantic validation before returning.
    pub fn build_and_validate(self) -> Result<InferenceMetadata, MetadataError> {
        self.build_and_validate_with_extensions(&[])
    }

    /// Expand templates and validate while admitting the caller's exact set of
    /// supported reverse-DNS `(id, version)` extensions.
    pub fn build_and_validate_with_extensions(
        self,
        supported_extensions: &[(&str, &str)],
    ) -> Result<InferenceMetadata, MetadataError> {
        let metadata = self.build()?;
        crate::validate_metadata_with_extensions(&metadata, supported_extensions)
            .map_err(|errors| MetadataError::Parse(errors.join("; ")))?;
        Ok(metadata)
    }

    /// Build, validate, and serialize as canonical YAML.
    pub fn to_yaml(self) -> Result<String, MetadataError> {
        let metadata = self.build_and_validate()?;
        serde_yaml::to_string(&metadata).map_err(|err| MetadataError::Parse(err.to_string()))
    }

    /// Build, validate, and serialize as pretty-printed JSON.
    pub fn to_json_pretty(self) -> Result<String, MetadataError> {
        let metadata = self.build_and_validate()?;
        serde_json::to_string_pretty(&metadata).map_err(|err| MetadataError::Parse(err.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        SpeculativeAcceptedPath, SpeculativeValueRef, SpeculativeVerification,
        SpeculativeVocabulary, parse_metadata, validate_metadata,
    };

    #[test]
    fn builder_generates_valid_self_contained_hybrid_quantized_edge_decoder() {
        let kv_contract = TensorContract::new(
            "float16",
            [
                dim_sym("batch"),
                dim_fixed(4),
                dim_sym("sequence"),
                dim_fixed(64),
            ],
        )
        .request_aligned(0);

        let full_kv = StateGroupBuilder::full_attention("bnsh")
            .aliasing(StateAliasing::Permitted)
            .reuse(true, false)
            .rollback_positions(8)
            .snapshot(true)
            .fork(true)
            .quantization(StateQuantizationContract {
                dtype: crate::StateQuantizationDType::Float8E4m3fn,
                group_size: NonZeroUsize::new(64),
                symmetric: true,
            })
            .kv_pair_templates(
                "decoder",
                LayerIndices::Explicit {
                    indices: vec![3, 7],
                },
                "past_key_values.{layer}.key",
                "present.{layer}.key",
                "past_key_values.{layer}.value",
                "present.{layer}.value",
                kv_contract.clone(),
                ShapeRecurrence::Invariant,
            )
            .build();

        let sliding_kv =
            StateGroupBuilder::sliding_attention("bnsh", NonZeroUsize::new(4096).unwrap(), 4)
                .aliasing(StateAliasing::Permitted)
                .reuse(true, true)
                .rollback_positions(8)
                .kv_pair_templates(
                    "decoder",
                    LayerIndices::Explicit {
                        indices: vec![0, 1, 2, 4, 5, 6],
                    },
                    "past_key_values.{layer}.key",
                    "present.{layer}.key",
                    "past_key_values.{layer}.value",
                    "present.{layer}.value",
                    kv_contract,
                    ShapeRecurrence::Invariant,
                )
                .build();

        let workflow = WorkflowBuilder::autoregressive_decoder(
            "model.onnx",
            "float16",
            [
                ("full_kv".to_string(), full_kv),
                ("sliding_kv".to_string(), sliding_kv),
            ],
        )
        .build()
        .expect("workflow builds");

        let yaml = MetadataBuilder::new()
            .hardware_requirements(HardwareRequirements {
                weight_memory_mb: Some(850.0),
                max_activation_memory_mb: Some(128.0),
                static_shapes_only: Some(true),
                required_dtypes: Some(vec!["float16".to_string()]),
                beneficial_dtypes: Some(vec!["float8_e4m3fn".to_string()]),
                ..Default::default()
            })
            .workflow(workflow)
            .to_yaml()
            .expect("validates and serializes to YAML");

        // Verify the serialized document is completely self-contained and round-trips cleanly.
        assert!(yaml.contains("schema_version: v1"), "{yaml}");
        assert!(yaml.contains("scope: invocation"), "{yaml}");
        assert!(yaml.contains("kind: sliding_attention"), "{yaml}");
        assert!(yaml.contains("window_size: 4096"), "{yaml}");
        assert!(yaml.contains("sink_tokens: 4"), "{yaml}");
        assert!(yaml.contains("symmetric: true"), "{yaml}");
        assert!(yaml.contains("static_shapes_only: true"), "{yaml}");

        let reparsed = parse_metadata(&yaml, Some("yaml")).expect("reparses cleanly");
        validate_metadata(&reparsed).expect("reparsed metadata validates");
        let abi = reparsed
            .decoder_io()
            .expect("recognizes canonical decoder ABI");
        assert_eq!(abi.kv_inputs.as_ref().map(Vec::len), Some(16));
        assert_eq!(abi.kv_outputs.as_ref().map(Vec::len), Some(16));
        let full_abi_group = abi
            .state_groups
            .iter()
            .find(|g| g.name == "full_kv")
            .expect("full_kv group in ABI");
        assert_eq!(
            full_abi_group.quantization,
            Some(StateQuantizationContract {
                dtype: crate::StateQuantizationDType::Float8E4m3fn,
                group_size: NonZeroUsize::new(64),
                symmetric: true,
            })
        );
        let wf = &reparsed.pipeline.as_ref().unwrap().workflow;
        assert_eq!(
            wf.components["decoder"]
                .contract
                .as_ref()
                .map(|c| c.id.as_str()),
            Some(crate::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT)
        );
        let WorkflowStep::Loop { steps, carried, .. } = &wf.steps[0] else {
            panic!("expected loop step");
        };
        let WorkflowStep::Invoke { inputs, .. } = &steps[0] else {
            panic!("expected decoder invoke");
        };
        assert_eq!(
            inputs.get("input_ids").map(String::as_str),
            Some("sequence")
        );
        assert!(
            carried
                .iter()
                .any(|c| c.cell == "sequence" && c.next == "step.token")
        );
        // Verify workflow -> DecoderAbi -> decoder_workflow round-trip preserves quantization.
        let rebuilt = crate::decoder_workflow::decoder_workflow(
            abi,
            ComponentImplementation::Onnx {
                artifact: "model.onnx".to_string(),
            },
            &crate::decoder_workflow::DecoderFacts::default(),
        )
        .expect("rebuilds canonical workflow from ABI");
        let rebuilt_full = &rebuilt.serving.as_ref().unwrap().state_service.groups["full_kv"];
        assert_eq!(rebuilt_full.quantization, full_abi_group.quantization);
    }

    #[test]
    fn minimal_state_quantization_parses_and_rejects_unknown_dtype() {
        let yaml = r#"
schema_version: v1
pipeline:
  workflow:
    inputs:
      request.input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
      request.max_iterations:
        contract: { dtype: int64, shape: [1] }
        role: { kind: runtime, version: "1.0", role: max_iterations }
        source: { kind: request }
        required: false
        default: 16
      package.sequence_capacity:
        contract: { dtype: int64, shape: [1] }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 256
      package.active:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: true
      package.done:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: false
      package.accepted_len:
        contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0
    outputs:
      tokens:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tokens
        stage: pre_adapter
    components:
      decoder:
        implementation: { kind: onnx, artifact: decoder.onnx }
        contract: { id: onnx-genai.autoregressive-decode, version: "1.0" }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            logits: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
          roles: { input_ids: token_ids, logits: logits }
      token_policy:
        implementation: { kind: binding }
        contract: { id: onnx-genai.token-policy, version: "1.0" }
        ports:
          inputs:
            logits: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            token: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
            active: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
            done: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
            accepted_len: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
    state:
      sequence:     { contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: request.input_ids, recurrence: { kind: bounded, axis: 1, max: package.sequence_capacity } }
      active:       { contract: { dtype: bool,  shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.active,       recurrence: { kind: invariant } }
      done:         { contract: { dtype: bool,  shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.done,         recurrence: { kind: invariant } }
      accepted_len: { contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.accepted_len, recurrence: { kind: invariant } }
    serving:
      active: active
      done: done
      accepted_len: accepted_len
      state_service:
        groups:
          kv:
            kind: full_attention
            sequence_axis: 2
            layout: bnsh
            quantization: { dtype: int8 }
            port_templates:
              decoder:
                - input: "k_in_{layer}"
                  output: "k_out_{layer}"
                  role: key
                  contract: { dtype: float16, shape: [batch, 2, sequence, 8], batch_layout: { kind: request_aligned, axis: 0 } }
                  recurrence: { kind: invariant }
                  layers: { kind: range, start: 0, count: 1 }
                - input: "v_in_{layer}"
                  output: "v_out_{layer}"
                  role: value
                  contract: { dtype: float16, shape: [batch, 2, sequence, 8], batch_layout: { kind: request_aligned, axis: 0 } }
                  recurrence: { kind: invariant }
                  layers: { kind: range, start: 0, count: 1 }
                - input: "k_f32_in_{layer}"
                  output: "k_f32_out_{layer}"
                  role: key
                  contract: { dtype: float32, shape: [batch, 2, sequence, 8], batch_layout: { kind: request_aligned, axis: 0 } }
                  recurrence: { kind: invariant }
                  layers: { kind: range, start: 1, count: 1 }
                - input: "v_f32_in_{layer}"
                  output: "v_f32_out_{layer}"
                  role: value
                  contract: { dtype: float32, shape: [batch, 2, sequence, 8], batch_layout: { kind: request_aligned, axis: 0 } }
                  recurrence: { kind: invariant }
                  layers: { kind: range, start: 1, count: 1 }
    steps:
      - kind: loop
        continue_when: active
        max_iterations: request.max_iterations
        termination: generation_eos
        carried:
          - { cell: sequence, next: step.token }
          - { cell: active, next: body.active }
          - { cell: done, next: body.done }
          - { cell: accepted_len, next: body.accepted_len }
        carried_groups: [kv]
        steps:
          - kind: invoke
            component: decoder
            inputs: { input_ids: sequence }
            outputs: { logits: step.logits }
            state_groups: [kv]
          - kind: invoke
            component: token_policy
            inputs: { logits: step.logits }
            outputs: { token: step.token, active: body.active, done: body.done, accepted_len: body.accepted_len }
          - kind: emit
            value: step.token
            when: active
            output: tokens
            mode: append
"#;
        let doc = parse_metadata(yaml, Some("yaml")).expect(
            "minimal quantization: { dtype: int8 } and mixed-dtype disjoint templates parse",
        );
        validate_metadata(&doc).expect("validates cleanly without seed collision");

        let json = serde_json::to_string(&doc).expect("serializes to JSON");
        let reparsed =
            parse_metadata(&json, Some("json")).expect("reparses minimal quantization JSON");
        validate_metadata(&reparsed).expect("reparsed JSON validates");

        let bad_dtype = yaml.replace(
            "quantization: { dtype: int8 }",
            "quantization: { dtype: nonsense }",
        );
        assert!(
            parse_metadata(&bad_dtype, Some("yaml")).is_err(),
            "unknown quantized storage dtype must be rejected"
        );
    }

    #[test]
    fn hardware_requirements_rejects_negative_and_nonfinite_memory() {
        let mut meta = MetadataBuilder::new()
            .hardware_requirements(HardwareRequirements {
                weight_memory_mb: Some(-1.0),
                ..Default::default()
            })
            .build()
            .expect("builds");
        let err = validate_metadata(&meta).expect_err("negative weight_memory_mb must fail");
        assert!(
            err.iter().any(|e| e.contains("weight_memory_mb")),
            "{err:?}"
        );

        meta.hardware_requirements
            .as_mut()
            .unwrap()
            .weight_memory_mb = Some(f32::NAN);
        let err = validate_metadata(&meta).expect_err("NaN weight_memory_mb must fail");
        assert!(
            err.iter().any(|e| e.contains("weight_memory_mb")),
            "{err:?}"
        );
    }

    #[test]
    fn builder_generates_valid_single_component_encoder_package() {
        let input_ids = TensorContract::new("int64", [dim_sym("batch"), dim_sym("sequence")])
            .request_aligned(0);
        let embeddings = TensorContract::new(
            "float32",
            [dim_sym("batch"), dim_sym("sequence"), dim_fixed(768)],
        )
        .request_aligned(0);

        let workflow = WorkflowBuilder::single_onnx_component(
            "encoder",
            "encoder.onnx",
            [(
                "input_ids".to_string(),
                WorkflowInput {
                    contract: input_ids,
                    role: SemanticInputRole::Runtime {
                        version: "1.0".to_string(),
                        role: RuntimeInputRole::PromptTokens,
                    },
                    source: WorkflowInputSource::Request,
                    required: true,
                    default: None,
                    present_as: None,
                    externally_suppliable: false,
                    prompt_template: None,
                },
            )],
            [(
                "embeddings".to_string(),
                WorkflowOutput {
                    contract: embeddings,
                    role: WorkflowOutputRole::Tensor,
                    family: WorkflowOutputFamily::Materialized,
                    value_range: None,
                    stage: OutputStage::PreAdapter,
                    media: None,
                },
            )],
        )
        .build()
        .expect("encoder workflow builds");

        let json = MetadataBuilder::new()
            .workflow(workflow)
            .to_json_pretty()
            .expect("encoder validates and serializes to JSON");
        let reparsed = parse_metadata(&json, Some("json")).expect("reparses JSON");
        validate_metadata(&reparsed).expect("validates reparsed encoder");
    }

    #[test]
    fn sliding_attention_rejects_sink_tokens_ge_window_size_and_mismatched_kind() {
        let kv_contract = TensorContract::new(
            "float16",
            [dim_sym("batch"), dim_fixed(2), dim_sym("seq"), dim_fixed(8)],
        )
        .request_aligned(0);
        let bad_sliding =
            StateGroupBuilder::sliding_attention("bnsh", NonZeroUsize::new(64).unwrap(), 64)
                .kv_pair_templates(
                    "decoder",
                    LayerIndices::Range { start: 0, count: 1 },
                    "k_in_{layer}",
                    "k_out_{layer}",
                    "v_in_{layer}",
                    "v_out_{layer}",
                    kv_contract.clone(),
                    ShapeRecurrence::Invariant,
                )
                .build();
        let workflow = WorkflowBuilder::autoregressive_decoder(
            "model.onnx",
            "float16",
            [("sliding".to_string(), bad_sliding)],
        )
        .build()
        .expect("expands");
        let err = MetadataBuilder::new()
            .workflow(workflow)
            .build_and_validate()
            .expect_err("sink_tokens == window_size must fail validation");
        assert!(err.to_string().contains("sink_tokens"), "{err}");

        // Mismatched properties on FullAttention must fail closed.
        let mut bad_full = StateGroupBuilder::full_attention("bnsh")
            .kv_pair_templates(
                "decoder",
                LayerIndices::Range { start: 0, count: 1 },
                "k_in_{layer}",
                "k_out_{layer}",
                "v_in_{layer}",
                "v_out_{layer}",
                kv_contract,
                ShapeRecurrence::Invariant,
            )
            .build();
        bad_full.properties = Some(StateGroupProperties::SlidingAttention {
            window_size: NonZeroUsize::new(64).unwrap(),
            sink_tokens: 0,
        });
        let workflow = WorkflowBuilder::autoregressive_decoder(
            "model.onnx",
            "float16",
            [("full".to_string(), bad_full)],
        )
        .build()
        .expect("expands");
        let err = MetadataBuilder::new()
            .workflow(workflow)
            .build_and_validate()
            .expect_err("SlidingAttention properties on FullAttention must fail closed");
        assert!(err.to_string().contains("incompatible properties"), "{err}");
    }

    #[test]
    fn builder_generates_valid_speculative_proposer_verifier_package() {
        let prompt = TensorContract::new("int64", [dim_sym("batch"), dim_sym("sequence")])
            .request_aligned(0);
        let proposal = TensorContract::new("int64", [dim_sym("batch"), dim_sym("proposal")])
            .request_aligned(0);
        let accepted = TensorContract::new("int64", [dim_sym("batch"), dim_sym("accepted")])
            .request_aligned(0);

        let workflow = WorkflowBuilder::new()
            .runtime_input(
                "request.input_ids",
                RuntimeInputRole::PromptTokens,
                prompt.clone(),
            )
            .output("tokens", WorkflowOutputRole::Tokens, accepted.clone())
            .onnx_component(
                "proposer",
                "proposer.onnx",
                ComponentPorts {
                    inputs: BTreeMap::from([("input_ids".to_string(), prompt.clone())]),
                    outputs: BTreeMap::from([("draft_tokens".to_string(), proposal.clone())]),
                    roles: BTreeMap::from([("input_ids".to_string(), PortRole::TokenIds)]),
                },
            )
            .onnx_component(
                "verifier",
                "verifier.onnx",
                ComponentPorts {
                    inputs: BTreeMap::from([
                        ("prompt_tokens".to_string(), prompt),
                        ("draft_tokens".to_string(), proposal),
                    ]),
                    outputs: BTreeMap::from([("accepted_tokens".to_string(), accepted)]),
                    roles: BTreeMap::new(),
                },
            )
            .invoke(
                "proposer",
                BTreeMap::from([("input_ids".to_string(), "request.input_ids".to_string())]),
                BTreeMap::from([("draft_tokens".to_string(), "draft.tokens".to_string())]),
            )
            .invoke(
                "verifier",
                BTreeMap::from([
                    ("prompt_tokens".to_string(), "request.input_ids".to_string()),
                    ("draft_tokens".to_string(), "draft.tokens".to_string()),
                ]),
                BTreeMap::from([("accepted_tokens".to_string(), "verified.tokens".to_string())]),
            )
            .emit("tokens", "verified.tokens", WorkflowEmitMode::Replace)
            .build()
            .expect("speculative workflow builds");

        let yaml = MetadataBuilder::new()
            .workflow(workflow)
            .speculative(SpeculativeContract {
                identity: crate::extensions::SPECULATIVE_V1.identity.to_string(),
                version: crate::extensions::SPECULATIVE_V1.version.to_string(),
                proposer: "proposer".to_string(),
                target: "verifier".to_string(),
                proposal_execution: Default::default(),
                port_bindings: BTreeMap::new(),
                target_port_bindings: BTreeMap::new(),
                shared_state: BTreeSet::new(),
                shared_weights: BTreeSet::new(),
                vocabulary: SpeculativeVocabulary::Identical,
                max_proposal_width: 4,
                distribution_preserving: true,
                verification: SpeculativeVerification {
                    target_output: SpeculativeValueRef {
                        component: "verifier".to_string(),
                        output: "accepted_tokens".to_string(),
                    },
                    accepted_path: SpeculativeAcceptedPath::Component {
                        value: SpeculativeValueRef {
                            component: "verifier".to_string(),
                            output: "accepted_tokens".to_string(),
                        },
                    },
                    probabilities: None,
                },
                rollback_state: BTreeSet::new(),
            })
            .to_yaml()
            .expect("speculative package validates and serializes");
        let reparsed = parse_metadata(&yaml, Some("yaml")).expect("reparses");
        validate_metadata(&reparsed).expect("validates");
    }

    #[test]
    fn builder_generates_valid_hybrid_recurrent_ssm_and_sliding_decoder() {
        let kv_contract = TensorContract::new(
            "float16",
            [
                dim_sym("batch"),
                dim_fixed(4),
                dim_sym("seq"),
                dim_fixed(64),
            ],
        )
        .request_aligned(0);
        let ssm_contract = TensorContract::new(
            "float32",
            [
                dim_sym("batch"),
                dim_fixed(16),
                dim_fixed(64),
                dim_fixed(64),
            ],
        )
        .request_aligned(0);

        let sliding =
            StateGroupBuilder::sliding_attention("bnsh", NonZeroUsize::new(2048).unwrap(), 4)
                .aliasing(StateAliasing::Permitted)
                .rollback_positions(4)
                .snapshot(true)
                .cascade("ssm_state")
                .kv_pair_templates(
                    "decoder",
                    LayerIndices::Explicit {
                        indices: vec![0, 2],
                    },
                    "past_key.{layer}",
                    "present_key.{layer}",
                    "past_value.{layer}",
                    "present_value.{layer}",
                    kv_contract,
                    ShapeRecurrence::Invariant,
                )
                .build();

        let ssm = StateGroupBuilder::recurrent("bnhw")
            .aliasing(StateAliasing::Permitted)
            .rollback_positions(4)
            .snapshot(true)
            .cascade("sliding_kv")
            .port_template(
                "decoder",
                StatePortTemplate {
                    input: "ssm_in.{layer}".to_string(),
                    output: Some("ssm_out.{layer}".to_string()),
                    contract: ssm_contract,
                    initializer: None,
                    recurrence: ShapeRecurrence::Invariant,
                    scope: WorkflowStateScope::Invocation,
                    release_boundary: StateReleaseBoundary::Invocation,
                    access: StatePortAccess::ReadWrite,
                    role: None,
                    layers: LayerIndices::Explicit {
                        indices: vec![1, 3],
                    },
                },
            )
            .build();

        let workflow = WorkflowBuilder::autoregressive_decoder(
            "hybrid.onnx",
            "float16",
            [
                ("sliding_kv".to_string(), sliding),
                ("ssm_state".to_string(), ssm),
            ],
        )
        .build()
        .expect("hybrid workflow builds");

        let yaml = MetadataBuilder::new()
            .graph_weights(
                "hybrid.onnx",
                vec![KeyedWeightFileSpec {
                    path: "weights/hybrid.gguf".to_string(),
                    format: crate::KeyedWeightFormat::Gguf,
                    renames: BTreeMap::new(),
                }],
            )
            .workflow(workflow)
            .to_yaml()
            .expect("hybrid SSM+sliding workflow validates");
        let reparsed = parse_metadata(&yaml, Some("yaml")).expect("reparses");
        validate_metadata(&reparsed).expect("validates");
    }

    #[test]
    fn builder_generates_valid_multimodal_audio_and_vision_package() {
        let prompt =
            TensorContract::new("int64", [dim_sym("batch"), dim_sym("seq")]).request_aligned(0);
        let image = TensorContract::new(
            "float32",
            [
                dim_sym("batch"),
                dim_fixed(3),
                dim_fixed(224),
                dim_fixed(224),
            ],
        )
        .request_aligned(0);
        let wav = TensorContract::new("uint8", [dim_any()]);

        let workflow = WorkflowBuilder::new()
            .runtime_input(
                "request.input_ids",
                RuntimeInputRole::PromptTokens,
                prompt.clone(),
            )
            .runtime_input("request.image", RuntimeInputRole::Media, image.clone())
            .media_output(
                "speech",
                WorkflowOutputRole::Audio,
                OutputStage::PostAdapter,
                wav.clone(),
                MediaOutputContract {
                    container: crate::MediaContainer::Wav,
                    encoding: crate::MediaEncoding::PcmS16Le,
                    sample_rate_hz: Some(24_000),
                    source_sample_rate_hz: None,
                    channels: Some(1),
                    delivery: crate::MediaDelivery::Buffered,
                },
            )
            .onnx_component(
                "omni",
                "omni.onnx",
                ComponentPorts {
                    inputs: BTreeMap::from([
                        ("input_ids".to_string(), prompt),
                        ("pixel_values".to_string(), image),
                    ]),
                    outputs: BTreeMap::from([("wav_bytes".to_string(), wav)]),
                    roles: BTreeMap::new(),
                },
            )
            .invoke(
                "omni",
                BTreeMap::from([
                    ("input_ids".to_string(), "request.input_ids".to_string()),
                    ("pixel_values".to_string(), "request.image".to_string()),
                ]),
                BTreeMap::from([("wav_bytes".to_string(), "out.wav".to_string())]),
            )
            .emit("speech", "out.wav", WorkflowEmitMode::Replace)
            .build()
            .expect("multimodal workflow builds");

        let yaml = MetadataBuilder::new()
            .workflow(workflow)
            .to_yaml()
            .expect("multimodal package validates");
        let reparsed = parse_metadata(&yaml, Some("yaml")).expect("reparses");
        validate_metadata(&reparsed).expect("validates");
    }

    #[test]
    fn authoring_guide_complete_yaml_examples_parse_and_validate() {
        let guide = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../docs/genai/AUTHORING_GUIDE.md"),
        )
        .expect("read docs/genai/AUTHORING_GUIDE.md")
        .replace("\r\n", "\n");
        let mut checked = 0usize;
        let mut rest = guide.as_str();
        while let Some(start) = rest.find("```yaml\n") {
            let after = &rest[start + "```yaml\n".len()..];
            let end = after.find("\n```").expect("closing yaml fence");
            let block = &after[..end];
            rest = &after[end + 4..];
            if block.contains("schema_version:") {
                let doc = parse_metadata(block, Some("yaml")).unwrap_or_else(|e| {
                    panic!("AUTHORING_GUIDE example failed to parse: {e}\n{block}")
                });
                validate_metadata(&doc).unwrap_or_else(|e| {
                    panic!("AUTHORING_GUIDE example failed validation: {e:?}\n{block}")
                });
                checked += 1;
            }
        }
        assert!(
            checked >= 2,
            "expected at least 2 complete YAML examples in AUTHORING_GUIDE.md, found {checked}"
        );
    }
}
