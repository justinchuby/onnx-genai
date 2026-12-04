use onnx_genai_metadata::{InferenceMetadata, SpeculativeProposalExecution, validate_metadata};

fn fixture(name: &str) -> InferenceMetadata {
    let path = format!("tests/fixtures/canonical_speculation/{name}.yaml");
    serde_yaml::from_str(
        &std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("failed to read {path}: {error}")),
    )
    .unwrap_or_else(|error| panic!("{path} did not parse: {error}"))
}

#[test]
fn candidate_tree_fixtures_declare_distinct_greedy_and_sampling_contracts() {
    let greedy = fixture("greedy_tree");
    validate_metadata(&greedy).expect("greedy tree fixture must validate");
    let error = greedy
        .speculative
        .as_ref()
        .expect("speculative contract")
        .admit_sampling()
        .expect_err("greedy fixture intentionally has no probability contract");
    assert!(
        error.contains("probabilities is absent") && error.contains("greedy verification"),
        "{error}"
    );

    let sampling = fixture("sampling_tree");
    validate_metadata(&sampling).expect("sampling tree fixture must validate");
    sampling
        .speculative
        .as_ref()
        .expect("speculative contract")
        .admit_sampling()
        .expect("proposal and target probabilities admit exact sampling");
}

#[test]
fn canonical_speculation_requires_the_post_output_protocol_schema_version() {
    let mut metadata = fixture("greedy_tree");
    metadata.schema_version = Some("v1.5".to_string());
    let errors =
        validate_metadata(&metadata).expect_err("v1.5 readers predate canonical speculation");
    assert!(
        errors.iter().any(|error| {
            error.contains("workflow-native canonical speculation")
                && error.contains("schema version v1.6")
                && error.contains("declare schema_version 'v1.6'")
        }),
        "{errors:#?}"
    );
}

#[test]
fn unknown_canonical_contract_versions_fail_before_execution() {
    let mut metadata = fixture("greedy_tree");
    metadata
        .speculative
        .as_mut()
        .expect("speculative contract")
        .version = "2".to_string();
    let errors = validate_metadata(&metadata).expect_err("unknown version must fail closed");
    assert!(
        errors
            .iter()
            .any(|error| error.contains("speculative.version '2'")),
        "{errors:#?}"
    );
}

#[test]
fn mtp_uses_declared_target_ports_and_immutable_weight_owners() {
    let document =
        std::fs::read_to_string("../../tests/fixtures/tiny-mtp-full/inference_metadata.yaml")
            .expect("read reduced canonical MTP fixture");
    let mut metadata: InferenceMetadata =
        serde_yaml::from_str(&document).expect("reduced canonical MTP fixture parses");
    validate_metadata(&metadata).expect("reduced MTP fixture validates");

    let speculative = metadata.speculative.as_mut().expect("MTP contract");
    let SpeculativeProposalExecution::Mtp { target_hidden, .. } =
        &mut speculative.proposal_execution
    else {
        panic!("fixture must use the generic MTP proposal form");
    };
    target_hidden.output = "inferred_hidden_output".to_string();
    let errors = validate_metadata(&metadata).expect_err("a hidden output cannot be guessed");
    assert!(
        errors.iter().any(|error| {
            error.contains("target_hidden") && error.contains("inferred_hidden_output")
        }),
        "{errors:#?}"
    );
}

#[test]
fn mtp_kernel_lifetime_omission_preserves_each_original_state_contract() {
    use onnx_genai_metadata::{MtpKernelStateLifetime, MtpProposalState};
    assert_eq!(
        MtpProposalState::ProposalLocal.default_kernel_state_lifetime(),
        MtpKernelStateLifetime::ProposalLocal
    );
    assert_eq!(
        MtpProposalState::AcceptedPrefix {
            recurrent: Vec::new(),
            conditioning: None,
        }
        .default_kernel_state_lifetime(),
        MtpKernelStateLifetime::AcceptedPrefix
    );
    let metadata: InferenceMetadata = serde_yaml::from_str(
        &std::fs::read_to_string("../../tests/fixtures/tiny-mtp-full/inference_metadata.yaml")
            .expect("read real MTP metadata"),
    )
    .expect("parse real MTP metadata");
    let serialized = serde_json::to_value(
        &metadata
            .speculative
            .expect("MTP declaration")
            .proposal_execution,
    )
    .expect("serialize default MTP proposal metadata");
    assert!(serialized.get("kernel_state_lifetime").is_none());
    let mut explicit = serialized;
    explicit["kernel_state_lifetime"] = serde_json::json!("session_retained");
    let decoded: SpeculativeProposalExecution =
        serde_json::from_value(explicit).expect("explicit independent kernel lifetime parses");
    let SpeculativeProposalExecution::Mtp {
        state,
        kernel_state_lifetime,
        ..
    } = decoded
    else {
        panic!("MTP fixture must remain MTP")
    };
    assert_eq!(state, MtpProposalState::ProposalLocal);
    assert_eq!(
        kernel_state_lifetime,
        Some(MtpKernelStateLifetime::SessionRetained)
    );
}

fn accepted_mtp_contract() -> InferenceMetadata {
    use onnx_genai_metadata::{MtpProposalState, SpeculativeRecurrenceBinding};
    let mut metadata: InferenceMetadata = serde_yaml::from_str(
        &std::fs::read_to_string("../../tests/fixtures/tiny-mtp-full/inference_metadata.yaml")
            .expect("read actual MTP metadata"),
    )
    .expect("parse actual MTP metadata");
    let workflow = &mut metadata.pipeline.as_mut().expect("workflow").workflow;
    for (state, source) in [
        ("mtp_cache.key", "decoder_kv.0000"),
        ("mtp_cache.value", "decoder_kv.0001"),
    ] {
        workflow
            .state
            .insert(state.into(), workflow.state[source].clone());
    }
    let group = workflow
        .serving
        .as_mut()
        .expect("serving")
        .state_service
        .groups
        .get_mut("decoder_kv")
        .expect("actual cache group");
    let aliases = [
        ("mtp_cache.key", "decoder_kv.0000"),
        ("mtp_cache.value", "decoder_kv.0001"),
    ]
    .into_iter()
    .map(|(state, source)| (state.into(), group.ports["decoder"][source].clone()))
    .collect();
    group.ports.insert("mtp".into(), aliases);
    let speculative = metadata.speculative.as_mut().expect("MTP declaration");
    speculative
        .rollback_state
        .extend(["mtp_cache.key".into(), "mtp_cache.value".into()]);
    let SpeculativeProposalExecution::Mtp { state, .. } = &mut speculative.proposal_execution
    else {
        panic!("actual fixture declares MTP");
    };
    *state = MtpProposalState::AcceptedPrefix {
        conditioning: None,
        recurrent: vec![
            SpeculativeRecurrenceBinding {
                state: "mtp_cache.key".into(),
                input: "past_key_values.0.key".into(),
                output: "present.0.key".into(),
            },
            SpeculativeRecurrenceBinding {
                state: "mtp_cache.value".into(),
                input: "past_key_values.0.value".into(),
                output: "present.0.value".into(),
            },
        ],
    };
    metadata
}

#[test]
fn mtp_accepted_prefix_requires_real_read_write_state_alias() {
    let metadata = accepted_mtp_contract();
    validate_metadata(&metadata).expect("accepted MTP metadata resolves a real state-service transition; execution capability is separate");
    let mut readonly = metadata.clone();
    readonly
        .pipeline
        .as_mut()
        .unwrap()
        .workflow
        .serving
        .as_mut()
        .unwrap()
        .state_service
        .groups
        .get_mut("decoder_kv")
        .unwrap()
        .ports
        .get_mut("mtp")
        .unwrap()
        .get_mut("mtp_cache.key")
        .unwrap()
        .access = onnx_genai_metadata::StatePortAccess::ReadOnly;
    let errors =
        validate_metadata(&readonly).expect_err("a read-only alias cannot carry MTP recurrence");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("MTP accepted-prefix") && e.contains("read_only")),
        "{errors:#?}"
    );
}

#[test]
fn mtp_accepted_prefix_rejects_missing_and_mismatched_alias_before_execution() {
    let mut missing = accepted_mtp_contract();
    missing
        .pipeline
        .as_mut()
        .unwrap()
        .workflow
        .serving
        .as_mut()
        .unwrap()
        .state_service
        .groups
        .get_mut("decoder_kv")
        .unwrap()
        .ports
        .remove("mtp");
    let errors = validate_metadata(&missing).expect_err("unowned recurrence must be rejected");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("MTP accepted-prefix") && e.contains("no state-service alias")),
        "{errors:#?}"
    );
    let mut mismatch = accepted_mtp_contract();
    let SpeculativeProposalExecution::Mtp {
        state: onnx_genai_metadata::MtpProposalState::AcceptedPrefix { recurrent, .. },
        ..
    } = &mut mismatch.speculative.as_mut().unwrap().proposal_execution
    else {
        panic!("accepted fixture")
    };
    recurrent[0].input = "hidden_states".into();
    let errors = validate_metadata(&mismatch)
        .expect_err("an existing but different input cannot replace the declared state transition");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("MTP accepted-prefix") && e.contains("alias names input")),
        "{errors:#?}"
    );
}

#[test]
fn mtp_accepted_prefix_rejects_unknown_and_duplicate_state_inventory() {
    for duplicate in [false, true] {
        let mut metadata = accepted_mtp_contract();
        let SpeculativeProposalExecution::Mtp {
            state: onnx_genai_metadata::MtpProposalState::AcceptedPrefix { recurrent, .. },
            ..
        } = &mut metadata.speculative.as_mut().unwrap().proposal_execution
        else {
            panic!("accepted fixture")
        };
        let expected = if duplicate {
            recurrent.push(recurrent[0].clone());
            "repeats recurrent state"
        } else {
            recurrent[0].state = "absent_mtp_cell".into();
            "unknown recurrent state"
        };
        let errors = validate_metadata(&metadata)
            .expect_err("every MTP transition owns one actual state cell");
        assert!(
            errors
                .iter()
                .any(|e| e.contains("MTP accepted-prefix") && e.contains(expected)),
            "{errors:#?}"
        );
    }
}

fn accepted_conditioning_contract() -> InferenceMetadata {
    use onnx_genai_metadata::{
        MtpProposalState, ShapeRecurrence, SpeculativeRecurrenceBinding, StateKind, StateUpdate,
    };
    let mut metadata = accepted_mtp_contract();
    metadata.schema_version = Some("v1.24".into());
    let workflow = &mut metadata.pipeline.as_mut().unwrap().workflow;
    workflow.publication_mode = onnx_genai_metadata::WorkflowPublicationMode::CommitOnly;
    workflow.publication_mode_authored = true;
    let contract = workflow.components["mtp"].ports.inputs["hidden_states"].clone();
    let mut cell = workflow.state["mtp_cache.key"].clone();
    cell.contract = contract.clone();
    cell.recurrence = ShapeRecurrence::Invariant;
    cell.initializer = "mtp.conditioning.seed".into();
    cell.service_group = Some("mtp_conditioning".into());
    workflow.state.insert("mtp.conditioning".into(), cell);
    workflow.inputs.insert("mtp.conditioning.seed".into(), serde_json::from_value(serde_json::json!({
        "contract": contract, "role": {"kind":"opaque"}, "source":{"kind":"literal"}, "default":0.0,
    })).unwrap());
    let mut group = workflow.serving.as_ref().unwrap().state_service.groups["decoder_kv"].clone();
    let mut alias = group.ports["mtp"]["mtp_cache.key"].clone();
    alias.input = "hidden_states".into();
    alias.output = Some("mtp_hidden".into());
    alias.role = None;
    alias.layer = None;
    group.kind = StateKind::Recurrent;
    group.sequence_axis = None;
    group.layout = "BSH".into();
    group.logical_lengths = None;
    group.total_length = None;
    group.update = Some(StateUpdate::Replace);
    group.reuse = Default::default();
    group.ports = std::collections::BTreeMap::from([(
        "mtp".into(),
        std::collections::BTreeMap::from([("mtp.conditioning".into(), alias)]),
    )]);
    workflow
        .serving
        .as_mut()
        .unwrap()
        .state_service
        .groups
        .insert("mtp_conditioning".into(), group);
    let speculative = metadata.speculative.as_mut().unwrap();
    speculative.rollback_state.insert("mtp.conditioning".into());
    let SpeculativeProposalExecution::Mtp {
        state:
            MtpProposalState::AcceptedPrefix {
                recurrent,
                conditioning,
            },
        ..
    } = &mut speculative.proposal_execution
    else {
        panic!("accepted MTP fixture")
    };
    recurrent.push(SpeculativeRecurrenceBinding {
        state: "mtp.conditioning".into(),
        input: "hidden_states".into(),
        output: "mtp_hidden".into(),
    });
    *conditioning = Some(serde_json::from_value(serde_json::json!({"state":"mtp.conditioning", "initialization":"target_hidden_on_cold_or_reset"})).unwrap());
    metadata
}

#[test]
fn mtp_conditioning_requires_one_explicit_cold_reset_seed_owner() {
    use onnx_genai_metadata::MtpProposalState;
    let explicit = accepted_conditioning_contract();
    validate_metadata(&explicit).expect("one conditioning owner with explicit seed event is complete metadata; execution gate remains separate");
    let mut wrong_owner = explicit.clone();
    let SpeculativeProposalExecution::Mtp {
        state:
            MtpProposalState::AcceptedPrefix {
                conditioning: Some(conditioning),
                ..
            },
        ..
    } = &mut wrong_owner.speculative.as_mut().unwrap().proposal_execution
    else {
        panic!("explicit conditioning fixture")
    };
    conditioning.state = "mtp_cache.key".into();
    let errors = validate_metadata(&wrong_owner)
        .expect_err("a real unrelated KV cell must not replace the target-hidden recurrence owner");
    assert!(
        errors
            .iter()
            .any(|error| error.contains("unique recurrent owner of target_hidden_input")),
        "{errors:#?}"
    );
    let mut absent = explicit.clone();
    let SpeculativeProposalExecution::Mtp {
        state: MtpProposalState::AcceptedPrefix { conditioning, .. },
        ..
    } = &mut absent.speculative.as_mut().unwrap().proposal_execution
    else {
        panic!("accepted fixture")
    };
    *conditioning = None;
    let errors =
        validate_metadata(&absent).expect_err("literal and target seed cannot win by field order");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("requires explicit conditioning.state")),
        "{errors:#?}"
    );
    let mut unrelated = accepted_mtp_contract();
    let SpeculativeProposalExecution::Mtp {
        state: MtpProposalState::AcceptedPrefix { conditioning, .. },
        ..
    } = &mut unrelated.speculative.as_mut().unwrap().proposal_execution
    else {
        panic!("accepted fixture")
    };
    *conditioning = Some(serde_json::from_value(serde_json::json!({"state":"mtp_cache.key", "initialization":"target_hidden_on_cold_or_reset"})).unwrap());
    let errors = validate_metadata(&unrelated)
        .expect_err("KV-only state cannot imply conditioning retention");
    assert!(
        errors
            .iter()
            .any(|e| e.contains("no recurrent target_hidden_input owner")),
        "{errors:#?}"
    );
}

#[test]
fn mtp_conditioning_is_gated_at_v124_in_typed_model_and_pipeline_loaders() {
    use onnx_genai_metadata::{
        load_metadata, load_pipeline_spec, parse_metadata, parse_metadata_json,
    };
    let mut explicit = accepted_conditioning_contract();
    assert_eq!(explicit.schema_version.as_deref(), Some("v1.24"));
    validate_metadata(&explicit).expect("new explicit conditioning fixture declares v1.24");
    explicit.schema_version = Some("v1.23".into());
    let errors = validate_metadata(&explicit)
        .expect_err("typed construction cannot bypass the feature floor");
    assert!(
        errors.iter().any(|error| error
            .contains("speculative.proposal_execution.state.conditioning")
            && error.contains("minimum schema version v1.24")),
        "{errors:#?}"
    );
    validate_metadata(&accepted_mtp_contract())
        .expect("KV-only metadata without the new policy retains its original minimum version");
    // Structurally complete source exercises every preparse entry point. The
    // full reference/owner semantics are independently pinned above; parsing
    // must reject the old header before any typed consumer can ignore it.
    let source =
        std::fs::read_to_string("../../tests/fixtures/tiny-mtp-full/inference_metadata.yaml")
            .unwrap();
    let mut document: serde_json::Value = serde_yaml::from_str(&source).unwrap();
    document["speculative"] = serde_json::to_value(explicit.speculative.as_ref().unwrap()).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("inference_metadata.json");
    for version in [None, Some("v1"), Some("v1.23")] {
        if let Some(version) = version {
            document["schema_version"] = serde_json::json!(version);
        } else {
            document.as_object_mut().unwrap().remove("schema_version");
        }
        let json = serde_json::to_string(&document).unwrap();
        let yaml = serde_yaml::to_string(&document).unwrap();
        std::fs::write(&file, &json).unwrap();
        for error in [
            parse_metadata(&json, Some("json")).unwrap_err().to_string(),
            parse_metadata(&yaml, Some("yaml")).unwrap_err().to_string(),
            parse_metadata_json(&document).unwrap_err().to_string(),
            load_metadata(&file).unwrap_err().to_string(),
            load_pipeline_spec(&file).unwrap_err().to_string(),
        ] {
            assert!(
                error.contains("speculative.proposal_execution.state.conditioning")
                    && error.contains("minimum schema version v1.24"),
                "{version:?}: {error}"
            );
        }
    }
    document["schema_version"] = serde_json::json!("v1.24");
    document["pipeline"]["workflow"]["publication_mode"] = serde_json::json!("commit_only");
    let parsed = parse_metadata_json(&document)
        .expect("v1.24 understands the explicit serialized conditioning field");
    assert!(matches!(
        &parsed.speculative.unwrap().proposal_execution,
        SpeculativeProposalExecution::Mtp {
            state: onnx_genai_metadata::MtpProposalState::AcceptedPrefix {
                conditioning: Some(_),
                ..
            },
            ..
        }
    ));
    std::fs::write(&file, serde_json::to_vec(&document).unwrap()).unwrap();
    load_metadata(&file).expect("v1.24 model source parses");
    load_pipeline_spec(&file).expect("v1.24 pipeline source passes its feature floor");
}
