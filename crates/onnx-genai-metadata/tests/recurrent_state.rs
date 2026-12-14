//! Fixed-size recurrent state uses one generic replacement discipline.

use onnx_genai_metadata::{
    InferenceMetadata, StateAliasing, StateKind, StatePortAccess, StatePortAlias, StateUpdate,
    schema::StateGroupContract, state_plan::resolve_state_plan, validate_metadata,
};

#[test]
fn resolved_recurrent_group_preserves_seed_and_graph_abi() {
    let metadata: InferenceMetadata = serde_yaml::from_str(include_str!(
        "../../../examples/inference_metadata/catalogue/16-linear-attention-recurrent.yaml"
    ))
    .expect("metadata parses");
    validate_metadata(&metadata).expect("catalogue workflow validates");
    let mut workflow = metadata.pipeline.unwrap().workflow;
    let plan = resolve_state_plan(&workflow);
    let group = plan.group("linear_accumulator").unwrap();
    assert_eq!(group.update, StateUpdate::Replace);
    assert!(group.coordinate.is_none());
    assert!(group.logical_lengths.is_none());
    assert!(group.checkpoint.is_none());
    assert_eq!(
        group.members["linear_accumulator"].seed.binding,
        "request.linear_accumulator"
    );
    let port = &group.ports["model"]["linear_accumulator"];
    assert_eq!(port.successor(), Some("next_accumulator"));

    // Even an artifact that exposes a present output cannot write through a
    // borrowed input. Inspect the projection independently of fixture validity.
    let declaration = workflow
        .serving
        .as_mut()
        .unwrap()
        .state_service
        .groups
        .get_mut("linear_accumulator")
        .unwrap();
    declaration.aliasing = StateAliasing::Required;
    declaration
        .ports
        .get_mut("model")
        .unwrap()
        .get_mut("linear_accumulator")
        .unwrap()
        .access = StatePortAccess::ReadOnly;
    let plan = resolve_state_plan(&workflow);
    let port = &plan.group("linear_accumulator").unwrap().ports["model"]["linear_accumulator"];
    assert_eq!(port.port.output.as_deref(), Some("next_accumulator"));
    assert_eq!(port.successor(), None);
    assert_eq!(port.aliasing, StateAliasing::Forbidden);
}

#[test]
fn recurrent_replace_group_needs_no_sequence_axis() {
    let yaml = r#"
kind: recurrent
layout: bhd
update:
  kind: replace
"#;
    let group: StateGroupContract = serde_yaml::from_str(yaml).expect("state group parses");
    assert_eq!(group.kind, StateKind::Recurrent);
    assert_eq!(group.sequence_axis, None);
    assert_eq!(group.update, Some(StateUpdate::Replace));

    let round_trip = serde_yaml::to_string(&group).expect("state group serializes");
    assert!(round_trip.contains("kind: recurrent"));
    assert!(round_trip.contains("kind: replace"));
    assert!(!round_trip.contains("sequence_axis"));
}

#[test]
fn sequence_state_keeps_an_explicit_axis() {
    let yaml = r#"
kind: sliding_attention
sequence_axis: 2
layout: bnsh
update:
  kind: append
"#;
    let group: StateGroupContract = serde_yaml::from_str(yaml).expect("state group parses");
    assert_eq!(group.sequence_axis, Some(2));
    assert_eq!(group.update, Some(StateUpdate::Append));
}

#[test]
fn replace_state_rejects_a_sequence_axis() {
    let mut metadata: InferenceMetadata = serde_yaml::from_str(include_str!(
        "../../../examples/inference_metadata/catalogue/16-linear-attention-recurrent.yaml"
    ))
    .expect("metadata parses");
    metadata
        .pipeline
        .as_mut()
        .expect("catalogue entry has a pipeline")
        .workflow
        .serving
        .as_mut()
        .expect("catalogue entry has serving")
        .state_service
        .groups
        .get_mut("linear_accumulator")
        .expect("catalogue entry has linear accumulator state")
        .sequence_axis = Some(2);

    let errors = validate_metadata(&metadata).expect_err("replace state with an axis is invalid");
    assert!(
        errors
            .iter()
            .any(|error| error.contains("replace") && error.contains("sequence_axis")),
        "unexpected validation errors: {errors:?}"
    );
}

#[test]
fn state_alias_access_is_explicit_and_backward_compatible() {
    let writer: StatePortAlias = serde_yaml::from_str("input: past_key\noutput: present_key\n")
        .expect("default writer alias parses");
    assert_eq!(writer.access, StatePortAccess::ReadWrite);

    let reader: StatePortAlias =
        serde_yaml::from_str("input: past_key\noutput: present_key\naccess: read_only\n")
            .expect("read-only alias parses");
    assert_eq!(reader.access, StatePortAccess::ReadOnly);
    assert!(
        serde_yaml::to_string(&reader)
            .expect("read-only alias serializes")
            .contains("access: read_only")
    );
}

#[test]
fn read_only_borrow_may_omit_its_output() {
    // A pure borrowed-state reader (e.g. a shared-KV drafter that consumes
    // another decoder's cache and advances nothing) exposes no present output,
    // so a read-only alias may omit `output` entirely.
    let reader: StatePortAlias =
        serde_yaml::from_str("input: shared_kv.full_attention.key\naccess: read_only\nrole: key\n")
            .expect("read-only alias without an output parses");
    assert_eq!(reader.access, StatePortAccess::ReadOnly);
    assert!(reader.output.is_none());
    assert!(
        !serde_yaml::to_string(&reader)
            .expect("alias serializes")
            .contains("output"),
        "an absent output is not serialized"
    );

    // A read-write transition still round-trips its output.
    let writer: StatePortAlias =
        serde_yaml::from_str("input: past_key\noutput: present_key\n").expect("writer parses");
    assert_eq!(writer.output.as_deref(), Some("present_key"));
}
