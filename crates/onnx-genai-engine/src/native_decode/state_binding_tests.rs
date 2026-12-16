//! Real Native state participants: nonzero typed seed, low rank, bounded replace
//! and token KV append together. This is an ABI fixture, not a Qwen4 model.
use super::*;
use onnx_genai_metadata::{
    BatchLayout, DecoderStateGroup, DecoderStateInitializer, DecoderStatePort, LiteralValue,
    LoopStatePair, ScalarValue, ShapeRecurrence, StateAliasing, StateKind, StateUpdate,
    TensorContract, TensorDimension,
};
use onnx_genai_mobius::builder::{GraphBuilder, Input, Limits};
use onnx_runtime_ir::{Attribute, Graph};
fn build_graph() -> anyhow::Result<Graph> {
    build_graph_with_width_control(false)
}
fn build_graph_with_width_control(width_control: bool) -> anyhow::Result<Graph> {
    let mut task = GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 4096,
    });
    let time = task.symbol("time")?;
    let past = task.symbol("past")?;
    let pooled = task.symbol("pooled")?;
    let ids = task.input("ids", DataType::Int64, vec![1.into(), time])?;
    let kv_width = if width_control {
        task.symbol("kv_width")?
    } else {
        1.into()
    };
    let kv = task.input(
        "past_kv",
        DataType::Float32,
        vec![1.into(), 1.into(), past, kv_width],
    )?;
    let history = task.input("history", DataType::Int64, vec![1.into(), 2.into()])?;
    let counter = task.input("counter", DataType::Int64, vec![1.into()])?;
    task.input("table", DataType::Float32, vec![1.into(), pooled, 1.into()])?;
    let mut op = task.ops();
    let id_float = op.cast(&ids, DataType::Float32)?;
    let row = op.onnx(
        "Unsqueeze",
        &[(&id_float).into(), Input::Ints(&[1, 3])],
        &[],
    )?;
    let present = op.onnx(
        "Concat",
        &[(&kv).into(), (&row).into()],
        &[("axis", Attribute::Int(2))],
    )?;
    let present = if width_control {
        let wide = op.onnx(
            "Concat",
            &[(&present).into(), (&present).into()],
            &[("axis", Attribute::Int(3))],
        )?;
        let end = op.onnx(
            "ReduceMax",
            &[(&ids).into()],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let end = op.onnx("Unsqueeze", &[(&end).into(), Input::Ints(&[0])], &[])?;
        op.onnx(
            "Slice",
            &[
                (&wide).into(),
                Input::Ints(&[0]),
                (&end).into(),
                Input::Ints(&[3]),
            ],
            &[],
        )?
    } else {
        present
    };
    let full = op.onnx("Squeeze", &[(&present).into(), Input::Ints(&[1])], &[])?;
    // Recompute the complete pooled table from the full real KV: row count is
    // ceil(tokens/2), and it must never be treated as one row per token append.
    let table = op.onnx(
        "Slice",
        &[
            (&full).into(),
            Input::Ints(&[0]),
            Input::Ints(&[i64::MAX]),
            Input::Ints(&[1]),
            Input::Ints(&[2]),
        ],
        &[],
    )?;
    let history_next = op.onnx(
        "Concat",
        &[(&history).into(), (&ids).into()],
        &[("axis", Attribute::Int(1))],
    )?;
    let history_next = op.onnx(
        "Slice",
        &[
            (&history_next).into(),
            Input::Ints(&[-2]),
            Input::Ints(&[i64::MAX]),
            Input::Ints(&[1]),
        ],
        &[],
    )?;
    let shape = op.shape(&ids)?;
    let length = op.onnx(
        "Gather",
        &[(&shape).into(), Input::Ints(&[1])],
        &[("axis", Attribute::Int(0))],
    )?;
    let next = op.add(&counter, &length)?;
    // Actual seed values affect the logits; this is not a constant head.
    let hsum = op.onnx(
        "ReduceSum",
        &[(&history).into(), Input::Ints(&[1])],
        &[("keepdims", Attribute::Int(0))],
    )?;
    let score = op.add(&counter, &hsum)?;
    let score = op.cast(&score, DataType::Float32)?;
    let score = op.reshape_to(&score, &[1, 1, 1])?;
    let id_shape = op.shape(&id_float)?;
    let one = op.onnx(
        "Concat",
        &[(&id_shape).into(), Input::Ints(&[1])],
        &[("axis", Attribute::Int(0))],
    )?;
    let score = op.onnx("Expand", &[(&score).into(), (&one).into()], &[])?;
    let zero = op.onnx("Mul", &[(&score).into(), Input::F32(0.)], &[])?;
    let logits = op.onnx(
        "Concat",
        &[(&zero).into(), (&score).into()],
        &[("axis", Attribute::Int(2))],
    )?;
    for (name, value) in [
        ("logits", logits),
        ("present_kv", present),
        ("next_history", history_next),
        ("next_counter", next),
        ("next_table", table),
    ] {
        task.output(name, &value)?;
    }
    Ok(task.finish()?)
}
fn contract(dtype: &str, shape: &[Option<i64>], batch: bool) -> TensorContract {
    TensorContract {
        dtype: dtype.into(),
        shape: shape
            .iter()
            .map(|n| {
                n.map(TensorDimension::Fixed)
                    .unwrap_or(TensorDimension::Any)
            })
            .collect(),
        optional: false,
        batch_layout: if batch {
            BatchLayout::RequestAligned { axis: 0 }
        } else {
            BatchLayout::Shared
        },
        padding: vec![],
    }
}
fn io() -> DecoderAbi {
    let port = |input: &str,
                output: &str,
                contract: TensorContract,
                initial: TensorContract,
                value: ScalarValue,
                recurrence: ShapeRecurrence| DecoderStatePort {
        batch_axis: contract.batch_layout.request_axis(),
        contract,
        initializer: Some(DecoderStateInitializer {
            origin: onnx_genai_metadata::DecoderStateInitializerOrigin::Literal,
            contract: initial,
            value: LiteralValue::Scalar(value),
        }),
        maximum_extent: matches!(recurrence, ShapeRecurrence::Bounded { .. }).then_some(16),
        recurrence,
        role: None,
        layer: Some(0),
        input: input.into(),
        output: output.into(),
    };
    let groups = vec![
        (
            "kv",
            StateKind::FullAttention,
            StateUpdate::Append,
            Some(2),
            port(
                "past_kv",
                "present_kv",
                contract("float32", &[Some(1), Some(1), None, Some(1)], true),
                contract("float32", &[Some(1), Some(1), Some(0), Some(1)], true),
                ScalarValue::Float(0.),
                ShapeRecurrence::Invariant,
            ),
        ),
        (
            "history",
            StateKind::Recurrent,
            StateUpdate::Replace,
            None,
            port(
                "history",
                "next_history",
                contract("int64", &[Some(1), Some(2)], true),
                contract("int64", &[Some(1), Some(2)], true),
                ScalarValue::Integer(90),
                ShapeRecurrence::Invariant,
            ),
        ),
        (
            "counter",
            StateKind::Recurrent,
            StateUpdate::Replace,
            None,
            port(
                "counter",
                "next_counter",
                contract("int64", &[Some(1)], false),
                contract("int64", &[Some(1)], false),
                ScalarValue::Integer(7),
                ShapeRecurrence::Invariant,
            ),
        ),
        (
            "table",
            StateKind::Recurrent,
            StateUpdate::Replace,
            None,
            port(
                "table",
                "next_table",
                contract("float32", &[Some(1), None, Some(1)], true),
                contract("float32", &[Some(1), Some(0), Some(1)], true),
                ScalarValue::Float(0.),
                ShapeRecurrence::Bounded {
                    axis: 1,
                    max: "context.maximum".into(),
                },
            ),
        ),
    ]
    .into_iter()
    .map(
        |(name, kind, update, sequence_axis, port)| DecoderStateGroup {
            name: name.into(),
            kind,
            update: Some(update),
            sequence_axis,
            properties: None,
            layout: "explicit_state_geometry".into(),
            aliasing: StateAliasing::Forbidden,
            reuse: Default::default(),
            capabilities: Default::default(),
            quantization: None,
            ports: vec![port],
        },
    )
    .collect();
    DecoderAbi {
        token_input: Some("ids".into()),
        logits_output: Some("logits".into()),
        kv_ownership: Some(KvOwnership::Owned),
        kv_inputs: Some(vec!["past_kv".into()]),
        kv_outputs: Some(vec!["present_kv".into()]),
        state_pairs: Some(
            [
                ("history", "next_history"),
                ("counter", "next_counter"),
                ("table", "next_table"),
            ]
            .into_iter()
            .map(|(input, output)| LoopStatePair {
                input: input.into(),
                output: output.into(),
            })
            .collect(),
        ),
        state_groups: groups,
        ..Default::default()
    }
}
fn resolved_io(definition: DecoderAbi) -> anyhow::Result<DecoderAbi> {
    // Author the real canonical workflow once; actual initializer inputs and
    // contracts are lowered by metadata, not injected as old init strings.
    let ports = definition
        .state_groups
        .iter()
        .flat_map(|group| &group.ports)
        .flat_map(|port| {
            [
                (port.input.clone(), port.contract.clone()),
                (port.output.clone(), port.contract.clone()),
            ]
        })
        .collect();
    let workflow = onnx_genai_metadata::decoder_workflow::decoder_workflow(
        &definition,
        onnx_genai_metadata::ComponentImplementation::Graph,
        &onnx_genai_metadata::decoder_workflow::DecoderFacts {
            max_sequence_length: Some(16),
            port_contracts: ports,
        },
    )?;
    onnx_genai_metadata::decoder_abi(&workflow, "decoder")
        .context("lower actual typed state workflow into Native decode ABI")
}
fn native() -> anyhow::Result<NativeDecodeSession> {
    native_from_io(io())
}

fn native_from_io(io: DecoderAbi) -> anyhow::Result<NativeDecodeSession> {
    let session = InferenceSession::builder()
        .model_graph(
            build_graph()?,
            Arc::new(onnx_runtime_loader::WeightStore::default()),
        )
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()?;
    let mut native = NativeDecodeSession::from_session_with_io(session, &resolved_io(io)?)?;
    let scope = native.fixture_state_scope(24)?;
    native.bind_semantic_payload_scope(scope)?;
    Ok(native)
}
#[test]
fn sequence_state_dense_attention_families_require_a_complete_retained_interval()
-> anyhow::Result<()> {
    use super::sequence_state::{MaterializedPosition, SequenceState};

    for kind in [
        StateKind::FullAttention,
        StateKind::MultiLatentAttention,
        StateKind::SlidingAttention,
    ] {
        let mut abi = io();
        abi.state_groups[0].kind = kind;
        let mut decoder = native_from_io(abi.clone())?;
        let mut oracle = native_from_io(abi)?;
        decoder.decode(&[2, 3], 0)?;
        oracle.decode(&[2, 3], 0)?;
        let tokens = crate::TokenIds::copy_from(
            crate::ProcessorAllocationScope::standalone(64),
            &[2, 3, 4],
            crate::ProcessorAllocationRole::History,
        )?;
        let exact = SequenceState::capture(&mut decoder, tokens.clone())?;
        // A shorter physical tensor alone does not identify which rows survived.
        decoder.current_len = 3;
        let error = SequenceState::capture(&mut decoder, tokens)
            .err()
            .context("short attention history unexpectedly admitted")?;
        assert!(error.to_string().contains("past_kv"), "{error:#}");
        decoder.current_len = 2;
        decoder.decode(&[7], 2)?;
        let suffix =
            exact.restore_for_continuation(&mut decoder, MaterializedPosition(2), &[2, 3, 4])?;
        assert_eq!(decoder.decode(suffix, 2)?[0], oracle.decode(&[4], 2)?[0]);
        assert_eq!(content(&decoder), content(&oracle));
    }
    Ok(())
}
fn content(native: &NativeDecodeSession) -> Vec<(String, Vec<usize>, Vec<u8>)> {
    let mut result = native
        .past
        .iter()
        .map(|(name, value)| (name.clone(), value.shape.clone(), value.as_bytes().to_vec()))
        .collect::<Vec<_>>();
    result.sort_by(|a, b| a.0.cmp(&b.0));
    result
}
#[test]
fn native_typed_nonzero_low_rank_seed_and_bounded_replace_coexist_with_append() -> anyhow::Result<()>
{
    let mut n = native()?;
    assert_eq!(n.past["history"].to_vec_i64(), [90, 90]);
    assert_eq!(n.past["counter"].to_vec_i64(), [7]);
    assert_eq!(n.past["table"].shape, [1, 0, 1]);
    let initial = content(&n);
    let zero = super::sequence_state::SequenceState::capture(
        &mut n,
        crate::generation_payload::TokenIds::empty(),
    )?;
    let error = n.decode(&(0..33).collect::<Vec<_>>(), 0).unwrap_err();
    assert!(error.to_string().contains("bounded maximum"), "{error:#}");
    assert_eq!(n.current_len(), 0);
    assert_eq!(
        content(&n),
        initial,
        "actual rejected present output must not publish any participant"
    );
    assert_eq!(n.decode(&[2, 3], 0)?[0], [0., 187.]);
    assert_eq!(n.past["history"].to_vec_i64(), [2, 3]);
    assert_eq!(n.past["counter"].to_vec_i64(), [9]);
    assert_eq!(n.past["table"].to_vec_f32(), [2.]);
    n.decode(&[4], 2)?;
    assert_eq!(n.past["table"].shape, [1, 2, 1]);
    assert_eq!(n.past["table"].to_vec_f32(), [2., 4.]);
    assert_eq!(n.past["past_kv"].shape, [1, 1, 3, 1]);
    let before = content(&n);
    assert!(
        n.rewind(1)
            .unwrap_err()
            .to_string()
            .contains("exact state snapshot")
    );
    assert_eq!(content(&n), before);
    n.fail_next_reset = true;
    assert!(n.reset().is_err());
    assert_eq!(content(&n), before);
    n.reset()?;
    assert_eq!(n.past["history"].to_vec_i64(), [90, 90]);
    assert_eq!(n.past["counter"].to_vec_i64(), [7]);
    assert_eq!(n.past["table"].shape, [1, 0, 1]);
    assert!(!n.past.contains_key("past_kv"));
    n.decode(&[8], 0)?;
    assert_eq!(n.past["history"].to_vec_i64(), [90, 8]);
    let suffix = zero.restore_for_continuation(
        &mut n,
        super::sequence_state::MaterializedPosition(0),
        &[2, 3],
    )?;
    assert_eq!(content(&n), initial);
    assert_eq!(n.decode(suffix, 0)?[0], [0., 187.]);
    Ok(())
}
#[test]
fn native_bounded_state_full_snapshot_and_accepted_prefix_zero_partial_all_restore_every_participant()
-> anyhow::Result<()> {
    for prefix in [vec![], vec![2, 3]] {
        for accepted in 0..=3 {
            let base_len = prefix.len();
            let mut n = native()?;
            if !prefix.is_empty() {
                n.decode(&prefix, 0)?;
            }
            let base = n.snapshot_recurrent_state()?;
            n.decode(&[4, 5, 6], base_len)?;
            n.commit_recurrent_state_to_accepted(&base, base_len, &[4, 5, 6][..accepted])?;
            let mut reference = native()?;
            if !prefix.is_empty() {
                reference.decode(&prefix, 0)?;
            }
            for (i, token) in [4, 5, 6][..accepted].iter().enumerate() {
                reference.decode(&[*token], base_len + i)?;
            }
            assert_eq!(content(&n), content(&reference));
            assert_eq!(n.current_len(), base_len + accepted);
        }
    }
    let mut source = native()?;
    source.decode(&[2, 3, 4], 0)?;
    let saved = source.snapshot_past()?;
    let expected = content(&source);
    source.decode(&[5], 3)?;
    source.restore_past_snapshot(&saved)?;
    assert_eq!(content(&source), expected);
    // Independent executor/fork of the exact full snapshot, with the same real
    // authority. This is not a public Engine registry/fork product claim.
    let scope = source.semantic_payload_scope()?.clone();
    let session = InferenceSession::from_graph(build_graph()?)?;
    let mut fork = NativeDecodeSession::from_session_with_io(session, &resolved_io(io())?)?;
    fork.bind_semantic_payload_scope(scope)?;
    fork.restore_past_snapshot(&saved)?;
    assert_eq!(content(&fork), expected);
    fork.decode(&[9], 3)?;
    assert_eq!(content(&source), expected);
    assert_ne!(content(&fork), expected);
    Ok(())
}
#[test]
fn native_typed_state_portable_import_keeps_i64_and_bounded_extent_and_rejects_corruption_then_retry()
-> anyhow::Result<()> {
    use onnx_runtime_memory_api::Tier;
    let mut n = native()?;
    n.decode(&[2, 3, 4], 0)?;
    let snapshot = n.snapshot_past()?;
    let wanted = content(&n);
    let scope = n.semantic_payload_scope()?.clone();
    let memory = scope.memory_governor();
    let limits = NativeStateFileLimits::default();
    let layout = snapshot.portable_layout(limits, memory)?;
    let mut bytes = vec![];
    snapshot.write_portable_payload(&layout, &mut bytes)?;
    let document = serde_json::to_value(&layout)?;
    for bad in ["dtype", "extent"] {
        let mut altered = document.clone();
        let tensors = altered["past"].as_array_mut().unwrap();
        if bad == "dtype" {
            let counter = tensors.iter_mut().find(|t| t["name"] == "counter").unwrap();
            counter["dtype"] = serde_json::json!(DataType::Float64.to_onnx());
        } else {
            let table = tensors.iter_mut().find(|t| t["name"] == "table").unwrap();
            table["shape"] = serde_json::json!([1, 17, 1]);
            table["bytes"] = serde_json::json!(68);
        }
        let parsed = serde_json::from_value(altered)?;
        assert!(n.validate_portable_layout(parsed, limits, memory).is_err());
        assert_eq!(content(&n), wanted);
    }
    n.decode(&[5], 3)?;
    let proof = n.validate_portable_layout(layout, limits, memory)?;
    let raw = Arc::new(memory.reserve(
        Tier::Host,
        0,
        crate::engine::Holder::NativeSessionSnapshot.role(),
        crate::engine::Holder::NativeSessionSnapshot.id(),
    )?);
    let publication =
        crate::native_file_publication::NativeFilePublication::new(n.semantic_payload_scope()?);
    let restored = n.read_portable_payload(
        proof,
        &mut bytes.as_slice(),
        memory,
        raw,
        publication.read_lease(),
    )?;
    publication.commit();
    n.restore_past_snapshot(&restored)?;
    assert_eq!(content(&n), wanted);
    assert_eq!(n.past["counter"].dtype, DataType::Int64);
    assert_eq!(n.past["table"].shape, [1, 2, 1]);
    n.decode(&[7], 3)?;
    assert_eq!(n.past["history"].to_vec_i64(), [4, 7]);
    Ok(())
}
#[test]
fn native_explicit_i64_seed_elements_keep_actual_values_and_reject_invalid_literals_before_retry()
-> anyhow::Result<()> {
    let mut contract = io();
    let port = contract
        .state_groups
        .iter_mut()
        .flat_map(|group| &mut group.ports)
        .find(|port| port.input == "history")
        .unwrap();
    port.initializer.as_mut().unwrap().value =
        LiteralValue::Elements(vec![ScalarValue::Integer(90), ScalarValue::Float(1.5)]);
    let session = InferenceSession::from_graph(build_graph()?)?;
    assert!(
        NativeDecodeSession::from_session_with_io(session, &resolved_io(contract.clone())?)
            .is_err()
    );
    let port = contract
        .state_groups
        .iter_mut()
        .flat_map(|group| &mut group.ports)
        .find(|port| port.input == "history")
        .unwrap();
    port.initializer.as_mut().unwrap().value =
        LiteralValue::Elements(vec![ScalarValue::Integer(90), ScalarValue::Integer(91)]);
    let session = InferenceSession::from_graph(build_graph()?)?;
    let mut healthy =
        NativeDecodeSession::from_session_with_io(session, &resolved_io(contract.clone())?)?;
    assert_eq!(healthy.past["history"].to_vec_i64(), [90, 91]);
    healthy.decode(&[2], 0)?;
    assert_eq!(healthy.past["history"].to_vec_i64(), [91, 2]);
    healthy.reset()?;
    assert_eq!(healthy.past["history"].to_vec_i64(), [90, 91]);
    Ok(())
}
#[test]
fn native_append_refuses_actual_nonsequence_axis_change_and_canonical_fixed_seed_conflict_then_retries()
-> anyhow::Result<()> {
    let mut contract = io();
    let kv = contract
        .state_groups
        .iter_mut()
        .flat_map(|group| &mut group.ports)
        .find(|port| port.input == "past_kv")
        .unwrap();
    kv.contract.shape[3] = TensorDimension::Fixed(3);
    let bad = NativeDecodeSession::from_session_with_io(
        InferenceSession::from_graph(build_graph_with_width_control(true)?)?,
        &resolved_io(contract.clone())?,
    );
    let error = bad.err().expect(
        "canonical fixed width3 must not accept a width1 seed against a symbolic graph width",
    );
    assert!(
        error.to_string().contains("differs from declared 3"),
        "{error:#}"
    );
    let kv = contract
        .state_groups
        .iter_mut()
        .flat_map(|group| &mut group.ports)
        .find(|port| port.input == "past_kv")
        .unwrap();
    kv.contract.shape[3] = TensorDimension::Any;
    let mut healthy = NativeDecodeSession::from_session_with_io(
        InferenceSession::from_graph(build_graph_with_width_control(true)?)?,
        &resolved_io(contract.clone())?,
    )?;
    let scope = healthy.fixture_state_scope(6)?;
    healthy.bind_semantic_payload_scope(scope)?;
    let before = content(&healthy);
    // IDs2 select a real width2 present from Concat/Slice while the actual prior
    // is width1. Both graph and canonical width are symbolic; only the resolved
    // append transition's unchanged nonsequence-axis check can reject it.
    let error = healthy.decode(&[2], 0).unwrap_err();
    assert!(error.to_string().contains("invariant axis 3"), "{error:#}");
    assert_eq!(content(&healthy), before);
    assert_eq!(healthy.current_len(), 0);
    healthy.decode(&[1], 0)?;
    assert_eq!(healthy.past["past_kv"].shape, [1, 1, 1, 1]);
    assert_eq!(healthy.past["past_kv"].to_vec_f32(), [1.]);
    Ok(())
}

#[test]
fn native_computed_empty_append_seed_executes_and_refuses_unproven_or_mismatched_geometry()
-> anyhow::Result<()> {
    let mut definition = resolved_io(io())?;
    let original = definition
        .state_groups
        .iter_mut()
        .find(|group| group.kind == StateKind::FullAttention)
        .unwrap()
        .ports[0]
        .initializer
        .as_mut()
        .unwrap();
    original.origin = onnx_genai_metadata::DecoderStateInitializerOrigin::ComputedEmpty {
        component: "original_initializer".into(),
        output_port: "empty_key".into(),
        value_binding: "initial.key".into(),
    };
    original.value = LiteralValue::Elements(vec![]);
    // This tests the Native consumer's actual graph guards; canonical producer
    // resolution is tested separately, and the PCM tests exercise both together.
    let mut healthy = NativeDecodeSession::from_session_with_io(
        InferenceSession::from_graph(build_graph()?)?,
        &definition,
    )?;
    assert_eq!(healthy.current_len(), 0);
    assert_eq!(healthy.decode(&[2, 3], 0)?[0], [0., 187.]);
    assert_eq!(healthy.past["past_kv"].shape, [1, 1, 2, 1]);
    healthy.reset()?;
    assert!(!healthy.past.contains_key("past_kv"));
    for case in [
        "missing", "nonempty", "axis", "width", "dtype", "kind", "update",
    ] {
        let mut invalid = definition.clone();
        let group = invalid
            .state_groups
            .iter_mut()
            .find(|group| group.kind == StateKind::FullAttention)
            .unwrap();
        match case {
            "missing" => group.ports[0].initializer = None,
            "kind" => group.kind = StateKind::Recurrent,
            "update" => group.update = Some(StateUpdate::Replace),
            _ => {
                let initial = group.ports[0].initializer.as_mut().unwrap();
                match case {
                    "nonempty" => {
                        initial.value = LiteralValue::Elements(vec![ScalarValue::Float(0.)])
                    }
                    "axis" => initial.contract.shape[2] = TensorDimension::Fixed(1),
                    "width" => initial.contract.shape[3] = TensorDimension::Fixed(2),
                    "dtype" => initial.contract.dtype = "int64".into(),
                    _ => unreachable!(),
                }
            }
        }
        let error = match NativeDecodeSession::from_session_with_io(
            InferenceSession::from_graph(build_graph()?)?,
            &invalid,
        ) {
            Err(error) => error,
            Ok(_) => anyhow::bail!("{case}: invalid computed seed was admitted"),
        };
        let message = format!("{error:#}");
        assert!(
            message.contains("state")
                && (message.contains("initializer")
                    || message.contains("producer")
                    || message.contains("replacement")),
            "{case}: {message}"
        );
        let mut retry = NativeDecodeSession::from_session_with_io(
            InferenceSession::from_graph(build_graph()?)?,
            &definition,
        )?;
        retry.decode(&[2, 3], 0)?;
        assert_eq!(retry.past["past_kv"].shape, [1, 1, 2, 1]);
    }
    Ok(())
}
