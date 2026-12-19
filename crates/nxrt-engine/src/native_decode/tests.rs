use super::kv_commit::KvCommitLayout;
use super::*;
use nxrt_ir::{Attribute, Graph, Node, NodeId, Shape, SymbolId, TensorData, static_shape};
#[cfg(feature = "native-cuda")]
use nxrt_metadata::LoopStatePair;
use nxrt_metadata::{
    CompressedRecordFormat, CompressionRatio, CompressionRecurrence, DecoderAbi, DecoderStateGroup,
    DecoderStatePort, KvOwnership, SequenceInputKind, StateAliasing, StateGroupCapabilities,
    StateGroupProperties, StateKind, StatePortRole, StateUpdate,
};
use prost::Message;
use std::collections::BTreeMap;

#[cfg(feature = "native-cuda")]
fn qwen_cuda_smoke_model_dir() -> Option<std::path::PathBuf> {
    let model_dir = std::env::var_os("ONNX_GENAI_QWEN_CUDA_SMOKE_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/home/justinchu/qwen2.5-0.5b-int4-onnx"));
    if !model_dir.join("model.onnx").is_file() {
        eprintln!(
            "skipping CUDA smoke; target model is not installed (set ONNX_GENAI_QWEN_CUDA_SMOKE_MODEL to its directory)"
        );
        return None;
    }
    Some(model_dir)
}

#[cfg(feature = "native-cuda")]
struct EnvVarGuard {
    key: &'static str,
    previous: Option<std::ffi::OsString>,
}

#[cfg(feature = "native-cuda")]
impl EnvVarGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: callers must hold `env_lock()` while this guard is live, and
        // the guard restores the value on drop before releasing that lock.
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, previous }
    }
}

#[cfg(feature = "native-cuda")]
impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        // SAFETY: paired with `EnvVarGuard::set`; this test-only guard restores
        // process environment before the next CUDA smoke test observes it.
        unsafe {
            if let Some(previous) = &self.previous {
                std::env::set_var(self.key, previous);
            } else {
                std::env::remove_var(self.key);
            }
        }
    }
}

#[test]
fn tensor_argmax_reads_only_the_final_logits_row_and_keeps_first_tie() {
    let tensor = Tensor::from_f32(&[1, 2, 4], &[100.0, 0.0, 0.0, 0.0, 1.0, 7.0, 7.0, 2.0]).unwrap();
    assert_eq!(argmax_logits_tensor(&tensor).unwrap(), 1);
}

#[test]
fn tensor_argmax_matches_across_supported_logits_dtypes() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let tensor = tensor_from_f32_as(dtype, &[1, 4], &[-2.0, 3.0, 1.0, 0.0]).unwrap();
        assert_eq!(argmax_logits_tensor(&tensor).unwrap(), 1, "{dtype:?}");
    }
}

#[test]
fn tensor_argmax_rejects_non_finite_logits_like_full_extraction() {
    let tensor = Tensor::from_f32(&[1, 3], &[0.0, f32::NAN, 1.0]).unwrap();
    let error = argmax_logits_tensor(&tensor).unwrap_err().to_string();
    assert!(error.contains("non-finite logits"), "{error}");
}

#[test]
fn graph_capture_auto_enables_for_owned_cuda_kv() {
    let structural = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Owned,
    };
    assert!(structural.is_capture_safe());
    // Env unset, no programmatic override, offload disabled -> auto-enable from
    // structure.
    assert!(resolve_graph_capture_enabled(
        None, false, false, structural, false, None
    ));
}

#[test]
fn every_decode_level_capture_decline_names_its_predicate() {
    let owned_cuda = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Owned,
    };
    let cases = [
        resolve_graph_capture_decision(None, false, false, owned_cuda, true, Some(false)),
        resolve_graph_capture_decision(Some(false), false, false, owned_cuda, false, None),
        resolve_graph_capture_decision(None, true, false, owned_cuda, false, None),
        resolve_graph_capture_decision(
            None,
            false,
            false,
            GraphCaptureStructuralSafety {
                device_is_cuda: false,
                kv_ownership: KvOwnership::Owned,
            },
            false,
            None,
        ),
        resolve_graph_capture_decision(
            None,
            false,
            false,
            GraphCaptureStructuralSafety {
                device_is_cuda: true,
                kv_ownership: KvOwnership::Shared,
            },
            false,
            None,
        ),
    ];

    for decision in cases {
        assert!(!decision.is_enabled());
        let reason = decision
            .decline_reason()
            .expect("a disabled capture decision must always carry a reason");
        assert!(
            reason.starts_with("predicate `"),
            "decline must name its predicate: {reason}"
        );
    }

    let enabled = resolve_graph_capture_decision(None, false, false, owned_cuda, false, None);
    assert!(enabled.is_enabled());
    assert!(enabled.decline_reason().is_none());
}

#[test]
fn weight_offload_forces_graph_capture_off() {
    let safe = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Owned,
    };
    // On the pointer-unstable (non stable-VA) paging path, offload wins over
    // every other signal: auto-safe structure, an explicit env=1, and an
    // explicit programmatic request all still resolve to OFF.
    assert!(!resolve_graph_capture_enabled(
        None,
        false,
        false,
        safe,
        true,
        Some(false)
    ));
    assert!(!resolve_graph_capture_enabled(
        None,
        true,
        true,
        safe,
        true,
        Some(false)
    ));
    assert!(!resolve_graph_capture_enabled(
        Some(true),
        true,
        true,
        safe,
        true,
        Some(false)
    ));
    // Sanity: with offload disabled the same safe structure enables capture, so
    // the exclusion above is genuinely caused by offload.
    assert!(resolve_graph_capture_enabled(
        None, false, false, safe, false, None
    ));
}

#[test]
fn weight_offload_on_stable_va_path_keeps_graph_capture() {
    // Issue #716: when offload runs on the stable virtual-address VMM paging
    // path, weight page-ins reuse a reserved-once device VA, which is
    // capture-safe. Offload no longer forces capture OFF; the normal precedence
    // (programmatic > env > structural) applies exactly as with offload off.
    let safe = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Owned,
    };
    // Auto-decision from a safe structure now enables capture with offload on.
    assert!(resolve_graph_capture_enabled(
        None,
        false,
        false,
        safe,
        true,
        Some(true)
    ));
    // An explicit env=1 is honored.
    assert!(resolve_graph_capture_enabled(
        None,
        true,
        true,
        safe,
        true,
        Some(true)
    ));
    // A programmatic request is honored in both directions.
    assert!(resolve_graph_capture_enabled(
        Some(true),
        false,
        false,
        safe,
        true,
        Some(true)
    ));
    assert!(!resolve_graph_capture_enabled(
        Some(false),
        false,
        false,
        safe,
        true,
        Some(true)
    ));
    // An unsafe structure still declines, exactly as it would with offload off.
    let unsafe_structure = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Shared,
    };
    assert!(!resolve_graph_capture_enabled(
        None,
        false,
        false,
        unsafe_structure,
        true,
        Some(true)
    ));
}

#[test]
fn cuda_kv_capacity_uses_metadata_as_default_fact() {
    let capacity = resolve_cuda_kv_capacity(
        None,
        None,
        Some(4096),
        10,
        Some(CudaDeviceMemorySnapshot {
            free_bytes: 20_000,
            total_bytes: 40_000,
        }),
    )
    .unwrap();
    assert_eq!(capacity.max_len, 4096);
    assert_eq!(capacity.source, "model.max_sequence_length");
}

#[test]
fn cuda_kv_capacity_without_metadata_is_unbounded_until_growth_fails() {
    let capacity = resolve_cuda_kv_capacity(
        None,
        None,
        None,
        28_680,
        Some(CudaDeviceMemorySnapshot {
            free_bytes: 5_925_502_976,
            total_bytes: 8_585_281_536,
        }),
    )
    .unwrap();
    assert_eq!(capacity.max_len, usize::MAX);
    assert_eq!(
        capacity.source,
        "unbounded (model.max_sequence_length unavailable)"
    );
}

#[test]
fn cuda_kv_capacity_honors_env_before_metadata() {
    let capacity = resolve_cuda_kv_capacity(
        None,
        Some(8192),
        Some(16_384),
        10,
        Some(CudaDeviceMemorySnapshot {
            free_bytes: 20_000,
            total_bytes: 40_000,
        }),
    )
    .unwrap();
    assert_eq!(capacity.max_len, 8192);
    assert_eq!(capacity.source, "ONNX_GENAI_CUDA_KV_MAX_LEN");
}

#[test]
fn cuda_kv_capacity_metadata_caps_oversized_explicit_override() {
    let capacity = resolve_cuda_kv_capacity(None, Some(8192), Some(4096), 10, None).unwrap();
    assert_eq!(capacity.max_len, 4096);
    assert!(
        capacity
            .source
            .contains("ONNX_GENAI_CUDA_KV_MAX_LEN clamped by model.max_sequence_length"),
        "{}",
        capacity.source
    );
}

#[test]
fn cuda_kv_capacity_error_explains_source_and_device_memory() {
    let capacity = CudaKvCapacity {
        max_len: 4096,
        source: "model.max_sequence_length".to_owned(),
        metadata_max_len: Some(4096),
        device_memory: Some(CudaDeviceMemorySnapshot {
            free_bytes: 20_000,
            total_bytes: 40_000,
        }),
        bytes_per_token: 10,
    };
    let message = cuda_kv_capacity_exceeded_message(4097, &capacity);
    assert!(
        message.contains("requested context length 4097"),
        "{message}"
    );
    assert!(message.contains("configured max_len 4096"), "{message}");
    assert!(
        message.contains("source: model.max_sequence_length"),
        "{message}"
    );
    assert!(
        message.contains("model.max_sequence_length: 4096"),
        "{message}"
    );
    assert!(message.contains("CUDA free=20000 bytes"), "{message}");
    assert!(message.contains("ONNX_GENAI_CUDA_KV_MAX_LEN"), "{message}");
}

#[cfg(feature = "native-cuda")]
#[test]
fn non_power_of_two_kv_growth_routes_overlapping_copies_through_scratch() {
    let inner = 32usize;
    let elem = 2usize;
    let old_stride = 2048 * inner * elem;
    let new_stride = 3000 * inner * elem;
    let segment = 2048 * inner * elem;

    assert_eq!(
        in_place_copy_route(old_stride, new_stride, segment),
        InPlaceCopyRoute::Scratch,
        "clamped non-power-of-two growth can overlap adjacent KV blocks and must not use cudaMemcpy device-to-device"
    );
    assert_eq!(
        in_place_copy_route(old_stride, old_stride * 2, segment),
        InPlaceCopyRoute::DeviceToDevice,
        "doubling growth keeps adjacent KV block copies disjoint"
    );
}

#[test]
fn graph_capture_auto_declines_for_non_owned_or_non_cuda() {
    let shared = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Shared,
    };
    assert!(!shared.is_capture_safe());
    assert!(!resolve_graph_capture_enabled(
        None, false, false, shared, false, None
    ));

    let cpu_owned = GraphCaptureStructuralSafety {
        device_is_cuda: false,
        kv_ownership: KvOwnership::Owned,
    };
    assert!(!cpu_owned.is_capture_safe());
    assert!(!resolve_graph_capture_enabled(
        None, false, false, cpu_owned, false, None
    ));
}

#[test]
fn graph_capture_env_explicit_overrides_auto_decision() {
    let safe = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Owned,
    };
    let unsafe_structural = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Shared,
    };
    // ONNX_GENAI_CUDA_GRAPH=0 forces OFF even when structurally safe.
    assert!(!resolve_graph_capture_enabled(
        None, true, false, safe, false, None
    ));
    // ONNX_GENAI_CUDA_GRAPH=1 forces ON even when structure would decline
    // (the runtime decline machinery is still the final safety net).
    assert!(resolve_graph_capture_enabled(
        None,
        true,
        true,
        unsafe_structural,
        false,
        None
    ));
}

#[test]
fn graph_capture_programmatic_override_wins_over_env_and_structure() {
    let safe = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Owned,
    };
    // Programmatic Some(false) beats explicit env=1 and safe structure.
    assert!(!resolve_graph_capture_enabled(
        Some(false),
        true,
        true,
        safe,
        false,
        None
    ));
    // Programmatic Some(true) beats explicit env=0.
    assert!(resolve_graph_capture_enabled(
        Some(true),
        true,
        false,
        safe,
        false,
        None
    ));
}

#[test]
fn capture_fallback_emits_each_structured_decline_to_tracer() {
    let report = CaptureDeclineReport {
        entries: vec![nxrt_session::CaptureDecline {
            node_id: Some(12),
            op_type: "GroupQueryAttention".to_string(),
            domain: "com.microsoft".to_string(),
            reason: "requires warmed f32 q_seq==1 k_seq==1 fixed-capacity device-KV reference path"
                .to_string(),
            seam_reason: Some(nxrt_session::SeamReason::KernelCaptureUnsupported),
        }],
    };
    let (trace, events) = TraceContext::in_memory();

    trace_capture_declines(&trace, &report);

    let events = events.events();
    assert_eq!(events.len(), 1);
    let args = events[0].args.as_ref().unwrap();
    assert_eq!(args[nxrt_tracer::ARG_CAPTURE_REJECTED_NODE], 12);
    assert_eq!(
        args[nxrt_tracer::ARG_CAPTURE_REJECTED_OP],
        "GroupQueryAttention"
    );
    assert_eq!(
        args[nxrt_tracer::ARG_CAPTURE_REJECTED_REASON],
        report.entries[0].reason
    );
}

#[test]
fn graph_uses_decode_pool_detects_quantized_ops_including_subgraphs() {
    let f32_vec =
        |graph: &mut Graph| graph.create_value(DataType::Float32, vec![1.into(), 8.into()]);

    // Dense-f32 graph (only MatMul) gains nothing from the SPMD decode pool.
    let mut dense = Graph::new();
    let a = f32_vec(&mut dense);
    let b = dense.create_value(DataType::Float32, vec![8.into(), 8.into()]);
    let out = f32_vec(&mut dense);
    insert_op(&mut dense, "MatMul", vec![a, b], out, &[]);
    assert!(!graph_uses_decode_pool(&dense));

    // Quantized graph (MatMulNBits) dispatches through the SPMD pool.
    let mut quant = Graph::new();
    let qa = f32_vec(&mut quant);
    let qw = quant.create_value(DataType::Uint8, vec![8.into(), 2.into()]);
    let qout = f32_vec(&mut quant);
    insert_op(&mut quant, "MatMulNBits", vec![qa, qw], qout, &[]);
    assert!(graph_uses_decode_pool(&quant));

    // A quantized op nested in an `If` subgraph is still detected.
    let mut branch = Graph::new();
    let ba = f32_vec(&mut branch);
    let bw = branch.create_value(DataType::Uint8, vec![8.into(), 2.into()]);
    let bout = f32_vec(&mut branch);
    insert_op(&mut branch, "MatMulNBits", vec![ba, bw], bout, &[]);
    let mut outer = Graph::new();
    let cond = outer.create_value(DataType::Bool, vec![1.into()]);
    let if_out = f32_vec(&mut outer);
    insert_op(
        &mut outer,
        "If",
        vec![cond],
        if_out,
        &[("then_branch", Attribute::Graph(Box::new(branch)))],
    );
    assert!(graph_uses_decode_pool(&outer));
}

fn insert_op(
    graph: &mut Graph,
    op_type: &str,
    inputs: Vec<nxrt_ir::ValueId>,
    output: nxrt_ir::ValueId,
    attributes: &[(&str, Attribute)],
) {
    let mut node = Node::new(
        NodeId(0),
        op_type,
        inputs.into_iter().map(Some).collect(),
        vec![output],
    );
    for (name, value) in attributes {
        node.attributes.insert((*name).to_string(), value.clone());
    }
    graph.insert_node(node);
}

pub(super) fn tiny_decoder(last_token_logits: bool) -> InferenceSession {
    tiny_decoder_with_exports(last_token_logits, false)
}

fn tiny_decoder_with_exports(last_token_logits: bool, mtp_hidden: bool) -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");
    let shape = |dims: &[Dim]| -> Shape { dims.to_vec() };

    let input_ids = graph.create_named_value(
        "input_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        shape(&[batch.into(), total.into()]),
    );
    let position_ids = graph.create_named_value(
        "position_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let past_key = graph.create_named_value(
        "past_key_values.0.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    let past_value = graph.create_named_value(
        "past_key_values.0.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    for input in [
        input_ids,
        attention_mask,
        position_ids,
        past_key,
        past_value,
    ] {
        graph.add_input(input);
    }

    let cast = graph.create_value(DataType::Float32, shape(&[batch.into(), sequence.into()]));
    insert_op(
        &mut graph,
        "Cast",
        vec![input_ids],
        cast,
        &[("to", Attribute::Int(1))],
    );
    let current_kv = graph.create_value(
        DataType::Float32,
        shape(&[batch.into(), 1.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        current_kv,
        &[("axes", Attribute::Ints(vec![1, 3]))],
    );

    let logits = if last_token_logits {
        let logits = graph.create_named_value(
            "logits",
            DataType::Float32,
            shape(&[1.into(), 1.into(), 2.into()]),
        );
        let data = [10.0f32, 20.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        insert_op(
            &mut graph,
            "Constant",
            vec![],
            logits,
            &[(
                "value",
                Attribute::Tensor(TensorData::from_raw(DataType::Float32, vec![1, 1, 2], data)),
            )],
        );
        logits
    } else {
        let logits = graph.create_named_value(
            "logits",
            DataType::Float32,
            shape(&[batch.into(), sequence.into(), 1.into()]),
        );
        insert_op(
            &mut graph,
            "Unsqueeze",
            vec![cast],
            logits,
            &[("axes", Attribute::Ints(vec![2]))],
        );
        logits
    };
    let present_key = graph.create_named_value(
        "present.0.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_key, current_kv],
        present_key,
        &[("axis", Attribute::Int(2))],
    );
    let present_value = graph.create_named_value(
        "present.0.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_value, current_kv],
        present_value,
        &[("axis", Attribute::Int(2))],
    );
    for output in [logits, present_key, present_value] {
        graph.add_output(output);
    }
    if mtp_hidden {
        let hidden = graph.create_named_value(
            super::verify_traces::MTP_HIDDEN_OUTPUT,
            DataType::Float32,
            shape(&[batch.into(), sequence.into(), 1.into()]),
        );
        insert_op(&mut graph, "Identity", vec![logits], hidden, &[]);
        graph.add_output(hidden);
    }
    InferenceSession::from_graph(graph).expect("build tiny decoder")
}

#[test]
fn gguf_mtp_target_requires_prefix_equivalence_in_addition_to_hidden_rows() -> anyhow::Result<()> {
    let io = DecoderAbi {
        hidden_output: Some(super::verify_traces::MTP_HIDDEN_OUTPUT.into()),
        ..tiny_decoder_io()
    };
    let mut decoder =
        NativeDecodeSession::from_session_with_io(tiny_decoder_with_exports(false, true), &io)?;
    assert!(decoder.has_mtp_hidden_output());
    assert!(!decoder.gguf_mtp_target_is_admitted()?);
    decoder.declare_target_verification(nxrt_metadata::TargetVerification::PrefixEquivalent)?;
    assert!(!decoder.has_verify_trajectories());
    assert!(decoder.gguf_mtp_target_is_admitted()?);
    Ok(())
}

/// A tiny hybrid decoder mirroring `tiny_decoder` but adding a recurrent
/// linear-attention layer: layer 0 carries `conv_state`/`recurrent_state`
/// (fixed loop-carried state, threaded past→present by `Identity`), layer 1 is
/// dense GQA (`key`/`value`). All ports use the conventional
/// `past_key_values.%d.*` / `present.%d.*` names, so the loader's graph-derived
/// I/O fallback can classify them without a declared `io:` block.
fn tiny_hybrid_decoder() -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");
    let shape = |dims: &[Dim]| -> Shape { dims.to_vec() };

    let input_ids = graph.create_named_value(
        "input_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        shape(&[batch.into(), total.into()]),
    );
    let position_ids = graph.create_named_value(
        "position_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    // Layer 0: recurrent state ports (fixed-extent, replaced each step).
    let conv_state = graph.create_named_value(
        "past_key_values.0.conv_state",
        DataType::Float32,
        shape(&[batch.into(), 4.into(), 3.into()]),
    );
    let recurrent_state = graph.create_named_value(
        "past_key_values.0.recurrent_state",
        DataType::Float32,
        shape(&[batch.into(), 2.into(), 4.into(), 4.into()]),
    );
    // Layer 1: dense GQA KV ports (growable along seq).
    let past_key = graph.create_named_value(
        "past_key_values.1.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    let past_value = graph.create_named_value(
        "past_key_values.1.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    for input in [
        input_ids,
        attention_mask,
        position_ids,
        conv_state,
        recurrent_state,
        past_key,
        past_value,
    ] {
        graph.add_input(input);
    }

    let cast = graph.create_value(DataType::Float32, shape(&[batch.into(), sequence.into()]));
    insert_op(
        &mut graph,
        "Cast",
        vec![input_ids],
        cast,
        &[("to", Attribute::Int(1))],
    );
    let current_kv = graph.create_value(
        DataType::Float32,
        shape(&[batch.into(), 1.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        current_kv,
        &[("axes", Attribute::Ints(vec![1, 3]))],
    );

    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        shape(&[batch.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        logits,
        &[("axes", Attribute::Ints(vec![2]))],
    );

    // Recurrent state: replaced wholesale (Identity pass-through here).
    let present_conv = graph.create_named_value(
        "present.0.conv_state",
        DataType::Float32,
        shape(&[batch.into(), 4.into(), 3.into()]),
    );
    insert_op(&mut graph, "Identity", vec![conv_state], present_conv, &[]);
    let present_recurrent = graph.create_named_value(
        "present.0.recurrent_state",
        DataType::Float32,
        shape(&[batch.into(), 2.into(), 4.into(), 4.into()]),
    );
    insert_op(
        &mut graph,
        "Identity",
        vec![recurrent_state],
        present_recurrent,
        &[],
    );
    // Dense KV: appended along the sequence axis.
    let present_key = graph.create_named_value(
        "present.1.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_key, current_kv],
        present_key,
        &[("axis", Attribute::Int(2))],
    );
    let present_value = graph.create_named_value(
        "present.1.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_value, current_kv],
        present_value,
        &[("axis", Attribute::Int(2))],
    );
    for output in [
        logits,
        present_conv,
        present_recurrent,
        present_key,
        present_value,
    ] {
        graph.add_output(output);
    }
    InferenceSession::from_graph(graph).expect("build tiny hybrid decoder")
}

/// A hybrid decoder whose recurrent/conv states *mutate* every step, so a
/// speculative commit oracle can distinguish "advanced by j tokens" from
/// "advanced by k tokens".
///
/// Both loop-carried states accumulate the sum of the token ids fed to a
/// forward: `present = past_state + reduce_sum(input_ids)` (broadcast over the
/// state's feature axes at batch 1). This is a deterministic function of the
/// tokens processed, exactly the property the recurrent-state commit relies on:
/// re-running only the accepted tokens from a snapshot reproduces the accepted
/// state byte-for-byte. Layer 1 is dense GQA KV (prefix-sliced on rewind), so
/// the model exercises the mixed recurrent + attention rewind seam.
fn mutating_hybrid_decoder() -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");
    let shape = |dims: &[Dim]| -> Shape { dims.to_vec() };

    let input_ids = graph.create_named_value(
        "input_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        shape(&[batch.into(), total.into()]),
    );
    let position_ids = graph.create_named_value(
        "position_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let conv_state = graph.create_named_value(
        "past_key_values.0.conv_state",
        DataType::Float32,
        shape(&[batch.into(), 4.into(), 3.into()]),
    );
    let recurrent_state = graph.create_named_value(
        "past_key_values.0.recurrent_state",
        DataType::Float32,
        shape(&[batch.into(), 2.into(), 4.into(), 4.into()]),
    );
    let past_key = graph.create_named_value(
        "past_key_values.1.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    let past_value = graph.create_named_value(
        "past_key_values.1.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    for input in [
        input_ids,
        attention_mask,
        position_ids,
        conv_state,
        recurrent_state,
        past_key,
        past_value,
    ] {
        graph.add_input(input);
    }

    let cast = graph.create_value(DataType::Float32, shape(&[batch.into(), sequence.into()]));
    insert_op(
        &mut graph,
        "Cast",
        vec![input_ids],
        cast,
        &[("to", Attribute::Int(1))],
    );
    // token_sum: [1, 1] scalar-per-batch accumulator broadcast into each state.
    let token_sum = graph.create_value(DataType::Float32, shape(&[batch.into(), 1.into()]));
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![cast],
        token_sum,
        &[
            ("axes", Attribute::Ints(vec![1])),
            ("keepdims", Attribute::Int(1)),
        ],
    );
    let current_kv = graph.create_value(
        DataType::Float32,
        shape(&[batch.into(), 1.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        current_kv,
        &[("axes", Attribute::Ints(vec![1, 3]))],
    );
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        shape(&[batch.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        logits,
        &[("axes", Attribute::Ints(vec![2]))],
    );

    // Recurrent states are replaced wholesale each step by accumulating the
    // per-forward token sum (broadcast over the feature axes at batch 1).
    let present_conv = graph.create_named_value(
        "present.0.conv_state",
        DataType::Float32,
        shape(&[batch.into(), 4.into(), 3.into()]),
    );
    insert_op(
        &mut graph,
        "Add",
        vec![conv_state, token_sum],
        present_conv,
        &[],
    );
    let present_recurrent = graph.create_named_value(
        "present.0.recurrent_state",
        DataType::Float32,
        shape(&[batch.into(), 2.into(), 4.into(), 4.into()]),
    );
    insert_op(
        &mut graph,
        "Add",
        vec![recurrent_state, token_sum],
        present_recurrent,
        &[],
    );
    let present_key = graph.create_named_value(
        "present.1.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_key, current_kv],
        present_key,
        &[("axis", Attribute::Int(2))],
    );
    let present_value = graph.create_named_value(
        "present.1.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_value, current_kv],
        present_value,
        &[("axis", Attribute::Int(2))],
    );
    for output in [
        logits,
        present_conv,
        present_recurrent,
        present_key,
        present_value,
    ] {
        graph.add_output(output);
    }
    InferenceSession::from_graph(graph).expect("build mutating hybrid decoder")
}

/// Sorted `(name, bytes)` of every recurrent/conv state a session carries, for
/// byte-identity comparison in the commit oracle.
fn recurrent_state_bytes(session: &NativeDecodeSession) -> Vec<(String, Vec<u8>)> {
    let mut names: Vec<String> = session.recurrent_past_names().into_iter().collect();
    names.sort();
    names
        .into_iter()
        .map(|name| {
            let bytes = session
                .past
                .get(&name)
                .expect("recurrent state materialized")
                .as_bytes()
                .to_vec();
            (name, bytes)
        })
        .collect()
}

#[test]
fn native_recurrent_commit_matches_accepted_prefix_replay() {
    // The correctness oracle for speculative recurrent-state commit (vLLM's
    // no-rollback rule): after snapshotting the pre-draft recurrent/conv state,
    // running k drafts, and committing to `j` accepted tokens, the recurrent
    // state must be byte-identical to feeding ONLY those j accepted tokens from
    // the snapshot. Attention KV keeps its ordinary prefix-slice rewind. No real
    // MTP artifact is needed — the synthetic decoder makes the recurrent update a
    // deterministic function of the tokens processed.
    let base_tokens = [5u32, 7, 9];
    let draft_tokens = [2u32, 4, 6]; // k = 3 speculative drafts
    let k = draft_tokens.len();

    for &j in &[0usize, 1, k] {
        // Oracle: from the same base, advance by exactly the j accepted tokens.
        let mut oracle = NativeDecodeSession::from_session(mutating_hybrid_decoder())
            .expect("oracle hybrid decoder loads");
        oracle
            .decode_argmax(&base_tokens, 0)
            .expect("oracle prefill");
        let base_len = oracle.current_len();
        if j > 0 {
            oracle
                .decode_argmax(&draft_tokens[..j], base_len)
                .expect("oracle accepted-prefix advance");
        }
        let oracle_state = recurrent_state_bytes(&oracle);

        // Speculative path: snapshot, run all k drafts through verify, commit(j).
        let mut spec = NativeDecodeSession::from_session(mutating_hybrid_decoder())
            .expect("spec hybrid decoder loads");
        spec.decode_argmax(&base_tokens, 0).expect("spec prefill");
        assert_eq!(spec.current_len(), base_len, "same base length");
        let snapshot = spec
            .snapshot_recurrent_state()
            .expect("snapshot pre-draft recurrent state");
        assert_eq!(snapshot.committed_len(), base_len);
        spec.decode_argmax(&draft_tokens, base_len)
            .expect("spec verify window advances all k drafts");
        // Sanity: after k drafts the state is NOT the accepted-prefix state for
        // j < k, so the commit has real work to do.
        if j < k {
            assert_ne!(
                recurrent_state_bytes(&spec),
                oracle_state,
                "verify window state must differ from the j-accepted state (j={j})"
            );
        }
        spec.commit_recurrent_state_to_accepted(&snapshot, base_len, &draft_tokens[..j])
            .expect("commit recurrent state to accepted prefix");

        assert_eq!(
            spec.current_len(),
            base_len + j,
            "committed logical length equals base + accepted (j={j})"
        );
        assert_eq!(
            recurrent_state_bytes(&spec),
            oracle_state,
            "committed recurrent state must be byte-identical to a j-token replay (j={j})"
        );
    }
}

#[test]
fn native_recurrent_snapshot_requires_recurrent_state() {
    // The primitive is inert on a pure-dense decoder: no recurrent state means
    // no snapshot, so greedy/dense speculative paths never engage it.
    let mut dense = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(true),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("dense decoder loads");
    assert!(!dense.has_recurrent_state());
    assert!(
        dense.snapshot_recurrent_state().is_err(),
        "a pure-dense decoder must refuse a recurrent-state snapshot"
    );
}

#[test]
fn native_verify_then_recurrent_commit_matches_accepted_prefix_replay() {
    // The exact sequence the native speculative driver now performs on a hybrid
    // recurrent target: snapshot the pre-draft recurrent/conv state, run the
    // K-token verify window through `decode_verify` (the driver's real call,
    // which destructively advances the rolling state by K), then commit to the
    // `j` accepted tokens. The committed recurrent state must be byte-identical
    // to a fresh session that decoded only base ++ draft[..j]. Crucially, the
    // pre-#1598 behaviour (a plain `rewind` to base+j after the verify window)
    // would leave recurrent state stranded at the K-token value. The current
    // guard rejects that unsafe request without changing live state; the exact
    // snapshot/accepted-prefix replay path must still match the oracle below.
    let base_tokens = [5u32, 7, 9];
    let draft_tokens = [2u32, 4, 6]; // k = 3 speculative drafts
    let k = draft_tokens.len();

    for &j in &[0usize, 1, k] {
        // Oracle: a fresh session advanced by exactly the j accepted tokens.
        let mut oracle = NativeDecodeSession::from_session(mutating_hybrid_decoder())
            .expect("oracle hybrid decoder loads");
        oracle
            .decode_argmax(&base_tokens, 0)
            .expect("oracle prefill");
        let base_len = oracle.current_len();
        if j > 0 {
            oracle
                .decode_argmax(&draft_tokens[..j], base_len)
                .expect("oracle accepted-prefix advance");
        }
        let oracle_state = recurrent_state_bytes(&oracle);

        // Driver path: prefill base, snapshot, verify K via `decode_verify`,
        // then commit to the accepted prefix.
        let mut spec = NativeDecodeSession::from_session(mutating_hybrid_decoder())
            .expect("spec hybrid decoder loads");
        spec.decode_argmax(&base_tokens, 0).expect("spec prefill");
        assert_eq!(spec.current_len(), base_len, "same base length");
        let snapshot = spec
            .snapshot_recurrent_state()
            .expect("snapshot pre-draft recurrent state");
        spec.decode_verify(&draft_tokens, base_len)
            .expect("verify window advances all k drafts eagerly");
        assert_eq!(
            spec.current_len(),
            base_len + k,
            "verify advances current_len to base + k"
        );

        // Negative control: fixed-shape destructive state is still whole
        // replacement, not prefix-sliceable history. Bare partial rewind must
        // refuse rather than pretend its current K-token state is a j-token one.
        if j < k {
            let mut stale = NativeDecodeSession::from_session(mutating_hybrid_decoder())
                .expect("stale hybrid decoder loads");
            stale.decode_argmax(&base_tokens, 0).expect("stale prefill");
            stale
                .decode_verify(&draft_tokens, base_len)
                .expect("stale verify");
            let all_state_bytes = |decoder: &NativeDecodeSession| {
                let mut tensors = decoder
                    .past
                    .iter()
                    .map(|(name, tensor)| {
                        (
                            name.clone(),
                            tensor.dtype,
                            tensor.shape.clone(),
                            tensor.as_bytes().to_vec(),
                        )
                    })
                    .collect::<Vec<_>>();
                tensors.sort_by(|a, b| a.0.cmp(&b.0));
                tensors
            };
            let before = all_state_bytes(&stale);
            let before_len = stale.current_len();
            let error = stale
                .rewind(base_len + j)
                .expect_err("unsafe bare partial rewind must refuse");
            assert!(
                error.to_string().contains("exact state snapshot"),
                "{error:#}"
            );
            assert_eq!(
                stale.current_len(),
                before_len,
                "refusal preserves full verified logical length"
            );
            assert_eq!(
                all_state_bytes(&stale),
                before,
                "refusal preserves every live KV and replacement tensor byte/shape/dtype"
            );
            assert_ne!(
                recurrent_state_bytes(&stale),
                oracle_state,
                "post-verify state cannot be relabeled as accepted-prefix state (j={j}); exact commit remains load-bearing"
            );
        }

        spec.commit_recurrent_state_to_accepted(&snapshot, base_len, &draft_tokens[..j])
            .expect("commit recurrent state to accepted prefix");
        assert_eq!(
            spec.current_len(),
            base_len + j,
            "committed logical length equals base + accepted (j={j})"
        );
        assert_eq!(
            recurrent_state_bytes(&spec),
            oracle_state,
            "verify+commit recurrent state must byte-match a base++accepted replay (j={j})"
        );
    }
}

#[test]
fn cpu_hybrid_exact_checkpoint_resumes_pending_token_without_replay() -> anyhow::Result<()> {
    use super::sequence_state::{MaterializedPosition, SequenceState};
    use nxrt_memory_api::Tier;

    let mut decoder = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())?;
    let mut serial = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())?;
    let scope = decoder.fixture_state_scope(6)?;
    decoder.bind_semantic_payload_scope(scope.clone())?;
    let memory = scope.memory_governor();
    let base = [1, 2];
    decoder.decode_argmax(&base, 0)?;
    serial.decode_argmax(&base, 0)?;
    let tokens = crate::generation_payload::TokenIds::copy_from(
        crate::ProcessorAllocationScope::standalone(64),
        &[1, 2, 4],
        crate::ProcessorAllocationRole::History,
    )?;
    let available_before_capture = memory.available(Tier::Host);
    let checkpoint = SequenceState::capture(&mut decoder, tokens)?;
    assert_eq!(memory.available(Tier::Host), available_before_capture);
    let anchor = MaterializedPosition(2);
    assert!(
        checkpoint
            .restore_for_continuation(&mut serial, anchor, &[1, 2, 4])
            .unwrap_err()
            .to_string()
            .contains("different decoder")
    );
    let expected = serial.decode(&[4], 2)?;
    for divergent_token in [6, 8] {
        let len = decoder.current_len();
        decoder.decode(&[divergent_token], len)?;
        let before = decoder.current_len();
        let before_state = recurrent_state_bytes(&decoder);
        assert!(
            checkpoint
                .restore_for_continuation(&mut decoder, MaterializedPosition(1), &[1, 2, 4])
                .is_err()
        );
        assert!(
            checkpoint
                .restore_for_continuation(&mut decoder, anchor, &[1, 2, 5])
                .is_err()
        );
        assert_eq!(decoder.current_len(), before);
        {
            let _fault = fail_host_fixed_restore_at(1);
            assert!(
                checkpoint
                    .restore_for_continuation(&mut decoder, anchor, &[1, 2, 4])
                    .unwrap_err()
                    .to_string()
                    .contains("conditioning")
            );
            assert_eq!(decoder.current_len(), before);
            assert_eq!(recurrent_state_bytes(&decoder), before_state);
        }
        let suffix = checkpoint.restore_for_continuation(&mut decoder, anchor, &[1, 2, 4])?;
        assert_eq!(suffix, &[4]);
        assert_eq!(decoder.decode(suffix, anchor.0)?[0], expected[0]);
        assert_eq!(
            recurrent_state_bytes(&decoder),
            recurrent_state_bytes(&serial)
        );
        for (name, tensor) in &decoder.past {
            assert_eq!(tensor.as_bytes(), serial.past[name].as_bytes(), "{name}");
        }
    }
    let available_while_retained = memory.available(Tier::Host);
    drop(checkpoint);
    assert!(memory.available(Tier::Host) > available_while_retained);
    Ok(())
}

/// A hybrid recurrent decoder whose `logits` DEPEND on the incoming (past)
/// recurrent state: `logits[b,s,0] = input_ids[b,s] + reduce_sum(conv_state)`.
///
/// `mutating_hybrid_decoder` proves the *state* is committed correctly, but its
/// logits are state-independent, so it cannot observe the failure mode that once
/// misled a diagnosis: an eager multi-token verify forward run from a STALE
/// (non-restored) recurrent state emits *different* logits than an m=1 greedy
/// step from the correct committed state. This fixture makes that dependence
/// observable so the regression below can assert the driver's snapshot→verify→
/// restore contract is load-bearing for the emitted logits, not only the state.
pub(crate) fn state_coupled_hybrid_decoder() -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");
    let shape = |dims: &[Dim]| -> Shape { dims.to_vec() };

    let input_ids = graph.create_named_value(
        "input_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        shape(&[batch.into(), total.into()]),
    );
    let position_ids = graph.create_named_value(
        "position_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let conv_state = graph.create_named_value(
        "past_key_values.0.conv_state",
        DataType::Float32,
        shape(&[batch.into(), 4.into(), 3.into()]),
    );
    let recurrent_state = graph.create_named_value(
        "past_key_values.0.recurrent_state",
        DataType::Float32,
        shape(&[batch.into(), 2.into(), 4.into(), 4.into()]),
    );
    let past_key = graph.create_named_value(
        "past_key_values.1.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    let past_value = graph.create_named_value(
        "past_key_values.1.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    for input in [
        input_ids,
        attention_mask,
        position_ids,
        conv_state,
        recurrent_state,
        past_key,
        past_value,
    ] {
        graph.add_input(input);
    }

    let cast = graph.create_value(DataType::Float32, shape(&[batch.into(), sequence.into()]));
    insert_op(
        &mut graph,
        "Cast",
        vec![input_ids],
        cast,
        &[("to", Attribute::Int(1))],
    );
    // Per-forward token-sum accumulator, broadcast into each recurrent state.
    let token_sum = graph.create_value(DataType::Float32, shape(&[batch.into(), 1.into()]));
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![cast],
        token_sum,
        &[
            ("axes", Attribute::Ints(vec![1])),
            ("keepdims", Attribute::Int(1)),
        ],
    );
    // logits_base[b,s,0] = input_ids[b,s].
    let logits_base = graph.create_value(
        DataType::Float32,
        shape(&[batch.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        logits_base,
        &[("axes", Attribute::Ints(vec![2]))],
    );
    // state_scalar[b,1,1] = reduce_sum over the PAST conv_state feature axes.
    let state_scalar = graph.create_value(
        DataType::Float32,
        shape(&[batch.into(), 1.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![conv_state],
        state_scalar,
        &[
            ("axes", Attribute::Ints(vec![1, 2])),
            ("keepdims", Attribute::Int(1)),
        ],
    );
    // logits[b,s,0] = input_ids[b,s] + reduce_sum(conv_state): a step-invariant
    // read of the loop-carried recurrent state, so a stale state is observable.
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        shape(&[batch.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Add",
        vec![logits_base, state_scalar],
        logits,
        &[],
    );

    let current_kv = graph.create_value(
        DataType::Float32,
        shape(&[batch.into(), 1.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        current_kv,
        &[("axes", Attribute::Ints(vec![1, 3]))],
    );
    // Recurrent states advance by accumulating the per-forward token sum.
    let present_conv = graph.create_named_value(
        "present.0.conv_state",
        DataType::Float32,
        shape(&[batch.into(), 4.into(), 3.into()]),
    );
    insert_op(
        &mut graph,
        "Add",
        vec![conv_state, token_sum],
        present_conv,
        &[],
    );
    let present_recurrent = graph.create_named_value(
        "present.0.recurrent_state",
        DataType::Float32,
        shape(&[batch.into(), 2.into(), 4.into(), 4.into()]),
    );
    insert_op(
        &mut graph,
        "Add",
        vec![recurrent_state, token_sum],
        present_recurrent,
        &[],
    );
    let present_key = graph.create_named_value(
        "present.1.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_key, current_kv],
        present_key,
        &[("axis", Attribute::Int(2))],
    );
    let present_value = graph.create_named_value(
        "present.1.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_value, current_kv],
        present_value,
        &[("axis", Attribute::Int(2))],
    );
    for output in [
        logits,
        present_conv,
        present_recurrent,
        present_key,
        present_value,
    ] {
        graph.add_output(output);
    }
    InferenceSession::from_graph(graph).expect("build state-coupled hybrid decoder")
}

#[test]
fn native_verify_logits_require_restored_recurrent_state() {
    // Regression oracle for the speculative driver's snapshot→verify→restore
    // contract on a hybrid recurrent target, at the emitted-logits level.
    //
    // The driver snapshots the pre-draft recurrent/conv state, runs the eager
    // verify window from the CURRENT committed state, and — on the accept path —
    // restores that snapshot before re-advancing by the accepted tokens. This
    // test proves the restore is load-bearing for the verify *logits*: an eager
    // verify run from the correctly-committed state is bit-identical to an m=1
    // greedy step, while the SAME verify run from a stale (non-restored)
    // recurrent state diverges. (An earlier diagnosis mistook the stale-state
    // artifact of a verify probe that skipped this restore for a non-existent
    // "main-exec recurrent continuity" bug; this fixes the probe's oracle and
    // pins the true contract.)
    let base_tokens = [5u32, 7, 9];
    for k in [1usize, 3] {
        let drafts: Vec<u32> = (0..k).map(|i| 2 * (i as u32 + 1)).collect();

        // Reference: the m=1 greedy logit row at `base_len` from the committed
        // state S_base (the row a plain greedy step would emit).
        let mut reference = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())
            .expect("reference hybrid decoder loads");
        reference
            .decode_argmax(&base_tokens, 0)
            .expect("reference prefill");
        let base_len = reference.current_len();
        let m1 = reference
            .decode(&[drafts[0]], base_len)
            .expect("reference m=1 greedy step");
        let m1_row0 = m1[0][0];

        let mut spec = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())
            .expect("spec hybrid decoder loads");
        spec.decode_argmax(&base_tokens, 0).expect("spec prefill");
        assert_eq!(spec.current_len(), base_len);
        let snapshot = spec
            .snapshot_recurrent_state()
            .expect("snapshot pre-draft recurrent state");

        // (1) Verify from the CURRENT committed state (== S_base) matches greedy.
        let good = spec
            .decode_verify(&drafts, base_len)
            .expect("verify from committed state");
        assert_eq!(
            good[0][0].to_bits(),
            m1_row0.to_bits(),
            "verify row 0 from the committed recurrent state must bit-match the m=1 greedy \
             logit (k={k})"
        );

        // (2) A bare partial rewind must refuse without changing any live
        // state: replacement recurrent tensors cannot be prefix-sliced.
        let all_state = |decoder: &NativeDecodeSession| {
            let mut tensors = decoder
                .past
                .iter()
                .map(|(name, tensor)| {
                    (
                        name.clone(),
                        tensor.dtype,
                        tensor.shape.clone(),
                        tensor.as_bytes().to_vec(),
                    )
                })
                .collect::<Vec<_>>();
            tensors.sort_by(|a, b| a.0.cmp(&b.0));
            tensors
        };
        let verified_len = spec.current_len();
        assert_eq!(verified_len, base_len + k);
        let verified_state = all_state(&spec);
        let error = spec
            .rewind(base_len)
            .expect_err("bare rewind cannot reconstruct recurrent replacement state");
        assert!(
            error.to_string().contains("exact state snapshot"),
            "{error:#}"
        );
        assert_eq!(spec.current_len(), verified_len);
        assert_eq!(all_state(&spec), verified_state);

        // (3) Deliberately construct a stale-state NEGATIVE FIXTURE in another
        // real decoder: retain base KV/length, but install the actual post-verify
        // recurrent snapshot. This does not bypass the public rewind guard or
        // claim that such a mixed state is a valid speculative commit.
        let post_verify = spec
            .snapshot_recurrent_state()
            .expect("snapshot actual post-verify recurrent state");
        let mut stale = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())
            .expect("stale-control hybrid decoder loads");
        stale
            .decode_argmax(&base_tokens, 0)
            .expect("stale-control base prefill");
        stale
            .restore_recurrent_state(&post_verify)
            .expect("install post-verify recurrent state into negative fixture");
        assert_eq!(stale.current_len(), base_len);
        assert_eq!(recurrent_state_bytes(&stale), recurrent_state_bytes(&spec));
        let stale_logits = stale
            .decode_verify(&drafts, base_len)
            .expect("verify intentionally stale recurrent fixture");
        assert_ne!(
            stale_logits[0][0].to_bits(),
            m1_row0.to_bits(),
            "verify row 0 from a STALE recurrent state must diverge from greedy — the restore \
             is load-bearing (k={k})"
        );

        // (4) Restore through the real driver's exact snapshot/accepted-prefix
        // commit path. Accepting no drafts reinstates S_base and its KV cursor.
        spec.commit_recurrent_state_to_accepted(&snapshot, base_len, &[])
            .expect("restore exact committed boundary with zero accepted drafts");
        assert_eq!(spec.current_len(), base_len);
        let restored = spec
            .decode_verify(&drafts, base_len)
            .expect("verify from restored recurrent state");
        assert_eq!(
            restored[0][0].to_bits(),
            m1_row0.to_bits(),
            "verify row 0 after restoring the committed recurrent state must bit-match the m=1 \
             greedy logit (k={k})"
        );
    }
}

#[test]
fn native_decoder_auto_derives_hybrid_state_io() {
    // A hybrid decoder with NO declared `io:` must load via the graph-derived
    // fallback: token/mask/position/logits bound by conventional name, dense KV
    // for layer 1, and the layer-0 recurrent ports classified as loop-carried
    // state pairs. This is the exact gap that blocked qwen3.x hybrids (#384).
    NativeDecodeSession::from_session(tiny_hybrid_decoder())
        .expect("hybrid decoder auto-derives its decoder-state io from the graph");
}

pub(super) fn fixed_test_decoder(capacity: usize) -> anyhow::Result<NativeDecodeSession> {
    use nxrt_metadata::{
        BatchLayout, DecoderStateGroup, DecoderStateInitializer, DecoderStateInitializerOrigin,
        DecoderStatePort, LiteralValue, LoopStatePair, ScalarValue, ShapeRecurrence, StateAliasing,
        StateGroupCapabilities, StateReuse, TensorContract, TensorDimension,
    };

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    let batch = graph.intern_symbol("batch");
    let rows = graph.intern_symbol("rows");
    let step_shape = vec![batch.into(), rows.into()];
    let scatter_shape = vec![batch.into(), rows.into(), 1.into()];
    let state_shape = vec![batch.into(), capacity.into(), 1.into()];
    let ids = graph.create_named_value("ids", DataType::Int64, step_shape.clone());
    let positions = graph.create_named_value("positions", DataType::Int64, step_shape.clone());
    let past = graph.create_named_value("history", DataType::Float32, state_shape.clone());
    for input in [ids, positions, past] {
        graph.add_input(input);
    }
    let row = graph.create_named_value("row", DataType::Float32, step_shape);
    let updates = graph.create_named_value("updates", DataType::Float32, scatter_shape.clone());
    let indices = graph.create_named_value("indices", DataType::Int64, scatter_shape);
    let present = graph.create_named_value("updated", DataType::Float32, state_shape);
    let logits =
        graph.create_named_value("scores", DataType::Float32, vec![batch.into(), 1.into()]);
    insert_op(
        &mut graph,
        "Cast",
        vec![ids],
        row,
        &[("to", Attribute::Int(1))],
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![row],
        updates,
        &[("axes", Attribute::Ints(vec![2]))],
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![positions],
        indices,
        &[("axes", Attribute::Ints(vec![2]))],
    );
    insert_op(
        &mut graph,
        "ScatterElements",
        vec![past, indices, updates],
        present,
        &[("axis", Attribute::Int(1))],
    );
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![present],
        logits,
        &[
            ("axes", Attribute::Ints(vec![1])),
            ("keepdims", Attribute::Int(0)),
        ],
    );
    graph.add_output(logits);
    graph.add_output(present);

    let contract = TensorContract {
        dtype: "float32".into(),
        shape: vec![
            TensorDimension::Symbol("batch".into()),
            TensorDimension::Fixed(capacity as i64),
            TensorDimension::Fixed(1),
        ],
        optional: false,
        batch_layout: BatchLayout::RequestAligned { axis: 0 },
        padding: Vec::new(),
    };
    let io = DecoderAbi {
        sequence_source: Some(SequenceInputKind::TokenIds),
        token_input: Some("ids".into()),
        position_ids_input: Some("positions".into()),
        logits_output: Some("scores".into()),
        state_pairs: Some(vec![LoopStatePair {
            input: "history".into(),
            output: "updated".into(),
        }]),
        state_groups: vec![DecoderStateGroup {
            name: "attention".into(),
            kind: StateKind::FullAttention,
            properties: None,
            sequence_axis: None,
            layout: "explicit".into(),
            aliasing: StateAliasing::Forbidden,
            update: Some(StateUpdate::Replace),
            reuse: StateReuse {
                prefix_reusable: false,
                evictable_prefix: false,
            },
            capabilities: StateGroupCapabilities {
                rollback_positions: None,
                snapshot: true,
                fork: true,
                cascade: Default::default(),
            },
            quantization: None,
            ports: vec![DecoderStatePort {
                contract: contract.clone(),
                recurrence: ShapeRecurrence::Invariant,
                maximum_extent: None,
                initializer: Some(DecoderStateInitializer {
                    origin: DecoderStateInitializerOrigin::Literal,
                    contract,
                    value: LiteralValue::Scalar(ScalarValue::Float(0.0)),
                }),
                role: None,
                layer: Some(0),
                batch_axis: Some(0),
                input: "history".into(),
                output: "updated".into(),
            }],
        }],
        ..Default::default()
    };
    let mut decoder = NativeDecodeSession::from_session_with_cuda_options_and_io(
        session_from_graph(graph),
        NativeDecodeCudaOptions {
            metadata_max_len: Some(capacity),
            ..Default::default()
        },
        Some(&io),
        None,
    )?;
    decoder.set_prefill_chunk_size(Some(1));
    Ok(decoder)
}

#[test]
fn fixed_prefix_transfer_preserves_ownership_and_refuses_incompatible_state() -> anyhow::Result<()>
{
    let mut source = fixed_test_decoder(4)?;
    let mut target = fixed_test_decoder(4)?;
    source.decode(&[3, 5], 0)?;
    let original = source.past.version().unwrap();
    let seed = target.past.version().unwrap();
    assert!(source.transfer_fixed_prefix_to(&mut target).is_err());
    source.fixed_prefix_identity = Some([1; 32]);
    target.fixed_prefix_identity = Some([2; 32]);
    assert!(source.transfer_fixed_prefix_to(&mut target).is_err());
    target.fixed_prefix_identity = source.fixed_prefix_identity;
    let mut smaller = fixed_test_decoder(2)?;
    smaller.fixed_prefix_identity = source.fixed_prefix_identity;
    assert!(source.transfer_fixed_prefix_to(&mut smaller).is_err());
    let retained = source.past.clone();
    assert!(source.transfer_fixed_prefix_to(&mut target).is_err());
    drop(retained);
    assert!(original.matches(&source.past) && seed.matches(&target.past));
    drop((original, seed));
    let ptr = |session: &NativeDecodeSession| Arc::as_ptr(&session.past["history"]);
    let before = (ptr(&source), ptr(&target));
    source.transfer_fixed_prefix_to(&mut target)?;
    assert_eq!((source.current_len(), target.current_len()), (0, 2));
    assert_eq!((ptr(&target), ptr(&source)), before);
    assert_eq!(target.decode(&[7], 2)?[0][0], 15.);
    assert_eq!(source.decode(&[4], 0)?[0][0], 4.);
    assert!(source.transfer_fixed_prefix_to(&mut target).is_err());
    Ok(())
}

#[test]
fn fixed_attention_context_refusal_preserves_committed_history() -> anyhow::Result<()> {
    let mut small = fixed_test_decoder(2)?;
    let mut large = fixed_test_decoder(4)?;
    assert_eq!(
        small.decode(&[3], 0)?[0][0].to_bits(),
        large.decode(&[3], 0)?[0][0].to_bits()
    );
    let before = recurrent_state_bytes(&small);
    assert!(!before.is_empty());
    for error in [
        small
            .decode(&[5, 7], 1)
            .expect_err("logits must refuse before chunking"),
        small
            .decode_argmax(&[5, 7], 1)
            .expect_err("argmax must refuse before chunking"),
    ] {
        let message = error.to_string();
        assert!(
            message.contains("append 2 positions to 1 committed positions"),
            "{message}"
        );
        assert!(
            message.contains("prepared context limit is 2")
                && message.contains("replay the history"),
            "{message}"
        );
    }
    assert_eq!(small.current_len(), 1);
    assert_eq!(recurrent_state_bytes(&small), before);
    let last_small = small.decode(&[5], 1)?[0][0].to_bits();
    assert_eq!(last_small, large.decode(&[5], 1)?[0][0].to_bits());
    assert_eq!(last_small, 8.0_f32.to_bits());
    assert_eq!(large.decode(&[7], 2)?[0][0].to_bits(), 15.0_f32.to_bits());
    assert!(small.decode(&[7], 2).is_err());
    assert_eq!(small.current_len(), 2);

    let full = recurrent_state_bytes(&small);
    assert_eq!(
        small.embedding_hidden_sequence(&[3, 5], Some("scores"))?.1,
        [8.0]
    );
    let batch = small.run_fused_batch_forward(&[3, 5, 7], 1)?;
    assert_eq!(
        batch.iter().map(|row| row[0]).collect::<Vec<_>>(),
        [3.0, 5.0, 7.0]
    );
    for (error, range) in [
        (
            small
                .embedding_hidden_sequence(&[3, 5, 7], Some("scores"))
                .expect_err("embedding must refuse the first oversized sequence"),
            "append 3 positions to 0 committed positions",
        ),
        (
            small
                .run_fused_batch_forward(&[7], 2)
                .expect_err("fused batch must refuse a write past the last slot"),
            "append 1 positions to 2 committed positions",
        ),
    ] {
        let message = error.to_string();
        assert!(
            message.contains(range)
                && message.contains("prepared context limit is 2")
                && message.contains("replay the history"),
            "{error:#}"
        );
    }
    assert_eq!(small.current_len(), 2);
    assert_eq!(recurrent_state_bytes(&small), full);
    Ok(())
}

#[test]
fn native_kv_mirror_gate_excludes_hybrid_recurrent_decoders() {
    // #695: prefix/KV-mirror reuse restores only attention KV. A hybrid
    // recurrent decoder's unmasked conv/recurrent state is NOT reconstructed
    // from a reused prefix (only re-zeroed on a full reset), so a mirrored
    // continuation would run a fresh-zero recurrent state against a reused
    // attention prefix and silently emit wrong logits. The mirror-support gate
    // must therefore decline (forcing a full recompute) whenever recurrent
    // state is present — detected generically from graph metadata, no model
    // name. Single-shot generation never consults these gates, so it is
    // unaffected.
    let hybrid = NativeDecodeSession::from_session(tiny_hybrid_decoder())
        .expect("hybrid decoder loads via graph-derived io");
    assert!(
        hybrid.has_recurrent_state(),
        "tiny_hybrid_decoder carries conv/recurrent state"
    );
    assert!(
        !hybrid.supports_host_kv_mirror(),
        "host KV-mirror reuse must be disabled for hybrid recurrent decoders (#695)"
    );
    assert!(
        !hybrid.supports_device_kv_mirror(),
        "device KV-mirror reuse must be disabled for hybrid recurrent decoders (#695)"
    );

    // Control: a pure-dense rank-4 f32 decoder has no recurrent state, so the
    // host mirror path stays enabled — the gate fires ONLY on recurrent models.
    let dense = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(true),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("dense decoder loads with explicit io");
    assert!(
        !dense.has_recurrent_state(),
        "tiny_decoder is pure-dense attention KV"
    );
    assert!(
        dense.supports_host_kv_mirror(),
        "pure-dense host decoders keep KV-mirror reuse enabled"
    );
}

#[test]
fn native_decoder_auto_derive_skips_dense_ambiguous_decoder() {
    // The fallback's safety gate: a pure-dense decoder derives ZERO state pairs,
    // so auto-derive declines and the model keeps its existing shape-inference
    // path — which still fails on the ambiguous token input exactly as before.
    // This proves the fallback never over-fires on models that load today.
    let error = match NativeDecodeSession::from_session(tiny_decoder(false)) {
        Ok(_) => panic!("dense ambiguous decoder must still require explicit token_input"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("token_input"), "{error:#}");
}

pub(super) fn target_io(sequence_source: SequenceInputKind) -> DecoderAbi {
    DecoderAbi {
        sequence_source: Some(sequence_source),
        kv_ownership: Some(KvOwnership::Owned),
        kv_layout: None,
        token_input: (sequence_source == SequenceInputKind::TokenIds).then(|| "input_ids".into()),
        inputs_embeds_input: (sequence_source == SequenceInputKind::InputsEmbeds)
            .then(|| "embedded_sequence".into()),
        attention_mask_input: Some("attention_mask".into()),
        position_ids_input: None,
        logits_indices_input: None,
        valid_tokens_input: None,
        logits_output: Some("logits".into()),
        hidden_output: None,
        kv_inputs: Some(vec!["cache_key".into()]),
        kv_outputs: Some(vec!["next_key".into()]),
        encoder_hidden_states_input: None,
        audio_features_input: None,
        cross_kv_inputs: None,
        cross_kv_outputs: None,
        state_pairs: None,
        optional_inputs: BTreeMap::new(),
        static_cache: None,
        state_groups: Vec::new(),
        auxiliary_outputs: Vec::new(),
        aliasing: None,
    }
}

pub(super) fn tiny_decoder_io() -> DecoderAbi {
    DecoderAbi {
        sequence_source: Some(SequenceInputKind::TokenIds),
        kv_ownership: Some(KvOwnership::Owned),
        kv_layout: None,
        token_input: Some("input_ids".into()),
        inputs_embeds_input: None,
        attention_mask_input: Some("attention_mask".into()),
        position_ids_input: Some("position_ids".into()),
        logits_indices_input: None,
        valid_tokens_input: None,
        logits_output: Some("logits".into()),
        hidden_output: None,
        kv_inputs: Some(vec![
            "past_key_values.0.key".into(),
            "past_key_values.0.value".into(),
        ]),
        kv_outputs: Some(vec!["present.0.key".into(), "present.0.value".into()]),
        encoder_hidden_states_input: None,
        audio_features_input: None,
        cross_kv_inputs: None,
        cross_kv_outputs: None,
        state_pairs: None,
        optional_inputs: BTreeMap::new(),
        static_cache: None,
        state_groups: Vec::new(),
        auxiliary_outputs: Vec::new(),
        aliasing: None,
    }
}

#[test]
fn native_decoder_requires_explicit_ambiguous_io() {
    let error = match NativeDecodeSession::from_session(tiny_decoder(false)) {
        Ok(_) => panic!("ambiguous decoder roles must require metadata"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("token_input"), "{error:#}");
}

pub(super) fn tiny_embedding_target(with_routed_input: bool) -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");
    let embedded_sequence = graph.create_named_value(
        "embedded_sequence",
        DataType::Float32,
        vec![batch.into(), sequence.into(), 1.into()],
    );
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        vec![batch.into(), total.into()],
    );
    let routed = with_routed_input.then(|| {
        graph.create_named_value(
            "routed_features",
            DataType::Float32,
            vec![batch.into(), sequence.into(), 1.into()],
        )
    });
    let cache_key = graph.create_named_value(
        "cache_key",
        DataType::Float32,
        vec![batch.into(), 1.into(), past.into(), 1.into()],
    );
    graph.add_input(embedded_sequence);
    graph.add_input(attention_mask);
    if let Some(routed) = routed {
        graph.add_input(routed);
    }
    graph.add_input(cache_key);

    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![batch.into(), sequence.into(), 1.into()],
    );
    if let Some(routed) = routed {
        insert_op(
            &mut graph,
            "Add",
            vec![embedded_sequence, routed],
            logits,
            &[],
        );
    } else {
        insert_op(&mut graph, "Identity", vec![embedded_sequence], logits, &[]);
    }
    let next_key = graph.create_named_value(
        "next_key",
        DataType::Float32,
        vec![1.into(), 1.into(), 2.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "Constant",
        vec![],
        next_key,
        &[(
            "value",
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float32,
                vec![1, 1, 2, 1],
                vec![0; 2 * std::mem::size_of::<f32>()],
            )),
        )],
    );
    for output in [logits, next_key] {
        graph.add_output(output);
    }
    session_from_graph(graph)
}

fn tiny_step_producer() -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let input = graph.create_named_value(
        "producer_input",
        DataType::Float32,
        vec![1.into(), 2.into(), 1.into()],
    );
    let output = graph.create_named_value(
        "producer_output",
        DataType::Float32,
        vec![1.into(), 2.into(), 1.into()],
    );
    graph.add_input(input);
    insert_op(&mut graph, "Identity", vec![input], output, &[]);
    graph.add_output(output);
    session_from_graph(graph)
}

fn session_from_graph(graph: Graph) -> InferenceSession {
    let bytes = onnx_std::Model::new(graph)
        .to_proto()
        .expect("serialize ONNX model")
        .encode_to_vec();
    InferenceSession::builder()
        .model_bytes(bytes)
        .build()
        .expect("load ONNX model")
}

#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
enum AuxOutput {
    /// Static `[1, 1]` auxiliary output produced by `Cast(input_ids)`. The
    /// original capture-safe smoke case: no symbolic dims to reason about.
    StaticUnit,
    /// `[batch, 1]` auxiliary output whose leading dim is a *genuine*
    /// symbolic `batch` dim shared with `input_ids`. It resolves to `1` at
    /// decode, so it is structurally a decode unit and capture must still
    /// succeed with the output persistently bound (collapsed to `[1, 1]`).
    SymbolicBatch,
    /// `[1, total_seq]` auxiliary output produced by `Cast(attention_mask)`,
    /// whose trailing dim is the symbolic `total_seq` dim. That dim grows
    /// with the sequence and is NOT batch/query-seq, so F1 must decline to
    /// persistently bind it (collapsing to `[1, 1]` would under-allocate)
    /// and fall back to eager, where the executor JIT-sizes it each step.
    SymbolicTotalSeq,
    /// `[logits_rows]` auxiliary output produced by `Cast(logits_indices)`.
    /// Captured decode binds `logits_indices` to one row, so its row symbol is
    /// a decode unit and the output stays persistently bindable.
    SymbolicLogitsRows,
}

#[cfg(feature = "native-cuda")]
fn capture_safe_cuda_decoder(
    graph_capture: bool,
    max_len: usize,
) -> anyhow::Result<NativeDecodeSession> {
    build_cuda_decoder(graph_capture, max_len, AuxOutput::StaticUnit)
}

#[cfg(feature = "gpu-tests")]
#[test]
fn cuda_routed_embeddings_use_physical_rows_and_positions() -> anyhow::Result<()> {
    use prost::Message;

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let rows = graph.intern_symbol("rows");
    let past = graph.intern_symbol("past");
    let total = graph.intern_symbol("total");
    let embeds = graph.create_named_value(
        "embeds",
        DataType::Float32,
        vec![1.into(), rows.into(), 1.into()],
    );
    let coordinates =
        graph.create_named_value("coordinates", DataType::Int64, vec![1.into(), rows.into()]);
    graph.add_input(embeds);
    graph.add_input(coordinates);

    let coords_f32 = graph.create_value(DataType::Float32, vec![1.into(), rows.into()]);
    insert_op(
        &mut graph,
        "Cast",
        vec![coordinates],
        coords_f32,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    let axis = |graph: &mut Graph, name, value: i64| {
        let id = graph.create_named_value(name, DataType::Int64, static_shape([1]));
        graph.set_initializer(
            id,
            nxrt_ir::WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], value.to_le_bytes().to_vec()).into(),
            ),
        );
        id
    };
    let pos_axis = axis(&mut graph, "pos_axis", 2);
    let kv_axis = axis(&mut graph, "kv_axis", 1);
    let coords_3d = graph.create_value(DataType::Float32, vec![1.into(), rows.into(), 1.into()]);
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![coords_f32, pos_axis],
        coords_3d,
        &[],
    );
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![1.into(), rows.into(), 1.into()],
    );
    insert_op(&mut graph, "Add", vec![embeds, coords_3d], logits, &[]);
    graph.add_output(logits);
    let current = graph.create_value(
        DataType::Float32,
        vec![1.into(), 1.into(), rows.into(), 1.into()],
    );
    insert_op(&mut graph, "Unsqueeze", vec![embeds, kv_axis], current, &[]);
    let k = ["past_key_values.0.key", "past_key_values.0.value"];
    let v = ["present.0.key", "present.0.value"];
    for (old, new) in k.into_iter().zip(v) {
        let old = graph.create_named_value(
            old,
            DataType::Float32,
            vec![1.into(), 1.into(), past.into(), 1.into()],
        );
        let new = graph.create_named_value(
            new,
            DataType::Float32,
            vec![1.into(), 1.into(), total.into(), 1.into()],
        );
        graph.add_input(old);
        insert_op(
            &mut graph,
            "Concat",
            vec![old, current],
            new,
            &[("axis", Attribute::Int(2))],
        );
        graph.add_output(new);
    }
    let bytes = onnx_std::Model::new(graph).to_proto()?.encode_to_vec();
    let session = InferenceSession::builder()
        .model_bytes(bytes)
        .device(DevicePreference::Gpu { index: Some(0) })
        .build()
        .context("build routed-embeddings CUDA fixture; enable CUDA on the test device")?;
    let io = DecoderAbi {
        sequence_source: Some(nxrt_metadata::SequenceInputKind::InputsEmbeds),
        inputs_embeds_input: Some("embeds".into()),
        position_ids_input: Some("coordinates".into()),
        logits_output: Some("logits".into()),
        kv_inputs: Some(k.map(str::to_owned).to_vec()),
        kv_outputs: Some(v.map(str::to_owned).to_vec()),
        ..Default::default()
    };
    let mut decoder = NativeDecodeSession::from_session_with_cuda_options_and_io(
        session,
        NativeDecodeCudaOptions {
            kv_max_len: Some(16),
            graph_capture: Some(true),
            ..Default::default()
        },
        Some(&io),
        None,
    )?;
    let embeddings = Tensor::from_f32(&[1, 3, 1], &[1.0, 2.0, 3.0])?;
    let positions = Tensor::from_i64(&[1, 3], &[10, 7, 30])?;
    let routed = [
        ("embeds".into(), embeddings),
        ("coordinates".into(), positions),
    ];
    assert_eq!(
        decoder.decode_argmax_with_step_inputs(&[7], 0, &routed)?,
        None
    );
    decoder
        .prepare_cuda_prefill_workspace_with_step_inputs(&[7], 0, &routed)?
        .require_complete()?;
    let logits = decoder.decode_cuda(&[7], 0, &routed, false)?;
    assert_eq!(logits, vec![vec![11.0], vec![9.0], vec![33.0]]);
    assert_eq!(decoder.current_len, 3);
    decoder.reset()?;
    let mut state = NativeLoopState {
        prompt_tokens: vec![7],
        pending_tokens: vec![7],
        device_loop_k: 0,
        lookahead: Default::default(),
    };
    let bindings = std::collections::BTreeMap::from([
        ("embeds".into(), "producer.embeds".into()),
        ("coordinates".into(), "producer.coordinates".into()),
    ]);
    let values = crate::pipeline::PipelineTensors::from([
        (
            "producer.embeds".into(),
            nxrt_model_io::Value::from_slice_f32(&[1.0, 2.0, 3.0], &[1, 3, 1])?,
        ),
        (
            "producer.coordinates".into(),
            nxrt_model_io::Value::from_slice_i64(&[10, 7, 30], &[1, 3])?,
        ),
    ]);
    let mut loop_adapter = NativeLoopAdapter {
        session: &mut decoder,
        state: &mut state,
        resident: None,
    };
    assert!(loop_adapter.needs_workflow_inputs(&bindings, &values));
    let result = loop_adapter.next_logits_with_workflow_inputs("decoder", &bindings, &values)?;
    assert_eq!(result.as_slice(), &[33.0]);
    assert_eq!(decoder.current_len, 3);
    assert_eq!(state.prompt_tokens, [7]);
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn build_cuda_decoder(
    graph_capture: bool,
    max_len: usize,
    aux: AuxOutput,
) -> anyhow::Result<NativeDecodeSession> {
    build_cuda_decoder_with_fixed_state(graph_capture, Some(max_len), aux, false)
}

#[cfg(feature = "native-cuda")]
fn build_cuda_decoder_with_fixed_state(
    graph_capture: bool,
    kv_max_len: Option<usize>,
    aux: AuxOutput,
    fixed_state: bool,
) -> anyhow::Result<NativeDecodeSession> {
    use prost::Message;

    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let batch = graph.intern_symbol("batch");
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");
    let logits_rows = graph.intern_symbol("logits_rows");

    // input_ids declares a symbolic batch dim for the SymbolicBatch case so
    // the aux output can legitimately *share* it; it is bound to `[1, 1]` at
    // decode regardless, so the other cases are unaffected.
    let input_ids_shape = match aux {
        AuxOutput::SymbolicBatch => vec![batch.into(), 1.into()],
        _ => vec![1.into(), 1.into()],
    };
    let input_ids = graph.create_named_value("input_ids", DataType::Int64, input_ids_shape);
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        vec![1.into(), total.into()],
    );
    let position_ids =
        graph.create_named_value("position_ids", DataType::Int64, vec![1.into(), 1.into()]);
    let past_key = graph.create_named_value(
        "past_key_values.0.key",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    let past_value = graph.create_named_value(
        "past_key_values.0.value",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    for input in [
        input_ids,
        attention_mask,
        position_ids,
        past_key,
        past_value,
    ] {
        graph.add_input(input);
    }
    let logits_indices = matches!(aux, AuxOutput::SymbolicLogitsRows).then(|| {
        let value =
            graph.create_named_value("logits_indices", DataType::Int64, vec![logits_rows.into()]);
        graph.add_input(value);
        value
    });
    let conv_state = fixed_state.then(|| {
        let value = graph.create_named_value(
            "past_key_values.0.conv_state",
            DataType::Float16,
            vec![1.into(), 4.into(), 3.into()],
        );
        graph.add_input(value);
        value
    });

    let logits = graph.create_named_value("logits", DataType::Float32, vec![1.into(), 1.into()]);
    insert_op(
        &mut graph,
        "Cast",
        vec![input_ids],
        logits,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    let present_key = graph.create_named_value(
        "present.0.key",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "Cast",
        vec![past_key],
        present_key,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    let present_value = graph.create_named_value(
        "present.0.value",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "Cast",
        vec![past_value],
        present_value,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    // Auxiliary output geometry drives the F1 structural analysis.
    let (aux_shape, aux_source): (Vec<Dim>, _) = match aux {
        AuxOutput::StaticUnit => (vec![1.into(), 1.into()], input_ids),
        AuxOutput::SymbolicBatch => (vec![batch.into(), 1.into()], input_ids),
        AuxOutput::SymbolicTotalSeq => (vec![1.into(), total.into()], attention_mask),
        AuxOutput::SymbolicLogitsRows => (
            vec![logits_rows.into()],
            logits_indices.expect("logits_indices input for SymbolicLogitsRows"),
        ),
    };
    let auxiliary = graph.create_named_value("auxiliary_state", DataType::Float32, aux_shape);
    insert_op(
        &mut graph,
        "Cast",
        vec![aux_source],
        auxiliary,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    for output in [logits, present_key, present_value, auxiliary] {
        graph.add_output(output);
    }
    if let Some(conv_state) = conv_state {
        let present_conv_state = graph.create_named_value(
            "present.0.conv_state",
            DataType::Float16,
            vec![1.into(), 4.into(), 3.into()],
        );
        insert_op(
            &mut graph,
            "Identity",
            vec![conv_state],
            present_conv_state,
            &[],
        );
        graph.add_output(present_conv_state);
    }

    let model = onnx_std::Model::new(graph).to_proto()?.encode_to_vec();
    let session = InferenceSession::builder()
        .model_bytes(model)
        .device(DevicePreference::Gpu { index: Some(0) })
        .build()
        .context("build capture-safe CUDA decoder")?;
    if fixed_state {
        let mut io = tiny_decoder_io();
        io.state_pairs = Some(vec![LoopStatePair {
            input: "past_key_values.0.conv_state".into(),
            output: "present.0.conv_state".into(),
        }]);
        NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
            session,
            kv_max_len,
            Some(&io),
        )
    } else {
        NativeDecodeSession::from_session_with_cuda_options_and_io(
            session,
            NativeDecodeCudaOptions {
                decode_batch: None,
                kv_max_len,
                metadata_max_len: None,
                graph_capture: Some(graph_capture),
                weight_offload_enabled: None,
                weight_offload_stable_va: None,
            },
            Some(&DecoderAbi {
                logits_indices_input: logits_indices.map(|_| "logits_indices".into()),
                ..tiny_decoder_io()
            }),
            None,
        )
    }
}

/// Build the synthetic single-layer CUDA decoder with **no** KV length bound:
/// neither an explicit `kv_max_len` nor model `metadata_max_len`, so
/// `resolve_cuda_kv_capacity` returns the deliberate `usize::MAX` "unbounded
/// until growth fails" sentinel. This is the shape a model with no declared
/// `max_sequence_length` produces on the non-VMM native-CUDA decode path. We go
/// through the `fixed_state` builder purely because it declares the graph
/// decode ABI ports explicitly via `tiny_decoder_io()`; the default (non-VMM)
/// KV path is unaffected by the extra recurrent state pair, so
/// `kv_commits_on_demand` stays false and this reproduces the metadata-less
/// non-VMM construction exactly.
#[cfg(feature = "native-cuda")]
fn build_cuda_decoder_unbounded() -> anyhow::Result<NativeDecodeSession> {
    build_cuda_decoder_with_fixed_state(false, None, AuxOutput::StaticUnit, true)
}

/// Regression for the first-bad-commit #682 (`9fd7ee56`): `DecodeCudaState::new`
/// computed `full_mask_bytes = batch × capacity.max_len × size_of::<i64>()`
/// unconditionally. For a model with no `max_sequence_length` metadata,
/// `capacity.max_len` is `usize::MAX` (the intended "unbounded until growth
/// fails" sentinel), so that product overflowed and aborted construction with
/// `full CUDA mask reservation size overflow` — even on the non-VMM path, whose
/// mask binding never uses the full-reservation extent at all. The fix computes
/// `full_mask_bytes` only inside the `kv_commits_on_demand` (VMM) branch that
/// consumes it. This test drives the real construction and goes RED (with that
/// exact overflow error) if the computation is hoisted back out of the branch.
#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_decoder_constructs_with_unbounded_metadata_less_capacity() -> anyhow::Result<()> {
    if std::env::var_os("ONNX_GENAI_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set ONNX_GENAI_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    let session = build_cuda_decoder_unbounded().context(
        "native CUDA decoder must construct on the non-VMM path when the KV capacity is \
         unbounded (a model with no max_sequence_length metadata)",
    )?;

    let state = session.cuda.as_ref().expect("CUDA decode state");
    // The unbounded sentinel must survive into the resolved capacity — this is
    // the value whose reservation multiply overflowed before the fix.
    assert_eq!(
        state.capacity.max_len,
        usize::MAX,
        "a metadata-less model must keep the unbounded-until-growth-fails sentinel"
    );
    // The mask binding still exists and is the non-VMM full `[1, max_len]`
    // allocation (bindings[0] is the attention mask island).
    assert!(
        !state.bindings.is_empty(),
        "the attention-mask binding must be constructed"
    );
    Ok(())
}

/// Regression for issue #1266: the **VMM** half of the metadata-less overflow
/// that #1264 deliberately left unfixed.
///
/// On the VMM path (`ONNX_GENAI_CUDA_VMM=1`) `DecodeCudaState::new` reserves the
/// full logical mask island (`batch × capacity.max_len × i64`) and the full KV
/// extent (`full_vmm_kv_allocation_bytes(..., capacity.max_len)`) up front. For
/// a model with no `max_sequence_length` metadata `capacity.max_len` is
/// `usize::MAX`, so — unlike the non-VMM path where the value is dead — these
/// reservation multiplies are *live* and overflow, aborting construction with
/// `full CUDA mask reservation size overflow` / `full VMM-backed CUDA KV
/// reservation size overflow`.
///
/// The fix resolves the `usize::MAX` sentinel to a concrete device-memory bound
/// (`device_free / bytes_per_token`) *only for the VMM reservation* — the
/// reservation is virtual-only, so an over-large-but-finite bound is nearly
/// free, and growth still fails at the same physical ceiling. The sentinel
/// itself is left intact (asserted below), so the non-VMM grow-until-OOM
/// contract is unchanged.
///
/// This test goes RED (with the overflow above) if the bound resolution is
/// removed and `capacity.max_len` is fed to the reservations again. The
/// `kv_commits_on_demand()` assertion guarantees the test really is on the VMM
/// path — without it a silent fall back to the eager path would make the test
/// prove nothing.
#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_vmm_decoder_constructs_with_unbounded_metadata_less_capacity() -> anyhow::Result<()>
{
    if std::env::var_os("ONNX_GENAI_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set ONNX_GENAI_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }
    let _guard = env_lock()
        .lock()
        .expect("CUDA smoke env mutex should not be poisoned");

    // VMM on (commit-on-demand path), and crucially NO ONNX_GENAI_CUDA_KV_MAX_LEN
    // and no model metadata, so `resolve_cuda_kv_capacity` keeps the unbounded
    // `usize::MAX` sentinel and the VMM reservation is the live overflow site.
    // Deliberately do NOT touch ONNX_GENAI_CUDA_GRAPH: it is a frozen
    // RuntimeConfig knob (#804), so mutating it after any earlier test froze the
    // process-wide config trips the freeze-guard. This test only constructs the
    // decoder (no decode, no graph capture), so the graph knob is irrelevant to
    // the reservation-sizing overflow it targets; `vmm_enabled()` reads
    // ONNX_GENAI_CUDA_VMM directly from the environment, so setting it here is
    // safe regardless of freeze order.
    let _vmm = EnvVarGuard::set("ONNX_GENAI_CUDA_VMM", "1");

    let session = build_cuda_decoder_unbounded().context(
        "native CUDA decoder must construct on the VMM path when the KV capacity is \
         unbounded (a model with no max_sequence_length metadata): the reservation must \
         resolve the usize::MAX sentinel to a concrete device-memory bound instead of \
         overflowing",
    )?;

    let state = session.cuda.as_ref().expect("CUDA decode state");
    assert!(
        state.kv_commits_on_demand(),
        "ONNX_GENAI_CUDA_VMM=1 must put the decoder on the VMM commit-on-demand path; \
         otherwise this test does not exercise the VMM reservation at all"
    );
    // The unbounded sentinel is intended design and must survive untouched: the
    // fix resolves a concrete bound only locally for the VMM reservation.
    assert_eq!(
        state.capacity.max_len,
        usize::MAX,
        "a metadata-less model must keep the unbounded-until-growth-fails sentinel; \
         the fix must not rewrite capacity.max_len"
    );
    assert!(
        !state.bindings.is_empty(),
        "the attention-mask binding must be constructed on the VMM path"
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn binding_addresses(session: &NativeDecodeSession) -> Vec<usize> {
    session
        .cuda
        .as_ref()
        .expect("CUDA state")
        .bindings
        .iter()
        .map(|binding| binding.device_ptr() as usize)
        .collect()
}

/// Build a synthetic CUDA decoder with three fixed recurrent states. The first
/// state feeds `logits`, and every state accumulates the decoded token id, so
/// stale or partially restored state is observable while first/middle/last
/// restore failures can be injected independently.
#[cfg(feature = "native-cuda")]
fn build_cuda_recurrent_logits_decoder(max_len: usize) -> anyhow::Result<NativeDecodeSession> {
    use prost::Message;

    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");

    let input_ids =
        graph.create_named_value("input_ids", DataType::Int64, vec![1.into(), 1.into()]);
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        vec![1.into(), total.into()],
    );
    let position_ids =
        graph.create_named_value("position_ids", DataType::Int64, vec![1.into(), 1.into()]);
    let past_key = graph.create_named_value(
        "past_key_values.0.key",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    let past_value = graph.create_named_value(
        "past_key_values.0.value",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    let conv_states = (0..3)
        .map(|layer| {
            graph.create_named_value(
                format!("past_key_values.{layer}.conv_state"),
                DataType::Float16,
                vec![1.into(), 4.into(), 3.into()],
            )
        })
        .collect::<Vec<_>>();
    for input in [
        input_ids,
        attention_mask,
        position_ids,
        past_key,
        past_value,
    ] {
        graph.add_input(input);
    }
    for &conv_state in &conv_states {
        graph.add_input(conv_state);
    }

    // logits = ReduceSum(Cast(conv_state)) — depends on the INCOMING recurrent
    // state, so a stale (non-zeroed) conv_state changes the emitted logits. Cast
    // to f32 first: cuDNN reduction does not support Float16 inputs.
    let conv_f32 = graph.create_named_value(
        "conv_state_f32",
        DataType::Float32,
        vec![1.into(), 4.into(), 3.into()],
    );
    insert_op(
        &mut graph,
        "Cast",
        vec![conv_states[0]],
        conv_f32,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![1.into(), 1.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![conv_f32],
        logits,
        &[("keepdims", Attribute::Int(1))],
    );

    // present.0.conv_state = conv_state + Cast(input_ids) — accumulate the token
    // id into every recurrent slot so the state grows deterministically per step.
    let token_f16 =
        graph.create_named_value("token_f16", DataType::Float16, vec![1.into(), 1.into()]);
    insert_op(
        &mut graph,
        "Cast",
        vec![input_ids],
        token_f16,
        &[("to", Attribute::Int(DataType::Float16 as i64))],
    );
    let mut present_conv_states = Vec::new();
    for (layer, &conv_state) in conv_states.iter().enumerate() {
        let present = graph.create_named_value(
            format!("present.{layer}.conv_state"),
            DataType::Float16,
            vec![1.into(), 4.into(), 3.into()],
        );
        insert_op(&mut graph, "Add", vec![conv_state, token_f16], present, &[]);
        present_conv_states.push(present);
    }

    let present_key = graph.create_named_value(
        "present.0.key",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "Cast",
        vec![past_key],
        present_key,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    let present_value = graph.create_named_value(
        "present.0.value",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "Cast",
        vec![past_value],
        present_value,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );

    for output in [logits, present_key, present_value] {
        graph.add_output(output);
    }
    for present in present_conv_states {
        graph.add_output(present);
    }

    let model = onnx_std::Model::new(graph).to_proto()?.encode_to_vec();
    let session = InferenceSession::builder()
        .model_bytes(model)
        .device(DevicePreference::Gpu { index: Some(0) })
        .build()
        .context("build recurrent-logits CUDA decoder")?;
    let mut io = tiny_decoder_io();
    io.state_pairs = Some(
        (0..3)
            .map(|layer| LoopStatePair {
                input: format!("past_key_values.{layer}.conv_state"),
                output: format!("present.{layer}.conv_state"),
            })
            .collect(),
    );
    NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(session, Some(max_len), Some(&io))
}

/// Regression guard for the native-CUDA session-reuse corruption bug: a reused
/// `NativeDecodeSession` must re-zero fixed recurrent/conv state on `reset()`,
/// so generation #2 starts from the declared `init: zeros` — not generation #1's
/// terminal state. Before the fix, `rewind(0)` left the recurrent binding stale
/// and the second decode sequence produced different logits (non-deterministic
/// degenerate output on hybrid LinearAttention models). This test is
/// non-vacuous: the logits are a direct function of the incoming recurrent
/// state, so a stale state changes the asserted values.
#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_reused_session_rezeros_recurrent_state() -> anyhow::Result<()> {
    if std::env::var_os("ONNX_GENAI_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set ONNX_GENAI_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    const TOKENS: [TokenId; 3] = [5, 7, 9];
    let mut session = build_cuda_recurrent_logits_decoder(16)?;

    let run_once = |session: &mut NativeDecodeSession| -> anyhow::Result<Vec<f32>> {
        session.reset()?;
        let mut logits = Vec::new();
        for (position, token) in TOKENS.iter().enumerate() {
            let step = session.decode(&[*token], position)?;
            logits.push(step[0][0]);
        }
        Ok(logits)
    };

    let first = run_once(&mut session)?;
    // The incoming recurrent state accumulates the decoded token ids, so the
    // per-step logits form a strictly growing sequence — proving the state does
    // flow into the logits (guards against a vacuous test).
    assert_eq!(
        first[0], 0.0,
        "generation must start from zeroed recurrent state"
    );
    assert!(
        first[1] > first[0] && first[2] > first[1],
        "recurrent state must accumulate into logits: {first:?}"
    );

    let second = run_once(&mut session)?;
    assert_eq!(
        first, second,
        "reused session must re-zero recurrent state on reset(): gen#1 {first:?} != gen#2 {second:?}"
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device; enable gpu-tests to execute"
)]
#[test]
fn native_cuda_independent_checkpoint_restores_overwritten_kv_in_place() -> anyhow::Result<()> {
    let mut native = build_cuda_recurrent_logits_decoder(16)?;
    let identity = NativeLogicalStateIdentity {
        session_id: SessionId::from(41_u64),
        generation: 1,
    };
    native.bind_logical_state(identity)?;
    // Allocate the decoder's bucket before either checkpoint.
    for (position, token) in [5, 7, 9].into_iter().enumerate() {
        native.decode(&[token], position)?;
    }
    let kv = native.cuda.as_ref().unwrap().kv_binding_range.start;
    let ptr = native.cuda.as_ref().unwrap().bindings[kv].device_ptr();
    let bytes = |native: &mut NativeDecodeSession| -> anyhow::Result<Vec<u8>> {
        Ok(native.cuda.as_mut().unwrap().bindings[kv].read_bytes_range(0, 4)?)
    };
    let write = |native: &mut NativeDecodeSession, value: f32| -> anyhow::Result<()> {
        native.cuda.as_mut().unwrap().bindings[kv].write_bytes(0, &value.to_ne_bytes())?;
        Ok(())
    };
    write(&mut native, 1.0)?;
    let earlier = native.capture_cuda_session_boundary(identity)?;
    native.decode(&[11], 3)?;
    write(&mut native, 2.0)?;
    let later = native.capture_cuda_session_boundary(identity)?;
    for (checkpoint, len, value) in [(&earlier, 3, 1.0_f32), (&later, 4, 2.0), (&earlier, 3, 1.0)] {
        native.restore_cuda_session_boundary(identity, checkpoint)?;
        assert_eq!(native.current_len(), len);
        assert_eq!(bytes(&mut native)?, value.to_ne_bytes());
        assert_eq!(native.cuda.as_ref().unwrap().bindings[kv].device_ptr(), ptr);
    }
    {
        let _failure = cuda::fail_cuda_fixed_completion(false);
        assert!(
            native
                .restore_cuda_session_boundary(identity, &later)
                .is_err()
        );
    }
    assert_eq!(native.current_len(), 3);
    assert_eq!(bytes(&mut native)?, 1.0_f32.to_ne_bytes());
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device; enable gpu-tests to execute"
)]
#[test]
fn native_cuda_fixed_state_restore_is_atomic_at_every_copy_stage() -> anyhow::Result<()> {
    #[derive(Debug, PartialEq, Eq)]
    struct DeviceIdentity {
        logical_len: usize,
        addresses: Vec<usize>,
        physical_shapes: Vec<Vec<usize>>,
        logical_shapes: Vec<Vec<usize>>,
        mask: Vec<u8>,
        fixed: Vec<Vec<u8>>,
    }

    fn identity(session: &mut NativeDecodeSession) -> anyhow::Result<DeviceIdentity> {
        let stats = session
            .cuda_kv_debug_stats()
            .context("CUDA decoder exposes debug stats")?;
        let state = session.cuda.as_mut().context("CUDA decoder state")?;
        let addresses = state
            .bindings
            .iter()
            .map(|binding| binding.device_ptr() as usize)
            .collect();
        let physical_shapes = state
            .bindings
            .iter()
            .map(|binding| binding.physical_shape().to_vec())
            .collect();
        let logical_shapes = state
            .bindings
            .iter()
            .map(|binding| binding.logical_shape().to_vec())
            .collect();
        let mask = state.bindings[0].read_bytes()?;
        let mut fixed = Vec::new();
        for index in state.fixed_state_binding_range.clone() {
            fixed.push(state.bindings[index].read_bytes()?);
        }
        Ok(DeviceIdentity {
            logical_len: stats.logical_len,
            addresses,
            physical_shapes,
            logical_shapes,
            mask,
            fixed,
        })
    }

    const PROMPT: [TokenId; 3] = [5, 7, 9];
    let advance =
        |session: &mut NativeDecodeSession, tokens: &[TokenId]| -> anyhow::Result<LogitsBatch> {
            let mut logits = LogitsBatch::empty();
            for &token in tokens {
                logits = session.decode(&[token], session.current_len())?;
            }
            Ok(logits)
        };

    let mut partial_snapshot = build_cuda_recurrent_logits_decoder(16)?;
    let partial_snapshot_probe = partial_snapshot
        .cuda
        .as_ref()
        .expect("CUDA state")
        .scratch_journal_probe();
    advance(&mut partial_snapshot, &PROMPT)?;
    let allocation_failure = cuda::fail_cuda_scratch_allocation_at(1);
    let failure = match partial_snapshot.snapshot_recurrent_state() {
        Ok(_) => panic!("partial snapshot allocation must fail"),
        Err(error) => error,
    };
    drop(allocation_failure);
    assert!(
        failure
            .to_string()
            .contains("injected CUDA scratch allocation failure at attempt 1")
    );
    let partial = partial_snapshot_probe.stats();
    assert_eq!(partial.snapshot_allocations, 1);
    assert_eq!(partial.live_allocations, 0);
    assert_eq!(partial.pending_allocations, 1);
    assert_eq!(partial.quarantined_allocations, 0);
    partial_snapshot_probe.settle()?;
    assert_eq!(partial_snapshot_probe.stats().pending_allocations, 0);

    for (failure_attempt, expected_undo) in [(1usize, 1u64), (3usize, 3u64)] {
        let mut partial_restore = build_cuda_recurrent_logits_decoder(16)?;
        let partial_restore_probe = partial_restore
            .cuda
            .as_ref()
            .expect("CUDA state")
            .scratch_journal_probe();
        advance(&mut partial_restore, &PROMPT)?;
        let snapshot = partial_restore.snapshot_recurrent_state()?;
        advance(&mut partial_restore, &[11])?;
        let allocation_failure = cuda::fail_cuda_scratch_allocation_at(failure_attempt);
        let failure = partial_restore
            .restore_state_snapshot_at(&snapshot, PROMPT.len())
            .expect_err("partial undo allocation must fail before mutation");
        drop(allocation_failure);
        assert!(
            failure.to_string().contains(&format!(
                "injected CUDA scratch allocation failure at attempt {failure_attempt}"
            )),
            "allocation refusal must name its exact attempt: {failure:#}"
        );
        let partial = partial_restore_probe.stats();
        assert_eq!(partial.snapshot_allocations, 3);
        assert_eq!(partial.restore_undo_allocations, expected_undo);
        assert_eq!(partial.mask_undo_allocations, 0);
        assert_eq!(partial.live_allocations, 3);
        assert_eq!(partial.pending_allocations, expected_undo);
        drop(snapshot);
        let retired = partial_restore_probe.stats();
        assert_eq!(retired.live_allocations, 0);
        assert_eq!(retired.pending_allocations, expected_undo + 3);
        partial_restore_probe.settle()?;
        let settled = partial_restore_probe.stats();
        assert_eq!(settled.pending_allocations, 0);
        assert_eq!(settled.quarantined_allocations, 0);
    }

    for failure in [Some(0usize), Some(1), Some(2), None] {
        let expected = {
            let mut oracle = build_cuda_recurrent_logits_decoder(16)?;
            advance(&mut oracle, &PROMPT)?;
            advance(&mut oracle, &[17])?
        };
        let mut session = build_cuda_recurrent_logits_decoder(16)?;
        let scratch = session
            .cuda
            .as_ref()
            .expect("CUDA state")
            .scratch_journal_probe();
        advance(&mut session, &PROMPT)?;
        let snapshot = session.snapshot_recurrent_state()?;
        assert_eq!(
            snapshot
                .device_scratch
                .as_ref()
                .expect("CUDA snapshot")
                .buffers
                .len(),
            3,
            "fixed-state fixture census drifted"
        );
        let after_snapshot = scratch.stats();
        assert_eq!(after_snapshot.snapshot_allocations, 3);
        assert_eq!(after_snapshot.restore_undo_allocations, 0);
        assert_eq!(after_snapshot.mask_undo_allocations, 0);
        assert_eq!(after_snapshot.live_allocations, 3);
        assert!(after_snapshot.live_bytes > 0);
        assert_eq!(after_snapshot.pending_allocations, 0);
        advance(&mut session, &[11, 13])?;
        let before_len = session.current_len();
        let before = identity(&mut session)?;

        let error = {
            let _failure = match failure {
                Some(slot) => cuda::fail_cuda_fixed_restore_at(slot),
                None => cuda::fail_cuda_fixed_completion(false),
            };
            session
                .restore_state_snapshot_at(&snapshot, PROMPT.len())
                .expect_err("injected CUDA restore copy must abort")
        };
        let expected_error = match failure {
            Some(slot) => format!("injected CUDA fixed-state restore failure at slot {slot}"),
            None => "commit CUDA state restore: injected CUDA completion failure".into(),
        };
        assert!(
            error.to_string().contains(&expected_error),
            "initiating CUDA copy error must stay primary: {error:#}"
        );
        assert_eq!(session.current_len(), before_len);
        assert_eq!(
            identity(&mut session)?,
            before,
            "CUDA restore failure {failure:?} published a partial dense/fixed rollback"
        );
        let after_undo = scratch.stats();
        assert_eq!(after_undo.snapshot_allocations, 3);
        assert_eq!(after_undo.restore_undo_allocations, 3);
        assert_eq!(after_undo.mask_undo_allocations, 1);
        assert_eq!(after_undo.live_allocations, 3);
        assert_eq!(after_undo.pending_allocations, 4);
        assert_eq!(after_undo.quarantined_allocations, 0);

        session.restore_state_snapshot_at(&snapshot, PROMPT.len())?;
        assert_eq!(
            identity(&mut session)?.addresses,
            before.addresses,
            "committing CUDA restore must preserve captured binding addresses"
        );
        let after_retry = scratch.stats();
        assert_eq!(after_retry.restore_undo_allocations, 6);
        assert_eq!(after_retry.mask_undo_allocations, 2);
        assert_eq!(after_retry.live_allocations, 3);
        assert_eq!(after_retry.pending_allocations, 8);
        assert_eq!(
            advance(&mut session, &[17])?,
            expected,
            "retry after CUDA restore failure {failure:?} must match a clean session"
        );
        drop(snapshot);
        let retired = scratch.stats();
        assert_eq!(retired.live_allocations, 0);
        assert_eq!(retired.retirement_submissions, 11);
        assert_eq!(retired.pending_allocations, 11);
        assert_eq!(retired.allocated_bytes, retired.retirement_bytes);
        assert_eq!(retired.pending_bytes, retired.retirement_bytes);
        scratch.settle()?;
        let settled = scratch.stats();
        assert_eq!(settled.pending_allocations, 0);
        assert_eq!(settled.pending_bytes, 0);
        assert_eq!(settled.settled_allocations, 11);
        assert_eq!(settled.settled_bytes, settled.retirement_bytes);
        assert_eq!(settled.quarantined_allocations, 0);
        assert_eq!(settled.quarantined_bytes, 0);
    }

    let mut poisoned = build_cuda_recurrent_logits_decoder(16)?;
    let poisoned_identity = NativeLogicalStateIdentity {
        session_id: SessionId::from(41_u64),
        generation: 7,
    };
    let sibling_identity = NativeLogicalStateIdentity {
        session_id: SessionId::from(42_u64),
        generation: 3,
    };
    poisoned.bind_logical_state(poisoned_identity)?;
    let poisoned_scratch = poisoned
        .cuda
        .as_ref()
        .expect("CUDA state")
        .scratch_journal_probe();
    advance(&mut poisoned, &PROMPT)?;
    let snapshot = poisoned.snapshot_recurrent_state()?;
    advance(&mut poisoned, &[11])?;
    let error = {
        let _failure = cuda::fail_cuda_fixed_restore_and_undo_at(1, 0);
        poisoned
            .restore_state_snapshot_at(&snapshot, PROMPT.len())
            .expect_err("undo failure must be surfaced")
    };
    let message = error.to_string();
    assert!(
        message.contains("injected CUDA fixed-state restore failure at slot 1")
            && message.contains("injected CUDA fixed-state undo failure at slot 0")
            && message.contains("session is poisoned"),
        "primary and undo failures must both remain actionable: {error:#}"
    );
    let retry = poisoned
        .decode(&[17], poisoned.current_len())
        .expect_err("a failed undo must block the poisoned physical generation");
    assert!(
        retry
            .to_string()
            .contains("state restore transaction is poisoned")
    );
    assert!(
        format!("{retry:#}").contains("logical session 41 generation 7"),
        "physical poison must retain its exact logical owner: {retry:#}"
    );
    let poisoned_census = poisoned_scratch.stats();
    assert_eq!(poisoned_census.snapshot_allocations, 3);
    assert_eq!(poisoned_census.restore_undo_allocations, 3);
    assert_eq!(poisoned_census.mask_undo_allocations, 1);
    assert_eq!(poisoned_census.live_allocations, 3);
    assert_eq!(poisoned_census.pending_allocations, 4);
    assert_eq!(poisoned_census.quarantined_allocations, 0);
    let mut foreign = build_cuda_recurrent_logits_decoder(16)?;
    foreign.bind_logical_state(poisoned_identity)?;
    let foreign_error = foreign
        .restore_state_snapshot_at(&snapshot, PROMPT.len())
        .expect_err("a foreign decoder instance must reject the snapshot");
    assert!(
        foreign_error
            .to_string()
            .contains("stale or foreign snapshot"),
        "foreign identity refusal must be actionable: {foreign_error:#}"
    );
    poisoned.reset()?;
    poisoned.bind_logical_state(sibling_identity)?;
    let stale = poisoned
        .restore_state_snapshot_at(&snapshot, PROMPT.len())
        .expect_err("a reset must reject the prior physical generation's snapshot");
    assert!(
        stale.to_string().contains("stale or foreign snapshot"),
        "stale generation refusal must be actionable: {stale:#}"
    );
    drop(snapshot);
    let retired = poisoned_scratch.stats();
    assert_eq!(retired.live_allocations, 0);
    assert_eq!(retired.retirement_submissions, 7);
    assert_eq!(retired.pending_allocations, 7);
    assert_eq!(retired.pending_bytes, retired.retirement_bytes);
    eprintln!(
        "CUDA_ROLLBACK_FAILED_SESSION_CENSUS allocations={} bytes={} pending={} \
         pending_bytes={} quarantined={}",
        retired.retirement_submissions,
        retired.retirement_bytes,
        retired.pending_allocations,
        retired.pending_bytes,
        retired.quarantined_allocations
    );
    poisoned_scratch.settle()?;
    let settled = poisoned_scratch.stats();
    assert_eq!(settled.pending_allocations, 0);
    assert_eq!(settled.pending_bytes, 0);
    assert_eq!(settled.settled_allocations, 7);
    assert_eq!(settled.quarantined_allocations, 0);
    let mut clean = build_cuda_recurrent_logits_decoder(16)?;
    assert_eq!(
        poisoned.decode(&[17], 0)?,
        clean.decode(&[17], 0)?,
        "physical recovery must start a byte-clean generation"
    );

    let mut incomplete = build_cuda_recurrent_logits_decoder(16)?;
    advance(&mut incomplete, &PROMPT)?;
    let snapshot = incomplete
        .capture_cuda_turn_checkpoint()?
        .context("CUDA fixture must produce an owner-local checkpoint")?;
    let conditioning = incomplete.capture_conditioning_checkpoint();
    advance(&mut incomplete, &[11])?;
    let before_len = incomplete.current_len();
    let error = {
        let _failure = cuda::fail_cuda_fixed_completion(true);
        incomplete
            .restore_cuda_turn_checkpoint(&snapshot, conditioning)
            .expect_err("unproven undo completion must poison the generation")
    };
    let message = error.to_string();
    assert!(message.contains("commit CUDA state restore: injected CUDA completion failure"));
    assert!(message.contains("undo CUDA state restore: injected CUDA completion failure"));
    assert_eq!(incomplete.current_len(), before_len);
    assert!(
        incomplete
            .decode(&[17], before_len)
            .expect_err("unfenced generation must not be reused")
            .to_string()
            .contains("state restore transaction is poisoned")
    );

    let mut repeated = build_cuda_recurrent_logits_decoder(16)?;
    let repeated_scratch = repeated
        .cuda
        .as_ref()
        .expect("CUDA state")
        .scratch_journal_probe();
    for iteration in 0..64usize {
        repeated.reset()?;
        advance(&mut repeated, &PROMPT)?;
        let snapshot = repeated.snapshot_recurrent_state()?;
        advance(&mut repeated, &[11])?;
        let _failure = cuda::fail_cuda_fixed_restore_at(iteration % 3);
        repeated
            .restore_state_snapshot_at(&snapshot, PROMPT.len())
            .expect_err("every injected restore must fail");
        drop(_failure);
        drop(snapshot);
        let census = repeated_scratch.stats();
        let transactions = u64::try_from(iteration + 1)?;
        assert_eq!(census.snapshot_allocations, transactions * 3);
        assert_eq!(census.restore_undo_allocations, transactions * 3);
        assert_eq!(census.mask_undo_allocations, transactions);
        assert_eq!(census.live_allocations, 0);
        assert_eq!(census.retirement_submissions, transactions * 7);
        assert_eq!(census.pending_allocations, transactions * 7);
        assert_eq!(census.quarantined_allocations, 0);
    }
    let repeated_pending = repeated_scratch.stats();
    assert_eq!(
        repeated_pending.pending_bytes,
        repeated_pending.retirement_bytes
    );
    repeated_scratch.settle()?;
    let repeated_settled = repeated_scratch.stats();
    assert_eq!(repeated_settled.pending_allocations, 0);
    assert_eq!(repeated_settled.pending_bytes, 0);
    assert_eq!(repeated_settled.settled_allocations, 64 * 7);
    assert_eq!(
        repeated_settled.settled_bytes,
        repeated_settled.retirement_bytes
    );
    assert_eq!(repeated_settled.quarantined_allocations, 0);
    eprintln!(
        "CUDA_ROLLBACK_SCRATCH_CENSUS iterations=64 allocations={} bytes={} \
         retirement_submissions={} settled={} pending={} pending_bytes={} quarantined={}",
        repeated_settled.snapshot_allocations
            + repeated_settled.restore_undo_allocations
            + repeated_settled.mask_undo_allocations,
        repeated_settled.allocated_bytes,
        repeated_settled.retirement_submissions,
        repeated_settled.settled_allocations,
        repeated_settled.pending_allocations,
        repeated_settled.pending_bytes,
        repeated_settled.quarantined_allocations
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device; enable gpu-tests to execute"
)]
#[test]
fn native_cuda_compressed_state_group_restore_is_atomic_first_middle_last() -> anyhow::Result<()> {
    #[derive(Debug, PartialEq, Eq)]
    struct StateIdentity {
        logical_len: usize,
        logical_shapes: Vec<Vec<usize>>,
        bytes: Vec<Vec<u8>>,
    }

    fn build() -> anyhow::Result<NativeDecodeSession> {
        let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tiny-deepseek-v4-csa/model.onnx.textproto");
        NativeDecodeSession::load_with_cuda_options(
            model,
            NativeDecodeDevice::Cuda { index: Some(0) },
            NativeDecodeCudaOptions {
                decode_batch: None,
                kv_max_len: Some(32),
                metadata_max_len: None,
                graph_capture: Some(false),
                weight_offload_enabled: None,
                weight_offload_stable_va: None,
            },
        )
    }

    fn advance(
        session: &mut NativeDecodeSession,
        tokens: &[TokenId],
    ) -> anyhow::Result<LogitsBatch> {
        let mut logits = LogitsBatch::empty();
        for &token in tokens {
            logits = session.decode(&[token], session.current_len())?;
        }
        Ok(logits)
    }

    fn identity(session: &mut NativeDecodeSession) -> anyhow::Result<StateIdentity> {
        let logical_len = session
            .cuda_kv_debug_stats()
            .context("CUDA debug stats")?
            .logical_len;
        let state = session.cuda.as_mut().context("CUDA decoder state")?;
        let indices = state.snapshot_state_indices().collect::<Vec<_>>();
        let logical_shapes = indices
            .iter()
            .map(|&index| state.bindings[index].logical_shape().to_vec())
            .collect();
        let mut bytes = Vec::with_capacity(indices.len());
        for index in indices {
            bytes.push(state.bindings[index].read_bytes()?);
        }
        Ok(StateIdentity {
            logical_len,
            logical_shapes,
            bytes,
        })
    }

    const PROMPT: [TokenId; 4] = [5, 7, 9, 11];
    for failure_slot in [0usize, 3, 5] {
        let expected = {
            let mut oracle = build()?;
            advance(&mut oracle, &PROMPT)?;
            advance(&mut oracle, &[17])?
        };
        let mut session = build()?;
        advance(&mut session, &PROMPT)?;
        let scratch = session
            .cuda
            .as_ref()
            .context("CUDA state")?
            .scratch_journal_probe();
        let snapshot = session.snapshot_recurrent_state()?;
        assert_eq!(
            snapshot
                .device_scratch
                .as_ref()
                .context("CUDA snapshot")?
                .buffers
                .len(),
            6,
            "three records plus three carries must form one snapshot group"
        );
        advance(&mut session, &[13, 15])?;
        let before = identity(&mut session)?;

        let error = {
            let _failure = cuda::fail_cuda_fixed_restore_at(failure_slot);
            session
                .restore_state_snapshot_at(&snapshot, PROMPT.len())
                .expect_err("injected compressed-state member restore must abort")
        };
        assert!(
            error.to_string().contains(&format!(
                "injected CUDA fixed-state restore failure at slot {failure_slot}"
            )),
            "the exact failed group member must remain actionable: {error:#}"
        );
        assert_eq!(
            identity(&mut session)?,
            before,
            "failure at compressed-state slot {failure_slot} published a partial group"
        );
        let failed = scratch.stats();
        assert_eq!(failed.snapshot_allocations, 6);
        assert_eq!(failed.restore_undo_allocations, 6);
        assert_eq!(failed.mask_undo_allocations, 1);
        assert_eq!(failed.live_allocations, 6);
        assert_eq!(failed.pending_allocations, 7);
        assert_eq!(failed.quarantined_allocations, 0);

        session.restore_state_snapshot_at(&snapshot, PROMPT.len())?;
        assert_eq!(
            advance(&mut session, &[17])?,
            expected,
            "clean retry after compressed-state slot {failure_slot} must match a fresh generation"
        );
        drop(snapshot);
        let retired = scratch.stats();
        assert_eq!(retired.live_allocations, 0);
        assert_eq!(retired.pending_allocations, 20);
        scratch.settle()?;
        let settled = scratch.stats();
        assert_eq!(settled.pending_allocations, 0);
        assert_eq!(settled.pending_bytes, 0);
        assert_eq!(settled.settled_allocations, 20);
        assert_eq!(settled.quarantined_allocations, 0);
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device; enable gpu-tests to execute"
)]
#[test]
fn native_cuda_refuses_noncanonical_record_axes_before_vmm_allocation() -> anyhow::Result<()> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny-deepseek-v4-csa");
    let metadata = nxrt_metadata::load_metadata_from_dir(&dir)?
        .context("CSA fixture metadata must be present")?;
    let mut io = metadata
        .decoder_io()
        .context("canonical decoder ABI")?
        .clone();
    for group in &mut io.state_groups {
        if group.kind == StateKind::CompressedAttention
            && matches!(group.update, Some(StateUpdate::Append))
        {
            group.sequence_axis = Some(0);
            for port in &mut group.ports {
                port.batch_axis = Some(1);
            }
        }
    }

    nxrt_cuda_memory::vmm_allocator::reset_global_vmm_stats();
    let error = match NativeDecodeSession::load_with_cuda_options_and_io_spec(
        dir.join("model.onnx.textproto"),
        NativeDecodeDevice::Cuda { index: Some(0) },
        NativeDecodeCudaOptions {
            decode_batch: None,
            kv_max_len: Some(32),
            metadata_max_len: None,
            graph_capture: Some(false),
            weight_offload_enabled: None,
            weight_offload_stable_va: None,
        },
        Some(&io),
    ) {
        Ok(_) => panic!("the CUDA CSA operator ABI must not guess swapped state axes"),
        Err(error) => error,
    };
    assert!(
        error
            .downcast_ref::<CompressedStateLoadRefusal>()
            .is_some_and(|reason| matches!(
                reason,
                CompressedStateLoadRefusal::InvalidRecordLayout(message)
                    if message.contains("sequence_axis 1")
            )),
        "axis refusal must remain typed and actionable: {error:#}"
    );
    assert_eq!(
        nxrt_cuda_memory::vmm_allocator::global_vmm_stats(),
        Default::default(),
        "invalid record axes must fail before any VMM state allocation"
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn input_update_stats(session: &NativeDecodeSession) -> [DeviceBindingTransferStats; 3] {
    let state = session.cuda.as_ref().expect("CUDA state");
    [
        state.bindings[0].transfer_stats(),
        state.bindings[state.input_ids_binding].transfer_stats(),
        state.bindings[state.position_ids_binding.expect("position_ids binding")].transfer_stats(),
    ]
}

#[cfg(feature = "native-cuda")]
fn assert_single_value_uploads(
    before: [DeviceBindingTransferStats; 3],
    after: [DeviceBindingTransferStats; 3],
) {
    for (before, after) in before.into_iter().zip(after) {
        assert_eq!(after.host_upload_calls, before.host_upload_calls + 1);
        assert_eq!(
            after.host_upload_bytes,
            before.host_upload_bytes + std::mem::size_of::<i64>() as u64
        );
    }
}

#[cfg(feature = "native-cuda")]
fn assert_decode_bindings(
    session: &mut NativeDecodeSession,
    addresses: &[usize],
    token: TokenId,
    position: usize,
    max_len: usize,
) -> anyhow::Result<()> {
    assert_eq!(binding_addresses(session), addresses);
    let state = session.cuda.as_mut().expect("CUDA state");

    let input = state.bindings[state.input_ids_binding].read_bytes()?;
    assert_eq!(
        i64::from_le_bytes(input.try_into().expect("one input id")),
        i64::from(token)
    );

    let position_bytes =
        state.bindings[state.position_ids_binding.expect("position_ids binding")].read_bytes()?;
    assert_eq!(
        i64::from_le_bytes(position_bytes.try_into().expect("one position id")),
        position as i64
    );

    let mask = state.bindings[0]
        .read_bytes()?
        .chunks_exact(std::mem::size_of::<i64>())
        .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(mask.len(), max_len);
    assert!(mask[..=position].iter().all(|&value| value == 1));
    assert!(mask[position + 1..].iter().all(|&value| value == 0));
    assert_eq!(state.bindings[0].logical_shape(), &[1, position + 1]);
    for binding in &state.bindings[state.kv_binding_range.clone()] {
        assert_eq!(binding.logical_shape()[2], position + 1);
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn run_capture_safe_decode(
    session: &mut NativeDecodeSession,
    tokens: &[TokenId],
    addresses: &[usize],
    max_len: usize,
) -> anyhow::Result<Vec<Vec<u32>>> {
    let mut logits = Vec::with_capacity(tokens.len());
    for (position, &token) in tokens.iter().enumerate() {
        let before = input_update_stats(session);
        let step = session.decode(&[token], position)?;
        let after = input_update_stats(session);
        assert_single_value_uploads(before, after);
        assert_decode_bindings(session, addresses, token, position, max_len)?;
        logits.push(
            step.into_iter()
                .flatten()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
        );
    }
    Ok(logits)
}

#[test]
fn native_decode_advances_kv_and_rewinds() {
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load decoder");
    let logits = session.decode(&[1, 2, 3], 0).expect("prefill");
    assert_eq!(logits.len(), 3);
    assert_eq!(logits[0].len(), 1);
    assert_eq!(session.current_len(), 3);

    let logits = session.decode(&[4], 3).expect("decode");
    assert_eq!(logits.len(), 1);
    assert_eq!(logits[0].len(), 1);
    assert_eq!(session.current_len(), 4);

    session.rewind(2).expect("rewind");
    assert_eq!(session.current_len(), 2);
    session.decode(&[5], 2).expect("decode after rewind");
    assert_eq!(session.current_len(), 3);
}

#[test]
fn native_target_step_preserves_token_driven_binding() {
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load token target");
    assert!(session.step_inputs.iter().any(|binding| {
        binding.name == "input_ids" && binding.source == NativeStepInputSource::TokenIds
    }));
    assert!(
        !session
            .step_inputs
            .iter_mut()
            .any(|binding| binding.source == NativeStepInputSource::Routed)
    );

    let logits = session.decode(&[3, 5], 0).expect("token target step");
    assert_eq!(
        logits,
        LogitsBatch::from_host_rows(vec![vec![3.0], vec![5.0]])
    );
}

#[test]
fn native_target_step_binds_declared_inputs_embeds_instead_of_tokens() {
    let io = target_io(SequenceInputKind::InputsEmbeds);
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_embedding_target(false),
        None,
        Some(&io),
    )
    .expect("load embedding target");
    assert!(session.step_inputs.iter().any(|binding| {
        binding.name == "embedded_sequence" && binding.source == NativeStepInputSource::InputsEmbeds
    }));
    assert!(
        !session
            .step_inputs
            .iter()
            .any(|binding| binding.source == NativeStepInputSource::TokenIds)
    );

    let embeddings = Tensor::from_f32(&[1, 2, 1], &[1.25, 2.5]).expect("embedding tensor");
    let logits = session
        .decode_with_step_inputs(&[101, 102], 0, &[("embedded_sequence".into(), embeddings)])
        .expect("embedding target step");
    assert_eq!(
        logits,
        LogitsBatch::from_host_rows(vec![vec![1.25], vec![2.5]])
    );
}

#[test]
fn native_target_step_resolves_routed_component_output_by_declared_port() {
    let mut producer = tiny_step_producer();
    let producer_input = Tensor::from_f32(&[1, 2, 1], &[10.0, 20.0]).expect("producer input");
    let mut producer_outputs = producer
        .run(&[("producer_input", &producer_input)])
        .expect("producer step");
    let routed = producer_outputs.remove(0);

    let io = target_io(SequenceInputKind::InputsEmbeds);
    let mut target = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_embedding_target(true),
        None,
        Some(&io),
    )
    .expect("load routed target");
    assert!(target.step_inputs.iter().any(|binding| {
        binding.name == "routed_features" && binding.source == NativeStepInputSource::Routed
    }));
    let embeddings = Tensor::from_f32(&[1, 2, 1], &[1.0, 2.0]).expect("embedding tensor");
    let logits = target
        .decode_with_step_inputs(
            &[7, 8],
            0,
            &[
                ("embedded_sequence".into(), embeddings),
                ("routed_features".into(), routed),
            ],
        )
        .expect("routed target step");
    assert_eq!(
        logits,
        LogitsBatch::from_host_rows(vec![vec![11.0], vec![22.0]])
    );
}

#[test]
fn native_decode_verify_then_rewind_matches_fresh_decode() {
    // WP1 exit criterion (CPU logic coverage): verify K tokens, rewind to the
    // committed length, and prove a subsequent decode is bit-identical to a
    // fresh decode from the same committed prefix (no KV corruption). The
    // device-KV bit-identity variant is `native_cuda_verify_rewind_no_kv_corruption`.
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load decoder");
    let prompt = [1, 2, 3];
    session.decode(&prompt, 0).expect("prefill");
    let past = session.current_len();
    assert_eq!(past, prompt.len());

    // Verify a K-token draft via the verify primitive: returns [K, vocab].
    let draft = [4, 5, 6];
    let rows = session.decode_verify(&draft, past).expect("verify");
    assert_eq!(rows.len(), draft.len());
    assert_eq!(rows[0].len(), 1);
    assert_eq!(session.current_len(), past + draft.len());

    // Accept j of the draft, rewind device/host KV to the committed length.
    let j = 1;
    session.rewind(past + j).expect("rewind");
    assert_eq!(session.current_len(), past + j);

    // Subsequent decode from the committed prefix.
    let feed = 9;
    let after = session
        .decode(&[feed], past + j)
        .expect("decode after rewind");

    // Fresh session decoded over the committed prefix prompt ++ draft[..j].
    let mut fresh = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("fresh decoder");
    let mut committed = prompt.to_vec();
    committed.extend_from_slice(&draft[..j]);
    fresh.decode(&committed, 0).expect("fresh prefill");
    let fresh_after = fresh
        .decode(&[feed], committed.len())
        .expect("fresh decode");

    let after_bits = after
        .iter()
        .flatten()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>();
    let fresh_bits = fresh_after
        .iter()
        .flatten()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>();
    assert_eq!(
        after_bits, fresh_bits,
        "verify+rewind diverged from fresh decode"
    );
}

#[test]
fn native_decode_verify_chunked_preserves_all_draft_rows() {
    let prompt = [1, 2, 3];
    let draft = [4, 5, 6, 7, 8];

    let mut unchunked = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load unchunked decoder");
    unchunked.decode(&prompt, 0).expect("prefill");
    let expected = unchunked
        .decode_verify(&draft, prompt.len())
        .expect("unchunked verify");

    let mut chunked = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load chunked decoder");
    chunked.set_prefill_chunk_size(Some(2));
    chunked.decode(&prompt, 0).expect("chunked prefill");
    let actual = chunked
        .decode_verify(&draft, prompt.len())
        .expect("chunked verify");

    assert_eq!(actual.len(), draft.len());
    assert_eq!(chunked.current_len(), prompt.len() + draft.len());
    for (i, (got, want)) in actual.iter().zip(expected.iter()).enumerate() {
        let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        let want_bits: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, want_bits, "chunked verify row {i} mismatch");
    }
}

#[test]
fn native_decode_verify_requires_matching_past_and_nonempty_draft() {
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load decoder");
    session.decode(&[1, 2], 0).expect("prefill");
    assert!(
        session
            .decode_verify(&[], 2)
            .expect_err("empty draft must fail")
            .to_string()
            .contains("at least one draft token")
    );
    assert!(
        session
            .decode_verify(&[3], 5)
            .expect_err("past mismatch must fail")
            .to_string()
            .contains("past length mismatch")
    );
}

#[test]
fn native_decode_option_c_scaffolding_is_dormant_by_default() {
    // The padded M=maxK capture + retain-graph-on-rewind switches (option (c))
    // must stay dormant. On a CPU session (no CUDA state) the controls are
    // inert no-ops and the capacity stays `None`.
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load decoder");
    assert_eq!(session.padded_query_capacity(), None);
    session.set_retain_graph_on_rewind(true);
    session.configure_padded_verify_capture(8);
    assert_eq!(session.padded_query_capacity(), None);
}

#[test]
fn persistent_auxiliary_output_shape_is_fixed_and_rejects_strings() {
    let shape = DecodeCudaState::persistent_output_shape(
        "auxiliary_state",
        DataType::Float16,
        &[Dim::Symbolic(SymbolId(0)), Dim::Static(1536)],
        1,
    )
    .expect("numeric auxiliary output must be bindable");
    assert_eq!(shape, [1, 1536]);

    let error = DecodeCudaState::persistent_output_shape(
        "auxiliary_text",
        DataType::String,
        &[Dim::Static(1)],
        1,
    )
    .expect_err("variable-width auxiliary output must fail explicitly");
    let message = error.to_string();
    assert!(message.contains("auxiliary_text"));
    assert!(message.contains("fixed-size device tensor storage"));
    assert!(message.contains("export this output as a numeric tensor"));
}

#[test]
fn cuda_persistent_state_shapes_preserve_growing_kv_and_fixed_recurrent_geometry() {
    let batch = SymbolId(0);
    let past = SymbolId(1);
    let (kv_physical, kv_logical) = DecodeCudaState::persistent_state_shapes(
        "past_key_values.0.key",
        DataType::Float16,
        &[
            Dim::Symbolic(batch),
            Dim::Static(4),
            Dim::Symbolic(past),
            Dim::Static(256),
        ],
        1,
        512,
        false,
    )
    .expect("rank-4 growing KV");
    assert_eq!(kv_physical, [1, 4, 512, 256]);
    assert_eq!(kv_logical, [1, 4, 0, 256]);

    let (conv_physical, conv_logical) = DecodeCudaState::persistent_state_shapes(
        "past_key_values.0.conv_state",
        DataType::Float16,
        &[Dim::Symbolic(batch), Dim::Static(10_240), Dim::Static(3)],
        1,
        512,
        true,
    )
    .expect("rank-3 fixed convolution state");
    assert_eq!(conv_physical, [1, 10_240, 3]);
    assert_eq!(conv_logical, conv_physical);

    let (recurrent_physical, recurrent_logical) = DecodeCudaState::persistent_state_shapes(
        "past_key_values.0.recurrent_state",
        DataType::Float16,
        &[
            Dim::Symbolic(batch),
            Dim::Static(48),
            Dim::Static(128),
            Dim::Static(128),
        ],
        1,
        512,
        true,
    )
    .expect("rank-4 fixed recurrent state");
    assert_eq!(recurrent_physical, [1, 48, 128, 128]);
    assert_eq!(recurrent_logical, recurrent_physical);
}

#[test]
fn cuda_persistent_state_shapes_thread_batch_axis_0() {
    // Stage 2b-impl-1 (#750): the batch extent is threaded to axis 0 rather than
    // hard-coded to 1. The BNSH axis order must not move: axis 0 is batch, axis
    // 2 is the grown seq capacity, regardless of `batch`.
    let batch_sym = SymbolId(0);
    let past = SymbolId(1);
    let (kv_physical, kv_logical) = DecodeCudaState::persistent_state_shapes(
        "past_key_values.0.key",
        DataType::Float16,
        &[
            Dim::Symbolic(batch_sym),
            Dim::Static(4),
            Dim::Symbolic(past),
            Dim::Static(256),
        ],
        3,
        512,
        false,
    )
    .expect("rank-4 growing KV threads batch");
    assert_eq!(kv_physical, [3, 4, 512, 256]);
    assert_eq!(kv_logical, [3, 4, 0, 256]);

    // Fixed recurrent state threads batch on axis 0 too.
    let (recurrent_physical, recurrent_logical) = DecodeCudaState::persistent_state_shapes(
        "past_key_values.0.recurrent_state",
        DataType::Float16,
        &[
            Dim::Symbolic(batch_sym),
            Dim::Static(48),
            Dim::Static(128),
            Dim::Static(128),
        ],
        3,
        512,
        true,
    )
    .expect("rank-4 fixed recurrent state threads batch");
    assert_eq!(recurrent_physical, [3, 48, 128, 128]);
    assert_eq!(recurrent_logical, recurrent_physical);
}

#[test]
fn persistent_output_shape_threads_batch_only_on_axis_0() {
    // The batch axis (0) takes the threaded extent; every other symbolic axis is
    // a query-seq unit collapsed to 1. Static axes (e.g. vocab) are preserved.
    let batch = SymbolId(0);
    let seq = SymbolId(1);
    let shape = DecodeCudaState::persistent_output_shape(
        "logits",
        DataType::Float32,
        &[
            Dim::Symbolic(batch),
            Dim::Symbolic(seq),
            Dim::Static(151_936),
        ],
        3,
    )
    .expect("logits shape threads batch");
    assert_eq!(shape, [3, 1, 151_936]);

    // At batch 1 (every current caller) it is byte-identical to the historical
    // collapse-every-symbolic-to-1 behavior.
    let shape_batch_1 = DecodeCudaState::persistent_output_shape(
        "logits",
        DataType::Float32,
        &[
            Dim::Symbolic(batch),
            Dim::Symbolic(seq),
            Dim::Static(151_936),
        ],
        1,
    )
    .expect("logits shape at batch 1");
    assert_eq!(shape_batch_1, [1, 1, 151_936]);
}

#[test]
fn kv_growth_byte_layout_keeps_head_major_bnsh_and_permutes_seq_major_to_bsnh() {
    // BNSH declared shape [batch, kv_heads, capacity, head_dim].
    let bnsh = [1usize, 8, 512, 128];

    // Head-major must be byte-identical to the historical behavior: the byte
    // layout equals the declared shape and the grow axis is 2.
    let (head_bytes, head_axis) =
        kv_growth_byte_layout(&bnsh, KvCommitLayout::HeadMajor).expect("head-major layout");
    assert_eq!(head_bytes, bnsh.to_vec());
    assert_eq!(head_axis, 2);

    // Seq-major stores bytes as BSNH [batch, capacity, kv_heads, head_dim] and
    // grows on axis 1.
    let (seq_bytes, seq_axis) =
        kv_growth_byte_layout(&bnsh, KvCommitLayout::SeqMajor).expect("seq-major layout");
    assert_eq!(seq_bytes, vec![1, 512, 8, 128]);
    assert_eq!(seq_axis, 1);

    // Rank must be four.
    assert!(kv_growth_byte_layout(&[1, 8, 512], KvCommitLayout::SeqMajor).is_err());
}

// The defining property of the seq-major buffer: the per-token stride is
// `kv_heads * head_dim` and is independent of the sequence capacity, so growing
// the capacity does not move any live byte. Head-major's per-head stripe stride
// scales with capacity, so growth re-strides every head but head 0.
#[test]
fn seq_major_growth_is_fixed_stride_and_moves_no_bytes() {
    // Mirror the block/stride arithmetic of `copy_kv_prefix_device_to_device*`:
    // for a byte-layout shape and grow axis, block `b` starts at
    // `b * capacity * inner` elements, where `inner` is the product of the axes
    // below the grow axis.
    fn block_bases(bnsh: &[usize], layout: KvCommitLayout) -> (Vec<usize>, usize) {
        let (bytes, axis) = kv_growth_byte_layout(bnsh, layout).expect("byte layout");
        let capacity = bytes[axis];
        let blocks: usize = bytes[..axis].iter().product();
        let inner: usize = bytes[axis + 1..].iter().product();
        let bases = (0..blocks).map(|b| b * capacity * inner).collect();
        (bases, inner)
    }

    let old = [1usize, 8, 256, 128];
    let new = [1usize, 8, 512, 128];

    // Seq-major: one block (batch), fixed inner stride kv_heads*head_dim, and the
    // single block base is 0 for both capacities, so the live prefix keeps its
    // byte offsets — the in-place copy is a no-op.
    let (seq_old_bases, seq_inner) = block_bases(&old, KvCommitLayout::SeqMajor);
    let (seq_new_bases, seq_inner_new) = block_bases(&new, KvCommitLayout::SeqMajor);
    assert_eq!(seq_inner, 8 * 128);
    assert_eq!(
        seq_inner_new,
        8 * 128,
        "per-token stride is capacity-independent"
    );
    assert_eq!(
        seq_old_bases, seq_new_bases,
        "no seq-major block base moves on growth"
    );
    assert_eq!(seq_old_bases, vec![0]);

    // Head-major: one block per head, and every head but head 0 moves to a wider
    // stride when the capacity grows.
    let (head_old_bases, head_inner) = block_bases(&old, KvCommitLayout::HeadMajor);
    let (head_new_bases, _) = block_bases(&new, KvCommitLayout::HeadMajor);
    assert_eq!(head_inner, 128);
    assert_ne!(
        head_old_bases, head_new_bases,
        "head-major re-strides on growth"
    );
    for head in 1..8 {
        assert!(head_new_bases[head] > head_old_bases[head]);
    }
}

// Batch-N control (stage 2b-impl-2, #750): head-major growing-bucket growth is
// batch-general, seq-major growing-bucket growth at batch>1 is an explicit named
// refusal (it would relocate every sequence b>0). This asserts the geometry math
// at batch>1 even though runtime batch stays fixed to 1 — a transposed axis or a
// silently wrong capacity-dependent stride could not surface at batch=1.
#[test]
fn kv_growth_byte_layout_refuses_seq_major_batch_n_and_allows_head_major_batch_n() {
    // Head-major: batch axis outermost, byte layout == declared shape, grow axis
    // 2, block count = batch * kv_heads — each (batch, head) stripe re-strides
    // independently and correctly, so batch-N growth is exact.
    let head_batch_n = [3usize, 8, 512, 128];
    let (bytes, axis) = kv_growth_byte_layout(&head_batch_n, KvCommitLayout::HeadMajor)
        .expect("head-major batch-N growing bucket is batch-general");
    assert_eq!(bytes, head_batch_n.to_vec());
    assert_eq!(axis, 2);
    let blocks: usize = bytes[..axis].iter().product();
    assert_eq!(blocks, 3 * 8, "head-major blocks = batch * kv_heads");

    // Seq-major growing bucket at batch>1 is refused with a named error rather
    // than a silently wrong capacity-dependent stride.
    let seq_batch_n = [3usize, 8, 512, 128];
    let error = kv_growth_byte_layout(&seq_batch_n, KvCommitLayout::SeqMajor)
        .expect_err("seq-major batch-N growing bucket must be refused");
    let message = error.to_string();
    assert!(message.contains("seq-major"), "names the layout: {message}");
    assert!(message.contains("batch 3"), "names the batch: {message}");
    assert!(
        message.contains("relocat"),
        "names the constraint: {message}"
    );

    // Batch-1 seq-major is unaffected: byte-identical BSNH permutation, grow
    // axis 1.
    let seq_batch_1 = [1usize, 8, 512, 128];
    let (seq_bytes, seq_axis) = kv_growth_byte_layout(&seq_batch_1, KvCommitLayout::SeqMajor)
        .expect("seq-major batch-1 unaffected");
    assert_eq!(seq_bytes, vec![1, 512, 8, 128]);
    assert_eq!(seq_axis, 1);
}

#[test]
fn cuda_fixed_state_shapes_reject_unbounded_non_batch_dimensions() {
    let error = DecodeCudaState::persistent_state_shapes(
        "state",
        DataType::Float16,
        &[Dim::Symbolic(SymbolId(0)), Dim::Symbolic(SymbolId(1))],
        1,
        128,
        true,
    )
    .expect_err("non-batch fixed-state dimensions require static bounds");
    assert!(error.to_string().contains(
        "dimension 1 in shape [Symbolic(SymbolId(0)), Symbolic(SymbolId(1))] is symbolic"
    ));
}

#[test]
fn unit_symbol_collection_is_structural_and_batch_aware() {
    // input_ids / position_ids are bound to `[1, 1]` at decode, so *every*
    // symbolic axis is a decode-unit (batch or query-seq). attention_mask
    // and past-KV grow along their sequence axis, so only axis 0 (batch) is
    // a unit; the total_seq / past symbols must NOT be collected.
    let batch = SymbolId(0);
    let query_seq = SymbolId(1);
    let total = SymbolId(2);
    let past = SymbolId(3);

    let mut unit = HashSet::new();
    // input_ids: [batch, query_seq]
    DecodeCudaState::collect_unit_symbols(
        &[Dim::Symbolic(batch), Dim::Symbolic(query_seq)],
        false,
        &mut unit,
    );
    // attention_mask: [batch, total] — batch only.
    DecodeCudaState::collect_unit_symbols(
        &[Dim::Symbolic(batch), Dim::Symbolic(total)],
        true,
        &mut unit,
    );
    // past-KV: [batch, heads, past, head_dim] — batch only.
    DecodeCudaState::collect_unit_symbols(
        &[
            Dim::Symbolic(batch),
            Dim::Static(4),
            Dim::Symbolic(past),
            Dim::Static(8),
        ],
        true,
        &mut unit,
    );

    assert!(unit.contains(&batch));
    assert!(unit.contains(&query_seq));
    assert!(
        !unit.contains(&total),
        "total_seq must not be a decode unit"
    );
    assert!(!unit.contains(&past), "past must not be a decode unit");
}

#[test]
fn unresolved_symbolic_axis_flags_only_non_unit_symbols() {
    let batch = SymbolId(0);
    let query_seq = SymbolId(1);
    let total = SymbolId(2);
    let unit = HashSet::from([batch, query_seq]);

    // Fully static aux output: always bindable.
    assert_eq!(
        DecodeCudaState::unresolved_symbolic_axis(&[Dim::Static(1), Dim::Static(1536)], &unit),
        None
    );
    // Symbolic dim that IS a decode unit (batch): safe to collapse to 1.
    assert_eq!(
        DecodeCudaState::unresolved_symbolic_axis(
            &[Dim::Symbolic(batch), Dim::Static(1536)],
            &unit
        ),
        None
    );
    // Symbolic dim that is NOT batch/query-seq (an accumulator indexed by
    // total_seq): flagged with its axis and symbol so decode declines to
    // persistently bind it.
    assert_eq!(
        DecodeCudaState::unresolved_symbolic_axis(
            &[Dim::Static(1), Dim::Symbolic(total), Dim::Static(64)],
            &unit
        ),
        Some((1, total))
    );
}

#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_binds_rank3_fixed_state_without_changing_growing_kv() -> anyhow::Result<()> {
    if std::env::var_os("ONNX_GENAI_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set ONNX_GENAI_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    let mut session =
        build_cuda_decoder_with_fixed_state(false, Some(16), AuxOutput::StaticUnit, true)?;
    let state = session.cuda.as_mut().expect("CUDA state");
    assert_eq!(state.kv_binding_range.len(), 2);
    let fixed = state
        .bindings
        .iter_mut()
        .find(|binding| binding.input_name() == "past_key_values.0.conv_state")
        .expect("rank-3 fixed state binding");
    assert_eq!(fixed.physical_shape(), &[1, 4, 3]);
    assert_eq!(fixed.logical_shape(), &[1, 4, 3]);
    assert!(fixed.read_bytes()?.iter().all(|byte| *byte == 0));

    session.decode(&[7], 0)?;
    let state = session.cuda.as_mut().expect("CUDA state");
    for binding in &state.bindings[state.kv_binding_range.clone()] {
        assert_eq!(binding.logical_shape()[2], 1);
    }
    let fixed = state
        .bindings
        .iter_mut()
        .find(|binding| binding.input_name() == "past_key_values.0.conv_state")
        .expect("rank-3 fixed state binding");
    assert_eq!(fixed.logical_shape(), &[1, 4, 3]);
    assert!(fixed.read_bytes()?.iter().all(|byte| *byte == 0));
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
#[ignore = "fixture defect, not a product bug (#1284): the synthetic decoder routes growable KV \
through Cast, not a capacity-form attention op, so `binding_consumers_use_physical_capacity` \
correctly sees a growing logical prefix (past_key_values.* physical [1,1,16,1] vs logical \
[1,1,0,1]) and declines CUDA-graph capture (`persistent_inputs_have_fixed_logical_shapes`). This \
asserts captures=1, which the fixture cannot deliver. Unskipping requires the fixture's KV to feed \
a real CUDA attention kernel (GroupQueryAttention / mask-driven Attention / IndexShare), which \
changes what the test verifies — a real fixture rewrite, not a five-minute fix. Do not weaken the \
captures=1 / bit-exact assertions to force green."]
fn native_cuda_capture_replay_is_bit_exact_and_refreshes_decode_inputs() -> anyhow::Result<()> {
    if std::env::var_os("ONNX_GENAI_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set ONNX_GENAI_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    const MAX_LEN: usize = 16;
    const TOKENS: [TokenId; 10] = [3, 17, 5, 29, 11, 23, 7, 31, 13, 2];

    let mut eager = capture_safe_cuda_decoder(false, MAX_LEN)?;
    let eager_addresses = binding_addresses(&eager);
    let eager_first = run_capture_safe_decode(&mut eager, &TOKENS, &eager_addresses, MAX_LEN)?;
    let eager_stats = eager.cuda_kv_debug_stats().expect("CUDA stats");
    assert!(!eager_stats.graph.enabled);
    assert_eq!(eager_stats.graph.captures, 0);
    assert_eq!(eager_stats.graph.replays, 0);
    assert_eq!(eager_stats.graph.fallbacks, 0);
    assert!(eager.cuda_graph_fallback_reason().is_none());

    let mut captured = capture_safe_cuda_decoder(true, MAX_LEN)?;
    {
        let state = captured.cuda.as_ref().expect("CUDA state");
        assert_eq!(state.auxiliary_binding_range.len(), 1);
        assert_eq!(
            state.bindings[state.auxiliary_binding_range.start].output_name(),
            Some("auxiliary_state")
        );
        assert!(state.auxiliary_binding_range.end <= state.base_binding_count);
    }
    let captured_addresses = binding_addresses(&captured);
    let captured_first =
        run_capture_safe_decode(&mut captured, &TOKENS, &captured_addresses, MAX_LEN)?;
    let first_stats = captured.cuda_kv_debug_stats().expect("CUDA stats");
    assert!(first_stats.graph.enabled);
    assert_eq!(first_stats.graph.captures, 1);
    assert_eq!(first_stats.graph.replays, TOKENS.len() as u64 - 2);
    assert_eq!(first_stats.graph.fallbacks, 0);
    assert!(captured.cuda_graph_fallback_reason().is_none());
    assert_eq!(captured_first, eager_first);
    assert_eq!(
        captured_first,
        TOKENS
            .iter()
            .map(|&token| vec![(token as f32).to_bits()])
            .collect::<Vec<_>>()
    );
    assert_eq!(captured_addresses, binding_addresses(&captured));
    assert_eq!(
        first_stats.kv_transfers,
        DeviceBindingTransferStats::default()
    );

    eager.reset()?;
    captured.reset()?;
    let eager_second = run_capture_safe_decode(&mut eager, &TOKENS, &eager_addresses, MAX_LEN)?;
    let captured_second =
        run_capture_safe_decode(&mut captured, &TOKENS, &captured_addresses, MAX_LEN)?;
    let second_stats = captured.cuda_kv_debug_stats().expect("CUDA stats");
    assert_eq!(captured_second, eager_second);
    assert_eq!(captured_second, captured_first);
    assert_eq!(second_stats.graph.captures, 2);
    assert_eq!(second_stats.graph.replays, 2 * (TOKENS.len() as u64 - 2));
    assert_eq!(second_stats.graph.fallbacks, 0);
    assert_eq!(captured_addresses, binding_addresses(&captured));
    assert_eq!(
        second_stats.kv_transfers,
        DeviceBindingTransferStats::default()
    );

    eprintln!(
        "native CUDA capture-safe decode parity: captures={} replays={} fallbacks={} steps_per_generation={}",
        second_stats.graph.captures,
        second_stats.graph.replays,
        second_stats.graph.fallbacks,
        TOKENS.len()
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
#[ignore = "fixture defect, not a product bug (#1284): the synthetic decoder routes growable KV \
through Cast, not a capacity-form attention op, so `binding_consumers_use_physical_capacity` \
correctly sees a growing logical prefix (past_key_values.* physical [1,1,16,1] vs logical \
[1,1,0,1]) and declines CUDA-graph capture (`persistent_inputs_have_fixed_logical_shapes`). This \
asserts graph_enabled / captures=1, which the fixture cannot deliver. Unskipping requires the \
fixture's KV to feed a real CUDA attention kernel (GroupQueryAttention / mask-driven Attention / \
IndexShare), which changes what the test verifies — a real fixture rewrite, not a five-minute fix. \
Do not weaken the graph_enabled / bit-exact assertions to force green."]
fn native_cuda_symbolic_batch_aux_captures_bit_exact() -> anyhow::Result<()> {
    // F2 positive case: an auxiliary output with a *genuinely symbolic* dim
    // (`batch`) that resolves to 1 at decode must remain persistently
    // bindable and fully capturable — capture succeeds, no fallback, and
    // replay is bit-exact with the eager device path.
    if std::env::var_os("ONNX_GENAI_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set ONNX_GENAI_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    const MAX_LEN: usize = 16;
    const TOKENS: [TokenId; 8] = [3, 17, 5, 29, 11, 23, 7, 31];

    let mut eager = build_cuda_decoder(false, MAX_LEN, AuxOutput::SymbolicBatch)?;
    let eager_addresses = binding_addresses(&eager);
    let eager_logits = run_capture_safe_decode(&mut eager, &TOKENS, &eager_addresses, MAX_LEN)?;

    let mut captured = build_cuda_decoder(true, MAX_LEN, AuxOutput::SymbolicBatch)?;
    {
        let state = captured.cuda.as_ref().expect("CUDA state");
        // The symbolic-batch aux output is structurally a decode unit, so it
        // is persistently bound (collapsed to [1, 1]) — F1 does NOT decline.
        assert!(state.graph_enabled);
        assert!(captured.cuda_auxiliary_bind_declines().is_empty());
        let state = captured.cuda.as_ref().unwrap();
        assert_eq!(state.auxiliary_binding_range.len(), 1);
        assert_eq!(
            state.bindings[state.auxiliary_binding_range.start].output_name(),
            Some("auxiliary_state")
        );
    }
    let captured_addresses = binding_addresses(&captured);
    let captured_logits =
        run_capture_safe_decode(&mut captured, &TOKENS, &captured_addresses, MAX_LEN)?;
    let stats = captured.cuda_kv_debug_stats().expect("CUDA stats");
    assert!(stats.graph.enabled);
    assert_eq!(stats.graph.captures, 1);
    assert_eq!(stats.graph.replays, TOKENS.len() as u64 - 2);
    assert_eq!(stats.graph.fallbacks, 0);
    assert!(captured.cuda_graph_fallback_reason().is_none());
    assert_eq!(captured_logits, eager_logits);
    assert_eq!(
        captured_logits,
        TOKENS
            .iter()
            .map(|&token| vec![(token as f32).to_bits()])
            .collect::<Vec<_>>()
    );
    assert_eq!(captured_addresses, binding_addresses(&captured));
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_logits_rows_aux_stays_persistently_bound() -> anyhow::Result<()> {
    // An auxiliary output shaped by the `logits_indices` rows (e.g. the hidden
    // state of each logits row) is a decode unit: captured decode binds
    // `logits_indices` to one row, so capture is not declined for it.
    if std::env::var_os("ONNX_GENAI_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set ONNX_GENAI_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }
    let decoder = build_cuda_decoder(true, 16, AuxOutput::SymbolicLogitsRows)?;
    assert!(
        decoder.cuda_auxiliary_bind_declines().is_empty(),
        "{:?}",
        decoder.cuda_auxiliary_bind_declines()
    );
    let state = decoder.cuda.as_ref().expect("CUDA state");
    assert_eq!(state.auxiliary_binding_range.len(), 1);
    assert_eq!(
        state.bindings[state.auxiliary_binding_range.start].output_name(),
        Some("auxiliary_state")
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_symbolic_total_seq_aux_declines_capture_but_decodes_eagerly() -> anyhow::Result<()> {
    // F2 negative case (the F1 path): an auxiliary output whose symbolic dim
    // is `total_seq` — NOT batch/query-seq — cannot be collapsed to a fixed
    // persistent binding without under-allocating. F1 must decline capture
    // at binding time (leaving the output unbound), yet decode MUST still
    // work via the eager device path, producing correct output.
    if std::env::var_os("ONNX_GENAI_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set ONNX_GENAI_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    const MAX_LEN: usize = 16;
    const TOKENS: [TokenId; 8] = [3, 17, 5, 29, 11, 23, 7, 31];

    // Request graph capture; F1 must decline it structurally.
    let mut declined = build_cuda_decoder(true, MAX_LEN, AuxOutput::SymbolicTotalSeq)?;
    {
        let state = declined.cuda.as_ref().expect("CUDA state");
        assert!(
            !state.graph_enabled,
            "F1 must disable capture for an unresolved-symbolic aux output"
        );
        // The unbindable aux output is left out of the persistent bindings.
        assert_eq!(state.auxiliary_binding_range.len(), 0);
    }
    let declines = declined.cuda_auxiliary_bind_declines();
    assert_eq!(declines.len(), 1);
    assert!(declines[0].contains("auxiliary_state"));
    assert!(declines[0].contains("total"));
    assert!(declines[0].contains("not structurally batch or query-seq"));

    let addresses = binding_addresses(&declined);
    let declined_logits = run_capture_safe_decode(&mut declined, &TOKENS, &addresses, MAX_LEN)?;
    let stats = declined.cuda_kv_debug_stats().expect("CUDA stats");
    assert!(!stats.graph.enabled);
    assert_eq!(stats.graph.captures, 0);
    assert_eq!(stats.graph.replays, 0);
    assert_eq!(stats.graph.fallbacks, 0);
    let reason = stats
        .graph
        .decline_reason
        .as_deref()
        .expect("a binding-time capture decline must be observable");
    assert!(
        reason.contains("predicate `auxiliary_outputs_have_fixed_persistent_shapes`"),
        "{reason}"
    );

    // Decode is bit-exact with a plain eager (graph_capture=false) run — the
    // unresolved aux output changes nothing about the decode result.
    let mut eager = build_cuda_decoder(false, MAX_LEN, AuxOutput::SymbolicTotalSeq)?;
    let eager_addresses = binding_addresses(&eager);
    let eager_logits = run_capture_safe_decode(&mut eager, &TOKENS, &eager_addresses, MAX_LEN)?;
    assert_eq!(declined_logits, eager_logits);
    assert_eq!(
        declined_logits,
        TOKENS
            .iter()
            .map(|&token| vec![(token as f32).to_bits()])
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn native_decode_accepts_last_token_only_logits_and_advances_kv() {
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(true),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load decoder");

    let logits = session.decode(&[1, 2, 3], 0).expect("prefill");
    assert_eq!(logits, LogitsBatch::from_host_rows(vec![vec![10.0, 20.0]]));
    assert_eq!(session.current_len(), 3);

    let logits = session.decode(&[4], 3).expect("decode");
    assert_eq!(logits, LogitsBatch::from_host_rows(vec![vec![10.0, 20.0]]));
    assert_eq!(session.current_len(), 4);
}

#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_qwen_decode_matches_cpu_tokens() -> anyhow::Result<()> {
    if std::env::var_os("ONNX_GENAI_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set ONNX_GENAI_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    let Some(model_dir) = qwen_cuda_smoke_model_dir() else {
        return Ok(());
    };
    let compressed_lookups = compressed_state_map_lookups();
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let prompt = tokenizer.encode("Hello")?;
    const HORIZON: usize = 64;
    let generate = |session: &mut NativeDecodeSession| -> anyhow::Result<(Vec<TokenId>, u128)> {
        let mut logits = session
            .decode(&prompt, 0)?
            .pop()
            .context("prefill must produce logits")?;
        let mut tokens = Vec::with_capacity(HORIZON);
        let mut decode_nanos = 0u128;
        for step in 0..HORIZON {
            let token = logits
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .map(|(index, _)| index as TokenId)
                .context("logits must not be empty")?;
            tokens.push(token);
            if step + 1 == HORIZON {
                break;
            }
            let start = std::time::Instant::now();
            logits = session
                .decode(&[token], session.current_len())?
                .pop()
                .context("decode must produce logits")?;
            decode_nanos += start.elapsed().as_nanos();
        }
        Ok((tokens, decode_nanos))
    };

    let mut cpu = NativeDecodeSession::load(model_dir.join("model.onnx"), NativeDecodeDevice::Cpu)?;
    let (cpu_tokens, _) = generate(&mut cpu)?;
    assert_eq!(
        cpu.compressed_state_path_stats(),
        CompressedStatePathStats::default()
    );
    drop(cpu);
    assert_eq!(compressed_state_map_lookups(), compressed_lookups);

    let mut eager = NativeDecodeSession::load_with_cuda_options(
        model_dir.join("model.onnx"),
        NativeDecodeDevice::Cuda { index: Some(0) },
        NativeDecodeCudaOptions {
            decode_batch: None,
            kv_max_len: Some(128),
            metadata_max_len: None,
            graph_capture: Some(false),
            weight_offload_enabled: None,
            weight_offload_stable_va: None,
        },
    )?;
    let eager_before = eager
        .cuda_kv_debug_stats()
        .context("CUDA session must expose device KV stats")?;
    let (eager_tokens, eager_nanos) = generate(&mut eager)?;
    let eager_after = eager.cuda_kv_debug_stats().unwrap();
    assert!(!eager_after.graph.enabled);
    assert_eq!(eager_after.graph.captures, 0);
    assert_eq!(eager_after.graph.replays, 0);
    assert_eq!(
        eager.compressed_state_path_stats(),
        CompressedStatePathStats::default()
    );
    drop(eager);
    assert_eq!(compressed_state_map_lookups(), compressed_lookups);

    let mut captured = NativeDecodeSession::load_with_cuda_options(
        model_dir.join("model.onnx"),
        NativeDecodeDevice::Cuda { index: Some(0) },
        NativeDecodeCudaOptions {
            decode_batch: None,
            kv_max_len: Some(128),
            metadata_max_len: None,
            graph_capture: Some(true),
            weight_offload_enabled: None,
            weight_offload_stable_va: None,
        },
    )?;
    let captured_before = captured.cuda_kv_debug_stats().unwrap();
    let (captured_tokens, captured_nanos) = generate(&mut captured)?;
    let captured_after = captured.cuda_kv_debug_stats().unwrap();

    assert_eq!(cpu_tokens.len(), HORIZON);
    assert_eq!(eager_tokens, cpu_tokens);
    assert_eq!(captured_tokens, eager_tokens);
    assert_eq!(
        &cpu_tokens[..8],
        &[11576, 42740, 11, 358, 614, 264, 3405, 911]
    );
    assert_eq!(eager_before.device_ptrs, eager_after.device_ptrs);
    assert_eq!(captured_before.device_ptrs, captured_after.device_ptrs);
    assert_eq!(
        captured_after.kv_transfers,
        DeviceBindingTransferStats::default()
    );
    assert!(captured_after.graph.enabled);
    assert_eq!(captured_after.graph.captures, 1);
    assert_eq!(captured_after.graph.replays, HORIZON as u64 - 2);
    assert_eq!(captured_after.graph.fallbacks, 0);
    assert!(captured.cuda_graph_fallback_reason().is_none());
    assert_eq!(
        captured.compressed_state_path_stats(),
        CompressedStatePathStats::default(),
        "default-off first capture and warmed replay must perform zero compressed-state lookups \
         or telemetry updates"
    );

    let eager_us = eager_nanos as f64 / (HORIZON - 1) as f64 / 1000.0;
    let captured_us = captured_nanos as f64 / (HORIZON - 1) as f64 / 1000.0;
    eprintln!(
        "native CUDA decode wall-time: eager={eager_us:.1} us/token, graph-flag={captured_us:.1} us/token, delta={:.1}%",
        (captured_us / eager_us - 1.0) * 100.0
    );

    captured.rewind(captured_after.logical_len - 2)?;
    let rewound = captured.cuda_kv_debug_stats().unwrap();
    assert_eq!(rewound.logical_len, captured_after.logical_len - 2);
    assert_eq!(rewound.device_ptrs, captured_before.device_ptrs);
    assert_eq!(rewound.kv_transfers, DeviceBindingTransferStats::default());

    captured.reset()?;
    let (second_tokens, _) = generate(&mut captured)?;
    assert_eq!(second_tokens, captured_tokens);

    captured.reset()?;
    let error = captured
        .decode(&vec![0; 129], 0)
        .expect_err("decode beyond configured KV capacity must fail");
    assert!(error.to_string().contains("CUDA KV capacity exceeded"));
    drop(captured);
    assert_eq!(
        compressed_state_map_lookups(),
        compressed_lookups,
        "default-off capture/replay/rewind/teardown must perform zero compressed-state map lookups"
    );
    Ok(())
}

/// VMM-backed CUDA KV must reserve full context while committing only the
/// buckets the sequence can touch.
///
/// This is the wiring test the allocator-only committed-range test cannot be.
/// It reads committed bytes from the KV bindings themselves, not from global VMM
/// counters that unrelated workspaces can move. Sabotaging the initial committed
/// range or dropping `committed_ranges` in the plumbing makes the load-time KV
/// commitment equal the full-context reservation and this test fails; sabotaging
/// `commits_on_demand()` makes growth replace the bindings and this test fails.
#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_vmm_kv_grows_in_place_and_commits_more_granules() -> anyhow::Result<()> {
    if std::env::var_os("ONNX_GENAI_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set ONNX_GENAI_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }
    let _guard = env_lock()
        .lock()
        .expect("CUDA smoke env mutex should not be poisoned");

    let Some(model_dir) = qwen_cuda_smoke_model_dir() else {
        return Ok(());
    };
    let _vmm = EnvVarGuard::set("ONNX_GENAI_CUDA_VMM", "1");
    let _graph = EnvVarGuard::set("ONNX_GENAI_CUDA_GRAPH", "0");
    let _kv_max = EnvVarGuard::set("ONNX_GENAI_CUDA_KV_MAX_LEN", "32768");
    nxrt_cuda_memory::vmm_allocator::reset_global_vmm_stats();

    let mut session = NativeDecodeSession::load_with_resolved_io(
        model_dir.join("model.onnx"),
        NativeDecodeDevice::Cuda { index: Some(0) },
    )?;
    let before = session
        .cuda_kv_debug_stats()
        .context("CUDA session must expose KV stats")?;
    let full_kv = usize::try_from(session.kv_reservation(before.hard_max_len)?.0)
        .context("full KV reservation fits in usize")?;
    let binding_count = before.device_ptrs.len();
    let granule = before
        .kv_committed_bytes
        .checked_div(binding_count)
        .context("CUDA KV stats must include at least one binding")?;
    let expected_committed = |stats: &CudaKvDebugStats| -> usize {
        stats
            .device_ptrs
            .iter()
            .zip(stats.kv_physical_bytes_by_binding.iter())
            .map(|(&ptr, &bytes)| {
                if bytes == 0 {
                    0
                } else {
                    ((ptr % granule) + bytes).div_ceil(granule) * granule
                }
            })
            .sum()
    };
    let expected_physical_bytes =
        |stats: &CudaKvDebugStats| -> usize { stats.kv_physical_bytes_by_binding.iter().sum() };
    assert_eq!(
        before.kv_committed_bytes,
        expected_committed(&before),
        "load must commit exactly the rounded physical KV bucket, not the full reserved context"
    );
    assert!(
        expected_physical_bytes(&before) < full_kv / 2,
        "VMM KV should expose only the initial physical bucket at load: physical={} full_context={full_kv}",
        expected_physical_bytes(&before)
    );
    assert!(
        before.kv_committed_bytes < full_kv,
        "VMM KV should commit far less than the full reserved context at load: committed={} full_context={full_kv}",
        before.kv_committed_bytes
    );

    let required = 8193;
    assert!(
        before.hard_max_len >= required,
        "CUDA smoke fixture must allow growth to {required} tokens; hard max is {}",
        before.hard_max_len
    );
    session
        .cuda
        .as_mut()
        .context("CUDA state must be present")?
        .ensure_capacity(&mut session.session, required)?;

    let after = session.cuda_kv_debug_stats().unwrap();
    let expected_delta = expected_committed(&after) - expected_committed(&before);
    assert_eq!(
        before.device_ptrs, after.device_ptrs,
        "VMM KV growth must commit the existing virtual range, not replace bindings"
    );
    assert_eq!(
        after.kv_committed_bytes - before.kv_committed_bytes,
        expected_delta,
        "growth must commit exactly the next KV bucket delta, not global workspace traffic"
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_verify_rewind_no_kv_corruption() -> anyhow::Result<()> {
    // WP1 exit criterion on real device KV: decode K draft tokens through the
    // eager M=K verify primitive, rewind to the committed length (past+j), and
    // prove a subsequent M=1 decode is BIT-IDENTICAL to a fresh M=1 decode from
    // the same committed prefix. Bit-identity proves the rewind left no stale
    // KV columns attended. Both rewind regimes are exercised: option (b)
    // (invalidate-on-rewind, the default) and the dormant option (c) guard
    // (retain-graph-on-rewind), which must be equally KV-correct.
    if std::env::var_os("ONNX_GENAI_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set ONNX_GENAI_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    let Some(model_dir) = qwen_cuda_smoke_model_dir() else {
        return Ok(());
    };
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let prompt = tokenizer.encode("The quick brown fox")?;

    let argmax = |row: &[f32]| -> TokenId {
        row.iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(index, _)| index as TokenId)
            .expect("logits row must not be empty")
    };
    let make = |graph: bool| -> anyhow::Result<NativeDecodeSession> {
        NativeDecodeSession::load_with_cuda_options(
            model_dir.join("model.onnx"),
            NativeDecodeDevice::Cuda { index: Some(0) },
            NativeDecodeCudaOptions {
                decode_batch: None,
                kv_max_len: Some(128),
                metadata_max_len: None,
                graph_capture: Some(graph),
                weight_offload_enabled: None,
                weight_offload_stable_va: None,
            },
        )
    };

    // Oracle: greedy-continue the prompt to obtain a deterministic draft.
    let mut oracle = make(true)?;
    let mut logits = oracle.decode(&prompt, 0)?.pop().context("prefill logits")?;
    let mut cont = Vec::new();
    for _ in 0..6 {
        let token = argmax(&logits);
        cont.push(token);
        logits = oracle
            .decode(&[token], oracle.current_len())?
            .pop()
            .context("oracle decode logits")?;
    }
    drop(oracle);

    let past = prompt.len();
    let draft = &cont[..4];
    let j = 2usize; // pretend the driver accepted 2 of the 4 draft tokens
    let feed = cont[j]; // deterministic next token fed after the committed prefix

    for retain in [false, true] {
        let mut verify_sess = make(true)?;
        verify_sess.decode(&prompt, 0)?;
        if retain {
            verify_sess.set_retain_graph_on_rewind(true);
        }
        assert_eq!(verify_sess.current_len(), past);

        // Eager M=K verify pass returns one logits row per draft position.
        let rows = verify_sess.decode_verify(draft, past)?;
        assert_eq!(rows.len(), draft.len());
        assert_eq!(verify_sess.current_len(), past + draft.len());

        // Rewind to the committed length; mask/KV logical shapes must follow.
        verify_sess.rewind(past + j)?;
        assert_eq!(verify_sess.current_len(), past + j);
        let stats = verify_sess.cuda_kv_debug_stats().unwrap();
        assert_eq!(stats.logical_len, past + j);

        let after = verify_sess.decode(&[feed], past + j)?;

        // Fresh M=1 reference from the committed prefix prompt ++ draft[..j].
        let mut fresh = make(true)?;
        let mut committed = prompt.clone();
        committed.extend_from_slice(&draft[..j]);
        fresh.decode(&committed, 0)?;
        let fresh_after = fresh.decode(&[feed], committed.len())?;

        let after_bits = after
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        let fresh_bits = fresh_after
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(
            after_bits, fresh_bits,
            "verify+rewind (retain_graph_on_rewind={retain}) corrupted device KV vs fresh M=1 decode"
        );
    }
    Ok(())
}

#[test]
fn native_logits_shapes_match_ort_semantics() {
    let cases = [
        (vec![3], 1),
        (vec![1, 3], 1),
        (vec![2, 3], 2),
        (vec![1, 1, 3], 1),
        (vec![1, 2, 3], 2),
        (vec![2, 2, 3], 2),
    ];
    for (shape, expected_rows) in cases {
        let values = (0..shape.iter().product::<usize>())
            .map(|value| value as f32)
            .collect::<Vec<_>>();
        let tensor = Tensor::from_f32(&shape, &values).expect("create logits");
        let logits = extract_logits(&tensor).expect("extract logits");
        assert_eq!(logits.len(), expected_rows, "shape {shape:?}");
        assert_eq!(logits[0].len(), 3, "shape {shape:?}");
    }

    let tensor = Tensor::from_f32(&[1, 1, 1, 3], &[0.0; 3]).expect("create logits");
    let error = extract_logits(&tensor).expect_err("rank-four logits must be rejected");
    assert!(
        error
            .to_string()
            .contains("unsupported logits tensor shape")
    );
}

/// Build a rank-4 growable KV pair consumed by a `com.microsoft::GroupQueryAttention`
/// node at its past_key/past_value slots (`inputs[3]` / `inputs[4]`) producing
/// `present.0.key` / `present.0.value` at `outputs[1]` / `outputs[2]`.
fn graph_with_gqa_consuming_past(
    past_key_name: &str,
    present_key_name: &str,
    past_val_name: &str,
    present_val_name: &str,
    add_shape_consumer: bool,
) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    graph.set_opset_import("com.microsoft", 1);
    let batch = graph.intern_symbol("batch");
    let past = graph.intern_symbol("past");
    let q = graph.create_named_value(
        "q",
        DataType::Float32,
        vec![batch.into(), 1.into(), 1.into()],
    );
    let past_key = graph.create_named_value(
        past_key_name,
        DataType::Float32,
        vec![batch.into(), 1.into(), past.into(), 1.into()],
    );
    let past_val = graph.create_named_value(
        past_val_name,
        DataType::Float32,
        vec![batch.into(), 1.into(), past.into(), 1.into()],
    );
    graph.add_input(q);
    graph.add_input(past_key);
    graph.add_input(past_val);
    let attn_out = graph.create_named_value(
        "attn_out",
        DataType::Float32,
        vec![batch.into(), 1.into(), 1.into()],
    );
    let present_key = graph.create_named_value(
        present_key_name,
        DataType::Float32,
        vec![batch.into(), 1.into(), past.into(), 1.into()],
    );
    let present_val = graph.create_named_value(
        present_val_name,
        DataType::Float32,
        vec![batch.into(), 1.into(), past.into(), 1.into()],
    );
    let mut node = nxrt_ir::Node::new(
        nxrt_ir::NodeId(0),
        "GroupQueryAttention",
        vec![Some(q), None, None, Some(past_key), Some(past_val)],
        vec![attn_out, present_key, present_val],
    );
    node.set_domain("com.microsoft");
    graph.insert_node(node);
    if add_shape_consumer {
        let shape_out = graph.create_named_value("past_shape", DataType::Int64, vec![4.into()]);
        graph.insert_node(nxrt_ir::Node::new(
            nxrt_ir::NodeId(1),
            "Shape",
            vec![Some(past_key)],
            vec![shape_out],
        ));
        graph.add_output(shape_out);
    }
    graph.add_output(present_key);
    graph.add_output(present_val);
    graph
}

#[test]
fn all_pasts_consumed_by_gqa_true_only_when_every_past_exclusively_feeds_gqa() {
    let past_k = "past_key_values.0.key".to_string();
    let present_k = "present.0.key".to_string();
    let past_v = "past_key_values.0.value".to_string();
    let present_v = "present.0.value".to_string();
    let gqa_graph = graph_with_gqa_consuming_past(&past_k, &present_k, &past_v, &present_v, false);
    let valid_pairs = HashMap::from([
        (present_k.clone(), past_k.clone()),
        (present_v.clone(), past_v.clone()),
    ]);
    assert!(all_pasts_consumed_by_gqa(&gqa_graph, &valid_pairs).is_ok());

    // Binding only one side (K without V) must be declined so GQA never sees
    // physical capacity on K and logical length on V.
    let key_only = HashMap::from([(present_k.clone(), past_k.clone())]);
    let one_sided_err = all_pasts_consumed_by_gqa(&gqa_graph, &key_only)
        .expect_err("one-sided K-only binding must decline in-place KV");
    assert!(one_sided_err.contains("only one side"), "{one_sided_err}");

    // A past that no GQA node consumes must not enable the in-place path.
    let missing_pairs = HashMap::from([(
        "present.1.value".to_string(),
        "past_key_values.1.value".to_string(),
    )]);
    assert!(all_pasts_consumed_by_gqa(&gqa_graph, &missing_pairs).is_err());

    // Empty pair sets are never eligible.
    assert!(all_pasts_consumed_by_gqa(&gqa_graph, &HashMap::new()).is_err());

    // An extra logical-shape consumer (e.g. `Shape` on `past_key`) must
    // decline in-place binding so K and V never disagree on logical vs
    // physical sequence extent.
    let extra_consumer_graph =
        graph_with_gqa_consuming_past(&past_k, &present_k, &past_v, &present_v, true);
    let err = all_pasts_consumed_by_gqa(&extra_consumer_graph, &valid_pairs)
        .expect_err("Shape consumer on past_key must decline in-place KV");
    assert!(err.contains("2 consumers"), "{err}");
}

#[test]
fn all_pasts_consumed_by_gqa_false_for_concat_producer() {
    // The `tiny_decoder` builds present KV with a plain `Concat`, which has
    // no append-aware in-place path, so the gate must decline it.
    let session = tiny_decoder(false);
    let pairs = HashMap::from([
        (
            "present.0.key".to_string(),
            "past_key_values.0.key".to_string(),
        ),
        (
            "present.0.value".to_string(),
            "past_key_values.0.value".to_string(),
        ),
    ]);
    assert!(all_pasts_consumed_by_gqa(session.graph(), &pairs).is_err());
}

#[test]
fn decode_cpu_kv_state_declines_non_gqa_model() {
    // End-to-end gate: on a Concat-based decoder the persistent CPU KV state
    // must refuse to bind (returns `Ok(None)`), keeping the safe copy path.
    let mut session = tiny_decoder(false);
    let mut present_to_past = HashMap::new();
    present_to_past.insert(
        "present.0.key".to_string(),
        "past_key_values.0.key".to_string(),
    );
    present_to_past.insert(
        "present.0.value".to_string(),
        "past_key_values.0.value".to_string(),
    );
    let scope = crate::ProcessorAllocationScope::standalone(0);
    let state = DecodeCpuKvState::new(&mut session, &present_to_past, 128, Some(&scope))
        .expect("an ineligible optional CPU profile must not consume descriptor quota");
    assert!(
        state.is_none(),
        "Concat producer must not take in-place path"
    );
}

#[test]
fn cpu_kv_binding_geometry_admits_half_precision_and_reports_decline_reasons() {
    use cpu::CpuKvBindingGeometry;
    use nxrt_session::IoMeta;

    let make_meta = |name: &str, dtype: DataType, shape: Vec<Dim>| IoMeta {
        name: name.to_string(),
        dtype,
        shape,
    };
    let rank4_static = vec![
        Dim::Static(1),
        Dim::Static(4),
        Dim::Symbolic(nxrt_ir::SymbolId(0)),
        Dim::Static(64),
    ];

    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let past = make_meta("past.0.key", dtype, rank4_static.clone());
        let present = make_meta("present.0.key", dtype, rank4_static.clone());
        assert!(
            CpuKvBindingGeometry::resolve(&past, Some(&present), 128).is_ok(),
            "dtype {dtype:?} must be admitted for CPU in-place KV"
        );
    }

    // Mixed encodings must be declined with a clear reason.
    let f16_past = make_meta("past.0.key", DataType::Float16, rank4_static.clone());
    let bf16_present = make_meta("present.0.key", DataType::BFloat16, rank4_static.clone());
    let mixed_err = CpuKvBindingGeometry::resolve(&f16_past, Some(&bf16_present), 128)
        .err()
        .expect("mixed f16/bf16 must be declined");
    assert!(mixed_err.contains("does not match"), "{mixed_err}");

    // Unsupported dtype must explain why.
    let i8_past = make_meta("past.0.key", DataType::Int8, rank4_static.clone());
    let i8_present = make_meta("present.0.key", DataType::Int8, rank4_static.clone());
    let dtype_err = CpuKvBindingGeometry::resolve(&i8_past, Some(&i8_present), 128)
        .err()
        .expect("Int8 must be declined");
    assert!(dtype_err.contains("unsupported KV dtype"), "{dtype_err}");

    // Dynamic head dim must explain which axis failed.
    let dyn_head = make_meta(
        "past.0.key",
        DataType::Float16,
        vec![
            Dim::Static(1),
            Dim::Static(4),
            Dim::Symbolic(nxrt_ir::SymbolId(0)),
            Dim::Symbolic(nxrt_ir::SymbolId(1)),
        ],
    );
    let dyn_err = CpuKvBindingGeometry::resolve(&dyn_head, Some(&dyn_head), 128)
        .err()
        .expect("dynamic head_dim must be declined");
    assert!(dyn_err.contains("axis 3"), "{dyn_err}");
}

#[test]
fn cpu_step_input_cache_reuses_mask_and_single_step_buffers() -> anyhow::Result<()> {
    let mut decoder =
        NativeDecodeSession::from_session_with_io(tiny_decoder(false), &tiny_decoder_io())?;

    // First single-token step allocates [1, 1] token, [1, 1] mask.
    let step1 = decoder.prepare_cpu_step_inputs(&[7], 0, 1, &[], true)?;
    let tok_ptr_1 = step1
        .iter()
        .find(|(n, _)| n == "input_ids")
        .unwrap()
        .1
        .device_ptr();
    assert_eq!(
        step1
            .iter()
            .find(|(n, _)| n == "input_ids")
            .unwrap()
            .1
            .to_vec_i64(),
        vec![7]
    );
    decoder.reclaim_cpu_step_inputs(step1);

    // Grow mask to length 4 -> allocates capacity 4; length 3 and 4 share it.
    let step2 = decoder.prepare_cpu_step_inputs(&[11], 3, 4, &[], true)?;
    let tok_ptr_2 = step2
        .iter()
        .find(|(n, _)| n == "input_ids")
        .unwrap()
        .1
        .device_ptr();
    assert_eq!(
        tok_ptr_2, tok_ptr_1,
        "single-token input_ids buffer must be reused in place"
    );
    assert_eq!(
        step2
            .iter()
            .find(|(n, _)| n == "input_ids")
            .unwrap()
            .1
            .to_vec_i64(),
        vec![11]
    );
    let mask_ptr_cap4 = step2
        .iter()
        .find(|(n, _)| n == "attention_mask")
        .unwrap()
        .1
        .device_ptr();
    assert_eq!(
        step2
            .iter()
            .find(|(n, _)| n == "attention_mask")
            .unwrap()
            .1
            .to_vec_i64(),
        vec![1, 1, 1, 1]
    );
    decoder.reclaim_cpu_step_inputs(step2);

    // Length 3 <= capacity 4: reuses the exact same attention_mask backing pointer!
    let step3 = decoder.prepare_cpu_step_inputs(&[13], 2, 3, &[], true)?;
    let mask3 = &step3.iter().find(|(n, _)| n == "attention_mask").unwrap().1;
    assert_eq!(mask3.device_ptr(), mask_ptr_cap4);
    assert_eq!(mask3.shape, vec![1, 3]);
    assert_eq!(mask3.to_vec_i64(), vec![1, 1, 1]);
    decoder.reclaim_cpu_step_inputs(step3);

    // Length 5 > capacity 4: doubles capacity to 8, so lengths 5..=8 share one backing.
    let step4 = decoder.prepare_cpu_step_inputs(&[17], 4, 5, &[], true)?;
    let mask_ptr_cap8 = step4
        .iter()
        .find(|(n, _)| n == "attention_mask")
        .unwrap()
        .1
        .device_ptr();
    decoder.reclaim_cpu_step_inputs(step4);

    let step5 = decoder.prepare_cpu_step_inputs(&[19], 7, 8, &[], true)?;
    let mask5 = &step5.iter().find(|(n, _)| n == "attention_mask").unwrap().1;
    assert_eq!(mask5.device_ptr(), mask_ptr_cap8);
    assert_eq!(mask5.to_vec_i64(), vec![1; 8]);
    decoder.reclaim_cpu_step_inputs(step5);

    // Reset releases cached buffers cleanly.
    decoder.reset()?;
    Ok(())
}

#[test]
fn cpu_inplace_kv_max_len_env_parsing() {
    let _guard = env_lock()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    // SAFETY: serialized by `env_lock`; each case restores the environment.
    unsafe { std::env::remove_var("ONNX_GENAI_CPU_KV_MAX_LEN") };
    assert_eq!(
        cpu_inplace_kv_max_len_from_env().expect("default"),
        DEFAULT_CPU_KV_MAX_LEN
    );

    unsafe { std::env::set_var("ONNX_GENAI_CPU_KV_MAX_LEN", "2048") };
    assert_eq!(cpu_inplace_kv_max_len_from_env().expect("custom"), 2048);

    unsafe { std::env::set_var("ONNX_GENAI_CPU_KV_MAX_LEN", "0") };
    assert!(cpu_inplace_kv_max_len_from_env().is_err(), "zero rejected");

    unsafe { std::env::set_var("ONNX_GENAI_CPU_KV_MAX_LEN", "notanumber") };
    assert!(
        cpu_inplace_kv_max_len_from_env().is_err(),
        "garbage rejected"
    );

    unsafe { std::env::remove_var("ONNX_GENAI_CPU_KV_MAX_LEN") };
}

/// Serializes the environment-variable-mutating tests so their `set_var`
/// calls do not race under the parallel test runner.
fn env_lock() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

/// The native position rank is derived from the graph's declared `position_ids`
/// shape: a conventional rank-2 `[batch, seq]` input maps to 1 coordinate axis,
/// while a rank-3 mrope `[N, batch, seq]` input maps to its static leading dim.
/// A non-static leading dim (or an absent input) is handled without inventing an
/// axis count.
#[test]
fn declared_position_rank_maps_graph_shape() {
    use nxrt_model_io::{DataType, TensorInfo};

    let inputs = vec![
        TensorInfo {
            name: "position_ids_2d".to_string(),
            dtype: DataType::Int64,
            shape: vec![1, -1],
        },
        TensorInfo {
            name: "position_ids_mrope".to_string(),
            dtype: DataType::Int64,
            shape: vec![3, -1, -1],
        },
        TensorInfo {
            name: "position_ids_dynamic_lead".to_string(),
            dtype: DataType::Int64,
            shape: vec![-1, -1, -1],
        },
    ];

    // Rank-2 conventional → 1 axis (the legacy `[1, S]` layout).
    assert_eq!(
        declared_position_rank(&inputs, Some("position_ids_2d")).unwrap(),
        1
    );
    // Rank-3 mrope with a static leading dim → that dim (3 coordinate streams).
    assert_eq!(
        declared_position_rank(&inputs, Some("position_ids_mrope")).unwrap(),
        3
    );
    // No declared position input → 1 (unused, harmless).
    assert_eq!(declared_position_rank(&inputs, None).unwrap(), 1);
    // A rank-3 input with a non-static leading dim cannot be resolved.
    assert!(declared_position_rank(&inputs, Some("position_ids_dynamic_lead")).is_err());
}

// ---------------------------------------------------------------------------
// Inc-1b PR-2: decode-inline routing decision (Harry guard #2 — runtime
// scan-axis extent==1 fallback). The plan is graph-property gated (an
// inlineable single-trip recurrent `Scan`), not a user flag; the with-Scan →
// sibling-built and dense → no-sibling gate is covered directly by the session
// crate's `decode_inline_sibling_folds_body_into_captured_graph_byte_exact` and
// `decode_inline_sibling_none_for_dense_graph` executor tests.
// ---------------------------------------------------------------------------

#[test]
fn decode_inline_routes_only_single_token_when_enabled() {
    // Enabled + sibling ready + single token + no eager step inputs → route to
    // the decode-inline exec.
    assert!(route_decode_inline_decision(
        DecodeInlineState::Enabled,
        true,
        1,
        false
    ));
    // Guard #2: a multi-token (extent≠1) step must fall back to the main Scan
    // executor even when the sibling is ready — never run a collapsed graph.
    assert!(!route_decode_inline_decision(
        DecodeInlineState::Enabled,
        true,
        2,
        false
    ));
    assert!(!route_decode_inline_decision(
        DecodeInlineState::Enabled,
        true,
        8,
        false
    ));
    // A zero-token step is not a decode step.
    assert!(!route_decode_inline_decision(
        DecodeInlineState::Enabled,
        true,
        0,
        false
    ));
}

/// PR-3 scope-lock (Harry #588 rec #4): a decoder that declares
/// `inputs_embeds`/routed step-input ports is NEVER routed to the decode-inline
/// sibling, even when it is otherwise a perfect candidate (Enabled + ready +
/// single token). This locks the author's stated scope against future dispatch
/// drift on both `decode_cuda` and the `decode_cuda_greedy` fast path.
#[test]
fn decode_inline_never_routes_when_decoder_has_eager_step_inputs() {
    // The exact single-token candidate that WOULD route (mutation baseline)...
    assert!(route_decode_inline_decision(
        DecodeInlineState::Enabled,
        true,
        1,
        false
    ));
    // ...is refused the instant the decoder declares eager step inputs.
    assert!(
        !route_decode_inline_decision(DecodeInlineState::Enabled, true, 1, true),
        "inputs_embeds/routed decoders must never reach the decode-inline sibling"
    );
    // Belt-and-suspenders across token counts.
    for count in [1usize, 2, 8] {
        assert!(!route_decode_inline_decision(
            DecodeInlineState::Enabled,
            true,
            count,
            true
        ));
    }
}

#[test]
fn decode_inline_never_routes_when_disabled_or_unbuilt() {
    // Untried / Disabled never route, regardless of token count.
    for state in [DecodeInlineState::Untried, DecodeInlineState::Disabled] {
        assert!(!route_decode_inline_decision(state, true, 1, false));
        assert!(!route_decode_inline_decision(state, false, 1, false));
    }
    // Enabled but no sibling actually built (defensive): never route.
    assert!(!route_decode_inline_decision(
        DecodeInlineState::Enabled,
        false,
        1,
        false
    ));
}

/// The native CUDA KV-cache layout is resolved from the model's declared
/// `kv_layout` descriptor, with an environment override for residency
/// diagnostics. Absent metadata means head-major — exactly the historical
/// behavior — so no currently-loadable model changes its committed geometry.
#[cfg(feature = "native-cuda")]
#[test]
fn cuda_kv_layout_resolves_from_metadata_with_env_override() {
    use super::cuda::resolve_cuda_kv_layout;
    use super::kv_commit::KvCommitLayout;
    use nxrt_metadata::KvCacheLayout;

    let _guard = env_lock().lock().unwrap();

    // Absent metadata → head-major (the historical default, byte-identical).
    {
        let _env = EnvVarGuard::set("ONNX_GENAI_CUDA_KV_LAYOUT", "");
        // A truly-empty value is not one of the recognized tokens, so it is
        // ignored and the metadata (here `None`) decides.
        unsafe {
            std::env::remove_var("ONNX_GENAI_CUDA_KV_LAYOUT");
        }
        assert_eq!(resolve_cuda_kv_layout(None), KvCommitLayout::HeadMajor);
        assert_eq!(
            resolve_cuda_kv_layout(Some(&KvCacheLayout::head_major_bnsh())),
            KvCommitLayout::HeadMajor
        );
        // A declared seq-major descriptor selects seq-major.
        assert_eq!(
            resolve_cuda_kv_layout(Some(&KvCacheLayout::seq_major_bsnh())),
            KvCommitLayout::SeqMajor
        );
    }

    // The env override wins over the descriptor, in both directions, so a
    // residency measurement can pin the layout regardless of the model.
    {
        let _env = EnvVarGuard::set("ONNX_GENAI_CUDA_KV_LAYOUT", "seq_major");
        assert_eq!(
            resolve_cuda_kv_layout(Some(&KvCacheLayout::head_major_bnsh())),
            KvCommitLayout::SeqMajor
        );
    }
    {
        let _env = EnvVarGuard::set("ONNX_GENAI_CUDA_KV_LAYOUT", "head_major");
        assert_eq!(
            resolve_cuda_kv_layout(Some(&KvCacheLayout::seq_major_bsnh())),
            KvCommitLayout::HeadMajor
        );
    }
    // An unrecognized override token is ignored (falls back to the descriptor).
    {
        let _env = EnvVarGuard::set("ONNX_GENAI_CUDA_KV_LAYOUT", "nonsense");
        assert_eq!(
            resolve_cuda_kv_layout(Some(&KvCacheLayout::seq_major_bsnh())),
            KvCommitLayout::SeqMajor
        );
    }
}

/// Fixed recurrent state is sized from the graph, per sequence.
///
/// It is a per-sequence cost that scales exactly the way KV does, and it was
/// invisible to the thing deciding how many sequences fit -- so the governor
/// could admit a batch that does not fit, and the failure landed as an
/// allocation error mid-generation rather than a refusal at admission.
///
/// The fixture's layer 0 carries `conv_state [batch, 4, 3]` and
/// `recurrent_state [batch, 2, 4, 4]`: 12 + 32 = 44 f32 elements, 176 bytes,
/// with the batch axis counted as one because the figure is per sequence and
/// the scheduler multiplies.
#[test]
fn recurrent_state_is_sized_per_sequence_from_the_graph() {
    let session = tiny_hybrid_decoder();
    // The decoder declares layer 0's state pair; layer 1 is dense KV.
    let declared = std::collections::HashMap::from([
        (
            "present.0.conv_state".to_string(),
            "past_key_values.0.conv_state".to_string(),
        ),
        (
            "present.0.recurrent_state".to_string(),
            "past_key_values.0.recurrent_state".to_string(),
        ),
    ]);
    let bytes =
        crate::native_decode::tensor::recurrent_state_bytes_per_sequence(&session, &declared)
            .expect("the fixture pins every non-batch axis");
    assert_eq!(bytes, 176, "12 + 32 f32 elements is 176 bytes");
}

/// A decoder with no recurrent layers asks for nothing.
///
/// Most decoders are this, and it must not read as a failure or as a
/// reservation of zero that implies something was measured.
#[test]
fn a_decoder_without_recurrent_layers_needs_no_recurrent_state() {
    let session = tiny_decoder(false);
    let declared = std::collections::HashMap::new();
    let bytes =
        crate::native_decode::tensor::recurrent_state_bytes_per_sequence(&session, &declared)
            .expect("a dense decoder is sizeable");
    assert_eq!(bytes, 0);
}

#[test]
fn a_decoder_without_compressed_state_records_zero_state_path_work() -> anyhow::Result<()> {
    let mut session =
        NativeDecodeSession::from_session_with_io(tiny_decoder(false), &tiny_decoder_io())?;
    session.decode(&[1, 2, 3], 0)?;
    for token in [4, 5, 6] {
        let past = session.current_len();
        session.decode(&[token], past)?;
    }
    session.rewind(4)?;
    session.reset()?;
    assert_eq!(
        session.compressed_state_path_stats(),
        CompressedStatePathStats::default(),
        "absent-state prefill, warmed decode, rewind, and reset must perform no state lookup, \
         validation, allocation, copy, synchronization, or telemetry update"
    );
    Ok(())
}

fn low_rank_carry_plan(carry_shape: &[usize], aliasing: StateAliasing) -> csa::CompressedStatePlan {
    let port = |role, input: &str, output: &str| DecoderStatePort {
        contract: Default::default(),
        recurrence: nxrt_metadata::ShapeRecurrence::Invariant,
        maximum_extent: None,
        initializer: None,
        role: Some(role),
        layer: Some(0),
        batch_axis: Some(0),
        input: input.to_string(),
        output: output.to_string(),
    };
    let properties = Some(StateGroupProperties::CompressedAttention {
        ratio: CompressionRatio::new(128).unwrap(),
        record_format: CompressedRecordFormat::F32,
        indexed: false,
        recurrence: CompressionRecurrence::Standard,
    });
    let groups = [
        DecoderStateGroup {
            name: "records".to_string(),
            kind: StateKind::CompressedAttention,
            properties: properties.clone(),
            sequence_axis: Some(2),
            layout: "batch_feature_record".to_string(),
            aliasing,
            update: Some(StateUpdate::Append),
            reuse: Default::default(),
            capabilities: StateGroupCapabilities::default(),
            quantization: None,
            ports: vec![port(
                StatePortRole::CompressedKv,
                "past_record",
                "present_record",
            )],
        },
        DecoderStateGroup {
            name: "carries".to_string(),
            kind: StateKind::CompressedAttention,
            properties,
            sequence_axis: None,
            layout: "batch_carry".to_string(),
            aliasing,
            update: Some(StateUpdate::Replace),
            reuse: Default::default(),
            capabilities: StateGroupCapabilities::default(),
            quantization: None,
            ports: vec![port(
                StatePortRole::CompressionCarry,
                "past_carry",
                "present_carry",
            )],
        },
    ];
    let meta = |name: &str, shape: &[usize]| nxrt_session::IoMeta {
        name: name.to_string(),
        dtype: DataType::Float32,
        shape: static_shape(shape.iter().copied()),
    };
    csa::resolve_compressed_state(
        &[
            meta("past_record", &[1, 1, 0]),
            meta("past_carry", carry_shape),
        ],
        &[
            meta("present_record", &[1, 1, 0]),
            meta("present_carry", carry_shape),
        ],
        &groups,
    )
    .expect("low-rank carry plan")
}

#[test]
fn low_rank_carries_never_enter_token_prefix_slicing() -> anyhow::Result<()> {
    for aliasing in [StateAliasing::Forbidden, StateAliasing::Permitted] {
        for carry_shape in [vec![1], vec![1, 0], vec![1, 4], vec![1, 2, 1, 2]] {
            let plan = low_rank_carry_plan(&carry_shape, aliasing);
            let skip_names = plan.state_past_names().cloned().collect::<HashSet<_>>();
            assert!(skip_names.contains("past_carry"));

            let carry_values = (0..carry_shape.iter().product::<usize>())
                .map(|index| 100.0 + index as f32)
                .collect::<Vec<_>>();
            let carry = Tensor::from_f32(&carry_shape, &carry_values)?;
            let carry_bytes = carry.as_bytes().to_vec();
            let carry_layout = carry.layout.clone();
            let mut past = HashMap::from([
                (
                    "dense_kv".to_string(),
                    Tensor::from_f32(&[1, 1, 4, 1], &[10.0, 20.0, 30.0, 40.0])?,
                ),
                ("past_carry".to_string(), carry),
            ]);

            for target in [1usize, 2, 3] {
                let staged = backend::stage_host_prefix_rewind(
                    &past,
                    &skip_names,
                    target,
                    &nxrt_session::HostTensorAllocator::standalone(),
                )?;
                assert_eq!(staged.len(), 1, "rank {carry_shape:?}, target {target}");
                assert_eq!(staged[0].0, "dense_kv");
                assert_eq!(staged[0].1.shape, vec![1, 1, target, 1]);
                assert_eq!(
                    staged[0].1.to_vec_f32(),
                    [10.0, 20.0, 30.0][..target],
                    "dense sequence prefix at target {target}"
                );
                let untouched = &past["past_carry"];
                assert_eq!(untouched.shape, carry_shape);
                assert_eq!(untouched.layout, carry_layout);
                assert_eq!(untouched.as_bytes(), carry_bytes);
            }

            let snapshot = past["past_carry"].try_clone()?;
            past.insert(
                "past_carry".to_string(),
                Tensor::from_f32(&carry_shape, &vec![999.0; carry_values.len()])?,
            );
            let staged = backend::stage_host_prefix_rewind(
                &past,
                &skip_names,
                2,
                &nxrt_session::HostTensorAllocator::standalone(),
            )?;
            for (name, tensor) in staged {
                past.insert(name, tensor);
            }
            past.insert("past_carry".to_string(), snapshot);
            assert_eq!(past["past_carry"].shape, carry_shape);
            assert_eq!(past["past_carry"].layout, carry_layout);
            assert_eq!(
                past["past_carry"].as_bytes(),
                carry_bytes,
                "rollback/retry must restore the complete carry, never a prefix"
            );
        }
    }
    Ok(())
}

/// KV is sized at full context, per sequence, from the declared pairs.
///
/// The native path's page table carries no storage, so nothing else leases
/// this: without it the ledger was missing the largest per-sequence cost the
/// decoder has, and every tier total read low by that amount.
///
/// The fixture's layer 1 carries `key` and `value`, each `[batch, 1, past, 1]`
/// f32. At 128 tokens that is 128 elements each, 512 bytes each, 1024 together,
/// with the batch axis counted as one because the figure is per sequence.
#[test]
fn kv_is_sized_at_full_context_per_sequence() {
    let session = tiny_hybrid_decoder();
    let declared = std::collections::HashMap::from([
        (
            "present.1.key".to_string(),
            "past_key_values.1.key".to_string(),
        ),
        (
            "present.1.value".to_string(),
            "past_key_values.1.value".to_string(),
        ),
    ]);
    let bytes = crate::native_decode::tensor::kv_cache_bytes_per_sequence(
        &session,
        &declared,
        &super::csa::CompressedStatePlan::default(),
        128,
    )
    .expect("the fixture pins every axis but the growable one");
    assert_eq!(bytes, 1024, "2 tensors x 128 f32 elements is 1024 bytes");
}

/// Recurrent state is not charged again as KV.
///
/// Both are loop-carried and both appear in `present_to_past`, so a helper that
/// merely walked the declared pairs would charge the recurrent tensors twice --
/// once at their real fixed size and once multiplied by the context length,
/// which for a long context is wrong by orders of magnitude and in the
/// direction that refuses models that fit.
#[test]
fn recurrent_state_is_not_charged_as_kv() {
    let session = tiny_hybrid_decoder();
    // Everything the hybrid decoder declares: layer 0's state pair *and*
    // layer 1's KV.
    let all = std::collections::HashMap::from([
        (
            "present.0.conv_state".to_string(),
            "past_key_values.0.conv_state".to_string(),
        ),
        (
            "present.0.recurrent_state".to_string(),
            "past_key_values.0.recurrent_state".to_string(),
        ),
        (
            "present.1.key".to_string(),
            "past_key_values.1.key".to_string(),
        ),
        (
            "present.1.value".to_string(),
            "past_key_values.1.value".to_string(),
        ),
    ]);
    let bytes = crate::native_decode::tensor::kv_cache_bytes_per_sequence(
        &session,
        &all,
        &super::csa::CompressedStatePlan::default(),
        128,
    )
    .expect("the fixture is sizeable");
    assert_eq!(
        bytes, 1024,
        "only layer 1's KV counts; layer 0's state is charged at its own fixed size"
    );
}

/// A decoder that declares no loop-carried tensors asks for no KV.
///
/// Zero here is a fact about the graph, not a failure and not an unmeasured
/// value standing in for one.
#[test]
fn a_decoder_declaring_no_pairs_needs_no_kv_reservation() {
    let session = tiny_hybrid_decoder();
    let none = std::collections::HashMap::new();
    let bytes = crate::native_decode::tensor::kv_cache_bytes_per_sequence(
        &session,
        &none,
        &super::csa::CompressedStatePlan::default(),
        4096,
    )
    .expect("an empty declaration is sizeable");
    assert_eq!(bytes, 0);
}

/// An input that merely looks like recurrent state is not charged as it.
///
/// `is_recurrent_state_shape` only asks whether the penultimate axis is static,
/// which is also true of a fixed-length KV input and of any unrelated
/// fixed-shape input. Discovering state by that test alone would charge memory
/// the decoder never keeps -- and this reservation refuses a load when it does
/// not fit, so an over-count rejects models that work.
///
/// The declared pairs are the authority; the shape test only classifies what
/// they name.
#[test]
fn an_undeclared_input_of_the_same_shape_is_not_charged() {
    let session = tiny_hybrid_decoder();
    let declared_none = std::collections::HashMap::new();
    assert_eq!(
        crate::native_decode::tensor::recurrent_state_bytes_per_sequence(&session, &declared_none)
            .expect("sizeable"),
        0,
        "nothing is declared, so nothing is state, whatever the shapes look like"
    );

    // Declaring only the conv pair charges only the conv pair: 4 * 3 f32 = 48.
    let conv_only = std::collections::HashMap::from([(
        "present.0.conv_state".to_string(),
        "past_key_values.0.conv_state".to_string(),
    )]);
    assert_eq!(
        crate::native_decode::tensor::recurrent_state_bytes_per_sequence(&session, &conv_only)
            .expect("sizeable"),
        48,
        "the recurrent_state input is present in the graph but was not declared"
    );
}

/// Fill each `(batch, head)` block of a `[1, H, capacity, Dh]` cache with a
/// value that identifies the block and row it came from, so a relocation that
/// uses the wrong stride produces recognisably wrong numbers rather than
/// plausible ones.
fn kv_probe_value(block: usize, row: usize, lane: usize) -> f32 {
    (block * 1_000_000 + row * 1_000 + lane) as f32
}

/// Growing the CPU KV cache must relocate every head, not just memcpy.
///
/// Capacity is axis 2 of `[B, H, capacity, Dh]`, so head `i` starts at
/// `i * capacity * Dh`. Enlarging the capacity moves every head but the first;
/// a flat copy would leave heads 1.. reading the previous head's tail. This
/// test writes a distinct value per (head, row, lane), grows, and checks every
/// live element lands at its new address.
#[test]
fn growing_the_cpu_kv_cache_relocates_every_head() {
    let session = tiny_decoder(false);
    let (heads, head_dim) = (3usize, 4usize);
    let (capacity, live) = (8usize, 5usize);
    let pairs = vec![(
        "present.0.key".to_string(),
        "past_key_values.0.key".to_string(),
    )];
    let mut binding = session
        .allocate_device_binding(
            pairs[0].1.clone(),
            Some(pairs[0].0.clone()),
            DataType::Float32,
            vec![1, heads, capacity, head_dim],
            vec![1, heads, live, head_dim],
        )
        .expect("allocate KV binding");

    let mut seeded = vec![0f32; heads * capacity * head_dim];
    for block in 0..heads {
        for row in 0..live {
            for lane in 0..head_dim {
                seeded[block * capacity * head_dim + row * head_dim + lane] =
                    kv_probe_value(block, row, lane);
            }
        }
    }
    let seeded_bytes: Vec<u8> = seeded.iter().flat_map(|v| v.to_le_bytes()).collect();
    binding.write_bytes(0, &seeded_bytes).expect("seed cache");

    let mut state = DecodeCpuKvState::from_parts_for_test(vec![binding], pairs, capacity, live);
    state
        .grow_to(&session, capacity + 1, live)
        .expect("grow the cache");

    // Doubling, so one grow covers well past the requested length.
    assert_eq!(
        state.max_len,
        capacity * 2,
        "growth must amortise, not creep"
    );
    let grown_capacity = state.max_len;
    let grown = state.binding_for_test(0);
    assert_eq!(
        grown.physical_shape(),
        [1, heads, grown_capacity, head_dim],
        "physical shape must report the new capacity"
    );
    assert_eq!(
        grown.logical_shape(),
        [1, heads, live, head_dim],
        "the live prefix length must survive the grow"
    );

    let raw = grown.read_bytes().expect("read grown cache");
    let values: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(values.len(), heads * grown_capacity * head_dim);
    for block in 0..heads {
        for row in 0..live {
            for lane in 0..head_dim {
                let got = values[block * grown_capacity * head_dim + row * head_dim + lane];
                assert_eq!(
                    got,
                    kv_probe_value(block, row, lane),
                    "head {block} row {row} lane {lane} did not survive the grow"
                );
            }
        }
    }
}

/// A grow that is already covered must not reallocate or disturb the cache.
#[test]
fn growing_within_the_existing_capacity_is_a_no_op() {
    let session = tiny_decoder(false);
    let pairs = vec![(
        "present.0.key".to_string(),
        "past_key_values.0.key".to_string(),
    )];
    let binding = session
        .allocate_device_binding(
            pairs[0].1.clone(),
            Some(pairs[0].0.clone()),
            DataType::Float32,
            vec![1, 2, 16, 4],
            vec![1, 2, 3, 4],
        )
        .expect("allocate KV binding");
    let mut state = DecodeCpuKvState::from_parts_for_test(vec![binding], pairs, 16, 3);
    let before = state.binding_for_test(0).device_ptr();
    state.grow_to(&session, 16, 3).expect("no-op grow");
    assert_eq!(state.max_len, 16);
    assert_eq!(
        state.binding_for_test(0).device_ptr(),
        before,
        "a grow within capacity must not reallocate"
    );
}

/// Allocate a `[1, heads, capacity, head_dim]` f32 KV binding whose first
/// `live` rows carry a distinct value per `(head, row, lane)`.
fn seeded_kv_binding(
    session: &InferenceSession,
    pair: &(String, String),
    heads: usize,
    capacity: usize,
    head_dim: usize,
    live: usize,
    salt: usize,
) -> DeviceIoBinding {
    let mut binding = session
        .allocate_device_binding(
            pair.1.clone(),
            Some(pair.0.clone()),
            DataType::Float32,
            vec![1, heads, capacity, head_dim],
            vec![1, heads, live, head_dim],
        )
        .expect("allocate KV binding");
    let mut seeded = vec![0f32; heads * capacity * head_dim];
    for block in 0..heads {
        for row in 0..live {
            for lane in 0..head_dim {
                seeded[block * capacity * head_dim + row * head_dim + lane] =
                    kv_probe_value(block, row, lane) + salt as f32 * 0.5;
            }
        }
    }
    let bytes: Vec<u8> = seeded.iter().flat_map(|v| v.to_le_bytes()).collect();
    binding.write_bytes(0, &bytes).expect("seed cache");
    binding
}

/// Read a binding back as f32 and assert its first `live` rows per head match
/// the seeded pattern at the binding's *current* capacity.
fn assert_kv_prefix_intact(
    binding: &mut DeviceIoBinding,
    heads: usize,
    head_dim: usize,
    live: usize,
    salt: usize,
    context: &str,
) {
    let capacity = binding.physical_shape()[2];
    let raw = binding.read_bytes().expect("read cache");
    let values: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for block in 0..heads {
        for row in 0..live {
            for lane in 0..head_dim {
                assert_eq!(
                    values[block * capacity * head_dim + row * head_dim + lane],
                    kv_probe_value(block, row, lane) + salt as f32 * 0.5,
                    "{context}: head {block} row {row} lane {lane}"
                );
            }
        }
    }
}

#[test]
fn cpu_kv_snapshot_restores_live_rows_after_overwrite_and_growth() -> anyhow::Result<()> {
    let session = tiny_decoder(false);
    let (heads, head_dim, capacity, live) = (3usize, 4usize, 8usize, 5usize);
    let pairs = vec![
        (
            "present.0.key".to_string(),
            "past_key_values.0.key".to_string(),
        ),
        (
            "present.0.value".to_string(),
            "past_key_values.0.value".to_string(),
        ),
    ];
    let bindings = pairs
        .iter()
        .enumerate()
        .map(|(salt, pair)| {
            seeded_kv_binding(&session, pair, heads, capacity, head_dim, live, salt)
        })
        .collect();
    let mut state = DecodeCpuKvState::from_parts_for_test(bindings, pairs, capacity, live);
    let bytes = u64::try_from(2 * heads * live * head_dim * std::mem::size_of::<f32>())?;
    assert_eq!(
        state.snapshot_bytes()?,
        bytes,
        "snapshot only owns live rows, not capacity"
    );
    let snapshot = state.snapshot(
        &session.host_tensor_allocator()?,
        super::NativeSnapshotPurpose::Independent,
    )?;
    for index in 0..2 {
        state.binding_for_test(index).write_bytes(
            0,
            &vec![0xa5; heads * capacity * head_dim * std::mem::size_of::<f32>()],
        )?;
    }
    state.set_logical_len(0)?;
    state.grow_to(&session, capacity + 1, 0)?;
    state.restore_snapshot(&snapshot)?;
    for index in 0..2 {
        assert_kv_prefix_intact(
            state.binding_for_test(index),
            heads,
            head_dim,
            live,
            index,
            "snapshot restore after growth",
        );
        assert_eq!(
            state.binding_for_test(index).logical_shape(),
            [1, heads, live, head_dim]
        );
    }
    assert_eq!(state.snapshot_bytes()?, bytes);
    Ok(())
}

#[test]
fn cpu_kv_snapshot_preflights_every_binding_before_writing() -> anyhow::Result<()> {
    let session = tiny_decoder(false);
    let (heads, capacity, head_dim, live) = (2usize, 4usize, 3usize, 2usize);
    let pairs = vec![
        (
            "present.0.key".to_string(),
            "past_key_values.0.key".to_string(),
        ),
        (
            "present.0.value".to_string(),
            "past_key_values.0.value".to_string(),
        ),
    ];
    let source = pairs
        .iter()
        .enumerate()
        .map(|(salt, pair)| {
            seeded_kv_binding(&session, pair, heads, capacity, head_dim, live, salt)
        })
        .collect();
    let snapshot = DecodeCpuKvState::from_parts_for_test(source, pairs.clone(), capacity, live)
        .snapshot(
            &session.host_tensor_allocator()?,
            super::NativeSnapshotPurpose::Independent,
        )?;
    let mut different = pairs;
    different[1] = ("present.other".to_string(), "past.other".to_string());
    let bindings = different
        .iter()
        .enumerate()
        .map(|(salt, pair)| {
            seeded_kv_binding(&session, pair, heads, capacity, head_dim, live, salt + 10)
        })
        .collect();
    let mut destination =
        DecodeCpuKvState::from_parts_for_test(bindings, different, capacity, live);
    let before = destination.binding_for_test(0).read_bytes()?;
    let error = destination
        .restore_snapshot(&snapshot)
        .expect_err("a later mismatched binding must reject the whole restore");
    assert!(error.to_string().contains("mismatched ports"), "{error:#}");
    assert_eq!(
        destination.binding_for_test(0).read_bytes()?,
        before,
        "the valid first binding must not be overwritten before later validation"
    );
    Ok(())
}

/// The production trigger is a *full* cache: token 4097 arrives with
/// `past_len == max_len`, so the copy spans every row of every block with no
/// slack. The original test left slack (live 5 of 8) and would not have caught
/// an off-by-one at the block boundary.
#[test]
fn growing_a_completely_full_cpu_kv_cache_preserves_every_row() {
    let session = tiny_decoder(false);
    let (heads, head_dim, capacity) = (3usize, 4usize, 8usize);
    let pairs = vec![(
        "present.0.key".to_string(),
        "past_key_values.0.key".to_string(),
    )];
    let binding = seeded_kv_binding(&session, &pairs[0], heads, capacity, head_dim, capacity, 0);
    let mut state = DecodeCpuKvState::from_parts_for_test(vec![binding], pairs, capacity, capacity);
    state
        .grow_to(&session, capacity + 1, capacity)
        .expect("grow a full cache");
    assert_eq!(state.max_len, capacity * 2);
    assert_kv_prefix_intact(
        state.binding_for_test(0),
        heads,
        head_dim,
        capacity,
        0,
        "full-cache grow",
    );
}

/// Every KV pair must grow, and each must keep its own contents. A single
/// binding cannot catch a `pairs[index]`/`bindings[index]` misalignment or a
/// loop that stops after the first pair; a real decoder binds two per layer.
#[test]
fn growing_the_cpu_kv_cache_grows_every_pair_independently() {
    let session = tiny_decoder(false);
    let (heads, head_dim, capacity, live) = (2usize, 4usize, 8usize, 5usize);
    let pairs = vec![
        (
            "present.0.key".to_string(),
            "past_key_values.0.key".to_string(),
        ),
        (
            "present.0.value".to_string(),
            "past_key_values.0.value".to_string(),
        ),
    ];
    let bindings: Vec<DeviceIoBinding> = pairs
        .iter()
        .enumerate()
        .map(|(salt, pair)| {
            seeded_kv_binding(&session, pair, heads, capacity, head_dim, live, salt + 1)
        })
        .collect();
    let mut state = DecodeCpuKvState::from_parts_for_test(bindings, pairs, capacity, live);
    state.grow_to(&session, capacity + 1, live).expect("grow");
    for index in 0..2 {
        let binding = state.binding_for_test(index);
        assert_eq!(
            binding.physical_shape()[2],
            capacity * 2,
            "pair {index} must have grown"
        );
        assert_kv_prefix_intact(binding, heads, head_dim, live, index + 1, "multi-pair grow");
    }
}

#[test]
fn growing_the_cpu_kv_cache_preserves_each_pairs_dtype_and_rows() -> anyhow::Result<()> {
    let session = tiny_decoder(false);
    let (capacity, live, heads, head_dim) = (4, 3, 2, 5);
    let pairs = vec![
        (
            "present.0.key".to_owned(),
            "past_key_values.0.key".to_owned(),
        ),
        (
            "present.0.value".to_owned(),
            "past_key_values.0.value".to_owned(),
        ),
    ];
    let dtypes = [DataType::Float32, DataType::Float16];
    let mut bindings = Vec::new();
    for ((present, past), dtype) in pairs.iter().zip(dtypes) {
        let mut binding = session.allocate_device_binding(
            past.clone(),
            Some(present.clone()),
            dtype,
            vec![1, heads, capacity, head_dim],
            vec![1, heads, live, head_dim],
        )?;
        let row_bytes = head_dim * dtype.byte_size();
        for head in 0..heads {
            let values = vec![head as u8 + 1; live * row_bytes];
            binding.write_bytes(head * capacity * row_bytes, &values)?;
        }
        bindings.push(binding);
    }

    let mut state = DecodeCpuKvState::from_parts_for_test(bindings, pairs, capacity, live);
    state.grow_to(&session, capacity + 1, live)?;
    for (index, dtype) in dtypes.into_iter().enumerate() {
        let binding = state.binding_for_test(index);
        assert_eq!(binding.dtype, dtype);
        assert_eq!(binding.logical_shape(), [1, heads, live, head_dim]);
        assert_eq!(binding.physical_shape(), [1, heads, capacity * 2, head_dim]);
        let row_bytes = head_dim * dtype.byte_size();
        for head in 0..heads {
            let mut values = vec![0; live * row_bytes];
            binding.read_bytes_range_into(head * capacity * 2 * row_bytes, &mut values)?;
            assert_eq!(values, vec![head as u8 + 1; live * row_bytes]);
        }
    }
    Ok(())
}

/// A second grow must read from the capacity the first one established, not
/// from the original. Reusing a stale stride would corrupt every head but the
/// first on the second grow only — invisible to a single-grow test.
#[test]
fn growing_the_cpu_kv_cache_twice_reads_the_current_stride() {
    let session = tiny_decoder(false);
    let (heads, head_dim, capacity, live) = (3usize, 4usize, 8usize, 5usize);
    let pairs = vec![(
        "present.0.key".to_string(),
        "past_key_values.0.key".to_string(),
    )];
    let binding = seeded_kv_binding(&session, &pairs[0], heads, capacity, head_dim, live, 0);
    let mut state = DecodeCpuKvState::from_parts_for_test(vec![binding], pairs, capacity, live);
    state.grow_to(&session, capacity + 1, live).expect("grow 1");
    assert_eq!(state.max_len, 16);
    state.grow_to(&session, 17, live).expect("grow 2");
    assert_eq!(state.max_len, 32);
    assert_kv_prefix_intact(
        state.binding_for_test(0),
        heads,
        head_dim,
        live,
        0,
        "second grow",
    );
}

/// Growing an empty cache carries nothing. This is the post-reset path:
/// `rewind(0)` zeroes the logical length, and an oversized prefill then grows
/// with no history to preserve.
#[test]
fn growing_an_empty_cpu_kv_cache_carries_nothing() {
    let session = tiny_decoder(false);
    let (heads, head_dim, capacity) = (3usize, 4usize, 8usize);
    let pairs = vec![(
        "present.0.key".to_string(),
        "past_key_values.0.key".to_string(),
    )];
    let binding = seeded_kv_binding(&session, &pairs[0], heads, capacity, head_dim, 0, 0);
    let mut state = DecodeCpuKvState::from_parts_for_test(vec![binding], pairs, capacity, 0);
    state.grow_to(&session, 100, 0).expect("grow from empty");
    // 100 exceeds a doubling, so the request wins over the growth factor.
    assert_eq!(state.max_len, 100);
    let binding = state.binding_for_test(0);
    assert_eq!(binding.physical_shape(), [1, heads, 100, head_dim]);
    assert_eq!(binding.logical_shape(), [1, heads, 0, head_dim]);
}

/// Hardware-only tests never pass by skipping a missing runtime/device.
#[cfg(feature = "native-cuda")]
#[test]
#[ignore = "requires a real native CUDA device; run explicitly on the CUDA host"]
fn cuda_prefill_only_marks_compatibility_metrics_unavailable() -> anyhow::Result<()> {
    use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
    let metrics = std::sync::Arc::new(ExecutionMetrics::default());
    let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
    let owner = metrics.queued();
    owner.start()?;
    let mut decoder = capture_safe_cuda_decoder(false, 16)?;
    decoder.prefill_prefix(&[3, 5])?;
    assert!(decoder.current_len() > 0);
    assert!(
        metrics.snapshot().incomplete_observations > 0,
        "prefill bypasses NativeLoopAdapter and must still disclose CUDA coverage"
    );
    Ok(())
}
#[cfg(feature = "native-cuda")]
#[test]
#[ignore = "requires a real native CUDA device; run explicitly on the CUDA host"]
fn cuda_verification_only_marks_compatibility_metrics_unavailable() -> anyhow::Result<()> {
    // Prepare the physical prefix outside any observer so this assertion proves
    // the verify-only path itself, rather than inheriting a prefill diagnostic.
    let mut decoder = capture_safe_cuda_decoder(false, 16)?;
    decoder.prefill_prefix(&[3, 5])?;
    use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
    let metrics = std::sync::Arc::new(ExecutionMetrics::default());
    let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
    let owner = metrics.queued();
    owner.start()?;
    let rows = decoder.decode_verify(&[7, 9], 2)?;
    assert!(!rows.is_empty());
    assert!(
        metrics.snapshot().incomplete_observations > 0,
        "verification bypasses NativeLoopAdapter and must still disclose CUDA coverage"
    );
    Ok(())
}

fn request_static_decoder() -> NativeDecodeSession {
    request_static_decoder_from(tiny_decoder(false), &tiny_decoder_io(), false)
}

fn request_static_decoder_from(
    session: InferenceSession,
    io: &DecoderAbi,
    expose_features: bool,
) -> NativeDecodeSession {
    let mut graph = session.graph().clone();
    let logits = graph
        .outputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("logits"))
        .unwrap();
    let producer = graph.value(logits).producer().unwrap();
    let original = graph.create_value(DataType::Float32, graph.value(logits).shape().to_vec());
    let out_idx = graph
        .node(producer)
        .outputs()
        .iter()
        .position(|output| *output == Some(logits))
        .unwrap();
    graph.replace_output(producer, out_idx, Some(original));
    let conditioning =
        graph.create_named_value("explicit.conditioning", DataType::Float32, static_shape([]));
    graph.add_input(conditioning);
    // Conditioning changes the actual KV payload, and continuation logits
    // observe that history. This detects stale conditioning via numeric output,
    // not only via the adapter's cursor metadata.
    let kv_outputs = io.kv_outputs.as_ref().unwrap();
    let present_key = graph
        .outputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some(kv_outputs[0].as_str()))
        .unwrap();
    let concat = graph.value(present_key).producer().unwrap();
    let current = graph.node(concat).inputs()[1].unwrap();
    let conditioned_current =
        graph.create_value(DataType::Float32, graph.value(current).shape().to_vec());
    insert_op(
        &mut graph,
        "Add",
        vec![current, conditioning],
        conditioned_current,
        &[],
    );
    for output in graph.outputs().to_vec() {
        if graph
            .value(output)
            .name
            .as_deref()
            .is_some_and(|name| kv_outputs.iter().any(|output| output == name))
        {
            let producer = graph.value(output).producer().unwrap();
            let mut node = graph.node(producer).clone();
            assert_eq!(node.op_type, "Concat");
            node.set_input(1, Some(conditioned_current));
            graph.replace_node(producer, node);
        }
    }
    let past_key = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| {
            graph.value(id).name.as_deref() == Some(io.kv_inputs.as_ref().unwrap()[0].as_str())
        })
        .unwrap();
    let history_sum = graph.create_value(DataType::Float32, static_shape([]));
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![past_key],
        history_sum,
        &[("keepdims", Attribute::Int(0))],
    );
    let conditioned_logits =
        graph.create_value(DataType::Float32, graph.value(logits).shape().to_vec());
    insert_op(
        &mut graph,
        "Add",
        vec![original, conditioning],
        conditioned_logits,
        &[],
    );
    insert_op(
        &mut graph,
        "Add",
        vec![conditioned_logits, history_sum],
        logits,
        &[],
    );
    if expose_features {
        let features = graph.create_named_value(
            "checkpoint_features",
            DataType::Float32,
            graph.value(logits).shape().to_vec(),
        );
        insert_op(&mut graph, "Identity", vec![logits], features, &[]);
        graph.add_output(features);
    }
    let mut native =
        NativeDecodeSession::from_session_with_io(InferenceSession::from_graph(graph).unwrap(), io)
            .unwrap();
    if expose_features {
        native.conditioning_outputs = Arc::from(["checkpoint_features".to_string()]);
    }
    // One live map, two retained boundaries, and their staged restore/forward
    // copies coexist in these request-conditioning fixtures.
    let state_scope = native.fixture_state_scope(6).unwrap();
    native.bind_semantic_payload_scope(state_scope).unwrap();
    native
}
fn static_scalar(value: f32) -> NativeRequestInputValues {
    NativeRequestInputValues::new(vec![(
        "explicit.conditioning".into(),
        Tensor::from_f32(&[], &[value]).unwrap(),
    )])
}

#[test]
fn host_append_rollback_restores_prepared_past_on_original_owner() -> anyhow::Result<()> {
    let mut decoder = request_static_decoder();
    let bindings = decoder.bind_request_inputs(&static_scalar(10.0))?;
    let mut decoder = decoder.enter_request_bindings(bindings)?;
    decoder.decode(&[2], 0)?;
    let checkpoint = decoder.capture_host_past_checkpoint().unwrap();
    let expected = decoder.snapshot_past()?.host_contents();
    decoder.decode(&[3], 1)?;
    let current = decoder.snapshot_past()?.host_contents();
    let foreign = request_static_decoder();
    let error = decoder
        .restore_host_past_checkpoint(foreign.capture_host_past_checkpoint().unwrap())
        .unwrap_err();
    assert!(error.to_string().contains("another executor"));
    assert_eq!(decoder.current_len(), 2);
    assert_eq!(decoder.snapshot_past()?.host_contents(), current);
    decoder.restore_host_past_checkpoint(checkpoint)?;
    assert_eq!(decoder.current_len(), 1);
    assert_eq!(decoder.snapshot_past()?.host_contents(), expected);
    Ok(())
}

#[test]
fn conditioning_rollback_prepares_on_original_owner_before_publication() -> anyhow::Result<()> {
    let mut io = tiny_decoder_io();
    io.encoder_hidden_states_input = Some("explicit.conditioning".into());
    let mut native = request_static_decoder_from(tiny_decoder(false), &io, true);
    let bindings = native.bind_request_inputs(&static_scalar(10.0))?;
    let mut decoder = native.enter_request_bindings(bindings)?;
    decoder.decode(&[2], 0)?;
    let checkpoint = decoder.capture_conditioning_checkpoint();
    let expected = decoder
        .conditioning_output("checkpoint_features")
        .unwrap()
        .to_vec();
    decoder.decode(&[3], 1)?;
    let current = decoder
        .conditioning_output("checkpoint_features")
        .unwrap()
        .to_vec();
    assert_ne!(expected, current);
    let foreign = request_static_decoder_from(tiny_decoder(false), &io, true);
    let error = decoder
        .restore_conditioning_checkpoint(&foreign.capture_conditioning_checkpoint())
        .unwrap_err();
    assert!(error.to_string().contains("another decoder/provider"));
    assert_eq!(
        decoder.conditioning_output("checkpoint_features"),
        Some(current.as_slice())
    );
    decoder.restore_conditioning_checkpoint(&checkpoint)?;
    assert_eq!(
        decoder.conditioning_output("checkpoint_features"),
        Some(expected.as_slice())
    );
    assert_eq!(decoder.current_len(), 2);
    Ok(())
}

#[test]
fn cpu_hybrid_exact_checkpoint_restores_conditioning_outputs_with_identity() -> anyhow::Result<()> {
    use super::sequence_state::{MaterializedPosition, SequenceState};

    let mut io = tiny_decoder_io();
    io.encoder_hidden_states_input = Some("explicit.conditioning".into());
    io.kv_inputs = Some(vec![
        "past_key_values.1.key".into(),
        "past_key_values.1.value".into(),
    ]);
    io.kv_outputs = Some(vec!["present.1.key".into(), "present.1.value".into()]);
    io.state_pairs = Some(
        ["conv_state", "recurrent_state"]
            .map(|state| nxrt_metadata::LoopStatePair {
                input: format!("past_key_values.0.{state}"),
                output: format!("present.0.{state}"),
            })
            .to_vec(),
    );
    let mut native = request_static_decoder_from(state_coupled_hybrid_decoder(), &io, true);
    let original = native.bind_request_inputs(&static_scalar(10.0))?;
    let other = native.bind_request_inputs(&static_scalar(20.0))?;
    let mut decoder = native.enter_request_bindings(original)?;
    decoder.decode(&[2, 3], 0)?;
    let features = decoder
        .last_conditioning
        .clone()
        .context("missing checkpoint features")?;
    let history = crate::generation_payload::TokenIds::copy_from(
        crate::ProcessorAllocationScope::standalone(64),
        &[2, 3],
        crate::ProcessorAllocationRole::History,
    )?;
    let checkpoint = SequenceState::capture(&mut decoder, history)?;
    assert!(
        checkpoint
            .restore_for_continuation(&mut decoder, MaterializedPosition(2), &[2, 3])
            .unwrap_err()
            .to_string()
            .contains("no forward inputs")
    );
    decoder.decode(&[6], 2)?;
    assert_ne!(decoder.last_conditioning.as_ref(), Some(&features));
    checkpoint.restore_for_continuation(&mut decoder, MaterializedPosition(2), &[2, 3, 4])?;
    assert_eq!(decoder.last_conditioning.as_ref(), Some(&features));
    drop(decoder);
    {
        let error = checkpoint
            .restore_for_continuation(&mut native, MaterializedPosition(2), &[2, 3, 4])
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("frozen encoder/cross source input")
        );
    }
    let mut decoder = native.enter_request_bindings(other)?;
    decoder.decode(&[7], 0)?;
    let live_features = decoder.last_conditioning.clone();
    let error = checkpoint
        .restore_for_continuation(&mut decoder, MaterializedPosition(2), &[2, 3, 4])
        .unwrap_err();
    assert!(error.to_string().contains("conditioning differs"));
    assert_eq!(decoder.current_len(), 1);
    assert_eq!(decoder.last_conditioning, live_features);
    Ok(())
}

#[test]
fn request_static_scope_reuses_immutable_backing_and_invalidates_conditioned_kv() {
    let mut native = request_static_decoder();
    let first = native.bind_request_inputs(&static_scalar(10.0)).unwrap();
    let same = native.bind_request_inputs(&static_scalar(10.0)).unwrap();
    let different = native.bind_request_inputs(&static_scalar(20.0)).unwrap();
    assert_eq!(first.identity(), same.identity());
    assert_ne!(first.identity(), different.identity());
    let mut scope = native.enter_request_bindings(first).unwrap();
    let address = scope.request_bindings.as_ref().unwrap().inputs[0]
        .1
        .as_bytes()
        .as_ptr();
    assert_eq!(scope.decode(&[2, 3], 0).unwrap().last().unwrap(), &[13.0]);
    assert_eq!(scope.decode(&[4], 2).unwrap().last().unwrap(), &[39.0]);
    assert_eq!(
        address,
        scope.request_bindings.as_ref().unwrap().inputs[0]
            .1
            .as_bytes()
            .as_ptr()
    );
    let snapshot = scope.snapshot_past().unwrap();
    let retained = scope.finish();
    assert!(
        native
            .decode(&[5], 3)
            .unwrap_err()
            .to_string()
            .contains("scope has ended")
    );
    let mut scope = native.enter_request_bindings(retained).unwrap();
    assert_eq!(scope.current_len(), 3);
    assert_eq!(scope.decode(&[5], 3).unwrap().last().unwrap(), &[54.0]);
    drop(scope);
    let mut scope = native.enter_request_bindings(same).unwrap();
    assert_eq!(scope.current_len(), 4);
    scope.restore_past_snapshot(&snapshot).unwrap();
    assert_eq!(scope.current_len(), 3);
    drop(scope);
    let mut scope = native.enter_request_bindings(different).unwrap();
    assert_eq!(scope.current_len(), 0);
    assert!(
        scope
            .restore_past_snapshot(&snapshot)
            .unwrap_err()
            .to_string()
            .contains("conditioning differs")
    );
    assert_eq!(scope.current_len(), 0);
    assert_eq!(scope.decode(&[2, 3], 0).unwrap().last().unwrap(), &[23.0]);
    drop(scope);
    let empty = native
        .bind_request_inputs(&NativeRequestInputValues::new(vec![]))
        .unwrap();
    let scope = native.enter_request_bindings(empty).unwrap();
    assert_eq!(scope.current_len(), 0);
    assert_eq!(scope.conditioning_identity(), None);
}

#[test]
fn request_static_binding_rejects_shadow_shape_dtype_and_foreign_owner_before_execution() {
    let mut native = request_static_decoder();
    let other = request_static_decoder();
    let foreign = other.bind_request_inputs(&static_scalar(1.0)).unwrap();
    assert!(
        native
            .enter_request_bindings(foreign)
            .err()
            .unwrap()
            .to_string()
            .contains("another decoder owner")
    );
    for (values, expected) in [
        (
            vec![("input_ids".into(), Tensor::from_f32(&[], &[1.0]).unwrap())],
            "cannot be overridden",
        ),
        (
            vec![(
                "explicit.conditioning".into(),
                Tensor::from_f32(&[1], &[1.0]).unwrap(),
            )],
            "rank",
        ),
        (
            vec![(
                "explicit.conditioning".into(),
                Tensor::from_i64(&[], &[1]).unwrap(),
            )],
            "dtype",
        ),
        (
            vec![
                (
                    "explicit.conditioning".into(),
                    Tensor::from_f32(&[], &[1.0]).unwrap(),
                ),
                (
                    "explicit.conditioning".into(),
                    Tensor::from_f32(&[], &[2.0]).unwrap(),
                ),
            ],
            "duplicate",
        ),
    ] {
        assert!(
            native
                .bind_request_inputs(&NativeRequestInputValues::new(values))
                .err()
                .unwrap()
                .to_string()
                .contains(expected)
        );
        assert_eq!(native.current_len(), 0);
    }
    let binding = native.bind_request_inputs(&static_scalar(1.0)).unwrap();
    let mut scope = native.enter_request_bindings(binding).unwrap();
    let duplicate = vec![(
        "explicit.conditioning".into(),
        Tensor::from_f32(&[], &[2.0]).unwrap(),
    )];
    assert!(
        scope
            .decode_with_step_inputs(&[2], 0, &duplicate)
            .unwrap_err()
            .to_string()
            .contains("both request-static and routed per-step")
    );
    assert_eq!(scope.current_len(), 0);
    assert_eq!(scope.decode(&[2], 0).unwrap().last().unwrap(), &[3.0]);
}
#[test]
fn request_static_binding_admits_before_copy_and_releases_real_host_owner_on_refusal_and_drop() {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use nxrt_memory_api::{DeviceKey, MemoryRole, Tier};
    use nxrt_memory_governor::{
        HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    let ledger = LeaseLedger::new_for_device(DeviceKey::HOST, 0, 1024 * 1024, 0);
    let governor = Arc::new(LedgerGovernor::new(ledger));
    let manager = ProcessMemoryManager::new().unwrap();
    let memory = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
    let resources = CpuMemoryResources::default()
        .with_buffer_memory(memory.clone())
        .unwrap();
    let provider = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let original = request_static_decoder();
    let graph = original.session.graph().clone();
    drop(original);
    let session = InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(nxrt_loader::WeightStore::new()),
        Path::new("."),
        provider,
        None,
    )
    .unwrap();
    let mut native =
        NativeDecodeSession::from_session_with_io(session, &tiny_decoder_io()).unwrap();
    let before = governor.used(Tier::Host);
    let values = static_scalar(3.0);
    let pressure = governor
        .reserve(
            Tier::Host,
            governor.available(Tier::Host),
            MemoryRole::Activation,
            HolderId::new(987),
        )
        .unwrap();
    let pressured = governor.used(Tier::Host);
    let error = native.bind_request_inputs(&values).err().unwrap();
    assert!(
        format!("{error:#}")
            .contains("admit immutable request-static Native input 'explicit.conditioning'")
    );
    assert_eq!(
        governor.used(Tier::Host),
        pressured,
        "a rejected copy retained no grant/backing"
    );
    assert_eq!(native.current_len(), 0);
    assert_eq!(native.conditioning_identity(), None);
    drop(pressure);
    assert_eq!(governor.used(Tier::Host), before);
    let binding = native.bind_request_inputs(&values).unwrap();
    assert!(
        governor.used(Tier::Host) > before,
        "immutable request copy must retain actual Host funding"
    );
    let scope = native.enter_request_bindings(binding).unwrap();
    drop(scope);
    assert_eq!(
        governor.used(Tier::Host),
        before + 4,
        "successful request backing remains funded while idle"
    );
    assert_eq!(manager.process_used(Tier::Host), before + 4);
    assert_eq!(memory.retained_bytes(), 4);
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), 4);
    assert_eq!(governor.used(Tier::Host), before);
    assert_eq!(manager.process_used(Tier::Host), before);
    let retry = native.bind_request_inputs(&values).unwrap();
    assert!(governor.used(Tier::Host) > before);
    drop(retry);
    assert_eq!(governor.used(Tier::Host), before + 4);
    assert_eq!(manager.process_used(Tier::Host), before + 4);
    assert_eq!(memory.retained_bytes(), 4);
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), 4);
    assert_eq!(governor.used(Tier::Host), before);
    assert_eq!(manager.process_used(Tier::Host), before);
}

#[test]
fn request_static_pipeline_value_owner_is_frozen_once_and_survives_source_drop() {
    let mut native = request_static_decoder();
    let values = NativeRequestInputValues::from_pipeline_values(HashMap::from([(
        "explicit.conditioning".into(),
        nxrt_model_io::Value::from_slice_f32(&[10.0], &[]).unwrap(),
    )]))
    .unwrap();
    let binding = native.bind_request_inputs(&values).unwrap();
    let tensor_binding = native.bind_request_inputs(&static_scalar(10.0)).unwrap();
    assert_eq!(
        binding.identity(),
        tensor_binding.identity(),
        "identity comes from actual frozen names/dtype/shape/bytes, not the source owner address or wrapper kind"
    );
    drop(values);
    let mut scope = native.enter_request_bindings(binding).unwrap();
    let pointer = scope.request_bindings.as_ref().unwrap().inputs[0]
        .1
        .as_bytes()
        .as_ptr();
    assert_eq!(scope.decode(&[2, 3], 0).unwrap().last().unwrap(), &[13.0]);
    assert_eq!(scope.decode(&[4], 2).unwrap().last().unwrap(), &[39.0]);
    assert_eq!(
        pointer,
        scope.request_bindings.as_ref().unwrap().inputs[0]
            .1
            .as_bytes()
            .as_ptr()
    );
}

#[test]
fn request_static_optional_defaults_are_resolved_once_and_restore_after_override() {
    let original = request_static_decoder();
    let mut graph = original.session.graph().clone();
    drop(original);
    let input = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("explicit.conditioning"))
        .unwrap();
    graph.set_initializer(
        input,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            0_f32.to_le_bytes().to_vec(),
        ))),
    );
    let mut native = NativeDecodeSession::from_session_with_io(
        InferenceSession::from_graph(graph).unwrap(),
        &tiny_decoder_io(),
    )
    .unwrap();
    assert!(
        native
            .step_inputs
            .iter()
            .find(|input| input.name == "explicit.conditioning")
            .unwrap()
            .has_default
    );
    assert_eq!(native.decode(&[2, 3], 0).unwrap().last().unwrap(), &[3.0]);
    let bindings = native.bind_request_inputs(&static_scalar(10.0)).unwrap();
    let mut scope = native.enter_request_bindings(bindings).unwrap();
    assert_eq!(scope.current_len(), 0);
    assert_eq!(scope.decode(&[2, 3], 0).unwrap().last().unwrap(), &[13.0]);
    drop(scope);
    let empty = native
        .bind_request_inputs(&NativeRequestInputValues::new(vec![]))
        .unwrap();
    let mut scope = native.enter_request_bindings(empty).unwrap();
    assert_eq!(scope.decode(&[2, 3], 0).unwrap().last().unwrap(), &[3.0]);
    assert_eq!(scope.decode(&[4], 2).unwrap().last().unwrap(), &[9.0]);
}

fn request_static_default_decoder() -> NativeDecodeSession {
    let original = request_static_decoder();
    let mut graph = original.session.graph().clone();
    drop(original);
    let input = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("explicit.conditioning"))
        .unwrap();
    graph.set_initializer(
        input,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            0_f32.to_le_bytes().to_vec(),
        ))),
    );
    let mut native = NativeDecodeSession::from_session_with_io(
        InferenceSession::from_graph(graph).unwrap(),
        &tiny_decoder_io(),
    )
    .unwrap();
    // One live map, two retained boundaries, and their staged restore/forward
    // copies coexist in these request-conditioning fixtures.
    let state_scope = native.fixture_state_scope(6).unwrap();
    native.bind_semantic_payload_scope(state_scope).unwrap();
    native
}

#[test]
fn request_static_full_snapshots_restore_context_outside_a_scope_and_refuse_active_mismatch() {
    let mut native = request_static_default_decoder();
    assert_eq!(native.decode(&[2, 3], 0).unwrap().last().unwrap(), &[3.0]);
    let unconditioned = native.snapshot_past().unwrap();
    let ten = native.bind_request_inputs(&static_scalar(10.0)).unwrap();
    let mut scope = native.enter_request_bindings(ten).unwrap();
    assert_eq!(scope.decode(&[2, 3], 0).unwrap().last().unwrap(), &[13.0]);
    let conditioned = scope.snapshot_past().unwrap();
    drop(scope);
    let twenty = native.bind_request_inputs(&static_scalar(20.0)).unwrap();
    let mut scope = native.enter_request_bindings(twenty).unwrap();
    scope.decode(&[4, 5], 0).unwrap();
    let before = scope.snapshot_past().unwrap().host_contents();
    assert!(
        scope
            .restore_past_snapshot(&conditioned)
            .unwrap_err()
            .to_string()
            .contains("conditioning differs")
    );
    assert_eq!(scope.snapshot_past().unwrap().host_contents(), before);
    drop(scope);
    // Full state includes all KV and its identity; no currently bound input is
    // contradicted. Re-entering the matching scope can safely reuse this prefix.
    native.restore_owned_past_snapshot(conditioned).unwrap();
    let ten = native.bind_request_inputs(&static_scalar(10.0)).unwrap();
    let mut scope = native.enter_request_bindings(ten).unwrap();
    assert_eq!(scope.current_len(), 2);
    assert_eq!(scope.decode(&[4], 2).unwrap().last().unwrap(), &[39.0]);
    drop(scope);
    // This is also the required unconditioned slot/file restore transition.
    native.restore_owned_past_snapshot(unconditioned).unwrap();
    assert_eq!(native.conditioning_identity(), None);
    assert_eq!(native.current_len(), 2);
    assert_eq!(native.decode(&[4], 2).unwrap().last().unwrap(), &[9.0]);
}

#[test]
fn request_static_recurrent_snapshots_refuse_mixed_conditioning_before_writes() {
    let mut graph = mutating_hybrid_decoder().graph().clone();
    let token = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("input_ids"))
        .unwrap();
    let cast_node = graph
        .nodes()
        .iter()
        .find(|(_, node)| node.op_type == "Cast" && node.inputs().first() == Some(&Some(token)))
        .map(|(id, _)| id)
        .unwrap();
    let cast = graph.node(cast_node).outputs()[0].unwrap();
    let raw = graph.create_value(DataType::Float32, graph.value(cast).shape().to_vec());
    let mut node = graph.node(cast_node).clone();
    node.set_output(0, Some(raw));
    graph.replace_node(cast_node, node);
    let conditioning =
        graph.create_named_value("explicit.conditioning", DataType::Float32, static_shape([]));
    graph.add_input(conditioning);
    insert_op(&mut graph, "Add", vec![raw, conditioning], cast, &[]);
    let mut io = tiny_decoder_io();
    io.kv_inputs = Some(vec![
        "past_key_values.1.key".into(),
        "past_key_values.1.value".into(),
    ]);
    io.kv_outputs = Some(vec!["present.1.key".into(), "present.1.value".into()]);
    io.state_pairs = Some(
        ["conv_state", "recurrent_state"]
            .into_iter()
            .map(|state| nxrt_metadata::LoopStatePair {
                input: format!("past_key_values.0.{state}"),
                output: format!("present.0.{state}"),
            })
            .collect(),
    );
    let mut native = NativeDecodeSession::from_session_with_io(
        InferenceSession::from_graph(graph).unwrap(),
        &io,
    )
    .unwrap();
    // One live map, two retained boundaries, and their staged restore/forward
    // copies coexist in these request-conditioning fixtures.
    let state_scope = native.fixture_state_scope(6).unwrap();
    native.bind_semantic_payload_scope(state_scope).unwrap();
    let first = native.bind_request_inputs(&static_scalar(1.0)).unwrap();
    let mut scope = native.enter_request_bindings(first).unwrap();
    scope.decode(&[1, 2], 0).unwrap();
    let old_state = recurrent_state_bytes(&scope);
    let snapshot = scope.snapshot_recurrent_state_public().unwrap();
    drop(scope);
    let second = native.bind_request_inputs(&static_scalar(2.0)).unwrap();
    let mut scope = native.enter_request_bindings(second).unwrap();
    scope.decode(&[4, 5], 0).unwrap();
    assert_ne!(
        recurrent_state_bytes(&scope),
        old_state,
        "fixture must distinguish the old and new actual carry payloads"
    );
    let before = scope.snapshot_past().unwrap().host_contents();
    for operation in 0..3 {
        let error = match operation {
            0 => scope.restore_recurrent_state_public(&snapshot),
            1 => scope.restore_state_snapshot_at(&snapshot.0, 2),
            _ => scope.rollback_recurrent_to_accepted(&snapshot, 2, &[6]),
        }
        .unwrap_err();
        assert!(
            error.to_string().contains("conditioning differs"),
            "{error:#}"
        );
        assert_eq!(scope.current_len(), 2);
        assert_eq!(
            scope.snapshot_past().unwrap().host_contents(),
            before,
            "rejected partial restore must not alter any recurrent or dense KV bytes"
        );
    }
}

fn automatic_parameter_decoder(
    stored_axes: &str,
    dtype: DataType,
    base: [f32; 4],
    provider: Option<Arc<dyn nxrt_ep_api::ExecutionProvider>>,
) -> NativeDecodeSession {
    use nxrt_ir::parameter_overlay::plan_parameter_overlays;
    let original = request_static_decoder();
    let mut graph = original.session.graph().clone();
    drop(original);
    let logits = graph
        .outputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("logits"))
        .unwrap();
    let producer = graph.value(logits).producer().unwrap();
    let scalar = graph.create_value(DataType::Float32, graph.value(logits).shape().to_vec());
    let out_idx = graph
        .node(producer)
        .outputs()
        .iter()
        .position(|output| *output == Some(logits))
        .unwrap();
    graph.replace_output(producer, out_idx, Some(scalar));
    let two = graph.create_named_value("source.literal.two", DataType::Float32, static_shape([]));
    graph.set_initializer(
        two,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            2f32.to_le_bytes().to_vec(),
        ))),
    );
    let second = graph.create_value(DataType::Float32, graph.value(scalar).shape().to_vec());
    insert_op(&mut graph, "Mul", vec![scalar, two], second, &[]);
    let mut shape = graph.value(logits).shape().to_vec();
    *shape.last_mut().unwrap() = Dim::Static(2);
    graph.value_mut(logits).set_shape(shape.clone());
    let activation = graph.create_value(DataType::Float32, shape);
    insert_op(
        &mut graph,
        "Concat",
        vec![scalar, second],
        activation,
        &[("axis", Attribute::Int(2))],
    );
    let weight = graph.create_named_value("opaque.saved.matrix", dtype, static_shape([2, 2]));
    let values: [f32; 4] = if stored_axes == "out_in" {
        [base[0], base[2], base[1], base[3]]
    } else {
        base
    };
    graph.set_initializer(
        weight,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            dtype,
            vec![2, 2],
            if dtype == DataType::Float64 {
                values
                    .iter()
                    .flat_map(|v| f64::from(*v).to_le_bytes())
                    .collect()
            } else {
                tensor::f32_slice_to_dtype_bytes(dtype, &values).unwrap()
            },
        ))),
    );
    graph
        .value_mut(weight)
        .initializer_metadata_props_mut()
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "explicit.source.axes".into(),
            value: stored_axes.into(),
        });
    graph
        .value_mut(weight)
        .initializer_metadata_props_mut()
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "export.original.parameter".into(),
            value: "模块.投影.weight".into(),
        });
    let projection_weight = if stored_axes == "out_in" {
        let transposed = graph.create_value(dtype, static_shape([2, 2]));
        insert_op(
            &mut graph,
            "Transpose",
            vec![weight],
            transposed,
            &[("perm", Attribute::Ints(vec![1, 0]))],
        );
        transposed
    } else {
        weight
    };
    let activation = if dtype == DataType::Float32 {
        activation
    } else {
        let cast = graph.create_value(dtype, graph.value(activation).shape().to_vec());
        insert_op(
            &mut graph,
            "Cast",
            vec![activation],
            cast,
            &[("to", Attribute::Int(dtype as i64))],
        );
        cast
    };
    let projected = if dtype == DataType::Float32 {
        logits
    } else {
        graph.create_value(dtype, graph.value(logits).shape().to_vec())
    };
    insert_op(
        &mut graph,
        "MatMul",
        vec![activation, projection_weight],
        projected,
        &[],
    );
    if projected != logits {
        insert_op(
            &mut graph,
            "Cast",
            vec![projected],
            logits,
            &[("to", Attribute::Int(DataType::Float32 as i64))],
        );
    }

    let (graph, ports) = plan_parameter_overlays(graph, &["opaque.saved.matrix".into()])
        .unwrap()
        .lower()
        .unwrap()
        .into_parts();
    let session = if let Some(provider) = provider {
        InferenceSession::from_graph_with_provider(
            graph,
            Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            provider,
            None,
        )
        .unwrap()
    } else {
        InferenceSession::from_graph(graph).unwrap()
    };
    let mut native =
        NativeDecodeSession::from_session_with_io(session, &tiny_decoder_io()).unwrap();
    native.parameter_inputs = ports;
    native
}

#[test]
fn automatic_parameter_factors_execute_both_square_storage_axes_and_restore_media_frame() {
    use nxrt_metadata::AdapterSourceParameterStorage;
    for (axes, dtype) in ["in_out", "out_in"].into_iter().flat_map(|axes| {
        [
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float64,
        ]
        .into_iter()
        .map(move |dtype| (axes, dtype))
    }) {
        let mut native = automatic_parameter_decoder(axes, dtype, [2., 7., 13., 17.], None);
        let media = native.bind_request_inputs(&static_scalar(1.)).unwrap();
        let media_identity = media.identity();
        let mut scope = native.enter_request_bindings(media).unwrap();
        let original_backing = scope.request_bindings.as_ref().unwrap().inputs[0]
            .1
            .as_bytes()
            .as_ptr();
        let target = scope
            .resolve_parameter_target(
                "opaque.saved.matrix",
                &AdapterSourceParameterStorage::MetadataProperty {
                    metadata_property: "explicit.source.axes".into(),
                },
                2,
                2,
            )
            .unwrap();
        let a = [3., 4.];
        let b = [5., 11.];
        let factors = scope
            .bind_parameter_factors(&[(
                target.clone(),
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &a,
                    b: &b,
                    scale: 1.,
                }],
            )])
            .unwrap()
            .unwrap();
        let combined_identity = factors.identity();
        let checkpoint = scope.push_parameter_bindings(factors).unwrap();
        assert_eq!(
            scope
                .request_bindings
                .as_ref()
                .unwrap()
                .inputs
                .iter()
                .find(|(name, _)| name == "explicit.conditioning")
                .unwrap()
                .1
                .as_bytes()
                .as_ptr(),
            original_backing,
            "composing factors must retain the admitted media backing"
        );
        scope.prepare_request_conditioning().unwrap();
        let combined = scope.conditioning_identity();
        assert_ne!(combined, media_identity);
        assert_ne!(
            combined, combined_identity,
            "conditioning includes both media and private factor bytes"
        );
        assert_eq!(
            scope.decode(&[3], 0).unwrap().last().unwrap(),
            &[332., 648.],
            "axes={axes}"
        );
        scope.pop_parameter_bindings(checkpoint);
        assert_eq!(
            scope.request_bindings.as_ref().unwrap().identity(),
            media_identity
        );
        scope.prepare_request_conditioning().unwrap();
        assert_eq!(
            scope.decode(&[3], 0).unwrap().last().unwrap(),
            &[112., 164.],
            "axes={axes}"
        );
        let factors = scope
            .bind_parameter_factors(&[(
                target,
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &a,
                    b: &b,
                    scale: -0.5,
                }],
            )])
            .unwrap()
            .unwrap();
        let checkpoint = scope.push_parameter_bindings(factors).unwrap();
        scope.prepare_request_conditioning().unwrap();
        assert_eq!(
            scope.decode(&[3], 0).unwrap().last().unwrap(),
            &[2., -78.],
            "axes={axes},dtype={dtype:?}"
        );
        scope.pop_parameter_bindings(checkpoint);
    }
}

#[test]
fn automatic_parameter_factors_refuse_foreign_owner_and_public_shadowing_and_skip_disabled() {
    use nxrt_metadata::AdapterSourceParameterStorage;
    let native = automatic_parameter_decoder("in_out", DataType::Float32, [2., 7., 13., 17.], None);
    let other = automatic_parameter_decoder("in_out", DataType::Float32, [2., 7., 13., 17.], None);
    let target = native
        .resolve_parameter_target(
            "opaque.saved.matrix",
            &AdapterSourceParameterStorage::InOut,
            2,
            2,
        )
        .unwrap();
    let a = [3., 4.];
    let b = [5., 11.];
    let error = other
        .bind_parameter_factors(&[(
            target.clone(),
            vec![NativeLowRankFactors {
                rank: 1,
                a: &a,
                b: &b,
                scale: 1.,
            }],
        )])
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("another Native decoder owner"));
    assert!(
        native
            .bind_parameter_factors(&[(
                target,
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &a,
                    b: &b,
                    scale: 0.
                }]
            )])
            .unwrap()
            .is_none()
    );
    let private = native.parameter_inputs[0].active();
    let values = NativeRequestInputValues::new(vec![(
        private.to_owned(),
        Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap(),
    )]);
    let error = native.bind_request_inputs(&values).err().unwrap();
    assert!(
        error.to_string().contains("private parameter-overlay port"),
        "{error:#}"
    );
    let error = native
        .resolve_parameter_target(
            "opaque.saved.matrix",
            &AdapterSourceParameterStorage::MetadataProperty {
                metadata_property: "missing.axes".into(),
            },
            2,
            2,
        )
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("explicit out_in/in_out"),
        "{error:#}"
    );
}

#[test]
fn automatic_parameter_factor_backing_is_admitted_and_refunded_before_retry() {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use nxrt_memory_api::{DeviceKey, MemoryRole, Tier};
    use nxrt_memory_governor::{
        HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    use nxrt_metadata::AdapterSourceParameterStorage;
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1024 * 1024,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let memory = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
    let resources = CpuMemoryResources::default()
        .with_buffer_memory(memory.clone())
        .unwrap();
    let provider = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let native = automatic_parameter_decoder(
        "in_out",
        DataType::Float32,
        [2., 7., 13., 17.],
        Some(provider),
    );
    let target = native
        .resolve_parameter_target(
            "opaque.saved.matrix",
            &AdapterSourceParameterStorage::InOut,
            2,
            2,
        )
        .unwrap();
    let a = [3., 4.];
    let b = [5., 11.];
    let before = governor.used(Tier::Host);
    let process_before = manager.process_used(Tier::Host);
    let pressure = governor
        .reserve(
            Tier::Host,
            governor.available(Tier::Host),
            MemoryRole::Activation,
            HolderId::new(989),
        )
        .unwrap();
    let pressured = governor.used(Tier::Host);
    let error = native
        .bind_parameter_factors(&[(
            target.clone(),
            vec![NativeLowRankFactors {
                rank: 1,
                a: &a,
                b: &b,
                scale: 1.,
            }],
        )])
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains("admit/pack Native low-rank U"),
        "{error:#}"
    );
    assert_eq!(governor.used(Tier::Host), pressured);
    assert_eq!(native.current_len(), 0);
    drop(pressure);
    assert_eq!(governor.used(Tier::Host), before);
    let error = native
        .bind_parameter_factors(&[(
            target.clone(),
            vec![NativeLowRankFactors {
                rank: 1,
                a: &a,
                b: &b,
                scale: f64::from(f32::MAX),
            }],
        )])
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains("exceeds finite F32"),
        "{error:#}"
    );
    assert_eq!(
        governor.used(Tier::Host),
        before,
        "partial packing must release actual U/V backing and funding"
    );
    assert_eq!(manager.process_used(Tier::Host), process_before);
    assert_eq!(
        memory.retained_bytes(),
        0,
        "failed packing never publishes U/V candidates"
    );
    let binding = native
        .bind_parameter_factors(&[(
            target,
            vec![NativeLowRankFactors {
                rank: 1,
                a: &a,
                b: &b,
                scale: -1.,
            }],
        )])
        .unwrap()
        .unwrap();
    assert!(governor.used(Tier::Host) > before);
    drop(binding);
    assert_eq!(governor.used(Tier::Host), before + 17);
    assert_eq!(manager.process_used(Tier::Host), process_before + 17);
    assert_eq!(
        memory.retained_bytes(),
        17,
        "successful U/V/active owners alone are reusable"
    );
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), 17);
    assert_eq!(governor.used(Tier::Host), before);
    assert_eq!(manager.process_used(Tier::Host), process_before);
}

#[test]
fn automatic_parameter_half_base_preserves_small_f32_adapter_factors() {
    use nxrt_metadata::AdapterSourceParameterStorage;
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut native = automatic_parameter_decoder("in_out", dtype, [0.; 4], None);
        let target = native
            .resolve_parameter_target(
                "opaque.saved.matrix",
                &AdapterSourceParameterStorage::InOut,
                2,
                2,
            )
            .unwrap();
        assert_eq!(native.parameter_inputs[0].factor_dtype(), DataType::Float32);
        let media = native.bind_request_inputs(&static_scalar(1.)).unwrap();
        let mut scope = native.enter_request_bindings(media).unwrap();
        let a = [1e-8f32, 1e-8];
        let b = [1e4f32, -1e4];
        let factors = scope
            .bind_parameter_factors(&[(
                target,
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &a,
                    b: &b,
                    scale: 1.,
                }],
            )])
            .unwrap()
            .unwrap();
        assert!(
            factors
                .inputs
                .iter()
                .filter(|(name, _)| name != scope.parameter_inputs[0].active())
                .all(|(_, tensor)| tensor.dtype == DataType::Float32)
        );
        let checkpoint = scope.push_parameter_bindings(factors).unwrap();
        scope.prepare_request_conditioning().unwrap();
        let output = scope.decode(&[3], 0).unwrap();
        let row = output.last().unwrap();
        // A would underflow to zero if it were narrowed to an F16 base before
        // the two factor products. The unmerged F32 contribution must survive.
        assert!(row[0] > 0.0005 && row[1] < -0.0005, "{dtype:?}: {row:?}");
        for (&actual, expected) in row.iter().zip([0.0012f32, -0.0012]) {
            assert!((actual - expected).abs() < 0.00001, "{dtype:?}: {row:?}");
        }
        scope.pop_parameter_bindings(checkpoint);
    }
}

#[test]
fn automatic_parameter_catalogue_resolves_saved_peft_provenance_and_refuses_changed_header_before_retry()
-> anyhow::Result<()> {
    use crate::pipeline::{
        AdapterActivation, AdapterSelection, NativeAdapterPlan, NativeAdapterRuntime,
    };
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor};
    use serde_json::json;
    let root = tempfile::tempdir()?;
    let header = serde_json::to_vec(&json!({
        "base_model.model.模块.投影.lora_A.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]},
        "base_model.model.模块.投影.lora_B.weight":{"dtype":"F32","shape":[2,1],"data_offsets":[8,16]}
    }))?;
    let container = |header: &[u8]| {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        for v in [3f32, 4., 5., 11.] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    };
    let original = container(&header);
    std::fs::write(root.path().join("adapter.safetensors"), &original)?;
    std::fs::write(
        root.path().join("adapter_config.json"),
        serde_json::to_vec(
            &json!({"peft_type":"LORA","r":1,"lora_alpha":1.0,"target_modules":["投影"]}),
        )?,
    )?;
    let service = Arc::new(serde_json::from_value(json!({
        "targets":{"kind":"discover","component":"model","source_identity":{"kind":"original_parameter_names","metadata_property":"export.original.parameter"},"source_storage":{"kind":"metadata_property","metadata_property":"explicit.source.axes"}},
        "selection":{"kind":"request","max_adapters":2},"application_capability":"onnx-genai.adapters@1",
        "artifacts":{"saved":{"index":0,"identity":"saved","version":"1","rank":1,"alpha":1.0,"dtype":"float32","weights":[{"location":"adapter.safetensors","config_location":"adapter_config.json","loader_capability":"onnx-genai.adapters.hf-peft@1","scale_encoding":"alpha_over_rank","format":"hf_peft"}]}}
    }))?);
    let authority = std::rc::Rc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        nxrt_memory_api::DeviceKey::HOST,
        0,
        1024 * 1024,
        0,
    )));
    let plan = NativeAdapterPlan::inspect(root.path(), service, authority.as_ref(), None)?;
    assert_eq!(plan.sources().len(), 1);
    assert!(
        matches!(&plan.sources()[0], nxrt_ir::parameter_overlay::ParameterSource::OriginalName { name, .. } if name == "模块.投影.weight")
    );
    let mut native =
        automatic_parameter_decoder("in_out", DataType::Float32, [2., 7., 13., 17.], None);
    let catalogue = plan.resolve(&native, authority.as_ref())?;
    let monitor = std::rc::Rc::clone(&authority);
    let mut runtime = NativeAdapterRuntime::new(catalogue, authority);
    let selection = AdapterSelection::default().with_row([AdapterActivation::new("saved", -0.5)]);
    let mut changed = header.clone();
    changed.push(b' ');
    std::fs::write(root.path().join("adapter.safetensors"), container(&changed))?;
    let error = match runtime.bind(Some(&selection), &native) {
        Ok(_) => panic!("changed discovery header was accepted"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("header changed after graph discovery"),
        "{error:#}"
    );
    assert!(native.request_bindings.is_none());
    std::fs::write(root.path().join("adapter.safetensors"), original)?;
    let media = native.bind_request_inputs(&static_scalar(1.))?;
    let mut media = native.enter_request_bindings(media)?;
    let frame = runtime
        .bind(Some(&selection), &media)?
        .expect("nonzero saved factors");
    let checkpoint = media.push_parameter_bindings(frame)?;
    media.prepare_request_conditioning()?;
    assert_eq!(media.decode(&[3], 0)?.last().unwrap(), &[2., -78.]);
    media.pop_parameter_bindings(checkpoint);
    media.prepare_request_conditioning()?;
    assert_eq!(media.decode(&[3], 0)?.last().unwrap(), &[112., 164.]);
    let error = match runtime.bind(
        Some(&AdapterSelection::default().with_row([]).with_row([])),
        &media,
    ) {
        Ok(_) => panic!("unproved row-batched factors were accepted"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("exactly one physical request row")
    );
    // The consumer owns its admitted packed factors independently of the
    // source catalogue/cache. Releasing that cache cannot dangle a live frame.
    let frame = runtime
        .bind(Some(&selection), &media)?
        .expect("selected source factors");
    let checkpoint = media.push_parameter_bindings(frame)?;
    media.prepare_request_conditioning()?;
    drop(runtime);
    assert_eq!(media.decode(&[3], 0)?.last().unwrap(), &[2., -78.]);
    media.pop_parameter_bindings(checkpoint);
    drop(media);
    assert_eq!(
        monitor.used(nxrt_memory_api::Tier::Host),
        0,
        "last source/cache/frame reader must release all actual catalogue/factor credit"
    );
    Ok(())
}
#[test]
fn automatic_parameter_double_base_preserves_large_and_small_scaled_products() -> anyhow::Result<()>
{
    use nxrt_metadata::AdapterSourceParameterStorage;
    for axes in ["in_out", "out_in"] {
        for (a_value, b_value, scale) in
            [(1e-20f32, 1e20f32, 1e20f64), (1e30f32, 1e-30f32, 1e-20f64)]
        {
            let mut native = automatic_parameter_decoder(axes, DataType::Float64, [0.; 4], None);
            let media = native.bind_request_inputs(&static_scalar(1.))?;
            let mut native = native.enter_request_bindings(media)?;
            let target = native.resolve_parameter_target(
                "opaque.saved.matrix",
                &AdapterSourceParameterStorage::MetadataProperty {
                    metadata_property: "explicit.source.axes".into(),
                },
                2,
                2,
            )?;
            let a = [a_value, a_value];
            let b = [b_value, -b_value];
            let frame = native
                .bind_parameter_factors(&[(
                    target,
                    vec![NativeLowRankFactors {
                        rank: 1,
                        a: &a,
                        b: &b,
                        scale,
                    }],
                )])?
                .unwrap();
            let checkpoint = native.push_parameter_bindings(frame)?;
            native.prepare_request_conditioning()?;
            let output = native.decode(&[3], 0)?;
            let actual = output.last().unwrap();
            let expected = (12.0 * f64::from(a_value) * f64::from(b_value) * scale) as f32;
            for (actual, expected) in actual.iter().zip([expected, -expected]) {
                assert!(
                    (actual - expected).abs() <= expected.abs() * 1e-6,
                    "axes={axes}: {actual} != {expected}"
                );
            }
            native.pop_parameter_bindings(checkpoint);
        }
    }
    Ok(())
}
#[test]
fn automatic_parameter_f32_refuses_scaled_underflow_before_publishing_and_retries()
-> anyhow::Result<()> {
    use nxrt_metadata::AdapterSourceParameterStorage;
    let native = automatic_parameter_decoder("in_out", DataType::Float32, [0.; 4], None);
    let target = native.resolve_parameter_target(
        "opaque.saved.matrix",
        &AdapterSourceParameterStorage::InOut,
        2,
        2,
    )?;
    let a = [1e30f32, 1e30];
    let b = [1e-30f32, -1e-30];
    let error = match native.bind_parameter_factors(&[(
        target.clone(),
        vec![NativeLowRankFactors {
            rank: 1,
            a: &a,
            b: &b,
            scale: 1e-20,
        }],
    )]) {
        Ok(_) => panic!("F32 scaled underflow was silently accepted"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("underflows F32"), "{error:#}");
    assert!(native.request_bindings.is_none());
    assert!(
        native
            .bind_parameter_factors(&[(
                target,
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &a,
                    b: &b,
                    scale: 1.0
                }]
            )])?
            .is_some()
    );
    Ok(())
}

fn automatic_two_parameter_decoder(
    second_identity: &str,
    stored_axes: &str,
    dtype: DataType,
    base: [f32; 4],
    provider: Option<Arc<dyn nxrt_ep_api::ExecutionProvider>>,
) -> NativeDecodeSession {
    use nxrt_ir::parameter_overlay::plan_parameter_overlays;
    let original = request_static_decoder();
    let mut graph = original.session.graph().clone();
    drop(original);
    let logits = graph
        .outputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("logits"))
        .unwrap();
    let producer = graph.value(logits).producer().unwrap();
    let scalar = graph.create_value(DataType::Float32, graph.value(logits).shape().to_vec());
    let out_idx = graph
        .node(producer)
        .outputs()
        .iter()
        .position(|output| *output == Some(logits))
        .unwrap();
    graph.replace_output(producer, out_idx, Some(scalar));
    let two = graph.create_named_value("source.literal.two", DataType::Float32, static_shape([]));
    graph.set_initializer(
        two,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            2f32.to_le_bytes().to_vec(),
        ))),
    );
    let second = graph.create_value(DataType::Float32, graph.value(scalar).shape().to_vec());
    insert_op(&mut graph, "Mul", vec![scalar, two], second, &[]);
    let mut shape = graph.value(logits).shape().to_vec();
    *shape.last_mut().unwrap() = Dim::Static(2);
    graph.value_mut(logits).set_shape(shape.clone());
    let activation = graph.create_value(DataType::Float32, shape);
    insert_op(
        &mut graph,
        "Concat",
        vec![scalar, second],
        activation,
        &[("axis", Attribute::Int(2))],
    );
    let weight = graph.create_named_value("opaque.saved.matrix", dtype, static_shape([2, 2]));
    let values: [f32; 4] = if stored_axes == "out_in" {
        [base[0], base[2], base[1], base[3]]
    } else {
        base
    };
    graph.set_initializer(
        weight,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            dtype,
            vec![2, 2],
            if dtype == DataType::Float64 {
                values
                    .iter()
                    .flat_map(|v| f64::from(*v).to_le_bytes())
                    .collect()
            } else {
                tensor::f32_slice_to_dtype_bytes(dtype, &values).unwrap()
            },
        ))),
    );
    graph
        .value_mut(weight)
        .initializer_metadata_props_mut()
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "explicit.source.axes".into(),
            value: stored_axes.into(),
        });
    graph
        .value_mut(weight)
        .initializer_metadata_props_mut()
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "export.original.parameter".into(),
            value: "模块.投影.weight".into(),
        });
    let projection_weight = if stored_axes == "out_in" {
        let transposed = graph.create_value(dtype, static_shape([2, 2]));
        insert_op(
            &mut graph,
            "Transpose",
            vec![weight],
            transposed,
            &[("perm", Attribute::Ints(vec![1, 0]))],
        );
        transposed
    } else {
        weight
    };
    let activation = if dtype == DataType::Float32 {
        activation
    } else {
        let cast = graph.create_value(dtype, graph.value(activation).shape().to_vec());
        insert_op(
            &mut graph,
            "Cast",
            vec![activation],
            cast,
            &[("to", Attribute::Int(dtype as i64))],
        );
        cast
    };
    let projected = if dtype == DataType::Float32 {
        logits
    } else {
        graph.create_value(dtype, graph.value(logits).shape().to_vec())
    };
    insert_op(
        &mut graph,
        "MatMul",
        vec![activation, projection_weight],
        projected,
        &[],
    );
    if projected != logits {
        insert_op(
            &mut graph,
            "Cast",
            vec![projected],
            logits,
            &[("to", Attribute::Int(DataType::Float32 as i64))],
        );
    }

    // The second physical target is an ordinary identity projection with its
    // own retained source provenance. Both targets execute in the same graph.
    let first_output = graph.create_value(dtype, graph.value(projected).shape().to_vec());
    let producer = graph.value(projected).producer().unwrap();
    let out_idx = graph
        .node(producer)
        .outputs()
        .iter()
        .position(|output| *output == Some(projected))
        .unwrap();
    graph.replace_output(producer, out_idx, Some(first_output));
    let second_weight =
        graph.create_named_value("second.opaque.matrix", dtype, static_shape([2, 2]));
    graph.set_initializer(
        second_weight,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            dtype,
            vec![2, 2],
            tensor::f32_slice_to_dtype_bytes(dtype, &[1., 0., 0., 1.]).unwrap(),
        ))),
    );
    graph
        .value_mut(second_weight)
        .initializer_metadata_props_mut()
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "export.original.parameter".into(),
            value: second_identity.into(),
        });
    graph
        .value_mut(second_weight)
        .initializer_metadata_props_mut()
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "explicit.source.axes".into(),
            value: "in_out".into(),
        });
    insert_op(
        &mut graph,
        "MatMul",
        vec![first_output, second_weight],
        projected,
        &[],
    );
    let (graph, ports) = plan_parameter_overlays(
        graph,
        &["opaque.saved.matrix".into(), "second.opaque.matrix".into()],
    )
    .unwrap()
    .lower()
    .unwrap()
    .into_parts();
    let session = if let Some(provider) = provider {
        InferenceSession::from_graph_with_provider(
            graph,
            Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            provider,
            None,
        )
        .unwrap()
    } else {
        InferenceSession::from_graph(graph).unwrap()
    };
    let mut native =
        NativeDecodeSession::from_session_with_io(session, &tiny_decoder_io()).unwrap();
    native.parameter_inputs = ports;
    native
}

#[test]
fn automatic_parameter_index_resolves_two_real_sources_and_executes_both_deltas() {
    use nxrt_ir::parameter_overlay::ParameterSource;
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    use nxrt_metadata::{AdapterSourceParameterIdentity, AdapterSourceParameterStorage};
    let mut native = automatic_two_parameter_decoder(
        "second.source.weight",
        "in_out",
        DataType::Float32,
        [2., 7., 13., 17.],
        None,
    );
    let authority = LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 1024, 0));
    let policy = AdapterSourceParameterIdentity::OriginalParameterNames {
        metadata_property: "export.original.parameter".into(),
    };
    let resolver = native.parameter_resolver(&policy, &authority).unwrap();
    let source = |name: &str| ParameterSource::OriginalName {
        property: "export.original.parameter".into(),
        name: name.into(),
    };
    let (name, first) = resolver
        .resolve(
            &source("模块.投影.weight"),
            &AdapterSourceParameterStorage::InOut,
            2,
            2,
        )
        .unwrap();
    assert_eq!(name, "opaque.saved.matrix");
    let (name, second) = resolver
        .resolve(
            &source("second.source.weight"),
            &AdapterSourceParameterStorage::InOut,
            2,
            2,
        )
        .unwrap();
    assert_eq!(name, "second.opaque.matrix");
    assert!(
        format!(
            "{:#}",
            resolver
                .resolve(
                    &source("missing.weight"),
                    &AdapterSourceParameterStorage::InOut,
                    2,
                    2
                )
                .err()
                .unwrap()
        )
        .contains("absent")
    );
    assert!(
        format!(
            "{:#}",
            resolver
                .resolve(
                    &ParameterSource::InitializerName("opaque.saved.matrix".into()),
                    &AdapterSourceParameterStorage::InOut,
                    2,
                    2
                )
                .err()
                .unwrap()
        )
        .contains("identity policy")
    );
    drop(resolver);
    let factors = native
        .bind_parameter_factors(&[
            (
                first,
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &[1., 0.],
                    b: &[1., 0.],
                    scale: 1.,
                }],
            ),
            (
                second,
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &[0., 1.],
                    b: &[0., 1.],
                    scale: 1.,
                }],
            ),
        ])
        .unwrap()
        .unwrap();
    let media = native.bind_request_inputs(&static_scalar(1.)).unwrap();
    let mut scope = native.enter_request_bindings(media).unwrap();
    let checkpoint = scope.push_parameter_bindings(factors).unwrap();
    scope.prepare_request_conditioning().unwrap();
    assert_eq!(
        scope.decode(&[3], 0).unwrap().last().unwrap(),
        &[116., 328.]
    );
    scope.pop_parameter_bindings(checkpoint);
    scope.prepare_request_conditioning().unwrap();
    assert_eq!(
        scope.decode(&[3], 0).unwrap().last().unwrap(),
        &[112., 164.]
    );
}

#[test]
fn automatic_parameter_index_admits_exact_descriptors_refuses_before_allocation_and_retries() {
    use nxrt_memory_api::{DeviceKey, MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
    use nxrt_metadata::AdapterSourceParameterIdentity;
    let native = automatic_two_parameter_decoder(
        "second.source.weight",
        "in_out",
        DataType::Float32,
        [2., 7., 13., 17.],
        None,
    );
    let authority = LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 1024, 0));
    let policy = AdapterSourceParameterIdentity::ExactInitializerNames;
    let pressure = authority
        .reserve(Tier::Host, 1024, MemoryRole::Activation, HolderId::new(989))
        .unwrap();
    assert!(
        format!(
            "{:#}",
            native
                .parameter_resolver(&policy, &authority)
                .err()
                .unwrap()
        )
        .contains("admit borrowed Native parameter index")
    );
    assert_eq!(authority.used(Tier::Host), 1024);
    assert_eq!(native.current_len(), 0);
    drop(pressure);
    let resolver = native.parameter_resolver(&policy, &authority).unwrap();
    assert_eq!(
        authority.used(Tier::Host),
        2 * std::mem::size_of::<(&str, usize)>() as u64
    );
    drop(resolver);
    assert_eq!(authority.used(Tier::Host), 0);
}

#[test]
fn automatic_parameter_index_refuses_queried_ambiguous_provenance() {
    use nxrt_ir::parameter_overlay::ParameterSource;
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    use nxrt_metadata::{AdapterSourceParameterIdentity, AdapterSourceParameterStorage};
    let native = automatic_two_parameter_decoder(
        "模块.投影.weight",
        "in_out",
        DataType::Float32,
        [2., 7., 13., 17.],
        None,
    );
    let authority = LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 1024, 0));
    let policy = AdapterSourceParameterIdentity::OriginalParameterNames {
        metadata_property: "export.original.parameter".into(),
    };
    let resolver = native.parameter_resolver(&policy, &authority).unwrap();
    let source = ParameterSource::OriginalName {
        property: "export.original.parameter".into(),
        name: "模块.投影.weight".into(),
    };
    let error = resolver
        .resolve(&source, &AdapterSourceParameterStorage::InOut, 2, 2)
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("multiple factory parameters"));
    assert_eq!(native.current_len(), 0);
}

#[test]
fn automatic_sparse_adapter_references_use_actual_factor_count_and_retry_exact_host_credit()
-> anyhow::Result<()> {
    use crate::pipeline::{
        AdapterActivation, AdapterSelection, NativeAdapterPlan, NativeAdapterRuntime,
    };
    use nxrt_memory_api::{DeviceKey, MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
    use serde_json::json;
    let root = tempfile::tempdir()?;
    for (alias, module, a, b) in [
        ("red", "模块.投影", [1f32, 0.], [1f32, 0.]),
        ("blue", "second.source", [0f32, 1.], [0f32, 1.]),
    ] {
        let mut targets = serde_json::Map::new();
        targets.insert(format!("{module}.weight"), json!({"a":a,"b":b}));
        std::fs::write(
            root.path().join(format!("{alias}.json")),
            serde_json::to_vec(&json!({"targets":targets}))?,
        )?;
    }
    let mut artifacts = serde_json::Map::new();
    for (index, alias) in ["red", "blue"].into_iter().enumerate() {
        artifacts.insert(alias.into(), json!({"index":index,"identity":alias,"version":"1","rank":1,"alpha":1.0,"dtype":"float32","weights":[{"location":format!("{alias}.json"),"loader_capability":"onnx-genai.adapters.json@1","scale_encoding":"alpha_over_rank","format":"json"}]}));
    }
    let service = Arc::new(serde_json::from_value(json!({
        "targets":{"kind":"discover","component":"model","source_identity":{"kind":"original_parameter_names","metadata_property":"export.original.parameter"},"source_storage":{"kind":"metadata_property","metadata_property":"explicit.source.axes"}},
        "selection":{"kind":"request","max_adapters":2},"application_capability":"onnx-genai.adapters@1",
        "artifacts":artifacts
    }))?);
    let authority = std::rc::Rc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1024 * 1024,
        0,
    )));
    let plan = NativeAdapterPlan::inspect(root.path(), service, authority.as_ref(), None)?;
    let mut native = automatic_two_parameter_decoder(
        "second.source.weight",
        "in_out",
        DataType::Float32,
        [2., 7., 13., 17.],
        None,
    );
    let catalogue = plan.resolve(&native, authority.as_ref())?;
    let mut runtime = NativeAdapterRuntime::new(catalogue, authority.clone());
    let selection = AdapterSelection::default().with_row([
        AdapterActivation::new("red", 1.),
        AdapterActivation::new("blue", 1.),
    ]);
    // Warm retained JSON sources, whose cache verification needs no config staging.
    // This isolates actual reference credit from unrelated source parser peaks.
    // Each artifact supplies one of two
    // targets, so this composition needs two references, not 2 targets × 2 IDs.
    drop(
        runtime
            .bind(Some(&selection), &native)?
            .expect("real sparse source factors"),
    );
    let references = 2 * std::mem::size_of::<NativeLowRankFactors<'_>>()
        + 2 * std::mem::size_of::<(NativeParameterTarget, Vec<NativeLowRankFactors<'_>>)>();
    let pressure = authority.reserve(
        Tier::Host,
        authority
            .available(Tier::Host)
            .checked_sub(references as u64)
            .unwrap(),
        MemoryRole::Activation,
        HolderId::new(991),
    )?;
    let one_byte = authority.reserve(Tier::Host, 1, MemoryRole::Activation, HolderId::new(992))?;
    let before = authority.used(Tier::Host);
    let error = runtime
        .bind(Some(&selection), &native)
        .err()
        .expect("one byte short must refuse before packing");
    assert!(
        format!("{error:#}").contains("admit temporary Native adapter references"),
        "{error:#}"
    );
    assert_eq!(authority.used(Tier::Host), before);
    assert!(native.request_bindings.is_none());
    assert_eq!(native.current_len(), 0);
    drop(one_byte);
    let frame = runtime
        .bind(Some(&selection), &native)?
        .expect("exact reference credit retries");
    let media = native.bind_request_inputs(&static_scalar(1.))?;
    let mut scope = native.enter_request_bindings(media)?;
    let checkpoint = scope.push_parameter_bindings(frame)?;
    scope.prepare_request_conditioning()?;
    assert_eq!(scope.decode(&[3], 0)?.last().unwrap(), &[116., 328.]);
    scope.pop_parameter_bindings(checkpoint);
    scope.prepare_request_conditioning()?;
    assert_eq!(scope.decode(&[3], 0)?.last().unwrap(), &[112., 164.]);
    drop(scope);
    drop(pressure);
    drop(runtime);
    assert_eq!(authority.used(Tier::Host), 0);
    Ok(())
}

#[test]
fn native_core_fork_preserves_conditioning_and_rebuilds_changed_request_kv() -> anyhow::Result<()> {
    use crate::{
        Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, SessionPosition,
    };
    fn make_engine() -> anyhow::Result<Engine> {
        let mut engine = Engine::from_dir(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-native-engine"),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
        )?;
        // The existing authored graph changes actual KV bytes with its explicit
        // scalar port. Inject it before any logical/physical owner exists.
        engine.native_session = Some(request_static_decoder());
        Ok(engine)
    }
    fn bind(engine: &mut Engine, value: f32) -> anyhow::Result<()> {
        let native = engine.native_session.as_mut().unwrap();
        let bindings = native.bind_request_inputs(&static_scalar(value))?;
        native.install_request_bindings(bindings)
    }
    fn request(tokens: &[u32]) -> GenerateRequest {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens.to_vec()));
        request.options.session_prompt_mode = crate::SessionPromptMode::Full;
        request.options.max_new_tokens = 2;
        request.options.temperature = 0.0;
        request.options.stop_on_eos = false;
        request
    }
    let mut engine = make_engine()?;
    let source = engine.create_session()?;
    bind(&mut engine, 10.0)?;
    engine.generate_in_session(source, request(&[0]))?;
    let tokens = engine.native_sessions[&source].tokens.clone();
    let position = SessionPosition::new(tokens.len());
    let same_plan = engine.prepare_session_fork(source, position)?;
    let changed_plan = engine.prepare_session_fork(source, position)?;
    let same = engine.fork_session(same_plan)?;
    let changed = engine.fork_session(changed_plan)?;
    engine.generate_in_session(source, request(&tokens))?;
    let expected = engine.native_session.as_mut().unwrap().snapshot_past()?;
    engine.generate_in_session(same, request(&tokens))?;
    let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(
        actual.conditioning_identity(),
        expected.conditioning_identity()
    );
    assert_eq!(actual.host_contents(), expected.host_contents());
    engine
        .native_session
        .as_mut()
        .unwrap()
        .leave_request_bindings();
    bind(&mut engine, 20.0)?;
    engine.generate_in_session(changed, request(&tokens))?;
    let changed_state = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_ne!(
        changed_state.conditioning_identity(),
        expected.conditioning_identity()
    );
    assert_ne!(changed_state.host_contents(), expected.host_contents());
    let mut reference = make_engine()?;
    let reference_source = reference.create_session()?;
    bind(&mut reference, 20.0)?;
    reference.generate_in_session(reference_source, request(&tokens))?;
    let reference_state = reference.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(
        changed_state.host_contents(),
        reference_state.host_contents()
    );
    assert_eq!(
        changed_state.cpu_kv_snapshot(),
        reference_state.cpu_kv_snapshot()
    );
    Ok(())
}

#[test]
fn governed_external_file_native_loader_preserves_warm_decoder_values() -> anyhow::Result<()> {
    use nxrt_ir::WeightRef;
    let root = tempfile::tempdir()?;
    let source = tiny_decoder(false);
    let mut graph = source.graph().clone();
    let raw_logits = graph.outputs()[0];
    graph
        .value_mut(raw_logits)
        .set_name(Some("unbiased_logits".into()));
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        graph.value(raw_logits).shape().to_vec(),
    );
    let bias = graph.create_named_value("external_bias", DataType::Float32, static_shape([1]));
    graph.set_initializer(
        bias,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![1],
            2_f32.to_le_bytes().to_vec(),
        ))),
    );
    insert_op(&mut graph, "Add", vec![raw_logits, bias], logits, &[]);
    let mut outputs = graph.outputs().to_vec();
    outputs[0] = logits;
    graph.set_outputs(outputs);
    let mut model = nxrt_loader::encode_model_proto(&nxrt_loader::Model::new(&graph))?;
    let initializer = model
        .graph
        .as_mut()
        .unwrap()
        .initializer
        .iter_mut()
        .find(|tensor| tensor.name == "external_bias")
        .unwrap();
    initializer.raw_data.clear();
    initializer.data_location = 1;
    initializer.external_data = [
        ("location", "decoder.weights.bin"),
        ("offset", "64"),
        ("length", "4"),
    ]
    .into_iter()
    .map(
        |(key, value)| nxrt_loader::proto::onnx::StringStringEntryProto {
            key: key.into(),
            value: value.into(),
        },
    )
    .collect();
    let mut bytes = vec![0_u8; 64];
    bytes.extend(2_f32.to_le_bytes());
    std::fs::write(root.path().join("decoder.weights.bin"), bytes)?;
    let path = root.path().join("decoder.onnx");
    std::fs::write(&path, model.encode_to_vec())?;
    let governor = crate::engine::EngineResourceGovernor::new(
        crate::ResourceLimits {
            host_ram_limit: crate::ResourceLimit::Bytes(8 << 20),
            vram_limit: crate::ResourceLimit::Bytes(1024),
            ..Default::default()
        },
        false,
        nxrt_scheduler::ModelKvConfig::known(1, 1),
        0,
    )?;
    let io = tiny_decoder_io();
    let mut decoder = NativeDecodeSession::load_with_resources(
        crate::native_model_source::NativeModelSource::File((path).to_path_buf()),
        NativeDecodeDevice::Cpu,
        NativeDecodeLoadOptions {
            onnx_load_limits: &nxrt_loader::OnnxLoadLimits::default(),
            state_scope: crate::ProcessorAllocationScope::external_host(
                Arc::new(governor.memory().clone()),
                &governor.process_memory_manager(),
            )?,
            parameter_overlay_sources: &[],
            external_mapping_admission: Some(governor.mapping_admission()),
            keyed_weight_files: &[],
            cpu_resources: governor.cpu_memory_resources(Default::default()),
            #[cfg(feature = "native-cuda")]
            cuda_offload_policy: None,
            #[cfg(feature = "native-cuda")]
            cuda_memory_governor: Arc::new(governor.memory().clone()),
            #[cfg(feature = "native-cuda")]
            process_memory_manager: governor.process_memory_manager(),
            io: Some(&io),
            metadata_max_len: Some(64),
            key_sequence_lengths_policy: crate::decode::KeySequenceLengthsPolicy::Canonical,
            decode_precision: nxrt_session::DecodePrecision::Model,
            decode_batch: Some(1),
        },
    )?;
    assert_eq!(
        decoder
            .session
            .initializer_store()
            .retained_external_mappings()
            .count(),
        1,
        "actual Native loader must retain the external model file mapping"
    );
    assert_eq!(
        decoder.decode(&[1, 2, 3], 0)?,
        LogitsBatch::from_rows(
            vec![vec![3.], vec![4.], vec![5.]]
                .into_iter()
                .map(crate::LogitsRow::from_host_row)
                .collect()
        )
    );
    assert_eq!(
        decoder.decode(&[4], 3)?,
        LogitsBatch::from_rows(
            vec![vec![6.]]
                .into_iter()
                .map(crate::LogitsRow::from_host_row)
                .collect()
        )
    );
    assert_eq!(
        decoder.decode(&[7], 4)?,
        LogitsBatch::from_rows(
            vec![vec![9.]]
                .into_iter()
                .map(crate::LogitsRow::from_host_row)
                .collect()
        )
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[path = "native_plugin_arena_tests.rs"]
mod native_plugin_arena_tests;

#[path = "engine_controlflow_snapshot_tests.rs"]
mod engine_controlflow_snapshot_tests;

#[cfg(target_os = "macos")]
#[path = "native_plugin_constant_fusion_tests.rs"]
mod native_plugin_constant_fusion_tests;

#[path = "tests/generic_producer_context.rs"]
mod generic_producer_context;

#[test]
fn native_declared_int32_positions_keep_exact_coordinates_and_checked_bounds() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    let ids = graph.create_named_value("tokens", DataType::Int64, static_shape([1, 1]));
    let positions = graph.create_named_value("coordinates", DataType::Int32, static_shape([1, 1]));
    let logits = graph.create_named_value("scores", DataType::Float32, static_shape([1, 1]));
    graph.add_input(ids);
    graph.add_input(positions);
    let position_f32 =
        graph.create_named_value("position_f32", DataType::Float32, static_shape([1, 1]));
    let token_f32 = graph.create_named_value("token_f32", DataType::Float32, static_shape([1, 1]));
    insert_op(
        &mut graph,
        "Cast",
        vec![positions],
        position_f32,
        &[("to", Attribute::Int(1))],
    );
    insert_op(
        &mut graph,
        "Cast",
        vec![ids],
        token_f32,
        &[("to", Attribute::Int(1))],
    );
    insert_op(
        &mut graph,
        "Add",
        vec![position_f32, token_f32],
        logits,
        &[],
    );
    graph.add_output(logits);
    let past_len = graph.intern_symbol("position_test_past");
    let total_len = graph.intern_symbol("position_test_total");
    let past = graph.create_named_value(
        "owned_past",
        DataType::Float32,
        vec![1.into(), 1.into(), past_len.into(), 1.into()],
    );
    graph.add_input(past);
    let current =
        graph.create_named_value("position_kv", DataType::Float32, static_shape([1, 1, 1, 1]));
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![logits],
        current,
        &[("axes", Attribute::Ints(vec![1, 2]))],
    );
    let present = graph.create_named_value(
        "owned_present",
        DataType::Float32,
        vec![1.into(), 1.into(), total_len.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past, current],
        present,
        &[("axis", Attribute::Int(2))],
    );
    graph.add_output(present);
    let io = DecoderAbi {
        token_input: Some("tokens".into()),
        position_ids_input: Some("coordinates".into()),
        logits_output: Some("scores".into()),
        kv_inputs: Some(vec!["owned_past".into()]),
        kv_outputs: Some(vec!["owned_present".into()]),
        ..Default::default()
    };
    let mut session = NativeDecodeSession::from_session_with_cuda_options_and_io(
        session_from_graph(graph),
        NativeDecodeCudaOptions::default(),
        Some(&io),
        None,
    )
    .unwrap();
    let generated = session
        .build_step_positions(i32::MAX as usize, i32::MAX as usize + 1)
        .unwrap();
    assert_eq!(generated.dtype, DataType::Int32);
    assert_eq!(generated.as_bytes(), i32::MAX.to_le_bytes());
    let error = session
        .build_step_positions(i32::MAX as usize, i32::MAX as usize + 2)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("coordinates") && error.contains("2147483648"),
        "{error}"
    );
    let routed = Tensor::from_i64(&[1, 1], &[-7]).unwrap();
    let result = session.build_routed_positions(&routed, 1).unwrap();
    assert_eq!(result.dtype, DataType::Int32);
    assert_eq!(result.as_bytes(), (-7i32).to_le_bytes());
    let bad = Tensor::from_i64(&[1, 1], &[i64::from(i32::MAX) + 1]).unwrap();
    assert!(session.build_routed_positions(&bad, 1).is_err());
    let mut malformed = Tensor::from_i64(&[1, 1], &[7]).unwrap();
    malformed.shape = vec![1, 2];
    let error = format!(
        "{:#}",
        session.build_routed_positions(&malformed, 2).unwrap_err()
    );
    assert!(
        error.contains("coordinates")
            && error.contains("Int64")
            && error.contains("[1, 2]")
            && error.contains("requires 16 logical bytes")
            && error.contains("contains 8"),
        "{error}"
    );
    let bad = Tensor::from_i64(&[1, 1], &[i64::from(i32::MAX) + 1]).unwrap();
    assert!(
        session
            .decode_with_step_inputs(&[0], 0, &[("coordinates".into(), bad)])
            .is_err()
    );
    assert_eq!(session.current_len, 0);
    let actual = session
        .decode_with_step_inputs(
            &[0],
            0,
            &[(
                "coordinates".into(),
                Tensor::from_i64(&[1, 1], &[-7]).unwrap(),
            )],
        )
        .unwrap();
    assert_eq!(actual.last().unwrap(), [-7.0]);
    assert_eq!(session.decode(&[0], 1).unwrap().last().unwrap(), [1.0]);
}
