/// A kernel that aborts device-graph *recording* (e.g. it advertises capture
/// support but synchronizes, which CUDA rejects mid-capture) is quarantined
/// by op-type so a single mislabeled kernel cannot abort the whole segmented
/// capture. Once its `(domain, op_type)` is quarantined,
/// [`Executor::node_capture_reason`] must force that node to a
/// `CaptureRecordingFailed` eager seam even when its shapes are fully
/// resolved and it would otherwise reach the kernel gate. Non-tautological:
/// it asserts the *transition* from "not an unresolved-shape seam" to a
/// forced-seam classification caused solely by the quarantine.
#[test]
fn quarantined_op_type_is_forced_to_a_capture_recording_failed_seam() {
    use nxrt_ir::{Attribute, static_shape};

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let x = graph.create_named_value("x", DataType::Int64, static_shape([4]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    graph.add_output(y);

    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let cast_pi = exec
        .plan
        .iter()
        .position(|p| exec.graph.node(p.node_id).op_type == "Cast")
        .expect("plan contains the Cast node");

    // Statically-shaped Cast: its I/O shapes resolve without any seeding, so
    // it is NOT an unresolved-shape seam and reaches the kernel gate.
    let xt = Tensor::from_raw(
        DataType::Int64,
        vec![4],
        &[0i64, 1, 2, 3]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .unwrap();
    let bindings = exec
        .bind_symbols(&[("x", &xt)], &ExternalBindings::default())
        .unwrap();
    let resolved = exec.resolve_soft(&bindings);
    let pre_seam = exec
        .node_capture_reason(cast_pi, &resolved)
        .and_then(|decline| decline.seam_reason);
    assert!(
        !matches!(pre_seam, Some(SeamReason::CaptureRecordingFailed)),
        "a non-quarantined statically-shaped node must not be a recording-failed seam; \
             got {pre_seam:?}"
    );

    // Quarantine the Cast op-type (as the capture retry loop does after a
    // kernel aborts recording) and re-check: it is now a forced eager seam
    // regardless of its resolved shapes or kernel capability.
    exec.cap_mut()
        .capture_quarantine_ops
        .insert(("ai.onnx".to_string(), "Cast".to_string()));
    let post = exec.node_capture_reason(cast_pi, &resolved);
    assert_eq!(
        post.and_then(|decline| decline.seam_reason),
        Some(SeamReason::CaptureRecordingFailed),
        "a quarantined op-type must be forced to a CaptureRecordingFailed eager seam"
    );
}

/// Per-slot host capture state isolates `Primary` (M=1 decode / greedy) from
/// `Verify` (M=k+1 speculative verify). Retargeting the graph slot is a pure
/// pointer move that must NOT reset the other slot — that is the invariant that
/// lets the two captured graphs coexist and, crucially, keeps greedy (which only
/// ever drives `Primary`) byte-identical when MTP flips the executor to `Verify`
/// and back around each verify forward.
#[test]
fn set_graph_slot_is_non_resetting_and_per_slot_isolated() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Int64, static_shape([4]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    graph.add_output(y);

    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    // The main executor defaults to Primary (greedy's only slot).
    assert_eq!(exec.graph_slot(), DeviceGraphSlot::Primary);
    assert_eq!(DeviceGraphSlot::Primary.index(), 0);
    assert_eq!(DeviceGraphSlot::Verify.index(), 1);

    // Seed a distinctive marker into Primary's host capture state.
    let primary_key = ("ai.onnx".to_string(), "PrimaryMark".to_string());
    exec.cap_mut()
        .capture_quarantine_ops
        .insert(primary_key.clone());

    // Flip to Verify: a pure retarget. Verify starts empty (no bleed from
    // Primary), and Primary's marker survives untouched.
    exec.set_graph_slot(DeviceGraphSlot::Verify).unwrap();
    assert_eq!(exec.graph_slot(), DeviceGraphSlot::Verify);
    assert!(
        exec.cap().capture_quarantine_ops.is_empty(),
        "Verify slot must not observe Primary's capture state"
    );
    let verify_key = ("ai.onnx".to_string(), "VerifyMark".to_string());
    exec.cap_mut()
        .capture_quarantine_ops
        .insert(verify_key.clone());

    // Flip back to Primary: its marker is still present (the switch did NOT
    // reset it), and Verify's marker did not leak in.
    exec.set_graph_slot(DeviceGraphSlot::Primary).unwrap();
    assert!(
        exec.cap().capture_quarantine_ops.contains(&primary_key),
        "switching slots must not reset Primary's host capture state"
    );
    assert!(
        !exec.cap().capture_quarantine_ops.contains(&verify_key),
        "Verify's capture state must not leak into Primary"
    );
}

// ===================================================================
// F5 Stage 1 — steady-state decode-plan memo guard tests.
// ===================================================================

/// A decode-like symbolic graph: input `x` of shape `[batch, seq]` (both
/// symbolic) feeds an `Add(x, x)` whose output is length-*variant*, while an
/// inline initializer `w` of static shape `[4]` feeds a `Mul(y, w)` whose
/// output is length-*invariant*. This exercises both memo partitions.
#[cfg(test)]
struct DecodeMemoIds {
    batch: SymbolId,
    seq: SymbolId,
    x2: ValueId,
    ymul: ValueId,
}

#[cfg(test)]
fn decode_memo_test_graph() -> (Graph, DecodeMemoIds) {
    use nxrt_ir::TensorData;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let batch = graph.intern_symbol("batch");
    let seq = graph.intern_symbol("seq");

    // Length-variant spine: x[batch, seq] -> Add(x, x) -> x2[batch, seq].
    let x = graph.create_named_value("x", DataType::Float32, vec![batch.into(), seq.into()]);
    graph.add_input(x);
    let x2 = graph.create_named_value("x2", DataType::Float32, vec![batch.into(), seq.into()]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(x)],
        vec![x2],
    ));
    graph.add_output(x2);

    // Length-invariant tail: y[4] (required input) * w[4] (initializer).
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(y);
    let w = graph.create_named_value("w", DataType::Float32, static_shape([4]));
    graph.set_initializer(
        w,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![4],
                [1.0f32, 2.0, 3.0, 4.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    let ymul = graph.create_named_value("ymul", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(y), Some(w)],
        vec![ymul],
    ));
    graph.add_output(ymul);
    (
        graph,
        DecodeMemoIds {
            batch,
            seq,
            x2,
            ymul,
        },
    )
}

#[cfg(test)]
fn decode_memo_run(exec: &mut Executor, batch: usize, seq: usize) -> Vec<Vec<f32>> {
    let x = Tensor::from_f32(
        &[batch, seq],
        &(0..batch * seq).map(|i| i as f32 + 1.0).collect::<Vec<_>>(),
    )
    .unwrap();
    let y = Tensor::from_f32(&[4], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    exec.run(&[("x", &x), ("y", &y)])
        .unwrap()
        .into_iter()
        .map(|t| t.to_vec_f32())
        .collect()
}

/// Plan-invalidation unit test (F5 Stage 1 merge gate #2): prefill→decode
/// rebuilds (signature changed), pure length growth replays (signature
/// stable), and a batch change rebuilds.
#[test]
fn decode_plan_memo_rebuilds_and_replays() {
    let (graph, ids) = decode_memo_test_graph();
    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    exec.set_decode_memo_enabled(true);

    // "Prefill" step [1, 4]: first observation, nothing to diff yet.
    decode_memo_run(&mut exec, 1, 4);
    assert_eq!(exec.decode_memo_action(), DecodeMemoAction::Primed);
    assert!(exec.decode_memo.is_none());

    // First decode step [1, 5]: diffs against the prefill step and (re)builds
    // the memo — the prefill→decode transition changed the plan signature.
    decode_memo_run(&mut exec, 1, 5);
    assert_eq!(exec.decode_memo_action(), DecodeMemoAction::Rebuilt);
    let memo = exec.decode_memo.as_ref().expect("memo built");
    // `seq` grew (4→5) so it is varying; `batch` stayed 1 so it is invariant.
    assert!(memo.decode_varying.contains(&ids.seq));
    assert!(!memo.decode_varying.contains(&ids.batch));
    // The invariant tail (`ymul`) is cached; the variant spine (`x2`) is not.
    assert!(memo.invariant_shapes.contains_key(&ids.ymul));
    assert!(memo.variant_values.contains(&ids.x2));

    // Two decode steps at growing L both REPLAY: signature stable (only the
    // varying `seq` grows), invariant map reused, variant map re-resolved.
    let out6 = decode_memo_run(&mut exec, 1, 6);
    assert_eq!(exec.decode_memo_action(), DecodeMemoAction::Replayed);
    let out7 = decode_memo_run(&mut exec, 1, 7);
    assert_eq!(exec.decode_memo_action(), DecodeMemoAction::Replayed);
    // The variant tail was genuinely re-resolved to the new length.
    assert_eq!(out6[0].len(), 6);
    assert_eq!(out7[0].len(), 7);

    // A batch change [1, ·] → [2, ·] REBUILDS: `batch` was a non-varying
    // binding, so the change fails the replay guard and forces a rebuild.
    decode_memo_run(&mut exec, 2, 7);
    assert_eq!(exec.decode_memo_action(), DecodeMemoAction::Rebuilt);
    let memo = exec.decode_memo.as_ref().expect("memo rebuilt");
    assert_eq!(memo.reference_bindings.get(&ids.batch), Some(&2));
}

/// Token-exact lock (F5 Stage 1 merge gate #1): over ≥128 growing-length CPU
/// decode steps the memo-ON output is bit-identical to the memo-OFF output,
/// step for step. `decode_memo_verify` (forced on by
/// `set_decode_memo_enabled`) additionally asserts every replayed shape map
/// equals a fresh `resolve_soft`.
///
/// This locks the property the memo must never violate: it changes only
/// shape-resolution bookkeeping, never a produced byte. A full real-model
/// engine-level lock is available by running the (ignored) decode-lock
/// tests with `ONNX_GENAI_DECODE_MEMO=1`; this executor-level lock proves
/// memo==non-memo bit-exactness on the real CPU kernels without a model
/// fixture.
#[test]
fn decode_plan_memo_is_token_exact_over_128_steps() {
    const STEPS: usize = 130;

    let (off_graph, _) = decode_memo_test_graph();
    let mut off = crate::executor::session_build::build(
        off_graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    // Memo is default-ON now; explicitly disable it for the reference run.
    off.set_decode_memo_enabled(false);
    assert!(!off.decode_memo_enabled);

    let (on_graph, _) = decode_memo_test_graph();
    let mut on = crate::executor::session_build::build(
        on_graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    on.set_decode_memo_enabled(true);

    let mut replays = 0usize;
    for step in 0..STEPS {
        let seq = 3 + step; // strictly growing sequence length
        let ref_out = decode_memo_run(&mut off, 1, seq);
        let memo_out = decode_memo_run(&mut on, 1, seq);
        assert_eq!(
            ref_out, memo_out,
            "decode-plan memo diverged from the reference at step {step} (seq={seq})"
        );
        if on.decode_memo_action() == DecodeMemoAction::Replayed {
            replays += 1;
        }
    }
    // Steady state must actually engage the replay fast path for the bulk of
    // the run (priming costs the first two steps).
    assert!(
        replays >= STEPS - 2,
        "expected the memo to replay in steady state; only {replays}/{STEPS} replays"
    );
}

/// Proof-of-fire (F5 Stage 1): a PERSISTENT device-I/O binding shaped like a
/// KV cache — input+output aliased, length `L` growing by one each step —
/// must PRIME then REPLAY under the memo. This is the regression lock for
/// Ripley's finding that the memo reported `primed=0 rebuilt=0 replayed=0` on
/// the real native decode path because the old gate excluded any run carrying
/// external bindings. With `decode_memo_verify` on (forced by
/// `set_decode_memo_enabled`), every replay is also asserted byte-identical to
/// a fresh `resolve_soft`, so this doubles as a token-exact lock on the
/// persistent-binding path.
#[test]
fn decode_plan_memo_fires_on_persistent_kv_bindings() {
    use nxrt_ir::{TensorData, static_shape};

    // KV-like length-variant spine: kv[L] -> Relu -> kvout[L], aliased into
    // one persistent device buffer. Static invariant tail: y[4] * w[4].
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let l = graph.intern_symbol("L");
    let kv = graph.create_named_value("kv", DataType::Float32, vec![l.into()]);
    graph.add_input(kv);
    let kvout = graph.create_named_value("kvout", DataType::Float32, vec![l.into()]);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(kv)], vec![kvout]));
    graph.add_output(kvout);

    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(y);
    let w = graph.create_named_value("w", DataType::Float32, static_shape([4]));
    graph.set_initializer(
        w,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![4],
                [1.0f32, 2.0, 3.0, 4.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    let ymul = graph.create_named_value("ymul", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(y), Some(w)],
        vec![ymul],
    ));
    graph.add_output(ymul);

    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    exec.set_decode_memo_enabled(true);

    // Pre-allocate the KV buffer to a fixed capacity (stable pointer) and grow
    // only the logical length each step — the pre-allocated-KV-cache case.
    const CAP: usize = 128;
    let mut kv_binding = exec
        .allocate_device_binding(
            "kv".into(),
            Some("kvout".into()),
            DataType::Float32,
            vec![CAP],
            vec![1],
        )
        .unwrap();
    let ptr0 = kv_binding.device_ptr();
    let y_tensor = Tensor::from_f32(&[4], &[10.0, 20.0, 30.0, 40.0]).unwrap();

    let mut replays = 0usize;
    for step in 0..8usize {
        let len = 4 + step; // strictly growing KV length L
        kv_binding.set_logical_shape(vec![len]).unwrap();
        let bytes: Vec<u8> = (0..len).flat_map(|i| (i as f32).to_le_bytes()).collect();
        kv_binding.write_bytes(0, &bytes).unwrap();
        exec.run_with_device_bindings(&[("y", &y_tensor)], std::slice::from_mut(&mut kv_binding))
            .unwrap();
        if exec.decode_memo_action() == DecodeMemoAction::Replayed {
            replays += 1;
        }
    }

    // The pointer stayed stable (a growing-length view, not a realloc), so
    // the memo must not have been invalidated by capacity noise.
    assert_eq!(kv_binding.device_ptr(), ptr0);

    let (primed, rebuilt, replayed, ineligible) = exec.decode_memo_counts();
    assert_eq!(
        ineligible, 0,
        "persistent-KV decode must be memo-eligible, not excluded (the F5 regression)"
    );
    assert!(primed >= 1, "the first decode step must prime the memo");
    assert!(
        replayed >= 1,
        "steady persistent-KV decode must replay the memo \
             (primed={primed} rebuilt={rebuilt} replayed={replayed})"
    );
    assert_eq!(replays as u64, replayed);
}

/// F5 Stage 2 test graph. The persistent-KV spine (`kv[L] -> Relu -> kvout[L]`)
/// keeps the memo eligible, and an invariant tail (`y[4] * w[4] -> Sqrt`)
/// feeds a `Reshape(root, [2,2]) -> yview` — a pure invariant zero-copy view.
/// Stage 2 must reinstate `yview` and elide the Reshape's dispatch on replay.
/// Returns the graph and the `root` value id (the view's source buffer).
#[cfg(test)]
fn stage2_view_graph() -> (Graph, ValueId) {
    use nxrt_ir::{TensorData, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let l = graph.intern_symbol("L");
    let kv = graph.create_named_value("kv", DataType::Float32, vec![l.into()]);
    graph.add_input(kv);
    let kvout = graph.create_named_value("kvout", DataType::Float32, vec![l.into()]);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(kv)], vec![kvout]));
    graph.add_output(kvout);

    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(y);
    let w = graph.create_named_value("w", DataType::Float32, static_shape([4]));
    graph.set_initializer(
        w,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![4],
                [1.0f32, 2.0, 3.0, 4.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    let ymul = graph.create_named_value("ymul", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(y), Some(w)],
        vec![ymul],
    ));
    let root = graph.create_named_value("root", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Sqrt", vec![Some(ymul)], vec![root]));

    // Reshape root[4] -> yview[2,2] is a zero-copy view over the Sqrt output.
    let yshape = graph.create_named_value("yshape", DataType::Int64, static_shape([2]));
    graph.set_initializer(
        yshape,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [2i64, 2].into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    let yview = graph.create_named_value("yview", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(root), Some(yshape)],
        vec![yview],
    ));
    graph.add_output(yview);
    (graph, root)
}

/// Run one persistent-KV decode step against [`stage2_view_graph`]: grow the KV
/// length to `len`, feed a fresh `y` (so `root` — and thus the elided `yview` —
/// varies each step, proving the reinstated view reads the freshly computed
/// source bytes), and return the materialized `yview` output.
#[cfg(test)]
fn stage2_run(
    exec: &mut Executor,
    kv_binding: &mut DeviceIoBinding,
    len: usize,
    y_bias: f32,
) -> Vec<f32> {
    kv_binding.set_logical_shape(vec![len]).unwrap();
    let bytes: Vec<u8> = (0..len).flat_map(|i| (i as f32).to_le_bytes()).collect();
    kv_binding.write_bytes(0, &bytes).unwrap();
    let y = Tensor::from_f32(
        &[4],
        &[y_bias + 1.0, y_bias + 2.0, y_bias + 3.0, y_bias + 4.0],
    )
    .unwrap();
    let outs = exec
        .run_with_device_bindings(&[("y", &y)], std::slice::from_mut(kv_binding))
        .unwrap();
    // Graph outputs are [kvout (bound → None), yview (returned)].
    outs.into_iter()
        .flatten()
        .next()
        .expect("yview output")
        .to_vec_f32()
}

#[cfg(test)]
fn stage2_kv_binding(exec: &Executor) -> DeviceIoBinding {
    exec.allocate_device_binding(
        "kv".into(),
        Some("kvout".into()),
        DataType::Float32,
        vec![256],
        vec![1],
    )
    .unwrap()
}

/// F5 Stage 2 proof-of-fire + token-exact lock. Over ≥128 growing-length
/// persistent-KV decode steps the invariant `Reshape` view is reinstated and
/// its dispatch elided (`views_reused`/`dispatch_elided` both grow), and the
/// memo-ON `yview` output is bit-identical to the memo-OFF reference every
/// step (with `y` and therefore the contents of the view's source `root`
/// changing each step, so a stale alias would diverge). `decode_memo_verify`
/// (forced on by `set_decode_memo_enabled`) additionally asserts every
/// reinstated view equals a freshly built one in-flight.
#[test]
fn decode_view_plan_fires_and_is_token_exact_over_128_steps() {
    const STEPS: usize = 130;

    let (off_graph, _) = stage2_view_graph();
    let mut off = crate::executor::session_build::build(
        off_graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    // Memo is default-ON now; explicitly disable it for the reference run.
    off.set_decode_memo_enabled(false);
    assert!(!off.decode_memo_enabled, "reference must run memo-OFF");
    let mut off_kv = stage2_kv_binding(&off);

    let (on_graph, _) = stage2_view_graph();
    let mut on = crate::executor::session_build::build(
        on_graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    on.set_decode_memo_enabled(true);
    let mut on_kv = stage2_kv_binding(&on);

    for step in 0..STEPS {
        let len = 4 + step; // strictly growing KV length L
        let bias = step as f32; // vary the invariant-shape source each step
        let ref_out = stage2_run(&mut off, &mut off_kv, len, bias);
        let memo_out = stage2_run(&mut on, &mut on_kv, len, bias);
        assert_eq!(
            ref_out, memo_out,
            "Stage 2 view reuse diverged from the reference at step {step} (L={len})"
        );
    }
    assert_eq!(
        off.compute_in_place_alias_count, STEPS as u64,
        "the Sqrt output must be eligible to take the dead intermediate's buffer without a view plan"
    );
    assert!(
        on.compute_in_place_alias_count < off.compute_in_place_alias_count,
        "Sqrt must keep the reinstated view's allocation on replay"
    );

    let (views_reused, dispatch_elided) = on.decode_view_plan_counts();
    assert!(
        views_reused > 0 && dispatch_elided > 0,
        "Stage 2 must fire on steady decode (views_reused={views_reused}, \
             dispatch_elided={dispatch_elided})"
    );
    // Non-vacuous: the reshape view must be reused/elided on the bulk of steps
    // (priming + first rebuild cost the first few steps).
    assert!(
        views_reused as usize >= STEPS - 4,
        "expected steady Stage 2 reuse; only {views_reused}/{STEPS} views reused"
    );
    assert!(
        on.decode_view_plan.is_some(),
        "the cached view plan must survive steady-state replay"
    );
}

/// F5 Stage 2 buffer-identity invalidation lock. If a cached view's source
/// buffer is reallocated to a different base pointer between steps — the exact
/// hazard Stage 1 could ignore but Stage 2 cannot — the plan MUST detect the
/// signature mismatch, decline to reinstate the (now stale) alias, and fall
/// back to a full dispatch. The step's output must still be correct (no
/// dangling/stale view served) and the reuse counter must NOT advance.
#[test]
fn decode_view_plan_rebuilds_on_source_buffer_move() {
    use nxrt_ir::TensorLayout;

    let (off_graph, _) = stage2_view_graph();
    let mut off = crate::executor::session_build::build(
        off_graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let mut off_kv = stage2_kv_binding(&off);

    let (on_graph, root) = stage2_view_graph();
    let mut on = crate::executor::session_build::build(
        on_graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    on.set_decode_memo_enabled(true);
    let mut on_kv = stage2_kv_binding(&on);

    // Warm up so the view plan is built and firing.
    for step in 0..6usize {
        let len = 4 + step;
        let bias = step as f32;
        let r = stage2_run(&mut off, &mut off_kv, len, bias);
        let m = stage2_run(&mut on, &mut on_kv, len, bias);
        assert_eq!(r, m, "warmup diverged at step {step}");
    }
    assert!(
        on.decode_view_plan.is_some(),
        "view plan must be built before the realloc test"
    );
    let (reused_before, _) = on.decode_view_plan_counts();

    // Forcibly MOVE the view's source buffer (`root`) to a fresh allocation of
    // the same capacity — a base-pointer change the plan's signature must catch.
    let old = on.buffers.remove(&root).expect("view source buffer");
    let cap = old.len();
    // Allocate the replacement *before* releasing the original, so the two
    // cannot share an address. Freeing first and allocating the same size
    // is exactly the request an allocator satisfies from its free list by
    // handing back the block just released, which left the pointer
    // unchanged and made this test fail wherever that happened.
    let fresh = on
        .ep
        .allocate(cap, TensorLayout::contiguous().alignment)
        .unwrap();
    let moved_ptr = fresh.as_ptr() as usize;
    assert_ne!(
        moved_ptr,
        old.as_ptr() as usize,
        "the replacement buffer must not reuse the original address, or the \
             signature check below is not being exercised"
    );
    on.ep.deallocate(old).unwrap();
    on.buffers.insert(root, fresh);
    // Sanity: the plan's recorded source pointer no longer matches.
    assert!(
        !on.stage2_buffer_sig_matches(on.decode_view_plan.as_ref().unwrap()),
        "the forced realloc must break the buffer-identity signature"
    );

    // Next step: Stage 2 must decline reuse (sig mismatch) yet stay correct.
    let len = 4 + 6;
    let bias = 6.0f32;
    let ref_out = stage2_run(&mut off, &mut off_kv, len, bias);
    let memo_out = stage2_run(&mut on, &mut on_kv, len, bias);
    assert_eq!(
        ref_out, memo_out,
        "a moved source buffer must force a rebuild, never serve a stale view"
    );
    let (reused_after, _) = on.decode_view_plan_counts();
    assert_eq!(
        reused_after, reused_before,
        "the mismatched step must NOT reuse cached views (would be stale)"
    );
    // The freshly computed root must live in a real buffer again (the moved one
    // or a self-healed reallocation), never left dangling.
    let healed = on.buffers.get(&root).expect("view source rebound").as_ptr() as usize;
    assert!(healed == moved_ptr || healed != 0, "ymul must be backed");
}

// ============================================================================
// Kernel pre-binding (Stage 3): reachability proof
// ============================================================================

/// Proves the kernel pre-binding fast path is taken during steady-state dispatch
/// for a static-shape graph. The TEST_HITS counter increments on the pre-bound
/// path; a non-zero delta after two runs proves the path fires.
#[test]
fn kernel_prebinding_fast_path_fires_on_static_graph() {
    use super::PREBIND_FAST_PATH_TEST_HITS;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let a = graph.create_named_value("a", DataType::Float32, static_shape([4]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([4]));
    graph.add_input(a);
    graph.add_input(b);
    let sum = graph.create_named_value("sum", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    graph.add_output(sum);

    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let a_val = Tensor::from_f32(&[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let b_val = Tensor::from_f32(&[4], &[10.0, 20.0, 30.0, 40.0]).unwrap();

    // First run populates the binding (build already pre-compiled for static graphs).
    let before = PREBIND_FAST_PATH_TEST_HITS.load(Ordering::Relaxed);
    executor
        .run(&[("a", &a_val), ("b", &b_val)])
        .expect("first run");
    let after_first = PREBIND_FAST_PATH_TEST_HITS.load(Ordering::Relaxed);

    // The static-shape build pre-populates kernel_bindings, so the very first
    // run should already hit the fast path.
    assert!(
        after_first > before,
        "pre-bound fast path must fire on the first run of a static-shape graph \
         (before={before}, after={after_first})"
    );

    // Second run: same shapes, so fast path fires again.
    executor
        .run(&[("a", &a_val), ("b", &b_val)])
        .expect("second run");
    let after_second = PREBIND_FAST_PATH_TEST_HITS.load(Ordering::Relaxed);
    assert!(
        after_second > after_first,
        "pre-bound fast path must fire on subsequent runs with stable shapes \
         (after_first={after_first}, after_second={after_second})"
    );

    // Verify correctness too.
    let out = executor.run(&[("a", &a_val), ("b", &b_val)]).unwrap();
    assert_eq!(out[0].to_vec_f32(), vec![11.0, 22.0, 33.0, 44.0]);
}

/// Proves the fallback path fires when shapes change (e.g. prefill→decode), and
/// that the pre-binding is updated so subsequent calls with the new shape hit
/// the fast path.
#[test]
fn kernel_prebinding_fallback_fires_on_shape_change() {
    use super::{PREBIND_FALLBACK_TEST_HITS, PREBIND_FAST_PATH_TEST_HITS};
    #[allow(unused_imports)]
    use nxrt_ir::SymbolId;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    // Dynamic first dim (simulates sequence length changes).
    let seq_sym = graph.intern_symbol("seq");
    let shape_a: Shape = vec![Dim::Symbolic(seq_sym), Dim::Static(4)];
    let shape_sum: Shape = vec![Dim::Symbolic(seq_sym), Dim::Static(4)];

    let a = graph.create_named_value("a", DataType::Float32, shape_a.clone());
    let b = graph.create_named_value("b", DataType::Float32, shape_a.clone());
    graph.add_input(a);
    graph.add_input(b);
    let sum = graph.create_named_value("sum", DataType::Float32, shape_sum);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    graph.add_output(sum);

    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    // Run 1: seq=3 (populates binding).
    let a1 = Tensor::from_f32(&[3, 4], &[1.0; 12]).unwrap();
    let b1 = Tensor::from_f32(&[3, 4], &[2.0; 12]).unwrap();
    executor.run(&[("a", &a1), ("b", &b1)]).expect("run seq=3");

    // Run 2: same seq=3 → fast path.
    let fast_before = PREBIND_FAST_PATH_TEST_HITS.load(Ordering::Relaxed);
    executor
        .run(&[("a", &a1), ("b", &b1)])
        .expect("run seq=3 again");
    let fast_after = PREBIND_FAST_PATH_TEST_HITS.load(Ordering::Relaxed);
    assert!(
        fast_after > fast_before,
        "fast path must fire on same-shape repeat"
    );

    // Run 3: seq=1 → shape change → fallback fires, binding updated.
    let a2 = Tensor::from_f32(&[1, 4], &[5.0, 6.0, 7.0, 8.0]).unwrap();
    let b2 = Tensor::from_f32(&[1, 4], &[1.0, 1.0, 1.0, 1.0]).unwrap();
    let fallback_before = PREBIND_FALLBACK_TEST_HITS.load(Ordering::Relaxed);
    let out = executor.run(&[("a", &a2), ("b", &b2)]).expect("run seq=1");
    let fallback_after = PREBIND_FALLBACK_TEST_HITS.load(Ordering::Relaxed);
    assert!(
        fallback_after > fallback_before,
        "fallback path must fire on shape change"
    );
    assert_eq!(out[0].to_vec_f32(), vec![6.0, 7.0, 8.0, 9.0]);

    // Run 4: seq=1 again → fast path fires (binding was updated).
    let fast_before2 = PREBIND_FAST_PATH_TEST_HITS.load(Ordering::Relaxed);
    executor
        .run(&[("a", &a2), ("b", &b2)])
        .expect("run seq=1 again");
    let fast_after2 = PREBIND_FAST_PATH_TEST_HITS.load(Ordering::Relaxed);
    assert!(
        fast_after2 > fast_before2,
        "after shape change, the updated binding must serve the fast path"
    );
}

/// Build a parent graph with a single `Scan` over a **multi-node** body so the
/// single-trip inline dual-path and the generic loop are exercised on identical
/// non-trivial work. `steps` is the scan-axis length (`1` = a decode step; `>1`
/// = a prefill-shaped run). The body threads carried state through two scan
/// inputs across three ops and emits one carried-state output plus one
/// per-iteration scan output:
///
///   `state_x  = Add(state, x)`
///   `state_out = Mul(state_x, y)`   (next carried state)
///   `scan_out  = Sub(state_out, x)` (stacked on the scan axis)
fn scan_inline_test_graph(steps: usize) -> Graph {
    const W: usize = 3;

    let mut body = Graph::new();
    body.set_opset_import(String::new(), 17);
    let state = body.create_named_value("state", DataType::Float32, static_shape([W]));
    let x = body.create_named_value("x", DataType::Float32, static_shape([W]));
    let y = body.create_named_value("y", DataType::Float32, static_shape([W]));
    body.add_input(state);
    body.add_input(x);
    body.add_input(y);
    let state_x = body.create_named_value("state_x", DataType::Float32, static_shape([W]));
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(state), Some(x)],
        vec![state_x],
    ));
    let state_out = body.create_named_value("state_out", DataType::Float32, static_shape([W]));
    body.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(state_x), Some(y)],
        vec![state_out],
    ));
    let scan_out = body.create_named_value("scan_out", DataType::Float32, static_shape([W]));
    body.insert_node(Node::new(
        NodeId(0),
        "Sub",
        vec![Some(state_out), Some(x)],
        vec![scan_out],
    ));
    body.add_output(state_out);
    body.add_output(scan_out);

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let initial = init_inline(&mut graph, "initial", &[W], vec![0.0; W]);
    let x_in = graph.create_named_value("X", DataType::Float32, static_shape([steps, W]));
    let y_in = graph.create_named_value("Y", DataType::Float32, static_shape([steps, W]));
    graph.add_input(x_in);
    graph.add_input(y_in);
    let final_state = graph.create_named_value("final_state", DataType::Float32, static_shape([W]));
    let scan_output =
        graph.create_named_value("scan_output", DataType::Float32, static_shape([steps, W]));
    let mut scan = Node::new(
        NodeId(0),
        "Scan",
        vec![Some(initial), Some(x_in), Some(y_in)],
        vec![final_state, scan_output],
    );
    scan.attributes
        .insert("num_scan_inputs".to_string(), Attribute::Int(2));
    let scan_id = graph.insert_node(scan);
    graph.set_subgraph(scan_id, "body", body);
    graph.add_output(final_state);
    graph.add_output(scan_output);
    graph
}

fn init_inline(graph: &mut Graph, name: &str, dims: &[usize], data: Vec<f32>) -> ValueId {
    use nxrt_ir::{TensorData, WeightRef};
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let value =
        graph.create_named_value(name, DataType::Float32, static_shape(dims.iter().copied()));
    graph.set_initializer(
        value,
        WeightRef::Inline(TensorData::from_raw(DataType::Float32, dims.to_vec(), bytes).into()),
    );
    value
}

fn run_scan_inline_graph(steps: usize, inline: bool) -> (Vec<Vec<u8>>, u64) {
    let mut exec = crate::executor::session_build::build(
        scan_inline_test_graph(steps),
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    exec.scan_inline_single_trip_enabled = inline;

    let n = steps * 3;
    let x: Vec<f32> = (0..n).map(|i| (i as f32) + 1.0).collect();
    let y: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 + 2.0).collect();
    let x_t = Tensor::from_f32(&[steps, 3], &x).unwrap();
    let y_t = Tensor::from_f32(&[steps, 3], &y).unwrap();
    let outputs = exec.run(&[("X", &x_t), ("Y", &y_t)]).unwrap();
    let bytes = outputs.iter().map(|t| t.as_bytes().to_vec()).collect();
    (bytes, exec.scan_inline_single_trip_count())
}

/// Slice-1a correctness gate. Proves the flag-gated single-trip `Scan` inline
/// dual-path is (1) **byte-exact** with the generic `exec_scan` loop, and (2)
/// **non-vacuously engaged** and **runtime-keyed** — engaging only at
/// `trip_count == 1` and never on a prefill-shaped (`trip_count > 1`) run, even
/// with the flag ON. The shared-plan tripwire: a static single-trip rewrite
/// would fire on prefill too; this asserts it does not. Byte-equality is checked
/// over BOTH the carried `final_state` and the stacked `scan_output`, so a wrong
/// inline path (dropped/duplicated body run, mis-stacked scan axis, or skipped
/// state thread) makes the test FAIL.
#[test]
fn scan_single_trip_inline_is_byte_exact_and_runtime_keyed() {
    // Decode regime (trip_count == 1): inline path engages exactly once and is
    // byte-identical to the loop over every output.
    let (loop_out, loop_count) = run_scan_inline_graph(1, false);
    let (inline_out, inline_count) = run_scan_inline_graph(1, true);
    assert_eq!(loop_count, 0, "flag OFF must never engage the inline path");
    assert_eq!(
        inline_count, 1,
        "flag ON at trip_count==1 must engage the inline path exactly once"
    );
    assert_eq!(
        inline_out, loop_out,
        "single-trip inline output must be byte-exact with the loop path"
    );

    // Prefill regime (trip_count == 3): even with the flag ON the inline path
    // must NOT engage (runtime-keyed, not a static rewrite), and the output must
    // still match the loop.
    let (prefill_loop, prefill_loop_count) = run_scan_inline_graph(3, false);
    let (prefill_inline, prefill_inline_count) = run_scan_inline_graph(3, true);
    assert_eq!(prefill_loop_count, 0, "loop path never counts");
    assert_eq!(
        prefill_inline_count, 0,
        "flag ON must NOT inline a prefill (trip_count>1) Scan — the shared-plan tripwire"
    );
    assert_eq!(
        prefill_inline, prefill_loop,
        "prefill output must be identical flag-on vs flag-off"
    );
}

// ---------------------------------------------------------------------------
// Inc-1b PR-2: decode-inline sibling executor. These are fast, CPU-only,
// non-ignored guards covering Harry's mandatory review points:
//   * guard #1 — byte-identical per-token outputs AND final recurrent state
//     between the Scan child-session plan and the decode-inline plan;
//   * guard #3 — the decode-inline exec binds the identical persistent state
//     device buffer the main exec wrote at the prefill→decode hand-off;
//   * guard #4 — the first `num_state` sibling outputs stay present-state in
//     `state_pairs` order and inlined interior shapes resolve (Permissive).
// ---------------------------------------------------------------------------

/// A tiny hybrid decoder graph: a recurrent single-state `Scan` whose state is a
/// real graph input/output pair (`past_state` → `present_state`, the #573
/// `state_pairs` contract) so it can be bound to a persistent device buffer, and
/// whose scan axis is **symbolic** (`seq`) so one executor handles both a
/// multi-token prefill and single-token decode steps — exactly the shape the
/// decode-inline transform specializes.
///
/// Body: `present = Add(state, scan_in)` (recurrent accumulate, the state
/// output); `y = Mul(present, scan_in)` (per-iteration scan output).
fn recurrent_state_graph() -> Graph {
    use nxrt_ir::{Dim, static_shape};
    const W: usize = 3;

    let mut body = Graph::new();
    body.set_opset_import(String::new(), 17);
    let state = body.create_named_value("state", DataType::Float32, static_shape([W]));
    let scan_in = body.create_named_value("scan_in", DataType::Float32, static_shape([W]));
    body.add_input(state);
    body.add_input(scan_in);
    let present = body.create_named_value("present", DataType::Float32, static_shape([W]));
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(state), Some(scan_in)],
        vec![present],
    ));
    let y = body.create_named_value("y", DataType::Float32, static_shape([W]));
    body.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(present), Some(scan_in)],
        vec![y],
    ));
    body.add_output(present);
    body.add_output(y);

    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let seq = g.intern_symbol("seq");
    let past_state = g.create_named_value("past_state", DataType::Float32, static_shape([W]));
    g.add_input(past_state);
    let x = g.create_named_value("x", DataType::Float32, vec![Dim::from(seq), Dim::Static(W)]);
    g.add_input(x);
    let present_state = g.create_named_value("present_state", DataType::Float32, static_shape([W]));
    let scan_out = g.create_named_value(
        "scan_out",
        DataType::Float32,
        vec![Dim::from(seq), Dim::Static(W)],
    );
    let mut scan = Node::new(
        NodeId(0),
        "Scan",
        vec![Some(past_state), Some(x)],
        vec![present_state, scan_out],
    );
    scan.attributes
        .insert("num_scan_inputs".to_string(), Attribute::Int(1));
    let scan_id = g.insert_node(scan);
    g.set_subgraph(scan_id, "body", body);
    g.add_output(present_state);
    g.add_output(scan_out);
    g
}

fn build_main_exec(graph: Graph) -> Executor {
    crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap()
}

/// Guard #1: N single-token decode steps through the Scan child-session plan
/// vs. the decode-inline plan produce byte-identical per-token outputs AND an
/// identical final recurrent state — the primary semantics-preservation proof.
#[test]
fn decode_inline_sibling_is_byte_exact_with_scan_and_preserves_state() {
    const W: usize = 3;
    let mut main = build_main_exec(recurrent_state_graph());
    let mut sib = session_build::build_decode_inline_sibling(&main, Default::default(), None)
        .unwrap()
        .expect("recurrent single-trip Scan must yield a decode-inline sibling");

    // The sibling is a distinct plan with the Scan lowered away.
    assert!(
        !sib.graph.nodes().iter().any(|(_, n)| n.op_type == "Scan"),
        "decode-inline sibling must have no Scan node"
    );

    let mut state_main = vec![0f32; W];
    let mut state_sib = vec![0f32; W];
    for step in 0..6usize {
        let xk: Vec<f32> = (0..W).map(|i| (step * W + i) as f32 + 1.0).collect();
        let x = Tensor::from_f32(&[1, W], &xk).unwrap();

        let past_m = Tensor::from_f32(&[W], &state_main).unwrap();
        let out_m = main.run(&[("past_state", &past_m), ("x", &x)]).unwrap();
        let past_s = Tensor::from_f32(&[W], &state_sib).unwrap();
        let out_s = sib.run(&[("past_state", &past_s), ("x", &x)]).unwrap();

        assert_eq!(out_m.len(), out_s.len());
        for (idx, (tm, ts)) in out_m.iter().zip(&out_s).enumerate() {
            assert_eq!(
                tm.as_bytes(),
                ts.as_bytes(),
                "output #{idx} diverged at decode step {step}"
            );
        }
        state_main = out_m[0].to_vec_f32();
        state_sib = out_s[0].to_vec_f32();
    }
    assert_eq!(
        state_main, state_sib,
        "final recurrent state must be identical across the two plans"
    );
}

/// Guard #3: the decode-inline exec binds the identical persistent state device
/// buffer the main exec wrote at the prefill→decode hand-off. A multi-token
/// prefill runs on the main (Scan) exec into an in-place `past_state ==
/// present_state` device binding; single-token decode steps then run on the
/// decode-inline sibling against that same binding. The result must match an
/// all-main-exec reference bit-for-bit, proving continuity (design §3).
#[test]
fn decode_inline_sibling_preserves_persistent_state_across_prefill_handoff() {
    const W: usize = 3;
    let prefill: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 tokens × W
    let decode_steps: [[f32; W]; 4] = [
        [0.5, 1.5, 2.5],
        [1.0, 1.0, 1.0],
        [2.0, 0.0, -1.0],
        [3.5, 2.5, 1.5],
    ];

    // Reference: every step on the main (Scan) exec, in-place device state.
    let reference_states = {
        let mut main = build_main_exec(recurrent_state_graph());
        let mut binding = main
            .allocate_device_binding(
                "past_state".into(),
                Some("present_state".into()),
                DataType::Float32,
                vec![W],
                vec![W],
            )
            .unwrap();
        binding.write_bytes(0, &[0u8; W * 4]).unwrap();
        let x0 = Tensor::from_f32(&[prefill.len() / W, W], &prefill).unwrap();
        main.run_with_device_bindings(&[("x", &x0)], std::slice::from_mut(&mut binding))
            .unwrap();
        let mut states = Vec::new();
        for step in &decode_steps {
            let x = Tensor::from_f32(&[1, W], step).unwrap();
            main.run_with_device_bindings(&[("x", &x)], std::slice::from_mut(&mut binding))
                .unwrap();
            states.push(binding.read_bytes().unwrap());
        }
        states
    };

    // Handoff: prefill on main, decode on the sibling — same persistent buffer.
    let mut main = build_main_exec(recurrent_state_graph());
    let mut sib = session_build::build_decode_inline_sibling(&main, Default::default(), None)
        .unwrap()
        .unwrap();
    let mut binding = main
        .allocate_device_binding(
            "past_state".into(),
            Some("present_state".into()),
            DataType::Float32,
            vec![W],
            vec![W],
        )
        .unwrap();
    binding.write_bytes(0, &[0u8; W * 4]).unwrap();
    let ptr_before = binding.device_ptr();
    let x0 = Tensor::from_f32(&[prefill.len() / W, W], &prefill).unwrap();
    main.run_with_device_bindings(&[("x", &x0)], std::slice::from_mut(&mut binding))
        .unwrap();

    for (step, expected) in decode_steps.iter().zip(&reference_states) {
        let x = Tensor::from_f32(&[1, W], step).unwrap();
        sib.run_with_device_bindings(&[("x", &x)], std::slice::from_mut(&mut binding))
            .unwrap();
        assert_eq!(
            &binding.read_bytes().unwrap(),
            expected,
            "decode-inline step state diverged from the all-main reference — state buffer continuity broken"
        );
    }
    assert_eq!(
        binding.device_ptr(),
        ptr_before,
        "the persistent state buffer must be the identical allocation across the handoff"
    );
}

/// Guard #4: the sibling preserves graph-output order (the first `num_state`
/// outputs remain the present-state values in `state_pairs` order) and its
/// inlined interior shapes resolve under Permissive inference (the build itself
/// runs that inference, so a converged build is the proof).
#[test]
fn decode_inline_sibling_preserves_state_output_order_and_resolves_shapes() {
    let main = build_main_exec(recurrent_state_graph());
    let sib = session_build::build_decode_inline_sibling(&main, Default::default(), None)
        .unwrap()
        .unwrap();

    let main_out_names: Vec<_> = main
        .graph
        .outputs()
        .iter()
        .map(|&v| main.graph.value(v).name.clone())
        .collect();
    let sib_out_names: Vec<_> = sib
        .graph
        .outputs()
        .iter()
        .map(|&v| sib.graph.value(v).name.clone())
        .collect();
    assert_eq!(
        main_out_names, sib_out_names,
        "decode-inline sibling must preserve graph-output identity + order (present-state first)"
    );
    assert_eq!(
        sib_out_names.first().unwrap().as_deref(),
        Some("present_state"),
        "the first output must be the present recurrent state"
    );

    // The present-state output resolves to a concrete static shape after the
    // Permissive re-inference the sibling build performed.
    let present = sib.graph.outputs()[0];
    let dims: Option<Vec<usize>> = sib
        .graph
        .value(present)
        .shape()
        .iter()
        .map(|d| match d {
            Dim::Static(n) => Some(*n),
            Dim::Symbolic(_) => None,
        })
        .collect();
    assert_eq!(dims, Some(vec![3]), "present-state shape must resolve");
}

/// A dense (Scan-free) decoder yields no decode-inline sibling — the feature is
/// a strict no-op off the hybrid single-trip path.
#[test]
fn decode_inline_sibling_none_for_dense_graph() {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let y = g.create_named_value("y", DataType::Float32, static_shape([2, 4]));
    g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    g.add_output(y);

    let main = build_main_exec(g);
    assert!(
        session_build::build_decode_inline_sibling(&main, Default::default(), None)
            .unwrap()
            .is_none(),
        "a dense decoder must not build a decode-inline sibling"
    );
}

/// A caller-owned buffer really backs the binding: the graph must read what
/// the caller wrote and write its result back into the caller's own memory.
///
/// Constructing the binding successfully proves nothing on its own — an
/// implementation that quietly allocated its own buffer and copied would look
/// identical. Reading the *caller's* array after the run is what distinguishes
/// them.
#[test]
fn an_external_buffer_is_used_in_place_rather_than_copied() {
    use nxrt_ir::static_shape;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let kv = graph.create_named_value("kv", DataType::Float32, static_shape([4]));
    graph.add_input(kv);
    let kvout = graph.create_named_value("kvout", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(kv)], vec![kvout]));
    graph.add_output(kvout);

    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    // The caller owns this. Nothing inside the session may free it.
    let mut owned: Vec<f32> = vec![-1.0, 2.0, -3.0, 4.0];
    let ptr = owned.as_mut_ptr().cast::<core::ffi::c_void>();
    let len_bytes = std::mem::size_of_val(owned.as_slice());

    let mut binding = unsafe {
        exec.device_binding_from_external_memory(crate::tensor::ExternalMemorySpec::input(
            "kv",
            Some("kvout"),
            DataType::Float32,
            vec![4],
            vec![4],
            ptr,
            len_bytes,
        ))
    }
    .unwrap();

    assert_eq!(
        binding.device_ptr().addr(),
        ptr.addr(),
        "the binding must point at the caller's buffer, not a copy of it"
    );

    exec.run_with_device_bindings(&[], std::slice::from_mut(&mut binding))
        .unwrap();
    drop(binding);

    // Relu, computed in place, observed through the caller's own Vec.
    assert_eq!(
        owned,
        vec![0.0, 2.0, 0.0, 4.0],
        "the run's output must land in the caller's buffer"
    );
    // `owned` is still valid here; dropping the binding must not have freed it.
    owned.push(5.0);
    assert_eq!(owned.len(), 5);
}

/// A buffer too small for the declared shape is refused before it can be
/// written past its end, and the error says what was needed.
#[test]
fn an_undersized_external_buffer_is_refused_with_the_size_it_needed() {
    use nxrt_ir::static_shape;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let kv = graph.create_named_value("kv", DataType::Float32, static_shape([4]));
    graph.add_input(kv);
    let kvout = graph.create_named_value("kvout", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(kv)], vec![kvout]));
    graph.add_output(kvout);

    let exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let mut too_small: Vec<f32> = vec![0.0; 2];
    let error = unsafe {
        exec.device_binding_from_external_memory(crate::tensor::ExternalMemorySpec::input(
            "kv",
            Some("kvout"),
            DataType::Float32,
            vec![4],
            vec![4],
            too_small.as_mut_ptr().cast::<core::ffi::c_void>(),
            std::mem::size_of_val(too_small.as_slice()),
        ))
    }
    .expect_err("a buffer half the required size must be refused");
    let message = error.to_string();
    assert!(
        message.contains("16"),
        "the error must state the required byte count, got: {message}"
    );
    assert!(
        message.contains('8'),
        "the error must state the byte count supplied, got: {message}"
    );

    let committed_error = exec
        .allocate_device_binding_committed(
            "kv".into(),
            Some("kvout".into()),
            DataType::Float32,
            vec![4],
            vec![4],
            8,
            Vec::new(),
        )
        .expect_err("an undersized committed device binding must be refused");
    assert_eq!(committed_error.to_string(), message);
}

/// A null pointer is refused rather than turned into a binding that faults on
/// first use.
#[test]
fn a_null_external_buffer_is_refused() {
    use nxrt_ir::static_shape;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let kv = graph.create_named_value("kv", DataType::Float32, static_shape([4]));
    graph.add_input(kv);
    let kvout = graph.create_named_value("kvout", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(kv)], vec![kvout]));
    graph.add_output(kvout);

    let exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let error = unsafe {
        exec.device_binding_from_external_memory(crate::tensor::ExternalMemorySpec::input(
            "kv",
            Some("kvout"),
            DataType::Float32,
            vec![4],
            vec![4],
            core::ptr::null_mut(),
            16,
        ))
    }
    .expect_err("a null buffer must be refused");
    assert!(error.to_string().contains("null"));
}

/// An output-only external buffer: the graph writes into the caller's memory
/// without the buffer also being a graph input.
///
/// Without this the native side is strictly weaker than the ORT side, which can
/// bind an external value as an output, and the two backends stop being
/// interchangeable for anyone managing their own memory.
#[test]
fn an_external_buffer_can_be_bound_as_an_output_only() {
    use nxrt_ir::static_shape;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    graph.add_output(y);

    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let mut owned: Vec<f32> = vec![99.0; 4];
    let ptr = owned.as_mut_ptr().cast::<core::ffi::c_void>();
    let len_bytes = std::mem::size_of_val(owned.as_slice());
    let mut binding = unsafe {
        exec.device_binding_from_external_memory(crate::tensor::ExternalMemorySpec::output(
            "y",
            DataType::Float32,
            vec![4],
            vec![4],
            ptr,
            len_bytes,
        ))
    }
    .unwrap();

    let x_tensor = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    exec.run_with_device_bindings(&[("x", &x_tensor)], std::slice::from_mut(&mut binding))
        .unwrap();
    drop(binding);

    assert_eq!(
        owned,
        vec![0.0, 2.0, 0.0, 4.0],
        "the graph output must land in the caller's buffer"
    );
}

/// A producer-less graph output (an initializer wired straight to an output,
/// same shape as `zero_copy_output_move_reallocates_and_preserves_producer_less_output`
/// above) bound as an **external device I/O output** must still be seeded with
/// the correct bytes on *every* run, not just the first.
///
/// This is the sibling of `an_external_buffer_can_be_bound_as_an_output_only`
/// for a value no node ever produces: node dispatch never visits it, so
/// nothing refills the caller's external buffer unless `collect_run_outputs`
/// explicitly copies from the resident initializer buffer each time. The
/// per-run buffer wipe must also not deallocate that resident copy out from
/// under a producer-less external output, or the second run would seed from
/// freed memory.
#[test]
fn an_external_output_binding_for_a_producer_less_value_is_seeded_every_run() {
    use nxrt_ir::{TensorData, static_shape};

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3]));
    graph.add_input(x);

    // Producer-less graph output: an initializer wired straight to an output,
    // with no node consuming or producing it.
    let k = graph.create_named_value("k", DataType::Float32, static_shape([3]));
    graph.set_initializer(
        k,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![3],
                [100.0f32, 200.0, 300.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    graph.add_output(k);

    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let x_val = Tensor::from_f32(&[3], &[0.0, 0.0, 0.0]).unwrap();
    for run in 0..3 {
        // A fresh, poisoned buffer each run: only a real seed-copy can make
        // this read back correctly, never a stale leftover from a prior run.
        let mut owned: Vec<f32> = vec![-1.0; 3];
        let ptr = owned.as_mut_ptr().cast::<core::ffi::c_void>();
        let len_bytes = std::mem::size_of_val(owned.as_slice());
        let mut binding = unsafe {
            exec.device_binding_from_external_memory(crate::tensor::ExternalMemorySpec::output(
                "k",
                DataType::Float32,
                vec![3],
                vec![3],
                ptr,
                len_bytes,
            ))
        }
        .unwrap();

        exec.run_with_device_bindings(&[("x", &x_val)], std::slice::from_mut(&mut binding))
            .unwrap_or_else(|e| panic!("run {run} must succeed: {e}"));
        drop(binding);

        assert_eq!(
            owned,
            vec![100.0, 200.0, 300.0],
            "run {run}: producer-less external output must be seeded from the \
             resident initializer buffer, not left at its poisoned value"
        );
    }
}

/// A spec that binds neither an input nor an output is refused rather than
/// producing a binding nothing ever touches.
#[test]
fn an_external_buffer_bound_to_nothing_is_refused() {
    use nxrt_ir::static_shape;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    graph.add_output(y);

    let exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let mut owned: Vec<f32> = vec![0.0; 4];
    let mut spec = crate::tensor::ExternalMemorySpec::output(
        "y",
        DataType::Float32,
        vec![4],
        vec![4],
        owned.as_mut_ptr().cast::<core::ffi::c_void>(),
        std::mem::size_of_val(owned.as_slice()),
    );
    spec.output_name = None;
    let error = unsafe { exec.device_binding_from_external_memory(spec) }
        .expect_err("a binding attached to nothing must be refused");
    assert!(error.to_string().contains("neither an input nor an output"));
}

/// A misaligned pointer is refused, and the error says so specifically rather
/// than lumping it in with null.
#[test]
fn a_misaligned_external_buffer_is_refused() {
    use nxrt_ir::static_shape;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let kv = graph.create_named_value("kv", DataType::Float32, static_shape([4]));
    graph.add_input(kv);
    let kvout = graph.create_named_value("kvout", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(kv)], vec![kvout]));
    graph.add_output(kvout);

    let exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    // A byte buffer offset by one, so the address cannot be suitably aligned.
    let mut bytes = vec![0u8; 64];
    let misaligned = unsafe { bytes.as_mut_ptr().add(1) }.cast::<core::ffi::c_void>();
    let error = unsafe {
        exec.device_binding_from_external_memory(crate::tensor::ExternalMemorySpec::input(
            "kv",
            Some("kvout"),
            DataType::Float32,
            vec![4],
            vec![4],
            misaligned,
            32,
        ))
    }
    .expect_err("a misaligned buffer must be refused");
    let message = error.to_string();
    assert!(
        message.contains("alignment"),
        "the error must say the problem is alignment, got: {message}"
    );
}

// PR (GQA fixed-capacity KV capture pin): a `GroupQueryAttention` node reads its
// past-KV inputs (3/4) as PHYSICAL CAPACITY and derives the valid attended
// length on-device (`seqlens_k`), so when the engine binds the cache at a fixed
// capacity the KV seq axis is CONSTANT across a captured replay. This locks the
// pin: `collect_capacity_pinned_kv_symbols` picks up the GQA KV seq symbol,
// `compute_capture_disqualifying_symbols_excluding` drops it (and its lineage
// closure), and the GQA node PLUS a KV-cache-sized consumer become
// capture-eligible — where without the pin they stay eager.
#[test]
fn gqa_fixed_capacity_kv_seq_symbol_is_pinned_and_admits_the_node() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let seq = graph.create_symbol(None);
    let seq_kv = graph.create_symbol(None);

    let embeds = graph.create_named_value(
        "inputs_embeds",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(256)],
    );
    graph.add_input(embeds);
    let past_key = graph.create_named_value(
        "past_key_values.0.key",
        DataType::Float32,
        vec![sym(batch), st(2), sym(seq_kv), st(128)],
    );
    graph.add_input(past_key);
    let past_value = graph.create_named_value(
        "past_key_values.0.value",
        DataType::Float32,
        vec![sym(batch), st(2), sym(seq_kv), st(128)],
    );
    graph.add_input(past_value);
    let attn_out = graph.create_named_value(
        "attn_out",
        DataType::Float32,
        vec![sym(batch), sym(seq), st(256)],
    );
    let present_key = graph.create_named_value(
        "present.0.key",
        DataType::Float32,
        vec![sym(batch), st(2), sym(seq_kv), st(128)],
    );
    let present_value = graph.create_named_value(
        "present.0.value",
        DataType::Float32,
        vec![sym(batch), st(2), sym(seq_kv), st(128)],
    );
    let mut gqa = Node::new(
        NodeId(0),
        "GroupQueryAttention",
        vec![
            Some(embeds),
            Some(embeds),
            Some(embeds),
            Some(past_key),
            Some(past_value),
        ],
        vec![attn_out, present_key, present_value],
    );
    gqa.set_domain("com.microsoft");
    graph.insert_node(gqa.clone());

    let kv_out = graph.create_named_value(
        "kv_sized_consumer_out",
        DataType::Float32,
        vec![sym(batch), st(2), sym(seq_kv), st(128)],
    );
    let kv_consumer = Node::new(NodeId(1), "Sigmoid", vec![Some(present_key)], vec![kv_out]);

    // Baseline (no pin): the GQA node and the KV-sized consumer are BOTH vetoed.
    let baseline = compute_capture_disqualifying_symbols(&graph);
    assert!(
        baseline.contains(&seq_kv),
        "without the pin the GQA KV seq symbol must be disqualifying, got {baseline:?}"
    );
    assert!(
        !node_capture_seq_independent(&graph, &gqa, &baseline),
        "without the pin the GQA node must stay eager"
    );
    assert!(
        !node_capture_seq_independent(&graph, &kv_consumer, &baseline),
        "without the pin the KV-cache-sized consumer must stay eager"
    );

    // The pin: GQA's fixed-capacity KV seq symbol is collected and excluded.
    let pinned = collect_capacity_pinned_kv_symbols(&graph);
    assert!(
        pinned.contains(&seq_kv),
        "the GQA fixed-capacity KV seq symbol must be pinned, got {pinned:?}"
    );
    let pinned_set = compute_capture_disqualifying_symbols_excluding(&graph, &pinned);
    assert!(
        !pinned_set.contains(&seq_kv),
        "the pinned KV seq symbol must be excluded from the disqualifying set, got {pinned_set:?}"
    );
    assert!(
        node_capture_seq_independent(&graph, &gqa, &pinned_set),
        "with the pin the GQA node must be capture-eligible"
    );
    assert!(
        node_capture_seq_independent(&graph, &kv_consumer, &pinned_set),
        "with the pin a fixed-capacity-KV-sized consumer must be capture-eligible"
    );

    // Idempotent: re-deriving the pin from the graph yields the same set.
    assert_eq!(
        collect_capacity_pinned_kv_symbols(&graph),
        pinned,
        "the pin must be a pure, idempotent function of the graph"
    );
}

// GUARD (don't blanket-disable the veto): a GENUINELY GROWING KV path — one whose
// attention op does NOT read its cache as physical capacity — must NOT be pinned,
// so its symbol stays disqualifying and the node stays eager.
//
// (1) A default-domain CAUSAL `Attention` with NO mask input (input 3 absent)
//     derives past length from the growing cache extent (there is no mask
//     frontier to read), so its cache is not physical capacity: not pinned.
//     (A causal Attention WITH a frozen additive mask input IS a capacity form —
//     covered by the classifier tests above.)
// (2) `CompressedSparseAttention` has NO past-KV inputs (its records grow from
//     total_sequence_length), so it cannot be a capacity form: not pinned.
#[test]
fn growing_kv_paths_are_not_pinned_and_stay_vetoed() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let attn_seq_kv = graph.create_symbol(None);
    let csa_records = graph.create_symbol(None);

    // (1) Causal default-domain Attention (growing-concat KV, no mask input at 3).
    let q = graph.create_named_value("q", DataType::Float32, vec![sym(batch), st(1), st(512)]);
    graph.add_input(q);
    let attn_past_key = graph.create_named_value(
        "attn_past_key",
        DataType::Float32,
        vec![sym(batch), st(4), sym(attn_seq_kv), st(128)],
    );
    graph.add_input(attn_past_key);
    let attn_past_value = graph.create_named_value(
        "attn_past_value",
        DataType::Float32,
        vec![sym(batch), st(4), sym(attn_seq_kv), st(128)],
    );
    graph.add_input(attn_past_value);
    let mut attention = Node::new(
        NodeId(0),
        "Attention",
        vec![
            Some(q),
            Some(q),
            Some(q),
            None,
            Some(attn_past_key),
            Some(attn_past_value),
        ],
        vec![],
    );
    attention
        .attributes
        .insert("is_causal".into(), Attribute::Int(1));
    graph.insert_node(attention);

    // (2) CompressedSparseAttention: records grow on outputs 1/3, no past inputs.
    let csa_q =
        graph.create_named_value("csa_q", DataType::Float32, vec![sym(batch), st(1), st(512)]);
    graph.add_input(csa_q);
    let csa_records_out = graph.create_named_value(
        "csa_records",
        DataType::Float32,
        vec![sym(batch), st(4), sym(csa_records), st(64)],
    );
    graph.add_output(csa_records_out);
    let mut csa = Node::new(
        NodeId(1),
        "CompressedSparseAttention",
        vec![Some(csa_q)],
        vec![csa_q, csa_records_out, csa_q, csa_records_out],
    );
    csa.set_domain("com.microsoft");
    graph.insert_node(csa);

    let pinned = collect_capacity_pinned_kv_symbols(&graph);
    assert!(
        !pinned.contains(&attn_seq_kv),
        "a causal (growing-concat) Attention KV symbol must NOT be pinned, got {pinned:?}"
    );
    assert!(
        !pinned.contains(&csa_records),
        "a CSA records symbol (no past-KV inputs) must NOT be pinned, got {pinned:?}"
    );

    let set = compute_capture_disqualifying_symbols_excluding(&graph, &pinned);
    assert!(
        set.contains(&attn_seq_kv) && set.contains(&csa_records),
        "genuinely growing KV symbols must stay disqualifying, got {set:?}"
    );
}

// Executor-level integration of the pin: building a decode executor over a GQA
// graph seeds the GQA KV seq symbol as disqualifying (every GQA layer eager);
// after `pin_fixed_capacity_kv_capture_symbols` the symbol is excluded and the
// pinned set is recorded. Locks the engine-facing entry point end to end.
#[test]
fn executor_pin_fixed_capacity_kv_admits_gqa() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import("com.microsoft", 1);

    let sym = Dim::Symbolic;
    let st = Dim::Static;

    let batch = graph.create_symbol(None);
    let seq_kv = graph.create_symbol(None);

    let q = graph.create_named_value("q", DataType::Float32, vec![sym(batch), st(1), st(256)]);
    graph.add_input(q);
    let past_key = graph.create_named_value(
        "past_key_values.0.key",
        DataType::Float32,
        vec![sym(batch), st(2), sym(seq_kv), st(128)],
    );
    graph.add_input(past_key);
    let past_value = graph.create_named_value(
        "past_key_values.0.value",
        DataType::Float32,
        vec![sym(batch), st(2), sym(seq_kv), st(128)],
    );
    graph.add_input(past_value);
    let attn_out = graph.create_named_value(
        "attn_out",
        DataType::Float32,
        vec![sym(batch), st(1), st(256)],
    );
    graph.add_output(attn_out);
    let present_key = graph.create_named_value(
        "present.0.key",
        DataType::Float32,
        vec![sym(batch), st(2), sym(seq_kv), st(128)],
    );
    graph.add_output(present_key);
    let present_value = graph.create_named_value(
        "present.0.value",
        DataType::Float32,
        vec![sym(batch), st(2), sym(seq_kv), st(128)],
    );
    graph.add_output(present_value);
    let mut gqa = Node::new(
        NodeId(0),
        "GroupQueryAttention",
        vec![Some(q), Some(q), Some(q), Some(past_key), Some(past_value)],
        vec![attn_out, present_key, present_value],
    );
    gqa.set_domain("com.microsoft");
    gqa.attributes.insert("num_heads".into(), Attribute::Int(8));
    gqa.attributes
        .insert("kv_num_heads".into(), Attribute::Int(2));
    let gqa_node_id = gqa.id();
    graph.insert_node(gqa);
    let shape_out = graph.create_named_value("past_shape", DataType::Int64, vec![st(4)]);
    graph.add_output(shape_out);
    let shape_id = NodeId(1);
    graph.insert_node(Node::new(
        shape_id,
        "Shape",
        vec![Some(past_key)],
        vec![shape_out],
    ));

    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let gqa_node = exec.graph.node(gqa_node_id).clone();
    assert!(
        exec.capture_growing_symbols.contains(&seq_kv),
        "before the pin the GQA KV seq symbol must be disqualifying"
    );
    assert!(
        !node_capture_seq_independent(&exec.graph, &gqa_node, &exec.capture_growing_symbols),
        "before the pin the GQA node must be classifier-vetoed"
    );

    let shape_pi = exec
        .plan
        .iter()
        .position(|entry| entry.node_id == shape_id)
        .unwrap();
    fn specialize(exec: &mut Executor, pi: usize) -> KernelKey {
        let node = exec.graph.node(exec.plan[pi].node_id).clone();
        let (_, key) = exec
            .cache
            .get_or_create(
                node.id(),
                &node,
                &[vec![1, 2, 16, 128]],
                &[DataType::Float32],
                &[false],
                &[None],
                17,
                exec.kernel_shape_facts[pi],
                exec.artifact_config,
                &mut exec.provider_artifact_readiness,
                exec.ep.as_ref(),
                [None; DeviceGraphSlot::COUNT],
                None,
            )
            .unwrap();
        exec.kernel_bindings[pi] = Some(key.clone());
        key
    }
    let old_key = specialize(&mut exec, shape_pi);
    assert_eq!(old_key.shape_facts.evolution, ShapeEvolution::Growing);
    let misses_before_pin = exec.cache.stats().misses;
    let pinned = exec.pin_fixed_capacity_kv_capture_symbols();
    assert_ne!(old_key.shape_facts, exec.kernel_shape_facts[shape_pi]);
    assert!(!exec.cache.has_prebound(
        &old_key,
        &[vec![1, 2, 16, 128]],
        exec.kernel_shape_facts[shape_pi]
    ));
    let new_key = specialize(&mut exec, shape_pi);
    assert_eq!(new_key.shapes, old_key.shapes);
    assert_ne!(new_key, old_key);
    assert_eq!(new_key.shape_facts, exec.kernel_shape_facts[shape_pi]);
    assert_eq!(exec.cache.stats().misses, misses_before_pin + 1);
    assert!(
        pinned >= 1,
        "at least the GQA KV seq symbol must be pinned, got {pinned}"
    );
    assert!(
        exec.capacity_pinned_kv_symbols.contains(&seq_kv),
        "the executor must record the pinned KV symbol"
    );
    assert!(
        !exec.capture_growing_symbols.contains(&seq_kv),
        "after the pin the KV seq symbol must be excluded from the disqualifying set"
    );
    assert!(
        node_capture_seq_independent(&exec.graph, &gqa_node, &exec.capture_growing_symbols),
        "after the pin the GQA node must be admitted to capture"
    );
}

// === #1020: prepare-only workspace planning bounds the MLA context/sequence
// axis instead of failing on it, while a genuinely unbounded axis still errors.
// The DeepSeek-V2 MLA fixture is not on this machine, so these exercise the
// resolution logic directly on synthetic graphs whose `::Attention` input has a
// runtime-dependent context axis (the reported `v_model.Unsqueeze_16` shape).

#[test]
fn einsum_lowered_weight_owner_is_shared_by_shapes_and_isolated_by_sessions() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let provider: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let rows = graph.create_symbol(None);
    let a = graph.create_named_value(
        "a",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(3)],
    );
    let b = graph.create_named_value("b", DataType::Float32, static_shape([2, 3]));
    graph.set_initializer(
        b,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2, 3],
                [1f32, 2., 3., 4., 5., 6.]
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            )
            .into(),
        ),
    );
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(2)],
    );
    graph.add_input(a);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "Einsum", vec![Some(a), Some(b)], vec![y]);
    node.attributes
        .insert("equation".into(), Attribute::String(b"ik,jk->ij".to_vec()));
    graph.insert_node(node);
    let mut first = crate::executor::session_build::build(
        graph.clone(),
        Arc::new(WeightStore::new()),
        provider.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert!(
        first
            .graph
            .nodes()
            .values()
            .any(|node| node.op_type == "Einsum"),
        "regression must exercise the native Einsum lowering"
    );
    let mut weight_bytes = 0;
    for rows in [2, 4, 6, 4, 2] {
        let input = Tensor::from_raw(
            DataType::Float32,
            vec![rows, 3],
            &vec![1f32.to_le_bytes(); rows * 3].concat(),
        )
        .unwrap();
        let output = first.run(&[("a", &input)]).unwrap();
        assert_eq!(
            output[0].try_as_slice_f32().unwrap(),
            [6., 15.].repeat(rows)
        );
        let actual = books.used(Tier::Host) - manager.process_used(Tier::Host);
        if weight_bytes == 0 {
            weight_bytes = actual;
            assert!(
                weight_bytes >= 24,
                "real lowering must retain a funded strided-weight materialization"
            );
        }
        assert_eq!(
            actual, weight_bytes,
            "activation shape changes must share one node's derived weights"
        );
    }
    let run = |executor: &mut Executor, rows| {
        let input = Tensor::from_raw(
            DataType::Float32,
            vec![rows, 3],
            &vec![1f32.to_le_bytes(); rows * 3].concat(),
        )
        .unwrap();
        let output = executor.run(&[("a", &input)]).unwrap();
        assert_eq!(
            output[0].try_as_slice_f32().unwrap(),
            [6., 15.].repeat(rows)
        );
    };
    // Decode may legitimately prepare another representation (e.g. a GEMV
    // transpose). It must be node-owned too, rather than repeated per shape.
    run(&mut first, 1);
    let all_weight_bytes = books.used(Tier::Host) - manager.process_used(Tier::Host);
    assert!(all_weight_bytes >= weight_bytes);
    for rows in [1, 2, 4, 6, 1, 2] {
        run(&mut first, rows);
        assert_eq!(
            books.used(Tier::Host) - manager.process_used(Tier::Host),
            all_weight_bytes
        );
    }
    assert!(
        first.cache.stats().entries >= 4,
        "test must compile decode and multiple prefill variants"
    );
    let mut second = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        provider,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    for rows in [2, 1] {
        run(&mut second, rows);
    }
    assert_eq!(
        books.used(Tier::Host) - manager.process_used(Tier::Host),
        2 * all_weight_bytes,
        "independent sessions must own independent representations"
    );
    drop(second);
    assert_eq!(
        books.used(Tier::Host) - manager.process_used(Tier::Host),
        all_weight_bytes
    );
    drop(first);
    assert_eq!(books.used(Tier::Host), manager.process_used(Tier::Host));
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[cfg(test)]
mod einsum_workspace_tests {
    use super::*;
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    struct Fixture {
        books: Arc<LedgerGovernor>,
        manager: ProcessMemoryManager,
        pool: HostWorkspacePool,
        provider: Arc<dyn ExecutionProvider>,
    }
    impl Fixture {
        fn new(capacity: u64) -> Self {
            let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                capacity,
                0,
            )));
            let manager = ProcessMemoryManager::new().unwrap();
            let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
            let resources = nxrt_ep_cpu::CpuMemoryResources::new(
                nxrt_ep_cpu::DerivedWeightMemory::governed(
                    books.as_ref(),
                    HolderId::new(13),
                )
                .unwrap(),
                Default::default(),
            )
            .unwrap()
            .with_cache_retention(nxrt_ep_cpu::CpuCacheRetention::new(false))
            .with_workspace_pool(pool.clone())
            .unwrap();
            let provider =
                Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
            Self {
                books,
                manager,
                pool,
                provider,
            }
        }
    }
    fn einsum(id: u32, input: ValueId, output: ValueId, equation: &str) -> Node {
        let mut node = Node::new(NodeId(id), "Einsum", vec![Some(input)], vec![output]);
        node.attributes.insert(
            "equation".into(),
            Attribute::String(equation.as_bytes().to_vec()),
        );
        node
    }
    #[test]
    fn sequential_reductions_use_one_prepared_peak_without_weight_retention() {
        let fixture = Fixture::new(24);
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let input = graph.create_named_value("input", DataType::Float32, static_shape([2, 3, 4]));
        let middle = graph.create_named_value("middle", DataType::Float32, static_shape([2, 3]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([2]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(einsum(0, input, middle, "ijk->ij"));
        graph.insert_node(einsum(1, middle, output, "ij->i"));
        let mut executor = crate::executor::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            fixture.provider.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let input = Tensor::from_raw(
            DataType::Float32,
            vec![2, 3, 4],
            &[1f32.to_le_bytes(); 24].concat(),
        )
        .unwrap();
        let mut identity = None;
        for _ in 0..8 {
            let requirement = executor
                .prepare_with_device_bindings(&[("input", &input)], &mut [])
                .unwrap()
                .require_complete()
                .unwrap();
            assert_eq!(
                requirement.step().capacity.minimum(),
                24,
                "max(24,8), never a sum or a fixed process budget"
            );
            let output = executor.run(&[("input", &input)]).unwrap();
            assert_eq!(output[0].try_as_slice_f32().unwrap(), &[12.; 2]);
            let allocations = fixture.manager.snapshot().unwrap().allocations;
            assert_eq!(allocations.len(), 1);
            let expected = identity.get_or_insert(allocations[0].identity);
            assert_eq!(*expected, allocations[0].identity);
            assert_eq!(fixture.books.used(Tier::Host), 24);
        }
        drop(executor);
        fixture.pool.trim_idle(24).unwrap();
        assert_eq!(fixture.books.used(Tier::Host), 0);
    }
    #[test]
    fn if_reductions_borrow_the_enclosing_workspace() {
        let fixture = Fixture::new(8);
        let mut branch = Graph::new();
        let input = branch.create_named_value("data", DataType::Float32, static_shape([3, 2]));
        branch.set_initializer(
            input,
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Float32,
                    vec![3, 2],
                    [1f32.to_le_bytes(); 6].concat(),
                )
                .into(),
            ),
        );
        let output = branch.create_named_value("result", DataType::Float32, static_shape([2]));
        branch.add_output(output);
        branch.insert_node(einsum(0, input, output, "ij->j"));
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
        graph.add_input(cond);
        let output = graph.create_named_value("output", DataType::Float32, static_shape([2]));
        graph.add_output(output);
        graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![output]));
        graph
            .set_subgraph(NodeId(0), "then_branch", branch.clone());
        graph
            .set_subgraph(NodeId(0), "else_branch", branch);
        let mut executor = crate::executor::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            fixture.provider.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        for cond in [true, false, true] {
            let cond = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(cond)]).unwrap();
            assert_eq!(
                executor
                    .prepare_with_device_bindings(&[("cond", &cond)], &mut [])
                    .unwrap()
                    .require_complete()
                    .unwrap()
                    .step()
                    .capacity
                    .minimum(),
                8
            );
            assert_eq!(
                executor.run(&[("cond", &cond)]).unwrap()[0]
                    .try_as_slice_f32()
                    .unwrap(),
                &[3.; 2]
            );
            assert_eq!(
                fixture.manager.snapshot().unwrap().allocations.len(),
                1,
                "child must borrow the parent's funded peak"
            );
            assert_eq!(fixture.books.used(Tier::Host), 8);
        }
        drop(executor);
        fixture.pool.trim_idle(8).unwrap();
        assert_eq!(fixture.books.used(Tier::Host), 0);
    }
}

#[test]
fn workspace_peak_preserves_alignment_of_smaller_nodes_in_either_order() {
    let small = WorkspaceRequirement {
        capacity: nxrt_ep_api::CapacityRange::new(16, 128).unwrap(),
        alignment: 64,
        ..WorkspaceRequirement::NONE
    };
    let large = WorkspaceRequirement {
        capacity: nxrt_ep_api::CapacityRange::exact(24),
        alignment: 4,
        ..WorkspaceRequirement::NONE
    };
    for requirements in [[small, large], [large, small]] {
        let mut peak = WorkspaceRequirement::NONE;
        for requirement in requirements {
            super::bindings::merge_workspace_peak(&mut peak, requirement);
        }
        assert_eq!((peak.capacity.minimum(), peak.alignment), (24, 64));
        assert_eq!(
            peak.capacity.preferred(),
            128,
            "a smaller minimum may carry the larger preference"
        );
    }
}

#[test]
fn qlinear_accumulators_share_the_prepared_graph_peak() {
    check_qlinear_prepared_graph_peak(false);
}

#[test]
fn plugin_cpu_fallback_accumulators_share_the_prepared_graph_peak() {
    check_qlinear_prepared_graph_peak(true);
}

fn check_qlinear_prepared_graph_peak(plugin_fallback: bool) {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        80,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_cache_retention(nxrt_ep_cpu::CpuCacheRetention::new(false))
    .with_workspace_pool(pool.clone())
    .unwrap();
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let provider = if plugin_fallback {
        Arc::new(
            crate::PluginExecutionProvider::new(
                crate::plugin_interop::NativePluginSpec::host(
                    "unused-plugin-library".into(),
                    None,
                    "test-plugin",
                    "cpu",
                    Default::default(),
                    crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
                )
                .unwrap(),
                cpu.clone(),
            )
            .unwrap(),
        ) as Arc<dyn ExecutionProvider>
    } else {
        cpu.clone()
    };
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let rows = graph.create_symbol(None);
    let row_shape = |width| vec![Dim::Symbolic(rows), Dim::Static(width)];
    let a = graph.create_named_value("a", DataType::Uint8, row_shape(3));
    graph.add_input(a);
    let scale = graph.create_named_value("scale", DataType::Float32, static_shape([]));
    graph.set_initializer(
        scale,
        nxrt_ir::WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![],
                1f32.to_le_bytes().to_vec(),
            )
            .into(),
        ),
    );
    let zero = graph.create_named_value("zero", DataType::Uint8, static_shape([]));
    graph.set_initializer(
        zero,
        nxrt_ir::WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(DataType::Uint8, vec![], vec![0]).into(),
        ),
    );
    let b = graph.create_named_value("b", DataType::Uint8, static_shape([3, 2]));
    let c = graph.create_named_value("c", DataType::Uint8, row_shape(3));
    for (value, shape) in [(b, vec![3, 2]), (c, vec![2, 3])] {
        graph.set_initializer(
            value,
            nxrt_ir::WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(DataType::Uint8, shape, vec![1; 6]).into(),
            ),
        );
    }
    let intermediate = graph.create_named_value("intermediate", DataType::Uint8, row_shape(2));
    let output = graph.create_named_value("output", DataType::Uint8, row_shape(3));
    graph.add_output(output);
    for (id, lhs, rhs, result) in [(0, a, b, intermediate), (1, intermediate, c, output)] {
        graph.insert_node(Node::new(
            NodeId(id),
            "QLinearMatMul",
            vec![
                Some(lhs),
                Some(scale),
                Some(zero),
                Some(rhs),
                Some(scale),
                Some(zero),
                Some(scale),
                Some(zero),
            ],
            vec![result],
        ));
    }
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    // No plugin compiler is needed for an unclaimed graph. Exercise the actual
    // bridge for all metadata planning, workspace ownership and CPU dispatch.
    executor.ep = provider;
    let input = Tensor::from_raw(DataType::Uint8, vec![2, 3], &[1; 6]).unwrap();
    let mut identity = None;
    let mut admitted_peak = None;
    for _ in 0..8 {
        let report = executor
            .prepare_with_device_bindings(&[("a", &input)], &mut [])
            .unwrap();
        assert_eq!(report.known().step().capacity.minimum(), 0);
        assert!(
            matches!(report, WorkspacePreparationReport::Deferred { ref pending, .. } if pending.len() == 2 && pending.iter().all(|node| node.contains("QLinearMatMul") && node.contains("live tensor bindings")))
        );
        assert_deferred_collection(&executor);
        let outputs = executor.run(&[("a", &input)]).unwrap();
        assert_eq!(outputs[0].as_bytes(), &[6; 6]);
        let allocations = manager.snapshot().unwrap().allocations;
        assert_eq!(allocations.len(), 1);
        let expected = identity.get_or_insert(allocations[0].identity);
        assert_eq!(*expected, allocations[0].identity);
        // Portable payload lanes need max(52,72), max(68,80) with AVX2 pairs, or max(54,75) with
        // MLAS byte zero points. Neither route may charge the sum.
        let peak = books.used(Tier::Host);
        assert!(matches!(peak, 72 | 75 | 80), "unexpected live peak: {peak}");
        assert_eq!(*admitted_peak.get_or_insert(peak), peak);
        assert_eq!(manager.process_used(Tier::Host), peak);
        assert_deferred_collection(&executor);
    }
    pool.trim_idle(80).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert!(
        executor
            .prepare_with_device_bindings(&[("a", &input)], &mut [])
            .unwrap()
            .require_complete()
            .is_err()
    );
    assert_eq!(books.used(Tier::Host), 0);
    executor.run(&[("a", &input)]).unwrap();
    assert_eq!(books.used(Tier::Host), admitted_peak.unwrap());
    let small = Tensor::from_raw(DataType::Uint8, vec![1, 3], &[1; 3]).unwrap();
    assert_eq!(
        executor.run(&[("a", &small)]).unwrap()[0].as_bytes(),
        &[6; 3]
    );
    let oversized = Tensor::from_raw(DataType::Uint8, vec![3, 3], &[1; 9]).unwrap();
    let error = executor.run(&[("a", &oversized)]).unwrap_err().to_string();
    assert!(!error.is_empty(), "capacity failure must carry a reason");
    assert_deferred_collection(&executor);
    assert_eq!(
        executor.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[6; 6]
    );
    let wrong_dtype = Tensor::from_raw(DataType::Int8, vec![2, 3], &[1; 6]).unwrap();
    assert!(
        executor
            .prepare_with_device_bindings(&[("a", &wrong_dtype)], &mut [])
            .is_err(),
        "deferred preparation must still validate input dtype"
    );
    drop(executor);
    pool.trim_idle(80).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

fn nested_gemm_workspace_graph() -> Graph {
    let mut branch = Graph::new();
    let a = branch.create_named_value("a", DataType::Float32, static_shape([3, 2]));
    let b = branch.create_named_value("b", DataType::Float32, static_shape([3, 2]));
    for input in [a, b] {
        branch.set_initializer(
            input,
            nxrt_ir::WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Float32,
                    vec![3, 2],
                    [1f32; 6].into_iter().flat_map(f32::to_le_bytes).collect(),
                )
                .into(),
            ),
        );
    }
    let output = branch.create_named_value("child_output", DataType::Float32, static_shape([2, 2]));
    branch.add_output(output);
    let mut gemm = Node::new(NodeId(0), "Gemm", vec![Some(a), Some(b)], vec![output]);
    gemm.attributes
        .insert("transA".into(), nxrt_ir::Attribute::Int(1));
    branch.insert_node(gemm);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
    graph.add_input(cond);
    let output = graph.create_named_value("out", DataType::Float32, static_shape([2, 2]));
    graph.add_output(output);
    graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![output]));
    graph
        .set_subgraph(NodeId(0), "then_branch", branch.clone());
    graph
        .set_subgraph(NodeId(0), "else_branch", branch);
    graph
}

#[test]
fn nested_gemm_borrows_and_grows_the_real_parent_peak() {
    for local_bytes in [16, 48] {
        let ep =
            Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
        let mut executor = crate::executor::session_build::build(
            nested_gemm_workspace_graph(),
            Arc::new(WeightStore::new()),
            ep.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let role = MemoryRole::Workspace { step_scoped: true };
        let local = ep
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact((local_bytes) as u64),
                4,
                role,
            )
            .unwrap();
        let original = local.as_ptr();
        executor.workspaces.active_mut().step = Some(PreparedWorkspace {
            bytes: local.len(),
            alignment: local.alignment(),
            buffer: local,
        });
        executor.pin_workspace_lane = true;
        let cond = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
        for _ in 0..3 {
            assert_eq!(
                executor.run(&[("cond", &cond)]).unwrap()[0]
                    .try_as_slice_f32()
                    .unwrap(),
                &[3.; 4]
            );
            let owner = executor.workspaces.active_mut().step.as_ref().unwrap();
            assert!(owner.bytes >= local_bytes.max(40));
            if local_bytes == 48 {
                assert_eq!(owner.buffer.as_ptr(), original);
            }
            for child in executor
                .subgraph_execs
                .values()
                .flat_map(|child| &child.compiled)
            {
                assert!(child.exec.workspaces.active().unwrap().step.is_none());
                assert!(child.exec.workspaces.active().unwrap().persistent.is_none());
                assert!(child.exec.parent_workspace_policy.is_none());
            }
        }
    }
}

#[test]
fn nested_gemm_uses_step_peak_without_clobbering_persistent_workspace() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    for persistent_bytes in [16, 32] {
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            persistent_bytes + 40,
            0,
        )));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = nxrt_ep_cpu::CpuMemoryResources::new(
            nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
                .unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let ep = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
        let graph = nested_gemm_workspace_graph();
        let mut executor = crate::executor::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            ep.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let mut persistent = ep
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact((persistent_bytes as usize) as u64),
                8,
                MemoryRole::Workspace { step_scoped: false },
            )
            .unwrap();
        // SAFETY: the executor exclusively owns this complete Host allocation.
        unsafe {
            std::ptr::write_bytes(persistent.as_mut_ptr().cast::<u8>(), 0xA5, persistent.len());
        }
        executor.workspaces.active_mut().persistent = Some(PreparedWorkspace {
            bytes: persistent.len(),
            alignment: persistent.alignment(),
            buffer: persistent,
        });
        for condition in [1, 0] {
            let cond = Tensor::from_raw(DataType::Bool, vec![], &[condition]).unwrap();
            let inputs = [("cond", &cond)];
            executor
                .prepare_with_device_bindings(&inputs, &mut [])
                .unwrap()
                .require_complete()
                .unwrap();
            assert_eq!(
                executor
                    .workspaces
                    .active_mut()
                    .step
                    .as_ref()
                    .unwrap()
                    .bytes,
                40
            );
            let outputs = executor.run(&inputs).unwrap();
            assert_eq!(outputs[0].try_as_slice_f32().unwrap(), &[3.; 4]);
            let persistent = &executor
                .workspaces
                .active_mut()
                .persistent
                .as_ref()
                .unwrap()
                .buffer;
            // SAFETY: the parent's initialized persistent allocation remains live.
            let bytes = unsafe {
                std::slice::from_raw_parts(persistent.as_ptr().cast::<u8>(), persistent.len())
            };
            assert!(
                bytes.iter().all(|&byte| byte == 0xA5),
                "step scratch must not overwrite persistent contents"
            );
            assert_eq!(
                manager.snapshot().unwrap().allocations.len(),
                2,
                "child borrows the enclosing peak instead of adding another lane"
            );
        }
        drop(executor);
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[test]
fn sequential_gemm_layouts_share_managed_peak_and_reuse_on_next_run() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        80,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let ep = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let a = graph.create_named_value("a", DataType::Float32, static_shape([3, 2]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([3, 4]));
    let c = graph.create_named_value("c", DataType::Float32, static_shape([2, 3]));
    for input in [a, b, c] {
        graph.add_input(input);
    }
    let intermediate =
        graph.create_named_value("intermediate", DataType::Float32, static_shape([2, 4]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([4, 3]));
    graph.add_output(out);
    for (id, lhs, rhs, output) in [(0, a, b, intermediate), (1, intermediate, c, out)] {
        let mut node = Node::new(NodeId(id), "Gemm", vec![Some(lhs), Some(rhs)], vec![output]);
        node.attributes
            .insert("transA".into(), nxrt_ir::Attribute::Int(1));
        graph.insert_node(node);
    }
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let tensor = |shape: Vec<usize>, count| {
        Tensor::from_raw(
            DataType::Float32,
            shape,
            &vec![1f32; count]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    let a = tensor(vec![3, 2], 6);
    let b = tensor(vec![3, 4], 12);
    let c = tensor(vec![2, 3], 6);
    let inputs = [("a", &a), ("b", &b), ("c", &c)];
    let requirement = executor
        .prepare_with_device_bindings(&inputs, &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(
        requirement.step().capacity.minimum(),
        80,
        "max(24+32,32+48), not their sum"
    );
    let identity = manager.snapshot().unwrap().allocations[0].identity;
    for _ in 0..8 {
        executor
            .prepare_with_device_bindings(&inputs, &mut [])
            .unwrap()
            .require_complete()
            .unwrap();
        let outputs = executor.run(&inputs).unwrap();
        assert_eq!(outputs[0].try_as_slice_f32().unwrap(), &[6.; 12]);
        let snapshot = manager.snapshot().unwrap();
        assert_eq!(snapshot.allocations.len(), 1);
        assert_eq!(snapshot.allocations[0].identity, identity);
        assert_eq!(manager.process_used(Tier::Host), 80);
        assert_eq!(books.used(Tier::Host), 80);
    }
    drop(executor);
    pool.trim_idle(80).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

// Query complete live geometry without admitting workspace or building derived
// weights. Numeric fixture tensors own real, aligned Host input/output storage.
fn cpu_fixture_workspace(
    provider: &CpuExecutionProvider,
    graph: &Graph,
    node_id: NodeId,
    inputs: &[&Tensor],
    output_shape: &[usize],
) -> WorkspaceRequirement {
    let node = graph.node(node_id);
    assert_eq!(node.inputs().len(), inputs.len());
    let shapes = inputs
        .iter()
        .map(|tensor| tensor.shape.clone())
        .collect::<Vec<_>>();
    let strides = shapes
        .iter()
        .map(|shape| compute_contiguous_strides(shape).unwrap())
        .collect::<Vec<_>>();
    let views = inputs
        .iter()
        .zip(&strides)
        .map(|(tensor, strides)| {
            TensorView::new(
                DevicePtr(tensor.device_ptr()),
                tensor.dtype,
                &tensor.shape,
                strides,
                nxrt_ir::DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    let metadata = views
        .iter()
        .map(|view| TensorMetadata::new(view.dtype, view.shape, true))
        .collect::<Vec<_>>();
    let dtype = graph.value(node.outputs()[0].unwrap()).dtype();
    let mut storage =
        vec![0u128; (output_shape.iter().product::<usize>() * dtype.byte_size()).div_ceil(16)];
    let output_strides = compute_contiguous_strides(output_shape).unwrap();
    let output = TensorMut::new(
        DevicePtrMut(storage.as_mut_ptr().cast()),
        dtype,
        output_shape,
        &output_strides,
        nxrt_ir::DeviceId::cpu(),
    );
    let output_metadata = [OutputMetadata::from_view(&output)];
    let mut kernel = provider
        .get_kernel(node, &shapes, effective_opset(graph, node))
        .unwrap();
    kernel.set_constant_inputs(
        &node
            .inputs()
            .iter()
            .map(|input| input.is_some_and(|id| graph.initializers().contains_key(&id)))
            .collect::<Vec<_>>(),
    );
    kernel
        .workspace_requirement_for_execution(&views, &[output], &metadata, &output_metadata, None)
        .unwrap()
        .require_ready()
        .expect("these fixture kernels must resolve their live workspace without admission")
}

#[test]
fn sequential_nbits_half_activations_share_one_funded_peak() {
    // The same two-thread context determines sizing and execution, including
    // architecture-dependent native matrix packing.
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(check_sequential_nbits_funded_peak);
}

fn check_sequential_nbits_funded_peak() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    let mut graph = Graph::new();
    graph.set_opset_import("com.microsoft", 1);
    let a = graph.create_named_value("a", DataType::Float16, static_shape([2, 16]));
    let b = graph.create_named_value("b", DataType::Uint8, static_shape([8, 1, 8]));
    let c = graph.create_named_value("c", DataType::Uint8, static_shape([2, 1, 8]));
    let s = graph.create_named_value("s", DataType::Float32, static_shape([8, 1]));
    let t = graph.create_named_value("t", DataType::Float32, static_shape([2, 1]));
    for value in [a, b, c, s, t] {
        graph.add_input(value);
    }
    let middle = graph.create_named_value("middle", DataType::Float16, static_shape([2, 8]));
    let y = graph.create_named_value("y", DataType::Float16, static_shape([2, 2]));
    graph.add_output(y);
    for (id, lhs, rhs, scales, out, k, n) in
        [(0, a, b, s, middle, 16, 8), (1, middle, c, t, y, 8, 2)]
    {
        let mut node = Node::new(
            NodeId(id),
            "MatMulNBits",
            vec![Some(lhs), Some(rhs), Some(scales)],
            vec![out],
        );
        node.set_domain("com.microsoft");
        for (name, value) in [("K", k), ("N", n), ("bits", 4), ("block_size", 16)] {
            node.attributes
                .insert(name.into(), nxrt_ir::Attribute::Int(value));
        }
        graph.insert_node(node);
    }
    let a = Tensor::from_raw(
        DataType::Float16,
        vec![2, 16],
        &[half::f16::from_f32(0.5).to_bits().to_le_bytes(); 32].concat(),
    )
    .unwrap();
    let b = Tensor::from_raw(DataType::Uint8, vec![8, 1, 8], &[0x99; 64]).unwrap();
    let c = Tensor::from_raw(DataType::Uint8, vec![2, 1, 8], &[0x99; 16]).unwrap();
    let s = Tensor::from_raw(
        DataType::Float32,
        vec![8, 1],
        &[1f32.to_le_bytes(); 8].concat(),
    )
    .unwrap();
    let t = Tensor::from_raw(
        DataType::Float32,
        vec![2, 1],
        &[1f32.to_le_bytes(); 2].concat(),
    )
    .unwrap();
    let inputs = [("a", &a), ("b", &b), ("c", &c), ("s", &s), ("t", &t)];
    let sizing = CpuExecutionProvider::new().unwrap();
    let intermediate = Tensor::from_raw(DataType::Float16, vec![2, 8], &[0; 32]).unwrap();
    let mut peak = WorkspaceRequirement::NONE;
    for requirement in [
        cpu_fixture_workspace(&sizing, &graph, NodeId(0), &[&a, &b, &s], &[2, 8]),
        cpu_fixture_workspace(
            &sizing,
            &graph,
            NodeId(1),
            &[&intermediate, &c, &t],
            &[2, 2],
        ),
    ] {
        super::bindings::merge_workspace_peak(&mut peak, requirement);
    }
    assert!(peak.capacity.minimum() > 0);
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        peak.capacity.minimum(),
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let provider = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        provider.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let mut identity = None;
    for _ in 0..8 {
        let report = executor
            .prepare_with_device_bindings(&inputs, &mut [])
            .unwrap();
        assert!(matches!(
            report,
            crate::WorkspacePreparationReport::Deferred { .. }
        ));
        assert_eq!(report.known().step().capacity.minimum(), 0);
        let output = executor.run(&inputs).unwrap();
        assert_eq!(
            output[0].as_bytes(),
            &[half::f16::from_f32(64.).to_bits().to_le_bytes(); 4].concat()
        );
        let allocations = manager.snapshot().unwrap().allocations;
        assert_eq!(allocations.len(), 1);
        assert_eq!(
            *identity.get_or_insert(allocations[0].identity),
            allocations[0].identity
        );
        assert_eq!(books.used(Tier::Host), peak.capacity.minimum());
        assert_eq!(manager.process_used(Tier::Host), peak.capacity.minimum());
    }
    // A second simultaneous owner must not fit the exact serial-peak budget.
    let held = provider
        .allocate_workspace(
            nxrt_ep_api::CapacityRange::exact(peak.capacity.minimum()),
            peak.alignment,
            peak.role(),
        )
        .unwrap();
    assert!(
        provider
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact(peak.capacity.minimum()),
                peak.alignment,
                peak.role()
            )
            .is_err()
    );
    assert_eq!(books.used(Tier::Host), peak.capacity.minimum());
    provider.deallocate_workspace(held).unwrap();
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    let report = executor
        .prepare_with_device_bindings(&inputs, &mut [])
        .unwrap();
    assert!(matches!(
        report,
        crate::WorkspacePreparationReport::Deferred { .. }
    ));
    assert_eq!(
        books.used(Tier::Host),
        0,
        "metadata is not a live layout loan"
    );
    executor.run(&inputs).unwrap();
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

fn minimal_workspace_executor() -> Executor {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let a = graph.create_named_value("a", DataType::Float32, static_shape([1]));
    graph.add_input(a);
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1]));
    graph.add_output(out);
    graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(a)], vec![out]));
    crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap()
}

// An unresolved dim that IS a recognized context/sequence axis resolves to the
// physically-allocated KV capacity (the extent bound to another growing symbol
// this prepare call) — the #1020 fix. Mirrors `v_model.Unsqueeze_16`: an MLA
// value-path sequence symbol shape inference never unified with the KV axis.
#[test]
fn prepare_workspace_binds_unresolved_context_axis_to_kv_capacity() {
    let mut exec = minimal_workspace_executor();
    let kv_seq = exec.graph.create_symbol(Some("total_seq".into()));
    let v_seq = exec.graph.create_symbol(Some("v_seq".into()));
    exec.capture_growing_symbols.insert(kv_seq);
    exec.capture_growing_symbols.insert(v_seq);
    let v = exec.graph.create_named_value(
        "v_model.Unsqueeze_16",
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(16),
            Dim::Symbolic(v_seq),
            Dim::Static(128),
        ],
    );
    exec.value_shapes
        .insert(v, exec.graph.value(v).tensor_shape().cloned());
    // Only the KV axis is bound (to physical capacity 2048); `v_seq` is unbound.
    let mut symbols = HashMap::new();
    symbols.insert(kv_seq, 2048usize);
    let node = Node::new(NodeId(40), "Attention", vec![Some(v)], vec![]);
    let resolved = exec
        .resolve_workspace_input_shape(
            v,
            &symbols,
            NodeId(40),
            &node,
            3,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .expect("a context/sequence axis must resolve to its bounded extent");
    match resolved {
        PlannedInputShape::Bounded { dims, applied } => {
            assert_eq!(dims, vec![1, 16, 2048, 128]);
            assert_eq!(applied, vec![(2, v_seq, AxisBound::KvCapacity(2048))]);
        }
        other => panic!("expected a bounded over-reservation, got {other:?}"),
    }
}

// A context/sequence axis whose model-declared maximum EXCEEDS the currently
// bound KV capacity is reserved against the LARGER of the two, so a bounded
// reservation can never under-reserve (the corruption class #945/#947 warns of).
#[test]
fn prepare_workspace_context_axis_never_under_reserves_below_declared_max() {
    let mut exec = minimal_workspace_executor();
    let kv_seq = exec.graph.create_symbol(Some("total_seq".into()));
    let v_seq = exec.graph.create_symbol(Some("v_seq".into()));
    exec.graph.symbol_constraints.get_mut(&v_seq).unwrap().max = Some(8192);
    exec.capture_growing_symbols.insert(kv_seq);
    exec.capture_growing_symbols.insert(v_seq);
    let v = exec.graph.create_named_value(
        "v",
        DataType::Float32,
        vec![Dim::Static(1), Dim::Symbolic(v_seq), Dim::Static(16)],
    );
    exec.value_shapes
        .insert(v, exec.graph.value(v).tensor_shape().cloned());
    let mut symbols = HashMap::new();
    symbols.insert(kv_seq, 2048usize);
    let node = Node::new(NodeId(1), "Attention", vec![Some(v)], vec![]);
    let resolved = exec
        .resolve_workspace_input_shape(
            v,
            &symbols,
            NodeId(1),
            &node,
            0,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    match resolved {
        PlannedInputShape::Bounded { dims, applied } => {
            assert_eq!(dims, vec![1, 8192, 16]);
            assert_eq!(applied, vec![(1, v_seq, AxisBound::KvCapacity(8192))]);
        }
        other => panic!("expected a bounded over-reservation, got {other:?}"),
    }
}

// An unresolved dim that carries its own configured maximum (a declared
// `max_seq_len`-style ceiling) but is not a growing symbol is reserved against
// that maximum.
#[test]
fn prepare_workspace_binds_unresolved_axis_to_configured_max() {
    let mut exec = minimal_workspace_executor();
    let seq = exec.graph.create_symbol(Some("seq_len".into()));
    exec.graph.symbol_constraints.get_mut(&seq).unwrap().max = Some(4096);
    let v = exec.graph.create_named_value(
        "bounded_value",
        DataType::Float32,
        vec![Dim::Static(2), Dim::Symbolic(seq), Dim::Static(64)],
    );
    exec.value_shapes
        .insert(v, exec.graph.value(v).tensor_shape().cloned());
    let symbols = HashMap::new();
    let node = Node::new(NodeId(9), "Attention", vec![Some(v)], vec![]);
    let resolved = exec
        .resolve_workspace_input_shape(
            v,
            &symbols,
            NodeId(9),
            &node,
            1,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    match resolved {
        PlannedInputShape::Bounded { dims, applied } => {
            assert_eq!(dims, vec![2, 4096, 64]);
            assert_eq!(applied, vec![(1, seq, AxisBound::ConfiguredMax(4096))]);
        }
        other => panic!("expected a bounded over-reservation, got {other:?}"),
    }
}

// A dim that is unresolved for any OTHER reason — neither a known
// context/sequence axis nor an axis with a configured maximum — must keep
// failing. Reserving against a guess there would silently under-reserve.
#[test]
fn prepare_workspace_defers_unresolved_unbounded_axis() {
    let mut exec = minimal_workspace_executor();
    let mystery = exec.graph.create_symbol(Some("data_dependent".into()));
    let v = exec.graph.create_named_value(
        "mystery_value",
        DataType::Float32,
        vec![Dim::Static(4), Dim::Symbolic(mystery)],
    );
    exec.value_shapes
        .insert(v, exec.graph.value(v).tensor_shape().cloned());
    let symbols = HashMap::new();
    let node = Node::new(NodeId(7), "Attention", vec![Some(v)], vec![]);
    let planned = exec
        .resolve_workspace_input_shape(
            v,
            &symbols,
            NodeId(7),
            &node,
            0,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    let PlannedInputShape::Deferred(msg) = planned else {
        panic!("unbounded dimensions must remain explicitly deferred");
    };
    assert!(
        msg.contains("genuinely unknown"),
        "the error must name the unbounded-guess hazard, got: {msg}"
    );
    assert!(
        msg.contains("data_dependent"),
        "the error must name the unresolved symbol, got: {msg}"
    );
}

// Regression guard: a fully-resolvable input still resolves EXACTLY (never via a
// bound), so graphs that already resolved keep byte-identical reservations.
#[test]
fn prepare_workspace_exact_resolution_is_unchanged() {
    let mut exec = minimal_workspace_executor();
    let seq = exec.graph.create_symbol(Some("seq".into()));
    let v = exec.graph.create_named_value(
        "exact_value",
        DataType::Float32,
        vec![Dim::Static(1), Dim::Symbolic(seq), Dim::Static(8)],
    );
    exec.value_shapes
        .insert(v, exec.graph.value(v).tensor_shape().cloned());
    let mut symbols = HashMap::new();
    symbols.insert(seq, 12usize);
    let node = Node::new(NodeId(3), "Attention", vec![Some(v)], vec![]);
    let resolved = exec
        .resolve_workspace_input_shape(
            v,
            &symbols,
            NodeId(3),
            &node,
            0,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    assert_eq!(resolved, PlannedInputShape::Exact(vec![1, 12, 8]));
    assert_eq!(resolved.dims(), Some(&[1, 12, 8][..]));
}

// DeepSeek-V2-Lite's MoE gate flattens `[batch, sequence, hidden]` through
// `Reshape([-1, hidden]) -> Cast -> MatMul`. The loader shape for the flattened
// value is a derived symbol (`batch * sequence`) that is not directly bound as a
// graph input, but the producer chain is statically shape-deterministic for the
// current run. Prepare-only planning must recover that exact runtime extent
// instead of falling back to a huge max-sequence reservation or rejecting it as
// data-dependent.
#[test]
fn prepare_workspace_resolves_reshape_flatten_chain_exactly() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let batch = graph.create_symbol(Some("batch".into()));
    let seq = graph.create_symbol(Some("sequence_len".into()));
    let flat = graph.create_symbol(Some("batch_times_sequence".into()));
    let x = graph.create_named_value(
        "hidden",
        DataType::Float32,
        vec![Dim::Symbolic(batch), Dim::Symbolic(seq), Dim::Static(2048)],
    );
    graph.add_input(x);
    let shape = graph.create_named_value("reshape_shape", DataType::Int64, static_shape([2]));
    let mut constant = Node::new(NodeId(0), "Constant", vec![], vec![shape]);
    constant
        .attributes
        .insert("value_ints".into(), Attribute::Ints(vec![-1, 2048]));
    graph.insert_node(constant);
    let reshaped = graph.create_named_value(
        "v_model.layers.1.mlp.moe.Reshape_78",
        DataType::Float32,
        vec![Dim::Symbolic(flat), Dim::Static(2048)],
    );
    graph.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(x), Some(shape)],
        vec![reshaped],
    ));
    let cast = graph.create_named_value(
        "v_model.layers.1.mlp.moe.Cast_79",
        DataType::Float32,
        vec![Dim::Symbolic(flat), Dim::Static(2048)],
    );
    graph.insert_node(Node::new(
        NodeId(2),
        "Cast",
        vec![Some(reshaped)],
        vec![cast],
    ));
    let weight =
        graph.create_named_value("gate.weight", DataType::Float32, static_shape([2048, 64]));
    graph.add_input(weight);
    let out = graph.create_named_value(
        "gate",
        DataType::Float32,
        vec![Dim::Symbolic(flat), Dim::Static(64)],
    );
    graph.add_output(out);
    let matmul = Node::new(
        NodeId(3),
        "MatMul",
        vec![Some(cast), Some(weight)],
        vec![out],
    );
    graph.insert_node(matmul.clone());

    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    exec.value_shapes
        .insert(cast, exec.graph.value(cast).tensor_shape().cloned());
    let mut symbols = HashMap::new();
    symbols.insert(batch, 1);
    symbols.insert(seq, 5);

    let resolved = exec
        .resolve_workspace_input_shape(
            cast,
            &symbols,
            NodeId(3),
            &matmul,
            0,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    assert_eq!(resolved, PlannedInputShape::Exact(vec![5, 2048]));
}

/// A borrowed input buffer must never escape into cross-run sequence storage.
///
/// `read_seq_element` promotes a value's buffer into a `TensorBackingOwner` that
/// `restore_shared_buffers` reinstates on the *next* run. A zero-copy input
/// alias is only valid for the run that created it, so promoting the alias
/// would leave `buffers[input]` pointing at a caller tensor that has already
/// been dropped — and the next `copy_from_host` would write through it.
///
/// Falsifier: delete the `is_borrowed` branch in `read_seq_element` and this
/// test fails on the `!is_borrowed()` assertion (and, with a differently
/// aligned second input, aborts inside the allocator).
#[test]
fn sequence_promotion_never_retains_a_borrowed_input_alias() {
    use nxrt_ir::{TensorData, WeightRef, static_shape};

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    graph.add_input(input);
    let zero = graph.create_named_value("zero", DataType::Int64, static_shape([]));
    graph.set_initializer(
        zero,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 0i64.to_le_bytes().to_vec()).into(),
        ),
    );
    let seq = graph.create_value(DataType::Float32, static_shape([]));
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceConstruct",
        vec![Some(input)],
        vec![seq],
    ));
    let at = graph.create_value(DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(1),
        "SequenceAt",
        vec![Some(seq), Some(zero)],
        vec![at],
    ));
    graph.add_output(at);

    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let vid = executor.input_index["input"];
    let first = Tensor::from_f32(&[2], &[1.0, 2.0]).unwrap();
    let first_ptr = first.as_bytes().as_ptr() as usize;
    assert_eq!(
        executor.run(&[("input", &first)]).unwrap()[0].to_vec_f32(),
        vec![1.0, 2.0]
    );
    drop(first);

    let installed = &executor.buffers[&vid];
    assert!(
        !installed.is_borrowed(),
        "input buffer is still a borrowed alias after the run that borrowed it"
    );
    assert_ne!(
        installed.as_ptr() as usize,
        first_ptr,
        "input buffer still points at the (now dropped) caller tensor"
    );

    // A second run must read the new tensor, not stale storage, and must not
    // write through any retained alias.
    let second = Tensor::from_f32(&[2], &[3.0, 4.0]).unwrap();
    assert_eq!(
        executor.run(&[("input", &second)]).unwrap()[0].to_vec_f32(),
        vec![3.0, 4.0]
    );
    assert!(!executor.buffers[&vid].is_borrowed());
    assert!(executor.parked_input_buffers.is_empty());
}

#[test]
fn capacity_kv_output_shapes_seed_only_for_pinned_capacity_attention() {
    use nxrt_ir::DeviceId;

    let build_attention_graph = |with_mask: bool| {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);

        let sym = Dim::Symbolic;
        let st = Dim::Static;
        let batch = graph.create_symbol(Some("batch".into()));
        let past_seq = graph.create_symbol(Some("past_seq".into()));
        let total_seq = graph.create_symbol(Some("total_seq".into()));
        let present_seq = graph.create_symbol(None);

        let q = graph.create_named_value("q", DataType::Float32, vec![sym(batch), st(2), st(1), st(4)]);
        let k = graph.create_named_value("k", DataType::Float32, vec![sym(batch), st(2), st(1), st(4)]);
        let v = graph.create_named_value("v", DataType::Float32, vec![sym(batch), st(2), st(1), st(4)]);
        let mask = with_mask.then(|| {
            let m = graph.create_named_value(
                "attn_mask",
                DataType::Bool,
                vec![sym(batch), st(1), st(1), sym(total_seq)],
            );
            graph.add_input(m);
            m
        });
        let past_k = graph.create_named_value(
            "past_k",
            DataType::Float32,
            vec![sym(batch), st(2), sym(past_seq), st(4)],
        );
        let past_v = graph.create_named_value(
            "past_v",
            DataType::Float32,
            vec![sym(batch), st(2), sym(past_seq), st(4)],
        );
        for &inp in &[q, k, v, past_k, past_v] {
            graph.add_input(inp);
        }

        let out_y = graph.create_named_value("y", DataType::Float32, vec![sym(batch), st(2), st(1), st(4)]);
        let present_k = graph.create_named_value(
            "present_k",
            DataType::Float32,
            vec![sym(batch), st(2), sym(present_seq), st(4)],
        );
        let present_v = graph.create_named_value(
            "present_v",
            DataType::Float32,
            vec![sym(batch), st(2), sym(present_seq), st(4)],
        );
        for &out in &[out_y, present_k, present_v] {
            graph.add_output(out);
        }

        let mut attn = Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v), mask, Some(past_k), Some(past_v)],
            vec![out_y, present_k, present_v],
        );
        attn.attributes.insert("is_causal".into(), Attribute::Int(1));
        graph.insert_node(attn);
        (graph, past_k, past_v, present_k, present_v)
    };

    let make_ext_val = |shape: Vec<usize>, ptr: usize| ExternalValue {
        backing_source: None,
        dtype: DataType::Float32,
        shape,
        accepts_subshape: true,
        strides: None,
        fixed_stride_shape: None,
        ptr,
        len: 2 * 16 * 4 * 4,
        alignment: 64,
        device: DeviceId::new(DeviceType::Cpu, 0),
    };

    // Masked (capacity-form) Attention: unseeded before pinning and unseeded
    // without matched past-KV external bindings; seeded to physical capacity
    // once KV symbols are pinned and both past/present KV buffers match.
    let (graph, past_k, past_v, present_k, present_v) = build_attention_graph(true);
    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let mut external = ExternalBindings::default();
    let cap_shape = vec![1, 2, 16, 4];
    external
        .outputs
        .insert(present_k, make_ext_val(cap_shape.clone(), 0x1000));
    external
        .outputs
        .insert(present_v, make_ext_val(cap_shape.clone(), 0x1400));

    let mut resolved = FastMap::default();
    exec.seed_capacity_kv_output_shapes(&mut resolved, &external);
    assert!(
        !resolved.contains_key(&present_k) && !resolved.contains_key(&present_v),
        "growing-KV Attention must not seed present_k/present_v before pinning"
    );

    assert!(exec.pin_fixed_capacity_kv_capture_symbols() > 0);
    exec.seed_capacity_kv_output_shapes(&mut resolved, &external);
    assert!(
        !resolved.contains_key(&present_k) && !resolved.contains_key(&present_v),
        "Attention must not seed present_k/present_v without matching external past_k/past_v bindings"
    );

    external
        .inputs
        .insert(past_k, make_ext_val(cap_shape.clone(), 0x1000));
    external
        .inputs
        .insert(past_v, make_ext_val(cap_shape.clone(), 0x1400));
    exec.seed_capacity_kv_output_shapes(&mut resolved, &external);
    assert_eq!(resolved.get(&present_k), Some(&cap_shape));
    assert_eq!(resolved.get(&present_v), Some(&cap_shape));

    // Mask-less Attention is growing-KV, never capacity-form: must stay unseeded.
    let (maskless_graph, mpk, mpv, mk, mv) = build_attention_graph(false);
    let mut maskless_exec = crate::executor::session_build::build(
        maskless_graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(maskless_exec.pin_fixed_capacity_kv_capture_symbols(), 0);
    let mut maskless_resolved = FastMap::default();
    let mut maskless_ext = ExternalBindings::default();
    maskless_ext
        .inputs
        .insert(mpk, make_ext_val(cap_shape.clone(), 0x2000));
    maskless_ext
        .inputs
        .insert(mpv, make_ext_val(cap_shape.clone(), 0x2400));
    maskless_ext
        .outputs
        .insert(mk, make_ext_val(cap_shape.clone(), 0x2000));
    maskless_ext
        .outputs
        .insert(mv, make_ext_val(cap_shape.clone(), 0x2400));
    maskless_exec.seed_capacity_kv_output_shapes(&mut maskless_resolved, &maskless_ext);
    assert!(
        !maskless_resolved.contains_key(&mk) && !maskless_resolved.contains_key(&mv),
        "mask-less growing Attention must never seed physical capacity shapes"
    );
}

#[test]
fn segmented_replay_restores_captured_segment_views_for_eager_seam() {
    use crate::tensor::DeviceBindingSpec;
    use nxrt_ep_api::{
        CaptureSupport, Cost, DeviceBuffer, EpConfig, ExecutionProvider,
        ExecutionProviderCapabilities, Fence, Kernel, KernelMatch, Result as EpResult, TensorMut,
        TensorView, ViewOutput,
    };
    use nxrt_ir::{DeviceId, Shape, TensorLayout};
    use std::sync::Mutex;

    type RecordedOp = Box<dyn Fn() + Send + Sync>;

    struct SegmentedViewMockEp {
        cpu: Arc<dyn ExecutionProvider>,
        capturing: Mutex<bool>,
        segments: Mutex<Vec<Vec<RecordedOp>>>,
        replay_calls: Mutex<usize>,
    }

    impl SegmentedViewMockEp {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                cpu: auto_detect_cpu_ep().unwrap(),
                capturing: Mutex::new(false),
                segments: Mutex::new(Vec::new()),
                replay_calls: Mutex::new(0),
            })
        }
    }

    struct AddOneKernel {
        ep: Arc<SegmentedViewMockEp>,
    }

    impl Kernel for AddOneKernel {
        fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> EpResult<()> {
            let len: usize = inputs[0].shape.iter().product();
            let in_ptr = inputs[0].data.as_ptr::<f32>() as usize;
            let out_ptr = outputs[0].data.as_ptr::<f32>() as usize;
            let run = move || unsafe {
                let src = std::slice::from_raw_parts(in_ptr as *const f32, len);
                let dst = std::slice::from_raw_parts_mut(out_ptr as *mut f32, len);
                for i in 0..len {
                    dst[i] = src[i] + 1.0;
                }
            };
            if *self.ep.capturing.lock().unwrap() {
                self.ep
                    .segments
                    .lock()
                    .unwrap()
                    .last_mut()
                    .unwrap()
                    .push(Box::new(run));
            } else {
                run();
            }
            Ok(())
        }

        fn capture_support(&self) -> CaptureSupport {
            CaptureSupport::Supported
        }
    }

    struct ZeroCopyUnsqueezeKernel;

    impl Kernel for ZeroCopyUnsqueezeKernel {
        fn view_outputs(
            &self,
            inputs: &[TensorView<'_>],
            _output_shapes: &[Vec<usize>],
            _num_outputs: usize,
        ) -> Option<Vec<ViewOutput>> {
            let mut shape = Vec::with_capacity(inputs[0].shape.len() + 1);
            shape.push(1);
            shape.extend_from_slice(inputs[0].shape);
            let strides = vec![inputs[0].shape[0] as i64, 1];
            Some(vec![ViewOutput {
                input_index: 0,
                shape,
                strides,
                byte_offset: 0,
            }])
        }

        fn execute(&self, _inputs: &[TensorView], _outputs: &mut [TensorMut]) -> EpResult<()> {
            panic!("ZeroCopyUnsqueezeKernel must execute via view_outputs, not copy")
        }

        fn capture_support(&self) -> CaptureSupport {
            CaptureSupport::Supported
        }
    }

    struct EagerSeamDoubleKernel;

    impl Kernel for EagerSeamDoubleKernel {
        fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> EpResult<()> {
            let len: usize = inputs[0].shape.iter().product();
            unsafe {
                let src = std::slice::from_raw_parts(inputs[0].data.as_ptr::<f32>(), len);
                let dst = std::slice::from_raw_parts_mut(outputs[0].data.as_ptr::<f32>(), len);
                for i in 0..len {
                    dst[i] = src[i] * 2.0;
                }
            }
            Ok(())
        }

        fn capture_support(&self) -> CaptureSupport {
            CaptureSupport::unsupported("forced eager seam for segmented replay test")
        }
    }

    struct SharedMockEp(Arc<SegmentedViewMockEp>);

    impl ExecutionProvider for SharedMockEp {
        fn name(&self) -> &str {
            "segmented-view-mock"
        }
        fn device_type(&self) -> DeviceType {
            DeviceType::Cpu
        }
        fn device_id(&self) -> DeviceId {
            DeviceId::new(DeviceType::Cpu, 0)
        }
        fn initialize(&mut self, _config: &EpConfig) -> EpResult<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> EpResult<()> {
            Ok(())
        }
        fn capabilities(&self) -> ExecutionProviderCapabilities {
            ExecutionProviderCapabilities::stock()
        }
        fn supports_op(
            &self,
            op: &Node,
            _opset: u64,
            _shapes: &[Shape],
            _input_dtypes: &[DataType],
            _layouts: &[TensorLayout],
        ) -> KernelMatch {
            if matches!(
                op.op_type.as_str(),
                "AddOne" | "UnsqueezeView" | "EagerDouble"
            ) {
                KernelMatch::Supported {
                    cost: Cost::default(),
                    required_input_layouts: None,
                    output_layouts: Vec::new(),
                    workspace_planning: nxrt_ep_api::WorkspacePlanning::None,
                }
            } else {
                KernelMatch::Unsupported {
                    reason: "unsupported mock op".into(),
                }
            }
        }
        fn get_kernel(
            &self,
            op: &Node,
            _shapes: &[Vec<usize>],
            _opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            match op.op_type.as_str() {
                "AddOne" => Ok(Box::new(AddOneKernel {
                    ep: Arc::clone(&self.0),
                })),
                "UnsqueezeView" => Ok(Box::new(ZeroCopyUnsqueezeKernel)),
                "EagerDouble" => Ok(Box::new(EagerSeamDoubleKernel)),
                other => unreachable!("unexpected op {other}"),
            }
        }
        fn allocate(&self, bytes: usize, alignment: usize) -> EpResult<DeviceBuffer> {
            self.0.cpu.allocate(bytes, alignment)
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> EpResult<()> {
            self.0.cpu.deallocate(buffer)
        }
        fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> EpResult<()> {
            self.0.cpu.copy(src, dst, size)
        }
        fn copy_async(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            size: usize,
        ) -> EpResult<Fence> {
            self.0.cpu.copy_async(src, dst, size)
        }
        fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> EpResult<()> {
            self.0.cpu.copy_from_host(src, dst)
        }
        fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> EpResult<()> {
            self.0.cpu.copy_to_host(src, dst)
        }
        fn sync(&self) -> EpResult<()> {
            self.0.cpu.sync()
        }
        fn begin_device_graph_capture(&self, _kernels: &[&dyn Kernel]) -> EpResult<()> {
            *self.0.capturing.lock().unwrap() = true;
            self.0.segments.lock().unwrap().push(Vec::new());
            Ok(())
        }
        fn end_device_graph_capture(&self) -> EpResult<()> {
            *self.0.capturing.lock().unwrap() = false;
            Ok(())
        }
        fn abort_device_graph_capture(&self) -> EpResult<()> {
            *self.0.capturing.lock().unwrap() = false;
            Ok(())
        }
        fn replay_device_graph(&self) -> EpResult<()> {
            let count = self.0.segments.lock().unwrap().len();
            for i in 0..count {
                self.replay_device_graph_segment(i)?;
            }
            Ok(())
        }
        fn replay_device_graph_segment(&self, index: usize) -> EpResult<()> {
            *self.0.replay_calls.lock().unwrap() += 1;
            let segments = self.0.segments.lock().unwrap();
            for op in &segments[index] {
                op();
            }
            Ok(())
        }
        fn has_device_graph_in(&self, _slot: nxrt_ep_api::DeviceGraphSlot) -> EpResult<bool> {
            Ok(!self.0.segments.lock().unwrap().is_empty())
        }
        fn reset_device_graph(&self) -> EpResult<bool> {
            let mut segs = self.0.segments.lock().unwrap();
            let had = !segs.is_empty();
            segs.clear();
            Ok(had)
        }
    }

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    let a = graph.create_named_value("a", DataType::Float32, static_shape([2]));
    let v = graph.create_named_value("v", DataType::Float32, static_shape([1, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
    graph.add_output(y);

    graph.insert_node(Node::new(NodeId(0), "AddOne", vec![Some(x)], vec![a]));
    graph.insert_node(Node::new(NodeId(1), "UnsqueezeView", vec![Some(a)], vec![v]));
    graph.insert_node(Node::new(NodeId(2), "EagerDouble", vec![Some(v)], vec![y]));

    let state = SegmentedViewMockEp::new();
    let ep: Arc<dyn ExecutionProvider> = Arc::new(SharedMockEp(Arc::clone(&state)));
    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::clone(&ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let mut x_binding = DeviceIoBinding::allocate(
        Arc::clone(&ep),
        DeviceBindingSpec {
            input_name: "x".into(),
            bind_input: true,
            output_name: None,
            dtype: DataType::Float32,
            physical_shape: vec![2],
            logical_shape: vec![2],
            expose_logical_input_shape: false,
            decode_freeze_safe_mask: false,
            fixed_physical_strides: false,
            allocation_bytes: None,
            committed_ranges: None,
        },
    )
    .unwrap();
    let mut y_binding = DeviceIoBinding::allocate(
        Arc::clone(&ep),
        DeviceBindingSpec {
            input_name: "y".into(),
            bind_input: false,
            output_name: Some("y".into()),
            dtype: DataType::Float32,
            physical_shape: vec![1, 2],
            logical_shape: vec![1, 2],
            expose_logical_input_shape: false,
            decode_freeze_safe_mask: false,
            fixed_physical_strides: false,
            allocation_bytes: None,
            committed_ranges: None,
        },
    )
    .unwrap();

    let write_f32 = |binding: &mut DeviceIoBinding, vals: &[f32]| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        binding.write_bytes(0, &bytes).unwrap();
    };
    let read_f32 = |binding: &mut DeviceIoBinding| -> Vec<f32> {
        let bytes = binding.read_bytes().unwrap();
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    write_f32(&mut x_binding, &[1.0, 2.0]);
    write_f32(&mut y_binding, &[f32::NAN, f32::NAN]);
    let mut bindings = vec![x_binding, y_binding];

    // Step 1: eager warmup.
    exec.run_with_device_bindings(&[], &mut bindings).unwrap();
    assert_eq!(read_f32(&mut bindings[1]), vec![4.0, 6.0]);

    // Step 2: segmented capture (segment 0: AddOne + UnsqueezeView; seam: EagerDouble).
    write_f32(&mut bindings[1], &[f32::NAN, f32::NAN]);
    let cap = exec
        .try_capture_with_device_bindings(&[], &mut bindings)
        .unwrap();
    assert!(matches!(cap, DeviceGraphCaptureResult::Captured(_)));
    assert_eq!(exec.captured_segment_count(), 1);
    assert_eq!(exec.capture_segmentation().len(), 1);
    assert_eq!(read_f32(&mut bindings[1]), vec![4.0, 6.0]);
    assert!(!exec.buffers.contains_key(&v));

    // Step 3: segmented replay with NEW input bytes. Without view restoration,
    // `size_buffers` would allocate an uninitialized buffer for `v` and
    // `EagerDouble` would read garbage instead of `a` (`[11.0, 21.0]`).
    write_f32(&mut bindings[0], &[10.0, 20.0]);
    write_f32(&mut bindings[1], &[f32::NAN, f32::NAN]);
    assert!(exec.replay_device_graph(&mut bindings).unwrap());
    assert_eq!(read_f32(&mut bindings[1]), vec![22.0, 42.0]);
    assert!(
        !exec.buffers.contains_key(&v),
        "segmented replay must not allocate a dead buffer for a captured zero-copy view"
    );
    assert_eq!(*state.replay_calls.lock().unwrap(), 2);

    // Step 4: if the capture schedule is missing, replay must retire the graph
    // and return Ok(false) rather than falling through to whole-graph replay.
    exec.cap_mut().capture_schedule = None;
    assert!(
        !exec.replay_device_graph(&mut bindings).unwrap(),
        "replay with missing capture_schedule must retire and request recapture"
    );
    assert!(exec.cap().device_graph_token.is_none());
}

#[test]
fn view_capable_identity_materializes_into_external_output_binding() {
    use crate::tensor::DeviceBindingSpec;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y]));

    let ep = auto_detect_cpu_ep().unwrap();
    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::clone(&ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let mut x_binding = DeviceIoBinding::allocate(
        Arc::clone(&ep),
        DeviceBindingSpec {
            input_name: "x".into(),
            bind_input: true,
            output_name: None,
            dtype: DataType::Float32,
            physical_shape: vec![4],
            logical_shape: vec![4],
            expose_logical_input_shape: false,
            decode_freeze_safe_mask: false,
            fixed_physical_strides: false,
            allocation_bytes: None,
            committed_ranges: None,
        },
    )
    .unwrap();
    let mut y_binding = DeviceIoBinding::allocate(
        Arc::clone(&ep),
        DeviceBindingSpec {
            input_name: "y".into(),
            bind_input: false,
            output_name: Some("y".into()),
            dtype: DataType::Float32,
            physical_shape: vec![4],
            logical_shape: vec![4],
            expose_logical_input_shape: false,
            decode_freeze_safe_mask: false,
            fixed_physical_strides: false,
            allocation_bytes: None,
            committed_ranges: None,
        },
    )
    .unwrap();

    let input_vals = [1.5f32, -2.25, 3.0, 4.75];
    let in_bytes: Vec<u8> = input_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let nan_bytes: Vec<u8> = [f32::NAN; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    x_binding.write_bytes(0, &in_bytes).unwrap();
    y_binding.write_bytes(0, &nan_bytes).unwrap();

    let mut bindings = vec![x_binding, y_binding];
    exec.run_with_device_bindings(&[], &mut bindings).unwrap();

    let out_bytes = bindings[1].read_bytes().unwrap();
    let out_vals: Vec<f32> = out_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(out_vals, input_vals);
}


