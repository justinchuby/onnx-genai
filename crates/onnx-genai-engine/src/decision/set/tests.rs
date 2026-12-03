//! Native numerical/ownership tests over the committed dynamic ONNX head.
use super::*;
use onnx_runtime_memory_api::Tier;
use onnx_runtime_memory_governor::MemoryGovernor;
use std::sync::atomic::{AtomicBool, Ordering};

fn fixture(mode: &str, attention: &str, multi_label: bool) -> tempfile::TempDir {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/decision_sets");
    let dir = tempfile::tempdir().unwrap();
    for name in ["tokenizer.json", "model.onnx.textproto"] {
        std::fs::copy(root.join(name), dir.path().join(name)).unwrap();
    }
    let mut metadata: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("inference_metadata.json")).unwrap(),
    )
    .unwrap();
    let set = &mut metadata["profiles"]["decision_head"]["decision"]["set"];
    set["execution"] = if mode == "joint" {
        serde_json::json!({"mode":"joint"})
    } else {
        serde_json::json!({"mode":"packed","max_questions":2,"spoken":"reject"})
    };
    set["attention"] = serde_json::json!(attention);
    if multi_label {
        set["labels"][2] = serde_json::json!("hello world");
    }
    std::fs::write(
        dir.path().join("inference_metadata.json"),
        serde_json::to_vec_pretty(&metadata).unwrap(),
    )
    .unwrap();
    dir
}
fn engine(root: &std::path::Path) -> Engine {
    let mut config = crate::fixture_engine_config();
    config.decode_backend = crate::EngineDecodeBackend::Native;
    config.native_device = Some(crate::native_decode_device::NativeDecodeDevice::Cpu);
    config.limits.host_ram_limit = crate::ResourceLimit::Bytes(1024 * 1024);
    Engine::from_dir(root, config).unwrap()
}
fn request(engine: &Engine, first_instruction: &str) -> DecisionBatchRequest {
    let contract = Arc::new(decision_contract(engine.metadata()).unwrap().unwrap());
    let questions=[
        serde_json::json!({"type":"choice","instructions":first_instruction,"criteria":{"a":"hello","b":"world"}}),
        serde_json::json!({"type":"score","instructions":"world","criteria":["hello","world","the"]}),
        serde_json::json!({"type":"noul","instructions":"world","criteria":{"false":"hello","true":"world"}}),
    ].into_iter().map(|value|DecisionBatchQuestion { question:DecisionQuestion::from_value(&contract,value,NonZeroUsize::new(3).unwrap()).unwrap(),spoken:None }).collect();
    DecisionBatchRequest {
        state: serde_json::json!("hello"),
        media: Vec::new(),
        questions,
        limits: DecisionLimits {
            max_input_tokens: NonZeroUsize::new(64).unwrap(),
            ..Default::default()
        },
    }
}
/// Independent F64 oracle: explicit fixture embeddings, role weights, causal
/// visibility and per-question label softmax. No production layout/mask helper.
fn reference(
    packed: bool,
    bidirectional: bool,
    first: u32,
    multi_label: bool,
) -> (Vec<Vec<f64>>, usize) {
    let groups = if packed { vec![0..2, 2..3] } else { vec![0..3] };
    let options = [vec![4u32, 5], vec![4u32, 5, 6], vec![4u32, 5]];
    let mut answer = Vec::new();
    let mut usage = 0;
    for group in groups {
        let mut values = vec![0.0];
        let mut scopes = vec![0usize];
        let mut positions = Vec::new();
        for original in group.clone() {
            let scope = original + 1;
            let instruction = if original == 0 { first } else { 5 };
            let prefix_scale = [2.0, 3.0, 4.0][original];
            values.push((f64::from(instruction) - 4.0) / 8.0 * prefix_scale);
            scopes.push(scope);
            for &id in &options[original] {
                values.push((f64::from(id) - 4.0) / 8.0 * 5.0);
                scopes.push(scope);
            }
            values.push(0.25 * 6.0);
            scopes.push(scope);
            positions.push(values.len() - 1);
        }
        usage += values.len();
        for (local, original) in group.enumerate() {
            let position = positions[local];
            let allowed = (0..values.len())
                .filter(|&key| {
                    (bidirectional || key <= position)
                        && (!packed || scopes[key] == 0 || scopes[key] == original + 1)
                })
                .collect::<Vec<_>>();
            let context = allowed.iter().map(|&i| values[i]).sum::<f64>() / allowed.len() as f64;
            let groups = [
                vec![4u32],
                vec![5],
                if multi_label { vec![4, 5] } else { vec![6] },
            ];
            let scores = groups[..options[original].len()]
                .iter()
                .map(|group| {
                    context
                        * group
                            .iter()
                            .map(|&id| {
                                if id % 2 == 0 {
                                    f64::from(id + 1) / 16.0
                                } else {
                                    -f64::from(id + 1) / 16.0
                                }
                            })
                            .sum::<f64>()
                })
                .collect::<Vec<_>>();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exponentials = scores
                .iter()
                .map(|v| (v - maximum).exp())
                .collect::<Vec<_>>();
            let sum = exponentials.iter().sum::<f64>();
            answer.push(exponentials.into_iter().map(|v| v / sum).collect());
        }
    }
    (answer, usage)
}
fn assert_numeric(result: &DecisionBatchResult, expected: &[Vec<f64>], usage: usize) {
    assert_eq!(result.prompt_tokens(), usage);
    assert_eq!(result.answers().len(), expected.len());
    for (actual, expected) in result.answers().zip(expected) {
        assert_eq!(actual.probabilities().len(), expected.len());
        for (&actual, &expected) in actual.probabilities().iter().zip(expected) {
            assert!((actual - expected).abs() < 2e-6, "{actual} != {expected}");
        }
    }
}
#[test]
fn native_packed_sets_are_real_isolated_runs_with_unequal_labels_and_once_usage() {
    let dir = fixture("packed", "causal", false);
    let mut engine = engine(dir.path());
    let result = engine.decide_batch(request(&engine, "world")).unwrap();
    let (expected, usage) = reference(true, false, 5, false);
    assert_numeric(&result, &expected, usage);
    assert_eq!(usage, 15);
    assert_eq!(engine.native_component_run_count(), Some(2));
    let probabilities = result
        .answers()
        .map(|v| v.probabilities().to_vec())
        .collect::<Vec<_>>();
    assert!(matches!(
        result.answers().next().unwrap().answer(),
        DecisionAnswer::Choice { .. }
    ));
    assert!(matches!(
        result.answers().nth(1).unwrap().answer(),
        DecisionAnswer::Score { .. }
    ));
    assert!(matches!(
        result.answers().nth(2).unwrap().answer(),
        DecisionAnswer::Noul { .. }
    ));
    drop(result);
    let changed = engine.decide_batch(request(&engine, "tok31")).unwrap();
    let (expected, usage) = reference(true, false, 31, false);
    assert_numeric(&changed, &expected, usage);
    assert_ne!(
        changed.answers().next().unwrap().probabilities(),
        probabilities[0]
    );
    for (actual, previous) in changed.answers().skip(1).zip(&probabilities[1..]) {
        for (&a, &b) in actual.probabilities().iter().zip(previous) {
            assert!(
                (a - b).abs() < 2e-6,
                "question A leaked through the packed attention mask"
            );
        }
    }
}
#[test]
fn native_joint_sets_and_multitoken_labels_consume_actual_role_and_answer_ports() {
    for direction in ["causal", "bidirectional"] {
        let dir = fixture("joint", direction, true);
        let mut engine = engine(dir.path());
        let result = engine.decide_batch(request(&engine, "world")).unwrap();
        let (expected, usage) = reference(false, direction == "bidirectional", 5, true);
        assert_numeric(&result, &expected, usage);
        assert_eq!(usage, 14);
        assert_eq!(engine.native_component_run_count(), Some(1));
    }
}
fn records(
    manager: &onnx_runtime_memory_governor::ProcessMemoryManager,
) -> (Vec<String>, Vec<String>) {
    let snapshot = manager.snapshot().unwrap();
    let mut allocations = snapshot
        .allocations
        .into_iter()
        .map(|r| format!("{r:?}"))
        .collect::<Vec<_>>();
    allocations.sort();
    let mut external = snapshot
        .external_capacities
        .into_iter()
        .map(|r| format!("{r:?}"))
        .collect::<Vec<_>>();
    external.sort();
    (allocations, external)
}
#[test]
fn native_decision_batch_quota_and_after_first_set_cancel_keep_live_owners_and_both_ledgers() {
    let dir = fixture("packed", "causal", false);
    let mut engine = engine(dir.path());
    let scope = engine.processor_allocation_scope().unwrap();
    let mut live = scope
        .allocate::<f32>(3, ProcessorAllocationRole::Scratch)
        .unwrap();
    live.as_mut_slice().copy_from_slice(&[11., 22., 33.]);
    let pointer = live.as_slice().as_ptr();
    let memory = engine.governor().memory().clone();
    let manager = engine.governor().process_memory_manager();
    let baseline = (memory.used(Tier::Host), manager.process_used(Tier::Host));
    let original = records(&manager);
    let blocker = scope
        .reserve_external(
            memory.available(Tier::Host) - 64,
            ProcessorAllocationRole::Scratch,
        )
        .unwrap();
    let denied = (memory.used(Tier::Host), manager.process_used(Tier::Host));
    let denied_records = records(&manager);
    let error = match engine.decide_batch(request(&engine, "world")) {
        Ok(_) => panic!("real batch admission must refuse before model work"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("admit"));
    assert_eq!(engine.native_component_run_count(), Some(0));
    assert_eq!(
        (memory.used(Tier::Host), manager.process_used(Tier::Host)),
        denied
    );
    assert_eq!(records(&manager), denied_records);
    drop(blocker);
    assert_eq!(
        (memory.used(Tier::Host), manager.process_used(Tier::Host)),
        baseline
    );
    assert_eq!(records(&manager), original);
    let success = engine.decide_batch(request(&engine, "world")).unwrap();
    drop(success);
    assert_eq!(
        (memory.used(Tier::Host), manager.process_used(Tier::Host)),
        baseline
    );
    assert_eq!(records(&manager), original);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let first_committed = Arc::new(AtomicBool::new(false));
    let checkpoint = first_committed.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            checkpoint.store(true, Ordering::Release);
        }
        if boundary == GenerationBoundary::BeforeWorkflowNode && checkpoint.load(Ordering::Acquire)
        {
            cancel.cancel();
        }
        Ok(())
    });
    let before = engine.native_component_run_count().unwrap();
    let error = match engine.decide_batch_with_control(request(&engine, "world"), control) {
        Ok(_) => panic!("cancel after first actual set must not publish a batch"),
        Err(error) => error,
    };
    assert!(
        error.chain().any(|e| e.is::<crate::GenerationCancelled>()),
        "{error:#}"
    );
    assert_eq!(engine.native_component_run_count(), Some(before + 1));
    assert_eq!(
        (memory.used(Tier::Host), manager.process_used(Tier::Host)),
        baseline
    );
    assert_eq!(records(&manager), original);
    assert_eq!(live.as_slice().as_ptr(), pointer);
    assert_eq!(live.as_slice(), &[11., 22., 33.]);
    // Explicit teardown of this test-owned live control, after all failure
    // baselines/data checks. No pool trim or candidate-baseline relaxation.
    live.require_backing_release();
    drop(live);
}

#[test]
fn native_set_label_catalog_rejects_input_only_ids_even_when_position_not_offered() {
    let dir = fixture("joint", "causal", false);
    let path = dir.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["model"]["vocab"]["only"] = serde_json::json!(64);
    std::fs::write(&path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let path = dir.path().join("inference_metadata.json");
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    metadata["package"]["tokenizer"]["vocab_size"] = serde_json::json!(65);
    metadata["profiles"]["decision_head"]["decision"]["set"]["labels"][2] =
        serde_json::json!("only");
    std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
    let mut engine = engine(dir.path());
    let memory = engine.governor().memory().clone();
    let manager = engine.governor().process_memory_manager();
    let before = (memory.used(Tier::Host), manager.process_used(Tier::Host));
    let ids = records(&manager);
    let mut batch = request(&engine, "world");
    batch.questions.truncate(1); // Position 2 is authored but not offered.
    let error = match engine.decide_batch(batch) {
        Ok(_) => panic!("input-only label ID must be rejected before model work"),
        Err(error) => error,
    };
    let cause = format!("{error:#}");
    assert!(
        cause.contains("labels[2]") && cause.contains("64") && cause.contains("output head"),
        "{cause}"
    );
    assert_eq!(engine.native_component_run_count(), Some(0));
    assert_eq!(
        (memory.used(Tier::Host), manager.process_used(Tier::Host)),
        before
    );
    assert_eq!(records(&manager), ids);
}

#[test]
fn native_private_set_contract_rejects_explicit_ort_without_forward_or_accounting_changes() {
    let dir = fixture("packed", "causal", false);
    let mut config = crate::fixture_engine_config();
    config.decode_backend = crate::EngineDecodeBackend::Ort;
    config.limits.host_ram_limit = crate::ResourceLimit::Bytes(1024 * 1024);
    let mut engine = Engine::from_dir(dir.path(), config).unwrap();
    let memory = engine.governor().memory().clone();
    let manager = engine.governor().process_memory_manager();
    let before = (memory.used(Tier::Host), manager.process_used(Tier::Host));
    let ids = records(&manager);
    let error = match engine.decide_batch(request(&engine, "world")) {
        Ok(_) => panic!("ORT does not declare private Host storage"),
        Err(error) => error,
    };
    let cause = format!("{error:#}");
    assert!(
        cause.contains("private_host")
            && cause.contains("ORT private storage is not implemented")
            && cause.contains("--backend native --device cpu"),
        "{cause}"
    );
    assert_eq!(engine.native_component_run_count(), None);
    assert_eq!(
        (memory.used(Tier::Host), manager.process_used(Tier::Host)),
        before
    );
    assert_eq!(records(&manager), ids);
}
