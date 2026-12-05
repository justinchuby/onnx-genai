//! Native numerical/ownership tests over the committed dynamic ONNX head.
use super::*;
use crate::decision::set_layout::OutputLabelAuthority;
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
    let groups = if packed {
        vec![0..2, 2..3]
    } else {
        std::iter::once(0..3).collect::<Vec<_>>()
    };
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

#[test]
fn native_decision_batch_refusal_cancel_and_retry_preserve_live_data() {
    let dir = fixture("packed", "causal", false);
    let mut engine = engine(dir.path());
    let scope = engine.processor_allocation_scope().unwrap();
    let mut live = scope
        .allocate::<f32>(3, crate::ProcessorAllocationRole::Scratch)
        .unwrap();
    live.as_mut_slice().copy_from_slice(&[11., 22., 33.]);
    let pointer = live.as_slice().as_ptr();
    let memory = engine.governor().memory().clone();
    let holder = crate::engine::memory_plan::Holder::Activations;
    let blocker = memory
        .reserve(
            Tier::Host,
            memory.available(Tier::Host) - 64,
            holder.role(),
            holder.id(),
        )
        .unwrap();
    let error = match engine.decide_batch(request(&engine, "world")) {
        Ok(_) => panic!("large phase admission must refuse"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("decision batch input staging"));
    assert_eq!(engine.native_component_run_count(), Some(0));
    drop(blocker);
    let success = engine.decide_batch(request(&engine, "world")).unwrap();
    let (expected, usage) = reference(true, false, 5, false);
    assert_numeric(&success, &expected, usage);
    drop(success);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let committed = Arc::new(AtomicBool::new(false));
    let checkpoint = committed.clone();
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
        Ok(_) => panic!("cancelled batch must not publish answers"),
        Err(error) => error,
    };
    assert!(
        error
            .chain()
            .any(|error| error.is::<crate::GenerationCancelled>()),
        "{error:#}"
    );
    assert_eq!(engine.native_component_run_count(), Some(before + 1));
    assert_eq!(live.as_slice().as_ptr(), pointer);
    assert_eq!(live.as_slice(), &[11., 22., 33.]);
    let retry = engine.decide_batch(request(&engine, "world")).unwrap();
    assert_numeric(&retry, &expected, usage);
    assert_eq!(live.as_slice(), &[11., 22., 33.]);
}
#[test]
fn native_set_label_catalog_rejects_input_only_ids_even_when_position_not_offered() {
    let dir = fixture("joint", "causal", false);
    let path = dir.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["model"]["vocab"]["only"] = serde_json::json!(64);
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let path = dir.path().join("inference_metadata.json");
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    metadata["package"]["tokenizer"]["vocab_size"] = serde_json::json!(65);
    metadata["profiles"]["decision_head"]["decision"]["set"]["labels"][2] =
        serde_json::json!("only");
    std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
    let mut engine = engine(dir.path());
    let mut batch = request(&engine, "world");
    batch.questions.truncate(1);
    let error = match engine.decide_batch(batch) {
        Ok(_) => panic!("undefined output labels must fail before execution"),
        Err(error) => error,
    };
    let cause = format!("{error:#}");
    assert!(
        cause.contains("labels[2]") && cause.contains("64") && cause.contains("output head"),
        "{cause}"
    );
    assert_eq!(engine.native_component_run_count(), Some(0));
}
#[test]
fn native_private_set_contract_rejects_explicit_ort_without_forward() {
    let dir = fixture("packed", "causal", false);
    let mut config = crate::fixture_engine_config();
    config.decode_backend = crate::EngineDecodeBackend::Ort;
    let mut engine = Engine::from_dir(dir.path(), config).unwrap();
    let error = match engine.decide_batch(request(&engine, "world")) {
        Ok(_) => panic!("unsupported private storage backend must be explicit"),
        Err(error) => error,
    };
    let cause = format!("{error:#}");
    assert!(
        cause.contains("private_host") && cause.contains("ORT private storage is not implemented"),
        "{cause}"
    );
    assert_eq!(engine.native_component_run_count(), None);
}
#[test]
fn native_set_malformed_geometry_and_sparse_label_padding_are_pre_execution_invariants() {
    use crate::decision::set_layout::{OptionIndex, PieceRole, QuestionIndex, TokenizedPiece};
    let dir = fixture("joint", "causal", false);
    let path = dir.path().join("tokenizer.json");
    let mut source: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    source["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("<pad>");
    source["added_tokens"]
        .as_array_mut()
        .unwrap()
        .retain(|value| value["id"] != serde_json::json!(0));
    std::fs::write(path, serde_json::to_vec(&source).unwrap()).unwrap();
    let engine = engine(dir.path());
    let tokenizer = engine.workflow_runtime().package_tokenizer().unwrap();
    assert!(!tokenizer.token_id_inventory().contains(0));
    let contract = decision_contract(engine.metadata()).unwrap().unwrap();
    let (_, bound) = contract.label_output().unwrap();
    let authority =
        OutputLabelAuthority::for_fixed_head(tokenizer, NonZeroUsize::new(bound).unwrap());
    let make = || {
        vec![
            TokenizedPiece {
                role: PieceRole::Shared,
                tokens: vec![4],
            },
            TokenizedPiece {
                role: PieceRole::Question {
                    question: QuestionIndex(0),
                    kind: DecisionKind::Choice,
                },
                tokens: vec![5],
            },
            TokenizedPiece {
                role: PieceRole::Option {
                    question: QuestionIndex(0),
                    option: OptionIndex(0),
                },
                tokens: vec![4],
            },
            TokenizedPiece {
                role: PieceRole::Option {
                    question: QuestionIndex(0),
                    option: OptionIndex(1),
                },
                tokens: vec![5],
            },
            TokenizedPiece {
                role: PieceRole::Answer {
                    question: QuestionIndex(0),
                },
                tokens: vec![6],
            },
        ]
    };
    let declarations = || vec![(DecisionKind::Choice, vec![vec![4, 5], vec![6]])];
    for failure in 0..6 {
        let mut pieces = make();
        let mut declared = declarations();
        match failure {
            0 => {
                pieces.truncate(1);
                declared.clear();
            }
            1 => {
                pieces[1].role = PieceRole::Question {
                    question: QuestionIndex(0),
                    kind: DecisionKind::Score,
                }
            }
            2 => {
                pieces.remove(3);
            }
            3 => {
                pieces.pop();
            }
            4 => pieces.swap(2, 3),
            5 => pieces.push(TokenizedPiece {
                role: PieceRole::Answer {
                    question: QuestionIndex(0),
                },
                tokens: vec![6],
            }),
            _ => unreachable!(),
        }
        let error = SetLayout::assemble(
            pieces,
            declared,
            64,
            &authority,
            true,
            onnx_genai_metadata::DecisionAttentionDirection::Causal,
        )
        .unwrap_err();
        assert!(error.to_string().contains("decision"), "{error}");
    }
    let layout = SetLayout::assemble(
        make(),
        declarations(),
        64,
        &authority,
        true,
        onnx_genai_metadata::DecisionAttentionDirection::Causal,
    )
    .unwrap();
    let set = contract.spec().set.as_ref().unwrap();
    let values = layout_inputs(&layout, set).unwrap();
    let labels = values
        .iter()
        .find(|(name, _)| name == &set.inputs.label_ids)
        .unwrap()
        .1
        .to_vec_i64()
        .unwrap();
    let mask = values
        .iter()
        .find(|(name, _)| name == &set.inputs.label_mask)
        .unwrap()
        .1
        .to_vec_i64()
        .unwrap();
    assert_eq!(labels, vec![4, 5, 6, 6]);
    assert_eq!(mask, vec![1, 1, 1, 0]);
    assert!(labels.iter().all(|&id| {
        tokenizer
            .token_id_inventory()
            .contains(u32::try_from(id).unwrap())
    }));
    drop(values);
    assert_eq!(engine.native_component_run_count(), Some(0));
}

#[test]
fn native_joint_recipe_does_not_partition_local_template_fuel() {
    let dir = fixture("joint", "causal", false);
    let path = dir.path().join("inference_metadata.json");
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    metadata["profiles"]["decision_head"]["decision"]["set"]["recipe"]["shared"]["template"] = serde_json::json!(
        "{% for i in range(40) %}{% if i == 39 %}{{ state }}{% endif %}{% endfor %}"
    );
    std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
    let mut engine = engine(dir.path());
    let mut batch = request(&engine, "world");
    batch.limits.template.max_operations = std::num::NonZeroU64::new(1000).unwrap();
    let result = engine.decide_batch(batch).unwrap();
    let (expected, usage) = reference(false, false, 5, false);
    assert_numeric(&result, &expected, usage);
    assert_eq!(engine.native_component_run_count(), Some(1));
    let mut batch = request(&engine, "world");
    batch.limits.template.max_operations = std::num::NonZeroU64::new(1).unwrap();
    let error = match engine.decide_batch(batch) {
        Ok(_) => panic!("the local VM ceiling must still stop excessive template work"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("max_operations="));
    assert_eq!(engine.native_component_run_count(), Some(1));
}
mod media {
    include!("media_tests.rs");
}

#[test]
fn native_set_request_preparation_limits_are_typed_and_leave_forward_unstarted() {
    let dir = fixture("packed", "causal", false);
    let mut engine = engine(dir.path());
    for (bytes, tokens) in [(32, 64), (4096, 3)] {
        let mut batch = request(&engine, "world");
        batch.limits.template.max_output_bytes = NonZeroUsize::new(bytes).unwrap();
        batch.limits.max_input_tokens = NonZeroUsize::new(tokens).unwrap();
        batch.state = serde_json::json!("hello ".repeat(100));
        let error = match engine.decide_batch(batch) {
            Err(error) => error,
            Ok(_) => panic!("request limit must refuse"),
        };
        assert!(
            error.is::<crate::decision::DecisionPreparationError>(),
            "{error:#}"
        );
        assert_eq!(engine.native_component_run_count(), Some(0));
    }
    let result = engine.decide_batch(request(&engine, "world")).unwrap();
    let (expected, usage) = reference(true, false, 5, false);
    assert_numeric(&result, &expected, usage);
}

fn is_limit(error: &onnx_genai_model_io::ModelIoError) -> bool {
    let mut next: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(cause) = next {
        if cause.is::<onnx_genai_model_io::TemplateLimitError>() {
            return true;
        }
        next = cause.source();
    }
    false
}
#[test]
fn configured_render_limits_remain_typed_and_model_errors_remain_distinct() {
    let kwargs = std::collections::BTreeMap::new();
    for (source, bytes, operations) in [
        ("{{ 'abcdefgh' }}", 4, 1000),
        ("{% for x in range(100) %}x{% endfor %}", 1024, 1),
    ] {
        let error = onnx_genai_model_io::ChatTemplate::from_source(source)
            .render_with_limited_kwargs(
                &[],
                None,
                false,
                None,
                &kwargs,
                TemplateLimits {
                    max_output_bytes: std::num::NonZeroUsize::new(bytes).unwrap(),
                    max_operations: std::num::NonZeroU64::new(operations).unwrap(),
                },
            )
            .unwrap_err();
        assert!(is_limit(&error), "{error:#}");
    }
    for source in ["{% if", "{{ raise_exception('authored model failure') }}"] {
        let error = onnx_genai_model_io::ChatTemplate::from_source(source)
            .render_with_limited_kwargs(
                &[],
                None,
                false,
                None,
                &kwargs,
                TemplateLimits {
                    max_output_bytes: std::num::NonZeroUsize::new(1024).unwrap(),
                    max_operations: std::num::NonZeroU64::new(1000).unwrap(),
                },
            )
            .unwrap_err();
        assert!(!is_limit(&error), "{error:#}");
    }
}
