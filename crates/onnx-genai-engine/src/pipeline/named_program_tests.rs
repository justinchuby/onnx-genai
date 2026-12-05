//! Actual shared backbone / independent generation+decision executors.
use super::*;
use crate::{
    Engine, GeneratePrompt, GenerateRequest,
    decision::{DecisionInput, DecisionLimits, DecisionQuestion, PreparedDecision},
};
use std::sync::Arc;

fn package() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/shared_generation_decision");
    for entry in std::fs::read_dir(fixture)? {
        let entry = entry?;
        std::fs::copy(entry.path(), dir.path().join(entry.file_name()))?;
    }
    Ok(dir)
}

fn request() -> PipelineGenerateRequest {
    PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![
        2, 4, 6, 4, 5,
    ])))
}
fn features(engine: &mut Engine) -> anyhow::Result<Vec<f32>> {
    engine
        .run_pipeline_outputs(request())?
        .aggregate("generation.features")
        .context("root generation feature publication")?
        .to_vec_f32_lossy()
        .map_err(Into::into)
}
// Explicit named logical owner: None deliberately starts fresh per request.
fn stateful_features(engine: &mut Engine) -> anyhow::Result<Vec<f32>> {
    engine
        .run_pipeline_outputs(request().with_session_id("shared-program-rng"))?
        .aggregate("generation.features")
        .context("named root feature publication")?
        .to_vec_f32_lossy()
        .map_err(Into::into)
}
fn semantic_bytes(runtime: &WorkflowRuntime) -> anyhow::Result<Vec<(String, Vec<u8>)>> {
    runtime
        .backend
        .native_components
        .as_ref()
        .context("actual Native component owner")?
        .borrow_mut()
        .capture_execution_state()?
        .semantic_contents()
}
fn decide(
    engine: &mut Engine,
    path: &std::path::Path,
    state: &str,
) -> anyhow::Result<crate::decision::DecisionResult> {
    let contract = Arc::new(
        onnx_genai_metadata::decision::decision_contract(engine.metadata())?
            .context("named decision contract")?,
    );
    let question = DecisionQuestion::from_value(
        &contract,
        serde_json::json!({"type":"choice","instructions":"the","criteria":{"a":"hello","b":"world"}}),
        contract.spec().max_options,
    )?;
    let tokenizer = onnx_genai_model_io::Tokenizer::from_file(path.join("tokenizer.json"))?;
    let prepared = PreparedDecision::prepare(
        &tokenizer,
        DecisionInput::text(&serde_json::json!(state)),
        question,
        DecisionLimits::default(),
    )?;
    engine.decide(prepared)
}
#[test]
fn named_decision_and_generation_share_backbone_weights_but_not_rng_or_mutable_executors()
-> anyhow::Result<()> {
    let dir = package()?;
    let mut engine = Engine::from_dir(dir.path(), crate::fixture_engine_config())?;
    let mut control = Engine::from_dir(dir.path(), crate::fixture_engine_config())?;
    let stateless = features(&mut engine)?;
    assert_eq!(
        stateless,
        features(&mut engine)?,
        "None is intentionally a fresh logical owner per request"
    );
    let first = stateful_features(&mut engine)?;
    assert_eq!(first, stateful_features(&mut control)?);
    let judged = decide(&mut engine, dir.path(), "hello")?;
    assert!(judged.probabilities()[0] > judged.probabilities()[1]);
    let root = engine.workflow_runtime();
    let programs = root.worker.named_programs.borrow();
    let child = programs
        .get("judge")
        .context("actual named executor cached")?;
    let original = root.backend.native_components.as_ref().unwrap().borrow();
    let separate = child.backend.native_components.as_ref().unwrap().borrow();
    assert!(
        original.shares_program_weights(&separate, "backbone"),
        "same actual Arc WeightStore, not equal paths/outputs"
    );
    assert!(
        !std::ptr::eq(&*original, &*separate),
        "mutable Native set is program-local"
    );
    assert!(std::ptr::eq::<std::collections::BTreeMap<_, _>>(
        &*root.plan.workflow.components,
        &*child.plan.workflow.components
    ));
    drop(separate);
    drop(original);
    drop(programs);
    let second = stateful_features(&mut engine)?;
    assert_eq!(
        second,
        stateful_features(&mut control)?,
        "decision must not advance root RNG"
    );
    assert_ne!(
        first, second,
        "actual observable RNG state advanced in root"
    );
    let judged_other = decide(&mut engine, dir.path(), "world")?;
    assert!(judged_other.probabilities()[1] > judged_other.probabilities()[0]);
    assert_eq!(
        stateful_features(&mut engine)?,
        stateful_features(&mut control)?
    );
    let mut generated_request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 6, 4, 5]));
    generated_request.options.max_new_tokens = 1;
    let generated = engine.generate(generated_request.clone())?;
    assert_eq!(generated.token_ids.as_ref(), &[4]);
    let judged = decide(&mut engine, dir.path(), "hello")?;
    assert!(judged.probabilities()[0] > judged.probabilities()[1]);
    assert_eq!(engine.generate(generated_request)?.token_ids.as_ref(), &[4]);
    Ok(())
}
#[test]
fn named_program_late_cancel_restores_its_rng_and_keeps_root_outputs_then_retries()
-> anyhow::Result<()> {
    const SESSION: &str = "named-decision-rng";
    let dir = package()?;
    let mut engine = Engine::from_dir(dir.path(), crate::fixture_engine_config())?;
    let root_before = stateful_features(&mut engine)?;
    let root_bytes = semantic_bytes(engine.workflow_runtime())?;
    let root_publications = engine
        .workflow_runtime()
        .output_publication_state_for_test();
    let contract = onnx_genai_metadata::decision::decision_contract(engine.metadata())?.unwrap();
    // Warm a REAL committed named owner before failure, rather than resetting
    // None for both failure and retry (which could hide a missing rollback).
    engine.run_decision_program_outputs(&contract, request().with_session_id(SESSION))?;
    let child = engine
        .workflow_runtime()
        .worker
        .named_programs
        .borrow()
        .get("judge")
        .context("actual named executor cached")?
        .clone();
    let before = semantic_bytes(&child)?;
    let initial = child
        .backend
        .native_components
        .as_ref()
        .unwrap()
        .borrow()
        .initial_execution_state()?
        .semantic_contents()?;
    assert_ne!(
        before, initial,
        "warmup must advance actual semantic RNG state"
    );
    let runs_before = child
        .backend
        .native_components
        .as_ref()
        .unwrap()
        .borrow()
        .run_count();
    let cancel = GenerationControl::new().with_checkpoint(|boundary| {
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            anyhow::bail!("injected named precommit refusal");
        }
        Ok(())
    });
    let failed = engine.run_decision_program_outputs(
        &contract,
        request()
            .with_session_id(SESSION)
            .with_generation_control(cancel),
    );
    let error = match failed {
        Ok(_) => anyhow::bail!("late refusal must not publish named outputs"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("injected named precommit refusal"));
    assert!(
        child
            .backend
            .native_components
            .as_ref()
            .unwrap()
            .borrow()
            .run_count()
            > runs_before,
        "real backbone/head executed after the captured named baseline"
    );
    assert_eq!(
        semantic_bytes(&child)?,
        before,
        "actual named RNG payload restored after late refusal"
    );
    assert_eq!(
        semantic_bytes(engine.workflow_runtime())?,
        root_bytes,
        "child refusal leaves root semantic owner untouched"
    );
    assert_eq!(
        engine
            .workflow_runtime()
            .output_publication_state_for_test(),
        root_publications
    );
    let retry =
        engine.run_decision_program_outputs(&contract, request().with_session_id(SESSION))?;
    let actual = retry
        .aggregate("decision.probabilities")
        .unwrap()
        .to_vec_f32_lossy()?;
    let after_retry = semantic_bytes(&child)?;
    assert_ne!(
        after_retry, before,
        "successful retry actually advances the SAME named RNG owner"
    );
    let mut fresh = Engine::from_dir(dir.path(), crate::fixture_engine_config())?;
    fresh.run_decision_program_outputs(&contract, request().with_session_id(SESSION))?;
    let expected =
        fresh.run_decision_program_outputs(&contract, request().with_session_id(SESSION))?;
    assert_eq!(
        actual,
        expected
            .aggregate("decision.probabilities")
            .unwrap()
            .to_vec_f32_lossy()?,
        "failed turn restores named RNG before retry, not a fresh None reset"
    );
    let next =
        engine.run_decision_program_outputs(&contract, request().with_session_id(SESSION))?;
    let next_expected =
        fresh.run_decision_program_outputs(&contract, request().with_session_id(SESSION))?;
    assert_eq!(
        next.aggregate("decision.probabilities")
            .unwrap()
            .to_vec_f32_lossy()?,
        next_expected
            .aggregate("decision.probabilities")
            .unwrap()
            .to_vec_f32_lossy()?
    );
    assert_ne!(
        semantic_bytes(&child)?,
        after_retry,
        "subsequent same-owner turn continues rather than restarting"
    );
    assert_eq!(root_before.len(), 2);
    assert_eq!(semantic_bytes(engine.workflow_runtime())?, root_bytes);
    assert_eq!(
        engine
            .workflow_runtime()
            .output_publication_state_for_test(),
        root_publications
    );
    Ok(())
}

/// One actual decoder graph has a common immutable backbone and two heads.
/// Keeping both outputs in one graph exercises the hosted Core path, rather
/// than accidentally selecting the composite workflow loader.
fn hosted_package() -> anyhow::Result<tempfile::TempDir> {
    use onnx_genai_metadata::decoder_workflow::{DecoderFacts, decoder_workflow};
    use onnx_genai_metadata::schema::{DecoderAbi, TensorContract};
    let dir = package()?;
    let metadata_path = dir.path().join("inference_metadata.yaml");
    let mut document: serde_json::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata_path)?)?;
    let tensor = |value| serde_json::from_value::<TensorContract>(value);
    let facts = DecoderFacts {
        max_sequence_length: Some(32),
        port_contracts: std::collections::BTreeMap::from([
            (
                "input_ids".into(),
                tensor(
                    serde_json::json!({"dtype":"int64","shape":[1,"sequence"],"batch_layout":{"kind":"request_aligned","axis":0}}),
                )?,
            ),
            (
                "logits".into(),
                tensor(
                    serde_json::json!({"dtype":"float32","shape":[1,1,32],"batch_layout":{"kind":"request_aligned","axis":0}}),
                )?,
            ),
            (
                "past_key_values.0.key".into(),
                tensor(
                    serde_json::json!({"dtype":"float32","shape":[1,1,"past_sequence",2],"batch_layout":{"kind":"request_aligned","axis":0}}),
                )?,
            ),
            (
                "past_key_values.0.value".into(),
                tensor(
                    serde_json::json!({"dtype":"float32","shape":[1,1,"past_sequence",2],"batch_layout":{"kind":"request_aligned","axis":0}}),
                )?,
            ),
            (
                "present.0.key".into(),
                tensor(
                    serde_json::json!({"dtype":"float32","shape":[1,1,"total_sequence",2],"batch_layout":{"kind":"request_aligned","axis":0}}),
                )?,
            ),
            (
                "present.0.value".into(),
                tensor(
                    serde_json::json!({"dtype":"float32","shape":[1,1,"total_sequence",2],"batch_layout":{"kind":"request_aligned","axis":0}}),
                )?,
            ),
        ]),
    };
    let mut workflow = decoder_workflow(
        &DecoderAbi {
            token_input: Some("input_ids".into()),
            logits_output: Some("logits".into()),
            kv_inputs: Some(vec![
                "past_key_values.0.key".into(),
                "past_key_values.0.value".into(),
            ]),
            kv_outputs: Some(vec!["present.0.key".into(), "present.0.value".into()]),
            ..Default::default()
        },
        onnx_genai_metadata::ComponentImplementation::Onnx {
            artifact: "hosted.onnx.textproto".into(),
        },
        &facts,
    )?;
    // This fixture authors a current-version document, rather than preserving
    // the declaration omissions supported by the historical workflow builder.
    workflow.publication_mode_authored = true;
    for output in workflow.outputs.values_mut() {
        output.family_authored = true;
    }
    // Bind the complete actual graph interface even when generation does not
    // publish its decision head. The retained K/V are real feature histories:
    // the decision head reads the key history and logits read the value tail.
    for step in &mut workflow.steps {
        if let onnx_genai_metadata::WorkflowStep::Loop { steps, .. } = step {
            for step in steps {
                if let onnx_genai_metadata::WorkflowStep::Invoke {
                    component, outputs, ..
                } = step
                    && component.as_str() == "decoder"
                {
                    outputs.insert(
                        "probabilities".into(),
                        "step.unpublished_probabilities".into(),
                    );
                }
            }
        }
    }
    document["pipeline"]["workflow"] = serde_json::to_value(workflow)?;
    document["model"] = serde_json::json!({"vocab_size":32,"max_sequence_length":32});
    document["pipeline"]["additional_workflows"]["judge"]["steps"] = serde_json::json!([
        {"kind":"invoke","component":"decoder","inputs":{"input_ids":"question.ids","past_key_values.0.key":"question.empty_key","past_key_values.0.value":"question.empty_value"},"outputs":{"probabilities":"classified.probabilities","logits":"classified.unpublished_logits","present.0.key":"classified.unpublished_key","present.0.value":"classified.unpublished_value"}},
        {"kind":"emit","value":"classified.probabilities","output":"decision.probabilities","mode":"replace"}
    ]);
    // The extra head is a real declared graph output, not guessed by spelling.
    document["pipeline"]["workflow"]["components"]["decoder"]["ports"]["outputs"]["probabilities"] = serde_json::json!({"dtype":"float32","shape":[1,2],"batch_layout":{"kind":"request_aligned","axis":0}});
    for name in ["question.empty_key", "question.empty_value"] {
        document["pipeline"]["additional_workflows"]["judge"]["inputs"][name] = serde_json::json!({
            "contract":{"dtype":"float32","shape":[1,1,0,2],"batch_layout":{"kind":"request_aligned","axis":0}},
            "role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":[]
        });
    }
    std::fs::write(metadata_path, serde_yaml::to_string(&document)?)?;
    Ok(dir)
}

#[test]
fn declared_graph_source_never_falls_back_to_an_unrelated_onnx_file() -> anyhow::Result<()> {
    let dir = hosted_package()?;
    let path = dir.path().join("inference_metadata.yaml");
    let mut document: serde_json::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    document["pipeline"]["workflow"]["components"]["decoder"]["implementation"] =
        serde_json::to_value(onnx_genai_metadata::ComponentImplementation::Graph)?;
    std::fs::write(&path, serde_yaml::to_string(&document)?)?;
    let decoy = dir.path().join("decoder.onnx");
    std::fs::write(&decoy, b"not an admitted graph source")?;
    for with_decoy in [true, false] {
        if !with_decoy {
            std::fs::remove_file(&decoy)?;
        }
        let error = onnx_genai_model_io::ModelDirectory::load(dir.path()).unwrap_err();
        assert!(
            error.to_string().contains("prepared graph source"),
            "{error:#}"
        );
    }
    document["pipeline"]["workflow"]["components"]["decoder"]["implementation"] =
        serde_json::to_value(onnx_genai_metadata::ComponentImplementation::Onnx {
            artifact: "hosted.onnx.textproto".into(),
        })?;
    std::fs::write(&path, serde_yaml::to_string(&document)?)?;
    let loaded = onnx_genai_model_io::ModelDirectory::load(dir.path())?;
    assert_eq!(
        std::fs::canonicalize(loaded.model_path)?,
        std::fs::canonicalize(dir.path().join("hosted.onnx.textproto"))?
    );
    Ok(())
}

#[test]
fn hosted_native_named_decision_reuses_actual_loaded_backbone_and_generation_head()
-> anyhow::Result<()> {
    let dir = hosted_package()?;
    // An unrelated conventional filename cannot override the authored target.
    std::fs::write(dir.path().join("decoder.onnx"), b"not the declared graph")?;
    let mut engine = Engine::from_dir(dir.path(), crate::fixture_engine_config())?;
    assert!(
        engine
            .workflow_runtime()
            .backend
            .native_components
            .is_none(),
        "must exercise actual hosted decoder, not the composite loader"
    );
    let judged = decide(&mut engine, dir.path(), "hello")?;
    assert!(judged.probabilities()[0] > judged.probabilities()[1]);
    {
        let root = engine.workflow_runtime();
        let programs = root.worker.named_programs.borrow();
        let child = programs
            .get("judge")
            .context("cold-admitted hosted program")?;
        let set = child.backend.native_components.as_ref().unwrap().borrow();
        let sources = root.worker.hosted_program_sources.borrow();
        assert!(
            sources
                .as_ref()
                .context("original loaded decoder sources")?
                .shares_loaded_weights(&set, "decoder")
        );
    }
    let mut generated = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 6, 4, 5]));
    generated.options.max_new_tokens = 2;
    assert_eq!(
        engine.generate(generated.clone())?.token_ids.as_ref(),
        &[4, 4]
    );
    let judged_other = decide(&mut engine, dir.path(), "world")?;
    assert!(judged_other.probabilities()[1] > judged_other.probabilities()[0]);
    assert_eq!(engine.generate(generated)?.token_ids.as_ref(), &[4, 4]);
    Ok(())
}

/// Loaded graph owners, rather than stale artifact paths, admit a named child.
#[test]
fn named_graph_missing_loaded_source_refuses_cold_then_original_owner_retries() -> anyhow::Result<()>
{
    let dir = hosted_package()?;
    #[cfg(feature = "workflow-test-support")]
    let executions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let config = crate::fixture_engine_config();
    #[cfg(feature = "workflow-test-support")]
    let config = {
        let mut config = config;
        let observed = Arc::clone(&executions);
        config.workflow_provider_test_observer =
            Some(crate::WorkflowProviderTestObserver::new(move |_| {
                observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }));
        config
    };
    let mut engine = Engine::from_dir(dir.path(), config)?;
    let mut control = Engine::from_dir(dir.path(), crate::fixture_engine_config())?;
    let mut generation = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 6, 4, 5]));
    generation.options.max_new_tokens = 1;
    assert_eq!(
        engine.generate(generation.clone())?.token_ids,
        control.generate(generation.clone())?.token_ids
    );
    // Drop sibling executors that the warm-up may have admitted so this
    // missing-source attempt is genuinely cold.
    engine
        .workflow_runtime()
        .worker
        .named_programs
        .borrow_mut()
        .clear();
    // Turn the already admitted declaration into its true graph-source form.
    // There is no fake Onnx artifact in the named program after this point.
    engine
        .workflow_runtime_mut()
        .backend
        .models
        .directory
        .spec
        .workflow
        .components
        .get_mut("decoder")
        .context("hosted decoder declaration")?
        .implementation = onnx_genai_metadata::ComponentImplementation::Graph;
    engine
        .workflow_runtime_mut()
        .backend
        .models
        .directory
        .model_paths
        .clear();
    // The actual loaded session/source stays alive; deleting the former file
    // makes any accidental directory fallback observable instead of available.
    std::fs::remove_file(dir.path().join("hosted.onnx.textproto"))?;
    let original = engine
        .workflow_runtime()
        .worker
        .hosted_program_sources
        .borrow_mut()
        .take()
        .context("original admitted hosted graph source")?;
    *engine
        .workflow_runtime()
        .worker
        .hosted_program_sources
        .borrow_mut() = Some(original.subset(&std::collections::BTreeSet::new()));
    #[cfg(feature = "workflow-test-support")]
    let before = executions.load(std::sync::atomic::Ordering::SeqCst);
    let error = match engine.workflow_runtime().prepare_named_program("judge") {
        Ok(_) => {
            anyhow::bail!("missing Graph source must refuse before constructing a named executor")
        }
        Err(error) => error,
    };
    let cause = format!("{error:#}");
    assert!(
        cause.contains("component 'decoder'")
            && cause.contains("no original loaded graph/weight owner"),
        "{cause}"
    );
    assert!(
        engine
            .workflow_runtime()
            .worker
            .named_programs
            .borrow()
            .is_empty()
    );
    #[cfg(feature = "workflow-test-support")]
    assert_eq!(
        executions.load(std::sync::atomic::Ordering::SeqCst),
        before,
        "cold refusal must not invoke a provider/kernel"
    );
    // Restore the exact original admitted source capability, not a reloaded
    // file or synthesized empty source. Generation state must still match its control.
    *engine
        .workflow_runtime()
        .worker
        .hosted_program_sources
        .borrow_mut() = Some(original);
    assert_eq!(
        engine.generate(generation.clone())?.token_ids,
        control.generate(generation)?.token_ids
    );
    let judged = decide(&mut engine, dir.path(), "hello")?;
    assert!(judged.probabilities()[0] > judged.probabilities()[1]);
    let root = engine.workflow_runtime();
    let programs = root.worker.named_programs.borrow();
    let child = programs
        .get("judge")
        .context("healthy admitted Graph child")?;
    let child_set = child
        .backend
        .native_components
        .as_ref()
        .context("actual Native child")?
        .borrow();
    let sources = root.worker.hosted_program_sources.borrow();
    assert!(
        sources
            .as_ref()
            .context("retained original graph source")?
            .shares_loaded_weights(&child_set, "decoder")
    );
    assert!(
        child.backend.models.directory.model_paths.is_empty(),
        "Graph child must not create a file execution fallback"
    );
    #[cfg(feature = "workflow-test-support")]
    assert!(
        executions.load(std::sync::atomic::Ordering::SeqCst) > before,
        "healthy control must execute real provider work"
    );
    Ok(())
}
