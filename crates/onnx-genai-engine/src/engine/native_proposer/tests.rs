use super::*;
use crate::native_decode::{NativeDecodeDevice, NativeDecodeLoadOptions};
use onnx_genai_metadata::{DecoderAbi, KvOwnership, SequenceInputKind};
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{
    LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};
use sha2::{Digest, Sha256};
use std::path::Path;

const LIMIT: u64 = 4 * 1024 * 1024;
struct Fixture {
    root: tempfile::TempDir,
    books: Arc<LedgerGovernor>,
    manager: ProcessMemoryManager,
    resources: CpuMemoryResources,
    scope: ProcessorAllocationScope,
}
impl Fixture {
    fn new() -> anyhow::Result<Self> {
        let root = tempfile::tempdir()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            LIMIT,
            0,
        )));
        let manager = ProcessMemoryManager::new()?;
        let resources = CpuMemoryResources::default()
            .with_buffer_memory(CpuBufferMemory::governed(&manager, books.clone())?)?;
        let scope = ProcessorAllocationScope::external_host(books.clone(), &manager)?;
        Ok(Self {
            root,
            books,
            manager,
            resources,
            scope,
        })
    }
    fn decoder(&self, name: &str, delta: i64) -> anyhow::Result<NativeDecodeSession> {
        let path = self.root.path().join(name);
        write_graph(&path, delta)?;
        self.load_decoder(&path)
    }
    fn load_decoder(&self, path: &Path) -> anyhow::Result<NativeDecodeSession> {
        let io = DecoderAbi {
            sequence_source: Some(SequenceInputKind::TokenIds),
            kv_ownership: Some(KvOwnership::Owned),
            token_input: Some("tokens.any".into()),
            logits_output: Some("distribution.any".into()),
            kv_inputs: Some(vec!["kv.left".into(), "kv.right".into()]),
            kv_outputs: Some(vec!["cache.left".into(), "cache.right".into()]),
            ..DecoderAbi::default()
        };
        let mut decoder = NativeDecodeSession::load_with_resources(
            crate::native_model_source::NativeModelSource::File((path).to_path_buf()),
            NativeDecodeDevice::Cpu,
            NativeDecodeLoadOptions {
                onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
                state_scope: self.scope.clone(),
                parameter_overlay_sources: &[],
                external_mapping_admission: None,
                keyed_weight_files: &[],
                cpu_resources: self.resources.clone(),
                #[cfg(feature = "native-cuda")]
                cuda_offload_policy: None,
                #[cfg(feature = "native-cuda")]
                cuda_memory_governor: self.books.clone(),
                #[cfg(feature = "native-cuda")]
                process_memory_manager: self.manager.clone(),
                io: Some(&io),
                metadata_max_len: Some(64),
                key_sequence_lengths_policy: crate::decode::KeySequenceLengthsPolicy::Canonical,
                decode_precision: onnx_runtime_session::DecodePrecision::Model,
                decode_batch: Some(1),
            },
        )?;
        decoder.state_identity = Some(Sha256::digest(std::fs::read(path)?).into());
        Ok(decoder)
    }
    fn executor(&self) -> anyhow::Result<NativeDraftExecutor> {
        let tokenizer =
            br#"{"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"c":2},"unk_token":"a"}}"#;
        let identity = Sha256::digest(tokenizer).into();
        NativeDraftExecutor::new(
            self.decoder("draft.onnx.textproto", 0)?,
            NativeDraftVocabulary::identical(3, 3, identity, identity)?,
            self.scope.clone(),
            None,
        )
    }
}
fn write_graph(path: &Path, delta: i64) -> anyhow::Result<()> {
    std::fs::write(
        path,
        format!(
            r#"
ir_version: 9
opset_import {{ domain: "" version: 19 }}
graph {{
 name: "declared_independent_decoder"
 initializer {{ name: "offset" data_type: 7 int64_data: {delta} }}
 initializer {{ name: "vocabulary" data_type: 7 int64_data: 3 }}
 initializer {{ name: "scores" data_type: 1 dims: 2 float_data: 0 float_data: 20 }}
 initializer {{ name: "axes" data_type: 7 dims: 2 int64_data: 1 int64_data: 3 }}
 node {{ op_type: "Add" input: "tokens.any" input: "offset" output: "shifted" }}
 node {{ op_type: "Mod" input: "shifted" input: "vocabulary" output: "selected" }}
 node {{ op_type: "OneHot" input: "selected" input: "vocabulary" input: "scores" output: "onehot" attribute {{ name: "axis" type: INT i: -1 }} }}
 node {{ op_type: "RandomUniformLike" input: "onehot" output: "noise" attribute {{ name: "seed" type: FLOAT f: 7 }} }}
 node {{ op_type: "Add" input: "onehot" input: "noise" output: "distribution.any" }}
 node {{ op_type: "Cast" input: "tokens.any" output: "floating" attribute {{ name: "to" type: INT i: 1 }} }}
 node {{ op_type: "Unsqueeze" input: "floating" input: "axes" output: "current.rows" }}
 node {{ op_type: "Concat" input: "kv.left" input: "current.rows" output: "cache.left" attribute {{ name: "axis" type: INT i: 2 }} }}
 node {{ op_type: "Concat" input: "kv.right" input: "current.rows" output: "cache.right" attribute {{ name: "axis" type: INT i: 2 }} }}
 input {{ name: "tokens.any" type {{ tensor_type {{ elem_type: 7 shape {{ dim {{ dim_value: 1 }} dim {{ dim_param: "S" }} }} }} }} }}
 input {{ name: "kv.left" type {{ tensor_type {{ elem_type: 1 shape {{ dim {{ dim_value: 1 }} dim {{ dim_value: 1 }} dim {{ dim_param: "P" }} dim {{ dim_value: 1 }} }} }} }} }}
 input {{ name: "kv.right" type {{ tensor_type {{ elem_type: 1 shape {{ dim {{ dim_value: 1 }} dim {{ dim_value: 1 }} dim {{ dim_param: "P" }} dim {{ dim_value: 1 }} }} }} }} }}
 output {{ name: "distribution.any" type {{ tensor_type {{ elem_type: 1 shape {{ dim {{ dim_value: 1 }} dim {{ dim_param: "S" }} dim {{ dim_value: 3 }} }} }} }} }}
 output {{ name: "cache.left" type {{ tensor_type {{ elem_type: 1 shape {{ dim {{ dim_value: 1 }} dim {{ dim_value: 1 }} dim {{ dim_param: "T" }} dim {{ dim_value: 1 }} }} }} }} }}
 output {{ name: "cache.right" type {{ tensor_type {{ elem_type: 1 shape {{ dim {{ dim_value: 1 }} dim {{ dim_value: 1 }} dim {{ dim_param: "T" }} dim {{ dim_value: 1 }} }} }} }} }}
}}
"#
        ),
    )?;
    Ok(())
}
fn selected(rows: &crate::logits_batch::LogitsBatch) -> anyhow::Result<TokenId> {
    Ok(TokenId::try_from(
        crate::speculative::argmax(rows.last().context("target omitted logits")?)
            .context("target emitted empty row")?,
    )?)
}
fn same_state(left: &NativeDraftState, right: &NativeDraftState) {
    assert_eq!(left.materialized_tokens(), right.materialized_tokens());
    assert_eq!(left.native_snapshot().len(), right.native_snapshot().len());
    assert_eq!(
        left.native_snapshot().host_contents(),
        right.native_snapshot().host_contents()
    );
    assert_eq!(
        left.native_snapshot().cpu_kv_snapshot(),
        right.native_snapshot().cpu_kv_snapshot()
    );
    assert_eq!(
        left.native_snapshot().semantic_contents(),
        right.native_snapshot().semantic_contents()
    );
    assert_eq!(left.cached_next_logits(), right.cached_next_logits());
}

#[test]
fn independent_draft_rejection_commits_real_branch_and_snapshot_continuation() -> anyhow::Result<()>
{
    let fixture = Fixture::new()?;
    let control_fixture = Fixture::new()?;
    let executor = fixture.executor()?;
    let control = control_fixture.executor()?;
    assert!(executor.has_semantic_execution_state()?);
    let mut target = fixture.decoder("target.onnx.textproto", 1)?;
    let context = [0, 1];
    let next = selected(&target.decode(&context, 0)?)?;
    assert_eq!(
        next, 2,
        "target must actually disagree with the independent draft"
    );
    let proposal = executor.prepare_proposal(&context, 3, &target, None)?;
    assert_eq!(proposal.tokens().as_slice(), &[1, 1, 1]);
    assert!(
        executor.lock().is_err(),
        "an active proposal owns its physical executor"
    );
    let history = [0, 1, next];
    proposal.commit_verified(NativeVerifiedProposerCommit::from_target(
        &history, &target,
    )?)?;
    control
        .prepare_proposal(&context, 1, &target, None)?
        .commit_verified(NativeVerifiedProposerCommit::from_target(
            &history, &target,
        )?)?;
    let saved = executor.capture_state()?;
    same_state(&saved, &control.capture_state()?);
    assert_eq!(
        saved.materialized_tokens(),
        &context,
        "selected correction remains explicitly unmaterialized"
    );
    drop(target.decode(&[next], context.len())?);
    let future_context = [0, 1, next];
    let proposed = executor.prepare_proposal(&future_context, 2, &target, None)?;
    let expected = proposed.tokens().clone();
    let expected_distribution = proposed
        .physical
        .logits
        .clone()
        .context("real draft continuation omitted its next-token values")?;
    proposed.abort()?;
    executor.restore_state(&saved)?;
    let repeated = executor.prepare_proposal(&future_context, 2, &target, None)?;
    assert_eq!(repeated.tokens().as_slice(), expected.as_slice());
    assert_eq!(
        repeated
            .physical
            .logits
            .as_ref()
            .context("restored draft omitted its continuation values")?
            .as_slice(),
        expected_distribution.as_slice(),
        "actual RNG continuation must match, not only an argmax token"
    );
    repeated.abort()?;
    same_state(&executor.capture_state()?, &saved);
    Ok(())
}

#[test]
fn fully_accepted_draft_materializes_exact_target_cursor_and_preserves_pending_token()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let control_fixture = Fixture::new()?;
    let executor = fixture.executor()?;
    let control = control_fixture.executor()?;
    let mut target = fixture.decoder("target.onnx.textproto", 0)?;
    let context = [0, 1];
    drop(target.decode(&context, 0)?);
    let proposal = executor.prepare_proposal(&context, 3, &target, None)?;
    let accepted = proposal.tokens().clone();
    for &token in accepted.as_slice() {
        let position = target.current_len();
        drop(target.decode(&[token], position)?);
    }
    let history = [0, 1, 1, 1, 1, 1];
    proposal.commit_verified(NativeVerifiedProposerCommit::from_target(
        &history, &target,
    )?)?;
    {
        let mut physical = control.lock()?;
        physical.sync_context(&context, None)?;
        for &token in accepted.as_slice() {
            physical.forward(&[token], None)?;
        }
    }
    let state = executor.capture_state()?;
    same_state(&state, &control.capture_state()?);
    assert_eq!(
        state.materialized_tokens(),
        &history[..target.current_len()]
    );
    assert_eq!(state.materialized_tokens().len() + 1, history.len());
    Ok(())
}

#[test]
fn draft_postforward_failure_and_dropped_proposal_restore_real_rng_and_kv_before_retry()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let executor = fixture.executor()?;
    let mut target = fixture.decoder("target.onnx.textproto", 1)?;
    let context = [0, 1];
    drop(target.decode(&context, 0)?);
    let initial = executor.capture_state()?;
    executor.lock()?.fail_after_forward = true;
    let error = executor
        .prepare_proposal(&context, 3, &target, None)
        .err()
        .expect("actual postforward failure must propagate");
    assert!(format!("{error:#}").contains("after actual forward"));
    assert_eq!(executor.lock()?.completed_decodes, 1);
    same_state(&executor.capture_state()?, &initial);
    let proposal = executor.prepare_proposal(&context, 2, &target, None)?;
    let expected = proposal.tokens().clone();
    drop(proposal);
    assert_eq!(executor.lock()?.completed_decodes, 3);
    same_state(&executor.capture_state()?, &initial);
    let retry = executor.prepare_proposal(&context, 2, &target, None)?;
    assert_eq!(retry.tokens().as_slice(), expected.as_slice());
    retry.abort()?;
    same_state(&executor.capture_state()?, &initial);
    Ok(())
}

#[test]
fn draft_whole_entry_pressure_denies_before_forward_and_retained_state_owns_last_grant()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let memory = fixture
        .resources
        .buffer_memory()
        .context("managed draft fixture Host memory")?
        .clone();
    let executor = fixture.executor()?;
    let mut target = fixture.decoder("target.onnx.textproto", 1)?;
    let context = [0, 1];
    let next = selected(&target.decode(&context, 0)?)?;
    let before = executor.capture_state()?;
    let blocker = fixture.scope.allocate::<u8>(
        usize::try_from(fixture.books.available(Tier::Host))?,
        ProcessorAllocationRole::Scratch,
    )?;
    assert!(
        executor
            .prepare_proposal(&context, 2, &target, None)
            .is_err()
    );
    assert_eq!(executor.lock()?.completed_decodes, 0);
    drop(blocker);
    same_state(&executor.capture_state()?, &before);
    let history = [0, 1, next];
    executor
        .prepare_proposal(&context, 2, &target, None)?
        .commit_verified(NativeVerifiedProposerCommit::from_target(
            &history, &target,
        )?)?;
    let retained = executor.capture_state()?;
    let alias = retained.clone();
    let used = fixture.books.used(Tier::Host);
    assert!(used >= retained.bytes()?);
    drop(retained);
    drop(before);
    drop(executor);
    drop(target);
    let live = alias.bytes()?;
    let tokens = alias.materialized_tokens().to_vec();
    let idle = memory.retained_bytes();
    assert_eq!(fixture.books.used(Tier::Host), live + idle);
    assert_eq!(fixture.manager.process_used(Tier::Host), live + idle);
    assert_eq!(memory.trim_idle(u64::MAX)?, idle);
    assert_eq!(alias.materialized_tokens(), tokens);
    assert_eq!(fixture.books.used(Tier::Host), live);
    assert_eq!(fixture.manager.process_used(Tier::Host), live);
    drop(alias);
    let idle = memory.retained_bytes();
    assert_eq!(fixture.books.used(Tier::Host), idle);
    assert_eq!(fixture.manager.process_used(Tier::Host), idle);
    assert_eq!(memory.trim_idle(u64::MAX)?, idle);
    assert_eq!(fixture.books.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    assert!(fixture.manager.snapshot()?.allocations.is_empty());
    Ok(())
}

#[test]
fn draft_metadata_and_foreign_provider_refuse_before_mutation() -> anyhow::Result<()> {
    assert!(NativeDraftVocabulary::identical(3, 3, [1; 32], [2; 32]).is_err());
    assert!(NativeDraftVocabulary::identical(3, 4, [1; 32], [1; 32]).is_err());
    let fixture = Fixture::new()?;
    let other_fixture = Fixture::new()?;
    let executor = fixture.executor()?;
    let other = other_fixture.executor()?;
    let state = executor.capture_state()?;
    let baseline = other.capture_state()?;
    let error = other.restore_state(&state).unwrap_err();
    assert!(format!("{error:#}").contains("another loaded provider/model/vocabulary"));
    same_state(&other.capture_state()?, &baseline);
    let initial = executor.initial_state()?;
    executor.validate_state(&initial)?;
    Ok(())
}

#[test]
fn draft_feedback_from_another_target_rolls_back_tentative_branch_before_retry()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let executor = fixture.executor()?;
    let mut target = fixture.decoder("target.onnx.textproto", 1)?;
    let mut other = fixture.decoder("other.target.onnx.textproto", 1)?;
    let context = [0, 1];
    let next = selected(&target.decode(&context, 0)?)?;
    drop(other.decode(&context, 0)?);
    let before = executor.capture_state()?;
    let proposal = executor.prepare_proposal(&context, 2, &target, None)?;
    let history = [0, 1, next];
    let error = proposal
        .commit_verified(NativeVerifiedProposerCommit::from_target(&history, &other)?)
        .unwrap_err();
    assert!(format!("{error:#}").contains("another target executor"));
    same_state(&executor.capture_state()?, &before);
    executor
        .prepare_proposal(&context, 2, &target, None)?
        .commit_verified(NativeVerifiedProposerCommit::from_target(
            &history, &target,
        )?)?;
    assert_eq!(executor.capture_state()?.materialized_tokens(), &context);
    Ok(())
}

#[test]
fn draft_admission_requires_real_matching_host_funding_and_graph_vocabulary() -> anyhow::Result<()>
{
    let fixture = Fixture::new()?;
    let foreign = Fixture::new()?;
    let decoder = fixture.decoder("domain.onnx.textproto", 0)?;
    let used = fixture.books.used(Tier::Host);
    let error = NativeDraftExecutor::new(
        decoder,
        NativeDraftVocabulary::identical(3, 3, [7; 32], [7; 32])?,
        foreign.scope.clone(),
        None,
    )
    .err()
    .expect("foreign Host/process funding must fail admission");
    assert!(format!("{error:#}").contains("different allocation authorities"));
    assert!(
        fixture.books.used(Tier::Host) <= used,
        "rejected decoder can refund its own load buffers"
    );
    let error = NativeDraftExecutor::new(
        fixture.decoder("vocab.onnx.textproto", 0)?,
        NativeDraftVocabulary::identical(2, 2, [7; 32], [7; 32])?,
        fixture.scope.clone(),
        None,
    )
    .err()
    .expect("graph vocabulary mismatch must fail admission");
    assert!(
        format!("{error:#}").contains("proposer vocabulary 2 disagrees")
            && format!("{error:#}").contains("distribution.any' width 3")
    );
    Ok(())
}

#[test]
fn draft_shared_model_arc_retains_one_physical_owner_and_complete_logical_boundaries()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let executor = Arc::new(fixture.executor()?);
    let shared = executor.clone();
    let initial = shared.capture_state()?;
    let mut target = fixture.decoder("target.onnx.textproto", 1)?;
    let context = [0, 1];
    let next = selected(&target.decode(&context, 0)?)?;
    let proposal = executor.prepare_proposal(&context, 2, &target, None)?;
    let error = shared
        .capture_state()
        .expect_err("another Arc must respect the active physical proposal guard");
    assert!(format!("{error:#}").contains("active proposal"));
    let history = [0, 1, next];
    proposal.commit_verified(NativeVerifiedProposerCommit::from_target(
        &history, &target,
    )?)?;
    let committed = shared.capture_state()?;
    executor.restore_state(&initial)?;
    same_state(&shared.capture_state()?, &initial);
    shared.restore_state(&committed)?;
    same_state(&executor.capture_state()?, &committed);
    drop(executor);
    assert_eq!(shared.capture_state()?.materialized_tokens(), &context);
    Ok(())
}

#[test]
fn ordinary_draft_uses_actual_provider_identity_without_opt_in_file_hashes() -> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let mut decoder = fixture.decoder("local.draft.onnx.textproto", 0)?;
    decoder.state_identity = None;
    let executor = NativeDraftExecutor::new(
        decoder,
        NativeDraftVocabulary::identical(3, 3, [9; 32], [9; 32])?,
        fixture.scope.clone(),
        None,
    )?;
    let mut target = fixture.decoder("local.target.onnx.textproto", 1)?;
    target.state_identity = None;
    let context = [0, 1];
    let next = selected(&target.decode(&context, 0)?)?;
    let history = [0, 1, next];
    executor
        .prepare_proposal(&context, 2, &target, None)?
        .commit_verified(NativeVerifiedProposerCommit::from_target(
            &history, &target,
        )?)?;
    let state = executor.capture_state()?;
    assert!(state.0.artifact.is_none());
    assert_eq!(state.materialized_tokens(), &context);
    executor.restore_state(&state)?;
    Ok(())
}

#[test]
fn vocabulary_compatibility_uses_actual_id_tables_and_preserves_input_only_ids()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let target_path = fixture.root.path().join("target-tokenizer.json");
    let draft_path = fixture.root.path().join("draft-tokenizer.json");
    let different_path = fixture.root.path().join("different-tokenizer.json");
    std::fs::write(
        &target_path,
        r#"{"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"c":2,"input.only":7},"unk_token":"a"}}"#,
    )?;
    std::fs::write(
        &draft_path,
        r#"{ "model": { "unk_token":"a", "vocab":{"input.only":7,"c":2,"b":1,"a":0}, "type":"WordLevel" } }"#,
    )?;
    std::fs::write(
        &different_path,
        r#"{"model":{"type":"WordLevel","vocab":{"a":0,"b":2,"c":1,"input.only":7},"unk_token":"a"}}"#,
    )?;
    let target_tokenizer = onnx_genai_model_io::Tokenizer::from_file(target_path)?;
    let draft_tokenizer = onnx_genai_model_io::Tokenizer::from_file(draft_path)?;
    let different_tokenizer = onnx_genai_model_io::Tokenizer::from_file(different_path)?;
    assert!(
        NativeDraftVocabulary::from_tokenizers(3, 3, &target_tokenizer, &different_tokenizer)
            .is_err()
    );
    let vocabulary =
        NativeDraftVocabulary::from_tokenizers(3, 3, &target_tokenizer, &draft_tokenizer)?;
    let executor = NativeDraftExecutor::new(
        fixture.decoder("input-only.draft.onnx.textproto", 0)?,
        vocabulary,
        fixture.scope.clone(),
        None,
    )?;
    let mut target = fixture.decoder("input-only.target.onnx.textproto", 1)?;
    let context = [0, 7];
    let next = selected(&target.decode(&context, 0)?)?;
    let history = [0, 7, next];
    executor
        .prepare_proposal(&context, 2, &target, None)?
        .commit_verified(NativeVerifiedProposerCommit::from_target(
            &history, &target,
        )?)?;
    assert_eq!(executor.capture_state()?.materialized_tokens(), &context);
    Ok(())
}

#[test]
fn explicit_full_draft_restore_can_recover_recorded_poison_without_replay() -> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let executor = fixture.executor()?;
    let mut target = fixture.decoder("poison-target.onnx.textproto", 1)?;
    let context = [0, 1];
    let next = selected(&target.decode(&context, 0)?)?;
    let history = [0, 1, next];
    executor
        .prepare_proposal(&context, 2, &target, None)?
        .commit_verified(NativeVerifiedProposerCommit::from_target(
            &history, &target,
        )?)?;
    let before = executor.capture_state()?;
    executor.require_execution_state()?;
    executor.poison_execution_state("injected composite participant rollback marker".into())?;
    assert!(executor.require_execution_state().is_err());
    assert!(executor.capture_state().is_err());
    assert!(executor.has_semantic_execution_state().is_err());
    executor.validate_state(&before)?;
    executor.restore_state(&before)?;
    executor.require_execution_state()?;
    same_state(&executor.capture_state()?, &before);
    executor.poison_execution_state("recorded failure before explicit reset".into())?;
    let initial = executor.initial_state()?;
    executor.restore_state(&initial)?;
    executor.require_execution_state()?;
    same_state(&executor.capture_state()?, &initial);
    Ok(())
}

fn draft_directory(fixture: &Fixture) -> anyhow::Result<onnx_genai_model_io::ModelDirectory> {
    draft_directory_with_limit(fixture, 64)
}
fn draft_directory_with_limit(
    fixture: &Fixture,
    limit: usize,
) -> anyhow::Result<onnx_genai_model_io::ModelDirectory> {
    let model_path = fixture.root.path().join("package-draft.onnx.textproto");
    write_graph(&model_path, 0)?;
    let io = DecoderAbi {
        sequence_source: Some(SequenceInputKind::TokenIds),
        kv_ownership: Some(KvOwnership::Owned),
        token_input: Some("tokens.any".into()),
        logits_output: Some("distribution.any".into()),
        kv_inputs: Some(vec!["kv.left".into(), "kv.right".into()]),
        kv_outputs: Some(vec!["cache.left".into(), "cache.right".into()]),
        ..DecoderAbi::default()
    };
    // Sequence length varies between prompt prefill and one-token steps.
    // Declare actual per-invocation dynamic dimensions, not one global
    // workflow symbol accidentally unifying the prompt and emitted token.
    let mut port_contracts = std::collections::BTreeMap::new();
    for (name, dtype, shape) in [
        ("tokens.any", "int64", serde_json::json!([1, "Any"])),
        (
            "distribution.any",
            "float32",
            serde_json::json!([1, "Any", 3]),
        ),
        ("kv.left", "float32", serde_json::json!([1, 1, "Any", 1])),
        ("kv.right", "float32", serde_json::json!([1, 1, "Any", 1])),
        ("cache.left", "float32", serde_json::json!([1, 1, "Any", 1])),
        (
            "cache.right",
            "float32",
            serde_json::json!([1, 1, "Any", 1]),
        ),
    ] {
        let contract: onnx_genai_metadata::TensorContract =
            serde_json::from_value(serde_json::json!({
                "dtype":dtype, "shape":shape, "batch_layout":{"kind":"request_aligned","axis":0}
            }))?;
        port_contracts.insert(name.into(), contract);
    }
    let workflow = onnx_genai_metadata::decoder_workflow::decoder_workflow(
        &io,
        onnx_genai_metadata::ComponentImplementation::Onnx {
            artifact: "package-draft.onnx.textproto".into(),
        },
        &onnx_genai_metadata::decoder_workflow::DecoderFacts {
            max_sequence_length: Some(limit),
            port_contracts,
        },
    )?;
    let metadata_path = fixture.root.path().join("inference_metadata.json");
    let mut authored = serde_json::json!({
        "schema_version": "v1.6", "model": {"vocab_size":3,"max_sequence_length":limit},
        "package": {"tokenizer":{"special_tokens":{"eos_token_id":[0]}}},
        "pipeline": {"workflow":workflow}
    });
    authored["pipeline"]["workflow"]["outputs"]["tokens"]["family"] =
        serde_json::json!({"kind":"materialized"});
    std::fs::write(&metadata_path, serde_json::to_vec(&authored)?)?;
    let tokenizer_path = fixture.root.path().join("tokenizer.json");
    std::fs::write(
        &tokenizer_path,
        r#"{"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"c":2},"unk_token":"a"}}"#,
    )?;
    Ok(onnx_genai_model_io::ModelDirectory {
        root: fixture.root.path().into(),
        model_path,
        tokenizer_asset: onnx_genai_model_io::TokenizerAsset::json_file(tokenizer_path),
        metadata_path: Some(metadata_path),
        genai_config_path: None,
    })
}
fn draft_load_resources(fixture: &Fixture) -> NativeDraftLoadResources {
    NativeDraftLoadResources {
        onnx_load_limits: onnx_runtime_loader::OnnxLoadLimits::default(),
        cpu: fixture.resources.clone(),
        mapping: None,
        scope: fixture.scope.clone(),
        #[cfg(feature = "native-cuda")]
        governor: fixture.books.clone(),
        #[cfg(feature = "native-cuda")]
        process: fixture.manager.clone(),
    }
}
#[test]
fn draft_package_load_uses_canonical_ports_and_actual_tokenizer_and_executes() -> anyhow::Result<()>
{
    let fixture = Fixture::new()?;
    let directory = draft_directory(&fixture)?;
    let tokenizer = directory.tokenizer_asset.load()?;
    let mut target = fixture.decoder("package-target.onnx.textproto", 1)?;
    let executor = NativeDraftExecutor::load_package(
        &directory,
        &target,
        &tokenizer,
        3,
        &crate::EngineConfig::default(),
        draft_load_resources(&fixture),
    )?;
    let context = [0, 1];
    let next = selected(&target.decode(&context, 0)?)?;
    let history = [0, 1, next];
    executor
        .prepare_proposal(&context, 2, &target, None)?
        .commit_verified(NativeVerifiedProposerCommit::from_target(
            &history, &target,
        )?)?;
    assert_eq!(executor.capture_state()?.materialized_tokens(), &context);
    Ok(())
}
#[test]
fn draft_package_rejects_bad_metadata_and_graph_width_before_target_forward() -> anyhow::Result<()>
{
    let fixture = Fixture::new()?;
    let directory = draft_directory(&fixture)?;
    let tokenizer = directory.tokenizer_asset.load()?;
    let target = fixture.decoder("package-rejection-target.onnx.textproto", 1)?;
    let error = NativeDraftExecutor::load_package(
        &directory,
        &target,
        &tokenizer,
        4,
        &crate::EngineConfig::default(),
        draft_load_resources(&fixture),
    )
    .err()
    .expect("the target's actual graph width must agree with its declared vocabulary");
    assert!(
        format!("{error:#}").contains("target vocabulary"),
        "{error:#}"
    );
    assert_eq!(target.current_len(), 0);
    let path = directory.metadata_path.as_ref().unwrap();
    let original = std::fs::read(path)?;
    let mut metadata: serde_json::Value = serde_json::from_slice(&original)?;
    metadata["model"]["vocab_size"] = serde_json::json!(4);
    std::fs::write(path, serde_json::to_vec(&metadata)?)?;
    let error = NativeDraftExecutor::load_package(
        &directory,
        &target,
        &tokenizer,
        3,
        &crate::EngineConfig::default(),
        draft_load_resources(&fixture),
    )
    .err()
    .expect("mismatched graph vocabulary must fail admission");
    assert!(format!("{error:#}").contains("disagrees"), "{error:#}");
    assert_eq!(target.current_len(), 0);
    std::fs::write(path, b"{ malformed metadata")?;
    let error = NativeDraftExecutor::load_package(
        &directory,
        &target,
        &tokenizer,
        3,
        &crate::EngineConfig::default(),
        draft_load_resources(&fixture),
    )
    .err()
    .expect("an existing invalid metadata file cannot silently default");
    assert!(format!("{error:#}").contains("metadata"), "{error:#}");
    assert_eq!(target.current_len(), 0);
    std::fs::write(path, original)?;
    NativeDraftExecutor::load_package(
        &directory,
        &target,
        &tokenizer,
        3,
        &crate::EngineConfig::default(),
        draft_load_resources(&fixture),
    )?;
    Ok(())
}

#[test]
fn draft_model_dispatch_retains_complete_private_state_even_without_node_semantics()
-> anyhow::Result<()> {
    use crate::engine::model::NativeProposerModel;
    use crate::engine::native_proposer_state::NativeProposerState;
    let fixture = Fixture::new()?;
    let path = fixture
        .root
        .path()
        .join("stateless-kv-draft.onnx.textproto");
    write_graph(&path, 0)?;
    let source = std::fs::read_to_string(&path)?;
    let source = source
        .lines()
        .filter(|line| {
            !line.contains(r#"op_type: "RandomUniformLike""#) && !line.contains(r#"input: "noise""#)
        })
        .collect::<Vec<_>>()
        .join("\n");
    let source = source.replace(
        r#" name: "declared_independent_decoder""#,
        r#" name: "declared_independent_decoder"
 node { op_type: "Identity" input: "onehot" output: "distribution.any" }"#,
    );
    std::fs::write(&path, source)?;
    let executor = Arc::new(NativeDraftExecutor::new(
        fixture.load_decoder(&path)?,
        NativeDraftVocabulary::identical(3, 3, [7; 32], [7; 32])?,
        fixture.scope.clone(),
        None,
    )?);
    assert!(
        !executor.has_semantic_execution_state()?,
        "the actual decoder must have no mutable node-state participant"
    );
    let model = NativeProposerModel::Draft(executor.clone());
    assert!(model.as_mtp().is_none());
    assert!(Arc::ptr_eq(model.as_draft().unwrap(), &executor));
    assert!(
        NativeProposerState::requires_owner_retention(Some(&model))?,
        "node-state absence is not a proof that private KV/logits can be discarded"
    );
    let initial = NativeProposerState::initial(Some(&model))?;
    let mut target = fixture.decoder("stateless-proposer-target.onnx.textproto", 1)?;
    let context = [0, 1];
    let next = selected(&target.decode(&context, 0)?)?;
    let history = [0, 1, next];
    executor
        .prepare_proposal(&context, 2, &target, None)?
        .commit_verified(NativeVerifiedProposerCommit::from_target(
            &history, &target,
        )?)?;
    let committed = NativeProposerState::capture(Some(&model))?;
    assert!(committed.bytes()? > initial.bytes()?);
    assert_eq!(committed.participant_name(), Some("native.draft"));
    assert!(committed.validate(None).is_err());
    assert!(NativeProposerState::None.validate(Some(&model)).is_err());
    initial.restore(Some(&model))?;
    assert!(executor.capture_state()?.materialized_tokens().is_empty());
    committed.restore(Some(&model))?;
    assert_eq!(executor.capture_state()?.materialized_tokens(), &context);
    let NativeProposerState::Draft(expected) = &committed else {
        unreachable!()
    };
    same_state(&executor.capture_state()?, expected);
    Ok(())
}

#[test]
fn draft_actual_control_cancels_after_proposal_and_feedback_forward_and_preserves_initialized_state()
-> anyhow::Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let fixture = Fixture::new()?;
    let executor = fixture.executor()?;
    let mut target = fixture.decoder("controlled-target.onnx.textproto", 1)?;
    let context = [0, 1];
    let next = selected(&target.decode(&context, 0)?)?;
    let history = [0, 1, next];
    executor
        .prepare_proposal(&context, 2, &target, None)?
        .commit_verified(NativeVerifiedProposerCommit::from_target(
            &history, &target,
        )?)?;
    let before = executor.capture_state()?;
    let next_selected = selected(&target.decode(&[next], context.len())?)?;
    let future_history = [0, 1, next, next_selected];
    let count = executor.lock()?.completed_decodes;
    let cancelled = crate::GenerationControl::new();
    cancelled.cancel();
    let error = executor
        .prepare_proposal(&history, 2, &target, Some(&cancelled))
        .err()
        .expect("already cancelled control must reject before a draft forward");
    assert!(
        error
            .downcast_ref::<crate::pipeline::GenerationCancelled>()
            .is_some()
    );
    assert_eq!(executor.lock()?.completed_decodes, count);
    same_state(&executor.capture_state()?, &before);
    let base = crate::GenerationControl::new();
    let signal = base.clone();
    let cancel_after_forward = base.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::AfterDecoderForward {
            signal.cancel();
        }
        Ok(())
    });
    let error = executor
        .prepare_proposal(&history, 2, &target, Some(&cancel_after_forward))
        .err()
        .expect("cancellation after a real proposal forward must abort");
    assert!(
        error
            .downcast_ref::<crate::pipeline::GenerationCancelled>()
            .is_some()
    );
    assert_eq!(executor.lock()?.completed_decodes, count + 1);
    same_state(&executor.capture_state()?, &before);
    let feedback_phase = Arc::new(AtomicBool::new(false));
    let phase = feedback_phase.clone();
    let base = crate::GenerationControl::new();
    let signal = base.clone();
    let cancel_feedback = base.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::AfterDecoderForward
            && phase.load(Ordering::Acquire)
        {
            signal.cancel();
        }
        Ok(())
    });
    let proposal = executor.prepare_proposal(&history, 2, &target, Some(&cancel_feedback))?;
    feedback_phase.store(true, Ordering::Release);
    let error=proposal.commit_verified(NativeVerifiedProposerCommit::from_target(&future_history,&target)?).expect_err("cancellation during the actual accepted-branch forward must restore its pre-proposal boundary");
    assert!(
        error
            .downcast_ref::<crate::pipeline::GenerationCancelled>()
            .is_some()
    );
    same_state(&executor.capture_state()?, &before);
    executor
        .prepare_proposal(&history, 2, &target, None)?
        .commit_verified(NativeVerifiedProposerCommit::from_target(
            &future_history,
            &target,
        )?)?;
    assert_eq!(executor.capture_state()?.materialized_tokens(), &history);
    Ok(())
}

fn package_engine(
    target: &onnx_genai_model_io::ModelDirectory,
    draft: Option<&onnx_genai_model_io::ModelDirectory>,
) -> anyhow::Result<crate::Engine> {
    crate::Engine::from_dir(
        &target.root,
        crate::EngineConfig {
            decode_backend: crate::EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_state_files: crate::NativeStateFilePolicy::Disabled,
            draft_model: draft.map(|directory| directory.root.clone()),
            num_speculative_tokens: 3,
            native_max_sessions: 4,
            ..Default::default()
        },
    )
}
fn draft_request(tokens: &[TokenId], count: usize) -> crate::GenerateRequest {
    crate::GenerateRequest {
        prompt: crate::GeneratePrompt::TokenIds(tokens.to_vec()),
        options: crate::GenerateOptions {
            session_prompt_mode: crate::SessionPromptMode::Full,
            greedy: true,
            max_new_tokens: count,
            stop_on_eos: false,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            top_p: 1.0,
            top_k: 0,
            ..Default::default()
        },
    }
}
fn loaded_draft(engine: &crate::Engine) -> anyhow::Result<Arc<NativeDraftExecutor>> {
    Ok(engine
        .native_proposer
        .as_ref()
        .and_then(crate::engine::model::NativeProposerModel::as_draft)
        .context("test requires an actually loaded independent Draft owner")?
        .clone())
}
fn remove_random_from_fixture(path: &Path) -> anyhow::Result<()> {
    let source = std::fs::read_to_string(path)?;
    let source = source
        .lines()
        .filter(|line| {
            !line.contains(r#"op_type: "RandomUniformLike""#) && !line.contains(r#"input: "noise""#)
        })
        .collect::<Vec<_>>()
        .join("\n");
    let source = source.replace(
        r#" name: "declared_independent_decoder""#,
        r#" name: "declared_independent_decoder"
 node { op_type: "Identity" input: "onehot" output: "distribution.any" }"#,
    );
    std::fs::write(path, source)?;
    Ok(())
}

#[test]
fn native_engine_default_draft_executes_real_independent_graph_and_commits_exact_prefix_before_callbacks()
-> anyhow::Result<()> {
    let target_fixture = Fixture::new()?;
    let draft_fixture = Fixture::new()?;
    let target = draft_directory(&target_fixture)?;
    let draft = draft_directory(&draft_fixture)?;
    write_graph(&target.model_path, 1)?;
    let mut engine = package_engine(&target, Some(&draft))?;
    let mut plain = package_engine(&target, None)?;
    assert!(engine._environment.is_none());
    assert!(engine.draft.is_none());
    assert!(engine.ort_mtp.is_none());
    assert!(matches!(
        engine.speculative_mode,
        crate::SpeculativeMode::DraftModel
    ));
    assert!(
        engine
            .native_session
            .as_ref()
            .unwrap()
            .state_identity
            .is_none()
    );
    let head = loaded_draft(&engine)?;
    assert!(head.capture_state()?.0.artifact.is_none());
    let mut events = Vec::new();
    let result = engine.generate_with_control_callbacks(
        draft_request(&[0, 1], 4),
        crate::GenerationControl::new(),
        None,
        Some(&mut |event| {
            events.push(event);
            Ok(())
        }),
    )?;
    let ordinary = plain.generate(draft_request(&[0, 1], 4))?;
    assert_eq!(result.token_ids, ordinary.token_ids);
    assert_eq!(
        events
            .iter()
            .map(|event| event.token_id)
            .collect::<Vec<_>>(),
        result.token_ids
    );
    assert_eq!(events.last().unwrap().timings, result.timings);
    let stats = result
        .timings
        .context("Draft timing report")?
        .speculative
        .context("actual Draft must run")?;
    assert!(stats.proposed_tokens > 0);
    assert_eq!(
        stats.accepted_tokens, 0,
        "different graph offsets must force actual rejection"
    );
    let mut prefix = vec![0, 1];
    prefix.extend_from_slice(&result.token_ids[..result.token_ids.len() - 1]);
    let committed = head.capture_state()?;
    assert_eq!(committed.materialized_tokens(), prefix);
    assert_eq!(
        committed.native_snapshot().len(),
        engine.native_session.as_ref().unwrap().current_len()
    );
    assert!(head.lock()?.completed_decodes > 0);
    let mut reference = draft_fixture.load_decoder(&draft.model_path)?;
    reference.bind_semantic_payload_scope(draft_fixture.scope.clone())?;
    let mut rows = reference.decode(&[0, 1], 0)?;
    for &token in &result.token_ids[..result.token_ids.len() - 1] {
        rows = reference.decode(&[token], reference.current_len())?;
    }
    assert_eq!(
        committed.cached_next_logits().unwrap(),
        rows.last().unwrap()
    );
    let expected = reference.snapshot_past()?;
    assert_eq!(
        committed.native_snapshot().semantic_contents(),
        expected.semantic_contents()
    );
    assert_eq!(
        committed.native_snapshot().host_contents(),
        expected.host_contents()
    );
    assert_eq!(
        committed.native_snapshot().cpu_kv_snapshot(),
        expected.cpu_kv_snapshot()
    );
    Ok(())
}

#[test]
fn native_engine_draft_cancel_after_real_proposal_restores_main_and_initialized_private_state_without_publication()
-> anyhow::Result<()> {
    let target_fixture = Fixture::new()?;
    let draft_fixture = Fixture::new()?;
    let target = draft_directory(&target_fixture)?;
    let draft = draft_directory(&draft_fixture)?;
    write_graph(&target.model_path, 1)?;
    let mut engine = package_engine(&target, Some(&draft))?;
    let mut reference = package_engine(&target, Some(&draft))?;
    let id = engine.create_session()?;
    let reference_id = reference.create_session()?;
    engine.generate_in_session(id, draft_request(&[0, 1], 2))?;
    reference.generate_in_session(reference_id, draft_request(&[0, 1], 2))?;
    let history = engine.native_sessions[&id].tokens.clone();
    let version = engine.native_sessions[&id].commit_version;
    let head = loaded_draft(&engine)?;
    let before = head.capture_state()?;
    let decodes = head.lock()?.completed_decodes;
    let before_main = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let base = crate::GenerationControl::new();
    let signal = base.clone();
    let control = base.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::AfterProposer {
            signal.cancel();
        }
        Ok(())
    });
    let mut delivered = 0;
    let error = engine
        .generate_in_session_with_control_callbacks(
            id,
            draft_request(&history, 3),
            control,
            None,
            Some(&mut |_| {
                delivered += 1;
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(
        error
            .downcast_ref::<crate::pipeline::GenerationCancelled>()
            .is_some(),
        "{error:#}"
    );
    assert_eq!(delivered, 0);
    assert!(
        head.lock()?.completed_decodes > decodes,
        "reach the actual independent proposal before cancellation"
    );
    assert_eq!(
        engine.native_sessions[&id].tokens.as_ref(),
        history.as_ref()
    );
    assert_eq!(engine.native_sessions[&id].commit_version, version);
    same_state(&head.capture_state()?, &before);
    let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(after.len(), before_main.len());
    assert_eq!(after.host_contents(), before_main.host_contents());
    assert_eq!(after.cpu_kv_snapshot(), before_main.cpu_kv_snapshot());
    assert_eq!(after.semantic_contents(), before_main.semantic_contents());
    let actual = engine.generate_in_session(id, draft_request(&history, 3))?;
    let expected = reference.generate_in_session(reference_id, draft_request(&history, 3))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    same_state(
        &head.capture_state()?,
        &loaded_draft(&reference)?.capture_state()?,
    );
    Ok(())
}

#[test]
fn native_engine_stateless_draft_private_owner_pressure_refuses_before_reset_and_preserves_source()
-> anyhow::Result<()> {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::MemoryGovernor;
    let target_fixture = Fixture::new()?;
    let draft_fixture = Fixture::new()?;
    let target = draft_directory(&target_fixture)?;
    let draft = draft_directory(&draft_fixture)?;
    write_graph(&target.model_path, 1)?;
    remove_random_from_fixture(&target.model_path)?;
    remove_random_from_fixture(&draft.model_path)?;
    let mut engine = package_engine(&target, Some(&draft))?;
    let source = engine.create_session()?;
    let destination = engine.create_session()?;
    engine.generate_in_session(source, draft_request(&[0, 1, 2, 0, 1, 2, 0, 1], 2))?;
    assert!(
        !engine
            .native_session
            .as_mut()
            .unwrap()
            .has_semantic_node_state()?
    );
    let head = loaded_draft(&engine)?;
    assert!(!head.has_semantic_execution_state()?);
    let before_head = head.capture_state()?;
    assert!(!before_head.materialized_tokens().is_empty());
    assert!(before_head.cached_next_logits().is_some());
    let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let bytes = engine
        .native_session
        .as_mut()
        .unwrap()
        .snapshot_reservation_bytes()?;
    assert!(bytes > 0);
    let history = engine.native_sessions[&source].tokens.clone();
    let version = engine.native_sessions[&source].commit_version;
    let memory = engine.governor.memory().clone();
    let registry = memory
        .pressure_registry(Tier::Host)
        .context("Draft actual Host authority pressure registry")?;
    registry.validate(memory.authority_id(Tier::Host), Tier::Host)?;
    registry.reclaim(u64::MAX)?;
    let used = memory.used(Tier::Host);
    let available = memory.available(Tier::Host);
    assert!(available > bytes);
    let pressure = crate::engine::native_session_snapshot::reserve(&memory, available - bytes / 2)?;
    assert!(
        memory.available(Tier::Host) < bytes,
        "actual complete-owner authority must deny the real requested capture"
    );
    let error = engine
        .generate_in_session(destination, draft_request(&[1, 2], 1))
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("admit dormant Native owner state"),
        "must refuse whole-owner admission rather than an unrelated quota: {error:#}"
    );
    drop(pressure);
    assert_eq!(memory.used(Tier::Host), used);
    assert_eq!(engine.native_active_session, Some(source));
    assert_eq!(engine.native_sessions[&source].commit_version, version);
    assert_eq!(
        engine.native_sessions[&source].tokens.as_ref(),
        history.as_ref()
    );
    same_state(&head.capture_state()?, &before_head);
    let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(after.len(), before.len());
    assert_eq!(after.host_contents(), before.host_contents());
    assert_eq!(after.cpu_kv_snapshot(), before.cpu_kv_snapshot());
    engine.generate_in_session(destination, draft_request(&[1, 2], 1))?;
    engine.generate_in_session(source, draft_request(&history, 1))?;
    Ok(())
}

#[test]
fn native_engine_missing_draft_model_refuses_request_before_any_actual_forward()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let directory = draft_directory(&fixture)?;
    let mut engine = package_engine(&directory, None)?;
    let metrics = Arc::new(crate::execution_metrics::ExecutionMetrics::default());
    let _worker =
        crate::execution_metrics::ExecutionObservation::Enabled(metrics.clone()).enter_worker();
    let owner = metrics.queued();
    let mut request = draft_request(&[0, 1], 2);
    request.options.execution_ticket = Some(owner.ticket());
    request.options.speculative_mode = Some(crate::SpeculativeMode::DraftModel);
    let error = engine.generate(request).unwrap_err();
    assert!(format!("{error:#}").contains("draft_model"), "{error:#}");
    let actual = metrics.snapshot();
    assert_eq!(actual.ordinary_forwards, 0);
    assert_eq!(actual.draft_tokens, 0);
    assert_eq!(actual.predicted_tokens, 0);
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
    Ok(())
}

#[test]
fn native_engine_draft_context_limit_falls_back_without_changing_closed_private_state()
-> anyhow::Result<()> {
    let target_fixture = Fixture::new()?;
    let draft_fixture = Fixture::new()?;
    let target = draft_directory(&target_fixture)?;
    let draft = draft_directory_with_limit(&draft_fixture, 2)?;
    write_graph(&target.model_path, 1)?;
    let mut engine = package_engine(&target, Some(&draft))?;
    let mut ordinary = package_engine(&target, None)?;
    let head = loaded_draft(&engine)?;
    let mut at_limit = None;
    let mut forwards_at_limit = None;
    let mut emitted = 0;
    let result = engine.generate_with_control_callbacks(
        draft_request(&[0], 4),
        crate::GenerationControl::new(),
        None,
        Some(&mut |_| {
            emitted += 1;
            if emitted == 2 {
                at_limit = Some(head.capture_state()?);
                forwards_at_limit = Some(head.lock()?.completed_decodes);
            }
            if emitted > 2 {
                same_state(&head.capture_state()?, at_limit.as_ref().unwrap());
                assert_eq!(head.lock()?.completed_decodes, forwards_at_limit.unwrap());
            }
            Ok(())
        }),
    )?;
    let expected = ordinary.generate(draft_request(&[0], 4))?;
    assert_eq!(result.token_ids, expected.token_ids);
    assert_eq!(emitted, 4);
    assert_eq!(head.capture_state()?.materialized_tokens().len(), 2);
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 4);
    assert!(result.timings.unwrap().speculative.unwrap().proposed_tokens > 0);
    Ok(())
}

#[test]
fn draft_portable_actual_payload_restart_and_imported_funding_survive_capsule_drop()
-> anyhow::Result<()> {
    use crate::native_decode::NativeStateFileLimits;
    let source_fixture = Fixture::new()?;
    let source = source_fixture.executor()?;
    let mut target = source_fixture.decoder("target.onnx.textproto", 1)?;
    let context = [0, 1];
    let next = selected(&target.decode(&context, 0)?)?;
    source
        .prepare_proposal(&context, 2, &target, None)?
        .commit_verified(NativeVerifiedProposerCommit::from_target(
            &[0, 1, next],
            &target,
        )?)?;
    let captured = source.capture_state()?;
    let limits = NativeStateFileLimits::default();
    let layout = captured.portable_layout(limits, source_fixture.books.as_ref())?;
    let metadata = serde_json::to_vec(&layout)?;
    let mut payload = Vec::new();
    assert_eq!(
        captured.write_portable_payload(&layout, &mut payload)?,
        layout.payload_bytes()?
    );
    let destination_fixture = Fixture::new()?;
    let destination = destination_fixture.executor()?;
    let holder = crate::engine::Holder::NativeSessionSnapshot;
    let raw = Arc::new(destination_fixture.books.reserve(
        Tier::Host,
        metadata.len() as u64,
        holder.role(),
        holder.id(),
    )?);
    let proof = destination.validate_portable_layout(
        serde_json::from_slice(&metadata)?,
        limits,
        destination_fixture.books.as_ref(),
    )?;
    let mut input = payload.as_slice();
    let publication =
        crate::native_file_publication::NativeFilePublication::new(&destination.lock()?.scope);
    let imported = destination.read_portable_payload(
        proof,
        &mut input,
        destination_fixture.books.as_ref(),
        raw.clone(),
        publication.read_lease(),
    )?;
    publication.commit();
    assert!(input.is_empty());
    same_state(&captured, &imported);
    assert!(source.validate_state(&imported).is_err());
    destination.restore_state(&imported)?;
    let funding = Arc::downgrade(imported.0.portable_funding.as_ref().unwrap());
    drop(imported);
    assert!(
        funding.upgrade().is_some(),
        "the actual restored executor must own imported codec/JSON grants"
    );
    let recaptured = destination.capture_state()?;
    same_state(&captured, &recaptured);
    drop(destination);
    assert!(
        funding.upgrade().is_some(),
        "a recaptured boundary must retain imported codec/JSON grants after executor drop"
    );
    // The witness now observes the actual original metadata lease, not a
    // separately allocated wrapper. Release the test's own alias first.
    drop(raw);
    assert!(
        funding.upgrade().is_some(),
        "recaptured state still owns the actual imported lease"
    );
    drop(recaptured);
    assert!(funding.upgrade().is_none());
    Ok(())
}

#[test]
fn draft_portable_foreign_proof_and_invalid_inventory_refuse_before_any_payload_read()
-> anyhow::Result<()> {
    use crate::native_decode::NativeStateFileLimits;
    let fixture = Fixture::new()?;
    let owner = fixture.executor()?;
    let foreign = fixture.executor()?;
    let initial = owner.capture_state()?;
    let limits = NativeStateFileLimits::default();
    let metadata = serde_json::to_value(initial.portable_layout(limits, fixture.books.as_ref())?)?;
    let mut forged = metadata.clone();
    forged["prefix_tokens"] = serde_json::json!(1);
    assert!(
        owner
            .validate_portable_layout(
                serde_json::from_value(forged)?,
                limits,
                fixture.books.as_ref()
            )
            .is_err()
    );
    let proof = owner.validate_portable_layout(
        serde_json::from_value(metadata)?,
        limits,
        fixture.books.as_ref(),
    )?;
    let holder = crate::engine::Holder::NativeSessionSnapshot;
    let raw = Arc::new(
        fixture
            .books
            .reserve(Tier::Host, 1, holder.role(), holder.id())?,
    );
    let mut input = std::io::Cursor::new(vec![99; 64]);
    let publication =
        crate::native_file_publication::NativeFilePublication::new(&foreign.lock()?.scope);
    let error = foreign
        .read_portable_payload(
            proof,
            &mut input,
            fixture.books.as_ref(),
            raw,
            publication.read_lease(),
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("another loaded executor"));
    assert_eq!(input.position(), 0);
    same_state(&owner.capture_state()?, &initial);
    Ok(())
}

#[test]
fn native_engine_loaded_draft_explicit_none_reuses_actual_target_and_reenable_catches_up_private_prefix()
-> anyhow::Result<()> {
    let target_fixture = Fixture::new()?;
    let draft_fixture = Fixture::new()?;
    let target = draft_directory(&target_fixture)?;
    let draft = draft_directory(&draft_fixture)?;
    let mut engine = package_engine(&target, Some(&draft))?;
    let mut ordinary = package_engine(&target, None)?;
    let head = loaded_draft(&engine)?;
    let first = engine.generate(draft_request(&[0, 1], 3))?;
    let mut history = vec![0, 1];
    history.extend_from_slice(&first.token_ids);
    let dormant = head.capture_state()?;
    let forwards = head.lock()?.completed_decodes;
    let mut no_draft = draft_request(&history, 2);
    no_draft.options.speculative_mode = Some(crate::SpeculativeMode::None);
    let warmup = engine.generate(no_draft.clone())?;
    let expected = ordinary.generate(no_draft.clone())?;
    assert_eq!(warmup.token_ids, expected.token_ids);
    let warm = engine.generate(no_draft.clone())?;
    assert!(
        warm.prefix_cache_hit_len > 0,
        "an explicitly disabled loaded Draft must preserve the actual cached target path"
    );
    assert_eq!(warm.token_ids, expected.token_ids);
    same_state(&dormant, &head.capture_state()?);
    assert_eq!(head.lock()?.completed_decodes, forwards);
    history.extend_from_slice(&warm.token_ids);
    let resumed = engine.generate(draft_request(&history, 3))?;
    let expected = ordinary.generate(draft_request(&history, 3))?;
    assert_eq!(resumed.token_ids, expected.token_ids);
    assert!(head.lock()?.completed_decodes > forwards);
    let mut committed = history;
    committed.extend_from_slice(&resumed.token_ids[..resumed.token_ids.len() - 1]);
    assert_eq!(head.capture_state()?.materialized_tokens(), committed);
    Ok(())
}

struct DraftBatchSink {
    batches: Arc<Mutex<Vec<crate::CommittedTokenBatch>>>,
    cancel: Option<crate::pipeline::StreamingGenerationControl>,
}
struct DraftBatchPermit {
    batches: Arc<Mutex<Vec<crate::CommittedTokenBatch>>>,
    cancel: Option<crate::pipeline::StreamingGenerationControl>,
}
impl crate::TokenBatchPermit for DraftBatchPermit {
    fn publish(self: Box<Self>, batch: crate::CommittedTokenBatch) {
        self.batches.lock().unwrap().push(batch);
        if let Some(control) = self.cancel {
            control.cancel();
        }
    }
}
impl crate::TokenBatchSink for DraftBatchSink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn crate::TokenBatchPermit>> {
        let batches = self.batches.lock().unwrap();
        anyhow::ensure!(
            batches.len() < batches.capacity(),
            "Draft test batch sink exhausted its preallocated queue"
        );
        drop(batches);
        Ok(Box::new(DraftBatchPermit {
            batches: self.batches.clone(),
            cancel: self.cancel.clone(),
        }))
    }
}
#[test]
fn native_engine_actual_draft_committed_batches_and_cancel_keep_exact_target_private_prefixes()
-> anyhow::Result<()> {
    for named in [false, true] {
        for cancelled in [false, true] {
            let target_fixture = Fixture::new()?;
            let draft_fixture = Fixture::new()?;
            let target = draft_directory(&target_fixture)?;
            let draft = draft_directory(&draft_fixture)?;
            write_graph(&target.model_path, 1)?;
            let mut engine = package_engine(&target, Some(&draft))?;
            let session = named.then(|| engine.create_session()).transpose()?;
            let head = loaded_draft(&engine)?;
            let authority = crate::pipeline::StreamingGenerationControl::new();
            let batches = Arc::new(Mutex::new(Vec::with_capacity(8)));
            let mut sink = DraftBatchSink {
                batches: batches.clone(),
                cancel: cancelled.then(|| authority.clone()),
            };
            let result = engine.generate_committed_batches_with_tool_policy_sink(
                session,
                draft_request(&[0, 1], 4),
                crate::ToolCallPolicy::Disabled,
                authority,
                None,
                &mut sink,
            );
            let batches = batches.lock().unwrap();
            let delivered = batches
                .iter()
                .flat_map(|batch| batch.events().iter().map(|event| event.token_id))
                .collect::<Vec<_>>();
            assert!(!delivered.is_empty());
            if cancelled {
                let error = result.unwrap_err();
                assert!(
                    error
                        .downcast_ref::<crate::pipeline::GenerationCancelled>()
                        .is_some(),
                    "{error:#}"
                );
                assert_eq!(batches.len(), 1);
            } else {
                assert_eq!(result?.token_ids, delivered);
                assert!(engine.last_speculative_stats().proposed_tokens > 0);
            }
            assert!(
                head.lock()?.completed_decodes > 0,
                "batch execution must actually invoke the independent Draft graph"
            );
            let mut committed = vec![0, 1];
            committed.extend_from_slice(&delivered);
            let cursor = engine.native_session.as_ref().unwrap().current_len();
            let private = head.capture_state()?;
            assert_eq!(private.materialized_tokens(), &committed[..cursor]);
            let id = session
                .or(engine.native_active_session)
                .context("committed Draft stream lost its actual logical session")?;
            assert_eq!(engine.native_sessions[&id].tokens.as_slice(), committed);
            let mut independent = target_fixture.load_decoder(&target.model_path)?;
            independent.bind_semantic_payload_scope(target_fixture.scope.clone())?;
            drop(independent.decode(&[0, 1], 0)?);
            for token in &committed[2..cursor] {
                drop(independent.decode(&[*token], independent.current_len())?);
            }
            let expected = independent.snapshot_past()?;
            let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(actual.host_contents(), expected.host_contents());
            assert_eq!(actual.cpu_kv_snapshot(), expected.cpu_kv_snapshot());
            assert_eq!(actual.semantic_contents(), expected.semantic_contents());
            let mut independent_draft = draft_fixture.load_decoder(&draft.model_path)?;
            independent_draft.bind_semantic_payload_scope(draft_fixture.scope.clone())?;
            let mut logits = independent_draft.decode(&[0, 1], 0)?;
            for token in &committed[2..cursor] {
                logits = independent_draft.decode(&[*token], independent_draft.current_len())?;
            }
            assert_eq!(
                private.cached_next_logits().unwrap(),
                logits.last().unwrap()
            );
            let expected_draft = independent_draft.snapshot_past()?;
            assert_eq!(
                private.native_snapshot().host_contents(),
                expected_draft.host_contents()
            );
            assert_eq!(
                private.native_snapshot().cpu_kv_snapshot(),
                expected_draft.cpu_kv_snapshot()
            );
            assert_eq!(
                private.native_snapshot().semantic_contents(),
                expected_draft.semantic_contents()
            );
        }
    }
    Ok(())
}

fn portable_package_engine(
    target: &onnx_genai_model_io::ModelDirectory,
    draft: &onnx_genai_model_io::ModelDirectory,
) -> anyhow::Result<crate::Engine> {
    crate::Engine::from_dir(
        &target.root,
        crate::EngineConfig {
            decode_backend: crate::EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_state_files: crate::NativeStateFilePolicy::Required,
            draft_model: Some(draft.root.clone()),
            num_speculative_tokens: 3,
            native_max_sessions: 4,
            ..Default::default()
        },
    )
}

#[test]
fn native_engine_draft_complete_frame_restart_warm_none_and_fork_preserve_actual_private_state()
-> anyhow::Result<()> {
    let target_fixture = Fixture::new()?;
    let draft_fixture = Fixture::new()?;
    let target = draft_directory(&target_fixture)?;
    let draft = draft_directory(&draft_fixture)?;
    let mut source = portable_package_engine(&target, &draft)?;
    let id = source.create_session()?;
    source.generate_in_session(id, draft_request(&[0, 1], 5))?;
    let source_head = loaded_draft(&source)?;
    let private = source_head.capture_state()?;
    let forwards = source_head.lock()?.completed_decodes;
    let mut none = draft_request(&source.native_sessions[&id].tokens, 2);
    none.options.speculative_mode = Some(crate::SpeculativeMode::None);
    let ordinary = source.generate_in_session(id, none)?;
    assert!(ordinary.prefix_cache_hit_len > 0);
    assert_eq!(source_head.lock()?.completed_decodes, forwards);
    same_state(&source_head.capture_state()?, &private);
    let history = source.native_sessions[&id].tokens.clone();
    let cursor = source.native_session.as_ref().unwrap().current_len();
    let mut file = Vec::new();
    source.write_native_session_state(id, &mut file, Default::default())?;
    assert_eq!(&file[..8], b"NXRTNC01");
    let expected = source.generate_in_session(id, draft_request(&history, 4))?;
    assert_eq!(expected.prefix_cache_hit_len, cursor);
    let expected_private = source_head.capture_state()?;
    let expected_target = source.native_session.as_mut().unwrap().snapshot_past()?;
    drop(source_head);
    drop(source);
    let mut restored = portable_package_engine(&target, &draft)?;
    let parent = restored.create_session()?;
    restored.restore_native_session_state(parent, &mut file.as_slice(), Default::default())?;
    drop(file);
    same_state(&loaded_draft(&restored)?.capture_state()?, &private);
    let plan = restored.prepare_session_fork(parent, crate::SessionPosition::new(history.len()))?;
    let child = restored.fork_session(plan)?;
    for id in [parent, child] {
        let actual = restored.generate_in_session(id, draft_request(&history, 4))?;
        assert_eq!(actual.prefix_cache_hit_len, cursor);
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        same_state(
            &loaded_draft(&restored)?.capture_state()?,
            &expected_private,
        );
        let actual_target = restored.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(
            actual_target.host_contents(),
            expected_target.host_contents()
        );
        assert_eq!(
            actual_target.cpu_kv_snapshot(),
            expected_target.cpu_kv_snapshot()
        );
    }
    Ok(())
}

#[test]
fn native_engine_draft_complete_frame_inventory_refuses_before_target_payload_then_valid_retry()
-> anyhow::Result<()> {
    use sha2::{Digest, Sha256};
    let target_fixture = Fixture::new()?;
    let draft_fixture = Fixture::new()?;
    let target = draft_directory(&target_fixture)?;
    let draft = draft_directory(&draft_fixture)?;
    let mut engine = portable_package_engine(&target, &draft)?;
    let id = engine.create_session()?;
    engine.generate_in_session(id, draft_request(&[0, 1], 5))?;
    let head = loaded_draft(&engine)?;
    let private = head.capture_state()?;
    let physical = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let history = engine.native_sessions[&id].tokens.clone();
    let mut file = Vec::new();
    engine.write_native_session_state(id, &mut file, Default::default())?;
    let len = usize::try_from(u64::from_le_bytes(file[40..48].try_into()?))?;
    for missing in [true, false] {
        let mut manifest: serde_json::Value = serde_json::from_slice(&file[56..56 + len])?;
        if missing {
            manifest["proposer"] = serde_json::json!({"kind":"none"});
        } else {
            let value = manifest["proposer"]["state"]["vocabulary"][0]
                .as_u64()
                .unwrap();
            manifest["proposer"]["state"]["vocabulary"][0] = serde_json::json!(value ^ 1);
        }
        let json = serde_json::to_vec(&manifest)?;
        let mut forged = file[..56].to_vec();
        forged[40..48].copy_from_slice(&(json.len() as u64).to_le_bytes());
        forged.extend_from_slice(&json);
        forged.extend_from_slice(&file[56 + len..file.len() - 32]);
        let digest = Sha256::digest(&forged);
        forged.extend_from_slice(&digest);
        let mut reader = std::io::Cursor::new(forged);
        let error = engine
            .restore_native_session_state(id, &mut reader, Default::default())
            .unwrap_err();
        assert!(
            format!("{error:#}").contains(if missing { "proposer" } else { "vocabulary" }),
            "{error:#}"
        );
        assert_eq!(reader.position(), 56 + json.len() as u64);
        same_state(&head.capture_state()?, &private);
        assert_eq!(
            engine.native_sessions[&id].tokens.as_ref(),
            history.as_ref()
        );
        let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(after.host_contents(), physical.host_contents());
        assert_eq!(after.cpu_kv_snapshot(), physical.cpu_kv_snapshot());
    }
    let mut control = portable_package_engine(&target, &draft)?;
    let control_id = control.create_session()?;
    control.restore_native_session_state(control_id, &mut file.as_slice(), Default::default())?;
    engine.restore_native_session_state(id, &mut file.as_slice(), Default::default())?;
    assert_eq!(
        engine
            .generate_in_session(id, draft_request(&history, 4))?
            .token_ids,
        control
            .generate_in_session(control_id, draft_request(&history, 4))?
            .token_ids
    );
    same_state(
        &head.capture_state()?,
        &loaded_draft(&control)?.capture_state()?,
    );
    Ok(())
}
