use super::*;
use crate::native_decode::{NativeDecodeDevice, NativeDecodeLoadOptions};
use onnx_genai_metadata::{DecoderAbi, KvOwnership, SequenceInputKind};
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{
    LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
const LIMIT: u64 = 8 * 1024 * 1024;
struct Fixture {
    root: tempfile::TempDir,
    books: Arc<LedgerGovernor>,
    manager: ProcessMemoryManager,
    resources: CpuMemoryResources,
    memory: CpuBufferMemory,
    scope: ProcessorAllocationScope,
}
fn hidden_names() -> Vec<String> {
    ["anchor.low", "anchor.mid", "anchor.high"]
        .map(String::from)
        .to_vec()
}
fn io() -> DecoderAbi {
    DecoderAbi {
        sequence_source: Some(SequenceInputKind::TokenIds),
        kv_ownership: Some(KvOwnership::Owned),
        token_input: Some("tokens.any".into()),
        logits_output: Some("distribution.any".into()),
        hidden_output: Some("anchor.high".into()),
        kv_inputs: Some(vec!["kv.left".into(), "kv.right".into()]),
        kv_outputs: Some(vec!["cache.left".into(), "cache.right".into()]),
        ..Default::default()
    }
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
        let memory = CpuBufferMemory::governed(&manager, books.clone())?;
        let resources = CpuMemoryResources::default().with_buffer_memory(memory.clone())?;
        let scope = ProcessorAllocationScope::external_host(books.clone(), &manager)?;
        Ok(Self {
            root,
            books,
            manager,
            resources,
            memory,
            scope,
        })
    }
    fn embedding(&self) -> anyhow::Result<PathBuf> {
        let path = self.root.path().join("embedding.bin");
        let weights = [1f32, 0., 0., 0., 1., 0., 0., 0., 1.];
        std::fs::write(
            &path,
            weights
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        Ok(path)
    }
    fn executor(&self, delta: usize) -> anyhow::Result<NativeEagleExecutor> {
        self.executor_mode(delta, onnx_genai_ort::Eagle3DraftKvMode::GrowCache)
    }
    fn executor_mode(
        &self,
        delta: usize,
        kv_mode: onnx_genai_ort::Eagle3DraftKvMode,
    ) -> anyhow::Result<NativeEagleExecutor> {
        let path = self.root.path().join("eagle.onnx.textproto");
        write_head(&path, delta)?;
        self.executor_from_head_file(&path, kv_mode)
    }
    fn executor_from_head_file(
        &self,
        path: &Path,
        kv_mode: onnx_genai_ort::Eagle3DraftKvMode,
    ) -> anyhow::Result<NativeEagleExecutor> {
        let head = NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
            onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
            component_name: "eagle_head",
            path,
            package_root: self.root.path(),
            graph_weights: &crate::keyed_weights::GraphWeightFiles::default(),
            device: &NativeDecodeDevice::Cpu,
            resources: self.resources.clone(),
            mapping_admission: None,
            portable_files: false,
        })?;
        let embedding =
            crate::model_f32_weights::F32WeightAllocator::from_cpu_resources(&self.resources)
                .read_matrix(&self.embedding()?, 3, 3)?;
        NativeEagleExecutor::new(
            head,
            LinearEmbedder::from_weights(embedding, 3, 3)?,
            None,
            hidden_names(),
            Eagle3DecodeOptions {
                kv_mode,
                batch_size: 1,
            },
            self.scope.clone(),
        )
    }
    fn decoder(&self, delta: i64) -> anyhow::Result<NativeDecodeSession> {
        let path = self.root.path().join("model.onnx.textproto");
        write_target(&path, delta)?;
        let io = io();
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
        decoder.declare_conditioning_outputs(&hidden_names())?;
        decoder.bind_semantic_payload_scope(self.scope.clone())?;
        Ok(decoder)
    }
}
fn write_head(path: &Path, delta: usize) -> anyhow::Result<()> {
    write_head_lanes(path, delta, 3)
}
fn write_head_lanes(path: &Path, delta: usize, lanes: usize) -> anyhow::Result<()> {
    write_head_projection(path, std::array::from_fn(|row| (row + delta) % 3), lanes)
}
fn write_head_projection(path: &Path, mapping: [usize; 3], lanes: usize) -> anyhow::Result<()> {
    let fused = lanes
        .checked_mul(3)
        .context("test head fused width overflows")?;
    let matrix = (0..3)
        .flat_map(|row| {
            (0..3).map(move |col| {
                if col == mapping[row] {
                    "float_data: 20"
                } else {
                    "float_data: 0"
                }
            })
        })
        .collect::<Vec<_>>()
        .join(" ");
    std::fs::write(
        path,
        format!(
            r#"
ir_version:9
opset_import {{domain:"" version:19}}
graph {{name:"independent_eagle"
 initializer {{name:"projection" data_type:1 dims:3 dims:3 {matrix}}}
 initializer {{name:"reduce_axes" data_type:7 dims:1 int64_data:-1}}
 initializer {{name:"kv_axes" data_type:7 dims:1 int64_data:1}}
 node {{op_type:"MatMul" input:"inputs_embeds" input:"projection" output:"scores"}}
 node {{name:"head_rng" op_type:"RandomUniformLike" input:"scores" output:"noise" attribute {{name:"seed" type:FLOAT f:13}}}}
 node {{op_type:"Add" input:"scores" input:"noise" output:"draft_logits"}}
 node {{op_type:"ReduceSum" input:"fused_hidden" input:"reduce_axes" output:"anchor.sum" attribute {{name:"keepdims" type:INT i:1}}}}
 node {{op_type:"Add" input:"inputs_embeds" input:"recycled_hidden" output:"recycled.next"}}
 node {{op_type:"Add" input:"recycled.next" input:"anchor.sum" output:"next_hidden"}}
 node {{op_type:"Unsqueeze" input:"next_hidden" input:"kv_axes" output:"current.key"}}
 node {{op_type:"Unsqueeze" input:"draft_logits" input:"kv_axes" output:"current.value"}}
 node {{op_type:"Concat" input:"past_key_values.0.key" input:"current.key" output:"present.0.key" attribute {{name:"axis" type:INT i:2}}}}
 node {{op_type:"Concat" input:"past_key_values.0.value" input:"current.value" output:"present.0.value" attribute {{name:"axis" type:INT i:2}}}}
 input {{name:"inputs_embeds" type {{tensor_type {{elem_type:1 shape {{dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_value:3}}}}}}}}}}
 input {{name:"fused_hidden" type {{tensor_type {{elem_type:1 shape {{dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_value:{fused}}}}}}}}}}}
 input {{name:"recycled_hidden" type {{tensor_type {{elem_type:1 shape {{dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_value:3}}}}}}}}}}
 input {{name:"past_key_values.0.key" type {{tensor_type {{elem_type:1 shape {{dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_param:"P"}} dim {{dim_value:3}}}}}}}}}}
 input {{name:"past_key_values.0.value" type {{tensor_type {{elem_type:1 shape {{dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_param:"P"}} dim {{dim_value:3}}}}}}}}}}
 output {{name:"draft_logits" type {{tensor_type {{elem_type:1 shape {{dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_value:3}}}}}}}}}}
 output {{name:"next_hidden" type {{tensor_type {{elem_type:1 shape {{dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_value:3}}}}}}}}}}
 output {{name:"present.0.key" type {{tensor_type {{elem_type:1 shape {{dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_param:"T"}} dim {{dim_value:3}}}}}}}}}}
 output {{name:"present.0.value" type {{tensor_type {{elem_type:1 shape {{dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_param:"T"}} dim {{dim_value:3}}}}}}}}}}
}}
"#
        ),
    )?;
    Ok(())
}
fn same(left: &NativeEagleState, right: &NativeEagleState) -> anyhow::Result<()> {
    assert_eq!(left.materialized_tokens(), right.materialized_tokens());
    assert_eq!(left.0.anchor, right.0.anchor);
    assert_eq!(left.cached_logits(), right.cached_logits());
    assert_eq!(
        left.0.fused.as_ref().map(|x| x.as_slice()),
        right.0.fused.as_ref().map(|x| x.as_slice())
    );
    assert_eq!(
        left.0.recycled.as_ref().map(|x| x.as_slice()),
        right.0.recycled.as_ref().map(|x| x.as_slice())
    );
    assert_eq!(
        left.0.graph.semantic_contents()?,
        right.0.graph.semantic_contents()?
    );
    assert_eq!(left.0.cache.len(), right.0.cache.len());
    let contents = |state: &NativeEagleState| -> anyhow::Result<_> {
        let mut rows = state
            .0
            .cache
            .tensors()
            .map(|(name, value)| {
                Ok((
                    name.to_owned(),
                    value.shape().to_vec(),
                    value.dtype(),
                    value.as_raw_bytes()?.to_vec(),
                ))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(rows)
    };
    assert_eq!(contents(left)?, contents(right)?);
    Ok(())
}
fn selected(rows: &crate::logits_batch::LogitsBatch) -> anyhow::Result<TokenId> {
    Ok(TokenId::try_from(
        crate::speculative::argmax(rows.last().context("actual target omitted logits")?)
            .context("actual target returned an empty distribution")?,
    )?)
}

fn write_decoder_graph(path: &Path, delta: i64) -> anyhow::Result<()> {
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

fn write_target(path: &Path, delta: i64) -> anyhow::Result<()> {
    write_decoder_graph(path, delta)?;
    let source = std::fs::read_to_string(path)?;
    let hidden = r#" node {op_type:"Identity" input:"onehot" output:"anchor.low"}
 node {op_type:"Add" input:"onehot" input:"noise" output:"anchor.mid"}
 node {op_type:"Add" input:"distribution.any" input:"onehot" output:"anchor.high"}
 node {op_type:"Add" input:"anchor.high" input:"onehot" output:"anchor.extra"}
 output {name:"anchor.low" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_param:"S"} dim {dim_value:3}}}}}
 output {name:"anchor.mid" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_param:"S"} dim {dim_value:3}}}}}
 output {name:"anchor.high" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_param:"S"} dim {dim_value:3}}}}}
 output {name:"anchor.extra" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_param:"S"} dim {dim_value:3}}}}}
"#;
    let marker = " input { name: \"tokens.any\"";
    anyhow::ensure!(
        source.contains(marker),
        "Native EAGLE fixture target lost its actual token port"
    );
    std::fs::write(
        path,
        source.replacen(marker, &format!("{hidden}{marker}"), 1),
    )?;
    Ok(())
}

#[test]
fn eagle_rejected_prediction_replays_only_materialized_inputs_and_preserves_exact_kv_rng_hidden_logits()
-> anyhow::Result<()> {
    let source_fixture = Fixture::new()?;
    let control_fixture = Fixture::new()?;
    let source = source_fixture.executor(0)?;
    let reference = control_fixture.executor(0)?;
    let mut target = source_fixture.decoder(1)?;
    let mut control_target = control_fixture.decoder(1)?;
    let context = [0, 1];
    let seed = selected(&target.decode(&context, 0)?)?;
    let control_seed = selected(&control_target.decode(&context, 0)?)?;
    assert_eq!(seed, control_seed);
    let proposal = source.prepare_proposal(&context, 4, seed, &target, None)?;
    assert_eq!(proposal.tokens().as_slice(), &[2, 2, 2, 2]);
    let limited = reference.prepare_proposal(&context, 2, seed, &control_target, None)?;
    let correction = selected(&target.decode(&[seed], 2)?)?;
    let other = selected(&control_target.decode(&[seed], 2)?)?;
    assert_eq!(correction, other);
    assert_ne!(correction, 2);
    let history = [0, 1, seed, correction];
    proposal.commit_verified(&history, &target)?;
    limited.commit_verified(&history, &control_target)?;
    assert_eq!(
        source.lock()?.completed_forwards,
        4,
        "three tentative head steps plus one actual accepted-input replay must execute"
    );
    let saved = source.capture_state()?;
    same(&saved, &reference.capture_state()?)?;
    assert_eq!(saved.materialized_tokens(), &history[..3]);
    assert_eq!(saved.0.cache.len(), 1);
    let next_seed = selected(&target.decode(&[correction], 3)?)?;
    assert_eq!(
        next_seed,
        selected(&control_target.decode(&[correction], 3)?)?
    );
    let next_context = history;
    let rows = target.snapshot_past()?;
    let control_rows = control_target.snapshot_past()?;
    assert_eq!(rows.host_contents(), control_rows.host_contents());
    assert_eq!(rows.semantic_contents(), control_rows.semantic_contents());
    let future = source.prepare_proposal(&next_context, 3, next_seed, &target, None)?;
    let expected =
        reference.prepare_proposal(&next_context, 3, next_seed, &control_target, None)?;
    assert_eq!(future.tokens(), expected.tokens());
    same(&future.physical.current, &expected.physical.current)?;
    future.abort()?;
    expected.abort()?;
    source.restore_state(&saved)?;
    let repeated = source.prepare_proposal(&next_context, 3, next_seed, &target, None)?;
    let reference_future =
        reference.prepare_proposal(&next_context, 3, next_seed, &control_target, None)?;
    same(
        &repeated.physical.current,
        &reference_future.physical.current,
    )?;
    repeated.abort()?;
    reference_future.abort()?;
    same(&source.capture_state()?, &saved)?;
    Ok(())
}

#[test]
fn eagle_zero_materialized_acceptance_retains_previous_head_boundary() -> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let executor = fixture.executor(0)?;
    let mut target = fixture.decoder(0)?;
    let context = [0, 1];
    let seed = selected(&target.decode(&context, 0)?)?;
    let before = executor.capture_state()?;
    let proposal = executor.prepare_proposal(&context, 3, seed, &target, None)?;

    // The target selected its seed but stopped before forwarding it.
    proposal.commit_verified(&[0, 1, seed], &target)?;
    assert_eq!(target.current_len(), context.len());
    assert_eq!(executor.lock()?.completed_forwards, 2);
    same(&executor.capture_state()?, &before)?;
    Ok(())
}

#[test]
fn eagle_fully_accepted_final_token_stays_pending_and_foreign_feedback_restores_complete_capsule()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let executor = fixture.executor(0)?;
    let mut target = fixture.decoder(0)?;
    let context = [0, 1];
    let seed = selected(&target.decode(&context, 0)?)?;
    let before = executor.capture_state()?;
    let proposal = executor.prepare_proposal(&context, 3, seed, &target, None)?;
    assert_eq!(proposal.tokens().as_slice(), &[1, 1, 1]);
    let history = [0, 1, 1, 1, 1];
    drop(target.decode(&[1], 2)?);
    drop(target.decode(&[1], 3)?);
    proposal.commit_verified(&history, &target)?;
    let accepted = executor.capture_state()?;
    assert_eq!(accepted.materialized_tokens(), &history[..4]);
    assert_eq!(accepted.0.cache.len(), 2);
    assert_eq!(
        executor.lock()?.completed_forwards,
        2,
        "a full accepted proposal retains its actual already executed branch"
    );
    executor.restore_state(&before)?;
    same(&executor.capture_state()?, &before)?;
    let mut foreign = fixture.decoder(0)?;
    let seed = selected(&foreign.decode(&context, 0)?)?;
    let proposal = executor.prepare_proposal(&context, 2, seed, &foreign, None)?;
    let error = proposal.commit_verified(&history, &target).unwrap_err();
    assert!(format!("{error:#}").contains("another target/provider"));
    same(&executor.capture_state()?, &before)?;
    Ok(())
}

#[test]
fn eagle_actual_forward_cancellation_and_real_host_pressure_restore_all_private_owners()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let executor = fixture.executor(0)?;
    let mut target = fixture.decoder(1)?;
    let context = [0, 1];
    let seed = selected(&target.decode(&context, 0)?)?;
    let before = executor.capture_state()?;
    let bridge_events = Arc::new(Mutex::new(Vec::new()));
    let _observer = crate::pipeline::observe_host_allocations({
        let events = bridge_events.clone();
        move |event| {
            events.lock().unwrap().push(format!(
                "phase={} component={} port={} allocation={:?} buffer_bytes={:?}",
                event.phase, event.component, event.port, event.allocation, event.buffer_bytes
            ))
        }
    })?;
    // Establish the physical failure baseline after completed target setup,
    // before any new proposal allocation or cancellation is armed.
    let setup_idle = fixture.memory.retained_bytes();
    assert_eq!(fixture.memory.trim_idle(u64::MAX)?, setup_idle);
    let funding_before = (
        fixture.books.used(Tier::Host),
        fixture.manager.process_used(Tier::Host),
    );
    let records_before: std::collections::HashSet<_> = fixture
        .manager
        .snapshot()?
        .allocations
        .into_iter()
        .map(|a| a.identity)
        .collect();
    let base = GenerationControl::new();
    let signal = base.clone();
    let control = base.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            signal.cancel();
        }
        Ok(())
    });
    let error = executor
        .prepare_proposal(&context, 3, seed, &target, Some(&control))
        .err()
        .context("actual EAGLE head forward must observe cancellation")?;
    assert!(
        error
            .downcast_ref::<crate::pipeline::GenerationCancelled>()
            .is_some(),
        "{error:#}"
    );
    assert_eq!(executor.lock()?.completed_forwards, 1);
    same(&executor.capture_state()?, &before)?;
    let mut resident = Vec::new();
    executor.lock()?.head.visit_primary_managed_buffers(|component, row| {
        resident.push(format!("component={component} value={:?} name={:?} allocation={:?} buffer_bytes={} storage={:?}", row.value, row.name, row.allocation, row.buffer_bytes, row.storage));
    })?;
    eprintln!(
        "ACTUAL_EAGLE_BRIDGE_EVENTS={:#?}",
        bridge_events.lock().unwrap()
    );
    eprintln!("ACTUAL_EAGLE_PRIMARY_MANAGED_BUFFERS={resident:#?}");
    let remaining_new = fixture
        .manager
        .snapshot()?
        .allocations
        .into_iter()
        .filter(|a| !records_before.contains(&a.identity))
        .collect::<Vec<_>>();
    assert_eq!(
        (
            fixture.books.used(Tier::Host),
            fixture.manager.process_used(Tier::Host)
        ),
        funding_before,
        "cancelled actual proposal must retire only its new owners; new records={remaining_new:#?}, retained_idle={}",
        fixture.memory.retained_bytes()
    );
    assert!(remaining_new.is_empty());
    let available = fixture.books.available(Tier::Host);
    let blocker = fixture.scope.allocate::<u8>(
        usize::try_from(available)?,
        ProcessorAllocationRole::Scratch,
    )?;
    assert!(
        executor
            .prepare_proposal(&context, 2, seed, &target, None)
            .is_err()
    );
    assert_eq!(executor.lock()?.completed_forwards, 1);
    drop(blocker);
    same(&executor.capture_state()?, &before)?;
    let proposal = executor.prepare_proposal(&context, 2, seed, &target, None)?;
    let correction = selected(&target.decode(&[seed], 2)?)?;
    proposal.commit_verified(&[0, 1, seed, correction], &target)?;
    let retained = executor.capture_state()?;
    let alias = retained.clone();
    drop(retained);
    drop(before);
    drop(executor);
    drop(target);
    assert!(fixture.books.used(Tier::Host) > 0);
    drop(alias);
    let idle = fixture.memory.retained_bytes();
    assert!(
        idle > 0,
        "completed successful execution retains ordinary funded cache"
    );
    assert_eq!(fixture.books.used(Tier::Host), idle);
    assert_eq!(fixture.manager.process_used(Tier::Host), idle);
    assert_eq!(fixture.memory.trim_idle(u64::MAX)?, idle);
    assert_eq!(fixture.books.used(Tier::Host), 0);
    assert!(fixture.manager.snapshot()?.allocations.is_empty());
    Ok(())
}

#[test]
fn eagle_actual_accepted_input_replay_cancellation_restores_preproposal_kv_rng_and_recycled_anchor()
-> anyhow::Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let fixture = Fixture::new()?;
    let executor = fixture.executor(0)?;
    let mut target = fixture.decoder(1)?;
    let context = [0, 1];
    let seed = selected(&target.decode(&context, 0)?)?;
    let target_before = target.snapshot_past()?;
    let before = executor.capture_state()?;
    let count = Arc::new(AtomicUsize::new(0));
    let observed = count.clone();
    let base = GenerationControl::new();
    let signal = base.clone();
    let control = base.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward
            && observed.fetch_add(1, Ordering::SeqCst) == 3
        {
            signal.cancel();
        }
        Ok(())
    });
    let proposal = executor.prepare_proposal(&context, 4, seed, &target, Some(&control))?;
    let correction = selected(&target.decode(&[seed], 2)?)?;
    let error = proposal
        .commit_verified(&[0, 1, seed, correction], &target)
        .unwrap_err();
    assert!(
        error
            .downcast_ref::<crate::pipeline::GenerationCancelled>()
            .is_some(),
        "{error:#}"
    );
    assert_eq!(count.load(Ordering::SeqCst), 4);
    assert_eq!(executor.lock()?.completed_forwards, 4);
    same(&executor.capture_state()?, &before)?;
    target.restore_past_snapshot(&target_before)?;
    let retry = executor.prepare_proposal(&context, 3, seed, &target, None)?;
    let tokens = retry.tokens().clone();
    let future = retry.physical.current.clone();
    retry.abort()?;
    let repeated = executor.prepare_proposal(&context, 3, seed, &target, None)?;
    assert_eq!(repeated.tokens(), &tokens);
    same(&repeated.physical.current, &future)?;
    repeated.abort()?;
    same(&executor.capture_state()?, &before)?;
    Ok(())
}

fn package(fixture: &Fixture) -> anyhow::Result<onnx_genai_model_io::ModelDirectory> {
    let model_path = fixture.root.path().join("model.onnx.textproto");
    write_target(&model_path, 1)?;
    let mut ports = std::collections::BTreeMap::new();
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
        ("anchor.low", "float32", serde_json::json!([1, "Any", 3])),
        ("anchor.mid", "float32", serde_json::json!([1, "Any", 3])),
        ("anchor.high", "float32", serde_json::json!([1, "Any", 3])),
    ] {
        ports.insert(name.into(),serde_json::from_value::<onnx_genai_metadata::TensorContract>(serde_json::json!({"dtype":dtype,"shape":shape,"batch_layout":{"kind":"request_aligned","axis":0}}))?);
    }
    let workflow = onnx_genai_metadata::decoder_workflow::decoder_workflow(
        &io(),
        onnx_genai_metadata::ComponentImplementation::Onnx {
            artifact: "model.onnx.textproto".into(),
        },
        &onnx_genai_metadata::decoder_workflow::DecoderFacts {
            max_sequence_length: Some(64),
            port_contracts: ports,
        },
    )?;
    let mut metadata = serde_json::json!({"schema_version":"v1.6","model":{"vocab_size":3,"max_sequence_length":64},"package":{"tokenizer":{"special_tokens":{"eos_token_id":[0]}}},"pipeline":{"workflow":workflow}});
    metadata["pipeline"]["workflow"]["outputs"]["tokens"]["family"] =
        serde_json::json!({"kind":"materialized"});
    let metadata_path = fixture.root.path().join("inference_metadata.json");
    std::fs::write(&metadata_path, serde_json::to_vec(&metadata)?)?;
    let tokenizer = fixture.root.path().join("tokenizer.json");
    std::fs::write(
        &tokenizer,
        r#"{"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"c":2},"unk_token":"a"}}"#,
    )?;
    Ok(onnx_genai_model_io::ModelDirectory {
        root: fixture.root.path().into(),
        model_path,
        tokenizer_asset: onnx_genai_model_io::TokenizerAsset::json_file(tokenizer),
        metadata_path: Some(metadata_path),
    })
}
fn engine(
    target: &onnx_genai_model_io::ModelDirectory,
    head: Option<&Fixture>,
) -> anyhow::Result<crate::Engine> {
    engine_files(target, head, crate::NativeStateFilePolicy::Disabled)
}
fn engine_files(
    target: &onnx_genai_model_io::ModelDirectory,
    head: Option<&Fixture>,
    policy: crate::NativeStateFilePolicy,
) -> anyhow::Result<crate::Engine> {
    engine_with_projection(target, head, policy, [0, 1, 2])
}
fn engine_with_projection(
    target: &onnx_genai_model_io::ModelDirectory,
    head: Option<&Fixture>,
    policy: crate::NativeStateFilePolicy,
    projection: [usize; 3],
) -> anyhow::Result<crate::Engine> {
    let speculative_mode = if let Some(head) = head {
        let graph = head.root.path().join("eagle.onnx.textproto");
        write_head_projection(&graph, projection, 3)?;
        crate::SpeculativeMode::Eagle3(crate::Eagle3Config {
            head_model: graph,
            target_hidden_outputs: hidden_names(),
            embedding_weights: head.embedding()?,
            token_map: None,
            vocab_size: 3,
            hidden_size: 3,
            kv_mode: onnx_genai_ort::Eagle3DraftKvMode::GrowCache,
            num_speculative_tokens: 3,
        })
    } else {
        crate::SpeculativeMode::None
    };
    let mut engine = crate::Engine::from_dir(
        &target.root,
        crate::EngineConfig {
            decode_backend: crate::EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            native_state_files: policy,
            speculative_mode,
            native_max_sessions: 6,
            ..Default::default()
        },
    )?;
    if head.is_none() {
        engine
            .native_session
            .as_mut()
            .unwrap()
            .declare_conditioning_outputs(&hidden_names())?;
    }
    Ok(engine)
}
fn request(tokens: &[TokenId], count: usize) -> crate::GenerateRequest {
    crate::GenerateRequest {
        prompt: crate::GeneratePrompt::TokenIds(tokens.to_vec()),
        options: crate::GenerateOptions {
            session_prompt_mode: crate::SessionPromptMode::Full,
            greedy: true,
            max_new_tokens: count,
            stop_on_eos: false,
            repetition_penalty: 1.,
            frequency_penalty: 0.,
            presence_penalty: 0.,
            top_p: 1.,
            top_k: 0,
            ..Default::default()
        },
    }
}
fn model(engine: &crate::Engine) -> anyhow::Result<Rc<NativeEagleExecutor>> {
    engine
        .native_proposer
        .as_ref()
        .and_then(crate::engine::model::NativeProposerModel::as_eagle)
        .cloned()
        .context("test requires the actual loaded Native EAGLE graph owner")
}
fn target_same(left: &mut crate::Engine, right: &mut crate::Engine) -> anyhow::Result<()> {
    for name in hidden_names() {
        assert_eq!(
            left.native_session
                .as_ref()
                .unwrap()
                .conditioning_output(&name),
            right
                .native_session
                .as_ref()
                .unwrap()
                .conditioning_output(&name)
        );
    }
    let left = left.native_session.as_mut().unwrap().snapshot_past()?;
    let right = right.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(left.host_contents(), right.host_contents());
    assert_eq!(left.cpu_kv_snapshot(), right.cpu_kv_snapshot());
    assert_eq!(left.semantic_contents(), right.semantic_contents());
    Ok(())
}

#[test]
fn engine_actual_eagle_default_and_named_fork_run_independent_native_graph_and_exact_accepted_prefix()
-> anyhow::Result<()> {
    for named in [false, true] {
        let target_fixture = Fixture::new()?;
        let head_fixture = Fixture::new()?;
        let target = package(&target_fixture)?;
        let mut actual = engine(&target, Some(&head_fixture))?;
        let mut plain = engine(&target, None)?;
        assert!(
            actual._environment.is_none()
                && actual.eagle3.is_none()
                && actual.ort_mtp.is_none()
                && actual.draft.is_none()
        );
        let id = named.then(|| actual.create_session()).transpose()?;
        let plain_id = named.then(|| plain.create_session()).transpose()?;
        let run = |engine: &mut crate::Engine, id: Option<crate::SessionId>, request| match id {
            Some(id) => engine.generate_in_session(id, request),
            None => engine.generate(request),
        };
        let result = run(&mut actual, id, request(&[0, 1], 5))?;
        let expected = run(&mut plain, plain_id, request(&[0, 1], 5))?;
        assert_eq!(result.token_ids, expected.token_ids);
        target_same(&mut actual, &mut plain)?;
        let head = model(&actual)?;
        assert!(head.lock()?.completed_forwards > 0);
        assert!(actual.last_speculative_stats().proposed_tokens > 0);
        assert_eq!(actual.last_speculative_stats().accepted_tokens, 0);
        let mut history = vec![0, 1];
        history.extend_from_slice(&result.token_ids);
        let cursor = actual.native_session.as_ref().unwrap().current_len();
        assert_eq!(
            head.capture_state()?.materialized_tokens(),
            &history[..cursor]
        );
        if let Some(id) = id {
            let capture = actual.capture_native_session(id)?;
            actual.restore_native_session(id, capture)?;
            assert!(!actual.native_slot_state().unwrap().state_files);
            let retained = head.capture_state()?;
            let plan =
                actual.prepare_session_fork(id, crate::SessionPosition::new(history.len()))?;
            let fork = actual.fork_session(plan)?;
            let continuation = actual.generate_in_session(fork, request(&history, 3))?;
            let expected = plain.generate_in_session(plain_id.unwrap(), request(&history, 3))?;
            assert_eq!(continuation.token_ids, expected.token_ids);
            target_same(&mut actual, &mut plain)?;
            let source = actual.generate_in_session(id, request(&history, 3))?;
            assert_eq!(source.token_ids, continuation.token_ids);
            assert!(
                retained.materialized_tokens().len()
                    < head.capture_state()?.materialized_tokens().len()
            );
        }
    }
    Ok(())
}

struct BatchSink {
    batches: Arc<Mutex<Vec<crate::CommittedTokenBatch>>>,
    cancel: Option<crate::pipeline::StreamingGenerationControl>,
}
struct BatchPermit {
    batches: Arc<Mutex<Vec<crate::CommittedTokenBatch>>>,
    cancel: Option<crate::pipeline::StreamingGenerationControl>,
}
impl crate::TokenBatchPermit for BatchPermit {
    fn publish(self: Box<Self>, batch: crate::CommittedTokenBatch) {
        self.batches.lock().unwrap().push(batch);
        if let Some(control) = self.cancel {
            control.cancel();
        }
    }
}
impl crate::TokenBatchSink for BatchSink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn crate::TokenBatchPermit>> {
        let rows = self.batches.lock().unwrap();
        anyhow::ensure!(
            rows.len() < rows.capacity(),
            "EAGLE test sink exhausted its explicitly preallocated batch queue"
        );
        drop(rows);
        Ok(Box::new(BatchPermit {
            batches: self.batches.clone(),
            cancel: self.cancel.clone(),
        }))
    }
}
#[test]
fn engine_actual_eagle_committed_batches_cancel_and_success_keep_complete_head_and_target_boundaries()
-> anyhow::Result<()> {
    for named in [false, true] {
        for cancelled in [false, true] {
            let target_fixture = Fixture::new()?;
            let head_fixture = Fixture::new()?;
            let target = package(&target_fixture)?;
            let mut actual = engine(&target, Some(&head_fixture))?;
            let mut reference = engine(&target, Some(&head_fixture))?;
            let id = named.then(|| actual.create_session()).transpose()?;
            let reference_id = named.then(|| reference.create_session()).transpose()?;
            let authority = crate::pipeline::StreamingGenerationControl::new();
            let batches = Arc::new(Mutex::new(Vec::with_capacity(8)));
            let mut sink = BatchSink {
                batches: batches.clone(),
                cancel: cancelled.then(|| authority.clone()),
            };
            let output = actual.generate_committed_batches_with_tool_policy_sink(
                id,
                request(&[0, 1], 5),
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
                let error = output.unwrap_err();
                assert!(
                    error
                        .downcast_ref::<crate::pipeline::GenerationCancelled>()
                        .is_some(),
                    "{error:#}"
                );
                assert_eq!(batches.len(), 1);
            } else {
                assert_eq!(output?.token_ids, delivered);
            }
            let expected = match reference_id {
                Some(id) => reference.generate_in_session(id, request(&[0, 1], delivered.len()))?,
                None => reference.generate(request(&[0, 1], delivered.len()))?,
            };
            assert_eq!(expected.token_ids, delivered);
            target_same(&mut actual, &mut reference)?;
            same(
                &model(&actual)?.capture_state()?,
                &model(&reference)?.capture_state()?,
            )?;
            assert!(model(&actual)?.lock()?.completed_forwards > 0);
        }
    }
    Ok(())
}

#[test]
fn engine_eagle_rejected_partial_and_full_prefixes_match_native_serial_continuation()
-> anyhow::Result<()> {
    for (projection, accepted) in [([0, 1, 2], 0), ([0, 1, 0], 1), ([1, 2, 0], 2)] {
        let target_fixture = Fixture::new()?;
        let head_fixture = Fixture::new()?;
        let target = package(&target_fixture)?;
        let graph = std::fs::read_to_string(&target.model_path)?;
        let deterministic = graph.replace(
            r#"op_type: "RandomUniformLike" input: "onehot" output: "noise" attribute { name: "seed" type: FLOAT f: 7 }"#,
            r#"op_type: "Identity" input: "onehot" output: "noise""#,
        );
        assert_ne!(
            deterministic, graph,
            "fixture must exercise exact target state"
        );
        std::fs::write(&target.model_path, deterministic)?;
        let mut actual = engine_with_projection(
            &target,
            Some(&head_fixture),
            crate::NativeStateFilePolicy::Disabled,
            projection,
        )?;
        assert!(
            crate::native_decode::sequence_state::SequenceState::eligible(
                actual.native_session.as_mut().unwrap()
            )?
        );
        let mut serial = engine(&target, None)?;
        let actual_id = actual.create_session()?;
        let serial_id = serial.create_session()?;
        let prompt = [0, 1];
        if accepted == 1 {
            let control =
                GenerationControl::from_cancellation_probe(|| false).with_checkpoint(|boundary| {
                    anyhow::ensure!(
                        boundary != GenerationBoundary::AfterVerifier,
                        "injected verifier fault on exact target checkpoint"
                    );
                    Ok(())
                });
            let error = actual
                .generate_in_session_with_control_callbacks(
                    actual_id,
                    request(&prompt, 3),
                    control,
                    None,
                    None,
                )
                .unwrap_err();
            assert!(format!("{error:#}").contains("injected verifier fault on exact target"));
        }
        let result = actual.generate_in_session(actual_id, request(&prompt, 3))?;
        let reference = serial.generate_in_session(serial_id, request(&prompt, 3))?;
        assert_eq!(actual.last_speculative_stats().accepted_tokens, accepted);
        assert_eq!(result.token_ids, reference.token_ids);
        target_same(&mut actual, &mut serial)?;
        let mut history = prompt.to_vec();
        history.extend_from_slice(&result.token_ids);
        let result = actual.generate_in_session(actual_id, request(&history, 3))?;
        let reference = serial.generate_in_session(serial_id, request(&history, 3))?;
        assert_eq!(result.token_ids, reference.token_ids);
        target_same(&mut actual, &mut serial)?;
    }
    Ok(())
}

#[test]
fn engine_eagle_verifier_fault_discards_candidates_and_retries_like_clean_native()
-> anyhow::Result<()> {
    let target_fixture = Fixture::new()?;
    let head_fixture = Fixture::new()?;
    let target = package(&target_fixture)?;
    let mut actual = engine(&target, Some(&head_fixture))?;
    let mut reference = engine(&target, Some(&head_fixture))?;
    let before = model(&actual)?.capture_state()?;
    let control =
        GenerationControl::from_cancellation_probe(|| false).with_checkpoint(|boundary| {
            anyhow::ensure!(
                boundary != GenerationBoundary::AfterVerifier,
                "injected EAGLE verifier fault before accepted-prefix installation"
            );
            Ok(())
        });
    let mut published = Vec::new();
    let error = actual
        .generate_with_control_callbacks(
            request(&[0, 1], 5),
            control,
            None,
            Some(&mut |event| {
                published.push(event.token_id);
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("injected EAGLE verifier fault"));
    assert!(published.is_empty());
    same(&model(&actual)?.capture_state()?, &before)?;
    assert_eq!(
        actual.generate(request(&[0, 1], 5))?.token_ids,
        reference.generate(request(&[0, 1], 5))?.token_ids,
    );
    target_same(&mut actual, &mut reference)?;
    same(
        &model(&actual)?.capture_state()?,
        &model(&reference)?.capture_state()?,
    )
}

#[test]
fn eagle_preserves_input_only_context_ids_without_confusing_embedding_rows_with_output_width()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let executor = fixture.executor(0)?;
    let mut target = fixture.decoder(1)?;
    let context = [0, 4];
    let seed = selected(&target.decode(&context, 0)?)?;
    let proposal = executor.prepare_proposal(&context, 3, seed, &target, None)?;
    let correction = selected(&target.decode(&[seed], 2)?)?;
    proposal.commit_verified(&[0, 4, seed, correction], &target)?;
    let saved = executor.capture_state()?;
    assert_eq!(saved.materialized_tokens(), &[0, 4, seed]);
    executor.restore_state(&executor.initial_state()?)?;
    executor.restore_state(&saved)?;
    same(&executor.capture_state()?, &saved)?;
    Ok(())
}

#[test]
fn eagle_capture_restore_share_the_original_cache_backing_until_last_owner_drops()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let executor = fixture.executor(0)?;
    let mut target = fixture.decoder(1)?;
    let context = [0, 1];
    let seed = selected(&target.decode(&context, 0)?)?;
    let proposal = executor.prepare_proposal(&context, 3, seed, &target, None)?;
    let correction = selected(&target.decode(&[seed], 2)?)?;
    proposal.commit_verified(&[0, 1, seed, correction], &target)?;
    let first = executor.capture_state()?;
    let map_owner = Rc::downgrade(&first.0.cache.owner);
    let second = executor.capture_state()?;
    assert!(Rc::ptr_eq(&first.0.cache.owner, &second.0.cache.owner));
    assert!(
        first
            .0
            .cache
            .snapshot
            .shares_cache_storage(&second.0.cache.snapshot)
    );
    executor.restore_state(&second)?;
    assert!(Rc::ptr_eq(
        &executor.lock()?.live_cache.owner,
        &first.0.cache.owner
    ));
    executor.restore_state(&executor.initial_state()?)?;
    drop(executor);
    drop(target);
    assert_eq!(map_owner.strong_count(), 2);
    drop(first);
    assert_eq!(map_owner.strong_count(), 1);
    assert!(fixture.books.used(Tier::Host) > 0);
    drop(second);
    assert!(map_owner.upgrade().is_none());
    let idle = fixture.memory.retained_bytes();
    assert_eq!(fixture.books.used(Tier::Host), idle);
    assert_eq!(fixture.manager.process_used(Tier::Host), idle);
    drop(map_owner);
    let idle = fixture.memory.retained_bytes();
    assert!(idle > 0);
    assert_eq!(fixture.books.used(Tier::Host), idle);
    assert_eq!(fixture.manager.process_used(Tier::Host), idle);
    assert_eq!(fixture.memory.trim_idle(u64::MAX)?, idle);
    assert_eq!(fixture.books.used(Tier::Host), 0);
    assert_eq!(fixture.manager.process_used(Tier::Host), 0);
    Ok(())
}

#[test]
fn eagle_hidden_threaded_forwards_keep_one_original_owner_for_the_unchanged_empty_cache()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let executor = fixture.executor_mode(0, onnx_genai_ort::Eagle3DraftKvMode::HiddenThreaded)?;
    let mut target = fixture.decoder(1)?;
    let context = [0, 1];
    let seed = selected(&target.decode(&context, 0)?)?;
    let before = executor.capture_state()?;
    let mut proposal = executor.prepare_proposal(&context, 2, seed, &target, None)?;
    let first = proposal.physical.current.clone();
    let input = proposal.tokens()[1];
    proposal
        .physical
        .forward(input, EagleTargetCursor(3), None)?;
    assert!(Rc::ptr_eq(
        &first.0.cache.owner,
        &proposal.physical.current.0.cache.owner
    ));
    assert!(
        first
            .0
            .cache
            .snapshot
            .shares_cache_storage(&proposal.physical.current.0.cache.snapshot)
    );
    assert_eq!(proposal.physical.current.0.cache.len(), 0);
    assert_eq!(proposal.physical.completed_forwards, 2);
    proposal.abort()?;
    same(&executor.capture_state()?, &before)?;
    Ok(())
}

#[test]
fn eagle_declared_feature_inventory_executes_one_two_and_four_actual_target_ports()
-> anyhow::Result<()> {
    for lanes in [1, 2, 4] {
        let fixture = Fixture::new()?;
        let mut names = hidden_names();
        names.push("anchor.extra".into());
        names.truncate(lanes);
        let graph = fixture.root.path().join("configured-eagle.onnx.textproto");
        write_head_lanes(&graph, 0, lanes)?;
        let config = crate::Eagle3Config {
            head_model: graph,
            target_hidden_outputs: names.clone(),
            embedding_weights: fixture.embedding()?,
            token_map: None,
            vocab_size: 3,
            hidden_size: 3,
            kv_mode: onnx_genai_ort::Eagle3DraftKvMode::GrowCache,
            num_speculative_tokens: 2,
        };
        crate::config::validate_eagle3_config(&config)?;
        let mut invalid = config.clone();
        invalid.target_hidden_outputs.clear();
        assert!(
            format!(
                "{:#}",
                crate::config::validate_eagle3_config(&invalid).unwrap_err()
            )
            .contains("at least one")
        );
        invalid.target_hidden_outputs = vec!["anchor.low".into(), "anchor.low".into()];
        assert!(
            format!(
                "{:#}",
                crate::config::validate_eagle3_config(&invalid).unwrap_err()
            )
            .contains("[1]")
        );
        let mut target = fixture.decoder(1)?;
        let executor = NativeEagleExecutor::load_package(
            &config,
            &mut target,
            &crate::keyed_weights::GraphWeightFiles::default(),
            NativeEagleLoadResources {
                onnx_load_limits: onnx_runtime_loader::OnnxLoadLimits::default(),
                portable_files: false,
                target_output_vocabulary: 3,
                cpu: fixture.resources.clone(),
                mapping: None,
                scope: fixture.scope.clone(),
            },
        )?;
        let context = [0, 1];
        let seed = selected(&target.decode(&context, 0)?)?;
        let expected = names
            .iter()
            .flat_map(|name| target.conditioning_output(name).unwrap().iter().copied())
            .collect::<Vec<_>>();
        let proposal = executor.prepare_proposal(&context, 3, seed, &target, None)?;
        assert_eq!(proposal.physical.completed_forwards, 2);
        assert_eq!(
            proposal
                .physical
                .current
                .0
                .fused
                .as_ref()
                .unwrap()
                .as_slice(),
            expected
        );
        assert_eq!(
            proposal.physical.current.0.fused.as_ref().unwrap().len(),
            3 * lanes
        );
        proposal.abort()?;
    }
    Ok(())
}

#[test]
fn eagle_complete_file_roundtrip_preserves_real_head_target_and_dormant_reenable()
-> anyhow::Result<()> {
    for dormant in [false, true] {
        let target_fixture = Fixture::new()?;
        let head_fixture = Fixture::new()?;
        let target = package(&target_fixture)?;
        let mut source = engine_files(
            &target,
            Some(&head_fixture),
            crate::NativeStateFilePolicy::Required,
        )?;
        let mut restored = engine_files(
            &target,
            Some(&head_fixture),
            crate::NativeStateFilePolicy::Required,
        )?;
        let sid = source.create_session()?;
        let rid = restored.create_session()?;
        let first = source.generate_in_session(sid, request(&[0, 1], 4))?;
        let mut history = vec![0, 1];
        history.extend_from_slice(&first.token_ids);
        if dormant {
            let mut ordinary = request(&history, 3);
            ordinary.options.speculative_mode = Some(crate::SpeculativeMode::None);
            let more = source.generate_in_session(sid, ordinary)?;
            history.extend_from_slice(&more.token_ids);
        }
        let retained = model(&source)?.capture_state()?;
        assert!(
            !retained.0.cache.is_empty() && retained.0.cache.tensors().count() > 0,
            "complete file acceptance must exercise actual nonempty head KV payload"
        );
        let mut bytes = Vec::new();
        source.write_native_session_state(
            sid,
            &mut bytes,
            crate::native_decode::NativeStateFileLimits::default(),
        )?;
        same(&retained, &model(&source)?.capture_state()?)?;
        source.reset_session(sid)?;
        same(&retained, &model(&source)?.capture_state()?)?;
        let mut empty_file = Vec::new();
        source.write_native_slot_state(
            &mut empty_file,
            crate::native_decode::NativeStateFileLimits::default(),
        )?;
        same(&retained, &model(&source)?.capture_state()?)?;
        restored.restore_native_slot_state(
            &mut empty_file.as_slice(),
            crate::native_decode::NativeStateFileLimits::default(),
        )?;
        same(
            &model(&restored)?.initial_state()?,
            &model(&restored)?.capture_state()?,
        )?;
        source.restore_native_session_state(
            sid,
            &mut bytes.as_slice(),
            crate::native_decode::NativeStateFileLimits::default(),
        )?;
        restored.restore_native_session_state(
            rid,
            &mut bytes.as_slice(),
            crate::native_decode::NativeStateFileLimits::default(),
        )?;
        target_same(&mut source, &mut restored)?;
        same(&retained, &model(&restored)?.capture_state()?)?;
        let plan = source.prepare_session_fork(sid, crate::SessionPosition::new(history.len()))?;
        let fork = source.fork_session(plan)?;
        let left = source.generate_in_session(fork, request(&history, 4))?;
        let right = restored.generate_in_session(rid, request(&history, 4))?;
        assert_eq!(left.token_ids, right.token_ids);
        target_same(&mut source, &mut restored)?;
        same(
            &model(&source)?.capture_state()?,
            &model(&restored)?.capture_state()?,
        )?;
        let original = source.generate_in_session(sid, request(&history, 4))?;
        assert_eq!(left.token_ids, original.token_ids);
        target_same(&mut source, &mut restored)?;
        same(
            &model(&source)?.capture_state()?,
            &model(&restored)?.capture_state()?,
        )?;
    }
    Ok(())
}

fn rewritten_eagle_manifest(
    bytes: &[u8],
    mutate: impl FnOnce(&mut serde_json::Value),
) -> anyhow::Result<(Vec<u8>, usize)> {
    let size = usize::try_from(u64::from_le_bytes(bytes[40..48].try_into()?))?;
    let mut value: serde_json::Value = serde_json::from_slice(&bytes[56..56 + size])?;
    assert_eq!(value["proposer"]["kind"], "eagle");
    mutate(&mut value["proposer"]["state"]);
    let manifest = serde_json::to_vec(&value)?;
    let mut rewritten = bytes[..56].to_vec();
    rewritten[40..48].copy_from_slice(&u64::try_from(manifest.len())?.to_le_bytes());
    rewritten.extend_from_slice(&manifest);
    let end = rewritten.len();
    rewritten.extend_from_slice(&bytes[56 + size..]);
    Ok((rewritten, end))
}
#[test]
fn eagle_complete_file_preflight_truncation_pressure_and_last_alias_preserve_actual_owners()
-> anyhow::Result<()> {
    let target_fixture = Fixture::new()?;
    let head_fixture = Fixture::new()?;
    let target = package(&target_fixture)?;
    let mut source = engine_files(
        &target,
        Some(&head_fixture),
        crate::NativeStateFilePolicy::Required,
    )?;
    let mut destination = engine_files(
        &target,
        Some(&head_fixture),
        crate::NativeStateFilePolicy::Required,
    )?;
    let sid = source.create_session()?;
    let did = destination.create_session()?;
    source.generate_in_session(sid, request(&[0, 1], 4))?;
    let mut bytes = Vec::new();
    let limits = crate::native_decode::NativeStateFileLimits::default();
    source.write_native_session_state(sid, &mut bytes, limits)?;
    destination.restore_native_session_state(did, &mut bytes.as_slice(), limits)?;
    let saved = model(&destination)?.capture_state()?;
    assert!(
        !saved.0.cache.is_empty() && saved.0.cache.tensors().count() > 0,
        "negative import tests must contain real KV tensors"
    );
    let memory = destination.governor.memory().clone();
    if let Some(registry) = memory.pressure_registry(Tier::Host) {
        registry.reclaim(u64::MAX)?;
    }
    let used = memory.used(Tier::Host);
    let process = destination.governor.process_memory_manager();
    let process_used = process.process_used(Tier::Host);
    for case in 0..3 {
        let (bad, end) = rewritten_eagle_manifest(&bytes, |state| match case {
            0 => {
                let old = state["artifact"][0].as_u64().unwrap();
                state["artifact"][0] = serde_json::json!(old ^ 1);
            }
            1 => {
                let cache = state["cache"].as_array_mut().unwrap();
                cache.last_mut().unwrap()["shape"][0] = serde_json::json!(2);
            }
            _ => {
                let nodes = state["graph"]["components"][0]["nodes"]
                    .as_array_mut()
                    .unwrap();
                let node = nodes.last_mut().unwrap();
                let old = node["schema"].as_str().unwrap().to_owned();
                node["schema"] = serde_json::json!(format!("{old}-invalid"));
            }
        })?;
        let mut reader = std::io::Cursor::new(bad);
        let error = destination
            .restore_native_session_state(did, &mut reader, limits)
            .unwrap_err();
        assert_eq!(
            reader.position(),
            u64::try_from(end)?,
            "all proposer schema/identity checks precede any target payload: {error:#}"
        );
        assert_eq!(
            memory.used(Tier::Host),
            used,
            "rejected complete file must release its actual new owners before any observation capture"
        );
        assert_eq!(
            process.process_used(Tier::Host),
            process_used,
            "rejected complete file must restore process capacity before observation"
        );
        same(&saved, &model(&destination)?.capture_state()?)?;
        target_same(&mut source, &mut destination)?;
        assert_eq!(memory.used(Tier::Host), used);
        assert_eq!(process.process_used(Tier::Host), process_used);
    }
    let size = usize::try_from(u64::from_le_bytes(bytes[40..48].try_into()?))?;
    for end in [56 + size, bytes.len() - 33, bytes.len() - 1] {
        assert!(
            destination
                .restore_native_session_state(did, &mut &bytes[..end], limits)
                .is_err()
        );
        assert_eq!(
            memory.used(Tier::Host),
            used,
            "rejected complete file must release its actual new owners before any observation capture"
        );
        assert_eq!(
            process.process_used(Tier::Host),
            process_used,
            "rejected complete file must restore process capacity before observation"
        );
        same(&saved, &model(&destination)?.capture_state()?)?;
        target_same(&mut source, &mut destination)?;
        assert_eq!(memory.used(Tier::Host), used);
        assert_eq!(process.process_used(Tier::Host), process_used);
    }
    let available = memory.available(Tier::Host);
    assert!(available > 1);
    let pressure = crate::engine::native_session_snapshot::reserve(&memory, available - 1)?;
    assert!(
        destination
            .restore_native_session_state(did, &mut bytes.as_slice(), limits)
            .is_err()
    );
    drop(pressure);
    same(&saved, &model(&destination)?.capture_state()?)?;
    target_same(&mut source, &mut destination)?;
    assert_eq!(memory.used(Tier::Host), used);
    assert_eq!(process.process_used(Tier::Host), process_used);
    let metadata = Rc::downgrade(
        saved
            .0
            ._portable_metadata
            .as_ref()
            .context("imported metadata owner")?,
    );
    let cache = Rc::downgrade(&saved.0.cache.owner);
    let alias = saved.clone();
    drop(destination);
    drop(saved);
    assert!(metadata.upgrade().is_some());
    assert!(cache.upgrade().is_some());
    let source_memory = source.governor.memory().clone();
    drop(source);
    drop(alias);
    assert!(metadata.upgrade().is_none());
    assert!(cache.upgrade().is_none());
    drop(cache);
    for owner in [&memory, &source_memory] {
        if let Some(registry) = owner.pressure_registry(Tier::Host) {
            registry.reclaim(u64::MAX)?;
        }
    }
    assert_eq!(memory.used(Tier::Host), 0);
    assert_eq!(process.process_used(Tier::Host), 0);
    Ok(())
}

#[test]
fn eagle_complete_file_late_target_install_failure_retires_import_and_history_before_retry()
-> anyhow::Result<()> {
    let target_fixture = Fixture::new()?;
    let head_fixture = Fixture::new()?;
    let target = package(&target_fixture)?;
    let mut source = engine_files(
        &target,
        Some(&head_fixture),
        crate::NativeStateFilePolicy::Required,
    )?;
    let mut destination = engine_files(
        &target,
        Some(&head_fixture),
        crate::NativeStateFilePolicy::Required,
    )?;
    let sid = source.create_session()?;
    let did = destination.create_session()?;
    source.generate_in_session(sid, request(&[0, 1], 4))?;
    let mut bytes = Vec::new();
    let limits = crate::native_decode::NativeStateFileLimits::default();
    source.write_native_session_state(sid, &mut bytes, limits)?;
    destination.restore_native_session_state(did, &mut bytes.as_slice(), limits)?;
    let saved = model(&destination)?.capture_state()?;
    let memory = destination.governor.memory().clone();
    let manager = destination.governor.process_memory_manager();
    if let Some(registry) = memory.pressure_registry(Tier::Host) {
        registry.reclaim(u64::MAX)?;
    }
    let baseline = (memory.used(Tier::Host), manager.process_used(Tier::Host));
    let before_records = manager.snapshot()?;
    let phases = Arc::new(Mutex::new(Vec::new()));
    let _installation_observer = crate::engine::native_session_snapshot::observe_installation({
        let phases = phases.clone();
        let manager = manager.clone();
        move |phase| {
            phases.lock().unwrap().push((
                phase,
                manager
                    .snapshot()
                    .expect("read actual installation owner phase"),
            ));
        }
    })?;
    destination
        .native_session
        .as_mut()
        .context("actual target")?
        .fail_past_restores_for_test(1);
    let error = destination
        .restore_native_session_state(did, &mut bytes.as_slice(), limits)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("injected native state restore failure after CPU KV writes"),
        "{error:#}"
    );
    let after_records = manager.snapshot()?;
    let mut captured_phases = phases.lock().unwrap();
    captured_phases.insert(0, ("before-read", before_records));
    captured_phases.push(("after-return", after_records));
    for (phase, snapshot) in captured_phases.iter() {
        let rows = serde_json::json!({
            "process_used": snapshot.process_used,
            "allocations": snapshot.allocations.iter().map(|row| serde_json::json!({
                "identity": format!("{:?}", row.identity), "bytes": row.charged_bytes,
                "process_reserved": row.process_reserved_bytes, "physical": row.physical_bytes,
                "role": format!("{:?}", row.role), "state": format!("{:?}", row.state),
                "holder": row.holder_label.as_ref(),
            })).collect::<Vec<_>>(),
            "external_capacities": snapshot.external_capacities.iter().map(|row| serde_json::json!({
                "id": row.id, "bytes": row.bytes, "process_reserved": row.process_reserved_bytes,
                "authority": format!("{:?}", row.authority), "holder": format!("{:?}", row.holder),
                "role": format!("{:?}", row.role),
            })).collect::<Vec<_>>(),
        });
        eprintln!(
            "ACTUAL_INSTALL_OWNER_PHASE {phase} {}",
            serde_json::to_string(&rows)?
        );
    }
    drop(captured_phases);
    assert_eq!(
        (memory.used(Tier::Host), manager.process_used(Tier::Host)),
        baseline,
        "a complete read followed by real target installation refusal must retire only imported candidates, including the new logical history"
    );
    same(&saved, &model(&destination)?.capture_state()?)?;
    target_same(&mut source, &mut destination)?;
    destination.restore_native_session_state(did, &mut bytes.as_slice(), limits)?;
    same(&saved, &model(&destination)?.capture_state()?)?;
    target_same(&mut source, &mut destination)?;
    Ok(())
}

#[test]
fn eagle_complete_file_binds_all_loaded_embedding_map_feature_and_mode_assets_before_target_payload()
-> anyhow::Result<()> {
    for case in 0..4 {
        let target_fixture = Fixture::new()?;
        let head_fixture = Fixture::new()?;
        let target = package(&target_fixture)?;
        let graph = head_fixture.root.path().join("asset-head.onnx.textproto");
        write_head(&graph, 0)?;
        let embedding = head_fixture.root.path().join("full-input-embedding.bin");
        let original = [1f32, 0., 0., 0., 1., 0., 0., 0., 1., 4., 5., 6.];
        let write_embedding = |values: &[f32]| {
            std::fs::write(
                &embedding,
                values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        };
        write_embedding(&original)?;
        let map = head_fixture.root.path().join("draft-map.bin");
        std::fs::write(
            &map,
            [0i64, 1, 2]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        let mut config = crate::Eagle3Config {
            head_model: graph,
            target_hidden_outputs: hidden_names(),
            embedding_weights: embedding.clone(),
            token_map: Some(map.clone()),
            vocab_size: 4,
            hidden_size: 3,
            kv_mode: onnx_genai_ort::Eagle3DraftKvMode::GrowCache,
            num_speculative_tokens: 3,
        };
        let load = |config: crate::Eagle3Config| {
            crate::Engine::from_dir(
                &target.root,
                crate::EngineConfig {
                    decode_backend: crate::EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    native_state_files: crate::NativeStateFilePolicy::Required,
                    speculative_mode: crate::SpeculativeMode::Eagle3(config),
                    ..Default::default()
                },
            )
        };
        let mut source = load(config.clone())?;
        let sid = source.create_session()?;
        source.generate_in_session(sid, request(&[0, 1], 4))?;
        match case {
            0 => {
                let mut changed = original;
                changed[11] = 7.;
                write_embedding(&changed)?;
            }
            1 => std::fs::write(
                &map,
                [0i64, 2, 1]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect::<Vec<_>>(),
            )?,
            2 => config.target_hidden_outputs.reverse(),
            _ => config.kv_mode = onnx_genai_ort::Eagle3DraftKvMode::HiddenThreaded,
        }
        let mut bytes = Vec::new();
        let limits = crate::native_decode::NativeStateFileLimits::default();
        source.write_native_session_state(sid, &mut bytes, limits)?;
        let mut foreign = load(config)?;
        let source_owner = model(&source)?;
        let foreign_owner = model(&foreign)?;
        assert_ne!(
            source_owner.lock()?.artifact,
            foreign_owner.lock()?.artifact,
            "every loaded embedding/map/ordered-feature/mode contract must have its own complete identity"
        );
        let fid = foreign.create_session()?;
        if case == 0 {
            let owner = model(&source)?;
            let state = owner.capture_state()?;
            let source_memory = source.governor.memory().clone();
            let baseline = source_memory.used(Tier::Host);
            let layout = state.portable_layout(&owner, limits, &source_memory)?;
            let proof = owner.validate_portable_layout(layout, limits, &source_memory)?;
            struct NoRead(usize);
            impl std::io::Read for NoRead {
                fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                    self.0 += 1;
                    Err(std::io::Error::other("foreign proof must not read payload"))
                }
            }
            let foreign_memory = foreign.governor.memory().clone();
            let raw = Arc::new(crate::engine::native_session_snapshot::reserve(
                &foreign_memory,
                1,
            )?);
            let mut reader = NoRead(0);
            let publication_scope = model(&foreign)?.lock()?.scope.clone();
            let publication =
                crate::native_file_publication::NativeFilePublication::new(&publication_scope);
            let error = model(&foreign)?
                .read_portable_payload(
                    proof,
                    &mut reader,
                    &foreign_memory,
                    raw,
                    publication.read_lease(),
                )
                .unwrap_err();
            assert!(format!("{error:#}").contains("another actual provider"));
            assert_eq!(reader.0, 0);
            assert_eq!(source_memory.used(Tier::Host), baseline);
        }
        let before = model(&foreign)?.capture_state()?;
        let end = 56 + u64::from_le_bytes(bytes[40..48].try_into()?);
        let mut reader = std::io::Cursor::new(bytes);
        let error = foreign
            .restore_native_session_state(fid, &mut reader, limits)
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("identity differs")
                || format!("{error:#}").contains("conditioning output"),
            "asset case {case}: {error:#}"
        );
        assert_eq!(
            reader.position(),
            end,
            "asset case {case} must reject before any target payload"
        );
        same(&before, &model(&foreign)?.capture_state()?)?;
    }
    Ok(())
}

fn per_cache_axis_executor(fixture: &Fixture, path: &Path) -> anyhow::Result<NativeEagleExecutor> {
    let head = NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
        onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
        component_name: "eagle_head",
        path,
        package_root: fixture.root.path(),
        graph_weights: &crate::keyed_weights::GraphWeightFiles::default(),
        device: &NativeDecodeDevice::Cpu,
        resources: fixture.resources.clone(),
        mapping_admission: None,
        portable_files: true,
    })?;
    let weights =
        crate::model_f32_weights::F32WeightAllocator::from_cpu_resources(&fixture.resources)
            .read_matrix(&fixture.embedding()?, 3, 3)?;
    NativeEagleExecutor::new(
        head,
        LinearEmbedder::from_weights(weights, 3, 3)?,
        None,
        hidden_names(),
        Eagle3DecodeOptions {
            kv_mode: onnx_genai_ort::Eagle3DraftKvMode::GrowCache,
            batch_size: 1,
        },
        fixture.scope.clone(),
    )
}
#[test]
fn eagle_actual_per_cache_sequence_axes_and_mixed_dtypes_roundtrip_without_rank_or_first_cache_guesses()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let path = fixture.root.path().join("mixed-cache-axes.onnx.textproto");
    write_head(&path, 0)?;
    let original = std::fs::read_to_string(&path)?;
    let mut lines = Vec::new();
    for line in original.lines() {
        let mut line = line.to_owned();
        if (line.trim_start().starts_with("input {name:")
            || line.trim_start().starts_with("output {name:"))
            && (line.contains("past_key_values.0.key") || line.contains("present.0.key"))
        {
            for variable in ["P", "T"] {
                line = line.replace(
                    &format!(
                        "dim {{dim_value:1}} dim {{dim_value:1}} dim {{dim_param:\"{variable}\"}}"
                    ),
                    &format!(
                        "dim {{dim_value:1}} dim {{dim_param:\"{variable}\"}} dim {{dim_value:1}}"
                    ),
                );
            }
        }
        if line.contains("op_type:\"Concat\"") && line.contains("past_key_values.0.key") {
            line = line.replace("type:INT i:2", "type:INT i:1");
        }
        if (line.trim_start().starts_with("input {name:")
            || line.trim_start().starts_with("output {name:"))
            && (line.contains("past_key_values.0.value") || line.contains("present.0.value"))
        {
            line = line.replace("elem_type:1 ", "elem_type:10 ");
        }
        if line.contains("op_type:\"Unsqueeze\"") && line.contains("output:\"current.value\"") {
            lines.push(" node {op_type:\"Cast\" input:\"draft_logits\" output:\"value.fp16\" attribute {name:\"to\" type:INT i:10}}".to_owned());
            line = line.replace("input:\"draft_logits\"", "input:\"value.fp16\"");
        }
        lines.push(line);
    }
    std::fs::write(&path, lines.join("\n"))?;
    let source = per_cache_axis_executor(&fixture, &path)?;
    let destination = per_cache_axis_executor(&fixture, &path)?;
    let actual: Vec<_> = source
        .lock()?
        .session
        .cache_inputs()
        .map(|(name, dtype, _, axis)| (name.to_owned(), dtype, axis))
        .collect();
    assert!(
        actual
            .iter()
            .any(|(name, dtype, axis)| name.ends_with("key")
                && *axis == 1
                && *dtype == onnx_genai_model_io::DataType::Float32)
    );
    assert!(
        actual
            .iter()
            .any(|(name, dtype, axis)| name.ends_with("value")
                && *axis == 2
                && *dtype == onnx_genai_model_io::DataType::Float16)
    );
    let mut target = fixture.decoder(0)?;
    let context = [0, 1];
    let seed = selected(&target.decode(&context, 0)?)?;
    let proposal = source.prepare_proposal(&context, 3, seed, &target, None)?;
    assert_eq!(proposal.tokens().as_slice(), &[1, 1, 1]);
    drop(target.decode(&[1], 2)?);
    drop(target.decode(&[1], 3)?);
    proposal.commit_verified(&[0, 1, 1, 1, 1], &target)?;
    let saved = source.capture_state()?;
    assert_eq!(saved.0.cache.len(), 2);
    assert_eq!(
        saved
            .0
            .cache
            .tensor("past_key_values.0.key")
            .context("key")?
            .shape(),
        &[1, 2, 1, 3]
    );
    assert_eq!(
        saved
            .0
            .cache
            .tensor("past_key_values.0.value")
            .context("value")?
            .shape(),
        &[1, 1, 2, 3]
    );
    let limits = crate::native_decode::NativeStateFileLimits::default();
    let layout = saved.portable_layout(&source, limits, fixture.books.as_ref())?;
    let mut body = Vec::new();
    saved.write_portable_payload(&layout, &mut body)?;
    let json = serde_json::to_vec(&layout)?;
    let raw = Arc::new(crate::engine::native_session_snapshot::reserve(
        fixture.books.as_ref(),
        u64::try_from(json.len())?
            .checked_mul(16)
            .and_then(|n| n.checked_add(4096))
            .context("raw metadata bound")?,
    )?);
    let proof = destination.validate_portable_layout(
        serde_json::from_slice(&json)?,
        limits,
        fixture.books.as_ref(),
    )?;
    let mut reader = std::io::Cursor::new(body);
    let publication_scope = destination.lock()?.scope.clone();
    let publication =
        crate::native_file_publication::NativeFilePublication::new(&publication_scope);
    let imported = destination.read_portable_payload(
        proof,
        &mut reader,
        fixture.books.as_ref(),
        raw,
        publication.read_lease(),
    )?;
    assert_eq!(reader.position(), layout.payload_bytes()?);
    publication.commit();
    same(&saved, &imported)?;
    destination.restore_state(&imported)?;
    drop(target.decode(&[1], 4)?);
    let target_before = target.snapshot_past()?;
    let history = [0, 1, 1, 1, 1];
    let proposal = source.prepare_proposal(&history, 2, 1, &target, None)?;
    drop(target.decode(&[1], 5)?);
    proposal.commit_verified(&[0, 1, 1, 1, 1, 1, 1], &target)?;
    let expected = source.capture_state()?;
    target.restore_past_snapshot(&target_before)?;
    let proposal = destination.prepare_proposal(&history, 2, 1, &target, None)?;
    drop(target.decode(&[1], 5)?);
    proposal.commit_verified(&[0, 1, 1, 1, 1, 1, 1], &target)?;
    same(&expected, &destination.capture_state()?)?;
    Ok(())
}
#[test]
fn eagle_cache_axis_missing_or_ambiguous_metadata_refuses_without_rank_fallback()
-> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let path = fixture.root.path().join("layout-metadata.onnx.textproto");
    write_head(&path, 0)?;
    let model = per_cache_axis_executor(&fixture, &path)?;
    let adapter = model.lock()?.head.executor();
    for ambiguous in [false, true] {
        let mut inputs = adapter.inputs().to_vec();
        let outputs = adapter.outputs().to_vec();
        let key = inputs
            .iter_mut()
            .find(|input| input.name == "past_key_values.0.key")
            .context("key metadata")?;
        if ambiguous {
            key.shape[1] = -1;
        } else {
            key.shape[2] = 1;
        }
        let metadata = onnx_genai_model_io::GraphIoMetadata::new(inputs, outputs);
        let error = Eagle3DecodeSession::detect(&metadata).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("past_key_values.0.key"));
        assert!(message.contains(if ambiguous {
            "ambiguous"
        } else {
            "no declared"
        }));
    }
    assert_eq!(model.lock()?.completed_forwards, 0);
    Ok(())
}

#[test]
fn eagle_graph_failures_name_actual_component_and_retain_session_cause() -> anyhow::Result<()> {
    {
        let fixture = Fixture::new()?;
        let model = fixture.executor(0)?;
        let head = model.lock()?.head.clone();
        let mut execution = head.executor();
        let error = execution
            .run(&[])
            .err()
            .expect("the actual Eagle graph requires its declared input tensors");
        let error = anyhow::Error::new(error);
        let message = format!("{error:#}");
        assert!(error.to_string().contains("eagle_head"), "{message}");
        assert!(!message.contains("MTP"), "{message}");
        assert!(
            error.chain().any(|cause| cause
                .downcast_ref::<onnx_runtime_session::SessionError>()
                .is_some()),
            "original Session error must survive the shared proposer boundary: {message}"
        );
        assert!(
            message.contains("inputs_embeds"),
            "missing actual input must be named: {message}"
        );
    }
    let fixture = Fixture::new()?;
    let path = fixture.root.path().join("failing-eagle.onnx.textproto");
    write_head(&path, 0)?;
    let source = std::fs::read_to_string(&path)?;
    let original =
        " node {op_type:\"Add\" input:\"scores\" input:\"noise\" output:\"draft_logits\"}";
    anyhow::ensure!(
        source.contains(original),
        "Eagle fixture lost its declared logits node"
    );
    let source = source.replacen(original, " initializer {name:\"bad_indices\" data_type:7 dims:3 int64_data:9 int64_data:9 int64_data:9}\n node {name:\"eagle_bad_gather\" op_type:\"Gather\" input:\"scores\" input:\"bad_indices\" output:\"draft_logits\" attribute {name:\"axis\" type:INT i:2}}", 1);
    std::fs::write(&path, source)?;
    let model =
        fixture.executor_from_head_file(&path, onnx_genai_ort::Eagle3DraftKvMode::GrowCache)?;
    let mut target = fixture.decoder(1)?;
    let context = [0, 1];
    let seed = selected(&target.decode(&context, 0)?)?;
    let before = model.capture_state()?;
    let error = model
        .prepare_proposal(&context, 2, seed, &target, None)
        .err()
        .expect("actual Gather must reject index9 for its3-wide scores");
    let message = format!("{error:#}");
    assert!(
        message.contains("eagle_head")
            && message.contains("Gather")
            && (message.contains("index9") || message.contains("index 9")),
        "{message}"
    );
    assert!(!message.contains("MTP"), "{message}");
    assert!(
        error.chain().any(|cause| cause
            .downcast_ref::<onnx_runtime_session::SessionError>()
            .is_some()),
        "original execution cause must survive: {message}"
    );
    same(&before, &model.capture_state()?)?;
    Ok(())
}
