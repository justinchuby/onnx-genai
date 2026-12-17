//! Real Engine turn/row admission, not a fake inference backend.
use super::*;
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuCacheRetention, CpuExecutionProvider};
use onnx_runtime_memory_api::Tier;
use onnx_runtime_memory_governor::MemoryGovernor;
use onnx_runtime_session::{HostTensorAllocator, InferenceSession, OwnedHostArray};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

fn managed_engine() -> anyhow::Result<(Engine, HostTensorAllocator)> {
    let (engine, allocator, _) = managed_engine_with_memory()?;
    Ok((engine, allocator))
}
fn managed_engine_with_memory() -> anyhow::Result<(Engine, HostTensorAllocator, CpuBufferMemory)> {
    let mut engine =
        super::tests::model_free_rewind_test_engine(PagedKvCache::new(1, 1), HashMap::new())?;
    let limits = ResourceLimits {
        host_ram_limit: ResourceLimit::Bytes(1024 * 1024),
        ..ResourceLimits::default()
    };
    let governor = Arc::new(EngineResourceGovernor::new(
        limits,
        false,
        ModelKvConfig::known(1, 1),
        0,
    )?);
    let memory = CpuBufferMemory::governed(
        &governor.process_memory_manager(),
        Arc::new(governor.memory().clone()),
    )?;
    let resources = governor
        .cpu_memory_resources(CpuCacheRetention::default())
        .with_buffer_memory(memory.clone())?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(resources)?);
    let original = super::tests::tiny_dense_native_decoder();
    let graph = original.graph().clone();
    drop(original);
    let session = InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(onnx_runtime_loader::WeightStore::new()),
        Path::new("."),
        cpu,
        None,
    )?;
    let context = session.host_tensor_allocator()?;
    engine.governor = governor;
    engine.decode_backend = EngineDecodeBackend::Native;
    engine.native_session = Some(
        crate::native_decode::NativeDecodeSession::from_session_with_io(
            session,
            &super::tests::tiny_dense_decoder_io(),
        )?,
    );
    let scope = engine.processor_allocation_scope()?;
    engine
        .native_session
        .as_mut()
        .unwrap()
        .bind_semantic_payload_scope(scope)?;
    Ok((engine, context, memory))
}
/// Measure the actual admitted numeric workspace in this fixture's real Host
/// domain. This only sizes pressure so older COW/sampler failure sites remain
/// reachable; it is not a substitute for their independent failure assertions.
fn numeric_admission_bytes(
    engine: &Engine,
    options: &GenerateOptions,
    pool: &CpuBufferMemory,
) -> anyhow::Result<u64> {
    pool.trim_idle(u64::MAX)?;
    let native = engine
        .native_session
        .as_ref()
        .context("Native quota fixture decoder")?;
    let session = native.inference_session();
    let graph = session.graph();
    let name = super::tests::tiny_dense_decoder_io()
        .logits_output
        .context("fixture logits role")?;
    let output = graph
        .outputs()
        .iter()
        .copied()
        .find(|id| graph.value(*id).name.as_deref() == Some(name.as_str()))
        .context("fixture declared logits output")?;
    let vocab = graph
        .value(output)
        .shape()
        .last()
        .and_then(|dim| dim.as_static())
        .context("fixture declared logits width")?;
    let allocator = session.host_tensor_allocator()?;
    let mut backing = allocator.array::<f32>(vocab)?;
    backing.as_mut_slice().fill(0.);
    let row = crate::LogitsBatch::from_array(backing, 1, vocab)?
        .into_iter()
        .next()
        .context("fixture scoring row")?;
    let scope = engine.processor_allocation_scope()?;
    let before = scope.memory_governor().used(Tier::Host);
    let manager = engine.governor.process_memory_manager();
    let process_before = manager.process_used(Tier::Host);
    let probe = crate::decode_loop::ProbabilitySnapshot::capture(options, &row, &scope, None)?
        .context("fixture must request numeric probabilities")?;
    let bytes = scope
        .memory_governor()
        .used(Tier::Host)
        .checked_sub(before)
        .context("numeric workspace must retain its actual Host allocation")?;
    assert!(bytes > 0);
    drop(probe);
    // Unscored workspace has not published numeric outputs. Its pending
    // aggregate guard physically retires all three private arrays.
    assert_eq!(pool.retained_bytes(), 0);
    assert_eq!(scope.memory_governor().used(Tier::Host), before);
    assert_eq!(manager.process_used(Tier::Host), process_before);
    drop(row);
    let row_bytes = u64::try_from(vocab * std::mem::size_of::<f32>())?;
    assert_eq!(pool.retained_bytes(), row_bytes);
    assert_eq!(pool.trim_idle(u64::MAX)?, row_bytes);
    Ok(bytes)
}

fn request(source: crate::LogprobSource) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2]));
    request.options.max_new_tokens = 1;
    request.options.stop_on_eos = false;
    request.options.seed = Some(7);
    request.options.greedy = false;
    request.options.max_constraint_bytes = 4096;
    request.options.temperature = 1.0;
    request.options.top_k = 0;
    request.options.top_p = 1.0;
    request.options.min_p = 0.0;
    request.options.top_logprobs = Some(2);
    request.options.logprob_source = source;
    request
        .options
        .logit_bias
        .insert(1, crate::logits::LogitBias::Add(1.0));
    request
}
#[test]
fn actual_native_row_copy_denial_after_forward_rolls_back_and_same_engine_retry_preserves_model_probabilities()
-> anyhow::Result<()> {
    for reserve_numeric in [false, true] {
        let (mut engine, context, pool) = managed_engine_with_memory()?;
        let session = engine.create_session()?;
        let numeric_bytes = if reserve_numeric {
            numeric_admission_bytes(
                &engine,
                &request(crate::LogprobSource::Model).options,
                &pool,
            )?
        } else {
            0
        };
        let memory = engine.governor.memory().clone();
        let initial_used = memory.used(Tier::Host);
        let fired = Arc::new(AtomicBool::new(false));
        let forwarded_used = Arc::new(AtomicU64::new(0));
        let processed = Arc::new(AtomicUsize::new(0));
        let blocker = Arc::new(Mutex::new(None::<OwnedHostArray<u8>>));
        let control = crate::GenerationControl::new()
            .with_checkpoint({
                let fired = Arc::clone(&fired);
                let blocker = Arc::clone(&blocker);
                let context = context.clone();
                let pool = pool.clone();
                let forwarded_used = Arc::clone(&forwarded_used);
                move |boundary| {
                    if boundary == crate::GenerationBoundary::AfterDecoderForward
                        && !fired.swap(true, Ordering::Relaxed)
                    {
                        // This is the production checkpoint after the real decoder
                        // advanced KV. Leave the measured numeric workspace in the
                        // COW branch, or no headroom in the numeric-denial branch.
                        forwarded_used.store(memory.used(Tier::Host), Ordering::Relaxed);
                        pool.trim_idle(u64::MAX)?;
                        let available = memory.available(Tier::Host);
                        anyhow::ensure!(
                            available > numeric_bytes + 8,
                            "fixture must reach sampling with meaningful Host headroom"
                        );
                        *blocker.lock().unwrap() =
                            Some(context.array::<u8>(usize::try_from(available - numeric_bytes)?)?);
                    }
                    Ok(())
                }
            })
            .with_prompt_progress({
                let processed = Arc::clone(&processed);
                move |progress| {
                    processed.fetch_max(progress.processed, Ordering::Relaxed);
                    Ok(())
                }
            });
        let failed = engine
            .generate_in_session_with_control_callbacks(
                session,
                request(crate::LogprobSource::Model),
                control,
                None,
                None,
            )
            .unwrap_err();
        assert!(
            format!("{failed:#}").contains(if reserve_numeric {
                "admit mutable Native logits row"
            } else {
                "admit probability ranking and output before sampling"
            }),
            "{failed:#}"
        );
        assert!(fired.load(Ordering::Relaxed));
        assert_eq!(
            processed.load(Ordering::Relaxed),
            2,
            "actual prompt forward must finish before numeric/COW admission denial"
        );
        assert!(forwarded_used.load(Ordering::Relaxed) > initial_used);
        assert_eq!(engine.session_token_count(session)?, 0);
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
        drop(blocker.lock().unwrap().take());
        let retried = engine.generate_in_session(session, request(crate::LogprobSource::Model))?;
        let (mut cold, _) = managed_engine()?;
        let cold_session = cold.create_session()?;
        let reference =
            cold.generate_in_session(cold_session, request(crate::LogprobSource::Model))?;
        assert_eq!(
            retried.token_ids, reference.token_ids,
            "denial/retry must preserve the seeded request stream"
        );
        assert_eq!(retried.token_ids.len(), 1);
        let model = retried.logprobs.as_ref().unwrap().get(0).unwrap().logprob();
        assert!(
            (model + std::f32::consts::LN_2).abs() < 1e-6,
            "raw duplicate logits must have model probability 1/2"
        );
        let (mut processed_engine, _) = managed_engine()?;
        let processed_session = processed_engine.create_session()?;
        let processed_result = processed_engine
            .generate_in_session(processed_session, request(crate::LogprobSource::Processed))?;
        assert_eq!(processed_result.token_ids, retried.token_ids);
        let token = processed_result.token_ids[0];
        let normalizer = (1.0_f64 + 1.0_f64.exp()).ln();
        let expected = if token == 1 {
            (1.0 - normalizer) as f32
        } else {
            -normalizer as f32
        };
        let actual = processed_result
            .logprobs
            .as_ref()
            .unwrap()
            .get(0)
            .unwrap()
            .logprob();
        assert!(
            (actual - expected).abs() < 1e-6,
            "processed probabilities must include the +1 bias while Model preserves the original row"
        );
    }
    Ok(())
}

#[test]
fn native_token_history_matching_managed_domain_funds_exactly_one_owner_and_aliases()
-> anyhow::Result<()> {
    let (engine, context, pool) = managed_engine_with_memory()?;
    let memory = engine.governor.memory().clone();
    let manager = engine.governor.process_memory_manager();
    let funding = context
        .host_payload_funding()
        .expect("real managed fixture must report its allocation domain");
    assert!(funding.matches(memory.authority_id(Tier::Host), &manager));
    let unrelated = onnx_runtime_memory_governor::LedgerGovernor::new(
        onnx_runtime_memory_governor::LeaseLedger::new_for_device(
            onnx_runtime_memory_api::DeviceKey::HOST,
            0,
            1024 * 1024,
            0,
        ),
    );
    assert!(
        !funding.matches(unrelated.authority_id(Tier::Host), &manager),
        "matching manager alone must not establish this Engine's funding authority"
    );
    let before = memory.used(Tier::Host);
    let physical = manager.process_used(Tier::Host);
    let history =
        engine.admit_native_token_history(engine.processor_allocation_scope()?, &[1, 2], &[3])?;
    assert_eq!(history.as_slice(), [1, 2, 3]);
    assert_eq!(memory.used(Tier::Host) - before, 12);
    assert_eq!(manager.process_used(Tier::Host) - physical, 12);
    let alias = history.clone();
    assert_eq!(memory.used(Tier::Host) - before, 12);
    drop(history);
    assert_eq!(pool.trim_idle(u64::MAX)?, 0);
    assert_eq!(alias.as_slice(), [1, 2, 3]);
    assert_eq!(memory.used(Tier::Host) - before, 12);
    drop(alias);
    assert_eq!(memory.used(Tier::Host), before + 12);
    assert_eq!(manager.process_used(Tier::Host), physical + 12);
    assert_eq!(pool.retained_bytes(), 12);
    assert_eq!(pool.trim_idle(u64::MAX)?, 12);
    assert_eq!(memory.used(Tier::Host), before);
    assert_eq!(manager.process_used(Tier::Host), physical);
    Ok(())
}
#[test]
fn native_token_history_foreign_allocator_uses_own_shared_process_capacity() -> anyhow::Result<()> {
    let (mut engine, _context) = managed_engine()?;
    let memory = engine.governor.memory().clone();
    let manager = engine.governor.process_memory_manager();
    let foreign = onnx_runtime_memory_governor::ProcessMemoryManager::new()?;
    assert!(!manager.is_same_instance(&foreign));
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::default().with_buffer_memory(
        CpuBufferMemory::governed(&foreign, Arc::new(memory.clone()))?,
    )?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(resources)?);
    let graph = engine
        .native_session
        .as_ref()
        .unwrap()
        .inference_session()
        .graph()
        .clone();
    let session = InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(onnx_runtime_loader::WeightStore::new()),
        Path::new("."),
        cpu,
        None,
    )?;
    let funding = session
        .host_tensor_allocator()?
        .host_payload_funding()
        .unwrap();
    assert!(!funding.matches(memory.authority_id(Tier::Host), &manager));
    assert!(funding.matches(memory.authority_id(Tier::Host), &foreign));
    engine.native_session = Some(
        crate::native_decode::NativeDecodeSession::from_session_with_io(
            session,
            &super::tests::tiny_dense_decoder_io(),
        )?,
    );
    let before = memory.used(Tier::Host);
    let local = manager.process_used(Tier::Host);
    let other = foreign.process_used(Tier::Host);
    manager.set_process_limit(Tier::Host, local + 11)?;
    let denied =
        engine.admit_native_token_history(engine.processor_allocation_scope()?, &[1, 2], &[3]);
    assert!(
        denied.is_err(),
        "the owning process quota must deny before allocation"
    );
    assert_eq!(memory.used(Tier::Host), before);
    assert_eq!(manager.process_used(Tier::Host), local);
    assert_eq!(foreign.process_used(Tier::Host), other);
    manager.set_process_limit(Tier::Host, local + 12)?;
    let history =
        engine.admit_native_token_history(engine.processor_allocation_scope()?, &[1, 2], &[3])?;
    assert_eq!(history.as_slice(), [1, 2, 3]);
    assert_eq!(memory.used(Tier::Host) - before, 12);
    assert_eq!(manager.process_used(Tier::Host), local + 12);
    assert_eq!(
        foreign.process_used(Tier::Host),
        other,
        "foreign manager must not receive an allocation mistaken for this Engine's managed domain"
    );
    let alias = history.clone();
    drop(history);
    assert_eq!(alias.as_slice(), [1, 2, 3]);
    assert_eq!(manager.process_used(Tier::Host), local + 12);
    assert_eq!(memory.used(Tier::Host) - before, 12);
    drop(alias);
    assert_eq!(memory.used(Tier::Host), before);
    assert_eq!(manager.process_used(Tier::Host), local);
    Ok(())
}

#[test]
fn actual_native_sampler_preflight_denial_after_forward_rolls_back_and_retry_keeps_seed_and_probability_sources()
-> anyhow::Result<()> {
    let (mut engine, context, pool) = managed_engine_with_memory()?;
    let session = engine.create_session()?;
    let memory = engine.governor.memory().clone();
    let blocker = Arc::new(Mutex::new(None::<OwnedHostArray<u8>>));
    let forwards = Arc::new(AtomicUsize::new(0));
    let mut configured = request(crate::LogprobSource::Processed);
    configured.options.mirostat = Some(crate::MirostatConfig {
        tau: 5.,
        eta: 0.1,
        version: crate::MirostatVersion::V2,
    });
    let numeric_bytes = numeric_admission_bytes(&engine, &configured.options, &pool)?;
    let control = crate::GenerationControl::new().with_checkpoint({
        let blocker = blocker.clone();
        let context = context.clone();
        let pool = pool.clone();
        let forwards = forwards.clone();
        move |boundary| {
            if boundary == crate::GenerationBoundary::AfterDecoderForward
                && forwards.fetch_add(1, Ordering::Relaxed) == 0
            {
                pool.trim_idle(u64::MAX)?;
                let available = memory.available(Tier::Host);
                anyhow::ensure!(
                    available > numeric_bytes + 4,
                    "fixture must reach sampler admission with useful Host headroom"
                );
                *blocker.lock().unwrap() =
                    Some(context.array::<u8>(usize::try_from(available - numeric_bytes - 4)?)?);
            }
            Ok(())
        }
    });
    let mut published = Vec::new();
    let mut callback = |token: crate::GenerateToken| {
        published.push(token);
        Ok(())
    };
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            configured.clone(),
            control,
            None,
            Some(&mut callback),
        )
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("prepare sampling stage 'mirostat_v2'"),
        "{error:#}"
    );
    assert!(
        format!("{error:#}").contains("processor payload"),
        "{error:#}"
    );
    assert!(forwards.load(Ordering::Relaxed) > 0);
    assert!(published.is_empty());
    assert_eq!(engine.session_token_count(session)?, 0);
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
    drop(blocker.lock().unwrap().take());
    let retried = engine.generate_in_session(session, configured.clone())?;
    let (mut cold, _) = managed_engine()?;
    let cold_session = cold.create_session()?;
    let expected = cold.generate_in_session(cold_session, configured.clone())?;
    assert_eq!(retried.token_ids, expected.token_ids);
    assert_eq!(retried.logprobs, expected.logprobs);
    assert_eq!(retried.token_ids.len(), 1);
    let normalizer = (1.0_f64 + 1.0_f64.exp()).ln();
    let expected_probability = if retried.token_ids[0] == 1 {
        (1.0 - normalizer) as f32
    } else {
        -normalizer as f32
    };
    assert!(
        (retried.logprobs.as_ref().unwrap().get(0).unwrap().logprob() - expected_probability).abs()
            < 1e-6
    );
    configured.options.logprob_source = crate::LogprobSource::Model;
    let (mut model, _) = managed_engine()?;
    let model_session = model.create_session()?;
    let raw = model.generate_in_session(model_session, configured)?;
    assert_eq!(raw.token_ids, retried.token_ids);
    assert!(
        (raw.logprobs.as_ref().unwrap().get(0).unwrap().logprob() + std::f32::consts::LN_2).abs()
            < 1e-6
    );
    Ok(())
}

#[test]
fn actual_native_result_and_callback_text_keep_their_process_owned_payloads_after_engine_drop()
-> anyhow::Result<()> {
    let (mut engine, context) = managed_engine()?;
    let manager = engine.governor.process_memory_manager();
    let session = engine.create_session()?;
    let mut callbacks = Vec::new();
    let mut configured = request(crate::LogprobSource::Model);
    configured.options.top_logprobs = None;
    configured.options.greedy = true;
    let result = engine.generate_in_session_with_control_callbacks(
        session,
        configured,
        crate::GenerationControl::new(),
        None,
        Some(&mut |token| {
            callbacks.push(token);
            Ok(())
        }),
    )?;
    assert_eq!(result.token_ids.len(), 1);
    assert_eq!(callbacks.len(), 1);
    assert_eq!(callbacks[0].token_id, result.token_ids[0]);
    let expected = engine
        .require_tokenizer()?
        .decode(result.token_ids.as_slice())?;
    assert_eq!(result.text, expected);
    assert_eq!(callbacks[0].text, result.text);
    let text = result.text.clone();
    let ids = result.token_ids.clone();
    drop(result);
    drop(engine);
    drop(context);
    assert_eq!(text, expected);
    assert_eq!(ids.len(), 1);
    assert!(
        manager.process_used(Tier::Host) > 0,
        "shared result and callback owners must keep real process capacity after Engine/session destruction"
    );
    drop(text);
    drop(ids);
    assert!(
        manager.process_used(Tier::Host) > 0,
        "callback strings independently retain their actual external admission"
    );
    drop(callbacks);
    assert_eq!(
        manager.process_used(Tier::Host),
        0,
        "last real payload owner releases process funding; no dummy standing array or orphan lease"
    );
    Ok(())
}

#[test]
fn actual_native_late_commit_denial_releases_prepared_result_and_callback_owners_and_same_engine_retries()
-> anyhow::Result<()> {
    let (mut engine, context, pool) = managed_engine_with_memory()?;
    let session = engine.create_session()?;
    let memory = engine.governor.memory().clone();
    let blocker = Arc::new(Mutex::new(None::<OwnedHostArray<u8>>));
    let reached = Arc::new(AtomicBool::new(false));
    let control = crate::GenerationControl::new().with_checkpoint({
        let blocker = blocker.clone();
        let reached = reached.clone();
        let context = context.clone();
        let pool = pool.clone();
        move |boundary| {
            if boundary == crate::GenerationBoundary::BeforeSemanticCommit
                && !reached.swap(true, Ordering::Relaxed)
            {
                pool.trim_idle(u64::MAX)?;
                let available = memory.available(Tier::Host);
                anyhow::ensure!(
                    available > 0,
                    "Native fixture must prepare real output with available Host capacity"
                );
                *blocker.lock().unwrap() = Some(context.array::<u8>(usize::try_from(available)?)?);
            }
            Ok(())
        }
    });
    let mut configured = request(crate::LogprobSource::Model);
    configured.options.top_logprobs = None;
    let mut callbacks = Vec::new();
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            configured.clone(),
            control,
            None,
            Some(&mut |token| {
                callbacks.push(token);
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(
        reached.load(Ordering::Relaxed),
        "quota refusal must happen after actual Native output preparation"
    );
    assert!(
        callbacks.is_empty(),
        "no staged owner may be published before durable semantic commit"
    );
    assert_eq!(engine.session_token_count(session)?, 0);
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
    assert!(format!("{error:#}").contains("admit"), "{error:#}");
    drop(blocker.lock().unwrap().take());
    let retried = engine.generate_in_session(session, configured.clone())?;
    let (mut cold, _) = managed_engine()?;
    let cold_session = cold.create_session()?;
    let expected = cold.generate_in_session(cold_session, configured)?;
    assert_eq!(retried.token_ids, expected.token_ids);
    assert_eq!(retried.text, expected.text);
    assert_eq!(retried.logprobs, expected.logprobs);
    Ok(())
}

#[test]
fn actual_native_probability_result_without_callback_retains_prepared_text_capability_after_engine_drop()
-> anyhow::Result<()> {
    let (mut engine, context) = managed_engine()?;
    let manager = engine.governor.process_memory_manager();
    let session = engine.create_session()?;
    let result = engine.generate_in_session(session, request(crate::LogprobSource::Model))?;
    let reporting = result
        .logprobs
        .as_ref()
        .context("real Native scorer must return requested probability capability")?;
    assert_eq!(reporting.len(), result.token_ids.len());
    assert_eq!(reporting.text_fragments().len(), result.token_ids.len());
    for (entry, id) in reporting.iter().zip(result.token_ids.iter()) {
        assert_eq!(entry.token_id(), *id);
    }
    let text = reporting
        .text_fragments()
        .iter()
        .map(|piece| piece.as_str())
        .collect::<String>();
    assert_eq!(text, result.text);
    let retained = reporting.clone();
    let selected = retained.first().unwrap().token_id();
    drop(result);
    drop(engine);
    drop(context);
    assert_eq!(retained.first().unwrap().token_id(), selected);
    assert_eq!(
        retained
            .text_fragments()
            .iter()
            .map(|piece| piece.as_str())
            .collect::<String>(),
        text
    );
    assert!(
        manager.process_used(Tier::Host) > 0,
        "without any external callback, the actual prepared result batch must still retain process capacity"
    );
    drop(retained);
    assert_eq!(manager.process_used(Tier::Host), 0);
    Ok(())
}

#[test]
fn actual_native_numeric_probability_owner_survives_without_text_and_refunds_last_clone()
-> anyhow::Result<()> {
    let (mut engine, context, pool) = managed_engine_with_memory()?;
    let manager = engine.governor.process_memory_manager();
    let scope = engine.processor_allocation_scope()?;
    let session = engine.create_session()?;
    let result = engine.generate_in_session(session, request(crate::LogprobSource::Model))?;
    let mut retained = result
        .logprobs
        .as_ref()
        .context("actual Native probability result")?
        .first()
        .context("actual selected score")?
        .clone();
    // Isolate the numeric owner. Retaining text alone was already covered and
    // cannot prove that the former numeric Vec belonged to this authority.
    retained.prepared_top = None;
    let selected = retained.token_id();
    let score = retained.logprob();
    let alternatives = retained.top().iter().collect::<Vec<_>>();
    let minimum_numeric_bytes = u64::try_from(
        (alternatives.len() + 1) * (std::mem::size_of::<TokenId>() + std::mem::size_of::<f32>()),
    )?;
    drop(result);
    drop(engine);
    drop(context);
    // Close only normal completed idle from the successful generation. The
    // retained numeric aliases remain live, charged and readable.
    let idle = pool.retained_bytes();
    assert_eq!(pool.trim_idle(u64::MAX)?, idle);
    let held = manager.process_used(Tier::Host);
    assert!(
        held >= minimum_numeric_bytes && minimum_numeric_bytes > 0,
        "numeric values must retain real canonical Host capacity without any text capability"
    );
    let last = retained.clone();
    assert_eq!(
        manager.process_used(Tier::Host),
        held,
        "cloning a score shares numeric storage"
    );
    manager.set_process_limit(Tier::Host, held)?;
    assert!(
        scope
            .reserve_external(1, crate::ProcessorAllocationRole::Scratch)
            .is_err(),
        "a full canonical quota must still observe the retained numeric allocation"
    );
    drop(retained);
    assert_eq!(
        manager.process_used(Tier::Host),
        held,
        "an earlier clone cannot refund the final owner's bytes"
    );
    assert_eq!(last.token_id(), selected);
    assert_eq!(last.logprob(), score);
    assert_eq!(last.top().iter().collect::<Vec<_>>(), alternatives);
    drop(last);
    assert_eq!(manager.process_used(Tier::Host), held);
    assert_eq!(pool.retained_bytes(), held);
    assert_eq!(pool.trim_idle(u64::MAX)?, held);
    let retry = scope.reserve_external(1, crate::ProcessorAllocationRole::Scratch)?;
    drop(retry);
    drop(scope);
    assert_eq!(manager.process_used(Tier::Host), 0);
    Ok(())
}
