use std::collections::HashMap;
use std::thread;
use std::time::{Duration, Instant};

use onnx_genai_engine::{
    ContinuousBatchAdmission, ContinuousBatchEvent, ContinuousBatchHandle, GenerateResult,
    GenerateToken, PipelineGenerateRequest, SchedulerAdmissionError,
};

use super::types::*;
use super::worker_loop::*;
use super::*;
use crate::metrics::GenerationMetrics;

#[cfg(test)]
mod image_metrics_tests {
    use std::path::PathBuf;

    use super::*;
    use crate::state::AppState;

    #[tokio::test]
    async fn failed_image_execution_restores_pending_metric() {
        let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/comfyui_workflows/txt2img_sd15");
        let state = AppState::load(&model_dir, Some("image-metrics-error".to_string())).unwrap();
        let handle = state
            .registry
            .resolve("image-metrics-error")
            .unwrap()
            .unwrap();
        let baseline = crate::metrics::snapshot().pending_requests;

        // Omitting the required application-owned negative-prompt input makes
        // the workflow fail after the image command starts.
        let result = handle
            .engine
            .generate_image(ImageExecutionRequest {
                request: GenerateRequest {
                    prompt: onnx_genai_engine::GeneratePrompt::TokenIds(vec![2, 3]),
                    options: GenerateOptions {
                        max_new_tokens: 1,
                        seed: Some(1),
                        ..GenerateOptions::default()
                    },
                },
                inputs: Vec::new(),
            })
            .await
            .expect("image command submitted");

        assert!(
            result.is_err(),
            "malformed image workflow request must fail"
        );
        assert_eq!(crate::metrics::snapshot().pending_requests, baseline);
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    struct IsSend<T: ?Sized>(std::marker::PhantomData<T>);
    trait SendFallback {
        const VALUE: bool = false;
    }
    impl<T: ?Sized> SendFallback for IsSend<T> {}
    #[allow(dead_code)]
    impl<T: ?Sized + Send> IsSend<T> {
        const VALUE: bool = true;
    }

    struct EngineDropThread(std::sync::mpsc::SyncSender<thread::ThreadId>);

    impl Drop for EngineDropThread {
        fn drop(&mut self) {
            let _ = self.0.send(thread::current().id());
        }
    }

    async fn block_worker(driver: &EngineDriver) -> std::sync::mpsc::SyncSender<()> {
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        driver
            .workers
            .primary_sender()
            .unwrap()
            .send(DriverCommand::Block {
                entered: entered_tx,
                release: release_rx,
            })
            .await
            .unwrap();
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker entered blocking command");
        release_tx
    }

    async fn wait_for_prior_commands(driver: &EngineDriver) {
        let release = block_worker(driver).await;
        release.send(()).unwrap();
    }

    #[test]
    fn engine_worker_state_is_structurally_not_send() {
        const {
            assert!(
                !IsSend::<EngineWorkerState<()>>::VALUE,
                "engine worker state must not cross threads"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn two_ort_workers_run_distinct_sessions_concurrently_with_colliding_local_ids() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let model_directory =
            onnx_genai_model_io::ModelDirectory::load(&model_dir).expect("resolve tiny fixture");
        let config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
            ..onnx_genai_engine::EngineConfig::default()
        };
        let build_config = config.clone();
        let (driver, ()) = EngineDriver::start_workers(
            move || {
                let engine = Engine::from_dir(&model_dir, build_config.clone())?;
                let factory = Arc::new(
                    engine
                        .ort_worker_factory(model_directory, build_config)
                        .expect("CPU ORT session supports concurrent Run"),
                );
                Ok((engine, (), Arc::new(OwnerEngineWorkerFactory::Ort(factory))))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            Arc::new(Default::default()),
        )
        .expect("start two ORT workers");

        let first = driver.create_session().await.expect("first session");
        let second = driver.create_session().await.expect("second session");
        assert_eq!(first.worker, WorkerId::new(0));
        assert_eq!(second.worker, WorkerId::new(1));
        assert_eq!(
            first.engine_session_id, second.engine_session_id,
            "worker-local session ids may collide; placement keeps them distinct"
        );

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut request =
            GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![1]));
        request.options.max_new_tokens = 2;
        request.options.stop_on_eos = false;
        let (first_tx, first_rx) = std::sync::mpsc::sync_channel(1);
        let (second_tx, second_rx) = std::sync::mpsc::sync_channel(1);
        driver
            .workers
            .sender_for(first.worker)
            .unwrap()
            .send(DriverCommand::BarrierGenerate {
                session_id: first.engine_session_id,
                barrier: Arc::clone(&barrier),
                request: Box::new(request.clone()),
                response: first_tx,
            })
            .await
            .unwrap();
        driver
            .workers
            .sender_for(second.worker)
            .unwrap()
            .send(DriverCommand::BarrierGenerate {
                session_id: second.engine_session_id,
                barrier,
                request: Box::new(request),
                response: second_tx,
            })
            .await
            .unwrap();

        let deadline = Duration::from_secs(10);
        assert!(
            first_rx
                .recv_timeout(deadline)
                .expect("worker 0 crossed the barrier")
                .is_ok()
        );
        assert!(
            second_rx
                .recv_timeout(deadline)
                .expect("worker 1 crossed the barrier")
                .is_ok()
        );
        driver.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn w2_resource_snapshot_tracks_worker1_host_release_without_worker0_command() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let model_directory =
            onnx_genai_model_io::ModelDirectory::load(&model_dir).expect("resolve tiny fixture");
        let config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
            ..onnx_genai_engine::EngineConfig::default()
        };
        let build_config = config.clone();
        let (driver, ()) = EngineDriver::start_workers(
            move || {
                let engine = Engine::from_dir(&model_dir, build_config.clone())?;
                let factory = Arc::new(
                    engine
                        .ort_worker_factory(model_directory, build_config)
                        .expect("CPU ORT session supports concurrent Run"),
                );
                Ok((engine, (), Arc::new(OwnerEngineWorkerFactory::Ort(factory))))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            Arc::new(Default::default()),
        )
        .expect("start two ORT workers");

        let mut worker0_at_ready = driver
            .resource_snapshot
            .lock()
            .unwrap()
            .clone()
            .expect("worker 0 readiness snapshot");
        let backing = driver.parallel_policy.backing.as_ref().unwrap().clone();
        worker0_at_ready.host_ram.used = worker0_at_ready
            .host_ram
            .used
            .checked_sub(backing.startup_readiness_payload_bytes)
            .unwrap();
        let both_workers = driver.resource_snapshot().await.unwrap();
        assert!(
            both_workers.host_ram.used > worker0_at_ready.host_ram.used,
            "worker 1 KV allocation must appear without a worker 0 refresh: worker0={}, live={}",
            worker0_at_ready.host_ram.used,
            both_workers.host_ram.used,
        );

        driver
            .workers
            .sender_for(WorkerId::new(1))
            .unwrap()
            .send(DriverCommand::Panic)
            .await
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while driver.worker_statuses()[1].worker.health != crate::worker::WorkerHealth::Failed {
            assert!(Instant::now() < deadline, "worker 1 did not report failure");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        let after_worker1_failure = driver.resource_snapshot().await.unwrap();
        assert_eq!(
            after_worker1_failure.host_ram.used, worker0_at_ready.host_ram.used,
            "worker 1 KV release must disappear without executing a worker 0 command",
        );

        driver.shutdown();
        let after_teardown = driver.resource_snapshot().await.unwrap();
        assert_eq!(
            after_teardown.host_ram.used, backing.retained_payload_bytes,
            "only the actual live driver metadata may remain funded after Engines stop"
        );
        assert_eq!(after_teardown.vram.used, 0);
        let accounting = driver.memory_accounting.clone().unwrap();
        drop(driver);
        assert_eq!(
            accounting.host_snapshot().used,
            0,
            "final driver metadata destruction must refund its real backing"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn one_worker_failure_loses_only_its_sessions() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let model_directory =
            onnx_genai_model_io::ModelDirectory::load(&model_dir).expect("resolve tiny fixture");
        let config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
            ..onnx_genai_engine::EngineConfig::default()
        };
        let build_config = config.clone();
        let (driver, ()) = EngineDriver::start_workers(
            move || {
                let engine = Engine::from_dir(&model_dir, build_config.clone())?;
                let factory = Arc::new(
                    engine
                        .ort_worker_factory(model_directory, build_config)
                        .expect("CPU ORT session supports concurrent Run"),
                );
                Ok((engine, (), Arc::new(OwnerEngineWorkerFactory::Ort(factory))))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            Arc::new(Default::default()),
        )
        .expect("start two ORT workers");
        let lost = driver.create_session().await.expect("worker 0 session");
        let survivor = driver.create_session().await.expect("worker 1 session");

        driver
            .workers
            .sender_for(lost.worker)
            .unwrap()
            .send(DriverCommand::Panic)
            .await
            .unwrap();
        let timeout = Instant::now() + Duration::from_secs(5);
        loop {
            if driver.worker_statuses()[0].worker.health == crate::worker::WorkerHealth::Failed {
                break;
            }
            assert!(Instant::now() < timeout, "worker 0 did not report failure");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(
            driver.worker_statuses()[0].worker.live_sessions,
            0,
            "failed-worker placements are invalidated"
        );
        let leases = crate::lease::SessionLeases::with_shards(1);
        let lease = leases
            .acquire(driver.binding(lost), "lost-session")
            .expect("the failed worker cannot strand the routing lease");
        assert!(matches!(
            driver
                .generate_on(
                    Some(lease),
                    warmup_request(),
                    ToolCallPolicy::Disabled,
                    None,
                    GenerationDelivery::Buffered,
                    None,
                )
                .await,
            Err(GenerateSubmitError::Failed(DriverFailure {
                kind: DriverFailureKind::WorkerUnavailable,
                ..
            }))
        ));

        let lost_error = driver
            .session_token_count(lost)
            .await
            .expect_err("the failed worker's session is lost");
        assert!(
            lost_error
                .to_string()
                .contains("sessions placed on this worker"),
            "{lost_error:#}"
        );
        assert!(
            driver.session_token_count(survivor).await.is_ok(),
            "worker 1 remains available"
        );
        let replacement = driver
            .create_session()
            .await
            .expect("healthy worker accepts");
        assert_eq!(replacement.worker, WorkerId::new(1));
        driver.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelled_session_and_embedding_calls_finish_worker_owned_cleanup() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let (driver, ()) = EngineDriver::start(
            move || {
                Ok((
                    Engine::from_dir(&model_dir, onnx_genai_engine::EngineConfig::default())?,
                    (),
                ))
            },
            1,
            8,
            Arc::new(Default::default()),
        )
        .expect("load tiny fixture");

        // Cancellation after enqueue drops the acknowledgement and response.
        // The worker creates, closes, and releases the pending reservation.
        let create_release = block_worker(&driver).await;
        let pending_create = driver.enqueue_session_creation_on(None).await.unwrap();
        drop(pending_create);
        create_release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);

        // Even after the response was delivered, ownership is not transferred
        // until the submitting future sends its non-awaiting acknowledgement.
        let mut delivered_create = driver.enqueue_session_creation_on(None).await.unwrap();
        (&mut delivered_create.response).await.unwrap().unwrap();
        drop(delivered_create);
        wait_for_prior_commands(&driver).await;
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);

        // A close command owns both the exclusive lease and its accounting.
        // Dropping the response receiver cannot admit another turn early or
        // leave the live-session count behind.
        let session = driver.create_session().await.unwrap();
        let leases = crate::lease::SessionLeases::with_shards(1);
        let binding = driver.binding(session);
        let lease = leases.acquire(binding.clone(), "cancel-close").unwrap();
        let close_release = block_worker(&driver).await;
        let close_response = driver.enqueue_session_close(lease).await.unwrap();
        drop(close_response);
        assert!(leases.is_held(&binding));
        close_release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert!(!leases.is_held(&binding));
        assert_eq!(driver.worker_statuses()[0].worker.live_sessions, 0);

        // Embedding admission and turn accounting travel with the queued work.
        // They stay charged after the caller disconnects and release only once
        // the worker has actually attempted the embedding.
        let embed_release = block_worker(&driver).await;
        let embed_response = driver
            .enqueue_embedding(vec![1], EmbeddingOptions::default())
            .await
            .unwrap();
        drop(embed_response);
        assert_eq!(driver.generation_capacity.available_permits(), 7);
        assert_eq!(driver.worker_statuses()[0].worker.active_turns, 1);
        embed_release.send(()).unwrap();
        wait_for_prior_commands(&driver).await;
        assert_eq!(driver.generation_capacity.available_permits(), 8);
        assert_eq!(driver.worker_statuses()[0].worker.active_turns, 0);

        driver.shutdown();
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn portable_native_workflow_missing_ack_is_uncertain() {
        let (response, imported) = oneshot::channel::<anyhow::Result<()>>();
        drop(response);
        assert!(matches!(
            migration_ack(imported.await),
            Err(WorkflowMigrationError::Uncertain(_))
        ));
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn portable_native_workflow_migrates_between_two_real_serving_workers()
    -> anyhow::Result<()> {
        verify_portable_workflow_migration(false).await
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn portable_native_workflow_retirement_failure_keeps_destination() -> anyhow::Result<()> {
        verify_portable_workflow_migration(true).await
    }

    #[cfg(feature = "native-backend")]
    async fn verify_portable_workflow_migration(fail_retirement: bool) -> anyhow::Result<()> {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/decoder");
        let config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            native_state_files: onnx_genai_engine::NativeStateFilePolicy::Required,
            ..Default::default()
        };
        let provider = Arc::new(crate::state::ServerMemoryAuthorities::new(
            config.limits.vram_limit,
        ));
        let (driver, ()) = EngineDriver::start_workers(
            move || {
                let engine = Engine::from_dir_with_memory_authority_provider(
                    &path,
                    config.clone(),
                    provider.clone(),
                )?;
                let factory = engine.native_cpu_worker_factory(path, config, provider)?;
                Ok((
                    engine,
                    (),
                    Arc::new(OwnerEngineWorkerFactory::NativeCpu(Box::new(factory))),
                ))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            Arc::new(Default::default()),
        )?;
        let first = driver.create_session_on(Some(WorkerId::PRIMARY)).await?;
        let second = driver.create_session_on(Some(WorkerId::new(1))).await?;
        assert_ne!(first.worker, second.worker);
        assert_eq!(driver.session_token_count(first).await?, 0);
        assert_eq!(driver.session_token_count(second).await?, 0);
        let registry = crate::session::SessionRegistry::new(2);
        let binding = driver.binding(first);
        registry.insert("moving".into(), binding.clone())?;
        registry.insert("control".into(), driver.binding(second))?;
        async fn turn(
            driver: &EngineDriver,
            registry: &crate::session::SessionRegistry,
            id: &str,
            prompt: Vec<u32>,
        ) -> anyhow::Result<Vec<u32>> {
            let lease = registry.acquire(registry.get(id)?.context("missing test session")?, id)?;
            let mut request =
                GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(prompt));
            request.options.max_new_tokens = 2;
            request.options.stop_on_eos = false;
            let mut generation = driver
                .generate_on(
                    Some(lease),
                    request,
                    ToolCallPolicy::Disabled,
                    None,
                    GenerationDelivery::Buffered,
                    None,
                )
                .await
                .map_err(|error| anyhow::anyhow!("submit workflow turn: {error:?}"))?;
            generation.admission.await??;
            while let Some(event) = generation.events.recv().await {
                match event {
                    DriverEvent::Finished(result) => {
                        return Ok(result.token_ids.into_iter().collect());
                    }
                    DriverEvent::Error(error) => return Err(error.into()),
                    _ => {}
                }
            }
            anyhow::bail!("worker did not report completion")
        }
        let mut prompt = vec![1];
        let prefix = turn(&driver, &registry, "moving", prompt.clone()).await?;
        assert_eq!(
            prefix,
            turn(&driver, &registry, "control", prompt.clone()).await?
        );
        prompt.extend(prefix);
        prompt.push(1);
        assert!(matches!(
            driver
                .migrate_workflow_session(
                    registry.clone(),
                    "moving".into(),
                    second.worker,
                    onnx_genai_engine::WorkflowStateFileLimits {
                        max_bytes: 1,
                        ..Default::default()
                    },
                )
                .await,
            Err(WorkflowMigrationError::Refused(_))
        ));
        assert_eq!(registry.inspect_placement("moving")?, Some(binding.clone()));
        let count = driver.session_token_count(first).await?;
        assert!(count > 0);
        let (response, imported) = oneshot::channel();
        driver
            .workers
            .sender_for(second.worker)?
            .send(DriverCommand::ImportWorkflowSession {
                source: registry.acquire(binding.clone(), "moving")?,
                registry: registry.clone(),
                client_id: "moving".into(),
                reservation: driver.workers.reserve_session_on(second.worker)?,
                model_instance: driver.workers.model_instance(),
                file: tempfile::tempfile()?,
                limits: Default::default(),
                response,
            })
            .await
            .map_err(|_| anyhow::anyhow!("destination worker stopped before refusal test"))?;
        assert!(matches!(
            migration_ack(imported.await),
            Err(WorkflowMigrationError::Refused(_))
        ));
        assert_eq!(registry.inspect_placement("moving")?, Some(binding.clone()));
        assert_eq!(driver.session_token_count(first).await?, count);
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 1);
        let moved = if fail_retirement {
            let error = driver
                .migrate_workflow_session_with_retirement(
                    registry.clone(),
                    "moving".into(),
                    second.worker,
                    Default::default(),
                    move |_, lease| async move {
                        assert_eq!(lease.placement(), first);
                        anyhow::bail!("injected source retirement failure")
                    },
                )
                .await
                .expect_err("source retirement was refused");
            assert!(error.to_string().contains("do not retry migration"));
            let WorkflowMigrationError::RetirementFailed {
                destination,
                source_placement,
                error,
            } = error
            else {
                anyhow::bail!("expected a committed destination, got {error:#}");
            };
            assert_eq!(source_placement, first);
            assert_eq!(destination.worker, second.worker);
            assert_eq!(error.to_string(), "injected source retirement failure");
            assert_eq!(driver.session_token_count(first).await?, count);
            destination
        } else {
            driver
                .migrate_workflow_session(
                    registry.clone(),
                    "moving".into(),
                    second.worker,
                    Default::default(),
                )
                .await?
        };
        assert_eq!(
            registry.inspect_placement("moving")?,
            Some(driver.binding(moved))
        );
        assert!(matches!(
            registry.acquire(binding, "moving"),
            Err(onnx_genai_engine::PackageExecutionError::SessionPlacementChanged { .. })
        ));
        assert_eq!(driver.session_token_count(moved).await?, count);
        assert_eq!(
            turn(&driver, &registry, "moving", prompt.clone()).await?,
            turn(&driver, &registry, "control", prompt).await?
        );
        assert_eq!(
            driver.worker_statuses()[0].worker.live_sessions,
            usize::from(fail_retirement)
        );
        assert_eq!(driver.worker_statuses()[1].worker.live_sessions, 2);
        driver.shutdown();
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn i32_max_owners_are_refused_by_real_host_backing_before_additional_workers() {
        use onnx_genai_engine::MemoryAuthorityProvider;
        use onnx_runtime_memory_api::Tier;
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-scalar-gqa");
        let mut config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
            native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
            ..Default::default()
        };
        config.limits.host_ram_limit = ResourceLimit::Bytes(32 * 1024 * 1024);
        let provider = Arc::new(crate::state::ServerMemoryAuthorities::new(
            config.limits.vram_limit,
        ));
        let manager = provider.process_memory_manager();
        let additions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = additions.clone();
        let error = match EngineDriver::start_inner(
            move || {
                let engine = Engine::from_dir_with_memory_authority_provider(
                    &path,
                    config.clone(),
                    provider.clone(),
                )?;
                let factory = engine.native_cpu_worker_factory(path, config, provider)?;
                Ok((
                    engine,
                    (),
                    Some(Arc::new(OwnerEngineWorkerFactory::NativeCpu(Box::new(
                        factory,
                    )))),
                ))
            },
            crate::ParallelWorkerCount::new(i32::MAX as usize).unwrap(),
            1,
            1,
            (),
            Arc::new(move |_| {
                observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            }),
            Arc::new(Default::default()),
        ) {
            Ok(_) => {
                panic!("giant owner layout must not allocate outside the canonical Host budget")
            }
            Err(error) => format!("{error:#}"),
        };
        assert!(
            error.contains("worker handle table") && error.contains("--parallel"),
            "{error}"
        );
        assert_eq!(additions.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert_eq!(
            manager.process_used(Tier::Host),
            0,
            "failed pre-allocation cohort must refund every reservation and primary Engine"
        );
    }

    #[test]
    fn queued_command_product_and_tokio_capacity_refuse_before_engine_construction() {
        for depth in [0, usize::MAX, Semaphore::MAX_PERMITS] {
            let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let observed = called.clone();
            let result = EngineDriver::start_inner(
                move || -> anyhow::Result<(Engine, (), Option<Arc<OwnerEngineWorkerFactory>>)> {
                    observed.store(true, std::sync::atomic::Ordering::SeqCst);
                    anyhow::bail!("engine construction must not run for invalid queue layout")
                },
                crate::ParallelWorkerCount::new(i32::MAX as usize).unwrap(),
                1,
                depth,
                (),
                Arc::new(|_| Ok(())),
                Arc::new(Default::default()),
            );
            assert!(result.is_err());
            assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
        }
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_partial_startup_joins_owner_and_releases_canonical_memory() {
        use onnx_genai_engine::MemoryAuthorityProvider;
        use onnx_runtime_memory_api::Tier;
        let package = crate::tests::external_weight_mtp_worker_fixture();
        let path = package.path().to_path_buf();
        let config = crate::tests::explicit_native_mtp_worker_config(&path);
        let provider = Arc::new(crate::state::ServerMemoryAuthorities::new(
            config.limits.vram_limit,
        ));
        let manager = provider.process_memory_manager();
        let observed = manager.clone();
        let caller = thread::current().id();
        let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);
        let error = match EngineDriver::start_inner(
            move || {
                let engine = Engine::from_dir_with_memory_authority_provider(
                    &path,
                    config.clone(),
                    provider.clone(),
                )?;
                let factory = engine.native_cpu_worker_factory(path, config, provider)?;
                Ok((
                    engine,
                    (),
                    Some(Arc::new(OwnerEngineWorkerFactory::NativeCpu(Box::new(
                        factory,
                    )))),
                ))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            EngineDropThread(dropped_tx),
            Arc::new(move |_| {
                anyhow::ensure!(
                    observed.process_used(Tier::Host) > 0,
                    "the first Native owner must really allocate before the injected failure"
                );
                anyhow::bail!("injected additional Native owner failure")
            }),
            Arc::new(Default::default()),
        ) {
            Ok(_) => panic!("additional owner failure must roll back startup"),
            Err(error) => error,
        };
        assert!(
            format!("{error:#}").contains("startup was rolled back after 1 of 2"),
            "{error:#}"
        );
        assert_ne!(
            dropped_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("the ready owner must be joined"),
            caller
        );
        assert_eq!(
            manager.process_used(Tier::Host),
            0,
            "rollback must release Native allocations on their actual owner"
        );
    }

    #[test]
    fn partial_worker_startup_rolls_back_and_joins_ready_workers() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let model_directory =
            onnx_genai_model_io::ModelDirectory::load(&model_dir).expect("resolve tiny fixture");
        let config = onnx_genai_engine::EngineConfig {
            decode_backend: onnx_genai_engine::EngineDecodeBackend::Ort,
            ..onnx_genai_engine::EngineConfig::default()
        };
        let build_config = config.clone();
        let caller = thread::current().id();
        let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);

        let error = match EngineDriver::start_inner(
            move || {
                let engine = Engine::from_dir(&model_dir, build_config.clone())?;
                let factory = Arc::new(
                    engine
                        .ort_worker_factory(model_directory, build_config)
                        .expect("CPU ORT session supports concurrent Run"),
                );
                Ok((
                    engine,
                    (),
                    Some(Arc::new(OwnerEngineWorkerFactory::Ort(factory))),
                ))
            },
            crate::ParallelWorkerCount::new(2).unwrap(),
            1,
            8,
            EngineDropThread(dropped_tx),
            Arc::new(|worker| {
                anyhow::ensure!(
                    worker != WorkerId::new(1),
                    "injected worker startup failure"
                );
                Ok(())
            }),
            Arc::new(Default::default()),
        ) {
            Ok(_) => panic!("the injected second-worker failure must abort pool startup"),
            Err(error) => error,
        };

        assert!(
            format!("{error:#}").contains("startup was rolled back after 1 of 2"),
            "{error:#}"
        );
        assert_ne!(
            dropped_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("ready worker was shut down and joined"),
            caller,
            "the first engine must be destroyed on its owner thread"
        );
    }

    fn pending_route() -> (
        DriverRoute,
        oneshot::Receiver<Result<(), DriverFailure>>,
        DriverEventReceiver,
    ) {
        let (admission, admission_rx) = oneshot::channel();
        let (events, events_rx) = driver_event_channel(1);
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        (
            DriverRoute {
                admission: Some(admission),
                events,
                _permit: WorkerPermit::untracked(permit),
                _lease: None,
                metrics: GenerationMetrics::start(),
            },
            admission_rx,
            events_rx,
        )
    }

    #[test]
    fn typed_context_refusals_are_client_errors_without_reclassifying_backend_or_memory() {
        for error in [
            onnx_genai_engine::ContextLimitError::ExceededPrompt {
                maximum: 16,
                prompt_tokens: 16,
            },
            onnx_genai_engine::ContextLimitError::UnsupportedPolicy {
                reason: "graph-owned loop".into(),
            },
            onnx_genai_engine::ContextLimitError::AmbiguousHistory { carried_tokens: 15 },
        ] {
            let wrapped =
                anyhow::Error::new(error).context("prepare actual interpreted generation");
            assert_eq!(
                DriverFailure::from_engine_error(&wrapped).kind,
                DriverFailureKind::InvalidRequest
            );
        }
        let backend = anyhow::anyhow!("Native Gather input index100 exceeds actual data extent1")
            .context("execute Native component");
        assert_eq!(
            DriverFailure::from_engine_error(&backend).kind,
            DriverFailureKind::Internal
        );
        let memory = anyhow::Error::new(onnx_runtime_memory_api::MemoryError::TierExhausted {
            tier: "host",
            requested: 4096,
            used: 8192,
            limit: 8192,
            available: 0,
            role: onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
        })
        .context("prepare context-capped Native workspace");
        assert_eq!(
            DriverFailure::from_engine_error(&memory).kind,
            DriverFailureKind::MemoryOverload
        );
    }

    #[test]
    fn malformed_image_is_client_error_but_backend_preprocessing_is_internal() {
        let processor =
            onnx_genai_preprocess::image::ImagePreprocessor::from_input(&[1, 3, 2, 2]).unwrap();
        let error = processor
            .preprocess_encoded([b"not an image".as_slice()])
            .unwrap_err();
        let grouped = anyhow::Error::new(
            onnx_genai_preprocess::batching::EncoderBatchingError::InvalidMedia { source: error },
        )
        .context("execute image adapter");
        assert_eq!(
            DriverFailure::from_engine_error(&grouped).kind,
            DriverFailureKind::InvalidRequest
        );
        let internal = anyhow::Error::new(
            onnx_genai_preprocess::batching::EncoderBatchingError::Preprocessing {
                detail: "backend output contract mismatch".into(),
            },
        );
        assert_eq!(
            DriverFailure::from_engine_error(&internal).kind,
            DriverFailureKind::Internal
        );
    }

    #[tokio::test]
    async fn continuous_admission_waits_for_row_assignment_not_queue_insertion() {
        let (route, mut admission_rx, mut events_rx) = pending_route();
        let mut routes = HashMap::from([(7, route)]);

        assert!(matches!(
            admission_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert!(events_rx.try_recv().is_err(), "no token is required");

        route_continuous_admissions(
            vec![ContinuousBatchAdmission::Assigned {
                handle: ContinuousBatchHandle { id: 7 },
            }],
            &mut routes,
        );

        assert!(admission_rx.await.unwrap().is_ok());
        assert!(events_rx.try_recv().is_err(), "headers precede first token");
    }

    #[tokio::test]
    async fn continuous_row_failure_rejects_before_headers_without_memory_misclassification() {
        let (route, admission_rx, mut events_rx) = pending_route();
        let mut routes = HashMap::from([(9, route)]);

        route_continuous_admissions(
            vec![ContinuousBatchAdmission::Rejected {
                handle: ContinuousBatchHandle { id: 9 },
                error: anyhow::anyhow!("row assignment failed"),
            }],
            &mut routes,
        );

        let failure = admission_rx.await.unwrap().unwrap_err();
        assert_eq!(failure.kind, DriverFailureKind::Internal);
        assert!(routes.is_empty());
        assert!(matches!(
            events_rx.recv().await,
            Some(DriverEvent::Error(DriverFailure {
                kind: DriverFailureKind::Internal,
                ..
            }))
        ));
    }

    #[test]
    fn governed_capacity_failures_are_memory_overload() {
        let memory_error: anyhow::Error = SchedulerAdmissionError::ByteBudget {
            request_id: 1,
            seq_id: 2,
            prompt_tokens: 10,
            max_tokens: 20,
            bytes_per_token: 1024,
            requested: 30_720,
            minimum_required: 11_264,
            used: 4096,
            limit: 8192,
            available: 4096,
            shortfall: 7168,
            running: 1,
            max_batch_size: 32,
        }
        .into();
        assert_eq!(
            DriverFailure::from_engine_error(&memory_error).kind,
            DriverFailureKind::MemoryOverload
        );
        let workspace_error: anyhow::Error = onnx_runtime_memory_api::MemoryError::TierExhausted {
            tier: "device",
            requested: 4096,
            used: 8192,
            limit: 8192,
            available: 0,
            role: onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
        }
        .into();
        assert_eq!(
            DriverFailure::from_engine_error(&workspace_error).kind,
            DriverFailureKind::MemoryOverload
        );
        let mapped_physical_error: anyhow::Error =
            onnx_runtime_memory_api::MemoryError::CapacityUnavailable {
                tier: "device",
                requested: 4096,
                available: 0,
                role: onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
                detail: "cuMemMap could not grow the physical handle pool".into(),
                // Shaped the way the allocator actually reports this: the
                // governor's refusal is carried whole, so classification must
                // not depend on the wording of `detail`.
                source: Some(Box::new(
                    onnx_runtime_memory_api::MemoryError::TierExhausted {
                        tier: "device",
                        requested: 4096,
                        used: 0,
                        limit: 0,
                        available: 0,
                        role: onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
                    },
                )),
            }
            .into();
        assert_eq!(
            DriverFailure::from_engine_error(&mapped_physical_error).kind,
            DriverFailureKind::MemoryOverload
        );
        let invalid_error: anyhow::Error = onnx_runtime_memory_api::MemoryError::InvalidRequest {
            tier: "device",
            requested: 1,
            reason: "invalid allocation range",
        }
        .into();
        assert_eq!(
            DriverFailure::from_engine_error(&invalid_error).kind,
            DriverFailureKind::Internal
        );

        let batch_error: anyhow::Error = SchedulerAdmissionError::BatchFull {
            running: 32,
            max_batch_size: 32,
        }
        .into();
        assert_eq!(
            DriverFailure::from_engine_error(&batch_error).kind,
            DriverFailureKind::Internal
        );
    }

    #[test]
    fn actual_process_capacity_refusal_preserves_typed_source_and_memory_overload()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryLimits, ProcessMemoryManager,
        };
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 0,
            ..ProcessMemoryLimits::UNLIMITED
        })?;
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64,
            0,
        )));
        let authority = manager.register_authority(
            DeviceKey::HOST,
            "HTTP process-capacity fixture",
            Arc::new(()),
            governor.clone(),
        )?;
        let holder = manager.register_holder(&authority, "response payload", None)?;
        let source = manager
            .reserve_external_capacity(&authority, &holder, Tier::Host, MemoryRole::KvCache, 4)
            .expect_err("zero process quota must refuse a real capacity transaction");
        let error =
            anyhow::Error::new(source).context("prepare response payload before publication");
        assert!(error.chain().any(|cause| cause.is::<MemoryError>()));
        let failure = DriverFailure::from_engine_error(&error);
        assert_eq!(failure.kind, DriverFailureKind::MemoryOverload);
        assert!(failure.message.contains("host"), "{}", failure.message);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(governor.used(Tier::Host), 0);
        assert!(manager.snapshot()?.external_capacities.is_empty());
        manager.set_process_limit(Tier::Host, 4)?;
        let retry = manager.reserve_external_capacity(
            &authority,
            &holder,
            Tier::Host,
            MemoryRole::KvCache,
            4,
        )?;
        assert_eq!(manager.process_used(Tier::Host), 4);
        drop(retry);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(governor.used(Tier::Host), 0);
        Ok(())
    }

    #[tokio::test]
    async fn resource_snapshot_uses_mirror_even_when_command_queue_is_full() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let engine = Engine::from_dir(&model_dir, onnx_genai_engine::EngineConfig::default())
            .expect("load tiny fixture");
        let snapshot = engine.resource_snapshot();
        let (commands, _rx) = mpsc::channel(1);
        let (reply, _reply_rx) = tokio::sync::oneshot::channel();
        commands
            .try_send(DriverCommand::ResourceSnapshot(reply))
            .expect("fill command queue");
        let driver = EngineDriver {
            adapters: None,
            native_slots: Arc::new(WorkerBacking::for_test(vec![])),
            parallel_policy: WorkerPolicyResolution::resolve(crate::ParallelWorkerCount::ONE, None)
                .unwrap(),
            reranking: None,
            decision: None,
            transcription: None,
            realtime: None,
            runtime_sampling: false,
            #[cfg(feature = "native-backend")]
            has_native_decode_session: false,
            speculation: crate::speculation::ResolvedSpeculation::None,
            workflow_facts: crate::driver::WorkflowFacts {
                components: 0,
                graph_components: 0,
                declares_generation_loop: false,
            },
            workers: WorkerPool::single(WorkerHandle::detached(WorkerId::PRIMARY, commands)),
            execution_metrics: Arc::new(Default::default()),
            model: ModelKey::new("stub"),
            stopping: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            generation_capacity: Arc::new(Semaphore::new(1)),
            generation_capacity_size: 1,
            kv_telemetry: Arc::new(KvTelemetry::default()),
            worker_kv_telemetry: Arc::new(WorkerBacking::for_test(vec![Arc::new(
                KvTelemetry::default(),
            )])),
            resource_snapshot: Arc::new(Mutex::new(Some(snapshot.clone()))),
            memory_strategy_plan: Arc::new(engine.memory_strategy_plan().clone()),
            memory_accounting: None,
            batching: Arc::new(BatchingReport::from_capability(
                &engine.batching_capability(),
                1,
            )),
        };

        assert_eq!(driver.resource_snapshot().await.unwrap(), snapshot);
    }

    /// A real declared audio tensor must reach the tensor-bound arm and resolve
    /// its admission sender with Ok before the server publishes headers. Passing
    /// None for that arm's callback leaves the sender to the failure/drop path;
    /// merely checking that the receiver resolves would miss the regression.
    #[tokio::test]
    async fn a_tensor_bound_request_is_told_it_was_admitted() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
        let mut engine = Engine::from_dir(
            &model_dir,
            onnx_genai_engine::EngineConfig {
                decode_backend: if cfg!(feature = "native-backend") {
                    onnx_genai_engine::EngineDecodeBackend::Native
                } else {
                    onnx_genai_engine::EngineDecodeBackend::Ort
                },
                #[cfg(feature = "native-backend")]
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
        .expect("load declared audio decoder fixture");
        let directory = onnx_genai_model_io::PipelineModelDirectory::load_if_declared(
            &model_dir,
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )
        .unwrap()
        .unwrap();
        let spec = onnx_genai_engine::multimodal::build(&directory)
            .unwrap()
            .audio
            .unwrap();
        let make_input = || {
            MultimodalInput::from_samples(
                &spec,
                &[0.0f32; 512],
                16_000,
                onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
            )
            .expect("preprocess the fixture's explicitly declared audio input")
        };
        let probe = make_input()
            .bind(PipelineGenerateRequest::new(GenerateRequest::new(
                onnx_genai_engine::GeneratePrompt::TokenIds(vec![1]),
            )))
            .unwrap();
        assert_eq!(probe.inputs.len(), 1);
        assert!(probe.inputs.contains_key("request.audio_features"));
        let input = make_input();

        let mut request =
            GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![1]));
        request.options.max_new_tokens = 1;
        request.options.stop_on_eos = false;

        let (admission, admission_rx) = oneshot::channel();
        let (events, mut events_rx) = driver_event_channel(64);
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();

        run_generation(
            &mut engine,
            &mut None,
            None,
            Some(input),
            PendingGeneration {
                delivery_mode: GenerationDelivery::Buffered,
                request,
                tool_call_policy: ToolCallPolicy::Disabled,
                lease: None,
                admission,
                events,
                permit: WorkerPermit::untracked(permit),
            },
        );

        let admitted = admission_rx
            .await
            .expect("the admission sender must be resolved, not dropped");
        if let Err(failure) = admitted {
            panic!(
                "a tensor-bound request that the scheduler admitted must be told so, \
                 got Err({failure:?}): this oneshot is what the server waits on before \
                 sending headers, and the bound arm's `Some(&mut admitted)` is its only \
                 resolver on success"
            );
        }
        let mut finished = 0;
        while let Some(event) = events_rx.recv().await {
            match event {
                DriverEvent::Finished(result) => {
                    assert_eq!(result.token_ids.len(), 1);
                    finished += 1;
                }
                DriverEvent::Error(failure) => {
                    panic!("declared audio generation failed: {failure:?}")
                }
                _ => {}
            }
        }
        assert_eq!(
            finished, 1,
            "admitted real audio generation must finish once"
        );
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_slot_state_and_capacity_are_committed_before_terminal_replies() {
        let model = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        let mut engine = Engine::from_dir(
            &model,
            onnx_genai_engine::EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
        .unwrap();
        let slot = crate::slots::NativeSlot::from_engine(&engine).unwrap();
        let capacity = Arc::new(Semaphore::new(1));
        let mut completion = Some(slot.begin());
        let (admission, _admission_rx) = oneshot::channel();
        let (events, mut receiver) = driver_event_channel(64);
        let mut request =
            GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![0]));
        request.options.max_new_tokens = 3;
        request.options.temperature = 0.0;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        run_generation(
            &mut engine,
            &mut completion,
            None,
            None,
            PendingGeneration {
                delivery_mode: GenerationDelivery::Buffered,
                request,
                tool_call_policy: ToolCallPolicy::Disabled,
                lease: None,
                admission,
                events,
                permit: WorkerPermit::untracked(Arc::clone(&capacity).try_acquire_owned().unwrap()),
            },
        );
        let mut finished = false;
        while let Ok(event) = receiver.try_recv() {
            match event {
                DriverEvent::Finished(_) => finished = true,
                DriverEvent::Error(error) => panic!("{}", error.message),
                _ => {}
            }
        }
        assert!(finished);
        // The guard remains alive and the fallback-loop epilogue has NOT run.
        let snapshot = slot.snapshot().unwrap();
        assert!(snapshot.n_past > 1);
        assert!(!snapshot.is_processing);
        assert_eq!(
            snapshot.n_past,
            engine.native_slot_state().unwrap().materialized_tokens
        );
        assert_eq!(capacity.available_permits(), 1);
        let before = snapshot.n_past;
        completion = Some(slot.begin());
        let (response, mut reply) = oneshot::channel();
        handle_driver_command(
            &mut engine,
            DriverCommand::Slot {
                operation: crate::slots::SlotOperation::Erase,
                response,
                _permit: Arc::clone(&capacity).try_acquire_owned().unwrap(),
            },
            &mut completion,
        );
        let result = reply.try_recv().unwrap().unwrap();
        assert_eq!(result["n_erased"], before);
        let snapshot = slot.snapshot().unwrap();
        assert_eq!(snapshot.n_past, 0);
        assert!(!snapshot.is_processing);
        assert_eq!(capacity.available_permits(), 1);
    }
    #[test]
    fn native_cold_and_prompt_lookup_abort_without_driver_token_or_finished_events() {
        fn pending(
            request: GenerateRequest,
        ) -> (
            PendingGeneration,
            oneshot::Receiver<Result<(), DriverFailure>>,
            DriverEventReceiver,
        ) {
            let (admission, admission_rx) = oneshot::channel();
            let (events, events_rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
            let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
            (
                PendingGeneration {
                    delivery_mode: GenerationDelivery::Buffered,
                    request,
                    tool_call_policy: ToolCallPolicy::Disabled,
                    lease: None,
                    admission,
                    events,
                    permit: WorkerPermit::untracked(permit),
                },
                admission_rx,
                events_rx,
            )
        }

        for (route, speculative) in [("cold native", false), ("native prompt lookup", true)] {
            let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-native-engine");
            let mut engine = Engine::from_dir(
                &model_dir,
                onnx_genai_engine::EngineConfig {
                    decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..onnx_genai_engine::EngineConfig::default()
                },
            )
            .expect("load native test fixture");
            let mut request =
                GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![0]));
            request.options.max_new_tokens = 3;
            request.options.temperature = 0.0;
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            if speculative {
                request.options.speculative_mode =
                    Some(onnx_genai_engine::SpeculativeMode::PromptLookup {
                        ngram: 1,
                        max_tokens: 2,
                    });
            }

            // The test hook fails only when the second selected token attempts
            // to enter the commit-only journal, so token one was already staged.
            engine.set_native_output_staging_limit_for_test(Some(1));
            let (pending_generation, mut admission_rx, mut events_rx) = pending(request.clone());
            run_generation(&mut engine, &mut None, None, None, pending_generation);
            assert!(
                admission_rx
                    .try_recv()
                    .expect("admitted native generation must resolve admission")
                    .is_ok(),
                "{route} must report scheduler admission before executing"
            );
            let mut saw_error = false;
            while let Ok(event) = events_rx.try_recv() {
                match event {
                    DriverEvent::Error(failure) => {
                        assert!(!saw_error, "{route} duplicated its terminal error");
                        saw_error = true;
                        assert!(
                            failure.message.contains(
                                "output staging exhausted its 1-token admission after buffering 1"
                            ),
                            "{route} must fail after staging token one: {}",
                            failure.message
                        );
                    }
                    DriverEvent::PromptProgress(_) => assert!(
                        !saw_error,
                        "{route} emitted progress after its terminal error"
                    ),
                    DriverEvent::Token(token) => panic!(
                        "{route} leaked DriverEvent::Token({}) from an aborted turn",
                        token.token_id
                    ),
                    DriverEvent::WorkflowPublications(_) => {
                        panic!("{route} leaked workflow publications from an aborted turn")
                    }
                    DriverEvent::Finished(_) => {
                        panic!("{route} leaked a success completion from an aborted turn")
                    }
                }
            }
            assert!(
                saw_error,
                "aborted generation must report its terminal error"
            );

            engine.set_native_output_staging_limit_for_test(None);
            let (pending_generation, mut admission_rx, mut events_rx) = pending(request);
            run_generation(&mut engine, &mut None, None, None, pending_generation);
            assert!(
                admission_rx
                    .try_recv()
                    .expect("retry admission must resolve")
                    .is_ok(),
                "{route} retry must be admitted"
            );
            let mut tokens = Vec::new();
            let mut finished = None;
            let mut progress = Vec::new();
            let mut samples = Vec::new();
            while let Ok(event) = events_rx.try_recv() {
                match event {
                    DriverEvent::Token(token) => {
                        assert_eq!(
                            progress.len(),
                            2,
                            "{route} must report prompt before committed tokens"
                        );
                        samples.push(token.timings.expect("committed token timing"));
                        tokens.push(token.token_id);
                    }
                    DriverEvent::PromptProgress(update) => {
                        assert!(tokens.is_empty());
                        progress.push(update);
                    }
                    DriverEvent::WorkflowPublications(_) => {}
                    DriverEvent::Finished(result) => finished = Some(result),
                    DriverEvent::Error(failure) => {
                        panic!("{route} deterministic retry failed: {}", failure.message)
                    }
                }
            }
            let finished = finished.expect("{route} retry must publish success completion");
            assert_eq!(
                tokens, finished.token_ids,
                "{route} retry token event order"
            );
            assert_eq!(tokens, vec![1, 1, 1], "{route} retry must be deterministic");
            assert_eq!(progress[0].processed, 0);
            assert_eq!(progress[1].processed, 1);
            assert_eq!(
                samples
                    .iter()
                    .map(|sample| sample.generated_tokens)
                    .collect::<Vec<_>>(),
                vec![1, 2, 3]
            );
            assert_eq!(finished.timings, samples.last().copied());
            let timing = finished.timings.unwrap();
            let wire = crate::timings::render(timing);
            if speculative {
                let stats = timing.speculative.expect("verified prompt-lookup counters");
                assert_eq!(stats, engine.last_speculative_stats());
                assert!(stats.proposed_tokens > 0);
                assert_eq!(wire["draft_n"], stats.proposed_tokens);
                assert_eq!(wire["draft_n_accepted"], stats.accepted_tokens);
                assert!(
                    samples
                        .iter()
                        .filter_map(|sample| sample.speculative)
                        .all(|sample| sample.proposed_tokens <= stats.proposed_tokens)
                );
            } else {
                assert!(timing.speculative.is_none());
                assert!(wire.get("draft_n").is_none());
                assert!(wire.get("draft_n_accepted").is_none());
            }
            assert_eq!(
                finished.timings.unwrap().prompt_elapsed,
                progress[1].elapsed
            );
        }
    }

    /// Shutting a driver down destroys the engine on the thread that owns it,
    /// before the call returns — and says so the same way twice.
    #[tokio::test]
    async fn shutdown_joins_the_engine_worker_and_is_idempotent() {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm");
        let caller_thread = thread::current().id();
        let (constructed_tx, constructed_rx) = std::sync::mpsc::sync_channel(1);
        let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);
        let (driver, ()) = EngineDriver::start_with_drop_probe(
            move || {
                constructed_tx
                    .send(thread::current().id())
                    .expect("record construction thread");
                Ok((
                    Engine::from_dir(&model_dir, onnx_genai_engine::EngineConfig::default())?,
                    (),
                ))
            },
            1,
            2,
            EngineDropThread(dropped_tx),
            Arc::new(Default::default()),
        )
        .expect("load tiny fixture on worker");
        let construction_thread = constructed_rx
            .recv()
            .expect("worker reports construction thread");
        assert_ne!(
            construction_thread, caller_thread,
            "the engine must be constructed on the worker, not the caller"
        );
        assert_eq!(driver.workers.len(), 1, "phase one runs a pool of one");
        let worker = Arc::clone(driver.workers.primary());
        assert!(worker.is_running());

        // A session is opened on, and named by, the pool's only worker.
        let session = driver.create_session().await.expect("open session");
        assert_eq!(session.worker, WorkerId::PRIMARY);
        let leases = crate::lease::SessionLeases::with_shards(1);
        let lease = leases
            .acquire(driver.binding(session), "sess-shutdown")
            .expect("an idle session is leasable");
        driver.close_session(lease).await.expect("close session");

        driver.shutdown();
        assert!(worker.is_joined(), "shutdown must join the worker thread");
        assert!(!worker.is_running());
        assert_eq!(
            dropped_rx.recv().expect("record engine teardown thread"),
            construction_thread,
            "the engine must be destroyed on the thread that constructed it",
        );

        // Idempotent: a second shutdown neither panics nor waits on anything.
        driver.shutdown();
        assert!(worker.is_joined());

        // And every command now fails the way a stopped driver always has.
        let error = driver
            .create_session()
            .await
            .expect_err("a stopped driver opens no sessions");
        assert_eq!(
            error.to_string(),
            "engine driver stopped for worker 0; reload the model before submitting another request"
        );
        assert!(matches!(
            driver
                .generate_on(
                    None,
                    warmup_request(),
                    ToolCallPolicy::Disabled,
                    None,
                    GenerationDelivery::Buffered,
                    None,
                )
                .await,
            Err(GenerateSubmitError::DriverStopped)
        ));
        assert!(matches!(
            driver.session_token_count(session).await,
            Err(error) if matches!(error.downcast_ref::<WorkerUnavailable>(), Some(WorkerUnavailable::Stopped(worker)) if *worker == WorkerId::PRIMARY)
                && error.to_string() == "engine driver stopped for worker 0; reload the model before submitting another request"
        ));
    }

    #[test]
    fn initialization_panic_is_returned_as_a_driver_start_error() {
        let error = match EngineDriver::start(
            || -> anyhow::Result<(Engine, ())> {
                panic!("fixture engine initializer panicked");
            },
            1,
            1,
            Arc::new(Default::default()),
        ) {
            Ok(_) => panic!("a panicked initializer must not produce a driver"),
            Err(error) => format!("{error:#}"),
        };

        assert!(
            error.contains("failed to start engine worker 0")
                && error.contains("engine worker initialization panicked")
                && error.contains("fixture engine initializer panicked"),
            "panic must retain worker and initialization context: {error}",
        );
    }

    /// A session-bound command addressed to a worker the pool does not have is
    /// refused by name, not routed to whichever worker happens to exist.
    #[tokio::test]
    async fn a_session_on_an_unknown_worker_is_refused() {
        let (commands, _rx) = mpsc::channel(1);
        let driver = EngineDriver {
            adapters: None,
            native_slots: Arc::new(WorkerBacking::for_test(vec![])),
            parallel_policy: WorkerPolicyResolution::resolve(crate::ParallelWorkerCount::ONE, None)
                .unwrap(),
            reranking: None,
            decision: None,
            transcription: None,
            realtime: None,
            runtime_sampling: false,
            #[cfg(feature = "native-backend")]
            has_native_decode_session: false,
            speculation: crate::speculation::ResolvedSpeculation::None,
            workflow_facts: WorkflowFacts {
                components: 0,
                graph_components: 0,
                declares_generation_loop: false,
            },
            workers: WorkerPool::single(WorkerHandle::detached(WorkerId::PRIMARY, commands)),
            execution_metrics: Arc::new(Default::default()),
            model: ModelKey::new("stub"),
            stopping: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            generation_capacity: Arc::new(Semaphore::new(1)),
            generation_capacity_size: 1,
            kv_telemetry: Arc::new(KvTelemetry::default()),
            worker_kv_telemetry: Arc::new(WorkerBacking::for_test(vec![Arc::new(
                KvTelemetry::default(),
            )])),
            resource_snapshot: Arc::new(Mutex::new(None)),
            memory_strategy_plan: Arc::new(onnx_genai_engine::MemoryStrategyPlan::unknown(
                0,
                None,
                "driver test stub",
            )),
            memory_accounting: None,
            batching: Arc::new(BatchingReport::single_sequence_stub()),
        };
        let elsewhere = SessionPlacement::new(WorkerId::new(4), 1, driver.workers.model_instance());

        let leases = crate::lease::SessionLeases::with_shards(1);
        let lease = leases
            .acquire(driver.binding(elsewhere), "sess-elsewhere")
            .expect("a lease is taken before the worker is even consulted");
        let error = driver
            .close_session(lease)
            .await
            .expect_err("worker 4 is not in a pool of one");
        assert_eq!(
            error.to_string(),
            "engine worker 4 is not in this pool (1 worker(s) loaded)"
        );
        assert!(
            !leases.is_held(&driver.binding(elsewhere)),
            "a close that failed still gave the lease back"
        );
    }

    /// A turn that never reaches a worker leaves nothing leased.
    ///
    /// The guard travels *inside* the command, which is what makes every
    /// terminal path release it without a release call to remember. This pins
    /// the two exits that never reach the engine at all: a full admission
    /// gate, and a send onto a channel whose worker is gone. Leaking either
    /// would make the session permanently unusable — every later turn on it
    /// would be refused 409 forever, with no turn in flight to justify it.
    #[tokio::test]
    async fn a_turn_that_never_reaches_a_worker_releases_its_lease() {
        let (commands, rx) = mpsc::channel(1);
        let driver = EngineDriver {
            adapters: None,
            native_slots: Arc::new(WorkerBacking::for_test(vec![])),
            parallel_policy: WorkerPolicyResolution::resolve(crate::ParallelWorkerCount::ONE, None)
                .unwrap(),
            reranking: None,
            decision: None,
            transcription: None,
            realtime: None,
            runtime_sampling: false,
            #[cfg(feature = "native-backend")]
            has_native_decode_session: false,
            speculation: crate::speculation::ResolvedSpeculation::None,
            workflow_facts: WorkflowFacts {
                components: 0,
                graph_components: 0,
                declares_generation_loop: false,
            },
            workers: WorkerPool::single(WorkerHandle::detached(WorkerId::PRIMARY, commands)),
            execution_metrics: Arc::new(Default::default()),
            model: ModelKey::new("stub"),
            stopping: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            // One permit, so the second acquisition below finds the gate shut.
            generation_capacity: Arc::new(Semaphore::new(1)),
            generation_capacity_size: 1,
            kv_telemetry: Arc::new(KvTelemetry::default()),
            worker_kv_telemetry: Arc::new(WorkerBacking::for_test(vec![Arc::new(
                KvTelemetry::default(),
            )])),
            resource_snapshot: Arc::new(Mutex::new(None)),
            memory_strategy_plan: Arc::new(onnx_genai_engine::MemoryStrategyPlan::unknown(
                0,
                None,
                "driver test stub",
            )),
            memory_accounting: None,
            batching: Arc::new(BatchingReport::single_sequence_stub()),
        };
        let session = SessionPlacement::new(WorkerId::PRIMARY, 7, driver.workers.model_instance());
        let leases = crate::lease::SessionLeases::with_shards(1);

        // 1. Refused by the admission gate, before a command is ever built.
        let hog = Arc::clone(&driver.generation_capacity)
            .try_acquire_owned()
            .expect("the only permit");
        let lease = leases
            .acquire(driver.binding(session), "sess-overloaded")
            .expect("an idle session is leasable");
        assert!(leases.is_held(&driver.binding(session)));
        assert!(matches!(
            driver
                .generate_on(
                    Some(lease),
                    warmup_request(),
                    ToolCallPolicy::Disabled,
                    None,
                    GenerationDelivery::Buffered,
                    None,
                )
                .await,
            Err(GenerateSubmitError::Overloaded)
        ));
        assert!(
            !leases.is_held(&driver.binding(session)),
            "a turn refused admission is not a turn in flight"
        );
        drop(hog);

        // 2. Accepted by the gate, then handed to a worker that is gone.
        drop(rx);
        let lease = leases
            .acquire(driver.binding(session), "sess-stopped")
            .expect("still leasable");
        assert!(matches!(
            driver
                .generate_on(
                    Some(lease),
                    warmup_request(),
                    ToolCallPolicy::Disabled,
                    None,
                    GenerationDelivery::Buffered,
                    None,
                )
                .await,
            Err(GenerateSubmitError::DriverStopped)
        ));
        assert_eq!(
            leases.held(),
            0,
            "a stopped driver leaves no session leased forever"
        );

        // And the session is ordinary again: the refusals cost it nothing.
        drop(
            leases
                .acquire(driver.binding(session), "sess-after")
                .expect("leasable after both refusals"),
        );
    }

    fn warmup_request() -> GenerateRequest {
        GenerateRequest {
            prompt: onnx_genai_engine::GeneratePrompt::TokenIds(vec![0]),
            options: GenerateOptions {
                max_new_tokens: 1,
                ..GenerateOptions::default()
            },
        }
    }

    /// A lone request with nothing else outstanding must be admitted at once.
    ///
    /// This is the regression that made the "solo fast path" not fast: the loop
    /// had no exit for this case except the settle deadline, so every solo
    /// generation on a batching-capable engine paid MICROBATCH_MIN_WAIT of
    /// first-token latency before taking a path that was supposed to skip the
    /// batching machinery entirely.
    #[test]
    fn a_solo_request_is_admitted_without_waiting_to_settle() {
        assert_eq!(
            admission_step(1, 1, 0, true, false),
            AdmissionStep::Admit,
            "a solo request must not wait out the settle window"
        );
    }

    /// The same request must still be admitted once the window has closed.
    #[test]
    fn a_solo_request_is_admitted_after_the_settle_window_too() {
        assert_eq!(admission_step(1, 1, 0, true, true), AdmissionStep::Admit);
    }

    /// An outstanding sibling holds the batch open to the hard deadline.
    #[test]
    fn an_outstanding_sibling_holds_the_batch_open() {
        assert_eq!(
            admission_step(1, 2, 0, true, false),
            AdmissionStep::WaitForSibling
        );
        assert_eq!(
            admission_step(1, 2, 0, true, true),
            AdmissionStep::WaitForSibling,
            "a sibling outranks the settle deadline"
        );
    }

    /// A sibling that stops being outstanding must release the request.
    ///
    /// `saw_pending_sibling` used to latch, so a single transient over-count
    /// pinned a lone request to the slow continuous-batch path for the rest of
    /// the admission window even after the supposed sibling had drained.
    #[test]
    fn a_sibling_that_drains_stops_holding_the_batch() {
        assert_eq!(
            admission_step(1, 2, 0, true, false),
            AdmissionStep::WaitForSibling
        );
        // Next iteration: the sibling is gone.
        assert_eq!(
            admission_step(1, 1, 0, true, false),
            AdmissionStep::Admit,
            "the decision must be re-derived, not latched"
        );
    }

    /// Having just accepted an arrival, wait briefly for its neighbours.
    #[test]
    fn a_fresh_arrival_waits_out_the_settle_window() {
        assert_eq!(
            admission_step(2, 2, 1, true, false),
            AdmissionStep::WaitToSettle,
            "an arrival suggests more may be in flight"
        );
        assert_eq!(
            admission_step(2, 2, 1, true, true),
            AdmissionStep::Admit,
            "but only until the window closes"
        );
    }

    /// Queued commands mean more work is available, so do not admit early.
    #[test]
    fn queued_commands_prevent_the_early_solo_exit() {
        assert_eq!(
            admission_step(1, 1, 0, false, false),
            AdmissionStep::WaitToSettle,
            "a non-empty deferred queue is not a solo request"
        );
    }
}

#[cfg(test)]
mod driver_delivery_tests {
    fn fixture_text(text: &str) -> onnx_genai_engine::Utf8Text {
        onnx_genai_engine::Utf8Text::copy_from(
            onnx_genai_engine::ProcessorAllocationScope::standalone(text.len() as u64),
            text,
            onnx_genai_engine::ProcessorAllocationRole::Output,
        )
        .unwrap()
    }

    use super::*;
    use onnx_genai_engine::FinishReason;

    fn token(id: u32) -> GenerateToken {
        GenerateToken {
            channels: None,
            timings: None,
            logprob: None,
            token_id: id,
            text: fixture_text(&format!("t{id}")),
            finish_reason: None,
        }
    }

    fn result(tokens: usize) -> GenerateResult {
        GenerateResult {
            channels: None,
            channel_fragments: Default::default(),
            timings: None,
            retained_cache_tokens: 0,
            text_fragments: onnx_genai_engine::TokenTextFragments::empty(),
            preserved_tokens: Default::default(),
            text: fixture_text("done"),
            token_ids: onnx_genai_engine::TokenIds::copy_from(
                onnx_genai_engine::ProcessorAllocationScope::standalone(
                    u64::try_from(tokens.checked_mul(4).unwrap()).unwrap(),
                ),
                &(0..tokens as u32).collect::<Vec<_>>(),
                onnx_genai_engine::ProcessorAllocationRole::Output,
            )
            .unwrap(),
            finish_reason: FinishReason::EosToken,
            tool_calls: Vec::new(),
            prefix_cache_hit_len: 0,
            logprobs: None,
            budget_cap: None,
        }
    }

    /// The defect: a generation longer than the output buffer aborted, and the
    /// terminal event was then dropped into the same full buffer, so the client
    /// was told the stream ended rather than what happened. A single request
    /// owns its channel, so the driver must wait for capacity instead.
    #[test]
    fn a_generation_longer_than_the_output_buffer_still_delivers_every_event() {
        let (events, mut rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        let produced = DRIVER_OUTPUT_BUFFER * 3;
        let sender = thread::spawn(move || {
            for _ in 0..produced {
                deliver_event(&events, DriverEvent::Token(token(0)))
                    .expect("a live receiver must accept every token");
            }
            deliver_event(&events, DriverEvent::Finished(result(0)))
                .expect("the terminal event must not be dropped for a full buffer");
        });

        let mut tokens = 0;
        let mut finished = false;
        while let Some(event) = rx.blocking_recv() {
            match event {
                DriverEvent::Token(_) => tokens += 1,
                DriverEvent::PromptProgress(_) => {}
                DriverEvent::WorkflowPublications(_) => {}
                DriverEvent::Finished(_) => {
                    finished = true;
                    break;
                }
                DriverEvent::Error(error) => panic!("unexpected failure: {}", error.message),
            }
        }
        sender.join().expect("sender thread panicked");
        assert_eq!(tokens, produced);
        assert!(finished, "the result must reach the caller");
    }

    /// A receiver that is genuinely gone must still be reported, so a
    /// disconnected client stops the generation instead of blocking it forever.
    #[test]
    fn a_dropped_receiver_is_reported_as_a_closed_stream() {
        let (events, rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        drop(rx);
        let error = deliver_event(&events, DriverEvent::Token(token(0)))
            .expect_err("a dropped receiver cannot accept events");
        assert!(error.to_string().contains("stream receiver closed"));
    }

    /// Waiting for capacity must stay bounded. These paths run on the driver's
    /// one dedicated thread, so a consumer that holds its receiver but never
    /// reads it has to be abandoned, or every later request waits behind it.
    /// It is reported as stalled, not as closed, because those differ.
    #[test]
    fn a_receiver_that_never_reads_is_abandoned_within_the_budget() {
        let (events, _held) = driver_event_channel(1);
        deliver_event(&events, DriverEvent::Token(token(0))).expect("the first event fits");

        let started = Instant::now();
        let error = deliver_event(&events, DriverEvent::Token(token(0)))
            .expect_err("a receiver that never reads cannot be waited on forever");
        let waited = started.elapsed();

        assert!(error.to_string().contains("stream consumer stalled"));
        assert!(waited >= DELIVERY_GRACE, "gave up too early: {waited:?}");
        assert!(
            waited < DELIVERY_GRACE * 3,
            "held the driver far past the budget: {waited:?}"
        );
    }

    fn route(capacity: usize) -> (DriverRoute, DriverEventReceiver) {
        let (events, events_rx) = driver_event_channel(capacity);
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        (
            DriverRoute {
                admission: None,
                events,
                _permit: WorkerPermit::untracked(permit),
                _lease: None,
                metrics: GenerationMetrics::start(),
            },
            events_rx,
        )
    }

    #[tokio::test]
    async fn full_channel_applies_backpressure_instead_of_failing() {
        // Regression: a generation longer than the bounded channel used to abort
        // with "stream receiver closed: no available capacity" even though the
        // consumer was alive and reading.
        let (events, mut events_rx) = driver_event_channel(2);
        let producer = tokio::task::spawn_blocking(move || {
            for id in 0..8 {
                deliver_driver_event(&events, DriverEvent::Token(token(id)), DELIVERY_GRACE)
                    .expect("live consumer must not be treated as disconnected");
            }
        });

        let mut seen = Vec::new();
        while let Some(DriverEvent::Token(token)) = events_rx.recv().await {
            seen.push(token.token_id);
        }
        producer.await.unwrap();
        assert_eq!(seen, (0..8).collect::<Vec<_>>(), "no token may be dropped");
    }

    #[tokio::test]
    async fn dropped_consumer_reports_disconnect() {
        let (events, events_rx) = driver_event_channel(1);
        drop(events_rx);
        let failed = tokio::task::spawn_blocking(move || {
            deliver_driver_event(&events, DriverEvent::Token(token(0)), DELIVERY_GRACE).is_err()
        })
        .await
        .unwrap();
        assert!(
            failed,
            "a closed channel must surface as a delivery failure"
        );
    }

    #[tokio::test]
    async fn slow_batch_consumer_keeps_route_and_receives_terminal_event() {
        let handle = ContinuousBatchHandle { id: 7 };
        let (driver_route, mut events_rx) = route(2);
        let mut routes = HashMap::from([(handle.id, driver_route)]);
        let mut abandoned = HashMap::new();

        let mut events: Vec<_> = (0..6)
            .map(|id| ContinuousBatchEvent::Token {
                handle,
                token: token(id),
            })
            .collect();
        events.push(ContinuousBatchEvent::Finished {
            handle,
            result: result(6),
        });

        let routing = tokio::task::spawn_blocking(move || {
            route_continuous_events(events, &mut routes, &mut abandoned);
            (routes.len(), abandoned.len())
        });

        let mut tokens = Vec::new();
        let mut finished = false;
        while let Some(event) = events_rx.recv().await {
            match event {
                DriverEvent::Token(token) => tokens.push(token.token_id),
                DriverEvent::PromptProgress(_) => {}
                DriverEvent::WorkflowPublications(_) => {}
                DriverEvent::Finished(_) => finished = true,
                DriverEvent::Error(error) => panic!("unexpected failure: {error:?}"),
            }
        }

        let (live, abandoned) = routing.await.unwrap();
        assert_eq!(tokens, (0..6).collect::<Vec<_>>());
        assert!(finished, "the terminal event must survive a full channel");
        assert_eq!(abandoned, 0, "a reading consumer must not be abandoned");
        assert_eq!(live, 0, "the finished route is retired, not abandoned");
    }

    #[tokio::test]
    async fn aborted_continuous_turn_publishes_only_an_error() {
        let handle = ContinuousBatchHandle { id: 13 };
        let (driver_route, mut events_rx) = route(2);
        let mut routes = HashMap::from([(handle.id, driver_route)]);
        let mut abandoned = HashMap::new();

        route_continuous_events(
            vec![ContinuousBatchEvent::Aborted {
                handle,
                outcome: onnx_genai_engine::pipeline::TurnTransactionOutcome::AbortToBaseline {
                    transaction: onnx_genai_engine::pipeline::TurnTransactionId(3),
                    baseline: onnx_genai_engine::pipeline::TurnBaselineId(3),
                    reason: onnx_genai_engine::pipeline::TurnAbortReason::ExecutionFailure,
                    streams: Vec::new(),
                },
                error: "injected later execution failure".to_string(),
            }],
            &mut routes,
            &mut abandoned,
        );

        match events_rx.recv().await {
            Some(DriverEvent::Error(failure)) => assert!(
                failure
                    .message
                    .contains("aborted to its committed baseline")
                    && failure.message.contains("injected later execution failure"),
                "abort error must preserve actionable turn context: {}",
                failure.message
            ),
            Some(DriverEvent::Token(token)) => {
                panic!("aborted turn leaked DriverEvent::Token({})", token.token_id)
            }
            Some(DriverEvent::PromptProgress(_)) => {}
            Some(DriverEvent::WorkflowPublications(_)) => {
                panic!("aborted turn leaked committed workflow publications")
            }
            Some(DriverEvent::Finished(_)) => {
                panic!("aborted turn leaked a success completion")
            }
            None => panic!("aborted turn must publish an error"),
        }
        assert!(
            events_rx.recv().await.is_none(),
            "aborted turn must not publish token or success completion after its error"
        );
        assert!(routes.is_empty(), "aborted route must be retired");
        assert!(
            abandoned.is_empty(),
            "aborted route must not remain retained"
        );
    }

    #[tokio::test]
    async fn stalled_consumer_is_abandoned_after_the_grace_period() {
        // A consumer that stops draining entirely must lose its route so it
        // cannot hold up the rows batched alongside it.
        let handle = ContinuousBatchHandle { id: 11 };
        let (driver_route, _held_rx) = route(1);
        let mut routes = HashMap::from([(handle.id, driver_route)]);
        let mut abandoned = HashMap::new();

        let elapsed = tokio::task::spawn_blocking(move || {
            let started = Instant::now();
            route_continuous_events(
                (0..4)
                    .map(|id| ContinuousBatchEvent::Token {
                        handle,
                        token: token(id),
                    })
                    .collect(),
                &mut routes,
                &mut abandoned,
            );
            (started.elapsed(), routes.len(), abandoned.len())
        })
        .await
        .unwrap();

        let (duration, live, abandoned) = elapsed;
        assert_eq!(live, 0, "a stalled route is dropped");
        assert_eq!(abandoned, 1);
        assert!(
            duration < DELIVERY_GRACE * 3,
            "the driver must not wait out the grace period once per token, took {duration:?}"
        );
    }

    #[tokio::test]
    async fn disconnected_batch_consumer_is_abandoned() {
        let handle = ContinuousBatchHandle { id: 3 };
        let (driver_route, events_rx) = route(4);
        drop(events_rx);
        let mut routes = HashMap::from([(handle.id, driver_route)]);
        let mut abandoned = HashMap::new();

        route_continuous_events(
            vec![ContinuousBatchEvent::Token {
                handle,
                token: token(0),
            }],
            &mut routes,
            &mut abandoned,
        );

        assert!(routes.is_empty(), "a dead consumer loses its route");
        assert_eq!(abandoned.len(), 1);
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod native_batch_queue_tests {
    use super::*;
    use onnx_genai_engine::TokenBatchSink;
    #[test]
    fn native_batch_queue_reservation_refuses_full_and_closed_receivers_before_commit() {
        let (events, receiver) = driver_event_channel(1);
        events
            .try_send(DriverEvent::Error(DriverFailure::internal(
                "held queue fixture",
            )))
            .unwrap();
        crate::metrics::generation_queued();
        let metrics = std::sync::Arc::new(std::sync::Mutex::new(GenerationMetrics::start()));
        let mut sink = NativeBatchSink {
            events: events.clone(),
            metrics: metrics.clone(),
        };
        let before = Instant::now();
        let error = sink
            .reserve()
            .err()
            .expect("a full bounded queue cannot provide a commit permit");
        assert!(
            error.downcast_ref::<DriverDeliveryError>().is_some(),
            "{error:#}"
        );
        assert!(
            error.to_string().contains("stream consumer stalled"),
            "{error:#}"
        );
        assert!(before.elapsed() >= DELIVERY_GRACE);
        drop(receiver);
        let before = Instant::now();
        let error = sink
            .reserve()
            .err()
            .expect("a closed receiver cannot reserve a batch slot");
        assert!(
            error.to_string().contains("stream receiver closed"),
            "{error:#}"
        );
        assert!(before.elapsed() < DELIVERY_GRACE);
    }
    mod fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_ngram_decoder.rs"
        ));
    }
    fn actual_ngram_engine(root: &std::path::Path) -> anyhow::Result<Engine> {
        Engine::from_dir(
            root,
            onnx_genai_engine::EngineConfig {
                decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                speculative_mode: onnx_genai_engine::SpeculativeMode::NgramSimple(
                    onnx_genai_engine::NgramSimpleConfig::new(1, 3, 1)?,
                ),
                limits: onnx_genai_engine::ResourceLimits {
                    host_ram_limit: onnx_genai_engine::ResourceLimit::Bytes(32 * 1024 * 1024),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
    }
    struct CaptureSink {
        batches: Arc<Mutex<Vec<onnx_genai_engine::CommittedTokenBatch>>>,
        control: onnx_genai_engine::pipeline::StreamingGenerationControl,
    }
    struct CapturePermit {
        batches: Arc<Mutex<Vec<onnx_genai_engine::CommittedTokenBatch>>>,
        control: onnx_genai_engine::pipeline::StreamingGenerationControl,
    }
    impl onnx_genai_engine::TokenBatchPermit for CapturePermit {
        fn publish(self: Box<Self>, batch: onnx_genai_engine::CommittedTokenBatch) {
            let mut batches = self.batches.lock().unwrap();
            assert!(
                batches.is_empty() && batches.capacity() >= 1,
                "test sink must reserve its whole owner slot before commit"
            );
            batches.push(batch);
            drop(batches);
            self.control.cancel();
        }
    }
    impl TokenBatchSink for CaptureSink {
        fn reserve(&mut self) -> anyhow::Result<Box<dyn onnx_genai_engine::TokenBatchPermit>> {
            Ok(Box::new(CapturePermit {
                batches: self.batches.clone(),
                control: self.control.clone(),
            }))
        }
    }
    fn actual_committed_batch() -> anyhow::Result<(
        onnx_genai_engine::CommittedTokenBatch,
        onnx_genai_engine::EngineMemoryAccounting,
    )> {
        let root = tempfile::tempdir()?;
        let cycle = fixture::build_cycle(
            root.path(),
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            ["tok22", "tok23", "tok24", "tok25"],
        )?;
        let mut engine = actual_ngram_engine(root.path())?;
        let accounting = engine.governor().memory_accounting();
        let control = onnx_genai_engine::pipeline::StreamingGenerationControl::new();
        let batches = Arc::new(Mutex::new(Vec::with_capacity(1)));
        let mut sink = CaptureSink {
            batches: batches.clone(),
            control: control.clone(),
        };
        let mut request = GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(
            cycle
                .iter()
                .copied()
                .cycle()
                .take(2 * cycle.len())
                .collect(),
        ));
        request.options.max_new_tokens = 6;
        request.options.greedy = true;
        request.options.temperature = 0.;
        request.options.stop_on_eos = false;
        let error = engine
            .generate_committed_batches_with_tool_policy_sink(
                None,
                request,
                ToolCallPolicy::Disabled,
                control,
                None,
                &mut sink,
            )
            .expect_err("cancel only after the actual first multi-token physical commit");
        assert!(
            error
                .downcast_ref::<onnx_genai_engine::pipeline::GenerationCancelled>()
                .is_some(),
            "{error:#}"
        );
        assert!(engine.last_speculative_stats().verification_steps > 0);
        let batch = batches.lock().unwrap().remove(0);
        assert_eq!(batch.len(), 4);
        assert_eq!(
            batch
                .events()
                .iter()
                .map(|event| event.token_id)
                .collect::<Vec<_>>(),
            vec![cycle[0], cycle[1], cycle[2], cycle[3]]
        );
        drop(engine);
        assert!(
            accounting.host_snapshot().used > 0,
            "the real output owner must outlive its engine"
        );
        Ok((batch, accounting))
    }
    fn native_sink(events: DriverEventSender) -> NativeBatchSink {
        crate::metrics::generation_queued();
        NativeBatchSink {
            events,
            metrics: Arc::new(Mutex::new(GenerationMetrics::start())),
        }
    }
    #[test]
    fn native_batch_queue_first_token_drop_releases_actual_unread_owner_and_capacity()
    -> anyhow::Result<()> {
        let (batch, accounting) = actual_committed_batch()?;
        let before = accounting.host_snapshot().used;
        let (events, mut receiver) = driver_event_channel(1);
        let mut sink = native_sink(events.clone());
        let permit = sink.reserve()?;
        assert_eq!(
            events.0.capacity(),
            0,
            "the actual queue position must be reserved before physical publication"
        );
        permit.publish(batch);
        let token = match receiver.try_recv()? {
            DriverEvent::Token(token) => token,
            other => anyhow::bail!("batch receiver exposed an unexpected frame: {other:?}"),
        };
        assert!(!token.text.is_empty());
        drop(token);
        let retained = accounting.host_snapshot().used;
        assert!(
            retained > 0 && retained < before,
            "unread records and actual vector backing stay funded after the first record is released"
        );
        assert_eq!(
            events.0.capacity(),
            1,
            "one queue slot represents a whole accepted owner, not four fake callbacks"
        );
        drop(receiver);
        assert_eq!(
            accounting.host_snapshot().used,
            0,
            "dropping a partial SSE consumer must release every unread output/backing grant"
        );
        Ok(())
    }
    #[test]
    fn native_batch_queue_reserved_publish_survives_close_and_refunds_after_receiver_drop()
    -> anyhow::Result<()> {
        for dropped in [false, true] {
            let (batch, accounting) = actual_committed_batch()?;
            let (events, mut receiver) = driver_event_channel(1);
            let mut sink = native_sink(events.clone());
            let permit = sink.reserve()?;
            if dropped {
                drop(receiver);
                permit.publish(batch);
                drop(sink);
                drop(events);
            } else {
                receiver.receiver.close();
                assert!(sink.reserve().is_err(), "closing rejects new reservations");
                permit.publish(batch);
                assert!(
                    matches!(receiver.try_recv()?, DriverEvent::Token(_)),
                    "the existing permit can still transfer the already committed batch"
                );
                drop(receiver);
            }
            assert_eq!(
                accounting.host_snapshot().used,
                0,
                "reserved publication on a closed channel must eventually destroy the actual backing, not strand its funding"
            );
        }
        Ok(())
    }
    #[test]
    fn native_batch_queue_reservation_returns_on_actual_advance_error_and_same_engine_retries()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let token = fixture::build(
            root.path(),
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        )?;
        let mut engine = actual_ngram_engine(root.path())?;
        let accounting = engine.governor().memory_accounting();
        let (events, mut receiver) = driver_event_channel(1);
        let mut sink = native_sink(events.clone());
        let observed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let forwards = observed.clone();
        let queue = events.clone();
        let control = GenerationControl::new()
            .with_checkpoint(move |boundary| {
                if boundary == onnx_genai_engine::pipeline::GenerationBoundary::AfterDecoderForward
                {
                    assert_eq!(
                        queue.0.capacity(),
                        0,
                        "the real NativeBatchSink permit must precede actual decoder execution"
                    );
                    forwards.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    anyhow::bail!(
                        "injected real Native advance error with reserved queue capacity"
                    );
                }
                Ok(())
            })
            .into_streaming()?;
        let mut request =
            GenerateRequest::new(onnx_genai_engine::GeneratePrompt::TokenIds(vec![token; 6]));
        request.options.max_new_tokens = 6;
        request.options.greedy = true;
        request.options.temperature = 0.;
        request.options.stop_on_eos = false;
        let error = engine
            .generate_committed_batches_with_tool_policy_sink(
                None,
                request.clone(),
                ToolCallPolicy::Disabled,
                control,
                None,
                &mut sink,
            )
            .expect_err("actual advance error must drop its precommit queue permit");
        assert!(
            format!("{error:#}").contains("injected real Native advance error"),
            "{error:#}"
        );
        assert_eq!(observed.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(events.0.capacity(), 1);
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
        assert_eq!(
            engine.native_slot_state().unwrap().materialized_tokens,
            0,
            "failed first quantum must restore the cached physical baseline"
        );
        request.options.max_new_tokens = 1;
        let result = engine.generate_committed_batches_with_tool_policy_sink(
            None,
            request,
            ToolCallPolicy::Disabled,
            onnx_genai_engine::pipeline::StreamingGenerationControl::new(),
            None,
            &mut sink,
        )?;
        assert_eq!(result.token_ids.as_ref(), &[token]);
        assert!(matches!(receiver.try_recv()?, DriverEvent::Token(_)));
        drop(receiver);
        drop(result);
        drop(engine);
        assert_eq!(accounting.host_snapshot().used, 0);
        Ok(())
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod native_fork_publication_tests {
    use super::*;

    #[tokio::test]
    async fn driver_fork_retains_source_lease_until_registry_publication_or_cleanup()
    -> anyhow::Result<()> {
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-random-state");
        let state = crate::AppState::load_with_config(
            &directory,
            Some("native-fork-lease".into()),
            crate::ServerConfig {
                parallel: crate::ParallelWorkerCount::ONE,
                engine_config: onnx_genai_engine::EngineConfig {
                    decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        let handle = state
            .registry
            .resolve("native-fork-lease")?
            .context("test model is loaded")?;
        let source = handle.engine.create_session().await?;
        let binding = handle.engine.binding(source);
        assert!(
            state
                .sessions
                .insert("source".into(), binding.clone())?
                .is_none()
        );
        let lease = state.sessions.acquire(binding.clone(), "source")?;
        let publication = handle
            .engine
            .fork_session(lease, onnx_genai_engine::SessionPosition::new(0))
            .await?;
        assert!(
            state.sessions.acquire(binding.clone(), "source").is_err(),
            "the worker must retain its actual source lease while the publication acknowledgement remains pending"
        );
        let child = publication.placement();
        drop(publication);
        assert!(
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                handle.engine.session_token_count(child)
            )
            .await?
            .is_err(),
            "dropping unpublished output must make the owning worker close the child before its next command, even without an async route cleanup future"
        );
        let source_lease = state.sessions.take_for_close("source")?;
        handle.engine.close_session(source_lease).await?;
        Ok(())
    }
}
