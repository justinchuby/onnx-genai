//! This consumer uses only the nxrt facade, never the server or engine crate.
#![cfg(feature = "native-backend")]

use nxrt::serving::*;
use nxrt::{
    Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, NativeDecodeDevice,
};
use std::{collections::HashMap, path::Path};

fn engine(width: usize) -> anyhow::Result<Engine> {
    Engine::from_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            native_decode_batch: Some(width),
            ..Default::default()
        },
    )
}

fn request(ids: &[u32]) -> GenerateRequest {
    let mut req = GenerateRequest::new(GeneratePrompt::TokenIds(ids.to_vec()));
    req.options.max_new_tokens = 3;
    req.options.stop_on_eos = false;
    req.options.greedy = true;
    req
}

#[derive(Default)]
struct Capture {
    tokens: HashMap<ContinuousBatchHandle, Vec<u32>>,
    finished: HashMap<ContinuousBatchHandle, Vec<u32>>,
}

impl BatchReceiver for Capture {
    fn admission(&mut self, admission: ContinuousBatchAdmission) {
        let ContinuousBatchAdmission::Assigned { handle } = admission else {
            panic!("{admission:?}")
        };
        assert!(self.tokens.insert(handle, Vec::new()).is_none());
    }
    fn event(&mut self, event: ContinuousBatchEvent) {
        match event {
            ContinuousBatchEvent::Token { handle, token } => self
                .tokens
                .get_mut(&handle)
                .expect("admitted")
                .push(token.token_id),
            ContinuousBatchEvent::Finished { handle, result } => {
                assert_eq!(self.tokens[&handle], result.token_ids.to_vec());
                assert!(
                    self.finished
                        .insert(handle, result.token_ids.to_vec())
                        .is_none()
                );
            }
            ContinuousBatchEvent::Aborted { error, .. } => panic!("{error}"),
        }
    }
}

#[test]
fn serving_interleaves_native_rows_and_matches_solo() -> anyhow::Result<()> {
    let mut engine = engine(2)?;
    // Single-token prompts start both rows in decode without staggered chunked prefill.
    let prompts = [&[1][..], &[3][..]];
    let expected = prompts.map(|ids| engine.generate(request(ids)).unwrap().token_ids.to_vec());
    let width = engine.batching_capability().effective_max_batch(8);
    assert_eq!(width, 2);
    let mut manager = engine.continuous_batch_manager(width)?;
    assert!(
        manager
            .submit(request(&[]))
            .unwrap_err()
            .to_string()
            .contains("prompt")
    );
    let handles = prompts.map(|ids| manager.submit(request(ids)).unwrap());
    let mut output = Capture::default();
    for _ in 0..32 {
        manager.drive_step(&mut output)?;
        if manager.is_idle() {
            break;
        }
    }
    assert!(manager.is_idle());
    assert_eq!(manager.occupancy().max_rows_in_step, 2);
    assert_eq!(
        handles.map(|h| output.finished.remove(&h).unwrap()),
        expected
    );
    Ok(())
}

#[test]
fn serving_routes_session_and_admission() -> anyhow::Result<()> {
    let mut engine = engine(1)?;
    let id = engine.create_session()?;
    let mut turn = ServingRequest::from(request(&[1, 2]));
    turn.session_id = Some(id);
    let mut admitted = 0;
    let mut tokens = Vec::new();
    let result = engine.serve(
        turn,
        ServingCallbacks {
            admitted: Some(&mut || admitted += 1),
            token: Some(&mut |t| {
                tokens.push(t.token_id);
                Ok(())
            }),
            ..Default::default()
        },
    )?;
    assert_eq!(admitted, 1);
    assert_eq!(tokens, result.token_ids.to_vec());
    engine.close_session(id)?;
    let mut stale = ServingRequest::from(request(&[1]));
    stale.session_id = Some(id);
    let err = engine.serve(stale, Default::default()).unwrap_err();
    assert!(
        format!("{err:#}").to_lowercase().contains("session"),
        "{err:#}"
    );
    Ok(())
}

struct Sink(tokio::sync::mpsc::Sender<CommittedTokenBatch>);
struct Permit(tokio::sync::mpsc::OwnedPermit<CommittedTokenBatch>);

impl TokenBatchSink for Sink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn TokenBatchPermit>> {
        let slot = self
            .0
            .clone()
            .try_reserve_owned()
            .map_err(|err| anyhow::anyhow!("reserve output slot before commit: {err}"))?;
        Ok(Box::new(Permit(slot)))
    }
}

impl TokenBatchPermit for Permit {
    fn publish(self: Box<Self>, batch: CommittedTokenBatch) {
        self.0.send(batch);
    }
}

#[test]
fn serving_stream_reserves_before_commit_and_can_retry() -> anyhow::Result<()> {
    let mut engine = engine(1)?;
    let ids = &[1, 2];
    let expected = engine.generate(request(ids))?.token_ids.to_vec();
    let (sender, receiver) = tokio::sync::mpsc::channel(1);
    drop(receiver);
    let error = engine
        .serve(
            request(ids).into(),
            ServingCallbacks {
                stream: Some(&mut Sink(sender)),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("reserve output slot"),
        "{error:#}"
    );
    let (sender, mut receiver) = tokio::sync::mpsc::channel(4);
    let result = engine.serve(
        request(ids).into(),
        ServingCallbacks {
            token: Some(&mut |_| panic!("double delivery")),
            stream: Some(&mut Sink(sender)),
            ..Default::default()
        },
    )?;
    let mut tokens = Vec::new();
    while let Ok(batch) = receiver.try_recv() {
        tokens.extend(batch.into_iter().map(|t| t.token_id));
    }
    assert_eq!(tokens, expected);
    assert_eq!(result.token_ids.to_vec(), expected);
    Ok(())
}

#[test]
fn cancelled_row_can_be_reused_while_peer_decodes() -> anyhow::Result<()> {
    let mut engine = engine(2)?;
    let survivor = request(&[2, 3, 4]);
    let replacement = request(&[5, 6]);
    let expected = engine.generate(survivor.clone())?.token_ids.to_vec();
    let backfill = engine.generate(replacement.clone())?.token_ids.to_vec();
    let mut manager = engine.continuous_batch_manager(2)?;
    let retired = manager.submit(request(&[1, 2]))?;
    let live = manager.submit(survivor)?;
    let mut output = Capture::default();
    manager.drive_step(&mut output)?;
    assert!(manager.cancel(retired)?);
    assert!(
        matches!(manager.poll().as_slice(), [ContinuousBatchEvent::Aborted {handle,..}] if *handle==retired)
    );
    let next = manager.submit(replacement)?;
    for _ in 0..32 {
        manager.drive_step(&mut output)?;
        if manager.is_idle() {
            break;
        }
    }
    assert!(manager.is_idle());
    assert_eq!(output.finished[&live], expected);
    assert_eq!(output.finished[&next], backfill);
    assert!(!output.finished.contains_key(&retired));
    Ok(())
}
