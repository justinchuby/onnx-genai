//! External consumer contract. No imports of the HTTP adapter or engine internals.
#![cfg(feature = "native-backend")]
use nxrt_serving::{
    ChatMessage, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest,
    NativeDecodeDevice, Runtime, RuntimeConfig,
};
use std::path::Path;

async fn runtime() -> anyhow::Result<Runtime> {
    Runtime::builder()
        .model(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"))
        .config(RuntimeConfig {
            engine_config: EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            max_output_tokens: 16,
            ..Default::default()
        })
        .parallel(1)
        .max_batch(2)
        .build()
        .await
}

fn request(ids: &[u32]) -> GenerateRequest {
    let mut r = GenerateRequest::new(GeneratePrompt::TokenIds(ids.to_vec()));
    r.options.greedy = true;
    r.options.stop_on_eos = false;
    r.options.max_new_tokens = 4;
    r
}

#[tokio::test]
async fn native_public_runtime_backfills_and_shuts_down() -> anyhow::Result<()> {
    let runtime = runtime().await?;
    let health = runtime.health()?;
    assert_eq!(health.state, nxrt_serving::RuntimeHealth::Healthy);
    assert!(health.ready);
    let model = runtime.registry.resolve("")?.unwrap();
    assert_eq!(model.engine.worker_count(), 1);
    assert_eq!(model.engine.batching().effective_max_batch, 2);
    let first = request(&[1]);
    let second = request(&[2]);
    let expected = runtime
        .generate(first.clone())
        .await?
        .result
        .token_ids
        .to_vec();
    let expected2 = runtime
        .generate(second.clone())
        .await?
        .result
        .token_ids
        .to_vec();
    let (a, b, c) = tokio::join!(
        runtime.generate(first.clone()),
        runtime.generate(second),
        runtime.generate(first.clone())
    );
    assert_eq!(a?.result.token_ids.to_vec(), expected);
    assert_eq!(b?.result.token_ids.to_vec(), expected2);
    assert_eq!(c?.result.token_ids.to_vec(), expected);
    assert_eq!(model.active_request_count(), 0);
    assert!(runtime.generate_on("missing", first.clone()).await.is_err());
    let mut over = first.clone();
    over.options.max_new_tokens = 17;
    assert!(runtime.generate(over).await.is_err());
    runtime.shutdown().await?;
    let health = runtime.health()?;
    assert_eq!(health.state, nxrt_serving::RuntimeHealth::Unhealthy);
    assert!(!health.ready);
    assert!(runtime.generate(first).await.is_err());
    Ok(())
}

#[tokio::test]
async fn chat_channels_match_buffered_and_release_dropped_stream() -> anyhow::Result<()> {
    let runtime = runtime().await?;
    let handle = runtime.registry.resolve("")?.unwrap();
    let chat = || {
        runtime
            .chat(vec![ChatMessage::user("tok1 tok2")])
            .max_tokens(4)
    };
    assert!(runtime.chat(Vec::new()).generate().await.is_err());
    let buffered = chat().generate().await?;
    let mut stream = chat().stream().await?;
    assert_eq!(handle.active_request_count(), 1);
    assert_eq!(stream.prompt_tokens, buffered.prompt_tokens);
    let mut content = String::new();
    let mut reasoning = String::new();
    while let Some(delta) = stream.next().await {
        let delta = delta?;
        content.push_str(&delta.content);
        reasoning.push_str(&delta.reasoning);
    }
    assert_eq!(content, buffered.output.content);
    assert_eq!(reasoning, buffered.output.reasoning);
    assert_eq!(
        stream.result().unwrap().token_ids.to_vec(),
        buffered.generation.result.token_ids.to_vec()
    );
    assert_eq!(handle.active_request_count(), 0);
    let abandoned = chat().stream().await?;
    drop(abandoned);
    // Owner cancellation is cooperative. The model remains protected until
    // its worker has released the turn, even after the client lease drops.
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while handle.active_request_count() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await?;
    let session = nxrt_serving::conversation::create_session(&runtime).await?;
    chat().session(&session).generate().await?;
    nxrt_serving::conversation::delete_session(&runtime, &session).await?;
    runtime.shutdown().await?;
    Ok(())
}
