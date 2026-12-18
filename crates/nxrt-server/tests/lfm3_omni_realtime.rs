//! Opt-in acceptance through the public HTTP upgrade and native model worker.
use anyhow::{Context, Result, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures_util::{SinkExt, StreamExt};
use nxrt_engine::{EngineDecodeBackend, NativeDecodeDevice};
use nxrt_model_io::gguf_source::GgufSourceSelection;
use nxrt_server::{AppState, ServerConfig};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};
use tokio::{
    net::{TcpListener, TcpStream},
    time::timeout,
};
use tokio_tungstenite::{WebSocketStream, tungstenite::Message};

fn source(name: &str) -> Result<PathBuf> {
    std::env::var_os(name).map(PathBuf::from).with_context(|| {
        format!(
            "set {name} to the original local acceptance source before running this ignored test"
        )
    })
}
async fn send(client: &mut WebSocketStream<TcpStream>, event: Value) -> Result<()> {
    client.send(Message::Text(event.to_string().into())).await?;
    Ok(())
}
async fn event(client: &mut WebSocketStream<TcpStream>) -> Result<Value> {
    loop {
        let next = timeout(Duration::from_secs(600), client.next())
            .await
            .context("actual-model realtime event exceeded 600s; inspect the last event and native worker diagnostics")?
            .context("actual-model realtime WebSocket closed before its terminal event")??;
        if let Message::Text(text) = next {
            let event: Value = serde_json::from_str(&text)?;
            eprintln!("actual target realtime event: {}", event["type"]);
            ensure!(event["type"] != "error", "native realtime error: {event}");
            return Ok(event);
        }
    }
}
async fn until(client: &mut WebSocketStream<TcpStream>, kind: &str) -> Result<Value> {
    loop {
        let event = event(client)
            .await
            .with_context(|| format!("waiting for realtime event {kind:?}"))?;
        if event["type"] == kind {
            return Ok(event);
        }
    }
}
enum SpeechExpectation {
    Audio,
    SpokenArithmetic,
    InterleavedQuotas,
}

async fn speech(
    client: &mut WebSocketStream<TcpStream>,
    label: &str,
    expectation: SpeechExpectation,
) -> Result<usize> {
    let mixed = !matches!(expectation, SpeechExpectation::Audio);
    let mut slots: usize = match std::env::var("LFM3_OMNI_OUTPUT_SLOTS") {
        Ok(value) => value
            .parse()
            .context("LFM3_OMNI_OUTPUT_SLOTS must be a positive integer")?,
        Err(std::env::VarError::NotPresent) => 16,
        Err(error) => return Err(error).context("read LFM3_OMNI_OUTPUT_SLOTS as UTF-8"),
    };
    ensure!(slots > 0, "LFM3_OMNI_OUTPUT_SLOTS must be positive");
    if mixed {
        slots = slots.max(64);
    }
    let modalities = if mixed {
        vec!["text", "audio"]
    } else {
        vec!["audio"]
    };
    let started = Instant::now();
    let mut first_pcm = None;
    let mut text = String::new();
    let mut text_after_audio = false;
    send(client,json!({"type":"response.create","response":{"output_modalities":modalities,"max_output_tokens":slots}})).await?;
    let mut pcm = Vec::new();
    loop {
        let next = event(client).await?;
        if next["type"] == "response.output_text.delta" {
            let delta = next["delta"]
                .as_str()
                .context("text delta has no UTF-8 content")?;
            if !delta.is_empty() {
                text_after_audio |= first_pcm.is_some();
                text.push_str(delta);
            }
        }
        if next["type"] == "response.output_audio.delta" {
            first_pcm.get_or_insert_with(|| started.elapsed());
            let bytes = STANDARD.decode(
                next["delta"]
                    .as_str()
                    .context("audio delta has no base64 PCM")?,
            )?;
            ensure!(
                bytes.len().is_multiple_of(2),
                "audio delta split a PCM16 sample"
            );
            pcm.extend(bytes);
        }
        if next["type"] == "response.done" {
            ensure!(
                next["response"]["status"] == "completed",
                "native realtime response did not complete normally: {next}"
            );
            break;
        }
    }
    ensure!(
        !pcm.is_empty(),
        "forced audio response produced no PCM through /v1/realtime"
    );
    ensure!(
        pcm.chunks_exact(2)
            .any(|s| i16::from_le_bytes([s[0], s[1]]) != 0),
        "actual native codec produced only digital silence"
    );
    ensure!(
        pcm.len() / 2 <= slots * 1920,
        "generated slots exceeded their source-declared codec frame sample budget"
    );
    if matches!(expectation, SpeechExpectation::InterleavedQuotas) {
        ensure!(
            !text.trim().is_empty() && text_after_audio && pcm.len() / 2 >= 12 * 1920,
            "mixed response must cross the trained text/audio quotas and resume text after at least twelve audio frames; text={text:?}, samples={}",
            pcm.len() / 2
        );
        eprintln!("actual native interleaved text: {text:?}");
    }
    if matches!(expectation, SpeechExpectation::SpokenArithmetic) {
        let lower = text.to_lowercase();
        ensure!(
            lower.contains("four") || lower.contains('4'),
            "spoken two-plus-two question was not understood; expected four in the mixed response, got {text:?}. Use 16 kHz mono PCM16 of 'Hello. What is two plus two? Please answer briefly.' in LFM3_OMNI_PCM16"
        );
        eprintln!("actual native spoken-question answer: {text:?}");
        ensure!(
            pcm.chunks_exact(2)
                .any(|s| i16::from_le_bytes([s[0], s[1]]).unsigned_abs() > 512),
            "spoken-answer PCM has no audible-scale samples; compare source conditioning and codec output against the original implementation"
        );
    }
    let elapsed = started.elapsed().as_secs_f64();
    let first = first_pcm
        .context("native response did not publish an audio event")?
        .as_secs_f64();
    eprintln!(
        "actual native realtime timing: first_PCM={first:.3}s, response={elapsed:.3}s, generated_audio={:.3}s, wall_clock_audio_rate={:.4}x",
        pcm.len() as f64 / 2. / 24000.,
        pcm.len() as f64 / 2. / 24000. / elapsed,
    );
    if let Some(directory) = std::env::var_os("LFM3_OMNI_OUTPUT_DIR") {
        let path = PathBuf::from(directory).join(format!("{label}-24khz-mono.pcm"));
        std::fs::write(&path, &pcm)
            .with_context(|| format!("save actual realtime PCM to {}", path.display()))?;
    }
    Ok(pcm.len() / 2)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires original GGUF/projector, semantic JSONs and spoken two-plus-two question in LFM3_OMNI_PCM16"]
async fn original_omni_realtime_websocket_streams_text_and_audio_turns_natively() -> Result<()> {
    let mut config = ServerConfig::default();
    config.engine_config.decode_backend = EngineDecodeBackend::Native;
    config.engine_config.native_device = Some(NativeDecodeDevice::Cpu);
    config.engine_config.mmproj = Some(GgufSourceSelection::exact(vec![source(
        "LFM3_OMNI_MMPROJ",
    )?])?);
    config.engine_config.gguf_import.hf_config = Some(source("LFM3_OMNI_CONFIG")?);
    for (role, env) in [
        ("processor", "LFM3_OMNI_PROCESSOR"),
        ("audio_codec", "LFM3_OMNI_CODEC"),
        ("audio_codec_math", "LFM3_OMNI_CODEC_MATH"),
    ] {
        config
            .engine_config
            .gguf_import
            .auxiliary_configs
            .insert(role.into(), source(env)?);
    }
    let model = source("LFM3_OMNI_GGUF")?;
    let state = AppState::load_with_config(&model, Some("native-omni".into()), config)?;
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let server = tokio::spawn(async move { axum::serve(listener, nxrt_server::app(state)).await });
    let stream = TcpStream::connect(address).await?;
    let (mut client, _) = tokio_tungstenite::client_async(
        format!("ws://{address}/v1/realtime?model=native-omni"),
        stream,
    )
    .await?;
    let created = event(&mut client).await?;
    ensure!(
        created["type"] == "session.created",
        "unexpected initial native realtime event: {created}"
    );
    send(&mut client,json!({"type":"session.update","session":{"output_modalities":["audio"],"audio":{"input":{"format":{"type":"audio/pcm","rate":16000}}}}})).await?;
    until(&mut client, "session.updated").await?;
    send(&mut client,json!({"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Say hello."}]}})).await?;
    until(&mut client, "conversation.item.added").await?;
    let text_conditioned =
        speech(&mut client, "text-conditioned", SpeechExpectation::Audio).await?;
    let pcm = std::fs::read(source("LFM3_OMNI_PCM16")?)
        .context("read 16 kHz mono PCM16 spoken question: 'Hello. What is two plus two? Please answer briefly.'")?;
    ensure!(
        !pcm.is_empty() && pcm.len().is_multiple_of(2),
        "acceptance PCM16 must contain complete finite-width samples"
    );
    for chunk in pcm.chunks(8192) {
        send(
            &mut client,
            json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(chunk)}),
        )
        .await?;
    }
    send(&mut client, json!({"type":"input_audio_buffer.commit"})).await?;
    until(&mut client, "input_audio_buffer.committed").await?;
    let audio_conditioned = speech(
        &mut client,
        "audio-conditioned",
        SpeechExpectation::SpokenArithmetic,
    )
    .await?;
    send(&mut client,json!({"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Count from one to twenty in one sentence, separated by commas."}]}})).await?;
    until(&mut client, "conversation.item.added").await?;
    let mixed = speech(
        &mut client,
        "interleaved",
        SpeechExpectation::InterleavedQuotas,
    )
    .await?;
    eprintln!(
        "actual native /v1/realtime PCM samples: text-conditioned={text_conditioned}, audio-conditioned={audio_conditioned}, interleaved={mixed}"
    );
    client.close(None).await?;
    drop(client);
    server.abort();
    let _ = server.await;
    Ok(())
}
