# Realtime browser demo

[`index.html`](index.html) is self-contained: no framework, build, CDN or stored
credentials. It connects directly to the native `/v1/realtime` WebSocket.

## Run

1. Start a speech-capable native server. For original LFM3-Omni GGUF sources,
   follow [source setup](../../docs/BARE_GGUF_IMPORT.md#realtime-audio-companion).
   For example, in PowerShell after building the server:

   ```powershell
   cargo build --release -p onnx-genai-server --no-default-features --features native-backend
   .\target\release\onnx-genai-server.exe C:\models\model.gguf `
     --backend native --device cpu --addr 127.0.0.1:8080 --model-id native-omni `
     --mmproj C:\models\mmproj.gguf --hf-config C:\models\config.json `
     --gguf-source-config processor=C:\models\processor_config.json `
     --gguf-source-config audio_codec=C:\models\audio_tokenizer\config.json `
     --gguf-source-config audio_codec_math=C:\models\codec-math.json
   ```

2. From the repository root, serve this directory:

   ```powershell
   python -m http.server 8765 --bind 127.0.0.1 --directory examples\realtime
   ```

3. Open **http://localhost:8765**, expand **Server settings** if the WebSocket URL
   or model needs changing, and click **Connect**. Send text, or **Start talking**,
   speak, tap the microphone again (or **Stop recording**),
   then **Commit audio & respond**. Try “What is two plus two? Answer briefly.”
   Model is the server's `--model-id`, **not** a GGUF path. When using one
   worker, keep only one tab connected; Disconnect releases that worker.

The microphone records up to 30 seconds locally. An AudioWorklet captures mono
floating-point samples; the browser's offline audio renderer resamples them to
16 kHz, then the client sends **raw little-endian PCM16**, base64 encoded, in
ordered `input_audio_buffer.append` events followed by an explicit commit.
It does not send WebM, WAV headers or microphone data before Commit.

Text streams immediately. All response PCM chunks are joined byte-for-byte and
played only after `response.done` with `completed` status (or an explicitly
output-limited `incomplete` response), using the session's
declared output sample rate. This avoids gaps when CPU generation is slower
than realtime. **Stop playback** keeps audio for **Replay**; **Cancel response**
discards it, including any late chunks for that response. Starting another turn
stops old playback. Output slots limit both text tokens and audio frames, not
seconds. The default/maximal allowance is 1024 shared slots: 64 can cut an
ordinary explanatory answer off mid-sentence. The UI identifies explicit
`max_output_tokens` truncation and keeps the valid partial audio replayable.
For older servers that report only a usage counter at the limit, it warns that
natural completion versus truncation is unknown. It never silently continues
in a new assistant turn.

The connection badge stays visible independently of generation/playback state.
The response panel counts actual received text characters and buffered PCM
duration at the negotiated output rate. Generation progress is indeterminate
because the final response length is unknown; playback shows elapsed/total
seconds. New turns, cancellation and disconnect reset the buffer indicators.
Timing distinguishes submission-to-input-acknowledgement, first text fragment,
first complete word, first PCM, and response-processing/total time. These include
transport and orchestration; they are **not isolated prefill measurements**.
The first-word marker requires a lexical word followed by whitespace or terminal
punctuation, not merely a token fragment or response end. Undelimited output
leaves this marker unavailable. Audio playback deliberately waits until generation ends;
this buffering wait is not a cache reload or time to first generated PCM.

Successive text and recorded-audio turns use the **same WebSocket/model session**.
The chronological transcript keeps each user message and assistant response,
with per-turn audio replay; audio inputs are labeled as recordings, not invented
transcriptions. **New conversation** or Disconnect clears local history and ends
server context. Click Connect to begin again. The demo retains up to 20 turns
and 32 MiB of decoded history audio; older replay buffers are explicitly marked
as released if the audio limit is reached. Local form, microphone-permission and
playback errors do not reset a healthy model conversation.
The native original-GGUF workflow retains backbone KV/recurrent state on ordinary
new turns; it submits only the new input and trained framing, not the transcript
again. It resets input encoder state per utterance and synthesis state per reply.
An explicit new conversation starts a fresh model context.

The voice-first input layout takes general interaction inspiration from
[LiquidAI's WebGPU demo](https://huggingface.co/spaces/LiquidAI/LFM3-Omni-2B-WebGPU),
with original styling and no copied assets or model-loader code. Enter sends
the compact message composer; Shift+Enter inserts a newline. Space is never
intercepted for microphone capture. **Hide conversation** only hides the
transcript; it does not reset context or stop receiving replies.

## Limitations and troubleshooting

- Use localhost HTTP or HTTPS for microphone access, and allow the browser's
  microphone permission. HTTPS pages require a `wss://` endpoint. Check the
  browser's input-device selection if a recording is silent.
- The default is **loopback-only, unauthenticated local development**. Browser
  WebSockets cannot set `Authorization` headers; this demo does not put API keys
  in URLs, subprotocols or storage. For a protected remote deployment, use an
  appropriately authenticated same-origin proxy instead. Do not expose an
  unauthenticated model server publicly.
- A failed WebSocket handshake hides the HTTP error from JavaScript. Check the
  server logs, URL/model and firewall, then reconnect. Disconnecting also resets
  the model conversation. Server/protocol errors close the client connection
  rather than risk continuing with mismatched state.
- If autoplay is blocked, click **Replay**. Generation and playback states are
  separate; buffering may take several seconds. The client caps buffered output
  at 120 seconds. No voice/language/tool or full-duplex UI is implied.
- Disconnect and page navigation release microphone tracks, WebSocket and audio
  contexts. Browser permissions are managed by the browser, not this file.

## Focused browser tests

Optional Python Playwright tests use a real Chromium audio engine and a mocked
WebSocket, without a model download:

```powershell
python -m pip install playwright
python -m playwright install chromium
python examples\realtime\test_demo.py
```

Set `REALTIME_DEMO_BROWSER` to an existing Chromium/Edge executable to avoid a
browser download. Tests exercise PCM encoding/chunk joins, declared-rate playback,
response cancellation and stale events, text/error handling, microphone
start/stop/commit with a synthetic browser input device, and resource cleanup.
They also cover same-socket multi-turn history/replay, generation/playback
indicators, recoverable form/permission/playback errors, connection races,
snapshotted response options and bounded history audio eviction.
They cover limited-response audio retention, exact-boundary natural completion,
legacy stop-reason ambiguity and observable latency accounting.
Composer keyboard/IME behavior, microphone toggle state and transcript visibility
are exercised without using the model worker.
Synthetic-device testing is not a physical microphone or listening-quality test.
