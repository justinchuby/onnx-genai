# Official Llama Chat on a separate origin

The source refresh target is the explicit llama.cpp commit
`c8abb2d842ab729f9a5fb819f6348fd0d62518ef` (2026-12-06), including Llama Chat
0.4.0. The vendor `PROVENANCE.json` identifies the actually built assets; changing
this source target alone is not a rebuilt-asset or passing-browser claim. The
previous b12974 (`72a780e6a6b5e64aee96379f67765760003d7948`) receipts remain
historical. The static route inventory independently pins c8abb: 68 source
registrations give 59 method/path contracts, including seven external-harness
exclusions. Matching source pins do not establish complete behavioral parity.

The build uses upstream's official `VITE_PUBLIC_AGENTIC=false` chat-only mode.
Background tools, MCP and agentic execution remain external-harness features;
the backend implements no tool runtime. The transport patch routes actual
chat/control/replay/slot requests through the official server configuration.
It also contains six routing-service tests and four model-load progress tests.
Projector `mmproj_model` remains a valid progress phase; only an obsolete bare
stage notification was removed upstream. Source/unit/build checks require
separate actual Native browser/server acceptance.

The application reads its upstream `config.json` before starting. Embedded
assets contain `{}`, so APIs remain on the nxrt server origin. A static host
can supply:

```json
{ "server": "https://api.example" }
```

Use a trusted operator-controlled file on the UI origin. API keys belong in the
official application's login, never in a public configuration file. Configure
the backend's CORS policy for the actual UI origin; use HTTPS for both public
origins to satisfy browser mixed-content rules.

For a checked-in static deployment example, run in separate terminals:

```sh
nxrt serve MODEL --api-key-file /secure/keys.txt --cors-origins http://127.0.0.1:8081
node scripts/llama_chat/standalone-host.mjs http://127.0.0.1:8080 8081
```

The small launcher uses the **unmodified upstream CLI static server**, vendored
with its source hash and license. It answers `config.json` and serves official
assets without HTML injection or a fetch override. Its example accepts an API
origin mounted at `/`; prefix/proxy/TLS deployments require their own acceptance.
Model loading and unloading in the UI require the backend's explicit
`--enable-admin-endpoints` management switch (or an enabled model manager).
The loading browser fixture opts in on its authenticated loopback server.

The browser calls the configured backend directly. Static API requests return
404 or 405; the host never forwards inference, tools or a CORS proxy. Optional
request diagnostics belong to the caller and are off by default.

The upstream snapshot uses `serverUrl` for normal API helpers but still bypasses
it in several direct chat/control/replay/slot fetches. The checked-in
`server-config.patch` connects those calls to the same official configuration.
It does not implement another routing layer or change inference requests.
Default upstream capability-driven plain chat is retained; tool execution stays
with an external harness, and nxrt provides no `/tools` or `/cors-proxy` runtime.
Voice/media URL configuration is not proof that all media modes work.

Refresh assets with `python3 scripts/update_llama_chat.py`; Cargo builds never
run npm or download UI code. Prebuilt distribution import is not supported: each
refresh checks out the exact source, installs locked dependencies, runs the two
patched unit files (six routing-service cases and four loading-progress cases),
and performs a fresh chat-only build. Unit failures stop before any vendor write.
The unit tests and build both set `VITE_PUBLIC_AGENTIC=false`. The update records the upstream revision, routing
patch, npm lockfile, static-server source hash, dependency notices and every
asset hash. Keep these artifacts together.

Validation (browser work runs under the shared workload lock):

```sh
node --test scripts/llama_chat/standalone-host.test.mjs
python3 scripts/update_llama_chat.py --check
node scripts/test_llama_separate_ui.mjs /path/to/playwright/index.mjs \
  /path/to/nxrt /tmp/separate-ui-receipt.json /tmp/separate-ui.png
```

The real Chrome driver loads the official application from its own origin,
observes `config.json` without an integration fetch override, logs in through the API-key UI, discovers
the model/props, renders Native SSE text and cancels an active Native producer.
It uses no inference proxy, page.route interception or test-only fetch override.
It records clean source revision/tree, binary/asset/fixture hashes, actual API
responses and a bounded 512-request static-host observation window; unknown
API traffic or truncated observations fail the run.

The conformance inventory links this driver as `browser_separate_official_ui`,
separately from embedded chat and blank-page CORS tests. A definition or source
inventory is not a passing browser receipt. A successful final receipt requires
all assertions plus `staticUiObservation.unknown: 0` and `dropped: 0`.

Audio attachment acceptance uses the actual official file menu and file chooser:

```sh
node scripts/test_llama_audio_ui.mjs /path/to/playwright/index.mjs \
  /path/to/nxrt /tmp/audio-ui-receipt.json /tmp/audio-ui
```

The three fresh conversations upload WAV silence, MP3 signal and Ogg signal.
WAV/MP3 bytes reach the Native server unchanged; the official application uses
its own AudioContext conversion for Ogg. The driver checks real audio-dependent
model output, displayed SSE text and actual selected-token metrics. It uses the
maintained synthetic audio model, unmodified frontend assets and an explicit
Native CPU worker. History, multiple attachments, live recording, recognition
quality and other model/device/browser combinations require separate acceptance.

Mixed image/audio attachment acceptance has a separate driver:

```sh
node scripts/test_llama_mixed_media_ui.mjs /path/to/playwright/index.mjs \
  /path/to/nxrt /tmp/mixed-ui-receipt.json /tmp/mixed-ui
```

It uses the official multiple-file chooser to upload one original small PNG
and one original WAV/MP3 recording in each of four fresh conversations. The
actual workflow image adapter and audio feature program feed a decoder with
four observable outputs. The driver checks both `/props` modality flags, real
wire bytes, rendered SSE and selected-token metrics. It uses no inference
interception, tool runtime or bias. A source definition is not a passing browser
receipt; media history, multiple attachments of one modality, other devices and
recognition quality remain separate acceptance work.

New reconnect acceptance uses the exact vendored official UI and a real Native
producer, with loopback HTTP faults confined to transport:

```sh
node scripts/test_llama_ui_recovery.mjs /path/to/playwright/index.mjs \
  /path/to/nxrt /tmp/ui-recovery-receipt.json
```

The driver checks actual browser offline/online recovery, byte-offset replay,
exact final text, one generation POST, six no-progress retries with incremental
backoff, terminal real backend 404, and an injected replay-only 410. The 410 case
proves UI response handling, not a production backend 410 path. Every browser
request is recorded before navigation; `/tools`, `/tools/*` and `/cors-proxy`
requests or ledger overflow fail acceptance. A passing receipt is required;
the existence of this driver is not runtime evidence.

The chat-only mode disables built-in browser/MCP tool selection and execution
loops. Upstream retains the trace renderer for existing tool-call conversations,
and ChatService still serializes tool-call history and parses streamed tool-call
deltas. Backend tool definitions and declared model tool-call wire protocols are
separate API features; this UI refresh does not remove them. Source retention is
not a browser acceptance claim for every tool-call presentation.

A separate model-loading browser regression exercises a real Native lazy model:

```sh
node scripts/test_llama_loading_ui.mjs /path/to/playwright/index.mjs \
  /path/to/nxrt /tmp/loading-ui-receipt.json
```

It distinguishes the actual UI pending-load operation from the backend's current
unloaded/loaded registry feed, then checks loaded UI state and a subsequent real
Native completion. It does not fabricate server loading phases or percentages.
The four upstream unit cases separately retain legitimate projector progress.
This source definition requires a passing browser receipt; it is not a browser
pass merely because assets were rebuilt.
