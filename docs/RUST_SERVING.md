# Build a server with the Rust API

## Share the built-in server's runtime

Use `nxrt-serving` directly or enable the `serving` feature of `nxrt` and
import `nxrt::serving::{ChatMessage, Runtime}`. Build once at startup and
share the runtime across handlers with `Arc`. This example targets the
batch-capable Native CPU fixture.

```rust
use nxrt_serving::{ChatMessage, Runtime};

async fn run(path: &std::path::Path) -> anyhow::Result<()> {
    let runtime = Runtime::builder().model(path).parallel(1).max_batch(2).build().await?;
    let mut stream = runtime.chat(vec![ChatMessage::user("Hello")])
        .max_tokens(4).stream().await?;
    while let Some(delta) = stream.next().await {
        print!("{}", delta?.content);
    }
    runtime.shutdown().await
}
```

Run the [standalone streaming service](../crates/nxrt-serving/examples/chat_server.rs).
It has no dependency on `nxrt-server`. Stop it with Ctrl-C.

```sh
cargo run -p nxrt-serving --example chat_server -- tests/fixtures/tiny-llm
# In a second terminal
curl -N --data-binary 'tok1 tok2' http://127.0.0.1:8080/chat
```

- `parallel` selects owner threads. `max_batch` requests concurrent rows per
  owner. Omit it for a single-row profile. Actual admission depends on model
  and backend capabilities. See [parallel serving](PARALLEL_SERVING.md).
- Choose `chat(...).generate()` for buffered chat, `chat_request(...)` for
  structured inputs, or `generate_on(...)` for raw engine requests.
  Use `.model(id)` and `.session(id)` on chat for routing and session affinity.
- Keep the stream in the response body. Pull deltas as the client reads and
  drop the stream on disconnect to cancel it. The example exposes only
  assistant content. A tool-aware transport can read terminal publications
  after draining the stream. Avoid unbounded forwarding queues.
- Use `Runtime::load_from_specs` for a catalog. Stop accepting work before
  shutdown. The [external consumer tests](../crates/nxrt-serving/tests/runtime.rs)
  cover concurrent requests, limits, stream cancellation and shutdown.

| Layer | Responsibilities |
| --- | --- |
| Application or `nxrt-server` | Listeners, authentication, wire formats, request body limits, status codes, SSE, WebSocket frames and process signals |
| `nxrt-serving` | Model discovery, loading, eviction, workers, admission, sessions and slot storage, cancellation, prompt preparation, tools and reasoning, media operations, adapter and speculative controls, telemetry |
| `nxrt-engine` | Individual turns, token publication, continuous batch steps and backend execution |

## Implement a custom owner loop

Run the [lower-level Axum example](../crates/nxrt/examples/serving.rs) from the workspace root.

```sh
cargo run -p nxrt --example serving -- tests/fixtures/tiny-llm
# In a second terminal
curl --data-binary 'tok1 tok2' http://127.0.0.1:8080/generate
```

The example uses only `nxrt` for inference. It accepts buffered text on loopback,
limits the request body and queue, and cancels work when the reply receiver closes.
For an application outside the workspace, depend on `nxrt`, Axum, Tokio and anyhow.
Axum and Tokio are development dependencies of the example.

## Which layer owns each decision?

| Operation | Public entry point | Application responsibility |
| --- | --- | --- |
| Load once per owner | `Engine::from_dir`, `EngineConfig` | Select resources, build and run the engine on the same thread |
| Buffered text | `Engine::generate` | Map the prompt and result |
| Single turn with admission, session, prepared media or tools | `Engine::serve`, `nxrt::serving::{ServingRequest, ServingCallbacks}` | Route to the owner, serialize turns per session, prepare inputs |
| Streaming | `ServingCallbacks`, `TokenBatchSink`, `TokenBatchPermit` | Provide bounded output capacity and handle disconnects |
| Continuous stateless generation | `Engine::continuous_batch_manager`, `BatchReceiver`, `drive_step` | Route handles, set admission policy, feed new work and cancel abandoned rows |
| Occupancy | `batching_capability()`, `manager.occupancy()` | Report actual rows per step separately from queue depth and throughput |

The runtime uses these engine entry points internally. Choose this layer
when your application supplies its own worker and scheduling policy.

For a buffered turn with cancellation, capture a cheap disconnect probe.

```rust,ignore
use nxrt::serving::{GenerationControl, ServingRequest};

let mut turn = ServingRequest::from(request);
turn.control = GenerationControl::from_cancellation_probe(move || client.is_closed());
let result = engine.serve(turn, Default::default())?;
```

For streaming, set both `token` and `stream`. Eligible Native streams reserve
a permit before committing a batch, then publish to that permit. Other paths
use the token callback. Avoid sending the terminal result's tokens again.
Release the session lease and admission permit before waking a terminal client.
See the [public API tests](../crates/nxrt/tests/serving.rs) for a bounded sink
and retry after reservation failure.

For queued stateless work, set `native_decode_batch` at load time and check
`engine.batching_capability().effective_max_batch(requested)`. The example
chooses immediate solo execution when the queue is empty, so later arrivals
wait for that turn. An application needing immediate backfill can start a
batch with one row on a capable owner.

1. Register each successful `submit` handle before delivering events. Handle
   both immediate submission errors and deferred admission rejection.
2. Call `drive_step` even for immediate completions. It delivers admissions
   before corresponding tokens, advances work and reconciles the final workflow
   emit. Refill free slots between calls. Use `cancel` on disconnect.
3. Stop at `is_idle()`. On a driver error, discard the manager and fail
   outstanding routes. Log errors after terminal delivery without replaying results.

Native CPU slots interleave independent KV histories on one owner. A step can
advance several rows through separate kernel calls. Only a backend with physical
batch support can fuse those forwards. Extra slots consume additional KV memory.
[Parallel serving](PARALLEL_SERVING.md) covers separate engine owners.
For throughput comparisons, match backend, model, owner count, queue policy,
prompt distribution and output delivery mode.

## Runtime health and release telemetry

Use `runtime.health()?` to read a `RuntimeHealthSnapshot` without sending a
worker command or synchronizing a device. Worker and memory observations can
advance independently. Check `ready` for the default model. The built-in
server reports the same decision as `/health.ready` and `/v1/status.healthy`.
Both responses include `runtime_health`. The health aliases retain
`status: "ok"` on HTTP 200, including an empty live catalog with no default
(`ready=false`). A configured lazy default can serve on demand.

| State | Health HTTP | Meaning |
| --- | --- | --- |
| healthy | 200 | Normal operation |
| degraded | 200 | A worker is failed or stopping, or allocations are quarantined |
| recovering | 503 | The default is loading or starting without a healthy owner |
| unhealthy | 503 | Stopping, unresolved device loss, or no viable owner for the loaded default |

Shutdown and unresolved device loss take precedence. The snapshot reports
availability, without reserving a slot or automatically restarting workers.
An unrelated device loss conservatively marks this runtime unhealthy until
the lost mechanism is retired through confirmed context termination.

With `--metrics`, use the following `onnx_genai_` series at `/metrics`.
All are gauges except the two cumulative counters ending in `_total`.
No model, request, or pointer labels are exported by these series.

| Suffix | Interpretation |
| --- | --- |
| `runtime_ready`, `runtime_{healthy,degraded,recovering,unhealthy}` | Readiness and one active health state |
| `worker_failed`, `worker_inflight_requests`, `worker_active_callbacks` | Registered failed owners, queued or active turns, and in-progress owner event deliveries |
| `worker_last_progress_seconds` | Maximum busy owner age since first turn reservation, event delivery completion or turn release. Idle reports zero |
| `memory_pending_release_bytes`, `memory_oldest_pending_release_seconds` | Original allocation sizes and oldest age from release preparation to settlement |
| `memory_quarantined_bytes`, `memory_quarantined_allocations` | Current retained ownership in the binding registry |
| `device_lost_mechanisms`, `device_lost_total` | Outstanding lost mechanisms and cumulative manager invalidations |
| `memory_completion_unknown_total` | Managed releases with unproven stream or DMA completion |

Alert on an increase in either counter or sustained growth in quarantined
bytes. Interpret progress age with workload-specific prefill, decode and
delivery budgets. Long prompts can be healthy without a token callback.
See the [conformance and sanitizer runs](../scripts/conformance/README.md).
