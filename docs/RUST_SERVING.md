# Build a server with the Rust API

Run the [Axum example](../crates/nxrt/examples/serving.rs) from the workspace root.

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

The bundled server imports these implementations directly from `nxrt-engine`.
The `nxrt` facade re-exports them. Neither client needs to match on the decoder
backend to select the single-turn commit path. The server also uses lower-level
crates for package loading, preprocessing, scheduler and cache administration,
resource accounting and profiling. Its protocol adapters, session leases,
multi-owner routing and specialized audio, image and workflow endpoints remain
separate from this text serving example.

## Owner loop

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
