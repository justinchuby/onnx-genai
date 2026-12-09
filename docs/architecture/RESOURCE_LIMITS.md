# Resource limits

Resource limits keep requests from exhausting the service. They are coarse engineering guardrails, not a sandbox, exact billing system, or proof of a process-wide RSS or CPU ceiling. Their implementation should remain smaller than the execution behavior they protect.

## Bound the expensive boundaries

At admission, check input bytes, media expansion, item counts, context/output sizes and concurrency before expensive copying or execution. Use existing product limits and admission machinery rather than adding another scheduler.

Keep allocator/governor admission for major tensors, device storage and large workspaces. Estimate other phase peaks conservatively when useful. An admission estimate used for concurrency or preflight must not also reserve the same tensor memory already governed by its allocator. Small objects and ordinary views need no individual credit. Do not traverse or copy complete data solely to improve accounting precision.

Use native fuel/size limits for potentially pathological regex, grammar and template operations. Check cancellation or deadlines at meaningful loop boundaries. Independent operations may use local limits; an exhausted operation must not retry indefinitely by refreshing its fuel. Do not force bytes, tokens and unrelated VM instructions into one work currency, or evenly split a budget across items when this rejects valid uneven workloads.

## Keep controls small

Share cancellation and an optional deadline where needed. Keep module limits local; consumers receive only what they need. A generic execution control must not accumulate models, allocators, caches, budget identities and proof objects. Generic controls do not belong to a regex implementation crate.

Use explicit parameters in our code. Where third-party signatures require a thread-local adapter, scope it to the synchronous call, preserve nesting, and never use it to silently issue another request budget. Do not rely on thread-local state to propagate across threads or async suspension.

Prepare shared immutable programs once for efficiency and consistent semantics. Do not require every consumer to acquire another credit or prove the origin of a budget. Give retained caches simple capacity bounds where needed.

## Separate safety from accounting

Estimates may be approximate; actual buffer lengths, strides, alignment, device/context requirements and accessible extents must remain exact. An oversized reservation does not make a buffer larger.

Preserve the owner that keeps real storage, executable state or asynchronous device work alive. Return pooled storage only after its actual use completes. An accounting lease is not necessarily a storage owner: inspect its responsibility rather than preserving or deleting it by name. Retain checks preventing state restoration into the wrong decoder/provider; remove checks serving only to prove budget identity.

Remove pure accounting output epochs and read leases. If a wrapper also prevents output storage reuse while a reader is alive, express that responsibility through actual ownership, borrowing, copy-on-write or synchronization. Preserve cancellation controls, committed output and atomic publication independently of quota precision. Resource exhaustion remains an error, not a masked candidate, successful EOF or fabricated empty output. Native arena preparation retains the typed admission cause in its error chain along with the selected image, resource class and requested bytes. Opening an image and preparing its backing are distinct failures. An admission refusal does not establish that an arbitrary backend failure is safe to replay; never infer capacity or fallback safety from diagnostic text.

## Simplification and validation

Start with unmerged accounting expansions: per-wrapper credits, repeated budget bindings, duplicate charging and exact shared-fuel APIs. Fold small container overhead into phase estimates when useful. Change all callers together without keeping duplicate pre-release APIs. Review runtime resource interfaces separately from local text/template simplification.

Retain tests for correct ordinary requests, early oversized-input rejection, bounded pathological operations, effective cancellation, safe shared storage and healthy retry after failure. Preserve real state rollback and protocol usage semantics. Allow estimation error and bounded idle caches; exact equality of every ledger or allocation identity after each error is not an acceptance condition.

A successful simplification reduces public interfaces, accounting state and business-layer plumbing. Renaming the same machinery or replacing it with a larger central manager does not meet this principle. Defaults should support ordinary workloads without requiring users to understand internal accounting; choose thresholds using representative workloads rather than inventing precision guarantees.

## ONNX cold loading

`OnnxLoadLimits` applies independently to encoded binary bytes, TextFormat source bytes, aggregate inline tensor payloads, protobuf items, expanded nodes, and nesting depth. Defaults are 2 GiB binary/expanded protobuf bytes, 64 MiB text, 2 GiB inline payloads, 2,000,000 items, 1,000,000 nodes, and depth 64. These are configurable loading guardrails, not allocator accounting or a process RSS guarantee. External mapped weights retain their existing mapping admission and backing owners.

Loader entry points accept the policy explicitly. `SessionBuilder::load_limits` applies the final policy before metadata decoding and execution lowering; `model_bytes(Vec<u8>)` transfers existing ownership instead of copying an unchecked input inside the builder. Engine loads use `EngineConfig::onnx_load_limits` throughout preliminary graph inspection, metadata scans, estimation, component and final session loading. That Engine policy also takes precedence over the ONNX limits in supplied ORT `SessionOptions`. Standalone consumers use their own explicit/default policy. `ModelLoadControl` remains a cancellation capability.

Binary wire admission precedes protobuf allocation, packed fields count their elements, and TextFormat lexical admission precedes parsing. Function expansion checks cumulative clone work before allocation, including nested structural items and typed tensor expansion. Rejected loads do not alter the policy of later healthy loads. These checks do not charge individual runtime views and add no per-token quota operations. Caller-created IR is outside protobuf input-byte admission; its function legalization still uses bounded cold expansion. Prepared GGUF retains its separate source/render limits and existing Native CPU boundary.

## Load-time generation context

`EngineConfig::context_limit` is an optional total generation context ceiling. CLI `generate --max-context N` and server `--ctx-size N` pass it before loading; server zero keeps the source capacity. Per-model presets intersect the selected global ceiling.

Direct GGUF tasks generate actual KV and pooled-state bounds at the smaller of the source capacity and this ceiling. Original weights, model geometry, rotary coefficients and fixed recurrent state are unchanged. Prepared graphs retain their effective capacity and require re-preparation to change it.

Authored ONNX keeps its real fixed buffer extents and physical reservations. The ceiling limits generation requests, including carried conversation tokens, without claiming smaller fixed storage. Interpreted generation requires one declared hosted selection lifecycle to enforce the ceiling; graph-owned generation without that contract refuses before execution. Raw tensor workflow invocation remains an explicit graph operation.

Read-only mapped source size remains conservative backing admission, not measured resident memory. Neither this ceiling nor a Host allowance is a process RSS guarantee.
