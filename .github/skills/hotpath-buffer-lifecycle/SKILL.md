---
name: "hotpath-buffer-lifecycle"
description: "Prevent silent UMA pool misses, page-fault stalls, and lost in-place KV aliasing on decode and speculative hot paths"
domain: "performance"
confidence: "high"
source: "earned (Qwen4 Metal speculative verify rollback, #3474 / #3480)"
---

# Hot-path buffer lifecycle discipline

## Context

Load this skill whenever you add or modify:
- `NativeDecodeSession` output/state fields (`crates/nxrt-engine/src/native_decode/`)
- `shared_state_pool` pooled output buffers or UMA / plugin shared allocations
- Speculative decoding verify traces, rollback, or sidecar KV caches
- Fixed-capacity KV `StateGroup` declarations in `nxrt-mobius`

None of these bugs fail correctness tests or raise errors. Every one of them
**silently falls off the fast path**, turning an `11–25 ms` Metal/UMA step into
a `70–100 ms` stall through hidden reallocations, page faults, or full-KV copies.

## The four real incidents

### 1. Retained `StepTransient` tensor starves the 1-slot output pool (#3474)

`shared_state_pool` recycles fixed-shape UMA output buffers per output port
slot **only when the last `Tensor`/`Arc` drops**. Storing `verify_gdn_trajectory.*`
in `self.last_verify_traces` and leaving it alive across a full-accept step
meant the next `run_with_shared_state` missed every slot, silently reallocating
**420 MiB** of fresh UMA memory and triggering a **+55 ms** Apple Paravirtual
Metal page-fault storm.

**Invariant:** Every pooled output is classified as
`SlotLifetime::PersistentState` (carried in `self.past`),
`SlotLifetime::CallerOwned` (returned zero-copy to the caller such as FP32
`logits` / `LogitsBatch`, which chunked prefill may legitimately hold across
chunks and which still recycles opportunistically on drop), or
`SlotLifetime::StepTransient` (session-internal ephemeral per-step scratch such
as `verify_gdn_trajectory.*`). Every `StepTransient` field on
`NativeDecodeSession` MUST be cleared in the single centralized
`NativeDecodeSession::release_step_transient_buffers()` before entering
`run_with_shared_state`, where
`shared_state_pool::verify_transient_buffers_released(pool)` enforces zero live
transient leases (failing loudly in tests/debug builds with the exact leaked
port name).

### 2. Replacing pooled UMA state instead of writing in-place (#3474)

During partial-accept speculative rollback (`try_commit_verify_traces`), creating
fresh `Tensor` allocations for the rolled-back GDN/conv states and swapping
them into `self.past` triggered a **+55 ms** Metal page-fault stall on every
partial-accept step.

**Invariant:** Mutate existing pooled UMA buffers in place via
`unique_host_bytes_mut()` whenever shape/dtype match and `Arc::strong_count == 1`.
Pre-fault every newly allocated pooled UMA buffer once at creation
(`ptr::write_bytes(..., 0, bytes)`).

### 3. Cloning fixed-KV `Arc` breaks `in_place_kv` exclusivity (#3474)

`FixedKvAppend` only aliases a fixed-capacity KV buffer in place when its
`Arc` has `strong_count == 1 && weak_count == 0`. Snapshotting fixed KV by
cloning its `Arc` bumped `strong_count` to 2, silently dropping `shared_inputs`
from `81` to `0` and forcing full-KV host copies on every decode step.

**Invariant:** Never retain a second `Arc` handle to an in-place fixed-KV
buffer across a forward. Record `(name, ptr_identity)` in `in_place_kv` and
rewind dirty tail rows `[target_len .. dirty_rows]` in place.

### 4. Inheriting default `StateAliasing::Forbidden` on fixed KV (#3480)

`HybridMtpTask` created a `StateKind::FullAttention` `PortMode::Fixed` KV group
without setting `cache.aliasing = StateAliasing::Permitted`. It silently
inherited `StateAliasing::Forbidden`, disabling `single_slot_alias` and causing
an **8.75 MiB** KV copy (`shared_inputs = 0`) on every MTP draft step.

**Invariant:** Every fixed-capacity `StateKind::FullAttention` KV group in
`nxrt-mobius` MUST explicitly set `StateAliasing::Permitted` (or
`Required`), or carry a `// aliasing-forbidden: <reason>` comment explaining
why aliasing is genuinely unsound.

## Programmatic enforcement (do not bypass)

1. **Runtime / test invariant (`shared_state_pool.rs`)**:
   - `SlotLifetime::{PersistentState, CallerOwned, StepTransient}` separates
     persistent `self.past` state, caller-owned outputs (e.g. `LogitsBatch`),
     and session-internal transient scratch, tracking live `StepTransient`
     leases per output port.
   - `verify_transient_buffers_released(pool)?` runs at the top of
     `run_with_shared_state` and fails in tests/debug if any `StepTransient`
     buffer was not dropped.
2. **CI static source-contract check (`.github/scripts/verify_hotpath_invariants.py`)**:
   - Runs in `.github/workflows/ci.yml` (`--self-test --source-scan`).
   - Enforces `release_step_transient_buffers()` before every
     `run_with_shared_state`, `verify_transient_buffers_released` before
     `Buffer::acquire`, UMA pre-faulting, explicit `StateAliasing` on fixed KV
     groups, and no swallowed `snapshot_recurrent_state()` errors.

## Bring up a draft on the full target path

- Check the vocabulary in both directions. A draft can propose an ID that the
  target must embed before verification can reject it. Matched hidden widths
  and a successfully loaded draft graph are not enough.
- Follow the target hidden row through prefill, proposal, verification and
  refresh. Batch verification needs prefix-equivalent target semantics and
  either step traces or an exact restorable boundary with accepted-token
  replay. Don't require traces when replay is valid, or advertise a proposer
  whose runtime gate will never run it.
- Compare greedy output with speculation disabled on the same weights and
  capture actual proposed/accepted counts. Check a partial acceptance too;
  passing only the full-accept case misses both rollback and refresh.

## Pre-merge checklist for hot-path PRs

```sh
python3 .github/scripts/verify_hotpath_invariants.py --self-test --source-scan
cargo test --locked --release -p nxrt-engine --lib shared_state_pool
```

When profiling on Drift Metal (`NXRT_DRIFT_METAL_TIMING=1`), verify the
deterministic counters before trusting wall-clock:
- `shared_inputs` / `shared_outputs` stay constant across steady-state steps
- `in_copies=0/0` (or only tiny step-input tensors, never multi-MiB KV)
- `staging_allocations=0/0` and zero pool-miss spikes after full or partial accept

For macOS desktop responsiveness (avoiding runtime `MTLCompilerService` JIT
hitches, WindowServer stalls, and greedy-only WebUI fallbacks), also follow
[`.agents/skills/drift-metal-profiling/SKILL.md`](../../../.agents/skills/drift-metal-profiling/SKILL.md#desktop--interactive-responsiveness-preventing-system-level-hitches).
