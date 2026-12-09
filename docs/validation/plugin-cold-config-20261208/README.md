# Native plugin cold session configuration

Native plugins now receive an immutable, validated PluginSessionOptions owner
through ORT's standard HasSessionConfigEntry/GetSessionConfigEntry callbacks
when CreateEp runs. The selected plugin copies and interprets its own settings.
The provider constructor requires this configuration explicitly, and Native
Engine Plugin/HybridExperts devices forward it through decoder, workflow,
external-KV and expert-body paths. Empty options preserve backend defaults.
There is no compatibility constructor. Cached dispatch never queries options;
a lazy cold compile can create another configured EP and read them then.

Capability-only queries and compilation now share factory initialization and
RAII teardown against the same configured image. Creation failure releases the
factory without calling ReleaseEp on null; live EP release precedes factory
release. Native bootstrap supplies a stable actual CPU Host-device identity and
aligned device/metadata arrays, replacing a count of one with null arrays.
It does not enumerate or invent GPU hardware; the explicit plugin must accept
Host binding or manage its own accelerator context.

Configuration values are UTF-8, NUL-free, owned and immutable. Empty/duplicate
keys are rejected. Debug output lists keys without printing values. GetEntry's
size query includes the NUL terminator; undersized buffers report required size
without writing output bytes. The callback's options pointer is only valid
within CreateEp, matching the ORT contract.

## Actual controls and regression checks

Actual M1 Max tests use the rebuilt MLX [#190](https://github.com/onnxruntime/onnxruntime-ep-mlx/pull/190).
The initial probe exposed an existing backend issue: its session compile-off
switch left regional capture active. The upstream fix applies that policy to
all capture families before publishing a plan; default capture is preserved.

Three fresh native test processes verify:

- Explicit compile=0/cache=0 options override a deliberately invalid cache
  environment value. Capability-only Add discovery succeeds and three complete
  MoE runs match the unfused CPU reference, with no regional events.
- Invalid cache configuration fails discovery and session construction with
  strict or CPU-op-fallback policy. A new healthy Add session then returns 4
  from input 2 in the same process.
- Default settings retain MISS/HIT/HIT for a complete 30-node packed MoE region.

Core checks: 242 API tests, 661 Session tests, affected callers including
examples/benches, strict scoped Clippy (`--no-deps`), formatting and Engine's
no-default-feature build pass. Three existing Engine loops were expressed with
equivalent iterators for strict Clippy; their ngram (7), batching (15) and KV
bridge (24) tests pass. Slice bounds checks and absolute owner indices remain.
MLX's own 319 tests and strict Clippy pass in its PR evidence.

## Real model configuration path

A freshly built current Engine probe runs the original Qwen4 checkpoint with
`--plugin-option ep.mlx.cache_limit_bytes 536870912`, while its environment has
an intentionally invalid ONNXRUNTIME_EP_MLX_CACHE_LIMIT_BYTES value. Successful
construction therefore checks Engine-to-plugin propagation and session-option
precedence. A short teacher-forced run produces four complete 248,320-value
rows. All match the pinned current CPU reference within 2e-4*(1+abs(reference)),
with maximum absolute error 4.375e-5 and argmax IDs 74/220. The outputs also match
the preceding archived GPU rows byte-for-byte, so the existing content-addressed
logit blobs are reused rather than duplicated.

The graph still has all 120 GroupedMatMul nodes inside its three device
partitions, with two Mod and two private quantized Gather nodes on CPU. Trace
records 446 packed-region cache hits. The pressure controller observed 83 normal
samples and a minimum free percentage of 13%; this sampling is not a memory bound.

512 MiB is the MLX **free-cache** target. MLX reclaims excess cached buffers on
its next allocation; this is neither a limit on all active arrays nor an expert
placement/residency guarantee. Wired/cache settings are shared process settings
in MLX, persist after session teardown and should be configured consistently
before work begins. No new resource quota API, per-expert grant or automatic
placement was introduced. This is not a latency comparison; inference accounting
paths were not changed.

## Reproduction

Run `python3 verify.py` for offline hashes, non-vacuous test identities, trace
policy, factory diagnostics, complete model logits and argv checks. The raw
model archive excludes binaries and model weights. Its raw outputs are bound by
model-comparison.json to the SHA-addressed blobs in the preceding
[current-model qualification](../current-mlx-full-model-20261208/README.md).

The source_commit and probe-build.json identify the exact common host source
and a freshly compiled executable. run_model.py reproduces the guarded model
phase with explicit binary/model paths and a fresh output directory; keep any
new cohort separately. No CUDA or full ORT wheel is required for these native
checks. General device-capacity admission, selective paging, asynchronous
overlap and full-model performance qualification remain separate work.
