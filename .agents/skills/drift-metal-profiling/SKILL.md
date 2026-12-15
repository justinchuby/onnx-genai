---
name: drift-metal-profiling
description: Compare nxrt Drift and llama.cpp on Metal for the same GGUF, attribute prefill and decode gaps to graph lowering, fusion, kernels, copies, or scheduling, and validate a candidate on the complete model.
---

# Drift Metal profiling

Use this for Drift on macOS, including Apple Silicon virtual machines. Follow the repository [measurement discipline](../../../.github/skills/measurement-discipline/SKILL.md) and start with the [GGUF conformance probes](../../../scripts/gguf_llama_conformance/README.md).

## Establish a matched baseline

- Pin both builds, GGUF shards, GPU placement, context, input tokens, KV dtype, and requested logits rows. Record whether each run requests the full prefill logits or only the last row. On a VM, verify device capabilities and GPU offload from the runtime log. If a local llama.cpp build supports forced BF16 or SIMD-group detection, verify that the actual benchmark subprocess receives the settings. Treat local overrides as build-specific. Check the actual Flash Attention mode and cache dtype in the llama.cpp log. Keep a numerically matched reference for logits validation and record the fastest supported configuration separately.
- Keep model shards outside temporary directories. Serialize GPU benchmarks using the shared Darwin lock already used by [the host benchmark scripts](../../../scripts/bench_cpu_clocks.py). Keep trace collection, compilation, and other GPU runs out of throughput trials.
- Use a warmed fixed-token run for comparisons. A useful starting fixture is prompt `[100, 200, 300]`, teacher token `300`, one warm-up, and three 24-step runs. Report load, prefill, first decode, and steps 3–24 separately, with per-run values and peak RSS. Bracket a candidate with baseline runs and use a shape the change cannot reach as a control when possible.

## Attribute the difference

- Inspect three layers independently: generated ONNX graph, lowered Metal execution plan, and end-to-end timing. Explicit ONNX `Reshape` and `Transpose` nodes may become metadata views, indexed reads, or data movement. A single Drift partition may still issue many GPU dispatches. On llama.cpp, Metal encoder log entries count op anchors after fusion. An anchor may launch multiple kernels.
- For Drift, run a short separate trace with `NXRT_DRIFT_METAL_TIMING=1`. Inspect GPU intervals, encode, wait, submissions, input/output copies, and the backend buffer plan. CPU encoding and GPU execution can overlap. Metal timestamps in a VM sometimes return zero or become noisy when ranges are split. Keep the raw trace and use untraced timings to verify any attribution. Report planned GPU scratch separately from process RSS.
- If latency jumps during decode, line up the per-token output with Drift compilation events. Check whether the growing cache changes the executable signature, even if the plan still has one partition. For fixed-capacity sparse attention, compare logits across the model’s sparsity threshold and record the extra resident state.
- For llama.cpp, use `GGML_METAL_GRAPH_DEBUG=1` and `GGML_METAL_FUSION_DEBUG=2` for a short trace. Compare with `GGML_METAL_FUSION_DISABLE=1` in a separate untraced arm to measure optional Metal fusion. Model graph operators such as Gated DeltaNet and multi-stream residual ops may remain fused under that toggle. Use tensor names and shapes to pair equivalent modules across engines.
- For a scheduler experiment, change only the command-buffer partitioning. The current Drift Metal backend reads `NXRT_DRIFT_METAL_RANGE_TIMING` even with timing disabled. Verify the actual submission count in a separate trace. One large command buffer can remove CPU/GPU overlap and increase latency. Varying buffer size does not isolate dependency barrier cost.
- Prefer an optimization that removes measured work. Check router normalization and selection together, packed weight layout and widening, recurrent state, and temporary tensors on short dependency chains. If a weight arrives as `[N,K]`, express it directly where the operator contract allows, then confirm the lowered plan consumes it in place. A cleaner generated graph can still produce the same dispatch count.

## Validate candidates

- Compare every value in the full vocabulary at each measured checkpoint using [the logits comparator](../../../scripts/compare_checkpoint_logits.py). Check finiteness and argmax. For the existing Drift/Qwen4 comparison, use `atol=rtol=0.0002` unless the task specifies a different contract.
- Recheck with a different prompt length and long greedy feedback. A small prefill rounding change can eventually move MoE routing across a tie even while the generated token is unchanged. Check per-step logits over the entire run. If the arithmetic is intended to match, preserve the relevant reduction order.
- Confirm the expected dispatch or copy actually disappears, and run Metal regression tests plus a strict whole-partition test when changing Drift lowering. Report the observed timing spread and any unverified profiler metric with the result.

## Desktop & interactive responsiveness (preventing system-level hitches)

Real interactive testing via the built-in `/` Llama Chat UI on macOS exposed three system-level UX traps that pure offline greedy CLI benchmarks completely hide:

1. **Cold `mmap` MoE weight demand-paging storms AND runtime `MTLCompilerService` JIT storms freeze the macOS desktop on the first real prompt.**
   - Two traps compound on first-request latency and macOS WindowServer responsiveness:
     - **Cold `mmap` MoE expert page-fault storm (`~3.1 s` freeze!)**: Warming up with identical dummy tokens (`[0, 0, ..., 0]`) routes to only 8 of 256 MoE experts, leaving ~96% of a 22 GB `mmap` GGUF unfaulted on disk. The very first real diverse prompt then simultaneously demand-pages 20+ GB inside a single Metal GPU command buffer, visibly freezing the macOS desktop even when Metal shader compilation takes 0 ms!
     - **Runtime `MTLCompilerService` JIT (`~1.4–4.8 s`)**: Unlike `llama.cpp` (which loads a precompiled static `.metallib` at startup), Drift Metal compiles per-shape shaders via `newLibraryWithSource:` on first encounter of each `S`. Unchunked sidecar prefill (`S=28, 37, 51...` in `Qwen4MtpRunner::prefill` — `~1.4 s` per unseen length) or un-warmed buckets stall CPU+GPU interactively.
   - **Rule:** Never let arbitrary prompt lengths reach Drift Metal specialization caches unchunked (route sidecar prefill through a power-of-two ladder too), and pre-warm `S=1` decode, `SampleLogits`, common short interactive prefill buckets (`32`/`64`; larger buckets such as `128+` remain cold until first use to bound startup time and Metal scratch memory), and active speculative verify/sidecar shapes at server startup using **diverse token IDs spread across the vocabulary** (`Engine::warmup_plugin_pipelines`, opt-out via `ONNX_GENAI_SKIP_WARMUP=1`). On Qwen4-35B-A3B (`ctx=8192`), this cuts first-request cold `S=32` prefill from `~2.54 s → ~1.19 s` (zero Metal JIT compiles) and lifts first-request decode from `12.8 → 96.2 tok/s`.

2. **Monolithic long Metal command buffers starve WindowServer and freeze UI progress.**
   - Submitting a single >150–200 ms Metal command buffer without yielding blocks macOS WindowServer compositing, and running chunked prefill without per-chunk `PromptProgress` leaves WebUI stuck at 0% until the first token arrives.
   - **Rule:** Keep interactive prefill chunked, emit `PromptProgress` (and check `GenerationBoundary::AfterDecoderForward` for mid-prefill cancellation) after every non-final chunk in `NativeDecodeSession`, and never leave `return_progress: true` emitting only `0%` and `100%`.

3. **Benchmark with realistic WebUI stochastic sampling, not only `temperature=0`.**
   - WebUI clients default to stochastic sampling (`temperature=0.8, top_k=40, top_p=0.95, min_p=0.05`). A greedy-only fast path silently drops BOTH device sampling (`SampleLogits`) and speculative decoding on real user chats, turning a `105–140 tok/s` engine into a `70 tok/s` CPU-sampled plain loop.
   - **Rule:** Route portable stochastic sampling through the device `pkg.nxrt._private::SampleLogits` kernel and verify deterministic-draft proposers with lossless Dirac stochastic rejection sampling (`verify_draft_stochastic_f32`). Validate every server optimization with a realistic WebUI stochastic payload (`temperature=0.8, top_k=40, top_p=0.95, min_p=0.05, return_progress=true, stream=true`).

4. **Measure compositor responsiveness directly and respect the Paravirtual Metal `NoCopy` slab residency trap.**
   - Use `scripts/check_metal_ui_responsiveness.py` (an independent-process 120 Hz `MTLRenderPassDescriptor` probe) to verify WindowServer frame latency alongside live inference (`--max-p99-ms` / `--max-frame-ms` budgets).
   - **Paravirtual Metal trap:** Calling mid-graph `[cb waitUntilCompleted]` inside a 32–95 CB split run holding multi-GiB `newBufferWithBytesNoCopy` weight slabs causes Apple Paravirtual Metal (where `[device newResidencySetWithDescriptor]` returns `nil`) to unpin and re-pin every slab per token (`7.6 ms -> 4,078 ms`). Keep `NXRT_DRIFT_METAL_MAX_INFLIGHT=0` by default; rely on closed-loop `NXRT_DRIFT_METAL_TARGET_CB_MS` (default `4.0 ms`), lock-free post-heavy-run `NXRT_DRIFT_METAL_INTER_RUN_YIELD_MS` (default `1.5 ms` for `gpu_ms >= 20 ms`), `madvise(MADV_WILLNEED)` slab prefaulting, persistent `MTLBinaryArchive` (`NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR`), and `MTLResidencySet` on bare-metal macOS 15+.
