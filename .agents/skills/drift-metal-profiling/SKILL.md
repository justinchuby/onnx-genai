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
