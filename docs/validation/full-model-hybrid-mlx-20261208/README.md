# Original-model hybrid expert qualification

The candidate is current nxrt main with upstream MLX #190, on this M1 Max with
32 GiB unified memory. Run a fresh Native CPU process followed by a fresh
HybridExperts process from the same frozen probe binary. ORT points to a missing
library. Verify all three original GGUF members against the retained download
receipt before each phase. No rewritten model or copied weight payload is used.

Model source: ggml-org/Qwen4-35B-A3B-GGUF, revision
06c1bf24df22f0045948928730f4ac8169a81f30. Original Q4_K_M members, prompt
100/200/300, context ceiling 32, teacher-forced next token 300. One warm-up and
one measured repeat, each prefill plus one decode. All four complete f32 logits
rows must be finite, have matching widths and greedy tokens, and satisfy
abs(candidate-reference) <= 0.0002 * (1 + abs(reference)).

Explicit hybrid settings: plugin mlx / device metal, 8 MiB encoded cache **per
exporting operation**, CPU miss share 0.5, maximum cached batch rows 8. Host
arenas: 1536 MiB Weights, 128 MiB SessionWorkspace, 512 MiB StepWorkspace. These
are one diagnostic candidate, not portable defaults or a total device-memory
ceiling. Historical CPU metadata describes 256-expert Q4_K banks with
150994944 encoded bytes per bank; the actual current plan remains authoritative.

Other supported graph partitions remain on CPU (no --hybrid-graph). The explicit
MLX free-buffer cache target is 512 MiB; an invalid environment cache setting
checks that the cold session option is actually forwarded to the expert target.
Trace records must establish actual target Compute calls and source/cache use;
a CPU-only run does not qualify as hybrid target execution.

Hold the existing shared Darwin host lock, never replace its file. Run phases
serially. Stop a phase if free headroom falls below 8%, pressure is critical or
unknown, warning pressure lasts 30 seconds, forward phase duration reaches
600 seconds, or disk headroom falls below 8 GiB. Retain failures and guards as
evidence; do not silently weaken limits or substitute a smaller fixture.

This is correctness/placement/lifetime qualification with tracing enabled. It
predeclares **no throughput improvement claim**, no free-generation quality
claim, and no proof of bounded physical GPU residency, paging or async overlap.
