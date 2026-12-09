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

## Completed result

Both fresh processes completed and exited successfully. All eight complete rows
are 248,320 finite float32 values. Four CPU/hybrid pairs have zero values outside
tolerance; maximum absolute errors are 2.4318695e-5, 3.1948090e-5, 2.5272369e-5
and 3.0994415e-5. Both backends choose 74 for prefill and 220 for decode. Current
CPU rows also match the retained original-model CPU blobs byte-for-byte.

The CPU-primary graph retains 120 private PackedGroupedMatMul nodes and no
whole-graph plugin partitions. The actual MLX trace records 5,244 target Compute
applications. Each has a three-node internal region containing one packed node:
1,866 MISS, 294 RETRACE and 3,084 HIT, all with empty decline reasons. The outer
compute-path counter says eager; these internal region events establish capture
and reuse inside that ordinary path. They do not mean one whole-model capture.
Internal capture hits are not counts of expert-LRU hits or CPU expert routes.
The configured CPU miss share is not a measured CPU expert route count.

There are 2,494 successful immutable imports of 589,824-byte expert source views,
with 2,155 exact source/offset/extent/dtype/shape keys. Their reported byte sum is
1,471,021,056 **cumulative view bytes**, not unique physical bytes or peak memory.
This proves actual original-source import and target execution, not zero copies
everywhere or a bound on all backend caches.

CPU pressure samples are normal (minimum reported free percentage 82%); hybrid
samples are normal (minimum 77%). These sampled OS gauges and the external stop
policy do not establish a hard residency/RSS ceiling. The 48 GiB Host allowance
is conservative backing admission on a 32 GiB machine. The native arena sizes,
per-operation encoded cache and MLX free-buffer cache have distinct purposes.

Raw forward times remain in stdout.jsonl. This hybrid candidate issues thousands
of small target calls; it is not qualified as a faster default. Tracing differs
from CPU and there is only one measured repeat. Batching target work and actual
CPU/GPU overlap remain required follow-ups, along with bounded source residency.

## Reproduction and offline verification

Runtime code is based on runtime_base_commit in manifest.json; only validation
files were added while the probe built. The fixed protocol was pushed before
execution. The frozen executable and selected MLX image are SHA-256-bound to
both phase receipts, and probe-build.json records its actual fresh compiler
artifact. All three original members were reread and SHA-256-verified before
each phase. ONNX Runtime points to a deliberately absent library.

Run run_model.py once with --phase cpu and once with --phase hybrid, supplying
--probe, --plugin, --model (the first original shard) and a fresh --output path.
The model directory must retain its original download-receipt.json. Metal access
and the existing Darwin host lock are required. Model data and binaries are not
embedded. The machine-wide process inventory remains local.

cohort.tar.gz retains plans, stdout/stderr, receipts, process-usage observations
and the full MLX trace. logits-index.json binds all eight rows. The four hybrid
blobs are stored locally; identical fresh CPU output reuses the previously
archived content-addressed CPU blobs. No decoded bank or rewritten checkpoint
is used as a substitute.

Run `python3 docs/validation/full-model-hybrid-mlx-20261208/verify.py` without a
model or device to recheck hashes, receipts, complete vectors and trace claims.
