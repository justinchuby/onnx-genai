# Current upstream MLX on the original Qwen4 checkpoint

On 2026-12-08, the current nxrt main branch and merged MLX #189 completed a
short teacher-forced run of the original three-part Qwen4-35B-A3B-Q4_K_M GGUF
on Apple M1 Max / **32 GiB** memory. This qualifies current-code full-model
numerical correctness and actual packed-region capture. It is not a throughput
comparison, free-running generation, a hard memory bound or a residency policy.

The probe was freshly compiled with Rust 1.100.1 from base_commit in
manifest.json. Its selected compiler-artifact has fresh=false; the executable
was frozen and hashed before use. All three original model members were reread
and verified against their pinned SHA-256 values. No checkpoint was rewritten.

## Actual placement and execution

The current compiled graph has 11,668 source executable nodes. The plugin admits
11,664 into three partitions containing 22, 3 and 11,639 source nodes. All 120
GroupedMatMul source nodes occur inside those partitions. Two Mod and two
pkg.nxrt._private::DequantizePackedGather nodes remain on CPU. The probe's explicit
Plugin placement permits this remainder; this is **not all-GPU execution**. The
trace rounds claim_pct to 100.0, so use the exact node counts instead.

The plan-only phase and actual-forward phase have identical operators, retained
partition source, prompt IDs and context ceiling. The source includes 423 packed
DequantizePacked nodes. Runtime regional events include 892 packed-region
applications, of which 446 are HITs, and 1,692 tagged packed-member occurrences
across four forwards. The packed tag includes ordinary MatMul as well as grouped
projections; it does not identify each individual source GroupedMatMul. Every
regional event has an empty decline reason. Overall cache events are 762 MISS,
702 RETRACE and 1,584 HIT. This establishes actual internal capture/reuse on the
real model, not one whole-model capture or one GPU kernel.

## Complete numerical comparison

Fresh CPU and plugin processes each use prompt IDs [100, 200, 300], then consume
the teacher-forced ID 300 for one cached decode. One warmup and one repeated run
produce four complete vocabulary rows per backend. Every one of the 248,320
values per row is finite, nontrivial and checked with tolerance
`abs(plugin - cpu) <= 0.0002 * (1 + abs(cpu))`.

| Run | Step | Context length | Argmax, both backends | Maximum absolute error |
| --- | --- | --- | --- | --- |
| 0 | Prefill | 3 | 74 | 0.00003337860107421875 |
| 0 | Decode | 4 | 220 | 0.00004374980926513672 |
| 1 | Prefill | 3 | 74 | 0.00003337860107421875 |
| 1 | Decode | 4 | 220 | 0.00004374980926513672 |

No value exceeds tolerance. The fresh CPU rows also match the retained R5 CPU
rows byte-for-byte (historical-cpu-check.json). That is an additional historical
binding, not a newly executed independent implementation. Complete raw outputs
are stored once per SHA in logits/, with all eight row paths mapped in
logits-index.json. The probe itself checks repeated outputs and cache lengths.

## Memory observations and limits

Every phase holds the shared Darwin lock. The controller samples libproc gauges
and I/O counters, minimum free percentage and the OS pressure level. It stops
on critical pressure, less than 8% free, a continuously observed warning for
30 seconds, insufficient disk headroom or the time limit. These are external
qualification guards, not production device-capacity admission or safe OOM replay.

Plugin execution completed with 107 normal-pressure samples, one warning sample,
and minimum observed free percentage 13%. Maximum **observed** process footprint
was 3,492,325,104 bytes and RSS 19,378,749,440 bytes. These are sampled, different
OS gauges; neither is a bound on total GPU residency or all backing. The explicit
48 GiB Host allowance admits conservative file backing and is not a claim that
the 32 GiB machine has 48 GiB physical RAM.

Trace records 878 successful immutable import views and 878 distinct exact
(source identity, offset, extent, dtype, shape) keys, totalling 20,671,042,048
reported view bytes. These are imported view extents, not unique physical bytes
or a device-residency measurement. It also reports 265,012,352 managed-wrap bytes
and 273,405,120 full-copyout bytes across the four forwards. No per-expert quota
or new inference accounting was added by this qualification.

The existing [small-fixture latency study](../whole-moe-capture-latency-20261208/README.md)
remains unqualified. This short model run uses trace on the plugin and no trace
on CPU, only one repeated run and no timing null; its raw timings must not be
turned into a throughput comparison. Longer contexts, free-running token
sequences, selective paging, explicit coarse device-capacity admission, safe
capacity fallback and asynchronous overlap still need qualification.

## Reproduction and offline verification

Run `python3 verify.py` here to verify archive hashes, reconstruct all eight
output paths, compare complete rows, bind historical CPU hashes, and recompute
summary.json. It needs no model, GPU or private MLX source checkout. Only four
unique raw logit blobs are stored; the archive contains raw plans, traces,
stdout/stderr, receipts and process observations, not model weights or binaries.

For a fresh hardware run, rebuild the exact base probe and MLX revision, verify
the model hashes, and use run.py for the separate plan/cpu/plugin phases. Supply
explicit --probe, --plugin, --model and a fresh --output directory. Inspect the
plan phase before forwarding, then run summarize.py on the parent directory.
Record a new cohort separately; do not replace this one or reuse stale binaries.
