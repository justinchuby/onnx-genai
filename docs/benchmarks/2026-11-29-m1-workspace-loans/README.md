# CPU workspace checkout and Session retention policy on Apple M1 Max

Measured 2026-11-29 on Apple M1 Max (10 cores), macOS 27.0.1, with one requested
Rayon/decode/BLAS thread. Product runtime base is
`8b774f43c22a1129026cff8f49ac2ce1ac527bcb` (#2902). This change adds measurement
infrastructure; it changes no production allocation or retention policy.

## Results

Single-owner warm provider checkout plus successful return takes about
37–38 ns in these fixtures. Conditional arithmetic for 1,030,000 calls of this
same primitive is about 39 ms; this is not a measurement of the historical
workload or a model-latency claim. Every warm workspace issuer counter stays
unchanged. The existing boxed physical owner and its funded charge survive
return to the pool.

| K×N / provider case | Preborrow refine+compute CPU ns | Refine+loan+compute+return CPU ns | Loan-only CPU ns (process range) | Observed combined delta / own-arm spread ns |
|---|---:|---:|---:|---:|
| 16×4 dense cached | 1055.7 | 1108.4 | 37.5 (36.9–38.8) | +52.7 / 70.5, unresolved |
| 256×64 dense cached | 2221.5 | 2295.4 | 37.7 (37.2–38.7) | +73.9 / 74.3, unresolved |
| 256×64 strided declined | 77972.6 | 77839.6 | 37.8 (37.4–37.9) | −132.9 / 1635.8, unresolved |

All predefined scalar and repeat gates pass. The composite differences remain
smaller than the larger arm's own full process-median spread, so none supports
a percentage attribution or a zero-overhead claim. The declined path attempts
one derived-weight admission per compute call in both arms; it has zero warm
workspace claims and zero issuer releases. Do not expand the workspace-counter
result into a claim that declined-weight execution makes no quota requests.

A separate same-Session diagnostic alternates the existing pinned and returned
lane policies. Both arms include ordinary owned-input `run` and output drop.

| K×N | Pinned CPU ns | Returned CPU ns | Paired returned−pinned CPU ns (process range) | Repeat-noise threshold ns | Attribution |
|---|---:|---:|---:|---:|---|
| 16×4 | 3900.6 | 4016.7 | +107.8 (85.5–145.7) | 75.2 | Qualified for this workload |
| 256×64 | 5544.2 | 5638.4 | +90.1 (60.6–140.0) | 172.8 | Unresolved |

The smallest case shows a measurable whole-policy difference of about 108 ns.
It includes checkout/return and release-boundary bookkeeping; it is not a pure
Mutex or quota-callback cost. Pinned backing stays active and unavailable to
idle pressure reclamation, and pinning skips the ordinary release completion
boundary. No competing memory pressure or device graph is exercised. These
results do not justify enabling pinning by default or establish a percentage
impact for a real model. The normal reclaimable policy is retained.

For context, the first study's ordinary single-node Session totals are about
4013 ns (16×4) and 5618 ns (256×64), including binding, output allocation,
execution and output destruction. Subtracting a provider probe from these
numbers does not isolate Session borrowing.

## Method and invariants

[Provider intervals](provider-intervals/analysis.json) contain 1,080 formal
CPU/wall samples. [Session policy](session-policy/analysis.json) contains 480.
Each uses eight processes with rotations 0/1/1/0/1/0/0/1 and five samples per
case. Tables report medians of process medians and retain all raw ranges in the
analysis files. Each formal window lasts at least 20 ms, checking time only once
per batch; each case prewarms at least 200 ms. No processes or samples are
removed. Smoke output is diagnostic and excluded from formal statistics.

Provider paired windows share one kernel, cached metadata, tensor origins,
constant proofs, governor, workspace pool and physical owner. Live refinement
and compute occur in both timed arms. The control checks out before timing and
returns after timing; the other arm includes successful checkout/return inside
timing. A held control owner is returned before a loan window begins. Cold
calibration discovers the manager's workspace charge; the actual governor
budget is that charge plus either the exact derived dense payload or zero
weight headroom. Original fixture tensors are outside this workspace/derived
budget; this is not complete process or RSS accounting.

Session policy windows share one Session, model, input Tensor, governor and
owner identities. Each policy setter and one settling run occur outside timing.
The ordinary owned-Tensor API avoids the scoped-input path rejected by pinned
execution. Final unpin plus a successful run precedes drop/trim. Full output,
owner identities, actual charges and issuer counters are checked outside every
timing window. Every ledger and manager settles to zero at teardown.

The preserved source README declares control rules before measurement. Scalar
before/after and process-median ranges must stay within 10%; repeat-median
ratios within 5%. Provider attribution additionally requires an effect larger
than both arms' own spread. Session contrasts are calculated per sample as
`(returned1 + returned2 − pinned1 − pinned2) / 2`, then reduced to a process
median and finally an across-process median. This differs from subtracting the
two global arm medians. All process contrasts must agree in sign and exceed
the largest process median absolute A/A or B/B repeat difference. A failed gate
makes the entire case unqualified; it does not select favourable processes.

Build, smoke and all timed processes hold the cooperating host's stable flock.
Boundary process snapshots show no observed foreign build/model CPU activity,
while other processes accumulate roughly 6–7 CPU seconds during each first-study
process interval. This is shared-host evidence with controls, not proof of an
idle or isolated machine. Snapshots retain every PID, parent, CPU counter and
executable-equivalence group; unrelated application names and paths are replaced
by opaque labels. Reanalysis verifies that this redaction changes no results or
control decisions.

## Reproduction and custody

Each directory contains source fingerprints, the exact benchmark source and
protocol, tracked reconstruction patch, compiler JSONL, binary SHA, raw TSVs,
stderr, snapshots and analysis. Apply its tracked patch to the pinned base and
copy its `source/` files to their matching repository paths. The Cargo bench
entry and development-only dependencies are included. Use the exact source
snapshot for that study rather than a later benchmark revision.

Adjust the runner's owned worktree, SDK, shared target, output and prerequisite
validation paths for the host, then invoke it through the stable-lock wrapper.
Do not recreate the cooperating lock file. Forward the wrapper's descriptor to
children. A shared-target dependency metadata mismatch stopped an early build;
a coherent rebuild of the selected workspace libraries fixed it. The first
runner then stopped before timing because its copied executable lacked the
execute bit. The binary hash and source fingerprints were checked before the
included resume runner continued. The reproduction runner preserves file modes.
Neither failure contributed formal timing samples. No shared target directory
was removed.

Run each `analyze.py <artifact-directory>` to regenerate its analysis. Full CPU
and wall observations are separate. The evidence is CPU/single-owner/small
synthetic graphs; it covers no GPU, NUMA, multi-owner contention, memory pressure
or complete-model inference throughput.


## Validation

[Exact validation commands and outputs](validation/final.json) retain the full
host-lock conformance run, environment-document checker, Session all-target
strict Clippy and formatting check. Both default and policy release smoke runs
pass all output, owner, charge, zero-warm-workspace-issuer and teardown guards.
Only benchmark/development dependencies, the shared census parser and this
evidence are changed. No production Rust source or retention default is changed.

[Rebased compatibility validation](validation/rebased.json) reran all 125 host-lock
conformance tests, the environment checker, strict benchmark Clippy and both
release smoke modes on main `8e7ee20480361c0c4b3ced176ced58e9799ba282`
(#2903/#2904 included). These are correctness checks, not replacement timings;
all formal results above retain the measured runtime baseline #2902.
