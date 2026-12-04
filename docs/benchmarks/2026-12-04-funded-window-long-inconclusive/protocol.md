# One fixed longer follow-up: preparation only

No follow-up build, inference, qualification or timing has run. This document
predeclares one new study; it does not replace or relabel the completed short
study. Keep its raw data, metadata-only failed qualification receipt, corrected
qualification receipt, all three timing cohorts, inconclusive analysis and
independent audit unchanged.

The short study used three complete A/B/A warm-up rounds (roughly 0.06 seconds
of work near the observed 7 ms call duration) and ten timed A/B/A iterations
(roughly 0.21 seconds per process). Its frozen controls failed: maximum A/A–B/B
drift 8.97% and Fresh movement 6.27%, above 5%; the 16.61% median primary gain
also did not exceed twice maximum same-arm drift. Wall and process CPU moved,
so neither thermal, core migration, cohost contention nor GPU waiting is
established as the cause. Longer fixed work is motivated by the short warm and
sample windows and failed controls, not permission to select favorable signs.

## Unchanged experiment

Use exactly the two already pinned opt3 release executables, the identical common
harness, production CPU implementations and canonical MLX177/SDK. No rebuild,
production toggle, source change, new placement policy, model change, tolerance
change or changed arena capacity is part of this study. The original source pair
is `/tmp/nxrt-funded-window-release-source-pair-20261204-r1.json`, SHA256
413f73bc68ae834add4d738bbf10be871b6b2ff5607c7b1b34cec4adc4be5600.
The benchmark source SHA remains
6f170b1f322cc9c64125160f38019856a3f47c2c60e43e5e1161c6296deea8fc.
Baseline production e16574a180f8c09ce8ffbd8c8e6edea8e0cad8a6 and candidate
53c5371d4c48a835af31e7496ff525b943c8640e are unchanged.

Keep N64/H1024/I16, owner same, eligible expert1, explicit forcing coefficients,
64 MiB per native arena, exact six external banks/model, thread environment,
independent standard oracle, zero negative control, dynamic serialized Routed
model and Step-to-original-Host-pool semantics. Four cells remain Fresh sparse
MLX prime0, retained sparse MLX prime512, retained dense MLX prime512, retained
sparse CPU prime512. Only X changes in A/B/A. No new resource API or per-expert
accounting is introduced.

## Count-only change, frozen before follow-up data

Both qualification and timing use **warmup=100 complete A/B/A rounds and
iterations=100**. The measured shape, clustered warm-up, preprime route warm-up,
optional real prime and first-postprime sequence remain identical. Each process
has 300 warm-up calls and 300 measured calls (the latter absent as performance
samples in qualification-only mode). Including fixed preparation calls gives
608 actual Session runs for Fresh and 609 for each retained qualification.
Do not extend or shorten warm-up dynamically. Do not stop when a favorable
latency, CPU/wall ratio, thermal reading or null-control result appears.

Run eight new independent `--qualification-only --trace` processes with these
exact new settings. Old 10/3 qualifications cannot certify 100/100 settings.
Native traces and Root Full are confined to these independent qualification
processes; their durations remain non-performance evidence. Timing processes
use explicit Noop, no Root or native trace, and report only synchronous
Session.run wall/process CPU samples. Native compute during timing remains
unobserved, never recorded as zero.

After all eight qualifications pass, run exactly three whole cohorts and 30
fresh timing processes: primary ABBA, BAAB, ABBA, and each control AB, BA, AB.
No subset substitution, extra fourth cohort or retry-until-favorable policy is
allowed. The independent cohort remains the sampling unit; equally weight
process medians, repeated same-arm processes and both variants as before.

## Identical acceptance and stopping rules

Retain the original 2% minimum effect, 5% A/A–B/B and Fresh drift limits, 5%
dense/CPU regression limit and effect greater than twice maximum same-arm drift.
All six cohort/variant primary directions must improve. Fresh at least half the
positive primary gain still makes attribution inconclusive. These engineering
gates are not statistical significance or a general model-performance claim.
Keep all raw positive, null, negative and incomplete results.

If controls fail again, **stop this repeat sequence**. Record inconclusive and
investigate host/core/thermal/workload state separately with its own design;
do not automatically launch another study, relax gates or tune the fixture.
An infrastructure or disk/time guard stop is incomplete, never a favorable
subset; any further action requires a new explicit review, not automatic retry.

## Original guards and upfront feasibility estimate

All heavy execution remains unapproved at preparation time. When approved,
each eight-child qualification group and each ten-child timing cohort inherits
the original whole-group host lock inode350964014. No new private lock, peer
messages, build or artifact restoration is needed. Preserve frozen worktrees,
EXEs0555, DLL/SDK/header images and raw evidence. Use floor3.5GiB,
whole-group growth512MiB, each output/log64MiB, and original 32MiB logical /
64MiB physical archive limits if later closed-static work is necessary (none is
planned here).

Based only on the completed short qualification file sizes, linear scaling to
608/609 runs projects 62,135,046 bytes for all eight result/Root/native/log sets;
a conservative 2x planning allowance is 124,270,093 bytes, below512MiB. The
largest projected individual file is 4,396,993 bytes (2x 8,793,986), below64MiB.
This is a feasibility estimate, not a guaranteed bound. Actual guards remain
unchanged and stop on excess. Receipt/pin overhead and transient real fixture
files still consume the same whole-group growth allowance.

Short-study Root trace counts project fewer than25,000 events in any one new
qualification, well below the existing1,000,000-event MemoryCollector capacity.
No capacity changes are permitted; the actual benchmark still rejects any
dropped event.

At the old roughly 7 ms call duration, 600 steady calls are roughly4.2 seconds
per process; 2x is8.4 seconds before setup, not a timing prediction or new
result. Using the worst actual old warm call13,411,750ns instead yields roughly8.17s
for609 calls; 2x plus the worst old whole-process2.045s is below18.4s. This
conservative planning calculation still is not a guaranteed runtime bound.
Existing per-child qualification timeout300s and timing timeout60s are
unchanged. The qualification estimate uses observer-heavy file sizes only;
no Full-trace duration enters a speed comparison. Recheck free disk and all
pins immediately before any approved execution. Never raise a guard to fit.

This protocol supersedes only the short-study count requirement for this new
study; all unchanged semantics come from the original protocol and its addendum.
The new analyzer pins this protocol plus the unchanged original addendum; it
must not accept the short study under the new count contract or vice versa.
