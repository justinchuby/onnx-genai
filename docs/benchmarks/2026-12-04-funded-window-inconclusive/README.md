# Funded expert window: inconclusive, optimization not accepted

The experiment did not establish an attributable performance benefit under its predeclared controls. This change publishes the common benchmark and the negative/inconclusive evidence. It does **not** include the candidate production optimization.

On one Apple M1 Max (32 GiB, macOS 27.0.1), the three primary cohort gains were 13.932%, 16.606%, 19.534%, with all six cohort/variant comparisons positive. However, maximum same-arm AA/BB drift was 8.974% and maximum Fresh movement 6.275%, each above the predeclared 5% limit. The median gain 16.606% also failed the required `> 2 × AAmax` gate 17.947%. Classification is **inconclusive**, `default_acceptance=false`. No dense or forcedCPU control exceeded the 5% regression gate. These are engineering gates, not statistical significance; neither the observed gains nor fragment counts establish a general speedup.

## What was executed

Three independent cohorts used primary ABBA/BAAB/ABBA order, with reversed paired Fresh, dense and forcedCPU controls:30 fresh measurement processes, 10 complete warmABA iterations and 3 complete warmupABA rounds each. Each whole cohort held the original shared lock. Every timed Session used explicit Noop Root tracing and no native MLX trace. Timers enclosed only synchronous `Session.run`, including host output; numerical checks were outside timing. ProcessCPU samples and raw wall nanoseconds are retained separately. Eight independent qualification-only processes used Full Root/native traces and emitted no timing samples. No favorable-only retry or threshold change followed the measurements.

The fixed experimental geometry was N64/H1024/I16, N512 priming when selected, 64MiB per arena class, same mapped owner, fixed sparse/dense routes and input-only ABA variation. Both arms used the same benchmark source and same MLX library/SDK. Both CPU and MLX arms used the dynamic placement branch with expert 1 eligible; forcing coefficients selected nativeCPU or MLX without changing eligibility. This geometry is a bounded experiment, not a model identity or production tuning constant.

Qualification verified real route decisions and fragment histograms: Fresh4×4 in both implementations; retained sparse baseline4×4 versus candidate1×16; dense4×16 both; forcedCPU retained sparse the same histogram difference with targetfalse and native Compute 0. Actual MLX compute/eval was observed only in independent qualification, never assumed zero or measured as GPU time during timing. Production remained unchanged after the result.

## Files and portable audit

From this evidence directory, run with standard Python 3.11+:

```sh
python3 scripts/recompute.py
python3 scripts/synthetic_tests.py
```

`recompute.py` verifies the compressed archive/member index, reads 30 original process results (900 correlated warm samples) and controls, and independently reproduces cohort medians, drift and classification. It does not execute models or need EXEs/MLX/ORT. The 20 synthetic tests include known improvement, null, wrong histograms/metadata/banks, incomplete cohorts, same binary, fake timing compute counts, altered tolerances, missing source integrity and exact2% boundary rejection.

- `analysis.json` is the original unchanged analysis, including raw warm samples and per-process/cohort effects.
- `protocol.md` and `protocol-addendum.md` preserve the preregistered controls/thresholds.
- `raw-evidence.tar.gz` contains original30 results/logs,8 qualification results/Full/native traces, completed receipts, source/artifact proofs, the failed first qualification metadata check and its offline exact-f32 reconciliation, and an independent audit. It also contains both historical tracked source patches against e165 and the four exact common source files. Candidate patch is archival evidence only.
- `evidence-index.json` maps every original absolute source path to archive member/SHA/size and explicitly lists omitted runtime binaries/SDK payload and private unrelated process inventories. Original raw JSON paths/bytes are unchanged. Filtered aggregate load summaries are labeled derived; they are contextual macOS process samples, not idle-host or device-utilization proof.
- `scripts/` preserves the actual measurement/qualification/analyzer/build-input scripts for audit. Except the two portable commands above, they reference original absolute machine paths and are historical procedures, not portable replay commands.

Runtime EXEs, MLX/SDK libraries and SDK payload are deliberately omitted. Their identities and build provenance remain recorded, but this package cannot re-execute full runtime provenance on another computer. The portable arithmetic audit validates only archived bytes and arithmetic; it does not validate omitted binaries, repeat independent numerical execution or authenticate the historical hardware. No physical residency, hard RSS, GPU timing or generic cost coefficient claim follows.

## Source and compile evidence

The measured baseline was exact main e16574a180f8c09ce8ffbd8c8e6edea8e0cad8a6 plus four common harness files. The candidate was 53c5371d4c48a835af31e7496ff525b943c8640e plus the identical four files. Both actual release artifacts were opt3/freshfalse/harnessfalse, with unchanged source proofs and explicit same-device atomic preservation; Cargo's `profile.test=true` is normal for this custom bench. The common bench SHA256 was 6f170b1f322cc9c64125160f38019856a3f47c2c60e43e5e1161c6296deea8fc. Actual source/build receipts, qualification proofs and historical functional Session tests are archived. The f32 metadata correction changed only Python's exact serialized representation check, not the numerical tolerance or runtime source.

This deliverable carries only those four common files and evidence/docs. No candidate dispatch change or candidate-only kernel/Session test is applied. The evidence remains pinned to historical e165 even if this documentation is composed onto a later nonoverlapping main. `delivery-source-relation.json` records that composition and confirms the selected Session/runtime source closure and common file bytes are unchanged; it is source equivalence evidence, not a new build or performance run.
