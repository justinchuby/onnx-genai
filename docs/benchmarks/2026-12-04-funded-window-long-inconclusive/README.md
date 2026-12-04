# Longer funded-window followup: inconclusive; study stopped

This was the single predeclared followup to the [short study](../2026-12-04-funded-window-inconclusive/README.md). It also failed the unchanged control gates. **No further repeats are planned under this study, and the production optimization remains not accepted and not included in production.** This commit adds evidence only; it changes no runtime, harness, API, Cargo configuration or prior evidence.

The three primary cohort gains were 13.885%, 14.086% and 15.131%, with all six cohort/variant comparisons positive. Median gain was 14.086%, maximum same-arm AA/BB drift 6.026%, and maximum Fresh movement 7.400%. Both controls exceeded the preregistered 5% limit; Fresh movement also exceeded half the positive primary effect (7.043%). The result is **inconclusive**, `default_acceptance=false`. There was no dense or forcedCPU regression above 5%. These engineering gates do not establish statistical significance or a general speedup. We have not proven a host, thermal, scheduling or device cause for the control movement.

## Fixed followup and scope

The followup changed only the predeclared repetition counts to 100 complete warmupABA rounds and 100 measured warmABA iterations. Geometry, route/owner behavior, independent numerical oracles, forcing policies, source/EXE/MLX/SDK pins, ABBA/BAAB/ABBA order and engineering gates remained fixed. Eight fresh qualification-only processes established actual decisions/fragment histograms and MLX execution. Thirty fresh traceoff measurement processes produced 9,000 correlated samples; independent cohorts, rather than inner samples, remain the sampling unit. No Full/native trace duration enters latency.

Each whole measurement cohort held the original shared lock. A limitation of the preserved historical orchestration is that aggregation ran directly **after** the three cohort locks were released. The timed intervals still held their locks. This fact is not evidence that aggregation caused earlier noise; another workload could have overlapped later analysis. Final packaging, compression and portable audits are serialized on the original lock; an earlier archive-size preparation preceded that scheduling correction. Original scripts and receipts are preserved without rewriting their history.

The stop rule allowed one longer followup, not retries until favorable. Both studies remain published. No third cohort sequence, new inference run, threshold relaxation or production enablement follows from these results.

## Portable audit

From this evidence directory, using standard Python 3.11+:

```sh
python3 scripts/recompute.py
python3 scripts/synthetic_tests.py
```

The first command verifies all three archive/member hashes and independently recomputes the original 30 process medians, cohort effects and controls from raw samples, with the fixed 100/100 contract and unchanged gates. Each archive is limited to 32 MiB expanded and 64 MiB compressed; this is a per-archive bound, not a new raised aggregate cap. The second command runs synthetic analyzer guards using local protocol files. Neither command loads a runtime, builds Rust or executes inference. Their portable scope validates archived arithmetic and bytes, not omitted runtime images or hardware.

`summary.json` selects the original classification/control fields without duplicating raw sample arrays; its SHA/member reference identifies the unchanged full analysis in the archive. `evidence-index.json` maps unchanged original absolute source paths to archive members/SHA/size. Baseline and candidate qualification payloads are separate archives; the third contains timing, new proofs, original scripts and audit receipts. The large shared source patches, build receipts and runtime provenance are linked by SHA to the preserved short-study package rather than duplicated. The original manifest/analysis retain their historical absolute paths. EXEs, DLLs and SDK payload remain omitted, so full runtime provenance cannot be re-executed from this package elsewhere.

Unrelated process inventories are retained only locally and SHA-listed as omitted. Published load context is explicitly filtered aggregate macOS process sampling, not proof of an idle host, GPU utilization or causality. Source numerical checks/actual qualification are evidence of correctness and execution, not GPU timings, residency, hard RSS or generic cost coefficients.
