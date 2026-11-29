# Withdrawn workspace layout comparison on Apple M1 Max

**The implementation comparison published with #2907 is invalid.** The candidate
`workspace_loan` artifact was `fresh=true`, and both arms have the same executable
SHA. Selected libraries were rebuilt, but Cargo reused the benchmark executable.
The candidate source was not established as the code that ran. Earlier wording
that this cohort resolved no benefit from the candidate is withdrawn.

[The identity audit](invalidation.json) records the exact evidence from the
preserved compiler JSONL and receipt. Both labels use binary SHA
`97b9b1362c2d05a5fe80789bc0b3723352093f79f65fd762dea4ecef723fa6b4`.
Library `fresh=false` checks alone were insufficient on the shared target.

## Decision and scope

Keep the standard production `Layout::extend` loop. The proposed shortcuts have
no valid performance comparison here; keeping the simpler implementation is not
a measured rejection of their performance. No production shortcut was merged.
The independent correctness tests and candidate CPU tests remain valid: six
layout tests, 2419 CPU tests passed with 26 existing ignored. These do not rescue
the performance experiment.

All 1560 formal CPU/wall rows, 16 process records, smoke output, source snapshots,
reconstruction patches, compiler records and host snapshots remain intact for
forensics. They are mislabeled same-binary observations, not two-implementation
measurements. Scalar/repetition checks cannot detect this provenance error.

## Machine-readable correction

[receipt.json](receipt.json) and [analysis.json](analysis.json) now explicitly
mark `comparison_valid=false`. The former numerical computation is retained
under `invalid_historical_analysis` in [analysis.withdrawn.json](analysis.withdrawn.json),
not as a current result set. [summary.txt](summary.txt) is marked withdrawn.
The analyzer exits 2 with an actionable invalid-comparison message rather than
regenerating misleading implementation effects.

The archived candidate source still documents the unadopted two identity cases,
including their empty-region padding/alignment conditions. The final production
constructor retained the standard loop. Boundary differential tests protect all
offsets and the first overflow region independently of this withdrawn timing.

## Future reproduction

[run_study.py](run_study.py) now also invalidates the benchmark's own tiny
fingerprint checksum and requires its artifact to be `fresh=false` with the
expected worktree source path. It refuses identical executable identities until
a caller establishes actual generated-code identity. It writes to a new output
path rather than overwriting this withdrawn cohort. Adjust worktrees, SDK and
prerequisite-validation paths before use; hold the stable shared-host flock
across builds, smoke and the complete new cohort. No corrected layout timing is
claimed in this artifact.

This historical cohort was collected on Apple M1 Max, macOS 27.0.1 with one
requested Rayon/decode/BLAS thread. It supplies no model/GPU/NUMA/contention or
pressure result, and its control checks never established an isolated host.
