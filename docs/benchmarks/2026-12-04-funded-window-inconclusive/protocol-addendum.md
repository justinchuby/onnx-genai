# Frozen release protocol clarification before real measurements

This addendum supersedes stale design-status, revision, copy and ownership wording in the original r1 proposal. No real timing results have been observed.

Source pair: /tmp/nxrt-funded-window-release-source-pair-20261204-r1.json, SHA256 413f73bc68ae834add4d738bbf10be871b6b2ff5607c7b1b34cec4adc4be5600. Baseline production is e16574a180f8c09ce8ffbd8c8e6edea8e0cad8a6. Candidate is 53c5371d4c48a835af31e7496ff525b943c8640e plus the same four common harness files. Bench SHA256 6f170b1f322cc9c64125160f38019856a3f47c2c60e43e5e1161c6296deea8fc.

Immutable release executables are preserved by same-device atomic rename, not copying, after actual fresh=false artifact validation. Cargo bench profile.test=true is permitted; opt_level=3 and harness=false remain required.

Eight independent qualification-only processes (two implementations times four cells) use --qualification-only --trace, Full Root trace and external native MLX trace. They emit no measurement or transition samples. Their owner2 cold setup includes exact bank/model manifests; physical Live workspace AllocationIdentity and issuer snapshots are recorded in qualification_runs. Timing processes use TraceContext::noop, native trace absent, and link the appropriate independent qualification. Native compute during timing is unobserved, never recorded as zero. Exact physical identity is compared only within a process, never across processes.

The three predeclared cohorts use ABBA, BAAB, ABBA for the primary cell. The other cells reverse pair order across cohorts, totaling 30 timing children. Warm iteration and warmup counts must be frozen in the runner manifest before execution.

Acceptance uses each process median per variant, equally combines repeated same-arm medians within a cohort, and equally weights both variants. Require improvement in all six cohort/variant primary comparisons and median cohort gain greater than max(2%, twice maximum same-arm drift). Same-arm drift is abs(x-y)/max(x,y); above 5% makes the comparison inconclusive. Fresh maximum absolute candidate/baseline movement above 5%, or at least half the positive primary gain, makes attribution inconclusive. Any dense or CPU cohort/variant regression above 5% means default_not_accepted. These are engineering gates, not statistical significance or universal performance claims. Preserve negative, null and incomplete results. Do not tune gates or rerun for favorable signs.

Whole-Session synchronous wall and host process CPU remain the measured quantities. Separate qualification native compute/eval proves actual work only. No GPU time, hard RSS, generic cost coefficients, or broad model-performance claim follows from this toy geometry.
