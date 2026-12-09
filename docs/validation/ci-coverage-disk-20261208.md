# Coverage runner disk failure, 2026-12-08

PR #3166 run [48124821507, Linux coverage job 147685139980](https://github.com/justinchuby/onnx-genai/actions/runs/48124821507/job/147685139980)
failed at head `affea15003e9824d308abe8efe8b02a4e2ef2eb7`.
The check annotation reports:

```text
System.IO.IOException: No space left on device :
'/home/runner/actions-runner/cached/2.338.2/_diag/Worker_20261208-175955-utc.log'
```

The worker failed while writing its own diagnostic log. The job metadata leaves
“Test cross-platform offline crates with coverage” in progress and later steps
pending even though the job concluded failure. The raw job-log endpoint returned
`BlobNotFound`; this evidence does not identify a failing Rust test, crate, or
individual disk consumer. No test regression is inferred from this failure.

## Bounded configuration change

The coverage job previously omitted the disk settings already used by the Fast,
Rust quality and CLI/ORT lanes. Set `CARGO_INCREMENTAL=0`,
`CARGO_PROFILE_DEV_DEBUG=1` and `CARGO_PROFILE_TEST_DEBUG=1`: retain line tables
without full variable debug information. Namespace both the coverage cache key
and restore prefix as `coverage-line-tables-v1` so old full-debug target contexts
are not restored into the new profile. No files or historical artifacts are
deleted by this change.

The pinned [cargo-llvm-cov v0.8.7 environment setup](https://github.com/taiki-e/cargo-llvm-cov/blob/v0.8.7/src/main.rs)
adds `-C instrument-coverage` and does not replace these Cargo debug settings.
The existing coverage command, package census, test filters, platform matrix,
warning policy, Codecov output and upload remain unchanged. No tests are ignored
or removed, and instrumentation is not disabled.

## Verification and limits

Workflow/schema check `actionlint -shellcheck= .github/workflows/ci.yml` passed,
as did the package gate commands `verify`, `verify-workflow-integrity`, and
`verify-required-tier`. Full actionlint reports the same 12 existing ShellCheck
diagnostics as the unchanged HEAD workflow; this patch adds none.
No Rust build or coverage execution was performed for this configuration change.

The worker annotation proves disk exhaustion, but no disk inventory survived to
quantify debug files versus other consumers. These settings reduce a concrete
avoidable storage source and prevent reuse of the old profile; they do not prove
that every future hosted run fits. Hosted coverage remains the acceptance check.
