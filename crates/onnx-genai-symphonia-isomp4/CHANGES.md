# Local changes from symphonia-format-isomp4 0.6.1

- Preserve upstream source headers/license and package the exact original archive.
- Apply the repository rustfmt style to copied Rust source; the immutable archive
  and per-file receipts preserve the original formatting for provenance comparison.
- Convert bounded dOps BE fields into canonical version-1 LE OpusHead.
- Parse only the first edit descriptor into fixed storage, validating the declared
  table size without an entry-count-controlled allocation. Legacy codecs still
  ignore edits; only the selected Opus track enforces the new one-edit profile.
- Record composition-offset presence without changing legacy packet semantics.
- Admit complete nonfragmented default Opus tracks with one positive unit-rate
  sample-exact edit; validate explicit clocks, channels and sample tables.
- Validate packet TOC/timing and normalize start/end trims, with exact EOF checks.
  Reject random access until an actual pre-roll implementation exists.
- Add explicit independent encoded-packet quota and owned delivery; reserve before
  allocation/cursor mutation, retain permit with original backing, and skip unused
  track payloads on the budgeted default-audio path.
- Add source staging, provenance/distribution verification and actual-container tests.

- Keep ordinary unbudgeted FormatReader all-track delivery separate from the
  budgeted default-audio-only entry. Real mixed-track regressions compare exact
  track order before/after source-clock conversion and verify unused oversized
  sample skipping only through the actual budgeted entry. Test stsz mutations
  handle both fixed-size and variable-size sample tables.
- Correct invalid elst-version diagnostics to name elst, not tkhd.

- Idiomatic-only strict-lint cleanup: collapse nested conditions in atom-boundary,
  track frame-count, fragment/mvex and packet-dispatch checks into equivalent
  Rust 2024 let-chains. Evaluation order, budgets and control flow are unchanged.
