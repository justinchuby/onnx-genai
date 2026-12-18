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

- Extend selected Opus presentation to finite sample-exact rate=1 edit lists,
  including empty edits and arbitrary repeated/backward media ranges. Retain at
  most 4096 descriptors per table; oversized unused tables remain legacy-neutral.
  Expose a typed media/movie timeline and consuming PCM renderer with explicit
  simultaneous input/output admission. Single-media-edit packet trims are unchanged.
  General timelines preserve complete sequential decoder history and validate EOF
  before assembly; nonunit rates/composition/fragment/live/random access still reject.
- Add independent full-channel libopus cut/silence oracles, media/movie clock
  conversion, output-expansion/metadata refusal, packet retry and Native workflow tests.

- Extend the selected Opus timeline to signed 16.16 rates, dwell, reverse,
  implicit edits and finite repeat flags, using exact rational clocks and one
  global output sample grid. Fractional positions use explicit linear
  interpolation; existing integer unit cuts remain bit-exact.
- Admit a fractional valid duration only for the final Opus packet, preserving
  strict full-TOC timing for all preceding packets. Parse canonical ctts run
  inventory without allocation and admit validated zero offsets.
- Explicitly position every chunk/run start, including backward physical
  offsets, instead of a monotone max-offset heuristic. Preserve O(1) sequential
  packet advance inside each chunk and exact same-reader quota retries.
- Add actual stereo/surround libopus sample/time oracles and bounded expansion,
  malformed-metadata, EOF and corrected-retry regressions. Nonzero composition,
  fragmented/live presentation and random-access pre-roll remain open.

- Validate affine source bounds at actual global-grid samples, symmetrically
  for positive/negative rates. Preserve exact (unrounded) valid media end.
  Deferred repeated-phase checks run only after finite PCM peak admission;
  invalid late samples discard private PCM and remain retryable. Add complete
  reverse-to-zero, forward exclusive-end, later-cycle and huge-output oracles.

- Retain bounded canonical signed/unsigned CTTS runs and map composition samples
  back to fully decoded Opus PCM without reordering the stateful decoder. Keep
  declared media duration separate from absolute composition coordinates; use
  explicit silence for gaps and reject ambiguous overlapping PCM intervals at
  nonnegative presentation time. Fully negative overlaps remain decode-only.
  Reference-only packets remain in decode history. Source-stage regression
  cases use unchanged actual coded packets and independent rational/libopus
  references; this change requires fresh revision-bound execution.
