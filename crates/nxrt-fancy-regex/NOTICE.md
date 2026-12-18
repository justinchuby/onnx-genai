# Maintained Fancy Regex notice

This package contains modified `fancy-regex` 0.17.0 source, Copyright 2016
The Fancy Regex Authors, under the MIT license retained verbatim in LICENSE.
Original archive: https://crates.io/api/v1/crates/fancy-regex/0.17.0/download
SHA256: 72cf461f865c862bb7dc573f643dd6a2b6842f7c30b07882b56bd148cc2761b8
Upstream repository: https://github.com/fancy-regex/fancy-regex

The maintained package adds explicit request-owned resource/cancellation
instrumentation. Matching syntax and successful-match priority/offset semantics
remain those of the pinned upstream source. Resource failures remain errors,
not end-of-iteration or no-match results. The upstream original source archive,
maintained source, change ledger and resource boundaries are shipped together.

MIT permits binary distribution without corresponding-source publication;
retaining the applicable copyright and permission notice remains required.
The wheel source staging here is a project reproducibility policy, not a claim
that this MIT package has MPL obligations. Existing MPL reader notices remain
applicable to their own independent components.


The Unicode simple-fold all-pairs table in
`src/unicode_case_folding_simple.rs` is copied byte-for-byte from
`regex-syntax` 0.8.11 (`ucd-generate`, Unicode 16.0.0). The exact original
archive, both supplied MIT/Apache-2.0 license files, source-table hash and
corresponding-source mapping are retained under `upstream/` and `UPSTREAM.json`.
This data replaces runtime case-insensitive backreference compilation with
caller-owned exact fixed-window matching; it does not imply a bounded static
compiler/load/RSS guarantee.

The copied Unicode simple-fold data also retains the exact Unicode data/software
permission notice in upstream/regex-syntax-0.8.11-LICENSE-UNICODE.
