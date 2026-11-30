# Contextual Regex foundation validation

These materials preserve actual execution records for the contextual Regex decoder and maintained tokenizer/regex forks. They do not establish completion of the broader llama.cpp compatibility goal.

The fresh acceptance source is commit `26995cda0fe391e15759557c762454e1c8fbaa0d` (tree `8c9fcd13a17aff637f40f68f084ac93abce83e3b`), including main `783d3566862d9f88afa14668f23a970e7a18c3cb`. Its corrected typed inventory covers 8,896 source inputs, including the two tracked Gemma graphs omitted by earlier inventory guards. The final documentation and evidence followup is separate from that exact execution source; `verify_materials.py --check-source` compares every runtime, build, fixture and other source input outside this validation directory.

## Current-source acceptance

- R81b: 32 steps, 13 positively discovered runtime cohorts, 2,384 passed, zero failed and three explicit existing ignores; four affected all-target strict checks, formatting and canonical audit passed.
- R81c: 10 steps, five Gemma/workflow/speculative cohorts, 24 passed with no failures or ignores. Combined runtime acceptance is 2,408 passed and three existing ignores.
- R82: eight steps, including a fresh default Native CLI build and seven actual official Chrome drivers: audio, chat/reload/replay/stop, authentication, ordered images, mixed image/audio, separate-origin deployment and exact CORS. WAV and MP3 reached the server as original bytes; the official UI converted Ogg to WAV. The bundled upstream UI is pinned to `918fe468dbaae80bcdaf975c1b368023f2578ead`.
- Standard CPython 3.12/cp310-abi3 development artifacts: 37 pipeline stages completed, plus four fresh current Cargo crate source checks. Four Cargo packages underwent normal verification; two sdists and two wheels retain all corresponding maintained-source/notice/license members, and installed Native binding/Regex/CLI HTTP smoke succeeded in a fresh dependency-free venv.
- R83 stopped at the precompile 4 GiB disk guard after seven successful commands. R83b reused only verified same-source commands and SHA-protected retained outputs, completed 36 successful stages, then its final HTTP smoke was denied at sandbox `reserved.bind` before server startup. R83c successfully executes that exact command with localhost permission and adds the four current Cargo crate checks. Retained artifact SHA first bound at R83b admission; no original execution-time hash is invented. `nxrt-contextual-regex-artifact-r83-standard-combined-proof.json` binds the joint result, keeping R83/R83b failed receipts unchanged.
- Separate R84: 20 stages passed on CPython 3.15.2t final/macOS arm64, producing two cp315-abi3.abi3t development wheels. All four maintained forks and three audio-reader source memberships passed, both installed modules imported with GIL still disabled, and installed Native baseline/Regex/CLI HTTP smoke passed. This supplements the standard pipeline; it does not replace it.

Closed test executables and incremental caches were retired under the shared lock with double process/open-file probes; their source, receipt, log, depfile and SHA records remain.

The ignored cases are the existing FIM-capable-model Engine test and the Server tiny-Whisper/tiny-VLM model-routing tests. Relevant current-source ASR and Gemma tests ran separately; these results do not relabel an ignored test as executed.

The canonical audit preserves 578 of main's 580 entries exactly, intentionally upgrades `literal_http_preflight` and `probability_context_revision`, and adds 21 entries, giving 601 total. All 55 endpoint method/path identities and nine categories remain; the existing Regex evidence lists for GET `/v1/stream` and POST `/v1/chat/completions` expand.

## Historical records and corrections

The original `validation-materials.tar.gz` and `archive-manifest.json` remain unchanged. They describe an earlier 89-test/37-artifact milestone, not the current final source. Multipart `final-materials-*.tar.gz`, bound by `final-materials-index.json` and `final-members-*.json`, preserve later receipts, runners, full captured textual logs, source snapshots, correction proofs and browser output bytes. Each published file is below the API's 2 MB limit. The archive index lists any unavailable historical helper version rather than substituting a newer file.

R72's raw 68-package gate compared 45 current and 45 prior compiler units, accepted exactly 2,567 inherited diagnostics, and rejected none. Its checker/compiler inputs have an explicit historical projection. R72/R73/R76/R78 source guards omitted two tracked Gemma graphs; those guards cannot prove a complete source freeze. The corrected inventory and fresh current-source acceptance cover those inputs.

R79's inherited receipt and typed-proof descriptive scope strings were inaccurate. Their bytes remain unchanged. The independent `nxrt-contextual-regex-r79-actual-scope-and-tree-proof.json` binds the actual 19 commands, eight cohorts, 44 passing outcomes and 8,896 typed entries to tree `3ab9d07d3d70a4e2ab2eff57f16e584bac9b8054`; commands, working directories and verified logs define its actual scope.

R81's Engine discovery and execution both exited zero with 1,468 passes and one existing ignore. Its external single-line parser missed two terminal statuses split across lines and stopped with failure. R81b preserves that failed receipt and reuses only the verified same-source prefix through the independent fail-closed multiline parser. Other historical discovery, disk-guard and wrong-working-directory failures also remain preserved.

All 90 recorded compiler-output bindings match their original hashes through 17 distinct immutable SHA-addressed copies. Mutable Cargo cache paths are not permanent witnesses: the location audit records five originals already replaced before the R81 snapshot, namely the regex-automata, fancy-regex and toktrie-hf build scripts and the regex-automata/fancy-regex metadata files. Their exact paths, expected/current hashes and timestamps are retained in `nxrt-contextual-regex-final-agent-compiler-output-location-audit.json`. No historical bytes were restored into current cache paths. Compiled objects, SDKs, CLI binaries and wheels are indexed external witnesses; source/provenance archives do not embed them.

## Limits

Acceptance is scoped to this macOS arm64 host, Rust 1.98, the recorded immutable ORT SDK, development-profile artifacts, fixture models and the pinned official Chrome UI. It does not prove release/LTO or other-platform behavior, GPU execution, general nonregular VM/frontier behavior, arbitrary clock/live/model/device cross-products, compiler/load transient peak memory or RSS. The Native LoRA recovery case does not establish active cancellation or byte-exact KV restoration. External tool execution belongs to the harness.

Run `python3 docs/validation/2026-11-29-contextual-regex-foundation/verify_materials.py --check-source` to verify preserved bytes and source equivalence without executing tests.
