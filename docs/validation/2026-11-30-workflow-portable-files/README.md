# Ordinary Native CPU workflow portable-file validation

These records cover bounded `NXRTWF01` workflow session files and the independent legacy output allocator correction. They do not establish completion of the broader llama.cpp compatibility goal or enable server slots.

The executed source is normally integrated main `003ac972a5f97426a0248acafee0c4a6afe46cc9` plus the recorded workflow implementation. R9's 9,148-entry typed source inventory is byte-equivalent to source commit `5fb7fe7b65c45c4eb51336608d8781ec60d9b42f`. Final validation files are added only under this directory; `verify_materials.py --check-source` compares every other inventory entry with the execution snapshot, including executable modes, symlinks and pinned gitlink states.

## Actual current-source checks

R9 (actual process session 93582) naturally exited zero. All 19 steps succeeded: four all-target primary strict checks, six positively discovered runtime cohorts, canonical audit and initial/final formatting. Every discovered test identity was matched against its terminal outcome. The six cohorts have 1,542 passing outcomes, zero failures and one existing ignore:

- Complete workflow continuation integration: 38 passed.
- Complete Native Engine library: 1,484 passed; only `engine::tests::fim_generation_runs_with_fim_capable_model` ignored.
- Decoder portable execution state: 10 passed.
- CPU derived block-weight ownership/sharing controls: one plus two passed.
- Server reasoning/SSE wire protocol: seven passed, including mixed legacy allocator abort facts matching buffered JSON.

Engine Native, Engine Native-off ORT reference, CPU and Server Native primary strict commands use `--all-targets --no-deps -- -D warnings -D unfulfilled_lint_expectations`. These are primary checks, not an unconditional warning-free full-dependency-graph claim. The profile changes only dev/test optimization, debug information and incremental compilation; it introduces no warning cap or allow. The immutable ORT SDK SHA is checked before each child, and Cargo starts require at least 4 GiB free under the existing serialized host lock.

The two original maintained gates are reused through an explicit 430-path projection for each command: four maintained forks, all workspace/source manifests and Cargo.lock remain exact. Their original receipts, snapshots, textual logs, differential records and output-preservation indexes are included. Immutable compiler-output binaries remain external SHA-indexed witnesses; they are not embedded or re-attested through mutable Cargo cache paths. This projection is not a fresh gate execution or acceptance for arbitrary feature closures.

## Behavior demonstrated

The fixtures cover actual seeded RandomUniform kernel progression across independent workers, complete lexical inventories of nested If branches including an unexecuted branch, loaded package/tokenizer identity, local replacement authority and stale-fork rejection. Process-quota refusal and malformed/short/trailing/checksum/inventory/geometry errors preserve the old session and refund actual admissions. Explicit byte/manifest/entry bounds and injected reader/writer failures are exercised.

Real transaction/publication boundaries demonstrate a nonzero effect cursor, revision head/cursor/lineage/closed facts, append payload, retraction, finality, new stream allocation and future event continuation. Mixed legacy materialized/event allocators survive file restore, public fork and abort without replacing the materialized head with a zero event baseline. External harnesses retain responsibility for effect execution; no built-in external tool service is provided.

Canonical definitions total 645: main's 612, 21 inherited Native/named-session cases and 12 workflow/publication cases. All 55 endpoint identities and nine categories remain. The existing LoRA state-file evidence intentionally advances to `NXRTST03`; definition count is not runtime execution count.

## Preserved failures and boundaries

Original receipts and logs remain unchanged. Earlier R1's new fixture syntax error, R2's legal symbolic Squeeze type-inference failure, R5's incorrect String-policy test assumption, R7's four scope/policy fixture failures, R8b's single strict lint diagnostic and disk-guard refusals are retained. R9 re-executes the complete affected current-source suites after precise fixes; no hit-count or token oracle is relaxed. The minimal genuine legacy product red observed a materialized head overwritten from one to zero, and its exact source is preserved alongside the green checks.

The independent R2 graph omits optional intermediate value types. An equivalent graph passes official ONNX full checking and shape inference. Explicit types isolate the nested codec case; the historical inference/Undefined-dtype diagnostic issue remains open. Its current Squeeze module is byte-identical to the failing source, but no fresh main003 failing execution is claimed. A sound fix must retain runtime rejection of non-unit squeezed axes, including cases with zero-element retained dimensions.

Acceptance is limited to the recorded macOS arm64 host, Rust 1.98, development profile, fixture packages and little-endian ordinary Native CPU participants. Adapters, speculative/MTP workflows, execution islands and device-owned participants remain unsupported by this workflow format. It does not establish all models/platforms, release/LTO, general peak/RSS bounds, external effect replay, physical KV cursor accounting or server slot capabilities. File data never imports version/incarnation authority. Output files preserve committed stream facts and last materialized/chunk heads, not an external delivery-history log.

Historical failed executions have their actual logs and captured source; no missing execution-time binary hash is reconstructed from a later cache file. Reproducible old first-party libraries were retired under the shared lock with double process/open-file probes and inode/mode/link/hash checks; all executables, maintained libraries, SDK, sources and logs were protected.

Run `python3 docs/validation/2026-11-30-workflow-portable-files/verify_materials.py --check-source` to verify archive bytes, successful-step logs and the source projection without running tests.
