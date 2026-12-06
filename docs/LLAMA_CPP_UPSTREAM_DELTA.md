# Upstream changes after the endpoint inventory

The endpoint inventory now independently pins llama.cpp
`c8abb2d842ab729f9a5fb819f6348fd0d62518ef` (observed 2026-12-06): 68 static
registrations / 59 contracts. Four new background-tool task contracts join the
external-harness exclusions; no inference-server tool runtime is added. This
route source audit does not refresh the UI or establish fresh behavioral parity.

The historical comparison below started at b12887
(`e89795bf78b5642f851d208c18e80de01eabbc3a`). On
2026-12-02 it examined the 43 commits through
[`7d58ebd9`](https://github.com/ggml-org/llama.cpp/compare/e89795bf78b5642f851d208c18e80de01eabbc3a...7d58ebd90fb169f49ef5c55c953ef8c8e1413096).
This is a bounded source review, not a claim of frontend or runtime parity at
the newer revision. Revision-bound execution receipts remain necessary.

| Change | nxrt disposition |
| --- | --- |
| `repetition_penalty` spelling and canonical non-null precedence | Validated by alias precedence, wire-validator and explicit Native CPU HTTP regressions. Multipart form numeric-string normalization also needs acceptance. |
| SystemOne `audio` alias of `files` | Validated through the Native CPU HTTP fixture with ordered media, shared byte budget and field-specific errors. |
| Unicode `strip`/`lstrip`/`rstrip`, explicit `None`, and `chars` keyword | The local callback supplies Python whitespace and upstream keyword handling; public render regressions passed in the 22-test template module. |
| Custom Python replacement methods and finite-count filters | Compatibility callbacks now charge actual UTF-8 replacement growth before allocating. An executed regression distinguishes callback-local fuel refusal from the VM's later size check. This does not establish aggregate Host/RSS accounting. |
| String iteration | MiniJinja supplies string iteration; compare real template results. The upstream patch explicitly documents byte-based UTF-8 iteration/indexing limitations; nxrt must preserve Unicode rather than introduce malformed text. |
| Apertus 1.5 template handler selection | Dedicated upstream handler selection changed. Validate authored templates and declare parsing dialects as data; do not add model-identity branches to generic runtime code. |
| Joint SystemOne spans, option pooling, attention scopes and media grouping | Authored decision v4 joint/packed contracts are implemented (PR #3059): actual structural ports, span scopes, label groups and explicit mixed/grouped media order. See [SystemOne v4](SYSTEMONE.md#v4-joint-and-packed-heads). Encoded video, additional DSP, multi-question spoken mapping, shared generation/decision entries and GGUF decision heads remain separate work; focused authored fixtures do not establish every model/media combination. |
| Speculative replay acceptance | Upstream removed a rejection-mode condition. Existing acceptance tests do not establish every replay/sampler combination; include actual consumed proposal traces and rollback. |
| Shutdown wakeups and stream-session access | Implemented lifecycle cancellation, queued-admission refusal, replay-reader wakeup and actual worker-exit ownership (PR #3074). Focused source-bound Native SIGINT/SIGTERM acceptance exercised unfinished producers, queued HTTP, replay readers and held unread SSE with clean exit. Fresh final-source/platform/load/device race coverage remains required; these receipts do not prove every lifecycle cross-product. |
| Invalid repetition bounds | Upstream grammar parsing rejects minimum greater than maximum, while schema conversion now raises the maximum to the minimum. Keep contradictory user constraints actionable; do not silently weaken a declared bound. |
| Background shell/tool tasks and task-event/output routes | Excluded by the product decision: the external harness executes tools. Keep server execution capabilities disabled and verify that the official UI respects capability discovery. |

The primary-source comparison includes chat/Jinja, grammar, decision, queue and
stream implementations. It does not yet close the remaining model, frontend,
audio, resource, speculative-state or cross-device acceptance requirements.
