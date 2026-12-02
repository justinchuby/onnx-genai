# Upstream changes after the endpoint inventory

The endpoint inventory remains pinned to b12887
(`e89795bf78b5642f851d208c18e80de01eabbc3a`). A separate comparison on
2026-12-02 examined the 43 commits through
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
| Joint SystemOne spans, option pooling, attention scopes and media grouping | Still open. The new joint head groups media by kind; this is separate from request transport order and must be part of the executable model contract. Existing ordered decision fixtures do not prove joint-head support. |
| Speculative replay acceptance | Upstream removed a rejection-mode condition. Existing acceptance tests do not establish every replay/sampler combination; include actual consumed proposal traces and rollback. |
| Shutdown wakeups and stream-session access | Review shutdown with pending consumers and retained streams. Source similarity is insufficient; HTTP/SSE cancellation and worker-release tests must exercise the actual lifecycle. |
| Invalid repetition bounds | Upstream grammar parsing rejects minimum greater than maximum, while schema conversion now raises the maximum to the minimum. Keep contradictory user constraints actionable; do not silently weaken a declared bound. |
| Background shell/tool tasks and task-event/output routes | Excluded by the product decision: the external harness executes tools. Keep server execution capabilities disabled and verify that the official UI respects capability discovery. |

The primary-source comparison includes chat/Jinja, grammar, decision, queue and
stream implementations. It does not yet close the remaining model, frontend,
audio, resource, speculative-state or cross-device acceptance requirements.
