# Load-time generation context ceiling

This change resolves an explicit global context ceiling before model loading. GGUF tasks generate KV and pooled state bounds at the effective capacity while preserving source weights, geometry, rotary parameters and fixed recurrent state. Authored ONNX storage retains its original physical extent.

Generation admission uses actual prompt/feature positions and carried conversation history. The owned output allowance is bounded once to reachable capacity before scheduler and continuation reservation. A request for 64 outputs with only one available context position returns one token with `Length`; smaller output budgets retain `MaxTokens`, and simultaneous EOS retains its EOS reason.

The interpreted route rejects graph-owned selection or embedding-decoder lifecycles it cannot enforce. Native producer hosting checks the actual produced sequence extent before decoder execution. Raw tensor invocation keeps its graph-defined behavior.

## Validation

97 selected Native CPU tests passed: Mobius mixed Qwen4 (3), Engine import/prepared state (30), global context (1), hosted token policy (19), actual producer boundary (2), cold/session/streaming (3), authored fixed cache (8), direct GGUF Engine (17), paired media (2), server context/HTTP (11), and CLI cold-load configuration (1). Every selected name was matched against an executed passing result; none was ignored.

Fourteen separately selected ORT reference tests passed with ORT 1.32.0: twelve hosted token-policy cases and two session cases. These are reference results, not Native evidence.

The final producer test fixture adds real, paired K/V append graphs and explicit current-schema output/EOS declarations. Earlier fixture failures were retained and resolved without weakening the metadata validator or original execution assertions. Only that test fixture changed between the full product run and the final scoped two-test replay.

The integrated source has passed strict all-target Clippy for Mobius, Engine, server and CLI; the Engine reference-only feature configuration also passed. Native tests run with deliberately missing ORT library paths. The explicit ORT comparison uses a real ORT SDK separately.

There is no full-checkpoint execution, GPU coverage, hard RSS ceiling or complete GGUF architecture coverage claim in this change.
