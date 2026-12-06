# Original GGUF startup LoRA acceptance

Native CPU accepts startup LoRA against original F32 rank-two complete linear coefficients and private Q8_0/Q4_K DequantizePacked-29 chains. The actual compiled plan must retain streaming base rows, F32 activation arithmetic and the exact original immutable backing owner and range. No weight file is rewritten.

The external factor catalogue is runtime state. It does not turn external paths into portable package metadata. Original tensor scope is closed: generated physical initializer names cannot obtain permission through name fallback. Unsupported layouts, incomplete uses, embeddings, experts and paired producers remain explicit refusals.

`acceptance.json` records 41 positively selected passing tests, strict checks, source hashes and the exact diagnostic-only final delta. Lower IR, loader and session results are reused only after exact source-hash matching; changed Engine, startup and HTTP behavior ran again. The HTTP acceptance invokes the Axum router with actual Native execution and checks catalogue, on/off defaults, independent per-request override, invalid selection, healthy retry, two complete vocabulary rows and unchanged model/factor bytes. It is not a socket or browser test.

Original packed fixtures use independently authored Q8_0/Q4_K bytes and scalar decoding; full scores and cached generation are compared without changing existing tolerances. ORT library paths are deliberately invalid. These are tiny authored model tests, not full-checkpoint LoRA, GPU or performance validation.

The only post-runtime source change corrects three error-message literals from “complete F32 adapter” to “complete original GGUF linear adapter”; formatting and strict Engine checks pass on that final source. No numerical or control-flow change follows the runtime gate.
