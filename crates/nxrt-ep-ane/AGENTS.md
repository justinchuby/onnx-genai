# nxrt-ep-ane

Follow [RULES.md](../../RULES.md). Owns Apple Neural Engine graph admission,
MIL lowering and synchronous IOSurface execution on Apple Silicon macOS.
No model format handling, session policy, or peer EP dependencies.
Production dependencies flow down to ep-plugin, ep-api, ir and the ANE binding.

The in-process provider owns shape-specific ANE placement for packed projections,
using the supplied host provider for its allocation domain and remaining work.
Shared packed codecs belong to nxrt-quantization and memory contracts to nxrt-memory-api.

- Within its admission scope, the EP may select, rewrite, fuse, lower, or compile graph regions in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep ANE-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.
