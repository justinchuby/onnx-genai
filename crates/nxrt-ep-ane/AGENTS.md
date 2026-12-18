# nxrt-ep-ane

Follow [RULES.md](../../RULES.md). Owns Apple Neural Engine graph admission,
MIL lowering and synchronous IOSurface execution on Apple Silicon macOS.
No model format handling, session policy, or peer EP dependencies.
Production dependencies flow down to ep-plugin, ep-api, ir and the ANE binding.

The in-process provider owns shape-specific ANE placement for packed projections,
using the supplied host provider for its allocation domain and remaining work.
Shared packed codecs belong to nxrt-quantization and memory contracts to nxrt-memory-api.
