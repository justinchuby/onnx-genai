#include "nxrt_native_arena.h"
#ifdef __cplusplus
#define CHECK static_assert
#else
#define CHECK _Static_assert
#endif
CHECK(sizeof(NxrtResourceSlot) == 36, "slot ABI size");
CHECK(offsetof(NxrtResourceSlot, binding) == 4, "binding ABI offset");
#if UINTPTR_MAX == UINT64_MAX
CHECK(offsetof(NxrtScopeInfo, native_handle) == 24, "native handle ABI offset");
CHECK(sizeof(NxrtSourceInfo) == 72, "source info ABI size");
CHECK(offsetof(NxrtSourceInfo, view_offset) == 32, "source view offset ABI");
CHECK(offsetof(NxrtSourceInfo, import_backing_bytes) == 64, "source v1 prefix ABI size");
#endif
CHECK(offsetof(NxrtResourceApi, context_input_is_fixed) == 8 + 15 * sizeof(void (*)(void)), "table v1 prefix ABI size");
CHECK(sizeof(NxrtResourceApi) == 8 + 16 * sizeof(void (*)(void)), "table ABI size");
CHECK(offsetof(NxrtNativeArenaFactory, context) == 48, "native factory context offset");
OrtStatus* consume_resources(const OrtApi* ort, const OrtKernelContext* context) {
  const void* raw = NULL;
  OrtStatus* status = ort->GetExecutionProviderApi("nxrt", NXRT_RESOURCE_API_VERSION, &raw);
  if (status) return status;
  const NxrtResourceApi* api = (const NxrtResourceApi*)raw;
  const NxrtScope* scope = NULL;
  NxrtResourceSlot slot = {sizeof(NxrtResourceSlot), {0}, 0, 0, 0, 0};
  slot.struct_size = sizeof(slot);
  slot.device_kind = NXRT_DEVICE_MLX;
  slot.resource_class = NXRT_RESOURCE_STEP_WORKSPACE;
  return api->context_scope(context, &slot, &scope);
}
