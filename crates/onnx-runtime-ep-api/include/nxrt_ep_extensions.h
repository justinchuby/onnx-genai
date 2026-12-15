#ifndef NXRT_EP_EXTENSIONS_H
#define NXRT_EP_EXTENSIONS_H
#include <stddef.h>
#include <stdint.h>
#include "nxrt_shared_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Unified versioned nxrt extension contract layered on top of the standard
 * ONNX Runtime Plugin EP C ABI (CreateEpFactories / ReleaseEpFactory).
 *
 * Pure ORT EP plugins do not need to export this symbol. Plugins opting into
 * nxrt extensions export `nxrt_ep_query_extensions_v1`. Before calling it, the
 * host initializes `out->struct_size = sizeof(NxrtEpExtensionsV1)` and
 * `out->version = NXRT_EP_EXTENSIONS_VERSION`.
 *
 * Fail-closed rules:
 *  - Unknown capability bits outside NXRT_EP_EXT_CAP_KNOWN_MASK are rejected.
 *  - Every advertised capability bit MUST have a non-NULL callback pointer.
 *  - Future minor extensions append trailing fields gated by struct_size.
 */

#define NXRT_EP_EXTENSIONS_SYMBOL "nxrt_ep_query_extensions_v1"
#define NXRT_EP_EXTENSIONS_VERSION 1u

#define NXRT_EP_EXT_CAP_CONFIGURE_V1 (1ULL << 0)
#define NXRT_EP_EXT_CAP_GOVERNED_FACTORY_V1 (1ULL << 1)
#define NXRT_EP_EXT_CAP_CUDA_LEGACY_STREAM_FENCE_V1 (1ULL << 2)
#define NXRT_EP_EXT_CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1 (1ULL << 3)
#define NXRT_EP_EXT_CAP_RETAIN_MODEL_FUNCTION_V1 (1ULL << 4)
#define NXRT_EP_EXT_CAP_SHARED_TENSOR_ALLOCATOR_V1 (1ULL << 5)
#define NXRT_EP_EXT_CAP_QUERY_UNLOAD_READINESS_V1 (1ULL << 6)
#define NXRT_EP_EXT_CAP_KNOWN_MASK ((1ULL << 7) - 1ULL)

struct OrtApiBase;
struct OrtEpFactory;
struct OrtStatus;
struct OrtSyncStreamImpl;

typedef struct NxrtEpExtensionsV1 {
  uint32_t struct_size;
  uint32_t version;
  uint64_t capabilities;

  /* CAP_CONFIGURE_V1: pre-factory configuration keys/values (0 = ok). */
  uint32_t (*configure)(const char *const *keys, const char *const *values,
                        size_t count);

  /* CAP_GOVERNED_FACTORY_V1: Native governed-memory OrtEpFactory constructor. */
  struct OrtStatus *(*create_governed_factory)(
      const void *governed_device_v1, const char *registration_name,
      const struct OrtApiBase *api_base, struct OrtEpFactory **out_factory);

  /* CAP_CUDA_LEGACY_STREAM_FENCE_V1: fence CUDA legacy stream & validate range.
   * `code` matches ORT's `OrtErrorCode` enum wire representation (unsigned int). */
  struct OrtStatus *(*cuda_legacy_stream_fence)(
      struct OrtStatus *(*create_status)(unsigned int code,
                                         const char *message),
      uint32_t ordinal, uintptr_t address, size_t bytes);

  /* CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1: stream-bound range check. */
  struct OrtStatus *(*validate_external_device_range)(
      struct OrtSyncStreamImpl *stream, uintptr_t address, size_t bytes);

  /* CAP_RETAIN_MODEL_FUNCTION_V1: pre-inline FunctionProto candidacy tag. */
  uint8_t (*retain_model_function)(const uint8_t *proto_bytes, size_t length,
                                   uint64_t opset);

  /* CAP_SHARED_TENSOR_ALLOCATOR_V1: shared dense tensor allocator (v2). */
  int32_t (*get_shared_tensor_allocator)(uint32_t version,
                                         const char *registration,
                                         NxrtSharedTensorApi *out, char *error,
                                         size_t error_capacity);

  /* CAP_QUERY_UNLOAD_READINESS_V1: report live plugin objects before dlclose. */
  int32_t (*query_unload_readiness)(uint64_t *live_objects_out);
} NxrtEpExtensionsV1;

/* Populate *out and return 0 on success, or non-zero with a NUL-terminated
 * UTF-8 diagnostic in error_buf[..error_capacity]. */
int32_t nxrt_ep_query_extensions_v1(NxrtEpExtensionsV1 *out, char *error_buf,
                                    size_t error_capacity);

#ifdef __cplusplus
}
#endif
#endif
