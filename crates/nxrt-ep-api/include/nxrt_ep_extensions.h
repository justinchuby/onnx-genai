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
#define NXRT_EP_EXT_CAP_DEVICE_PROBE_V1 (1ULL << 7)
#define NXRT_EP_EXT_CAP_OFFLOAD_TELEMETRY_V1 (1ULL << 8)
#define NXRT_EP_EXT_CAP_DEVICE_ARGMAX_V1 (1ULL << 9)
#define NXRT_EP_EXT_CAP_DEVICE_GRAPH_V1 (1ULL << 10)
#define NXRT_EP_EXT_CAP_CREATE_CONFIGURED_FACTORY_V1 (1ULL << 11)
#define NXRT_EP_EXT_CAP_DEVICE_RUNTIME_V1 (1ULL << 12)
#define NXRT_EP_EXT_CAP_DEVICE_ALIAS_V1 (1ULL << 13)
#define NXRT_EP_EXT_CAP_DEVICE_BACKING_V1 (1ULL << 14)
#define NXRT_EP_EXT_CAP_DEVICE_COMPUTE_CAPTURE_V1 (1ULL << 15)
#define NXRT_EP_EXT_CAP_KNOWN_MASK ((1ULL << 16) - 1ULL)

struct OrtApiBase;
struct OrtEpFactory;
struct OrtNodeComputeInfo;
struct OrtStatus;
struct OrtSyncStreamImpl;

typedef struct NxrtOffloadTelemetryV1 {
  uint32_t struct_size;
  uint32_t version;
  int32_t (*query_stats)(void *out_global_offload_stats);
  int32_t (*reset_stats)(void);
  int32_t (*query_pinned_hot_set)(uint64_t *keys_out, uint64_t *bytes_out);
  int32_t (*query_weight_paging_trace)(void *out_entries, size_t capacity,
                                       size_t *written_out);
} NxrtOffloadTelemetryV1;

typedef struct NxrtDeviceGraphApiV1 {
  uint32_t struct_size;
  uint32_t version;
  struct OrtStatus *(*begin_capture)(struct OrtEpFactory *factory,
                                     uint64_t owner, uint32_t slot,
                                     uint8_t has_previous,
                                     uint64_t previous_generation,
                                     uint64_t *generation_out);
  struct OrtStatus *(*end_capture)(struct OrtEpFactory *factory, uint64_t owner,
                                   uint32_t slot, uint64_t generation);
  struct OrtStatus *(*abort_capture)(struct OrtEpFactory *factory,
                                     uint64_t owner, uint32_t slot,
                                     uint64_t generation);
  struct OrtStatus *(*replay)(struct OrtEpFactory *factory, uint64_t owner,
                              uint32_t slot, uint64_t generation);
  struct OrtStatus *(*replay_segment)(struct OrtEpFactory *factory,
                                      uint64_t owner, uint32_t slot,
                                      uint64_t generation,
                                      size_t segment_index);
  struct OrtStatus *(*reset)(struct OrtEpFactory *factory, uint64_t owner,
                             uint32_t slot, uint64_t generation,
                             uint8_t *had_graph_out);
  struct OrtStatus *(*retire_owner)(struct OrtEpFactory *factory,
                                    uint64_t owner);
  struct OrtStatus *(*has_graph)(struct OrtEpFactory *factory, uint64_t owner,
                                 uint32_t slot, uint64_t generation,
                                 uint8_t *has_out);
} NxrtDeviceGraphApiV1;

typedef struct NxrtDeviceRuntimeApiV1 {
  uint32_t struct_size;
  uint32_t version;
  uint32_t (*device_ordinal)(struct OrtEpFactory *factory);
  struct OrtStatus *(*allocate)(struct OrtEpFactory *factory, size_t size,
                                size_t alignment, void **out_ptr);
  struct OrtStatus *(*deallocate)(struct OrtEpFactory *factory, void *ptr,
                                  size_t size, size_t alignment);
  struct OrtStatus *(*copy_from_host)(struct OrtEpFactory *factory,
                                      const uint8_t *src, void *dst,
                                      size_t len);
  struct OrtStatus *(*copy_from_host_at)(struct OrtEpFactory *factory,
                                         const uint8_t *src, void *dst,
                                         size_t dst_offset, size_t len);
  struct OrtStatus *(*copy_to_host)(struct OrtEpFactory *factory,
                                    const void *src, uint8_t *dst, size_t len);
  struct OrtStatus *(*copy_device_to_device)(struct OrtEpFactory *factory,
                                             const void *src, size_t src_offset,
                                             void *dst, size_t dst_offset,
                                             size_t len);
  struct OrtStatus *(*sync)(struct OrtEpFactory *factory);
  uint8_t (*commits_on_demand)(struct OrtEpFactory *factory);
  size_t (*runtime_identity)(struct OrtEpFactory *factory);
  int32_t (*device_allocation_counts)(struct OrtEpFactory *factory,
                                      uint64_t *allocs_out,
                                      uint64_t *frees_out);
  struct OrtStatus *(*wait_for_deferred_releases)(
      struct OrtEpFactory *factory);
  struct OrtStatus *(*set_weight_residency_budget)(
      struct OrtEpFactory *factory, uint64_t budget_bytes,
      uint64_t *previous_out, uint8_t *has_previous_out);
} NxrtDeviceRuntimeApiV1;

typedef struct NxrtByteRangeV1 {
  size_t offset;
  size_t bytes;
} NxrtByteRangeV1;

typedef struct NxrtDeviceCommitRangeV1 {
  const void *allocation;
  NxrtByteRangeV1 range;
} NxrtDeviceCommitRangeV1;

/* All allocations are owned by this exact factory and are released through
 * NxrtDeviceRuntimeApiV1.deallocate. allocate_committed maps only the requested
 * ranges (rounded to backing granules); an empty list reserves address space
 * without committing. commit_ranges validates the entire batch, then maps it
 * atomically without changing any allocation address. Neither initializes the
 * newly committed bytes. committed_bytes reports this allocation's mapped
 * extent, not a physical memory pressure or budget measurement. */
typedef struct NxrtDeviceBackingApiV1 {
  uint32_t struct_size;
  uint32_t version;
  struct OrtStatus *(*allocate_committed)(
      struct OrtEpFactory *factory, size_t size, size_t alignment,
      const NxrtByteRangeV1 *ranges, size_t count, void **out);
  struct OrtStatus *(*commit_ranges)(
      struct OrtEpFactory *factory,
      const NxrtDeviceCommitRangeV1 *ranges, size_t count);
  struct OrtStatus *(*committed_bytes)(
      struct OrtEpFactory *factory, const void *allocation, size_t *out);
} NxrtDeviceBackingApiV1;

typedef struct NxrtDeviceReplayUploadV1 {
  const uint8_t *source;
  void *destination;
  size_t bytes;
} NxrtDeviceReplayUploadV1;

/* Uses the lifecycles from NxrtDeviceGraphApiV1. Warm on the exact fixed
 * bindings before begin_warmed_plan, which validates the compiled kernels
 * and pins their declared dependencies for the returned generation.
 * replay_complete queues uploads on the graph stream, launches one installed
 * generation, and checks device faults at completion. Sources and nonaliasing
 * destinations must be retained by the host; each destination must be a
 * live, backed input of this generation. On error completion is unproven. */
typedef struct NxrtDeviceComputeCaptureApiV1 {
  uint32_t struct_size;
  uint32_t version;
  struct OrtStatus *(*begin_warmed_plan)(struct OrtEpFactory *factory,
      const struct OrtNodeComputeInfo *info, uint64_t owner, uint32_t slot,
      uint64_t *generation_out);
  struct OrtStatus *(*replay_complete)(struct OrtEpFactory *factory,
      uint64_t owner, uint32_t slot, uint64_t generation,
      const NxrtDeviceReplayUploadV1 *uploads, size_t upload_count);
} NxrtDeviceComputeCaptureApiV1;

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

  /* CAP_DEVICE_PROBE_V1: lightweight device availability probe (1=yes, 0=no). */
  int32_t (*probe_device_available)(uint32_t ordinal);

  /* CAP_OFFLOAD_TELEMETRY_V1: weight-offload counter/trace callback table. */
  int32_t (*query_offload_telemetry)(NxrtOffloadTelemetryV1 *out);

  /* CAP_DEVICE_ARGMAX_V1: device-resident greedy argmax on factory stream. */
  struct OrtStatus *(*device_argmax)(struct OrtEpFactory *factory,
                                     const void *logits_ptr,
                                     size_t logits_bytes, size_t elements,
                                     size_t batch, int32_t dtype_onnx,
                                     void *result_ptr, size_t result_bytes,
                                     uint32_t tie_break);

  /* CAP_DEVICE_GRAPH_V1: owned whole-step device graph capture/replay table. */
  int32_t (*query_device_graph_api)(NxrtDeviceGraphApiV1 *out);

  /* CAP_CREATE_CONFIGURED_FACTORY_V1: atomic per-factory constructor with
   * optional GovernedDeviceV1 (NULL for standard) and immutable key/value pairs. */
  struct OrtStatus *(*create_configured_factory)(
      const void *governed_device_v1, const char *registration_name,
      const struct OrtApiBase *api_base, const char *const *keys,
      const char *const *values, size_t count,
      struct OrtEpFactory **out_factory);

  /* CAP_DEVICE_RUNTIME_V1: factory-scoped device allocation/transfer/sync table. */
  int32_t (*query_device_runtime_api)(NxrtDeviceRuntimeApiV1 *out);

  /* CAP_DEVICE_ALIAS_V1: cold query on this image's live compiled plan.
   * Indices use compiled boundary order. Return 1 only if binding the exact
   * same dense device allocation to this input and output is valid, including
   * all reads of the old input in the partition. The host separately proves
   * exclusive ownership, matching geometry and device. */
  int32_t (*query_device_alias)(const struct OrtNodeComputeInfo *info,
                                size_t input, size_t output);

  /* CAP_DEVICE_BACKING_V1: optional virtual backing; caller initializes the size/version header. */
  int32_t (*query_device_backing_api)(NxrtDeviceBackingApiV1 *out);
  int32_t (*query_device_compute_capture_api)(NxrtDeviceComputeCaptureApiV1 *out);
} NxrtEpExtensionsV1;

/* Populate *out and return 0 on success, or non-zero with a NUL-terminated
 * UTF-8 diagnostic in error_buf[..error_capacity]. */
int32_t nxrt_ep_query_extensions_v1(NxrtEpExtensionsV1 *out, char *error_buf,
                                    size_t error_capacity);

#ifdef __cplusplus
}
#endif
#endif
