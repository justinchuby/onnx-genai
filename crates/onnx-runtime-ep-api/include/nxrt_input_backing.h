#ifndef NXRT_INPUT_BACKING_H
#define NXRT_INPUT_BACKING_H
#include <stddef.h>
#include <stdint.h>
#include <onnxruntime_c_api.h>
#ifdef __cplusplus
extern "C" {
#endif
#define NXRT_INPUT_BACKING_API_VERSION 2u
/* Obtain with OrtApi.GetExecutionProviderApi("nxrt.input_backing", 2, &api).
 * Version 0 is namespace discovery: it returns the current table with a stable
 * readable uint32_t struct_size/version prefix. Read only that prefix until the
 * version and complete size are supported. An unknown version is an error in
 * the consumer, never evidence that the namespace or resource envelope is absent.
 * Check version and struct_size before using any function. This is allocation
 * LIFETIME, not immutable source certification, access permission, synchronization
 * or quota admission. Mutable host inputs still require completion before
 * Compute returns and before the next host write. An escaped native Data/buffer
 * must retain the same owner through its actual final device use.
 *
 * A query borrows the current explicitly registered input owner without cloning
 * it or requesting quota. present=0 means invocation-only: do not cache a wrap.
 * Retain only on cold cache installation/replacement. It owns the ORIGINAL
 * allocation, physical backing, grants, release context and necessary code.
 * Every query/retain validates the CURRENT descriptor against that allocation.
 * No model domain restriction is imposed on explicitly registered external
 * inputs; their original allocator/authority remains responsible for release.
 *
 * Never use an address as allocation identity. same_context_input compares the
 * complete original registry/binding/allocation identity and device, not layout.
 * Cache hits additionally require the exact range/shape/dtype/strides used by
 * that native wrap. Handles from different host API table instances must never
 * be passed to each other's callbacks. Invalidate or partition cache entries by
 * that host API instance. Never reinterpret this capability as immutable data.
 *
 * All arguments must be live, correctly typed and aligned. Context/input views
 * expire at Compute return. Owned handles may be released on another thread;
 * release consumes exactly once, including on error. NULL release is allowed.
 * Info borrows its backing until context return or owned-handle release.
 * Retained geometry is a snapshot; it does not track later logical layout edits.
 * Native callback code is pinned independently of the compiled plan; providers
 * must not make allocation release contexts own a cache retaining that allocation.
 * Statuses use OrtApi.GetErrorMessage/GetErrorCode/ReleaseStatus.
 */
typedef struct NxrtOwnedInputBacking NxrtOwnedInputBacking;
typedef struct NxrtInputBackingInfo {
  uint32_t struct_size;
  uint32_t present;
  const void* base;
  uint64_t backing_bytes;
  uint64_t origin_offset; /* byte offset from base to the logical element origin */
  uint64_t range_offset;  /* lowest addressed byte from base */
  uint64_t range_bytes;   /* enclosing span; may include stride gaps/packed bits */
  uint32_t device_kind;   /* NxrtDeviceKind encoding from nxrt_resources.h */
  uint32_t device_index;
  uint32_t custom_device_id;
} NxrtInputBackingInfo;
typedef struct NxrtInputBackingApi {
  uint32_t struct_size;
  uint32_t version;
  OrtStatus* (*context_input_info)(const OrtKernelContext*, size_t, NxrtInputBackingInfo*);
  OrtStatus* (*retain_context_input)(const OrtKernelContext*, size_t, NxrtOwnedInputBacking**);
  OrtStatus* (*owned_info)(const NxrtOwnedInputBacking*, NxrtInputBackingInfo*);
  OrtStatus* (*same_context_input)(const OrtKernelContext*, size_t, const NxrtOwnedInputBacking*, uint32_t*);
  /* On unproven device completion, revoke every possibly used registered
   * original input before Compute returns. Idempotent, permanent, no quota
   * request. An invocation-only input has no registered owner and is a no-op.
   * Validates the positional owner, not the failed view geometry.
   * All info/retain/same queries then fail; never retry by copying its bytes. */
  OrtStatus* (*invalidate_context_input)(const OrtKernelContext*, size_t);
  OrtStatus* (*release)(NxrtOwnedInputBacking*);
} NxrtInputBackingApi;
#ifdef __cplusplus
}
#endif
#endif
