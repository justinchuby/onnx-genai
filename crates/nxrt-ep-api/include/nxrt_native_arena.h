#ifndef NXRT_NATIVE_ARENA_H
#define NXRT_NATIVE_ARENA_H
#include "nxrt_resources.h"
#ifdef __cplusplus
extern "C" {
#endif
#define NXRT_NATIVE_ARENA_VERSION 1u
/* Cold factory API. The host chooses the actual registered physical funding
 * source; the reported execution device never authorizes another tier.
 * Query capacity BEFORE reservation. create consumes a valid funding/release
 * pair on entry, on success AND failure. The native owner releases that pair
 * exactly once, only after all backing and pending native uses are gone.
 * A failure with retained/unknown backing reports RETAINED and keeps its funds;
 * the host must never reconstruct/refund the transferred grant from an error.
 * Factory context is immutable, independently owned by the pinned backend image,
 * and remains valid through all escaped backing. Capacity/create/destroy support
 * concurrent calls and cross-thread destruction. activate supports concurrent
 * loans on distinct threads; arena suballocations/reuse obey ResourceScope
 * shared-use rules. These rights do not authorize otherwise unsupported backend
 * execution/stream concurrency; callers obey the backend execution contract.
 * No GPU work may be submitted during create. All callbacks must not unwind.
 * destroy retires the arena handle; escaped backing may retain its funding.
 * activate consumes its valid owner/release pair on entry and lends a separate
 * allocator loan. It calls the callback synchronously exactly once on success,
 * on the invoking thread, and never stores callback/user pointers. The base arena
 * must NOT retain that loan (would form a cycle).
 * Scope exit restores the previous allocator, never resets shared backing.
 */
typedef void (*NxrtReleaseOwner)(void*);
typedef void (*NxrtArenaCall)(void*);
enum NxrtArenaStatus {
  NXRT_ARENA_OK=0, NXRT_ARENA_UNSUPPORTED=1, NXRT_ARENA_INVALID=2,
  NXRT_ARENA_ALLOCATION_FAILED=3, NXRT_ARENA_EXECUTION_FAILED=4,
  NXRT_ARENA_RETAINED=5
};
typedef struct NxrtNativeArenaFactory {
  uint32_t struct_size;
  uint32_t version;
  uint8_t binding[16];
  uint32_t device_kind;
  uint32_t device_index;
  uint32_t custom_device_id;
  uint32_t funding_tier;
  uint32_t funding_index;
  uint32_t supported_classes; /* bit (1u << NxrtResourceClass) */
  void* context;
  int32_t (*capacity)(void*, uint64_t, uint64_t*, char*, size_t);
  int32_t (*create)(void*, uint64_t, void*, NxrtReleaseOwner, void**, char*, size_t);
  void (*destroy)(void*);
  int32_t (*activate)(void*, void*, NxrtReleaseOwner, NxrtArenaCall, void*, char*, size_t);
} NxrtNativeArenaFactory;
/* Exported as nxrt_get_native_arena_factory by the selected backend image, not by the host. Returned table and
 * callbacks require an independent code-image pin through all native uses. */
typedef int32_t (*NxrtGetNativeArenaFactoryFn)(uint32_t, const NxrtNativeArenaFactory**, char*, size_t);
#ifdef __cplusplus
}
#endif
#endif
