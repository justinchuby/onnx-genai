#ifndef NXRT_SEMANTIC_STATE_H
#define NXRT_SEMANTIC_STATE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
struct OrtNodeComputeInfo;
#define NXRT_SEMANTIC_STATE_API_VERSION 1u
#define NXRT_SEMANTIC_UNKNOWN 0u
#define NXRT_SEMANTIC_STATELESS 1u
/* Optional cold inventory for the actual compute-info returned by this image's
 * Compile callback. No provider name, model attribute, or arena capability is
 * a declaration. STATELESS certifies that all output-affecting mutable state is
 * explicit in model inputs/outputs; retained caches must be discardable and
 * recomputable without changing semantics. RNG or hidden recurrent state must
 * remain UNKNOWN unless a separate complete portable-state contract exists.
 * Getter/query return 0 on success, nonzero on failure, and must not unwind.
 * Error text is optional, bounded by error_capacity, and NUL terminated when
 * capacity is positive. Query must not execute work or mutate semantic state.
 * The table/callbacks remain valid while the selected image is loaded. The host
 * passes only a live compute-info from that same image and queries once cold.
 * Unsupported versions must fail and set *out_api to NULL. Unknown kinds and
 * errors never authorize statelessness. Absence preserves ordinary execution
 * but does not certify portable snapshot/restore. */
typedef struct NxrtSemanticStateApi {
  uint32_t struct_size;
  uint32_t version;
  int32_t (*query)(const struct OrtNodeComputeInfo* info, uint32_t* kind,
                   char* error, size_t error_capacity);
} NxrtSemanticStateApi;
int32_t nxrt_get_semantic_state_api(uint32_t version,
                                   const NxrtSemanticStateApi** out_api,
                                   char* error, size_t error_capacity);
#ifdef __cplusplus
}
#endif
#endif
