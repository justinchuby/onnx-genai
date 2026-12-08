#ifndef NXRT_PACKED_DECODE_INVENTORY_H
#define NXRT_PACKED_DECODE_INVENTORY_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

struct OrtNodeComputeInfo;
#define NXRT_PACKED_DECODE_INVENTORY_API_VERSION 1u

/* Counts outputs of all actual, compiled DequantizePacked kernels, whether
 * internal to the partition or exposed at its boundary. Byte counts are
 * logical output payloads, not measured allocations or peak residency.
 * The declaration does not cover other kernels' private scratch or caches. */
typedef struct NxrtPackedDecodeInventory {
  uint64_t full_decode_count;
  uint64_t float32_bytes;
  uint64_t float16_bytes;
  uint64_t bfloat16_bytes;
  uint64_t float64_bytes;
} NxrtPackedDecodeInventory;

/* Optional cold query on this image's live Compile result. The host may use
 * this only to bound the source partition's DequantizePacked exposure; an
 * absent, failed, or invalid declaration leaves that bound unchanged.
 * The getter and query return zero on success and never unwind. Errors are
 * optional, bounded and NUL-terminated when capacity is positive. The table
 * remains valid while the image is loaded. Unsupported versions fail and set
 * *out_api to NULL. */
typedef struct NxrtPackedDecodeInventoryApi {
  uint32_t struct_size;
  uint32_t version;
  int32_t (*query)(const struct OrtNodeComputeInfo* info,
                   NxrtPackedDecodeInventory* inventory,
                   char* error, size_t error_capacity);
} NxrtPackedDecodeInventoryApi;
int32_t nxrt_get_packed_decode_inventory_api(
    uint32_t version, const NxrtPackedDecodeInventoryApi** out_api,
    char* error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
#endif
