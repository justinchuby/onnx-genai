#ifndef NXRT_RESIDENT_KV_H
#define NXRT_RESIDENT_KV_H

#include <stddef.h>
#include <stdint.h>
#include <onnxruntime_c_api.h>
#include "nxrt_resources.h"

#ifdef __cplusplus
extern "C" {
#endif

/* v1: a batch-one FP16 BNSH pair and a monotonic, full-width append.
 * The host proves shared contiguous ScatterElements positions and supplies
 * the live compiled producer/reader ports from one registered memory identity.
 * All callbacks (including destruction) run on the opening thread. The host
 * pins the plugin, memory info, and compute infos through pair and lease
 * lifetimes. The binding and its reader array are borrowed only during open. */
typedef struct NxrtResidentKvReaderV1 {
  const OrtNodeComputeInfo* info;
  uint32_t key_input, value_input, visibility_input, query_input;
  int32_t rows;
} NxrtResidentKvReaderV1;

typedef struct NxrtResidentKvBindingV1 {
  uint32_t struct_size;
  const OrtMemoryInfo* memory;
  const OrtNodeComputeInfo* key_producer;
  const OrtNodeComputeInfo* value_producer;
  uint32_t key_output, value_output;
  int32_t heads, capacity, width, append_rows;
  const NxrtResidentKvReaderV1* readers;
  size_t reader_count;
} NxrtResidentKvBindingV1;

typedef struct NxrtResidentKvApiV2 {
  uint32_t struct_size;
  uint32_t version;
  /* Cold proof for this live Compile result. Rows may be zero here only;
   * open binds the exact positive row count. 1: proved, 0: unsupported,
   * -1: invalid or failed. */
  int32_t (*describe_reader)(const NxrtResidentKvReaderV1*);
  /* Before allocation, identify the physical authority for BOTH buffers
   * (NxrtFundingTier and its index). No allocation here. The host charges
   * exactly two dense FP16 buffers at heads * capacity * width elements
   * each, and keeps that grant until proven release. Open must use that
   * same authority and may not allocate extra persistent tensor backing.
   * 1: proved, 0: unsupported authority, -1: invalid or failed. */
  int32_t (*funding_source)(const NxrtResidentKvBindingV1*, uint32_t* tier,
                            uint32_t* index);
  /* Verify the exact producer ports are stateless and the exact reader
   * bindings are read-only before opening. Native will not run the bodies
   * before this proof. 1: opened, 0: unsupported, -1: invalid or failed.
   * On non-success the output must remain NULL. */
  int32_t (*open)(const NxrtResidentKvBindingV1*, void** pair);
  void (*close)(void* pair);
  /* Both values MUST be the live outputs of the negotiated producer ports.
   * 0: definitely not submitted, 1: exact pair committed, 2: uncertain.
   * After 2, never publish, access, or write either member again. */
  int32_t (*append)(void* pair, int32_t start, const OrtApi*,
                    const OrtValue* key, const OrtValue* value);
  /* A lease is scoped to one negotiated reader, pair, role, and full prefix.
   * On success acquire returns 0 and two distinct owned handles; otherwise
   * it returns nonzero and leaves both entries NULL. Bind returns 0 on success.
   * The host pins both leases whenever completion is uncertain, even after
   * unbinding the invocation tokens. No host access or donation is permitted. */
  int32_t (*acquire)(void* pair, const OrtNodeComputeInfo* reader,
                     int32_t rows, void** key_and_value_leases);
  void (*release)(void* lease);
  int32_t (*bind)(void* lease, const OrtNodeComputeInfo* reader,
                  uint32_t input, const void* token);
  void (*unbind)(void);
} NxrtResidentKvApiV2;

/* Optional SDK extension. NULL means the requested version is unavailable. */
const NxrtResidentKvApiV2* nxrt_get_resident_kv_api(uint32_t version);

#ifdef __cplusplus
}
#endif
#endif
