#ifndef NXRT_HOST_ALIAS_H
#define NXRT_HOST_ALIAS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
struct OrtNodeComputeInfo;
/* Cold declaration for an exact compiled partition and named binding.
 * Positive result 1 means that when input and output share an exclusive
 * dense Host allocation, actual writes on success AND failure are limited
 * to [slot, slot + rows) on axis, independently in each outer slab.
 * The slot is the verified scalar value of the named slot tensor.
 * Upon return from Compute, including failure, all reads and writes
 * through this loan must be complete. The plugin cannot access the
 * allocation again without a new loan. Other results decline.
 * The plugin must decline if its strategy or fallback cannot maintain
 * this contract. The query itself may not mutate or execute the plan.
 * Names are borrowed NUL-terminated UTF-8 and valid for the call only.
 * The host will use independent buffers when the symbol is unavailable. */
int32_t nxrt_query_host_alias_v1(const struct OrtNodeComputeInfo* info,
                                const char* input, const char* output,
                                const char* slot, uint32_t axis, uint32_t rows);
#ifdef __cplusplus
}
#endif
#endif
