#ifndef NXRT_HOST_KV_TAIL_H
#define NXRT_HOST_KV_TAIL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct OrtNodeComputeInfo;
struct OrtKernelContext;

typedef int64_t (*NxrtHostBoundOutputExtentV1)(const struct OrtKernelContext* context,
                                               size_t output_index, size_t axis);

/*
 * Optional Native compiled-partition capability. Return zero to decline, or
 * the maximum supported draft width. The three names are borrowed for this
 * call only. The callback can be retained with the compiled plan and called
 * only during Native Compute with its current context.
 *
 * The pair is contiguous Host FP16 BNSH, batch 1, sequence axis 2. In ordinary
 * Compute (unbound output, reported as -1, or output extent equal to history
 * capacity), preserve the ordinary full-output contract. An explicitly bound
 * output with 0 < extent < history capacity selects compact mode. Its extent
 * is exactly the number of draft rows and its other dimensions and dtype
 * match history. Call KernelContext_GetOutput with that exact shape and fill
 * every byte. A compact output does not alias the input or another output.
 *
 * The named position input contains [base, ..., base + rows - 1] in [1,rows].
 * For each query, apply the original boolean visibility mask and causal
 * visibility over retained rows [0,base) and candidate rows at global
 * positions [base,base+rows); never read the unused history suffix as keys.
 * Preserve FP32 query and accumulation and the original partition's numerical
 * semantics. Do not materialize a full updated KV tensor or full cast.
 * Respect read-only, non-donatable inputs; do not retain pointers. All access
 * to borrowed inputs and bound outputs must finish before returning, even on
 * error. If a provider can lose device completion, use provider-owned staging
 * and quarantine that staging on uncertainty; never submit direct accesses to
 * a naked Host loan unless its completion can be guaranteed. Do not publish
 * partially completed results. The caller may discard the entire tail.
 *
 * Native v1 currently admits this contract on kernel-sized compiled
 * partitions whose full present output is terminal outside the partition.
 * Every carried attention binding in the block must be admitted. The graph
 * must prove that the update spans every head and channel for exactly the
 * draft positions; an unproven or partial scatter uses ordinary full output.
 */
uint32_t nxrt_query_host_kv_tail_v1(const struct OrtNodeComputeInfo* info,
                                    const char* past, const char* present,
                                    const char* positions,
                                    NxrtHostBoundOutputExtentV1 bound_extent);

/*
 * Separate opt-in for caller-sized Host partitions. The same geometry,
 * visibility, numerics and ordinary-output rules apply. The callback reports
 * extents only for certified terminal slots opted in for this invocation.
 *
 * Compact Compute must use the original registered history, read-only and
 * non-donatable, without copying it. Verify the input backing and exact
 * geometry before enqueue. Independently retain the original via
 * nxrt.input_backing for device accesses and join the exact submitted work
 * before publishing any output. Never substitute copied or dense execution
 * after dispatch. Ordinary Compute is unchanged.
 *
 * Do not give device work access to invocation-only inputs or to output loans
 * whose completion cannot be proved. On unproven completion invalidate the
 * affected registered originals and keep the independent owners and any
 * provider-owned staging alive through the last possible access. Return an
 * error without publication and disable the retained path for the affected
 * plan; the caller must not retry on those owners.
 * This does not change the return guarantee of nxrt_query_host_kv_tail_v1.
 */
uint32_t nxrt_query_host_retained_kv_tail_v1(
    const struct OrtNodeComputeInfo* info, const char* past, const char* present,
    const char* positions, NxrtHostBoundOutputExtentV1 bound_extent);

#ifdef __cplusplus
}
#endif
#endif
