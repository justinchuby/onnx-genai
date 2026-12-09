#ifndef NXRT_ML_DRIFT_BACKEND_H_
#define NXRT_ML_DRIFT_BACKEND_H_

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(NXRT_DRIFT_BUILD_BACKEND)
#define NXRT_DRIFT_EXPORT __declspec(dllexport)
#else
#define NXRT_DRIFT_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NxrtDriftExecutable NxrtDriftGraph;
typedef struct NxrtDriftSharedTensor NxrtDriftSharedTensor;

// The caller owns the returned handle and lends its dense, host-accessible
// base address to Session bindings. Do not read while a run writes the
// allocation or write while any run accesses it. Release only after all
// borrowing bindings and runs finish.
NXRT_DRIFT_EXPORT NxrtDriftSharedTensor *
nxrt_drift_allocate_shared_tensor(size_t bytes, void **data, char *error,
                                  size_t error_size);
NXRT_DRIFT_EXPORT void
nxrt_drift_release_shared_tensor(NxrtDriftSharedTensor *tensor);
NXRT_DRIFT_EXPORT void
nxrt_drift_shared_tensor_transfers(const NxrtDriftSharedTensor *tensor,
                                   uint64_t *device_reads,
                                   uint64_t *device_writes);

// Process-lifetime name of the backend implemented by this shared library.
NXRT_DRIFT_EXPORT const char *nxrt_drift_backend_name(void);

enum NxrtDriftOp {
  NXRT_DRIFT_ADD = 0,
  NXRT_DRIFT_MUL = 1,
  NXRT_DRIFT_DIV = 2,
  NXRT_DRIFT_POW = 3,
  NXRT_DRIFT_COS = 4,
  NXRT_DRIFT_SIN = 5,
  NXRT_DRIFT_NEG = 6,
  NXRT_DRIFT_SIGMOID = 7,
  NXRT_DRIFT_SQRT = 8,
  NXRT_DRIFT_ABS = 20,
  NXRT_DRIFT_EXP = 21,
  NXRT_DRIFT_LOG = 22,
  NXRT_DRIFT_TANH = 23,
  NXRT_DRIFT_CEIL = 24,
  NXRT_DRIFT_FLOOR = 25,
  NXRT_DRIFT_RELU = 26,
  NXRT_DRIFT_HARD_SWISH = 27,
  NXRT_DRIFT_SIGN = 28,
  NXRT_DRIFT_SUB = 29,
  NXRT_DRIFT_MISH = 30,
  NXRT_DRIFT_RECIPROCAL = 31,
  NXRT_DRIFT_SOFTSIGN = 32,
  NXRT_DRIFT_TAN = 33,
  NXRT_DRIFT_SINH = 34,
  NXRT_DRIFT_COSH = 35,
  NXRT_DRIFT_ATAN = 36,
  NXRT_DRIFT_ASINH = 37,
  NXRT_DRIFT_GELU = 38,
  NXRT_DRIFT_GELU_TANH = 39,
  NXRT_DRIFT_MAXIMUM = 40,
  NXRT_DRIFT_MINIMUM = 41,
  NXRT_DRIFT_ROUND_EVEN = 50,
  NXRT_DRIFT_SOFTPLUS = 51,
  NXRT_DRIFT_ASIN = 64,
  NXRT_DRIFT_ACOS = 65,
  NXRT_DRIFT_ACOSH = 66,
  NXRT_DRIFT_ATANH = 67,
  NXRT_DRIFT_ERF = 68,
};

// Parametric unary operations used by the primitive builder.
enum {
  NXRT_DRIFT_REGION_LEAKY_RELU = 46,
  NXRT_DRIFT_REGION_ELU = 47,
  NXRT_DRIFT_REGION_CELU = 48,
  NXRT_DRIFT_REGION_THRESHOLD_RELU = 49,
};


NXRT_DRIFT_EXPORT int nxrt_drift_run(NxrtDriftGraph *graph,
                                     const void *const *inputs,
                                     void *const *outputs, char *error,
                                     size_t error_size);
// One immutable input may borrow a live mapped extent for this synchronous run.
// The port's input pointer and byte range must lie inside that extent.
typedef struct NxrtDriftInputMapping {
  size_t input_index;
  const void *base;
  size_t bytes;
} NxrtDriftInputMapping;
NXRT_DRIFT_EXPORT int nxrt_drift_run_mapped(
    NxrtDriftGraph *graph, const void *const *inputs, void *const *outputs,
    const NxrtDriftInputMapping *mapping, char *error, size_t error_size);
// Invoked once under the graph's run lock. Fill the complete input span and
// return zero on success. The callback must not retain the span or reenter the graph.
typedef int (*NxrtDriftFillInput)(void *context, void *data, size_t bytes);
// The input slot is supplied by the callback. Returns 2 if direct filling is
// unsupported for the slot, without calling fill or executing the graph.
NXRT_DRIFT_EXPORT int nxrt_drift_run_filled(
    NxrtDriftGraph *graph, const void *const *inputs, void *const *outputs,
    size_t input_index, NxrtDriftFillInput fill, void *context, char *error,
    size_t error_size);
NXRT_DRIFT_EXPORT void nxrt_drift_release(NxrtDriftGraph *graph);

#ifdef __cplusplus
}
#endif
#undef NXRT_DRIFT_EXPORT
#endif
