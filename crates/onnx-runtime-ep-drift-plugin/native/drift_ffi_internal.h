// SPDX-License-Identifier: MIT
#ifndef NXRT_ML_DRIFT_FFI_INTERNAL_H_
#define NXRT_ML_DRIFT_FFI_INTERNAL_H_

#include "mldrift.h"
#include "backend_internal.h"
#include "ml_drift/common/gpu_model_builder.h"

#include <algorithm>
#include <mutex>
#include <new>
#include <utility>

namespace nxrt_drift {
ml_drift::TensorHandle AddFloatBufferConstant(ml_drift::GpuModelBuilder &builder,
    const ml_drift::GpuInfo &info, const ml_drift::BHWC &shape, const float *source);
}

namespace nxrt_drift_ffi {

#if defined(__GNUC__) || defined(__clang__)
#define NXRT_DRIFT_INTERNAL __attribute__((visibility("hidden")))
#else
#define NXRT_DRIFT_INTERNAL
#endif
NXRT_DRIFT_INTERNAL int RunHost(NxrtDriftExecutable *graph,
                                     const void *const *inputs,
                                     void *const *outputs, char *error,
                                     size_t error_size);
NXRT_DRIFT_INTERNAL int RunHostMapped(
    NxrtDriftExecutable *graph, const void *const *inputs, void *const *outputs,
    const NxrtDriftInputMapping *mapping, char *error, size_t error_size);
NXRT_DRIFT_INTERNAL int RunHostFilled(
    NxrtDriftExecutable *graph, const void *const *inputs, void *const *outputs,
    size_t input_index, NxrtDriftFillInput fill, void *context, char *error,
    size_t error_size);
NXRT_DRIFT_INTERNAL NxrtDriftSharedTensor *
AllocateSharedTensor(size_t bytes, void **data, char *error,
                                  size_t error_size);
NXRT_DRIFT_INTERNAL void
ReleaseSharedTensor(NxrtDriftSharedTensor *tensor);
NXRT_DRIFT_INTERNAL void
SharedTensorTransfers(const NxrtDriftSharedTensor *tensor,
                                   uint64_t *device_reads,
                                   uint64_t *device_writes);
NXRT_DRIFT_INTERNAL const char *BackendName(void);
#undef NXRT_DRIFT_INTERNAL


// The mutex serializes buffer transfers and execution on a device. Backend
// contexts can have thread affinity. Only a backend advertising thread transfer
// permits moving the device and its children under exclusive ownership.
struct DeviceState {
  std::unique_ptr<nxrt_drift::Backend> backend;
  std::mutex mutex;
};

class Unavailable : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

[[noreturn]] inline void Unsupported(const char *message) {
  throw Unavailable(message);
}

inline NxrtDriftStatus Error(NxrtDriftError error, NxrtDriftStatus code,
                            const char *message) noexcept {
  if (error.data && error.capacity) {
    const size_t bytes = std::min(std::strlen(message), error.capacity - 1);
    std::memcpy(error.data, message, bytes);
    error.data[bytes] = '\0';
  }
  return code;
}

template <class Work>
NxrtDriftStatus Guard(NxrtDriftError error, Work &&work) noexcept {
  try {
    std::forward<Work>(work)();
    return NXRT_DRIFT_FFI_OK;
  } catch (const Unavailable &failure) {
    return Error(error, NXRT_DRIFT_FFI_UNSUPPORTED, failure.what());
  } catch (const std::invalid_argument &failure) {
    return Error(error, NXRT_DRIFT_FFI_INVALID_ARGUMENT, failure.what());
  } catch (const std::bad_alloc &) {
    return Error(error, NXRT_DRIFT_FFI_OUT_OF_MEMORY,
                 "ML Drift could not allocate memory; reduce the requested extent");
  } catch (const std::exception &failure) {
    return Error(error, NXRT_DRIFT_FFI_DEVICE_ERROR, failure.what());
  } catch (...) {
    return Error(error, NXRT_DRIFT_FFI_DEVICE_ERROR,
                 "ML Drift backend raised an unknown error; recreate the device");
  }
}

NxrtDriftStatus OpenDevice(uint32_t, NxrtDriftDevice **, NxrtDriftError);
void ReleaseDevice(NxrtDriftDevice *);
NxrtDriftStatus DeviceInfo(const NxrtDriftDevice *, NxrtDriftDeviceInfo *,
                          NxrtDriftError);
NxrtDriftStatus AllocateBuffer(NxrtDriftDevice *, size_t, uint32_t,
                              NxrtDriftBuffer **, NxrtDriftError);
NxrtDriftStatus ImportHostBuffer(NxrtDriftDevice *, const void *, size_t,
                                NxrtDriftBuffer **, NxrtDriftError);
void ReleaseBuffer(NxrtDriftBuffer *);
NxrtDriftStatus BufferHostAddress(NxrtDriftBuffer *, void **, NxrtDriftError);
NxrtDriftStatus WriteBuffer(NxrtDriftBufferSpan, const void *, NxrtDriftError);
NxrtDriftStatus ReadBuffer(NxrtDriftBufferSpan, void *, NxrtDriftError);

NxrtDriftStatus CreateBuilder(NxrtDriftDevice *, NxrtDriftBuilder **,
                              NxrtDriftError);
void ReleaseBuilder(NxrtDriftBuilder *);
NxrtDriftStatus Input(NxrtDriftBuilder *, const NxrtDriftTensorDesc *,
                      NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus Constant(NxrtDriftBuilder *, const NxrtDriftTensorDesc *,
                         const void *, size_t, NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus Reshape(NxrtDriftBuilder *, NxrtDriftValue, const int32_t *,
                        NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus Transpose(NxrtDriftBuilder *, NxrtDriftValue, const uint32_t *,
                          NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus Tile(NxrtDriftBuilder *, NxrtDriftValue, const int32_t *,
                     NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus Concat(NxrtDriftBuilder *, const NxrtDriftValue *, size_t,
                       uint32_t, NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus Slice(NxrtDriftBuilder *, NxrtDriftValue, const int32_t *,
                      const int32_t *, const int32_t *, NxrtDriftValue *,
                      NxrtDriftError);
NxrtDriftStatus Pad(NxrtDriftBuilder *, NxrtDriftValue, const int32_t *,
                    const int32_t *, uint32_t, uint32_t, NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus Unary(NxrtDriftBuilder *, NxrtDriftUnary, NxrtDriftValue,
                      NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus Binary(NxrtDriftBuilder *, NxrtDriftBinary, NxrtDriftValue,
                       NxrtDriftValue, NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus Reduce(NxrtDriftBuilder *, NxrtDriftReduction, NxrtDriftValue,
                       uint32_t, NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus Softmax(NxrtDriftBuilder *, NxrtDriftValue, NxrtDriftValue *,
                        NxrtDriftError);
NxrtDriftStatus Matmul(NxrtDriftBuilder *, NxrtDriftValue, NxrtDriftValue,
                       NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus RmsNormalization(NxrtDriftBuilder *, NxrtDriftValue, float,
                                 NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus FullyConnected(NxrtDriftBuilder *, NxrtDriftValue, uint32_t, void *,
                               NxrtDriftFillWeightsV1, NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus CastWords(NxrtDriftBuilder *, NxrtDriftValue, int32_t, uint32_t, uint32_t,
                          NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus ValueDesc(NxrtDriftBuilder *, NxrtDriftValue, NxrtDriftTensorDesc *,
                          NxrtDriftError);
ml_drift::TensorHandle LowerLog(ml_drift::GpuModelBuilder &, const ml_drift::TensorHandle &,
                               const ml_drift::GpuInfo &);
ml_drift::TensorHandle ImportI64Words(ml_drift::GpuModelBuilder &, const ml_drift::TensorHandle &);
ml_drift::TensorHandle ConvertFloat16Words(ml_drift::GpuModelBuilder &,
    const ml_drift::TensorHandle &, int32_t, bool, bool);
NxrtDriftStatus Shader(NxrtDriftBuilder *, const NxrtDriftShaderV1 *,
                       NxrtDriftValue *, NxrtDriftError);
NxrtDriftStatus Compile(NxrtDriftBuilder *, const NxrtDriftValue *, size_t,
                        NxrtDriftExecutable **, NxrtDriftError);
void ReleaseExecutable(NxrtDriftExecutable *);
NxrtDriftStatus Execute(NxrtDriftDevice *, const NxrtDriftDispatch *, size_t,
                       NxrtDriftError);

}  // namespace nxrt_drift_ffi

struct NxrtDriftDevice {
  std::shared_ptr<nxrt_drift_ffi::DeviceState> device;
};

#endif  // NXRT_ML_DRIFT_FFI_INTERNAL_H_
