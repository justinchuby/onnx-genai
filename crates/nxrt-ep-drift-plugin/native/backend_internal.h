#ifndef NXRT_ML_DRIFT_BACKEND_INTERNAL_H_
#define NXRT_ML_DRIFT_BACKEND_INTERNAL_H_

#include "mldrift.h"

#include <cstring>
#include <memory>
#include <map>
#include <mutex>
#include <utility>
#include <span>
#include <stdexcept>
#include <vector>

#include "absl/status/status.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/tensor.h"

namespace nxrt_drift {

struct TensorPort {
  ml_drift::BHWC shape;
  ml_drift::DataType dtype = ml_drift::DataType::kFloat32;
};

class SharedTensor {
public:
  virtual ~SharedTensor() = default;
  virtual void *Data() const = 0;
  virtual uint64_t DeviceReads() const = 0;
  virtual uint64_t DeviceWrites() const = 0;
};

class HostImportBinding {
public:
  virtual ~HostImportBinding() = default;
  virtual void Invalidate() noexcept = 0;
};

// Device-specific imported handles are owned by the immutable host buffer.
struct HostImportCache {
  std::mutex mutex;
  std::map<std::pair<size_t, size_t>, std::shared_ptr<void>> ranges;
  std::map<std::pair<size_t, size_t>, std::shared_ptr<void>> aligned_copies;
  // Access is serialized by the owning FFI device.
  std::map<HostImportBinding *, std::weak_ptr<HostImportBinding>> bindings;
};

struct MappedInput {
  size_t input_index;
  const void *base;
  size_t bytes;
  const std::shared_ptr<HostImportCache> *cache = nullptr;
};

class Backend;

struct SharedGraphRun {
  Backend *backend;
  std::span<const TensorPort> input_ports, output_ports;
  std::span<const ml_drift::ValueId> input_ids, output_ids;
  std::span<const std::shared_ptr<SharedTensor>> inputs, outputs;
};

class Backend {
public:
  virtual ~Backend() = default;
  virtual std::shared_ptr<SharedTensor> AllocateSharedTensor(size_t) {
    throw std::runtime_error("The selected ML Drift backend does not expose "
                             "shared tensor allocations");
  }
  virtual const ml_drift::GpuInfo &Info() const = 0;
  virtual uint32_t MaxWorkgroupBytes() const { return 0; }
  virtual void Compile(const ml_drift::CreateGpuModelInfo &,
                       ml_drift::GpuModel &) = 0;
  virtual void Run(const std::vector<TensorPort> &input_ports,
                   const std::vector<TensorPort> &output_ports,
                   const std::vector<ml_drift::ValueId> &input_ids,
                   const std::vector<ml_drift::ValueId> &output_ids,
                   const void *const *inputs, void *const *outputs) = 0;
  // Mappings are ordered by input index, with at most one per input.
  virtual void RunMapped(const std::vector<TensorPort> &input_ports,
                         const std::vector<TensorPort> &output_ports,
                         const std::vector<ml_drift::ValueId> &input_ids,
                         const std::vector<ml_drift::ValueId> &output_ids,
                         const void *const *inputs, void *const *outputs,
                         std::span<const MappedInput>) {
    Run(input_ports, output_ports, input_ids, output_ids, inputs, outputs);
  }
  virtual bool SupportsSharedBatch() const { return false; }
  // Runs graphs in order and waits for the results. False leaves every
  // executable and bound buffer ready for ordinary synchronous execution.
  virtual bool RunSharedBatch(std::span<const SharedGraphRun>) { return false; }
  // Borrow the exact logical storage under the caller's graph run lock.
  virtual void *WritableInput(const TensorPort &, ml_drift::ValueId, size_t) {
    return nullptr;
  }
};

// Each shared library links exactly one implementation of CreateBackend.
std::unique_ptr<Backend> CreateBackend();
void Check(const char *action, const absl::Status &status);
ml_drift::TensorFloat32 InputTensor(const ml_drift::BHWC &shape,
                                    const void *input);
ml_drift::TensorInt32 IndexTensor(const ml_drift::BHWC &shape,
                                  const void *input);
template <class Read>
void Download(const TensorPort &port, void *output, Read read,
              const char *action) {
  const auto copy = [&](auto tensor) {
    tensor.shape = port.shape;
    Check(action, read(&tensor));
    if (tensor.data.size() != static_cast<size_t>(port.shape.DimensionsProduct()))
      throw std::runtime_error("ML Drift output has an unexpected element count");
    std::memcpy(output, tensor.data.data(),
                tensor.data.size() * sizeof(*tensor.data.data()));
  };
  if (port.dtype == ml_drift::DataType::kInt32)
    copy(ml_drift::TensorInt32{});
  else
    copy(ml_drift::TensorFloat32{});
}

} // namespace nxrt_drift
namespace nxrt_drift_ffi {
struct DeviceState;
}

struct NxrtDriftExecutable {
  std::shared_ptr<nxrt_drift_ffi::DeviceState> device;
  std::unique_ptr<nxrt_drift::Backend> backend;
  std::vector<nxrt_drift::TensorPort> input_ports;
  std::vector<nxrt_drift::TensorPort> output_ports;
  std::vector<ml_drift::ValueId> inputs;
  std::vector<ml_drift::ValueId> outputs;

  NxrtDriftExecutable() = default;
  explicit NxrtDriftExecutable(std::unique_ptr<nxrt_drift::Backend> backend)
      : backend(std::move(backend)) {}
};

#endif
