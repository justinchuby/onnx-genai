#include "drift_ffi_internal.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <mutex>
#include <span>
#include <stdexcept>

#include "ml_drift/common/gpu_model_builder.h"

namespace nxrt_drift {
void Check(const char *action, const absl::Status &status) {
  if (!status.ok()) {
    throw std::runtime_error(std::string(action) + ": " + status.ToString());
  }
}

ml_drift::TensorFloat32 InputTensor(const ml_drift::BHWC &shape,
                                    const void *input) {
  ml_drift::TensorFloat32 tensor;
  tensor.shape = shape;
  const auto *values = static_cast<const float *>(input);
  tensor.data.assign(values, values + shape.DimensionsProduct());
  return tensor;
}

// Pack dense FP32 or INT32 into the buffer descriptor's DSHWBC4 order.
template <typename T>
static ml_drift::TensorHandle AddBufferConstant(
    ml_drift::GpuModelBuilder &builder, const ml_drift::GpuInfo &info,
    const ml_drift::BHWC &shape, const T *source) {
  using namespace ml_drift;
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, int32_t>);
  constexpr bool is_float = std::is_same_v<T, float>;
  constexpr DataType dtype = is_float ? DataType::kFloat32 : DataType::kInt32;
  TensorDescriptor descriptor(
      dtype, TensorStorageType::kBuffer,
      shape.b == 1 ? Layout::kHWC : Layout::kBHWC,
      TensorDescriptor::PhysicalLayout1D::kDCHWBC4);
  descriptor.SetBHWCShape(shape);
  const auto capacity = descriptor.CanCreateTensorWithShape(info, descriptor.GetBHWDCShape());
  if (!capacity.ok()) {
    if constexpr (is_float) {
      return builder.AddConstantTensor(InputTensor(shape, source), dtype);
    } else {
      Check("Bind ML Drift resident INT32 initializer", capacity);
    }
  }

  constexpr size_t lanes = 4;
  const size_t spatial = size_t(shape.h) * shape.w;
  const size_t batches = shape.b;
  const size_t channels = shape.c;
  const size_t slices = (channels + lanes - 1) / lanes;
  std::vector<uint8_t> packed(descriptor.GetMemorySizeInBytes());
  if (spatial == 1 && batches == 1) {
    std::memcpy(packed.data(), source, channels * sizeof(T));
  } else {
    auto *destination = packed.data();
    for (size_t slice = 0; slice < slices; ++slice) {
      const size_t channel = slice * lanes;
      const size_t bytes = std::min(lanes, channels - channel) * sizeof(T);
      for (size_t pixel = 0; pixel < spatial; ++pixel) {
        for (size_t batch = 0; batch < batches; ++batch) {
          const size_t offset = (batch * spatial + pixel) * channels + channel;
          std::memcpy(destination, source + offset, bytes);
          destination += lanes * sizeof(T);
        }
      }
    }
  }
  descriptor.SetData(std::move(packed));
  return builder.AddConstantTensor(std::move(descriptor));
}

ml_drift::TensorHandle AddFloatBufferConstant(ml_drift::GpuModelBuilder &builder,
    const ml_drift::GpuInfo &info, const ml_drift::BHWC &shape, const float *source) {
  return AddBufferConstant(builder, info, shape, source);
}

ml_drift::TensorInt32 IndexTensor(const ml_drift::BHWC &shape,
                                 const void *input) {
  ml_drift::TensorInt32 tensor;
  tensor.shape = shape;
  tensor.data.resize(shape.DimensionsProduct());
  std::memcpy(tensor.data.data(), input, tensor.data.size() * sizeof(int32_t));
  return tensor;
}

} // namespace nxrt_drift

namespace {
void SetError(char *buffer, size_t size, const char *message) {
  if (buffer && size)
    std::snprintf(buffer, size, "%s", message);
}

}  // namespace

struct NxrtDriftSharedTensor {
  std::shared_ptr<nxrt_drift::SharedTensor> tensor;
};

namespace nxrt_drift_ffi {

int RunHost(NxrtDriftExecutable *graph, const void *const *inputs,
                              void *const *outputs, char *error,
                              size_t error_size) {
  return RunHostMapped(graph, inputs, outputs, nullptr, error, error_size);
}

static int RunGraph(
    NxrtDriftExecutable *graph, const void *const *inputs, void *const *outputs,
    const NxrtDriftInputMapping *mapping, size_t fill_index,
    NxrtDriftFillInput fill, void *context, char *error, size_t error_size) {
  try {
    if (!graph || !inputs || !outputs) {
      throw std::invalid_argument("Invalid ML Drift run arguments");
    }
    for (size_t i = 0; i < graph->inputs.size(); ++i) {
      if (!inputs[i] && !(fill && i == fill_index))
        throw std::invalid_argument("Null ML Drift input");
    }
    for (size_t i = 0; i < graph->outputs.size(); ++i) {
      if (!outputs[i])
        throw std::invalid_argument("Null ML Drift output");
    }
    std::lock_guard<std::mutex> guard(graph->run_lock);
    if (mapping && (mapping->input_index >= graph->inputs.size() ||
                    !mapping->base || !mapping->bytes)) {
      throw std::invalid_argument("Invalid immutable ML Drift input mapping");
    }
    std::vector<const void *> filled_inputs;
    if (fill) {
      if (fill_index >= graph->inputs.size())
        throw std::invalid_argument("ML Drift fill input index is outside the graph ports");
      const auto &port = graph->input_ports[fill_index];
      const size_t bytes = size_t(port.shape.DimensionsProduct()) * sizeof(uint32_t);
      auto *storage = graph->backend->WritableInput(port, graph->inputs[fill_index], bytes);
      if (!storage) return 2;
      filled_inputs.assign(inputs, inputs + graph->inputs.size());
      if (fill(context, storage, bytes) != 0)
        throw std::runtime_error("ML Drift input fill callback rejected the graph buffer");
      filled_inputs[fill_index] = storage;
      inputs = filled_inputs.data();
    }
    nxrt_drift::MappedInput view{};
    if (mapping) {
      view = {mapping->input_index, mapping->base, mapping->bytes};
    }
    graph->backend->RunMapped(graph->input_ports, graph->output_ports,
                              graph->inputs, graph->outputs, inputs, outputs,
                              std::span(&view, mapping ? 1 : 0));
    return 0;
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return 1;
  }
}

int RunHostMapped(
    NxrtDriftExecutable *graph, const void *const *inputs, void *const *outputs,
    const NxrtDriftInputMapping *mapping, char *error, size_t error_size) {
  return RunGraph(graph, inputs, outputs, mapping, 0, nullptr, nullptr, error, error_size);
}

int RunHostFilled(
    NxrtDriftExecutable *graph, const void *const *inputs, void *const *outputs,
    size_t input_index, NxrtDriftFillInput fill, void *context, char *error,
    size_t error_size) {
  if (!fill) {
    SetError(error, error_size, "ML Drift graph input fill callback is null");
    return 1;
  }
  return RunGraph(graph, inputs, outputs, nullptr, input_index, fill, context, error, error_size);
}

NxrtDriftSharedTensor *
AllocateSharedTensor(size_t bytes, void **data, char *error,
                                  size_t error_size) {
  if (data)
    *data = nullptr;
  try {
    if (!data || !bytes) {
      throw std::invalid_argument("ML Drift shared tensor requires nonzero "
                                  "bytes and an address output");
    }
    auto owner = std::make_unique<NxrtDriftSharedTensor>();
    owner->tensor = nxrt_drift::CreateBackend()->AllocateSharedTensor(bytes);
    *data = owner->tensor->Data();
    return owner.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

void
ReleaseSharedTensor(NxrtDriftSharedTensor *tensor) {
  delete tensor;
}

void
SharedTensorTransfers(const NxrtDriftSharedTensor *tensor,
                                   uint64_t *device_reads,
                                   uint64_t *device_writes) {
  if (device_reads)
    *device_reads = tensor ? tensor->tensor->DeviceReads() : 0;
  if (device_writes)
    *device_writes = tensor ? tensor->tensor->DeviceWrites() : 0;
}

}  // namespace nxrt_drift_ffi
