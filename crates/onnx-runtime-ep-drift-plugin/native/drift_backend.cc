#include "drift_ffi_internal.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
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

class FixedGridOperation final : public ml_drift::GPUOperation {
 public:
  explicit FixedGridOperation(ml_drift::int3 grid,
                              std::optional<ml_drift::int3> fixed_group = std::nullopt)
      : grid_(grid), group_(fixed_group) {
    if (group_) work_group_size_ = *group_;
  }

  ml_drift::int3 GetGridSize() const override { return grid_; }

  std::vector<ml_drift::int3> GetPossibleKernelWorkGroups(
      ml_drift::TuningType tuning, const ml_drift::GpuInfo &gpu,
      const ml_drift::KernelInfo &kernel) const override {
    if (group_) return {*group_};
    return GPUOperation::GetPossibleKernelWorkGroups(tuning, gpu, kernel);
  }

 private:
  ml_drift::int3 grid_;
  std::optional<ml_drift::int3> group_;
};

// Source layout is one little-endian INT64 value per width coordinate.
static ml_drift::TensorHandle LowerI64ToF32(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source) {
  using namespace ml_drift;
  const auto shape = source.tensor_desc.GetBHWCShape();
  const auto output = builder.AddTensor(BHWC(1, 1, shape.w, 1), DataType::kFloat32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("source", source.tensor_desc);
  op->AddDstTensor("output", output.tensor_desc);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  // Convert the two's-complement words to a magnitude. Keep the last bit
  // shifted out and whether any earlier bit was set for ties-to-even.
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.output.Width()) {
    return;
  }
  int4 words = args.source.Read(x, 0, 0);
  bool negative = words.y < 0;
  uint low = ucl::Reinterpret<int, uint>(words.x);
  uint high = ucl::Reinterpret<int, uint>(words.y);
  if (negative) {
    low = ~low + 1u;
    high = ~high;
    if (low == 0u) {
      high = high + 1u;
    }
  }
  uint guard_bit = 0u;
  uint sticky = 0u;
  float scale = 1.0f;
  while (high != 0u || low >= 16777216u) {
    sticky = sticky | guard_bit;
    guard_bit = low & 1u;
    low = (low >> 1u) | (high << 31u);
    high = high >> 1u;
    scale = scale * 2.0f;
  }
  low = low + (guard_bit & (sticky | (low & 1u)));
  float4 result;
  result.x = ucl::Convert<float>(low) * scale;
  if (negative) {
    result.x = -result.x;
  }
  result.y = 0.0f;
  result.z = 0.0f;
  result.w = 0.0f;
  args.output.Write(result, x, 0, 0);
}
)";
  builder.AddGpuOperation(std::vector<TensorHandle>{source}, output,
                          std::move(op), "onnx_i64_to_f32");
  return output;
}

namespace {

using namespace ml_drift;

std::unique_ptr<FixedGridOperation> FlatOutputProgram(const TensorHandle &output) {
  const int slices = (output.tensor_desc.GetBHWCShape().c + 3) / 4;
  const int grid_x = std::min(slices, 1024);
  const int rows = (slices + grid_x - 1) / grid_x;
  const int grid_y = std::min(rows, 1024);
  auto op = std::make_unique<FixedGridOperation>(
      int3(grid_x, grid_y, (rows + grid_y - 1) / grid_y));
  op->AddDstTensor("dst", output.tensor_desc);
  op->args_.AddInt("grid_x", grid_x);
  op->args_.AddInt("grid_y", grid_y);
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.grid_x || y >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + y) * args.grid_x + x;
  if (slice >= args.dst.Slices()) return;
)";
  return op;
}

TensorHandle UnpackFloat16Words(GpuModelBuilder &builder,
                                const TensorHandle &source, int elements,
                                bool bfloat) {
  const auto output = builder.AddTensor(BHWC(1, 1, 1, elements), DataType::kFloat32);
  auto op = FlatOutputProgram(output);
  op->AddSrcTensor("src", source.tensor_desc);
  op->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.dst.Channels()) continue;
    int word = i / 2;
    uint packed_bits = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, word / 4)[word % 4]);
    uint bits = (packed_bits >> ucl::Convert<uint>(16 * (i % 2))) & 0xffffu;
)";
  if (bfloat) {
    op->code_ += "    uint widened = bits << 16u;\n";
  } else {
    op->code_ += R"(
    uint fraction = bits & 0x03ffu;
    uint sign = (bits & 0x8000u) << 16u;
    uint exponent = (bits >> 10u) & 31u;
    uint widened = sign;
    if (exponent == 31u) {
      widened = sign | 0x7f800000u | (fraction << 13u);
      if (fraction != 0u) widened |= 0x00400000u;
    } else if (exponent != 0u) {
      widened = sign | ((exponent + 112u) << 23u) | (fraction << 13u);
    } else if (fraction != 0u) {
      // The smallest nonzero FP16 value is a normal FP32 value.
      uint power = 113u;
      while (fraction < 0x0400u) {
        fraction <<= 1u;
        power -= 1u;
      }
      widened = sign | (power << 23u) | ((fraction & 0x03ffu) << 13u);
    }
)";
  }
  op->code_ += R"(
    result[lane] = ucl::Reinterpret<uint, float>(widened);
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
  builder.AddGpuOperation({source}, output, std::move(op), "onnx_unpack_float16_words");
  return output;
}

TensorHandle PackFloat16Words(GpuModelBuilder &builder,
                              const TensorHandle &source, int elements,
                              bool bfloat) {
  const auto output = builder.AddTensor(BHWC(1, 1, 1, (elements + 1) / 2),
                                        DataType::kInt32);
  auto op = FlatOutputProgram(output);
  op->AddSrcTensor("src", source.tensor_desc);
  op->code_ += R"(
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.dst.Channels()) continue;
    uint packed_bits = 0u;
    for (int part = 0; part < 2; ++part) {
      int index = word * 2 + part;
      if (index >= args.src.Channels()) continue;
)";
  op->code_ += R"(
      uint bits = ucl::Reinterpret<float, uint>(args.src.Read(0, 0, index / 4)[index % 4]);
      uint exponent = (bits >> 23u) & 0xffu;
      uint fraction = bits & 0x007fffffu;
)";
  if (bfloat) {
    op->code_ += R"(
      uint narrowed = (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;
      if (exponent == 255u && fraction != 0u) { narrowed = (bits >> 16u) | 0x0040u; }
)";
  } else {
    op->code_ += R"(
      uint sign = (bits >> 16u) & 0x8000u;
      uint narrowed = sign;
      int power = ucl::Convert<int>(exponent) - 127;
      if (exponent == 255u) {
        narrowed |= 0x7c00u;
        if (fraction != 0u) { narrowed |= 0x0200u | (fraction >> 13u); }
      } else if (power > 15) {
        narrowed |= 0x7c00u;
      } else if (power >= -25) {
        uint shift = ucl::Convert<uint>(13 + max(0, -14 - power));
        uint significand = fraction | 0x00800000u;
        uint halfway = 1u << (shift - 1u);
        uint truncated = significand >> shift;
        uint remainder = significand & ((1u << shift) - 1u);
        if (remainder > halfway || (remainder == halfway && (truncated & 1u) != 0u)) {
          truncated += 1u;
        }
        uint exponent_base = 0u;
        if (power >= -14) { exponent_base = ucl::Convert<uint>(power + 14) << 10u; }
        narrowed |= exponent_base + truncated;
      }
)";
  }
  op->code_ += R"(
      packed_bits |= narrowed << ucl::Convert<uint>(16 * part);
    }
    result[lane] = ucl::Reinterpret<uint, int>(packed_bits);
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
  builder.AddGpuOperation({source}, output, std::move(op), "onnx_pack_float16_words");
  return output;
}

} // namespace

namespace nxrt_drift_ffi {
ml_drift::TensorHandle ImportI64Words(ml_drift::GpuModelBuilder &builder,
                                     const ml_drift::TensorHandle &source) {
  return LowerI64ToF32(builder, source);
}

ml_drift::TensorHandle ConvertFloat16Words(ml_drift::GpuModelBuilder &builder,
    const ml_drift::TensorHandle &source, int32_t elements, bool bfloat, bool unpack) {
  return unpack ? UnpackFloat16Words(builder, source, elements, bfloat)
                : PackFloat16Words(builder, source, elements, bfloat);
}
}  // namespace nxrt_drift_ffi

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
    graph->backend->RunMapped(graph->input_ports, graph->output_ports,
                              graph->inputs, graph->outputs, inputs, outputs,
                              std::span(mapping, mapping ? 1 : 0));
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
