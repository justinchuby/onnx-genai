// SPDX-License-Identifier: MIT
#include "drift_ffi_internal.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/kernels/strided_slice.h"

struct NxrtDriftBuilder {
  std::shared_ptr<nxrt_drift_ffi::DeviceState> device;
  std::unique_ptr<nxrt_drift::Backend> backend;
  std::unique_ptr<ml_drift::GpuModelBuilder> graph;
  std::vector<ml_drift::TensorHandle> values;
  std::vector<ml_drift::ValueId> inputs;
  std::vector<nxrt_drift::TensorPort> input_ports;
  std::unordered_set<ml_drift::ValueId> imports;
  bool poisoned = false;
};

namespace nxrt_drift_ffi {
namespace {
using ml_drift::Axis;
using ml_drift::BHWC;
using ml_drift::DataType;
using ml_drift::GpuModelBuilder;
using ml_drift::GPUOperation;
using ml_drift::OperationType;
using ml_drift::TensorHandle;
using ml_drift::int3;

constexpr std::array<Axis, 4> kAxes{
    Axis::kBatch, Axis::kHeight, Axis::kWidth, Axis::kChannels};
constexpr int64_t kIndexLimit = std::numeric_limits<int32_t>::max() - 3;

void Require(bool condition, const char *message) {
  if (!condition) throw std::invalid_argument(message);
}

std::array<int32_t, 4> Dimensions(const BHWC &shape) {
  return {shape.b, shape.h, shape.w, shape.c};
}

BHWC Shape(const int32_t *dims) {
  Require(dims != nullptr, "Drift requires four positive BHWC dimensions");
  int64_t elements = 1;
  for (size_t axis = 0; axis < kAxes.size(); ++axis) {
    Require(dims[axis] > 0 && elements <= kIndexLimit / dims[axis],
            "Drift BHWC tensor exceeds the positive signed index range");
    elements *= dims[axis];
  }
  const int64_t padded_channels = (int64_t(dims[3]) + 3) / 4 * 4;
  Require(elements / dims[3] <= kIndexLimit / padded_channels,
          "Drift BHWC tensor with channel padding exceeds GPU indexing capacity");
  return BHWC(dims[0], dims[1], dims[2], dims[3]);
}

DataType Scalar(NxrtDriftScalar scalar) {
  switch (scalar) {
    case NXRT_DRIFT_FFI_F32: return DataType::kFloat32;
    case NXRT_DRIFT_FFI_I32: return DataType::kInt32;
    case NXRT_DRIFT_FFI_F16:
      Unsupported("This Drift backend requires FP32 or INT32 graph storage");
    default: throw std::invalid_argument("Unknown Drift scalar storage type");
  }
}

void RequireFloat(const TensorHandle &tensor, const char *operation) {
  if (tensor.tensor_desc.GetDataType() != DataType::kFloat32)
    Unsupported(operation);
}

const TensorHandle &Value(const NxrtDriftBuilder &builder, NxrtDriftValue value) {
  Require(value < builder.values.size(),
          "Drift value is unknown to this builder; bind an existing value");
  return builder.values[value];
}

void CheckRoom(const NxrtDriftBuilder &builder, size_t count) {
  Require(count <= size_t(kIndexLimit) - builder.values.size(),
          "Drift builder value count exceeds the signed value index range");
}

NxrtDriftValue Append(NxrtDriftBuilder &builder, TensorHandle value) {
  const auto index = static_cast<NxrtDriftValue>(builder.values.size());
  builder.values.push_back(std::move(value));
  return index;
}

template <class Work>
NxrtDriftStatus Mutate(NxrtDriftBuilder *builder, NxrtDriftError error,
                       Work &&work) {
  return Guard(error, [&] {
    Require(builder && builder->graph && !builder->poisoned,
            "Drift builder is missing, poisoned, or already compiled; create a new builder");
    builder->poisoned = true;
    work(*builder, *builder->graph);
    builder->poisoned = false;
  });
}

template <class Work>
NxrtDriftStatus Emit(NxrtDriftBuilder *builder, NxrtDriftValue *out,
                     NxrtDriftError error, Work &&work) {
  return Mutate(builder, error, [&](auto &context, auto &graph) {
    Require(out != nullptr, "Drift builder requires a destination for the new value");
    CheckRoom(context, 1);
    *out = Append(context, work(context, graph));
  });
}

template <class Tensor>
TensorHandle MakeConstant(GpuModelBuilder &graph, const ml_drift::GpuInfo &gpu,
                          const BHWC &shape, DataType dtype, const void *data,
                          size_t bytes) {
  Tensor tensor;
  tensor.shape = shape;
  tensor.data.resize(shape.DimensionsProduct());
  std::memcpy(tensor.data.data(), data, bytes);
  ml_drift::TensorDescriptor descriptor(
      dtype, ml_drift::TensorStorageType::kBuffer,
      shape.b == 1 ? ml_drift::Layout::kHWC : ml_drift::Layout::kBHWC);
  nxrt_drift::Check("Select Drift constant storage",
                    descriptor.UpdateToSupportedStorageType(gpu, shape));
  descriptor.UploadData(tensor);
  return graph.AddConstantTensor(std::move(descriptor));
}

template <class Enum, size_t N>
Enum Primitive(uint32_t value, const std::array<Enum, N> &values,
               const char *message) {
  Require(value < values.size(), message);
  return values[value];
}

class ShaderOperation final : public GPUOperation {
 public:
  ShaderOperation(std::optional<int3> grid, std::optional<int3> group)
      : grid_(grid), group_(group) {
    tensor_to_grid_ = ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
    if (group_) work_group_size_ = *group_;
  }

  int3 GetGridSize() const override {
    return grid_ ? *grid_ : GPUOperation::GetGridSize();
  }

  std::vector<int3> GetPossibleKernelWorkGroups(
      ml_drift::TuningType tuning, const ml_drift::GpuInfo &gpu,
      const ml_drift::KernelInfo &kernel) const override {
    if (group_) return {*group_};
    return GPUOperation::GetPossibleKernelWorkGroups(tuning, gpu, kernel);
  }

 private:
  std::optional<int3> grid_;
  std::optional<int3> group_;
};

std::optional<int3> DispatchShape(const uint32_t dims[3], const char *message) {
  if (dims[0] == 0 && dims[1] == 0 && dims[2] == 0) return std::nullopt;
  for (size_t axis = 0; axis < 3; ++axis)
    Require(dims[axis] > 0 &&
                dims[axis] <= uint32_t(std::numeric_limits<int32_t>::max()),
            message);
  return int3(static_cast<int>(dims[0]), static_cast<int>(dims[1]),
              static_cast<int>(dims[2]));
}

bool Letter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

std::string ShaderName(const char *raw,
                       std::unordered_set<std::string_view> &names) {
  const std::string_view name = raw ? raw : "";
  Require(!name.empty() && Letter(name.front()) &&
              std::all_of(name.begin(), name.end(), [](char c) {
                return Letter(c) || (c >= '0' && c <= '9');
              }) &&
              names.insert(name).second,
          "Drift shader ports require distinct ASCII identifier names");
  return std::string(name);
}

}  // namespace

NxrtDriftStatus CreateBuilder(NxrtDriftDevice *device, NxrtDriftBuilder **out,
                             NxrtDriftError error) {
  return Guard(error, [&] {
    Require(device && out, "Drift builder requires an open device and a destination handle");
    auto builder = std::make_unique<NxrtDriftBuilder>();
    builder->device = device->device;
    builder->backend = nxrt_drift::CreateBackend();
    builder->graph = std::make_unique<GpuModelBuilder>(
        builder->backend->Info(), ml_drift::ModelHints(),
        ml_drift::CalculationsPrecision::kF32, ml_drift::TensorStorageType::kBuffer);
    *out = builder.release();
  });
}

void ReleaseBuilder(NxrtDriftBuilder *builder) { delete builder; }

NxrtDriftStatus Input(NxrtDriftBuilder *builder, const NxrtDriftTensorDesc *desc,
                      NxrtDriftValue *out, NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    Require(desc != nullptr, "Drift input requires a BHWC tensor descriptor");
    const auto shape = Shape(desc->bhwc);
    const auto dtype = Scalar(desc->scalar);
    const auto value = graph.AddTensor(shape, dtype);
    context.inputs.push_back(value.id);
    context.input_ports.push_back({shape, dtype});
    context.imports.insert(value.id);
    return value;
  });
}

NxrtDriftStatus Constant(NxrtDriftBuilder *builder, const NxrtDriftTensorDesc *desc,
                         const void *data, size_t bytes, NxrtDriftValue *out,
                         NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    Require(desc && data, "Drift constant requires a BHWC descriptor and dense data");
    const auto shape = Shape(desc->bhwc);
    const auto dtype = Scalar(desc->scalar);
    Require(bytes == size_t(shape.DimensionsProduct()) * sizeof(uint32_t),
            "Drift constant byte extent must exactly match the dense tensor");
    const auto &gpu = context.backend->Info();
    if (dtype == DataType::kFloat32 &&
        reinterpret_cast<uintptr_t>(data) % alignof(float) == 0) {
      auto value = nxrt_drift::AddFloatBufferConstant(
          graph, gpu, shape, static_cast<const float *>(data));
      context.imports.insert(value.id);
      return value;
    }
    const auto value = dtype == DataType::kFloat32
        ? MakeConstant<ml_drift::TensorFloat32>(graph, gpu, shape, dtype, data, bytes)
        : MakeConstant<ml_drift::TensorInt32>(graph, gpu, shape, dtype, data, bytes);
    context.imports.insert(value.id);
    return value;
  });
}

NxrtDriftStatus Reshape(NxrtDriftBuilder *builder, NxrtDriftValue input,
                        const int32_t bhwc[4], NxrtDriftValue *out,
                        NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    const auto &value = Value(context, input);
    const auto from = value.tensor_desc.GetBHWCShape();
    const auto shape = Shape(bhwc);
    Require(shape.DimensionsProduct() == from.DimensionsProduct(),
            "Drift reshape must preserve the number of elements");
    return from == shape ? value : graph.Reshape(value, shape);
  });
}

NxrtDriftStatus Transpose(NxrtDriftBuilder *builder, NxrtDriftValue input,
                          const uint32_t axes[4], NxrtDriftValue *out,
                          NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    constexpr std::array<uint32_t, 4> identity{0, 1, 2, 3};
    Require(axes && std::is_permutation(identity.begin(), identity.end(), axes),
            "Drift transpose requires a permutation of the four BHWC axes");
    const auto &value = Value(context, input);
    if (std::equal(identity.begin(), identity.end(), axes)) return value;
    const auto from = Dimensions(value.tensor_desc.GetBHWCShape());
    const std::array<int32_t, 4> permuted{
        from[axes[0]], from[axes[1]], from[axes[2]], from[axes[3]]};
    Shape(permuted.data());
    return graph.Transpose(value, BHWC(axes[0], axes[1], axes[2], axes[3]));
  });
}

NxrtDriftStatus Tile(NxrtDriftBuilder *builder, NxrtDriftValue input,
                     const int32_t bhwc[4], NxrtDriftValue *out,
                     NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    const auto &value = Value(context, input);
    const auto from = value.tensor_desc.GetBHWCShape();
    const auto shape = Shape(bhwc);
    const auto old = Dimensions(from);
    for (size_t axis = 0; axis < kAxes.size(); ++axis)
      Require(bhwc[axis] % old[axis] == 0,
              "Drift tile output extents must be multiples of the input extents");
    return from == shape ? value : graph.Tile(value, shape);
  });
}

NxrtDriftStatus Concat(NxrtDriftBuilder *builder, const NxrtDriftValue *inputs,
                       size_t count, uint32_t axis, NxrtDriftValue *out,
                       NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    Require(inputs && count > 0 && count <= size_t(kIndexLimit) &&
                axis < kAxes.size(),
            "Drift concat requires one or more inputs and a BHWC axis in [0, 4)");
    const auto &first = Value(context, inputs[0]);
    auto shape = Dimensions(first.tensor_desc.GetBHWCShape());
    shape[axis] = 0;
    std::vector<TensorHandle> tensors;
    tensors.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const auto &value = Value(context, inputs[i]);
      Require(first.tensor_desc.GetDataType() == value.tensor_desc.GetDataType(),
              "Drift concat requires matching input storage types");
      const auto next = Dimensions(value.tensor_desc.GetBHWCShape());
      for (size_t dim = 0; dim < kAxes.size(); ++dim)
        Require(dim == axis || shape[dim] == next[dim],
                "Drift concat input extents must match outside the selected axis");
      Require(shape[axis] <= kIndexLimit - next[axis],
              "Drift concat axis exceeds GPU indexing capacity");
      shape[axis] += next[axis];
      tensors.push_back(value);
    }
    Shape(shape.data());
    if (count == 1) return first;
    if (count == 2) return graph.Concat(tensors[0], tensors[1], kAxes[axis]);
    return graph.Concat(tensors, kAxes[axis]);
  });
}

NxrtDriftStatus Slice(NxrtDriftBuilder *builder, NxrtDriftValue input,
                      const int32_t starts[4], const int32_t ends[4],
                      const int32_t steps[4], NxrtDriftValue *out,
                      NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    Require(starts && ends && steps,
            "Drift slice requires BHWC start, end, and step arrays");
    auto source = Value(context, input);
    auto from = Dimensions(source.tensor_desc.GetBHWCShape());
    std::array<int32_t, 4> bases, limits, strides, sizes;
    for (size_t axis = 0; axis < kAxes.size(); ++axis) {
      const int64_t start = starts[axis], end = ends[axis], step = steps[axis];
      const int64_t extent = from[axis];
      const bool forward = step > 0 && end > start && end <= extent;
      const bool reverse = step < 0 && end < start && end >= -1;
      Require(start >= 0 && start < extent && (forward || reverse),
              "Drift slice requires a nonempty half-open range within each BHWC axis");
      const int64_t distance = forward ? end - start : start - end;
      const int64_t stride = forward ? step : -step;
      sizes[axis] = static_cast<int32_t>((distance + stride - 1) / stride);
      bases[axis] = static_cast<int32_t>(start);
      strides[axis] = sizes[axis] == 1 ? 1 : static_cast<int32_t>(step);
      // Drift binds the start of a reverse range from its ends field.
      limits[axis] = strides[axis] < 0 ? bases[axis]
                     : sizes[axis] == 1 ? bases[axis] + 1
                     : static_cast<int32_t>(end);
    }
    Shape(sizes.data());
    // Drift reads every lane in the last packed channel vector. Use the
    // spatial axis for reversed channels if any padding lanes would be read.
    const bool swap = strides[3] < 0 && sizes[3] % 4 != 0;
    const BHWC permutation(0, 1, 3, 2);
    if (swap) {
      constexpr size_t width = 2, channels = 3;
      std::swap(from[width], from[channels]);
      Shape(from.data());
      source = graph.Transpose(source, permutation);
      for (auto *dims : {&bases, &limits, &strides, &sizes})
        std::swap((*dims)[width], (*dims)[channels]);
    }
    const int64_t padded_channel = (int64_t(sizes[3]) + 3) / 4 * 4 - 1;
    Require(strides[3] <= 0 ||
                padded_channel * strides[3] + bases[3] <=
                    std::numeric_limits<int32_t>::max(),
            "Drift slice channel stride exceeds the padded GPU index range");
    const auto bhwc = [](const auto &a) { return BHWC(a[0], a[1], a[2], a[3]); };
    ml_drift::SliceAttributes attr;
    attr.starts = bhwc(bases);
    attr.ends = bhwc(limits);
    attr.strides = bhwc(strides);
    const auto output = graph.AddTensor(
        Shape(sizes.data()), source.tensor_desc.GetDataType());
    ml_drift::OperationDef definition;
    definition.src_tensors = {source.tensor_desc};
    definition.dst_tensors = {output.tensor_desc};
    graph.AddGpuOperation(
        {source}, output,
        std::make_unique<ml_drift::StridedSlice>(
            ml_drift::CreateStridedSlice(definition, attr)),
        "strided_slice");
    return swap ? graph.Transpose(output, permutation) : output;
  });
}

NxrtDriftStatus Pad(NxrtDriftBuilder *builder, NxrtDriftValue input,
                    const int32_t before[4], const int32_t after[4],
                    uint32_t reflect, uint32_t fill_bits, NxrtDriftValue *out,
                    NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    Require(before && after && reflect <= 1,
            "Drift pad requires BHWC extents and mode 0 (constant) or 1 (reflect)");
    const auto &value = Value(context, input);
    auto shape = Dimensions(value.tensor_desc.GetBHWCShape());
    for (size_t axis = 0; axis < kAxes.size(); ++axis) {
      const int64_t size = int64_t(shape[axis]) + before[axis] + after[axis];
      Require(before[axis] >= 0 && after[axis] >= 0 && size <= kIndexLimit,
              "Drift pad requires nonnegative extents within the GPU index range");
      if (reflect)
        Require(before[axis] < shape[axis] && after[axis] < shape[axis],
                "Drift reflect padding must be smaller than the input extent on each axis");
      shape[axis] = static_cast<int32_t>(size);
    }
    const auto output = Shape(shape.data());
    if (output == value.tensor_desc.GetBHWCShape()) return value;
    RequireFloat(value, "Native Drift padding currently requires FP32 storage");
    const float fill = std::bit_cast<float>(fill_bits);
    // Drift's native pad serializes the fill through std::to_string. Fall
    // back to a caller shader if that decimal spelling would change its bits.
    if (!reflect &&
        (!std::isfinite(fill) ||
         std::bit_cast<uint32_t>(std::strtof(std::to_string(fill).c_str(), nullptr)) !=
             fill_bits))
      Unsupported("Native Drift padding cannot encode this fill exactly; add a typed shader");
    ml_drift::PadAttributes attr;
    attr.prepended = BHWC(before[0], before[1], before[2], before[3]);
    attr.appended = BHWC(after[0], after[1], after[2], after[3]);
    if (reflect)
      attr.type = ml_drift::PaddingContentType::kReflect;
    else
      attr.constant_values = fill;
    return graph.Padding(value, attr);
  });
}

NxrtDriftStatus Unary(NxrtDriftBuilder *builder, NxrtDriftUnary operation,
                     NxrtDriftValue input, NxrtDriftValue *out,
                     NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    static constexpr std::array operations{
        OperationType::kCos, OperationType::kSin, OperationType::kNeg,
        OperationType::kSigmoid, OperationType::kSqrt, OperationType::kAbs,
        OperationType::kExp, OperationType::kLog, OperationType::kTanh,
        OperationType::kCeil, OperationType::kFloor, OperationType::kHardSwish,
        OperationType::kSign, OperationType::kMish, OperationType::kGelu,
        OperationType::kGeluTanhApprox, OperationType::kSquare};
    static_assert(operations.size() == NXRT_DRIFT_FFI_SQUARE + 1);
    const auto kind = Primitive(operation, operations, "Unknown Drift unary primitive");
    const auto &value = Value(context, input);
    RequireFloat(value, "Native Drift unary primitives currently require FP32 storage");
    if (operation == NXRT_DRIFT_FFI_LOG)
      return LowerLog(graph, value, context.backend->Info());
    return graph.Elementwise(value, kind);
  });
}

NxrtDriftStatus Binary(NxrtDriftBuilder *builder, NxrtDriftBinary operation,
                      NxrtDriftValue left, NxrtDriftValue right,
                      NxrtDriftValue *out, NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    static constexpr std::array operations{
        OperationType::kAdd, OperationType::kSub, OperationType::kMul,
        OperationType::kDiv, OperationType::kMinimum, OperationType::kMaximum,
        OperationType::kPow};
    static_assert(operations.size() == NXRT_DRIFT_FFI_POW + 1);
    const auto kind = Primitive(operation, operations, "Unknown Drift binary primitive");
    const auto &a = Value(context, left);
    const auto &b = Value(context, right);
    Require(a.tensor_desc.GetDataType() == b.tensor_desc.GetDataType(),
            "Drift binary operands must use the same scalar storage");
    RequireFloat(a, "Native Drift binary primitives currently require FP32 storage");
    const auto lhs = Dimensions(a.tensor_desc.GetBHWCShape());
    const auto rhs = Dimensions(b.tensor_desc.GetBHWCShape());
    for (size_t axis = 0; axis < kAxes.size(); ++axis)
      Require(rhs[axis] == lhs[axis] || rhs[axis] == 1,
              "Drift binary right operand must broadcast to the left BHWC shape");
    return graph.Elementwise(a, b, kind);
  });
}

NxrtDriftStatus Reduce(NxrtDriftBuilder *builder, NxrtDriftReduction operation,
                      NxrtDriftValue input, uint32_t mask, NxrtDriftValue *out,
                      NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    using Type = ml_drift::Reduce::Type;
    static constexpr std::array operations{
        Type::kSum, Type::kProduct, Type::kMaximum, Type::kMinimum, Type::kMean};
    static_assert(operations.size() == NXRT_DRIFT_FFI_REDUCE_MEAN_V1 + 1);
    const auto kind = Primitive(operation, operations, "Unknown Drift reduction primitive");
    const auto &value = Value(context, input);
    Require(mask < (1u << kAxes.size()), "Drift reduction axes must be a BHWC bitmask");
    if (mask == 0) return value;
    RequireFloat(value, "Native Drift reduction primitives currently require FP32 storage");
    std::set<Axis> axes;
    for (size_t i = 0; i < kAxes.size(); ++i)
      if (mask & (1u << i)) axes.insert(kAxes[i]);
    return graph.Reduce(value, kind, axes);
  });
}

NxrtDriftStatus Softmax(NxrtDriftBuilder *builder, NxrtDriftValue input,
                       NxrtDriftValue *out, NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    const auto &value = Value(context, input);
    RequireFloat(value, "Native Drift Softmax currently requires FP32 storage");
    return graph.Softmax(value);
  });
}

NxrtDriftStatus Matmul(NxrtDriftBuilder *builder, NxrtDriftValue left,
                      NxrtDriftValue right, NxrtDriftValue *out,
                      NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    const auto &a = Value(context, left);
    const auto &b = Value(context, right);
    Require(a.tensor_desc.GetDataType() == b.tensor_desc.GetDataType(),
            "Drift matmul operands must use the same scalar storage");
    RequireFloat(a, "Native Drift matmul currently requires FP32 storage");
    const auto lhs = a.tensor_desc.GetBHWCShape();
    const auto rhs = b.tensor_desc.GetBHWCShape();
    Require(lhs.b == 1 && rhs.b == 1 && lhs.c == rhs.w &&
                (lhs.h == rhs.h || rhs.h == 1),
            "Drift matmul expects [1,batch,rows,K] and [1,batch-or-one,K,cols]");
    const std::array<int32_t, 4> dims{1, lhs.h, lhs.w, rhs.c};
    Shape(dims.data());
    auto value = graph.BatchedMatMul(a, b);
    nxrt_drift::Check("Build Drift batched matmul", value.status());
    return std::move(*value);
  });
}

NxrtDriftStatus RmsNormalization(NxrtDriftBuilder *builder, NxrtDriftValue input,
                                float epsilon, NxrtDriftValue *out,
                                NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    Require(std::isfinite(epsilon) && epsilon > 0.0f,
            "Drift RMS normalization requires a finite positive epsilon");
    const auto &value = Value(context, input);
    RequireFloat(value, "Native Drift RMS normalization requires FP32 storage");
    return graph.RMSNormalization(value, epsilon);
  });
}

NxrtDriftStatus FullyConnected(NxrtDriftBuilder *builder, NxrtDriftValue input,
                              uint32_t output_channels, void *weights_context,
                              NxrtDriftFillWeightsV1 fill, NxrtDriftValue *out,
                              NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    Require(fill && output_channels > 0 && output_channels <= kIndexLimit,
            "Drift fully connected requires an OHWI weight initializer and positive output channels");
    const auto &value = Value(context, input);
    RequireFloat(value, "Native Drift fully connected requires an FP32 activation");
    const auto source = value.tensor_desc.GetBHWCShape();
    const auto channels = static_cast<int32_t>(output_channels);
    const std::array<int32_t, 4> output{source.b, source.h, source.w, channels};
    const std::array<int32_t, 4> weights{channels, 1, 1, source.c};
    Shape(output.data());
    const auto weight_count = Shape(weights.data()).DimensionsProduct();
    ml_drift::FullyConnectedAttributes attributes;
    attributes.weights.shape = ml_drift::OHWI(channels, 1, 1, source.c);
    attributes.weights.data.resize(weight_count);
    Require(fill(weights_context, attributes.weights.data.data(), weight_count) == 0,
            "Drift fully connected OHWI initializer failed; check its weight extent");
    return graph.FullyConnected(value, attributes);
  });
}

NxrtDriftStatus CastWords(NxrtDriftBuilder *builder, NxrtDriftValue input,
                          int32_t elements, uint32_t format, uint32_t unpack,
                          NxrtDriftValue *out, NxrtDriftError error) {
  return Emit(builder, out, error, [&](auto &context, auto &graph) {
    Require(elements > 0 && format >= 1 && format <= 3 && unpack <= 1,
            "Drift word cast requires a positive extent, a supported format, and direction 0 or 1");
    const auto &value = Value(context, input);
    const auto extent = value.tensor_desc.GetBHWCShape();
    const auto dtype = value.tensor_desc.GetDataType();
    if (format == 3) {
      Require(unpack && dtype == DataType::kInt32 &&
                  elements <= kIndexLimit / 4 &&
                  extent == BHWC(1, 1, elements, 2),
              "Drift INT64 word import requires INT32 storage with shape [1,1,N,2] and unpack direction");
      return ImportI64Words(graph, value);
    }
    const std::array<int32_t, 4> flat{1, 1, 1, elements};
    Shape(flat.data());
    const int32_t words = (elements - 1) / 2 + 1;
    Require(extent == BHWC(1, 1, 1, unpack ? words : elements) &&
                dtype == (unpack ? DataType::kInt32 : DataType::kFloat32),
            "Drift FP16 or BF16 word cast requires a flat input of the declared storage and extent");
    return ConvertFloat16Words(graph, value, elements, format == 2, unpack != 0);
  });
}

NxrtDriftStatus ValueDesc(NxrtDriftBuilder *builder, NxrtDriftValue value,
                          NxrtDriftTensorDesc *out, NxrtDriftError error) {
  return Guard(error, [&] {
    Require(builder && builder->graph && !builder->poisoned && out,
            "Drift value descriptor requires an active builder and output storage");
    const auto &tensor = Value(*builder, value).tensor_desc;
    const auto dims = Dimensions(tensor.GetBHWCShape());
    NxrtDriftScalar scalar;
    switch (tensor.GetDataType()) {
      case DataType::kFloat32: scalar = NXRT_DRIFT_FFI_F32; break;
      case DataType::kInt32: scalar = NXRT_DRIFT_FFI_I32; break;
      case DataType::kFloat16: scalar = NXRT_DRIFT_FFI_F16; break;
      default: Unsupported("Drift value descriptor cannot represent this storage type");
    }
    std::copy(dims.begin(), dims.end(), out->bhwc);
    out->scalar = scalar;
  });
}

NxrtDriftStatus Shader(NxrtDriftBuilder *builder, const NxrtDriftShaderV1 *source,
                       NxrtDriftValue *out_values, NxrtDriftError error) {
  return Mutate(builder, error, [&](auto &context, auto &graph) {
    Require(source && source->source && source->source_bytes > 0 &&
                (!source->input_count || source->inputs) &&
                source->outputs && source->output_count > 0 && out_values,
            "Drift shader requires code and valid named input and output arrays");
    CheckRoom(context, source->output_count);
    const auto &gpu = context.backend->Info();
    const int max_buffers = gpu.GetMaxBufferArguments();
    if (max_buffers > 0 &&
        (source->input_count > size_t(max_buffers) ||
         source->output_count > size_t(max_buffers) - source->input_count))
      Unsupported("Drift shader has more tensor arguments than the device supports");
    const auto grid = DispatchShape(source->grid,
                                    "Drift shader grid must be all zero or positive i32 extents");
    const auto group = DispatchShape(source->group,
                                     "Drift shader workgroup must be all zero or positive i32 extents");
    if (group) {
      const int max_total = gpu.GetMaxWorkGroupTotalSize();
      if (group->x > gpu.GetMaxWorkGroupSizeForX() ||
          group->y > gpu.GetMaxWorkGroupSizeForY() ||
          group->z > gpu.GetMaxWorkGroupSizeForZ() ||
          int64_t(group->x) * group->y > max_total / group->z)
        Unsupported("Drift shader workgroup exceeds the device's per-axis or total limits");
      if (grid) {
        const auto groups = [](int items, int threads) {
          return (uint32_t(items) - 1) / uint32_t(threads) + 1;
        };
        if (groups(grid->x, group->x) > gpu.GetMaxWorkGroupsCountForX() ||
            groups(grid->y, group->y) > gpu.GetMaxWorkGroupsCountForY() ||
            groups(grid->z, group->z) > gpu.GetMaxWorkGroupsCountForZ())
          Unsupported("Drift shader dispatch exceeds the device's workgroup count limits");
      }
    }

    auto kernel = std::make_unique<ShaderOperation>(grid, group);
    std::unordered_set<std::string_view> names;
    std::vector<TensorHandle> inputs;
    std::vector<TensorHandle> outputs;
    inputs.reserve(source->input_count);
    outputs.reserve(source->output_count);
    for (size_t i = 0; i < source->input_count; ++i) {
      const auto &argument = source->inputs[i];
      const auto &tensor = Value(context, argument.value);
      kernel->AddSrcTensor(ShaderName(argument.name, names), tensor.tensor_desc);
      inputs.push_back(tensor);
    }
    for (size_t i = 0; i < source->output_count; ++i) {
      const auto &argument = source->outputs[i];
      auto name = ShaderName(argument.name, names);
      auto tensor = graph.AddTensor(Shape(argument.tensor.bhwc), Scalar(argument.tensor.scalar));
      kernel->AddDstTensor(name, tensor.tensor_desc);
      outputs.push_back(std::move(tensor));
    }
    kernel->code_.assign(source->source, source->source_bytes);
    graph.AddGpuOperation(inputs, outputs, std::move(kernel), "drift_ffi_shader");
    for (size_t i = 0; i < outputs.size(); ++i)
      out_values[i] = Append(context, std::move(outputs[i]));
  });
}

NxrtDriftStatus Compile(NxrtDriftBuilder *builder, const NxrtDriftValue *outputs,
                        size_t count, NxrtDriftExecutable **out,
                        NxrtDriftError error) {
  return Mutate(builder, error, [&](auto &context, auto &graph) {
    Require(outputs && count > 0 && count <= size_t(kIndexLimit) && out,
            "Drift compile requires one or more outputs and a destination handle");
    auto executable = std::make_unique<NxrtDriftExecutable>();
    executable->device = context.device;
    executable->outputs.reserve(count);
    executable->output_ports.reserve(count);
    std::unordered_set<ml_drift::ValueId> emitted;
    for (size_t i = 0; i < count; ++i) {
      auto tensor = Value(context, outputs[i]);
      const auto shape = tensor.tensor_desc.GetBHWCShape();
      const auto dtype = tensor.tensor_desc.GetDataType();
      if (context.imports.count(tensor.id) || !emitted.insert(tensor.id).second) {
        const auto copy = graph.AddTensor(shape, dtype);
        graph.Copy(tensor, copy);
        tensor = copy;
      }
      executable->outputs.push_back(tensor.id);
      executable->output_ports.push_back({shape, dtype});
    }

    ml_drift::GpuModel model;
    nxrt_drift::Check("Finalize Drift primitive graph",
                      graph.GetGpuModel(context.inputs, executable->outputs, &model));
    ml_drift::CreateGpuModelInfo options{};
    options.precision = ml_drift::CalculationsPrecision::kF32;
    options.storage_type = ml_drift::TensorStorageType::kBuffer;
    {
      std::lock_guard lock(context.device->mutex);
      context.backend->Compile(options, model);
    }
    context.graph.reset();
    context.values.clear();
    executable->inputs = std::move(context.inputs);
    executable->input_ports = std::move(context.input_ports);
    executable->backend = std::move(context.backend);
    *out = executable.release();
  });
}

}  // namespace nxrt_drift_ffi
