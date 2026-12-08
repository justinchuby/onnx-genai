#include "drift_backend.h"
#include "backend_internal.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <unordered_set>

#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/kernels/strided_slice.h"

struct NxrtDriftGraph {
  std::mutex run_lock;
  std::unique_ptr<nxrt_drift::Backend> backend;
  std::vector<nxrt_drift::TensorPort> input_ports;
  std::vector<nxrt_drift::TensorPort> output_ports;
  std::vector<ml_drift::ValueId> inputs;
  std::vector<ml_drift::ValueId> outputs;

  explicit NxrtDriftGraph(std::unique_ptr<nxrt_drift::Backend> backend)
      : backend(std::move(backend)) {}
};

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

ml_drift::OperationType BinaryOperation(uint32_t op) {
  using ml_drift::OperationType;
  switch (op) {
    case NXRT_DRIFT_ADD: return OperationType::kAdd;
    case NXRT_DRIFT_SUB: return OperationType::kSub;
    case NXRT_DRIFT_MAXIMUM: return OperationType::kMaximum;
    case NXRT_DRIFT_MINIMUM: return OperationType::kMinimum;
    case NXRT_DRIFT_MUL: return OperationType::kMul;
    case NXRT_DRIFT_DIV: return OperationType::kDiv;
    default: throw std::invalid_argument("ML Drift binary operation is unsupported");
  }
}

ml_drift::OperationType UnaryOperation(uint32_t op) {
  using ml_drift::OperationType;
  switch (op) {
  case NXRT_DRIFT_COS:
    return OperationType::kCos;
  case NXRT_DRIFT_SIN:
    return OperationType::kSin;
  case NXRT_DRIFT_NEG:
    return OperationType::kNeg;
  case NXRT_DRIFT_SIGMOID:
    return OperationType::kSigmoid;
  case NXRT_DRIFT_SQRT:
    return OperationType::kSqrt;
  case NXRT_DRIFT_ABS:
    return OperationType::kAbs;
  case NXRT_DRIFT_EXP:
    return OperationType::kExp;
  case NXRT_DRIFT_LOG:
    return OperationType::kLog;
  case NXRT_DRIFT_TANH:
    return OperationType::kTanh;
  case NXRT_DRIFT_CEIL:
    return OperationType::kCeil;
  case NXRT_DRIFT_FLOOR:
    return OperationType::kFloor;
  case NXRT_DRIFT_HARD_SWISH:
    return OperationType::kHardSwish;
  case NXRT_DRIFT_SIGN:
    return OperationType::kSign;
  case NXRT_DRIFT_MISH:
    return OperationType::kMish;
  case NXRT_DRIFT_GELU:
    return OperationType::kGelu;
  case NXRT_DRIFT_GELU_TANH:
    return OperationType::kGeluTanhApprox;
  default:
    throw std::invalid_argument("ML Drift unary operation is unsupported");
  }
}

bool IsUnary(uint32_t op) {
  return (op >= NXRT_DRIFT_COS && op <= NXRT_DRIFT_SQRT) ||
         (op >= NXRT_DRIFT_ABS && op <= NXRT_DRIFT_SIGN) ||
         (op >= NXRT_DRIFT_MISH && op <= NXRT_DRIFT_GELU_TANH) ||
         op == NXRT_DRIFT_ROUND_EVEN || op == NXRT_DRIFT_SOFTPLUS ||
         (op >= NXRT_DRIFT_ASIN && op <= NXRT_DRIFT_ATANH) ||
         op == NXRT_DRIFT_ERF;
}

bool IsBinary(uint32_t op) {
  return op <= NXRT_DRIFT_POW || op == NXRT_DRIFT_SUB ||
         op == NXRT_DRIFT_MAXIMUM || op == NXRT_DRIFT_MINIMUM ||
         (op >= NXRT_DRIFT_REGION_LEAKY_RELU &&
          op <= NXRT_DRIFT_REGION_THRESHOLD_RELU);
}

// Emit the portable FP32 trig calculation for a local variable named value.
static void AppendPortableTrig(std::string &code, bool sine) {
  code += R"(
  uint bits = ucl::Reinterpret<float, uint>(value);
  uint magnitude = bits & 0x7fffffffu;
  if (magnitude >= 0x7f800000u) {
    value = ucl::Reinterpret<uint, float>(0x7fc00000u | (bits & 0x80000000u));
  } else if (magnitude <= 0x45800000u) {
    float x = fabs(value);
    float multiple = floor(x * 0.63661977236758134f + 0.5f);
    int quadrant = ucl::Convert<int>(multiple);
    // Subtract the high multiple in integer space. The remaining terms
    // are small even if the shader compiler reassociates the FP32 sum.
    float r;
    if (magnitude >= 0x3f800000u) {
      uint exponent = (magnitude >> 23u) - 127u;
      uint fractional_bits = 14u - exponent;
      uint significand = (magnitude & 0x7fffffu) | 0x800000u;
      int high = ucl::Convert<int>(significand >> fractional_bits);
      uint fraction = significand & ((1u << fractional_bits) - 1u);
      float unit = ucl::Reinterpret<uint, float>((104u + exponent) << 23u);
      r = ucl::Convert<float>(high - quadrant * 804) * 0.001953125f +
          ucl::Convert<float>(fraction) * unit - multiple * 0.00048382679489661923f;
    } else {
      r = (x - multiple * 1.5703125f) - multiple * 0.00048382679489661923f;
    }
    float rr = r * r;
)";
  if (!sine) code += "    quadrant += 1;\n";
  code += R"(
    if ((quadrant & 1) == 0) {
      value = r * (1.0f + rr * (-0.166666666667f + rr *
          (0.008333333333f + rr * (-0.000198412698f + rr *
          (0.000002755732f - rr * 0.000000025052f)))));
    } else {
      value = 1.0f + rr * (-0.5f + rr * (0.041666666667f + rr *
          (-0.001388888889f + rr * (0.000024801587f - rr * 0.000000275573f))));
    }
    if ((quadrant & 2) != 0) value = -value;
)";
  if (sine) code += "    if ((bits & 0x80000000u) != 0u) value = -value;\n";
  code += sine ? "  } else { value = sin(value); }\n"
                          : "  } else { value = cos(value); }\n";
}

ml_drift::TensorHandle LowerUnary(ml_drift::GpuModelBuilder &builder,
                                 const ml_drift::TensorHandle &source,
                                 uint32_t opcode,
                                 const ml_drift::GpuInfo &gpu) {
  using namespace ml_drift;
  if (opcode == NXRT_DRIFT_RELU) {
    return builder.ReLU(source, ReLUAttributes{});
  }
  if (opcode == NXRT_DRIFT_ROUND_EVEN || opcode == NXRT_DRIFT_SOFTPLUS) {
    ElementwiseDescriptor descriptor;
    for (char lane : {'x', 'y', 'z', 'w'}) {
      const std::string input = std::string("in_value.") + lane;
      const std::string output = std::string("out_value.") + lane;
      descriptor.code += "{\n  float value = " + input + ";\n";
      if (opcode == NXRT_DRIFT_ROUND_EVEN) {
        descriptor.code += R"(
  uint bits = ucl::Reinterpret<float, uint>(value);
  uint magnitude = bits & 0x7fffffffu;
  if (magnitude < 0x7f800000u) {
    float absolute = fabs(value);
    float integral = floor(absolute);
    float fraction = absolute - integral;
    float even = 2.0f * floor(0.5f * integral);
    if (fraction > 0.5f || (fraction == 0.5f && integral != even)) {
      integral += 1.0f;
    }
    value = ucl::Reinterpret<uint, float>(
        ucl::Reinterpret<float, uint>(integral) | (bits & 0x80000000u));
  }
)";
      } else {
        descriptor.code += R"(
  float exponential = exp(-fabs(value));
  float correction = exponential < 0.0001f
      ? exponential * (1.0f - 0.5f * exponential)
      : log(1.0f + exponential);
  value = max(value, 0.0f) + correction;
)";
      }
      descriptor.code += "  " + output + " = value;\n}\n";
    }
    return builder.Elementwise(source, std::move(descriptor),
        opcode == NXRT_DRIFT_ROUND_EVEN ? "onnx_round_even" : "onnx_softplus");
  }
  if (opcode >= NXRT_DRIFT_RECIPROCAL && opcode <= NXRT_DRIFT_ASINH) {
    const char *expressions[] = {
        "ucl::Init<float4>(1.0f) / in_value",
        "in_value / (ucl::Init<float4>(1.0f) + fabs(in_value))",
        "tan(in_value)", "sinh(in_value)", "cosh(in_value)", "atan(in_value)", "asinh(in_value)",
    };
    ElementwiseDescriptor descriptor;
    descriptor.code =
        std::string("out_value = ") + expressions[opcode - NXRT_DRIFT_RECIPROCAL] + ";";
    return builder.Elementwise(source, std::move(descriptor), "onnx_unary");
  }
  if (opcode >= NXRT_DRIFT_ASIN && opcode <= NXRT_DRIFT_ATANH) {
    // GLSL leaves out-of-domain inputs undefined. Classify before evaluating
    // inverse functions so the edge cases are independent of the driver.
    const char *hyperbolic[] = {
        R"(if ((bits & 0x80000000u) != 0u || magnitude < 0x3f800000u ||
    magnitude > 0x7f800000u) {
  value = nan_value;
} else if (magnitude < 0x7f800000u) {
  value = value > 1.0e19f ? log(value) + 0.69314718056f : acosh(value);
})",
        R"(if (magnitude > 0x3f800000u) {
  value = nan_value;
} else if (magnitude == 0x3f800000u) {
  value = ucl::Reinterpret<uint, float>((bits & 0x80000000u) | 0x7f800000u);
} else if (fabs(value) > 0.0001f) {
  value = atanh(value);
})",
    };
    ElementwiseDescriptor descriptor;
    for (const char lane : {'x', 'y', 'z', 'w'}) {
      descriptor.code += std::string("{ float value = in_value.") + lane + ";\n";
      descriptor.code += R"(
  uint bits = ucl::Reinterpret<float, uint>(value);
  uint magnitude = bits & 0x7fffffffu;
  float nan_value = ucl::Reinterpret<uint, float>((bits & 0x80000000u) | 0x7fc00000u);
)";
      if (opcode <= NXRT_DRIFT_ACOS) {
        descriptor.code += R"(
  if (magnitude > 0x3f800000u) {
    value = nan_value;
  } else {
    // Reduce the arcsine Taylor series to |x| <= 0.5. Driver inverse trig
    // intrinsics can lose multiple decimal places even within this range.
    float absolute = fabs(value);
    float x = absolute;
    if (absolute > 0.5f) {
      x = sqrt(0.5f * (1.0f - absolute));
    }
    float t = x * x;
    float p = 6435.0f / 557056.0f;
    p = 143.0f / 10240.0f + t * p;
    p = 231.0f / 13312.0f + t * p;
    p = 63.0f / 2816.0f + t * p;
    p = 35.0f / 1152.0f + t * p;
    p = 5.0f / 112.0f + t * p;
    p = 3.0f / 40.0f + t * p;
    p = 1.0f / 6.0f + t * p;
    float angle = x + x * t * p;
)";
        if (opcode == NXRT_DRIFT_ASIN) {
          descriptor.code += R"(
    if (absolute > 0.5f) {
      angle = 1.57079632679f - 2.0f * angle;
    }
    value = ucl::Reinterpret<uint, float>(
        ucl::Reinterpret<float, uint>(angle) | (bits & 0x80000000u));
)";
        } else {
          descriptor.code += R"(
    if (absolute <= 0.5f) {
      if (value < 0.0f) {
        angle = -angle;
      }
      value = 1.57079632679f - angle;
    } else if (value < 0.0f) {
      value = 3.14159265359f - 2.0f * angle;
    } else {
      value = 2.0f * angle;
    }
)";
        }
        descriptor.code += "  }";
      } else {
        descriptor.code += hyperbolic[opcode - NXRT_DRIFT_ACOSH];
      }
      descriptor.code += std::string("\n  out_value.") + lane + " = value; }\n";
    }
    return builder.Elementwise(source, std::move(descriptor), "onnx_inverse_trig");
  }
  if (opcode == NXRT_DRIFT_ERF) {
    ElementwiseDescriptor descriptor;
    for (const char lane : {'x', 'y', 'z', 'w'}) {
      descriptor.code += std::string("{ float value = in_value.") + lane + ";\n";
      descriptor.code += R"(
  uint bits = ucl::Reinterpret<float, uint>(value);
  uint magnitude = bits & 0x7fffffffu;
  if (magnitude > 0u && magnitude <= 0x7f800000u) {
    float x = fabs(value);
    float y;
    if (x < 0.25f) {
      float squared = x * x;
      y = 1.12837916710f * x *
          (1.0f + squared * (-1.0f / 3.0f + squared *
          (1.0f / 10.0f + squared * (-1.0f / 42.0f + squared / 216.0f))));
    } else if (x < 6.0f) {
      // Abramowitz and Stegun 7.1.26.
      float t = 1.0f / (1.0f + 0.3275911f * x);
      float polynomial = ((((1.061405429f * t - 1.453152027f) * t
          + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
      y = 1.0f - polynomial * exp(-x * x);
    } else {
      y = 1.0f;
    }
    value = ucl::Reinterpret<uint, float>(
        ucl::Reinterpret<float, uint>(y) | (bits & 0x80000000u));
  }
)";
      descriptor.code += std::string("  out_value.") + lane + " = value; }\n";
    }
    return builder.Elementwise(source, std::move(descriptor), "onnx_erf");
  }
  if (opcode == NXRT_DRIFT_SIN || opcode == NXRT_DRIFT_COS) {
    // Driver trig approximations vary with the target and angle.
    // Reduce into [-pi/4, pi/4] and evaluate in FP32. Above 4096 the
    // split-constant reduction loses accuracy, so retain the driver intrinsic.
    const bool sine = opcode == NXRT_DRIFT_SIN;
    ElementwiseDescriptor descriptor;
    for (char lane : {'x', 'y', 'z', 'w'}) {
      descriptor.code += std::string("{ float value = in_value.") + lane + ";\n";
      AppendPortableTrig(descriptor.code, sine);
      descriptor.code += std::string("  out_value.") + lane + " = value; }\n";
    }
    return builder.Elementwise(source, std::move(descriptor),
                               sine ? "onnx_sin" : "onnx_cos");
  }
  if (opcode != NXRT_DRIFT_LOG || !gpu.IsApiOpenGl()) {
    return builder.Elementwise(source, UnaryOperation(opcode));
  }
  // GLSL log is undefined for nonpositive values. Use bit classification
  // to preserve signed zero, infinities, and subnormals on GLES drivers.
  const auto output = builder.AddTensor(source.tensor_desc.GetBHWCShape(),
                                        DataType::kFloat32);
  auto operation = std::make_unique<GPUOperation>();
  operation->AddSrcTensor("src", source.tensor_desc);
  operation->AddDstTensor("dst", output.tensor_desc);
  operation->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  operation->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.dst.Batch();
  int x = linear / args.dst.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.dst.Width() || y >= args.dst.Height() ||
      s >= args.dst.Slices()) return;
  float4 value = args.src.Read(x, y, s, b);
  float4 result;
  for (int lane = 0; lane < 4; ++lane) {
    uint bits = floatBitsToUint(value[lane]);
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude == 0u) {
      result[lane] = uintBitsToFloat(0xff800000u);
    } else if (magnitude > 0x7f800000u) {
      result[lane] = value[lane];
    } else if ((bits & 0x80000000u) != 0u) {
      result[lane] = uintBitsToFloat(0x7fc00000u);
    } else if (magnitude < 0x00800000u) {
      // A positive subnormal is its integer mantissa times 2^-149.
      result[lane] = log(float(magnitude)) - 103.2789299034f;
    } else if (magnitude == 0x7f800000u) {
      result[lane] = value[lane];
    } else {
      result[lane] = log(value[lane]);
    }
  }
  args.dst.Write(result, x, y, s, b);
}
)";
  builder.AddGpuOperation({source}, output, std::move(operation), "onnx_log");
  return output;
}

ml_drift::TensorHandle NanMask(ml_drift::GpuModelBuilder &builder,
                             const ml_drift::TensorHandle &source) {
  ml_drift::ElementwiseDescriptor descriptor;
  for (char lane : {'x', 'y', 'z', 'w'}) {
    const std::string component(1, lane);
    descriptor.code += "out_value." + component +
        " = (ucl::Reinterpret<float, uint>(in_value." + component +
        ") & 0x7fffffffu) > 0x7f800000u ? 1.0f : 0.0f;\n";
  }
  return builder.Elementwise(source, std::move(descriptor), "onnx_nan_mask");
}

enum class FloatBinaryAction { kMax, kMin, kApplyMask, kShiftedExp, kNormalizeUnlessZero,
  kShiftedExpNonzero, kNormalizeNaNOnZero, kNormalizeToZero, kLogWithSmallTail,
  kLeakyRelu, kElu, kCelu, kThresholdRelu, kNormalize, kPow,
  kBfloatAdd, kBfloatSub, kBfloatMul, kBfloatDiv
};

ml_drift::TensorHandle FloatBinary(ml_drift::GpuModelBuilder &builder,
                             const ml_drift::TensorHandle &left,
                             const ml_drift::TensorHandle &right,
                             FloatBinaryAction action) {
  using namespace ml_drift;
  const auto shape = left.tensor_desc.GetBHWCShape();
  const auto right_shape = right.tensor_desc.GetBHWCShape();
  const bool broadcast = (right_shape.b == 1 || right_shape.b == shape.b) &&
                         (right_shape.h == 1 || right_shape.h == shape.h) &&
                         (right_shape.w == 1 || right_shape.w == shape.w) &&
                         (right_shape.c == 1 || right_shape.c == shape.c);
  const auto operand = broadcast ? right : builder.Tile(right, shape);
  const auto operand_shape = operand.tensor_desc.GetBHWCShape();
  const auto output = builder.AddTensor(shape, DataType::kFloat32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("left", left.tensor_desc);
  op->AddSrcTensor("right", operand.tensor_desc);
  op->AddDstTensor("output", output.tensor_desc);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;
  float4 left = args.left.Read(x, y, s, b);
)";
  const bool scalar_channel = operand_shape.c == 1 && shape.c != 1;
  const auto coordinate = [](int size, const char *index) {
    return size == 1 ? "0" : index;
  };
  const auto read = std::string("args.right.Read(") + coordinate(operand_shape.w, "x") +
      ", " + coordinate(operand_shape.h, "y") + ", " +
      (scalar_channel ? "0" : "s") + ", " + coordinate(operand_shape.b, "b") + ")";
  op->code_ += "  float4 right = " +
      (scalar_channel ? "ucl::Init<float4>(" + read + ".x)" : read) + ";\n";
  if (scalar_channel && shape.c % 4 != 0) {
    op->code_ += R"(
  for (int lane = 0; lane < 4; ++lane) {
    if (s * 4 + lane >= args.output.Channels()) right[lane] = 0.0f;
  }
)";
  }
  op->code_ += "  float4 result;\n";
  if (action == FloatBinaryAction::kNormalizeNaNOnZero) {
    op->args_.AddInt("quiet_nan", std::bit_cast<int32_t>(0x7fc00000u));
  }
  if (action == FloatBinaryAction::kNormalize) {
    op->code_ += "  float tiny = ucl::Reinterpret<uint, float>(0x00800000u);\n";
  }
  for (char lane : {'x', 'y', 'z', 'w'}) {
    const std::string a = std::string("left.") + lane;
    const std::string b = std::string("right.") + lane;
    const std::string result_lane = std::string("result.") + lane;
    const auto magnitude = [](const std::string &value) {
      return "(ucl::Reinterpret<float, uint>(" + value + ") & 0x7fffffffu)";
    };
    if (action == FloatBinaryAction::kApplyMask) {
      // A runtime NaN is valid in WGSL, but a nonfinite constant is rejected.
      op->code_ += "  " + result_lane + " = " + a + ";\n";
      op->code_ += "  if (" + b + " > 0.0f) {\n    " + result_lane +
                   " = ucl::Reinterpret<uint, float>(0x7f800000u | "
                   "(ucl::Convert<uint>(" + b + ") << 22u));\n  }\n";
    } else if (action == FloatBinaryAction::kBfloatAdd ||
               action == FloatBinaryAction::kBfloatSub ||
               action == FloatBinaryAction::kBfloatMul ||
               action == FloatBinaryAction::kBfloatDiv) {
      // BF16 subnormals are FP32 subnormals. Carry normal mantissas and
      // exponents separately so arithmetic cannot flush their values.
      op->code_ += "  { float a = " + a + "; float b = " + b + ";\n";
      op->code_ += R"(
    uint2 bits = ucl::Init<uint2>(0u);
    bits.x = ucl::Reinterpret<float, uint>(a);
    bits.y = ucl::Reinterpret<float, uint>(b);
    float2 mantissas = ucl::Init<float2>(0.0f);
    int2 powers = ucl::Init<int2>(0);
    bool nonfinite = false;
    for (int i = 0; i < 2; ++i) {
      uint raw = bits[i];
      uint sign = raw & 0x80000000u;
      uint exponent = (raw >> 23u) & 255u;
      uint fraction = raw & 0x007fffffu;
      if (exponent == 255u) {
        nonfinite = true;
        mantissas[i] = ucl::Reinterpret<uint, float>(raw);
      } else if (exponent == 0u && fraction == 0u) {
        mantissas[i] = ucl::Reinterpret<uint, float>(sign);
        powers[i] = -512;
      } else {
        int power = ucl::Convert<int>(max(exponent, 1u)) - 127;
        if (exponent == 0u) {
          while ((fraction & 0x00800000u) == 0u) {
            fraction <<= 1u;
            power -= 1;
          }
        }
        mantissas[i] = ucl::Reinterpret<uint, float>(
            sign | 0x3f800000u | (fraction & 0x007fffffu));
        powers[i] = power;
      }
    }
    float combined;
    int power = 0;
)";
      const bool add = action == FloatBinaryAction::kBfloatAdd ||
                       action == FloatBinaryAction::kBfloatSub;
      const char *binary = action == FloatBinaryAction::kBfloatAdd ? "+" :
                           action == FloatBinaryAction::kBfloatSub ? "-" :
                           action == FloatBinaryAction::kBfloatMul ? "*" : "/";
      if (add) {
        op->code_ += R"(
    if (!nonfinite) {
      power = max(powers.x, powers.y);
      int left_shift = max(powers.x - power, -100);
      int right_shift = max(powers.y - power, -100);
      float left_scale = ucl::Reinterpret<uint, float>(
          ucl::Convert<uint>(left_shift + 127) << 23u);
      float right_scale = ucl::Reinterpret<uint, float>(
          ucl::Convert<uint>(right_shift + 127) << 23u);
      mantissas.x *= left_scale;
      mantissas.y *= right_scale;
    }
)";
      } else {
        const char *power_op = action == FloatBinaryAction::kBfloatMul ? "+" : "-";
        op->code_ += "    if (!nonfinite && powers.x != -512 && powers.y != -512) "
                     "{ power = powers.x " + std::string(power_op) + " powers.y; }\n";
      }
      op->code_ += "    combined = mantissas.x " + std::string(binary) + " mantissas.y;\n";
      op->code_ += R"(
    uint result_bits = ucl::Reinterpret<float, uint>(combined);
    uint sign = result_bits & 0x80000000u;
    uint exponent = (result_bits >> 23u) & 255u;
    uint fraction = result_bits & 0x007fffffu;
    if (!nonfinite && exponent != 0u && exponent != 255u) {
      int e = ucl::Convert<int>(exponent) - 127 + power;
      if (e > 127) {
        result_bits = sign | 0x7f800000u;
      } else if (e >= -126) {
        result_bits = sign | (ucl::Convert<uint>(e + 127) << 23u) | fraction;
      } else {
        result_bits = sign;
        if (e >= -134) {
          uint shift = ucl::Convert<uint>(16 - 126 - e);
          uint significand = fraction | 0x00800000u;
          uint midpoint = 1u << (shift - 1u);
          uint truncated = significand >> shift;
          uint remainder = significand & ((1u << shift) - 1u);
          if (remainder > midpoint || (remainder == midpoint && (truncated & 1u) != 0u)) {
            truncated += 1u;
          }
          result_bits |= truncated << 16u;
        }
      }
    }
)";
      op->code_ += "    " + result_lane + " = ucl::Reinterpret<uint, float>(result_bits);\n  }\n";
    } else if (action == FloatBinaryAction::kPow) {
      // WGSL pow has an undefined result for negative bases. Handle the
      // sign and exceptional values before evaluating the positive magnitude.
      op->code_ += "  { float base = " + a + "; float exponent = " + b + ";\n";
      op->code_ += R"(
    uint base_bits = ucl::Reinterpret<float, uint>(base);
    uint abs_base = base_bits & 0x7fffffffu;
    uint abs_exp = ucl::Reinterpret<float, uint>(exponent) & 0x7fffffffu;
    uint nan_bits = 0x7fc00000u | (base_bits & 0x80000000u);
    float value;
    if (abs_exp == 0u || base_bits == 0x3f800000u) {
      value = 1.0f;
    } else if (abs_base > 0x7f800000u || abs_exp > 0x7f800000u) {
      value = ucl::Reinterpret<uint, float>(nan_bits);
    } else if (abs_exp == 0x7f800000u) {
      value = 1.0f;
      if (abs_base != 0x3f800000u) {
        value = (abs_base > 0x3f800000u) == (exponent > 0.0f)
            ? ucl::Reinterpret<uint, float>(abs_exp) : 0.0f;
      }
    } else if (exponent == 2.0f) {
      value = base * base;
    } else {
      float abs_exponent = fabs(exponent);
      bool integer = abs_exponent == floor(abs_exponent);
      uint sign = 0u;
      if (integer && abs_exponent < 16777216.0f &&
          (ucl::Convert<uint>(abs_exponent) & 1u) != 0u) {
        sign = base_bits & 0x80000000u;
      }
      if (abs_base == 0u || abs_base == 0x7f800000u) {
        uint magnitude = (abs_base == 0u) == (exponent < 0.0f) ? 0x7f800000u : 0u;
        value = ucl::Reinterpret<uint, float>(magnitude | sign);
      } else if ((base_bits & 0x80000000u) != 0u && !integer) {
        value = ucl::Reinterpret<uint, float>(nan_bits);
      } else {
        float magnitude = pow(fabs(base), exponent);
        value = ucl::Reinterpret<uint, float>(ucl::Reinterpret<float, uint>(magnitude) | sign);
      }
    }
)";
      op->code_ += "    " + result_lane + " = value;\n  }\n";
    } else if (action == FloatBinaryAction::kShiftedExp) {
      // If the maximum is infinite, avoid subtracting infinities.
      op->code_ += "  if (" + magnitude(b) + " == 0x7f800000u) {\n    " +
                   result_lane + " = " + a + " == " + b + " ? 1.0f : 0.0f;\n";
      op->code_ += "  } else {\n    " + result_lane + " = exp(" + a + " - " + b + ");\n  }\n";
    } else if (action == FloatBinaryAction::kNormalize) {
      const std::string denominator = std::string("denom_") + lane;
      op->code_ += "  float " + denominator + " = " + b + ";\n"
                   "  if (" + denominator + " < tiny) { " + denominator + " = tiny; }\n"
                   "  " + result_lane + " = " + a + " / " + denominator + ";\n";
    } else if (action == FloatBinaryAction::kShiftedExpNonzero) {
      op->code_ += "  " + result_lane + " = fabs(" + a + ") > 1.0e-7f ? exp(" + a +
                   " - " + b + ") : 0.0f;\n";
    } else if (action == FloatBinaryAction::kLogWithSmallTail) {
      op->code_ += "  { float sum = " + a + "; float tail = " + b + ";\n";
      op->code_ += R"(
    float normalizer = log(sum);
    if (sum < 1.5f) {
      // Only one maximum contributes 1. Recover the small remaining sum.
      if (tail <= 0.0625f) {
        // Keep the leading tail term even under backend fast-math reassociation.
        normalizer = tail * (1.0f + tail * (-0.5f + tail * (0.333333333333f +
            tail * (-0.25f + tail * (0.2f + tail * (-0.166666666667f + tail * 0.142857142857f))))));
      } else {
        normalizer = log(1.0f + tail);
      }
    }
)";
      op->code_ += "    " + result_lane + " = normalizer;\n  }\n";
    } else if (action == FloatBinaryAction::kNormalizeToZero) {
      op->code_ += "  " + result_lane + " = " + magnitude(b) +
                   " == 0u ? 0.0f : " + a + " / " + b + ";\n";
    } else if (action == FloatBinaryAction::kNormalizeNaNOnZero) {
      op->code_ += "  " + result_lane + " = " + b +
                   " == 0.0f ? ucl::Reinterpret<int, float>(args.quiet_nan) : " +
                   a + " / " + b + ";\n";
    } else if (action == FloatBinaryAction::kNormalizeUnlessZero) {
      op->code_ += "  " + result_lane + " = " + b + " == 0.0f ? " + a +
                   " : " + a + " / " + b + ";\n";
    } else if (action == FloatBinaryAction::kThresholdRelu) {
      op->code_ += "  " + result_lane + " = " + a + " > " + b +
                   " ? " + a + " : 0.0f;\n";
    } else if (action == FloatBinaryAction::kLeakyRelu ||
               action == FloatBinaryAction::kElu || action == FloatBinaryAction::kCelu) {
      op->code_ += "  " + result_lane + " = " + a + ";\n";
      op->code_ += "  if (" + a + " < 0.0f) {\n";
      if (action == FloatBinaryAction::kLeakyRelu) {
        op->code_ += "    " + result_lane + " = " + b + " * " + a + ";\n";
      } else {
        const std::string exponent = action == FloatBinaryAction::kCelu
            ? a + " / " + b : a;
        op->code_ += "    float exponent = " + exponent + ";\n";
        op->code_ += "    float delta = exponent > -0.0001f ? "
                     "exponent * (1.0f + 0.5f * exponent) : exp(exponent) - 1.0f;\n";
        op->code_ += "    " + result_lane + " = " + b + " * delta;\n";
      }
      op->code_ += "  }\n";
    } else {
      const auto kernel = action == FloatBinaryAction::kMax ? "max(" : "min(";
      op->code_ += "  if (" + magnitude(a) + " > 0x7f800000u) {\n    " + result_lane + " = " + a +
                   ";\n  } else if (" + magnitude(b) + " > 0x7f800000u) {\n    " + result_lane + " = " + b +
                   ";\n  } else {\n    " + result_lane + " = " + kernel + a + ", " + b + ");\n  }\n";
    }
  }
  op->code_ += "  args.output.Write(result, x, y, s, b);\n}\n";
  builder.AddGpuOperation({left, operand}, output, std::move(op),
                          "onnx_float_binary");
  return output;
}

ml_drift::TensorHandle LowerBinary(ml_drift::GpuModelBuilder &builder,
                                  const ml_drift::TensorHandle &left,
                                  const ml_drift::TensorHandle &right,
                                  uint32_t op) {
  if (op == NXRT_DRIFT_POW) {
    return FloatBinary(builder, left, right, FloatBinaryAction::kPow);
  }
  return builder.Elementwise(left, right, BinaryOperation(op));
}

ml_drift::TensorHandle IndexedPad(ml_drift::GpuModelBuilder &builder,
                             const ml_drift::TensorHandle &source,
                             ml_drift::BHWC output_shape, const int32_t *pads, bool wrap) {
  using namespace ml_drift;
  const auto output = builder.AddTensor(output_shape, DataType::kFloat32);
  auto operation = std::make_unique<GPUOperation>();
  operation->AddSrcTensor("src", source.tensor_desc);
  operation->AddDstTensor("dst", output.tensor_desc);
  operation->args_.AddInt("wrap", wrap);
  operation->args_.AddInt("pad_b", pads[0]);
  operation->args_.AddInt("pad_h", pads[1]);
  operation->args_.AddInt("pad_w", pads[2]);
  operation->args_.AddInt("pad_c", pads[3]);
  operation->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  operation->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.dst.Batch();
  int x = linear / args.dst.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.dst.Width() || y >= args.dst.Height() || s >= args.dst.Slices()) return;
  int src_b = b - args.pad_b;
  int src_y = y - args.pad_h;
  int src_x = x - args.pad_w;
  if (args.wrap != 0) {
    int n = args.src.Batch();
    int h = args.src.Height();
    int w = args.src.Width();
    src_b = src_b < 0 ? (n - ((-src_b) % n)) % n : src_b % n;
    src_y = src_y < 0 ? (h - ((-src_y) % h)) % h : src_y % h;
    src_x = src_x < 0 ? (w - ((-src_x) % w)) % w : src_x % w;
  } else {
    src_b = clamp(src_b, 0, args.src.Batch() - 1);
    src_y = clamp(src_y, 0, args.src.Height() - 1);
    src_x = clamp(src_x, 0, args.src.Width() - 1);
  }
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int channel = s * 4 + lane;
    if (channel < args.dst.Channels()) {
      int src_c = channel - args.pad_c;
      int c = args.src.Channels();
      if (args.wrap != 0) {
        src_c = src_c < 0 ? (c - ((-src_c) % c)) % c : src_c % c;
      } else {
        src_c = clamp(src_c, 0, c - 1);
      }
      float4 packed_lanes = args.src.Read(src_x, src_y, src_c / 4, src_b);
      result[lane] = packed_lanes[src_c % 4];
    }
  }
  args.dst.Write(result, x, y, s, b);
}
)";
  builder.AddGpuOperation({source}, output, std::move(operation), "onnx_indexed_pad");
  return output;
}

int Channels(const int32_t *shape, size_t rank,
             const char *description = "FP32 tensor") {
  int channels = 1;
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] <= 0 ||
        channels > (std::numeric_limits<int>::max() - 3) / shape[i]) {
      throw std::invalid_argument(std::string("ML Drift requires a nonempty ") +
                                  description +
                                  " with a representable element count");
    }
    channels *= shape[i];
  }
  return channels;
}
ml_drift::TensorHandle LowerSlice(ml_drift::GpuModelBuilder &builder,
                                  const ml_drift::TensorHandle &source,
                                  const int32_t *starts, const int32_t *strides,
                                  const int32_t *counts) {
  using namespace ml_drift;
  const BHWC shape = source.tensor_desc.GetBHWCShape();
  const int32_t input[] = {shape.b, shape.h, shape.w, shape.c};
  std::array<int, 4> bases, ends, steps;
  for (int axis = 0; axis < 4; ++axis) {
    const int64_t start = starts[axis];
    const int64_t step = strides[axis];
    const int64_t last = start + step * (counts[axis] - 1);
    if (step == 0 || start < 0 || start >= input[axis] || last < 0 ||
        last >= input[axis]) {
      throw std::invalid_argument("ML Drift Slice axis " +
                                  std::to_string(axis) +
                                  " selects coordinates outside the input");
    }
    if (step > 0 || counts[axis] == 1) {
      bases[axis] = start;
      ends[axis] = last + 1;
      steps[axis] = counts[axis] == 1 ? 1 : step;
    } else {
      // Drift uses the end field as the first read coordinate for reversal.
      // A zero end is relative to the dimension, so represent index zero
      // as -input[axis].
      bases[axis] = start;
      ends[axis] = start == 0 ? -int64_t(input[axis]) : start;
      steps[axis] = step;
    }
  }

  auto value = source;
  const BHWC swap_width_channel(0, 1, 3, 2);
  // StridedSlice reads full channel vectors. For a negative channel stride
  // the final padding lanes could read before zero, so make that axis spatial
  // before slicing whenever the output channel count is not vec4-aligned.
  const bool swap_axes = steps[3] < 0 && counts[3] % 4 != 0;
  if (swap_axes) {
    value = builder.Transpose(value, swap_width_channel);
    std::swap(bases[2], bases[3]);
    std::swap(ends[2], ends[3]);
    std::swap(steps[2], steps[3]);
  }
  const BHWC output_shape(counts[0], counts[1], counts[2], counts[3]);
  const auto bhwc = [](const auto &values) {
    return BHWC(values[0], values[1], values[2], values[3]);
  };
  SliceAttributes attr;
  attr.starts = bhwc(bases);
  attr.ends = bhwc(ends);
  attr.strides = bhwc(steps);
  const int output_channels = swap_axes ? counts[2] : counts[3];
  const int64_t padded_channel = ((int64_t(output_channels) + 3) / 4) * 4 - 1;
  if (steps[3] > 0 &&
      padded_channel * steps[3] + bases[3] > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(
        "ML Drift Slice channel stride exceeds the padded GPU index range");
  }
  const bool reverse = std::any_of(steps.begin(), steps.end(),
                                   [](int step) { return step < 0; });
  TensorHandle result;
  if (reverse) {
    // Drift's builder infers slice sizes with a positive-stride rounding
    // helper. Provide the already-resolved output descriptor for reversals.
    const BHWC reversed_shape =
        swap_axes ? BHWC(counts[0], counts[1], counts[3], counts[2])
                  : output_shape;
    result = builder.AddTensor(reversed_shape, DataType::kFloat32);
    OperationDef definition;
    definition.src_tensors = {value.tensor_desc};
    definition.dst_tensors = {result.tensor_desc};
    auto operation =
        std::make_unique<StridedSlice>(CreateStridedSlice(definition, attr));
    builder.AddGpuOperation({value}, result, std::move(operation),
                            "strided_slice");
  } else {
    result = builder.StridedSlice(value, attr);
  }
  if (swap_axes)
    result = builder.Transpose(result, swap_width_channel);
  if (result.tensor_desc.GetBHWCShape() != output_shape) {
    throw std::runtime_error("ML Drift Slice produced geometry " +
                             ToString(result.tensor_desc.GetBHWCShape()) +
                             " instead of " + ToString(output_shape));
  }
  return result;
}

// For skinny dynamic products, reading the existing right tensor is cheaper
// than dispatching a separate conversion to a convolution weight layout.
ml_drift::TensorHandle DirectSmallMatMul(ml_drift::GpuModelBuilder &builder,
                                         const ml_drift::TensorHandle &left,
                                         const ml_drift::TensorHandle &right,
                                         ml_drift::BHWC output_shape) {
  using namespace ml_drift;
  const auto output = builder.AddTensor(output_shape, DataType::kFloat32);
  auto operation = std::make_unique<GPUOperation>();
  operation->AddSrcTensor("left", left.tensor_desc);
  operation->AddSrcTensor("right", right.tensor_desc);
  operation->AddDstTensor("output", output.tensor_desc);
  operation->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  operation->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int batch = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || batch >= args.output.Height() ||
      slice >= args.output.Slices()) {
    return;
  }
  int right_batch = args.right.Height() == 1 ? 0 : batch;
  int inner = args.left.Channels();
  float4 sum = ucl::Init<float4>(0.0f);
  for (int k = 0; k < inner; k += 4) {
    float4 a = args.left.Read(row, batch, k / 4);
    sum += a.x * args.right.Read(k, right_batch, slice);
    if (k + 1 < inner) sum += a.y * args.right.Read(k + 1, right_batch, slice);
    if (k + 2 < inner) sum += a.z * args.right.Read(k + 2, right_batch, slice);
    if (k + 3 < inner) sum += a.w * args.right.Read(k + 3, right_batch, slice);
  }
  args.output.Write(sum, row, batch, slice);
}
)";
  builder.AddGpuOperation({left, right}, output, std::move(operation),
                          "onnx_small_matmul");
  return output;
}

// All scores for a short attention window fit in private registers. One
// invocation consumes them and writes its output channel slice.
ml_drift::TensorHandle DirectSmallAttention(ml_drift::GpuModelBuilder &builder,
                                            const ml_drift::TensorHandle &query,
                                            const ml_drift::TensorHandle &key,
                                            const ml_drift::TensorHandle &value,
                                            const ml_drift::TensorHandle &mask,
                                            ml_drift::BHWC output_shape) {
  using namespace ml_drift;
  const auto output = builder.AddTensor(output_shape, DataType::kFloat32);
  auto operation = std::make_unique<GPUOperation>();
  operation->AddSrcTensor("query", query.tensor_desc);
  operation->AddSrcTensor("key", key.tensor_desc);
  operation->AddSrcTensor("value", value.tensor_desc);
  operation->AddSrcTensor("mask", mask.tensor_desc);
  operation->AddDstTensor("output", output.tensor_desc);
  operation->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  operation->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int batch = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || batch >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  int keys = args.key.Channels();
  int width = args.query.Channels();
  int key_batch = args.key.Height() == 1 ? 0 : batch;
  int value_batch = args.value.Height() == 1 ? 0 : batch;
  int mask_row = args.mask.Width() == 1 ? 0 : row;
  int mask_batch = args.mask.Height() == 1 ? 0 : batch;
  float scores[16];
  for (int block = 0; block < (keys + 3) / 4; ++block) {
    float4 score = ucl::Init<float4>(0.0f);
    for (int k = 0; k < width; k += 4) {
      float4 q = args.query.Read(row, batch, k / 4);
      score += q.x * args.key.Read(k, key_batch, block);
      if (k + 1 < width) score += q.y * args.key.Read(k + 1, key_batch, block);
      if (k + 2 < width) score += q.z * args.key.Read(k + 2, key_batch, block);
      if (k + 3 < width) score += q.w * args.key.Read(k + 3, key_batch, block);
    }
    if (args.mask.Channels() == 1) {
      score += ucl::Init<float4>(args.mask.Read(mask_row, mask_batch, 0).x);
    } else {
      score += args.mask.Read(mask_row, mask_batch, block);
    }
    scores[block * 4] = score.x;
    scores[block * 4 + 1] = score.y;
    scores[block * 4 + 2] = score.z;
    scores[block * 4 + 3] = score.w;
  }
  float maximum = scores[0];
  for (int k = 1; k < keys; ++k) {
    maximum = max(maximum, scores[k]);
  }
  float4 accumulated = ucl::Init<float4>(0.0f);
  float sum = 0.0f;
  for (int k = 0; k < keys; ++k) {
    float weight = exp(scores[k] - maximum);
    accumulated += weight * args.value.Read(k, value_batch, slice);
    sum += weight;
  }
  args.output.Write(accumulated / sum, row, batch, slice);
}
)";
  builder.AddGpuOperation({query, key, value, mask}, output,
                          std::move(operation), "onnx_small_attention");
  return output;
}

ml_drift::TensorHandle
CompareSelect(ml_drift::GpuModelBuilder &builder,
              const std::array<ml_drift::TensorHandle, 4> &operands,
              ml_drift::BHWC shape) {
  using namespace ml_drift;
  const auto output = builder.AddTensor(shape, DataType::kFloat32);
  auto operation = std::make_unique<GPUOperation>();
  const char *names[] = {"a", "b", "yes", "no"};
  for (size_t i = 0; i < operands.size(); ++i)
    operation->AddSrcTensor(names[i], operands[i].tensor_desc);
  operation->AddDstTensor("output", output.tensor_desc);
  operation->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  operation->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;
  float4 a = args.a.Read(x, y, s, b);
  float4 c = args.b.Read(x, y, s, b);
  float4 t = args.yes.Read(x, y, s, b);
  float4 f = args.no.Read(x, y, s, b);
  float4 result;
  result.x = a.x == c.x ? t.x : f.x;
  result.y = a.y == c.y ? t.y : f.y;
  result.z = a.z == c.z ? t.z : f.z;
  result.w = a.w == c.w ? t.w : f.w;
  args.output.Write(result, x, y, s, b);
}
)";
  builder.AddGpuOperation(
      std::vector<TensorHandle>(operands.begin(), operands.end()), output,
      std::move(operation), "onnx_compare_select");
  return output;
}

} // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile(const int32_t *shape, size_t rank, uint32_t input_count,
                   const NxrtDriftNode *nodes, size_t node_count,
                   const uint32_t *outputs, size_t output_count, char *error,
                   size_t error_size) {
  try {
    using namespace ml_drift;
    if ((!shape && rank) || !input_count || !nodes || !node_count || !outputs ||
        !output_count ||
        node_count > std::numeric_limits<uint32_t>::max() - input_count) {
      throw std::invalid_argument("Invalid ML Drift graph arguments");
    }
    const BHWC geometry(1, 1, 1, Channels(shape, rank));
    auto graph =
        std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    std::vector<TensorHandle> values;
    values.reserve(input_count + node_count);
    for (uint32_t i = 0; i < input_count; ++i) {
      values.push_back(builder.AddTensor(geometry, DataType::kFloat32));
      graph->inputs.push_back(values.back().id);
    }
    for (size_t i = 0; i < node_count; ++i) {
      const auto &node = nodes[i];
      const bool unary = IsUnary(node.op);
      if (node.left >= values.size() || (!unary && node.right >= values.size())) {
        throw std::invalid_argument(
            "ML Drift node input must refer to an earlier value");
      }
      values.push_back(unary
          ? LowerUnary(builder, values[node.left], node.op,
                       graph->backend->Info())
          : LowerBinary(builder, values[node.left], values[node.right], node.op));
    }
    for (size_t i = 0; i < output_count; ++i) {
      if (outputs[i] < input_count || outputs[i] >= values.size()) {
        throw std::invalid_argument(
            "ML Drift graph output must refer to a computed value");
      }
      graph->outputs.push_back(values[outputs[i]].id);
    }

    graph->input_ports.assign(input_count, {geometry});
    graph->output_ports.assign(output_count, {geometry});
    GpuModel model;
    nxrt_drift::Check(
        "Lower ML Drift graph",
        builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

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

static ml_drift::TensorHandle ProductScan(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source,
    int axis, bool exclusive, bool reverse) {
  using namespace ml_drift;
  const auto shape = source.tensor_desc.GetBHWCShape();
  const int slices = (shape.c + 3) / 4;
  const int batches = axis == 0 ? 1 : shape.b;
  const int height = axis == 1 ? 1 : shape.h;
  const int width = axis == 2 ? 1 : shape.w;
  const int grid_slices = axis == 3 ? 1 : slices;
  const auto output = builder.AddTensor(shape, DataType::kFloat32);
  auto op = std::make_unique<FixedGridOperation>(int3(width * batches, height, grid_slices));
  op->AddSrcTensor("src", source.tensor_desc);
  op->AddDstTensor("dst", output.tensor_desc);
  op->args_.AddInt("batches", batches);
  op->args_.AddInt("height", height);
  op->args_.AddInt("width", width);
  op->args_.AddInt("grid_slices", grid_slices);
  const char *coordinates[] = {"b", "y", "x", "s"};
  const char *limits[] = {"args.src.Batch()", "args.src.Height()",
                          "args.src.Width()", "args.src.Slices()"};
  const std::string index = coordinates[axis];
  const std::string limit = limits[axis];
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int x = linear / args.batches;
  int b = linear % args.batches;
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.width || y >= args.height || s >= args.grid_slices) return;
)";
  const auto loop_start = [reverse](const std::string &variable, const std::string &count) {
    if (reverse) {
      return "  for (" + variable + " = " + count + " - 1; " +
             variable + " >= 0; --" + variable + ") {\n";
    }
    return "  for (" + variable + " = 0; " + variable + " < " +
           count + "; ++" + variable + ") {\n";
  };
  if (axis == 3) {
    op->code_ += "  float accum = 1.0f;\n" + loop_start("s", limit);
    op->code_ += R"(
    float4 values = args.src.Read(x, y, s, b);
    float4 result = ucl::Init<float4>(0.0f);
    int count = min(4, args.src.Channels() - s * 4);
    int lane;
)";
    op->code_ += loop_start("lane", "count");
    if (exclusive) op->code_ += "      result[lane] = accum;\n";
    op->code_ += "      accum = accum * values[lane];\n";
    if (!exclusive) op->code_ += "      result[lane] = accum;\n";
    op->code_ += "    }\n    args.dst.Write(result, x, y, s, b);\n";
  } else {
    op->code_ += "  float4 accum = ucl::Init<float4>(1.0f);\n" + loop_start(index, limit);
    if (exclusive) op->code_ += "    args.dst.Write(accum, x, y, s, b);\n";
    op->code_ += "    accum = accum * args.src.Read(x, y, s, b);\n";
    if (!exclusive) op->code_ += "    args.dst.Write(accum, x, y, s, b);\n";
  }
  op->code_ += "  }\n}\n";
  builder.AddGpuOperation({source}, output, std::move(op), "onnx_cumprod");
  return output;
}

// Expand/compact raw 8- or 16-bit payloads around the common row selection.
// The row and axis permutations operate on opaque integer records, so even
// signaling NaNs and subnormals survive without floating-point conversions.
static ml_drift::TensorHandle TopKPayloads(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &input,
    int elements, int width, bool expand) {
  using namespace ml_drift;
  const int per_word = 4 / width;
  const int lanes = expand ? elements : (elements + per_word - 1) / per_word;
  const auto output = builder.AddTensor(BHWC(1, 1, 1, lanes), DataType::kInt32);
  const int slices = (lanes + 3) / 4;
  const int grid_x = std::min(slices, 1024);
  const int rows = (slices + grid_x - 1) / grid_x;
  const int grid_y = std::min(rows, 1024);
  auto op = std::make_unique<FixedGridOperation>(
      int3(grid_x, grid_y, (rows + grid_y - 1) / grid_y));
  op->AddSrcTensor("src", input.tensor_desc);
  op->AddDstTensor("dst", output.tensor_desc);
  op->args_.AddInt("grid_x", grid_x);
  op->args_.AddInt("grid_y", grid_y);
  op->args_.AddInt("elements", elements);
  op->args_.AddInt("per_word", per_word);
  op->args_.AddInt("value_bits", width * 8);
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= args.grid_x || gy >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + gy) * args.grid_x + gx;
  if (slice >= args.dst.Slices()) return;
  int4 result = args.dst::zero_value;
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
)";
  if (expand) {
    op->code_ += R"(
    int word = index / args.per_word;
    uint bits = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, word / 4)[word % 4]);
    uint mask = (1u << ucl::Convert<uint>(args.value_bits)) - 1u;
    uint shift = ucl::Convert<uint>(args.value_bits * (index % args.per_word));
    result[lane] = ucl::Convert<int>((bits >> shift) & mask);
)";
  } else {
    op->code_ += R"(
    uint bits = 0u;
    for (int part = 0; part < args.per_word; ++part) {
      int element = index * args.per_word + part;
      if (element < args.elements) {
        int payload = args.src.Read(0, 0, element / 4)[element % 4];
        bits |= ucl::Convert<uint>(payload) << ucl::Convert<uint>(args.value_bits * part);
      }
    }
    result[lane] = ucl::Reinterpret<uint, int>(bits);
)";
  }
  op->code_ += R"(
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
  builder.AddGpuOperation({input}, output, std::move(op),
                          expand ? "onnx_top_k_unpack" : "onnx_top_k_pack");
  return output;
}

struct TopKStorage {
  int bytes;
  int infinity_payload;
  bool signed_integer;
  bool fp32;
};

static TopKStorage ParseTopKStorage(int mode) {
  switch (mode) {
    case 0: return {4, 0, false, true};
    case 1: return {2, 0x7c00, false, false};
    case 2: return {2, 0x7f80, false, false};
    case 3: return {4, 0, true, false};
    case 4: return {4, 0, false, false};
    case 5: return {8, 0, true, false};
    case 6: return {8, 0, false, false};
    case 7: return {2, 0, true, false};
    case 8: return {2, 0, false, false};
    case 9: return {1, 0, true, false};
    case 10: return {1, 0, false, false};
    case 11: return {8, 0x7ff00000, false, false};
    default: throw std::invalid_argument("ML Drift TopK has an unsupported storage mode");
  }
}

struct TopKSelection {
  ml_drift::TensorHandle values;
  ml_drift::TensorHandle indices;
  std::optional<ml_drift::TensorHandle> upper;
};

static TopKSelection SelectTopK(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &input,
    const std::optional<ml_drift::TensorHandle> &input_upper,
    int axis, int k, bool largest, TopKStorage storage) {
  using namespace ml_drift;
  const bool fp64 = storage.bytes == 8 && storage.infinity_payload != 0;
  int perm[] = {0, 1, 2, 3};
  std::swap(perm[axis], perm[3]);
  const BHWC permutation(perm[0], perm[1], perm[2], perm[3]);
  const auto transpose = [&](const TensorHandle &value) {
    return axis == 3 ? value : builder.Transpose(value, permutation);
  };
  const auto source = transpose(input);
  const auto shape = source.tensor_desc.GetBHWCShape();
  const BHWC result_shape(shape.b, shape.h, shape.w, k);
  const auto data_type = source.tensor_desc.GetDataType();
  const auto values = builder.AddTensor(result_shape, data_type);
  const auto indices = builder.AddTensor(result_shape, DataType::kInt32);
  // One invocation owns a complete row and writes each packed output once.
  auto op = std::make_unique<FixedGridOperation>(int3(shape.w * shape.b, shape.h, 1));
  op->AddSrcTensor("src", source.tensor_desc);
  op->AddDstTensor("values", values.tensor_desc);
  op->AddDstTensor("indices", indices.tensor_desc);
  std::vector<TensorHandle> sources{source}, outputs{values, indices};
  std::optional<TensorHandle> upper;
  if (input_upper) {
    const auto src_upper = transpose(*input_upper);
    upper = builder.AddTensor(result_shape, DataType::kInt32);
    op->AddSrcTensor("src_upper", src_upper.tensor_desc);
    op->AddDstTensor("upper", upper->tensor_desc);
    sources.push_back(src_upper);
    outputs.push_back(*upper);
  }
  op->args_.AddInt("largest", largest);
  if (storage.infinity_payload) {
    op->args_.AddInt("infinity_payload", storage.infinity_payload);
  } else if (storage.signed_integer) {
    const unsigned sign_bit = std::min(storage.bytes, 4) * 8 - 1;
    op->args_.AddInt("sign_mask", std::bit_cast<int32_t>(uint32_t{1} << sign_bit));
  }
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int x = linear / args.src.Batch();
  int b = linear % args.src.Batch();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.src.Width() || y >= args.src.Height()) return;
  uint previous_key = 0u;
  uint previous_low = 0u;
  int previous_index = -1;
  for (int out_slice = 0; out_slice < args.values.Slices(); ++out_slice) {
    args.values::type values = args.values::zero_value;
    args.indices::type indices;
)";
  if (upper) op->code_ += "    int4 upper_values = args.upper::zero_value;\n";
  op->code_ += R"(
    for (int lane = 0; lane < 4; ++lane) {
      indices[lane] = 0;
      if (out_slice * 4 + lane < args.values.Channels()) {
        uint best_key = 0u;
        uint best_low = 0u;
        int best_index = -1;
        uint best_payload = 0u;
)";
  if (upper) op->code_ += "        uint best_upper_payload = 0u;\n";
  op->code_ += R"(
        for (int in_slice = 0; in_slice < args.src.Slices(); ++in_slice) {
          args.src::type source_lanes = args.src.Read(x, y, in_slice, b);
)";
  if (upper) op->code_ += "          int4 source_upper = args.src_upper.Read(x, y, in_slice, b);\n";
  op->code_ += R"(
          for (int in_lane = 0; in_lane < 4; ++in_lane) {
            int index = in_slice * 4 + in_lane;
            if (index < args.src.Channels()) {
)";
  if (storage.fp32) {
    op->code_ += "              uint payload = ucl::Reinterpret<float, uint>(source_lanes[in_lane]);\n";
  } else {
    op->code_ += "              uint payload = ucl::Reinterpret<int, uint>(source_lanes[in_lane]);\n";
  }
  if (upper) {
    // Lexicographic comparison of high and low words is exact for UINT64
    // and for INT64 after flipping the sign bit of the high word.
    op->code_ += R"(
              uint upper_payload = ucl::Reinterpret<int, uint>(source_upper[in_lane]);
              uint key = upper_payload;
              uint low = payload;
)";
  } else {
    op->code_ += "              uint key = payload;\n              uint low = 0u;\n";
  }
  if (fp64) {
    // Use only integer words, including the sign, exponent, and fraction
    // tests. Preserve the original pair when recording the winning value.
    op->code_ += R"(
              uint magnitude = upper_payload & 0x7fffffffu;
              uint infinity = ucl::Convert<uint>(args.infinity_payload);
              bool nan = magnitude > infinity || (magnitude == infinity && payload != 0u);
              bool zero = magnitude == 0u && payload == 0u;
              bool negative = !zero && (upper_payload & 0x80000000u) != 0u;
              key = negative ? ~upper_payload : magnitude ^ 0x80000000u;
              if (negative) low = ~low;
)";
  } else if (storage.infinity_payload) {
    op->code_ += R"(
              uint magnitude = payload & 32767u;
              uint order_bits = magnitude == 0u ? 0u : payload << 16u;
)";
  } else if (storage.fp32) {
    op->code_ += "              uint order_bits = payload;\n";
  }
  if (!fp64 && (storage.infinity_payload || storage.fp32)) {
    op->code_ += R"(
              key = order_bits ^ 0x80000000u;
              if ((order_bits & 0x80000000u) != 0u) key = ~order_bits;
)";
  } else if (storage.signed_integer) {
    op->code_ += "              key ^= ucl::Reinterpret<int, uint>(args.sign_mask);\n";
  }
  op->code_ += "              if (args.largest == 0) key = ~key;\n";
  if (upper) op->code_ += "              if (args.largest == 0) low = ~low;\n";
  if (fp64) {
    op->code_ += "              if (nan) { key = 0u; low = 0u; }\n";
  } else if (storage.infinity_payload) {
    // NaNs come after ordered values in both selection directions.
    op->code_ += "              if (magnitude > ucl::Convert<uint>(args.infinity_payload)) key = 0u;\n";
  }
  op->code_ += R"(
              bool after_previous = previous_index < 0 || key < previous_key ||
                  (key == previous_key && (low < previous_low ||
                      (low == previous_low && index > previous_index)));
              bool beats_best = best_index < 0 || key > best_key ||
                  (key == best_key && low > best_low);
              if (after_previous && beats_best) {
                best_key = key;
                best_low = low;
                best_index = index;
                best_payload = payload;
)";
  if (upper) op->code_ += "                best_upper_payload = upper_payload;\n";
  op->code_ += R"(
              }
            }
          }
        }
        previous_key = best_key;
        previous_low = best_low;
        previous_index = best_index;
)";
  op->code_ += storage.fp32
      ? "        values[lane] = ucl::Reinterpret<uint, float>(best_payload);\n"
      : "        values[lane] = ucl::Reinterpret<uint, int>(best_payload);\n";
  if (upper) op->code_ += "        upper_values[lane] = ucl::Reinterpret<uint, int>(best_upper_payload);\n";
  op->code_ += R"(
        indices[lane] = best_index;
      }
    }
    args.values.Write(values, x, y, out_slice, b);
    args.indices.Write(indices, x, y, out_slice, b);
)";
  if (upper) op->code_ += "    args.upper.Write(upper_values, x, y, out_slice, b);\n";
  op->code_ += "  }\n}\n";
  builder.AddGpuOperation(sources, outputs, std::move(op), "onnx_top_k");
  return {transpose(values), transpose(indices),
          upper ? std::optional(transpose(*upper)) : std::nullopt};
}

static ml_drift::TensorHandle SelectAxisIndex(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source,
    int32_t axis, bool minimum, bool last) {
  using namespace ml_drift;
  const auto shape = source.tensor_desc.GetBHWCShape();
  int32_t extents[] = {shape.b, shape.h, shape.w, shape.c};
  const auto length = extents[axis];
  extents[axis] = 1;
  const auto output = builder.AddTensor(
      BHWC(extents[0], extents[1], extents[2], extents[3]), DataType::kInt32);
  auto operation = std::make_unique<GPUOperation>();
  operation->AddSrcTensor("src", source.tensor_desc);
  operation->AddDstTensor("dst", output.tensor_desc);
  operation->args_.AddInt("axis", axis);
  operation->args_.AddInt("length", length);
  operation->args_.AddInt("minimum", minimum);
  operation->args_.AddInt("last", last);
  operation->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  operation->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.dst.Batch();
  int x = linear / args.dst.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.dst.Width() || y >= args.dst.Height() ||
      s >= args.dst.Slices()) return;
  args.dst::type indices;
  for (int lane = 0; lane < 4; ++lane) {
    int c = s * 4 + lane;
    indices[lane] = 0;
    if (c < args.dst.Channels()) {
      float4 first = args.src.Read(x, y, s, b);
      float best = first[lane];
      for (int i = 1; i < args.length; ++i) {
        int src_b = args.axis == 0 ? i : b;
        int src_y = args.axis == 1 ? i : y;
        int src_x = args.axis == 2 ? i : x;
        int src_c = args.axis == 3 ? i : c;
        float4 packed_lanes = args.src.Read(src_x, src_y, src_c / 4, src_b);
        float candidate = packed_lanes[src_c % 4];
        bool better = args.minimum != 0 ? candidate < best : candidate > best;
        if (better || (args.last != 0 && candidate == best)) {
          best = candidate;
          indices[lane] = i;
        }
      }
    }
  }
  args.dst.Write(indices, x, y, s, b);
}
)";
  builder.AddGpuOperation({source}, output, std::move(operation),
                          "onnx_select_axis_index");
  return output;
}

static ml_drift::TensorHandle Hardmax(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source,
    const int32_t *parameters) {
  using namespace ml_drift;
  if (!parameters || parameters[0] < 0 || parameters[0] >= 4) {
    throw std::invalid_argument("ML Drift Hardmax axis must be in [0, 4)");
  }
  const int32_t axis = parameters[0];
  const auto indices = SelectAxisIndex(builder, source, axis, false, false);
  const auto output = builder.AddTensor(source.tensor_desc.GetBHWCShape(),
                                        DataType::kFloat32);
  auto operation = std::make_unique<GPUOperation>();
  operation->AddSrcTensor("indices", indices.tensor_desc);
  operation->AddDstTensor("dst", output.tensor_desc);
  operation->args_.AddInt("axis", axis);
  operation->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  operation->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.dst.Batch();
  int x = linear / args.dst.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.dst.Width() || y >= args.dst.Height() ||
      s >= args.dst.Slices()) return;
  int src_b = args.axis == 0 ? 0 : b;
  int src_y = args.axis == 1 ? 0 : y;
  int src_x = args.axis == 2 ? 0 : x;
  int src_s = args.axis == 3 ? 0 : s;
  args.indices::type selected = args.indices.Read(src_x, src_y, src_s, src_b);
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int c = s * 4 + lane;
    int coordinate = x;
    int selected_lane = lane;
    if (args.axis == 0) {
      coordinate = b;
    } else if (args.axis == 1) {
      coordinate = y;
    } else if (args.axis == 3) {
      coordinate = c;
      selected_lane = 0;
    }
    if (c < args.dst.Channels() && selected[selected_lane] == coordinate) {
      result[lane] = 1.0f;
    }
  }
  args.dst.Write(result, x, y, s, b);
}
)";
  builder.AddGpuOperation({indices}, output, std::move(operation),
                          "onnx_hardmax_one_hot");
  return output;
}

static ml_drift::TensorHandle LocalResponseNormalization(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source,
    int axis, const int32_t *parameters) {
  using namespace ml_drift;
  const int size = parameters[0];
  if (size <= 0 || axis < 1 || axis > 3) {
    throw std::invalid_argument("ML Drift LRN requires a positive window size and a channel axis");
  }
  const auto shape = source.tensor_desc.GetBHWCShape();
  const int channel_extents[] = {shape.b, shape.h, shape.w, shape.c};
  const auto output = builder.AddTensor(shape, DataType::kFloat32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("src", source.tensor_desc);
  op->AddDstTensor("dst", output.tensor_desc);
  op->args_.AddInt("before", (size - 1) / 2);
  op->args_.AddInt("after", size / 2);
  op->args_.AddInt("channels", channel_extents[axis]);
  op->args_.AddFloat("scale", std::bit_cast<float>(parameters[1]) / float(size));
  op->args_.AddFloat("exponent", std::bit_cast<float>(parameters[2]));
  op->args_.AddFloat("bias", std::bit_cast<float>(parameters[3]));
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  const std::string coords[] = {"b", "y", "x", "c"};
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int x = linear / args.dst.Batch();
  int b = linear % args.dst.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.dst.Width() || y >= args.dst.Height() ||
      s >= args.dst.Slices()) return;
  float4 original = args.src.Read(x, y, s, b);
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int c = s * 4 + lane;
    if (c < args.dst.Channels()) {
)";
  op->code_ += "      int center = " + coords[axis] + ";\n";
  op->code_ += R"(
      int begin = center - min(center, args.before);
      int end = center + min(args.channels - 1 - center, args.after);
      float sum = 0.0f;
      for (int i = begin; i <= end; ++i) {
)";
  const std::string read_x = axis == 2 ? "i" : "x";
  const std::string read_y = axis == 1 ? "i" : "y";
  const std::string read_s = axis == 3 ? "i / 4" : "s";
  const std::string read_lane = axis == 3 ? "i % 4" : "lane";
  op->code_ += "        float4 source_lanes = args.src.Read(" + read_x + ", " +
               read_y + ", " + read_s + ", b);\n";
  op->code_ += "        float value = source_lanes[" + read_lane + "];\n";
  op->code_ += R"(
        sum += value * value;
      }
      result[lane] = original[lane] / pow(args.bias + args.scale * sum, args.exponent);
    }
  }
  args.dst.Write(result, x, y, s, b);
}
)";
  builder.AddGpuOperation({source}, output, std::move(op), "onnx_lrn");
  return output;
}

static ml_drift::TensorHandle LpNormalization(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source,
    const int32_t *parameters, FloatBinaryAction action = FloatBinaryAction::kNormalize) {
  using namespace ml_drift;
  if (!parameters || parameters[0] < 0 || parameters[0] >= 4 ||
      (parameters[1] != 1 && parameters[1] != 2)) {
    throw std::invalid_argument("ML Drift LpNormalization needs a valid axis and p of 1 or 2");
  }
  const Axis axes[] = {Axis::kBatch, Axis::kHeight, Axis::kWidth, Axis::kChannels};
  const bool square = parameters[1] == 2;
  const auto magnitudes = builder.Elementwise(
      source, square ? OperationType::kSquare : OperationType::kAbs);
  auto norm = builder.Reduce(magnitudes, Reduce::Type::kSum, {axes[parameters[0]]});
  if (square) norm = builder.Elementwise(norm, OperationType::kSqrt);
  return FloatBinary(builder, source, norm, action);
}

static ml_drift::TensorHandle MeanVarianceNormalization(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source,
    const int32_t *parameters) {
  using namespace ml_drift;
  if (!parameters || parameters[0] < 1 || parameters[0] > 15) {
    throw std::invalid_argument(
        "ML Drift MeanVarianceNormalization requires a nonempty set of BHWC axes");
  }
  const Axis axes[] = {Axis::kBatch, Axis::kHeight, Axis::kWidth, Axis::kChannels};
  std::set<Axis> reduced;
  for (int i = 0; i < 4; ++i) {
    if (parameters[0] & (1 << i)) reduced.insert(axes[i]);
  }
  const auto shape = source.tensor_desc.GetBHWCShape();
  const auto mean = builder.Reduce(source, Reduce::Type::kMean, reduced);
  const auto centered = builder.Elementwise(
      source, builder.Tile(mean, shape), OperationType::kSub);
  const auto squares = builder.Elementwise(centered, OperationType::kSquare);
  const auto variance = builder.Reduce(squares, Reduce::Type::kMean, reduced);
  const auto deviation = builder.Elementwise(variance, OperationType::kSqrt);
  const float epsilon = std::bit_cast<float>(parameters[1]);
  const auto offset = builder.AddConstantTensor(
      nxrt_drift::InputTensor(BHWC(1, 1, 1, 1), &epsilon), DataType::kFloat32);
  const auto denominator = builder.Elementwise(
      deviation, builder.Tile(offset, deviation.tensor_desc.GetBHWCShape()),
      OperationType::kAdd);
  return builder.Elementwise(
      centered, builder.Tile(denominator, shape), OperationType::kDiv);
}

static ml_drift::TensorHandle LpPool(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &input,
    const ml_drift::BHWC &shape, const int32_t *parameters) {
  using namespace ml_drift;
  const auto src = input.tensor_desc.GetBHWCShape();
  if (shape.b != src.b || shape.h != src.h ||
      std::any_of(parameters, parameters + 4, [](int v) { return v <= 0; }) ||
      parameters[4] < 0 || parameters[5] < 0 || parameters[6] <= 0 ||
      int64_t(shape.w - 1) * parameters[2] + parameters[0] > INT32_MAX ||
      int64_t(shape.c - 1) * parameters[3] + parameters[1] > INT32_MAX) {
    throw std::invalid_argument("ML Drift LpPool has invalid or unrepresentable window geometry");
  }
  const int power = parameters[6];
  const auto output = builder.AddTensor(shape, DataType::kFloat32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("src", input.tensor_desc);
  op->AddDstTensor("dst", output.tensor_desc);
  op->args_.AddInt("kh", parameters[0]);
  op->args_.AddInt("kw", parameters[1]);
  op->args_.AddInt("sh", parameters[2]);
  op->args_.AddInt("sw", parameters[3]);
  op->args_.AddInt("pt", parameters[4]);
  op->args_.AddInt("pl", parameters[5]);
  if (power > 2) {
    op->args_.AddFloat("power", float(power));
    op->args_.AddFloat("root", 1.0f / float(power));
  }
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.dst.Batch();
  int y = linear / args.dst.Batch();
  int c = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (y >= args.dst.Width() || c >= args.dst.Height() ||
      s >= args.dst.Slices()) return;
  int top = y * args.sh - args.pt;
  float4 values = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int x = s * 4 + lane;
    if (x < args.dst.Channels()) {
      int left = x * args.sw - args.pl;
      float sum = 0.0f;
      for (int h = max(0, top); h < min(args.src.Width(), top + args.kh); ++h) {
        for (int w = max(0, left); w < min(args.src.Channels(), left + args.kw); ++w) {
          float4 packed_lanes = args.src.Read(h, c, w / 4, b);
          float value = packed_lanes[w % 4];
)";
  if (power == 1) {
    op->code_ += "          sum += fabs(value);\n";
  } else if (power == 2) {
    op->code_ += "          sum += value * value;\n";
  } else {
    op->code_ += "          if (value != 0.0f) { sum += pow(fabs(value), args.power); }\n";
  }
  op->code_ += "        }\n      }\n";
  if (power == 2) {
    op->code_ += "      sum = sqrt(sum);\n";
  } else if (power > 2) {
    op->code_ += "      if (sum != 0.0f) { sum = pow(sum, args.root); }\n";
  }
  op->code_ += R"(
      values[lane] = sum;
    }
  }
  args.dst.Write(values, y, c, s, b);
}
)";
  builder.AddGpuOperation({input}, output, std::move(op), "onnx_lp_pool");
  return output;
}

static ml_drift::TensorHandle Shrink(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source,
    const int32_t *parameters) {
  if (!parameters) {
    throw std::invalid_argument("ML Drift Shrink requires bias and lambd");
  }
  ml_drift::ElementwiseDescriptor descriptor;
  descriptor.args.AddFloat("bias", std::bit_cast<float>(parameters[0]));
  descriptor.args.AddFloat("lambd", std::bit_cast<float>(parameters[1]));
  for (const char lane : {'x', 'y', 'z', 'w'}) {
    descriptor.code += std::string("{ float x = in_value.") + lane + ";\n";
    descriptor.code += R"(
  float y = 0.0f;
  if (x < -args.lambd) {
    y = x + args.bias;
  } else if (x > args.lambd) {
    y = x - args.bias;
  }
)";
    descriptor.code += std::string("  out_value.") + lane + " = y; }\n";
  }
  return builder.Elementwise(source, std::move(descriptor), "onnx_shrink");
}

static ml_drift::TensorHandle MaskInvalidSoftmaxRows(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source,
    const ml_drift::TensorHandle &output, ml_drift::Axis axis) {
  using namespace ml_drift;
  ElementwiseDescriptor classify;
  ElementwiseDescriptor invalid;
  for (const char lane : {'x', 'y', 'z', 'w'}) {
    const std::string field(1, lane);
    const std::string destination = "out_value." + field;
    classify.code += "{ uint bits = ucl::Reinterpret<float, uint>(in_value." + field +
        "); float code = 1.0f;\n"
        "  if (bits == 0xff800000u) { code = 0.0f; }\n"
        "  if (bits == 0x7f800000u || (bits & 0x7fffffffu) > 0x7f800000u) { code = 2.0f; }\n"
        "  " + destination + " = code; }\n";
    invalid.code += destination + " = 1.0f;\n"
                    "if (in_value." + field + " == 1.0f) { " + destination + " = 0.0f; }\n";
  }
  // A NaN or positive infinity invalidates the entire group. A group of
  // exclusively negative infinities is invalid too.
  const auto classes = builder.Elementwise(
      source, std::move(classify), "onnx_softmax_classify_logits");
  const auto groups = builder.Reduce(classes, Reduce::Type::kMaximum, {axis});
  const auto flags = builder.Elementwise(
      groups, std::move(invalid), "onnx_softmax_invalid_groups");
  return FloatBinary(builder, output, flags, FloatBinaryAction::kApplyMask);
}

static ml_drift::TensorHandle AxisSoftmax(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source,
    ml_drift::Axis axis, bool logarithmic, bool packed_input = false) {
  using namespace ml_drift;
  const auto shape = source.tensor_desc.GetBHWCShape();
  const auto maximum = builder.Reduce(source, Reduce::Type::kMaximum, {axis});
  const auto centered = builder.Elementwise(
      source, builder.Tile(maximum, shape), OperationType::kSub);
  const auto exponent = builder.Elementwise(centered, OperationType::kExp);
  const auto sum = builder.Reduce(exponent, Reduce::Type::kSum, {axis});
  if (!logarithmic) {
    const auto probabilities =
        FloatBinary(builder, exponent, sum, FloatBinaryAction::kNormalizeNaNOnZero);
    return packed_input ? MaskInvalidSoftmaxRows(builder, source, probabilities, axis)
                        : probabilities;
  }
  TensorHandle log_sum;
  if (packed_input) {
    // Summing with the maximum's unit weight can round away tiny probabilities.
    ElementwiseDescriptor exclude_maxima;
    for (const char lane : {'x', 'y', 'z', 'w'}) {
      const std::string shifted = std::string("in_value.") + lane;
      exclude_maxima.code += std::string("out_value.") + lane + " = " + shifted +
                            " == 0.0f ? 0.0f : exp(" + shifted + ");\n";
    }
    const auto tails = builder.Elementwise(
        centered, std::move(exclude_maxima), "onnx_log_softmax_exclude_maxima");
    const auto tail_sum = builder.Reduce(tails, Reduce::Type::kSum, {axis});
    log_sum = FloatBinary(builder, sum, tail_sum, FloatBinaryAction::kLogWithSmallTail);
  } else {
    log_sum = builder.Elementwise(sum, OperationType::kLog);
  }
  const auto probabilities =
      builder.Elementwise(centered, builder.Tile(log_sum, shape), OperationType::kSub);
  return packed_input ? MaskInvalidSoftmaxRows(builder, source, probabilities, axis)
                      : probabilities;
}

static ml_drift::TensorHandle LogSoftmax(
    ml_drift::GpuModelBuilder &builder,
    const ml_drift::TensorHandle &input, const int32_t *parameters) {
  using namespace ml_drift;
  const Axis axes[] = {Axis::kBatch, Axis::kHeight, Axis::kWidth,
                       Axis::kChannels};
  if (!parameters || parameters[0] < 0 || parameters[0] >= 4) {
    throw std::invalid_argument("ML Drift LogSoftmax axis must be in [0, 4)");
  }
  const auto original = input.tensor_desc.GetBHWCShape();
  const auto shape = parameters[1] == 0
                         ? original
                         : BHWC(1, 1, parameters[1], parameters[2]);
  if (shape.DimensionsProduct() != original.DimensionsProduct() ||
      shape.w <= 0 || shape.c <= 0) {
    throw std::invalid_argument("ML Drift LogSoftmax flatten dimensions do not match the input");
  }
  const auto axis = axes[parameters[0]];
  const auto source = shape == original ? input : builder.Reshape(input, shape);
  const auto result = AxisSoftmax(builder, source, axis, true);
  return shape == original ? result : builder.Reshape(result, original);
}

static ml_drift::TensorHandle LowerI64ToF32(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source);

struct NxrtDriftLoweringValue {
  const ml_drift::TensorHandle *tensor;
};

struct NxrtDriftLoweringBuilder {
  ml_drift::GpuModelBuilder *builder;
  std::optional<ml_drift::TensorHandle> tiled;
  std::optional<ml_drift::TensorHandle> result;
  NxrtDriftLoweringValue tiled_view{nullptr};
  NxrtDriftLoweringValue result_view{nullptr};
};

namespace {
const NxrtDriftLoweringValue *LoweringTile(
    NxrtDriftLoweringBuilder *context, const NxrtDriftLoweringValue *value,
    const int32_t shape[4], char *error, size_t error_size) {
  try {
    if (!context || !context->builder || !value || !value->tensor || !shape ||
        context->tiled) {
      throw std::invalid_argument(
          "ML Drift Add tile requires a live builder, value and unused temporary");
    }
    Channels(shape, 4);
    context->tiled.emplace(context->builder->Tile(
        *value->tensor, ml_drift::BHWC(shape[0], shape[1], shape[2], shape[3])));
    context->tiled_view.tensor = &*context->tiled;
    return &context->tiled_view;
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
  } catch (...) {
    SetError(error, error_size,
             "ML Drift Add tile raised an unknown native exception");
  }
  return nullptr;
}

const NxrtDriftLoweringValue *LoweringAdd(
    NxrtDriftLoweringBuilder *context, const NxrtDriftLoweringValue *left,
    const NxrtDriftLoweringValue *right, char *error, size_t error_size) {
  try {
    if (!context || !context->builder || !left || !left->tensor || !right ||
        !right->tensor || context->result) {
      throw std::invalid_argument(
          "ML Drift Add requires a live builder, two values and an unused result");
    }
    context->result.emplace(context->builder->Elementwise(
        *left->tensor, *right->tensor, ml_drift::OperationType::kAdd));
    context->result_view.tensor = &*context->result;
    return &context->result_view;
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
  } catch (...) {
    SetError(error, error_size,
             "ML Drift Add raised an unknown native exception");
  }
  return nullptr;
}
}  // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile_typed_region_v2(
    const NxrtDriftRegionInput *inputs, size_t input_count,
    const float *const *constant_data, const NxrtDriftRegionNode *nodes,
    size_t node_count, const uint32_t *outputs, size_t output_count,
    NxrtDriftLowerRegionAdd lower_add, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!inputs || !input_count || !constant_data || !nodes || !node_count ||
        !outputs || !output_count ||
        node_count > std::numeric_limits<uint32_t>::max() ||
        input_count > std::numeric_limits<uint32_t>::max() - node_count) {
      throw std::invalid_argument(
          "ML Drift region requires inputs and operations");
    }
    if (!lower_add) {
      throw std::invalid_argument(
          "ML Drift region is missing the Rust Add lowering callback; load a matching plugin and backend");
    }
    for (size_t i = 0; i < input_count; ++i) {
      switch (inputs[i].storage) {
        case NXRT_DRIFT_REGION_INPUT_FP32:
          break;
        case NXRT_DRIFT_REGION_INPUT_I64_TO_F32:
          if (constant_data[i]) {
            throw std::invalid_argument("ML Drift region INT64 imports require a runtime input binding");
          }
          break;
        default:
          throw std::invalid_argument("ML Drift region has an unsupported input storage type");
      }
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    const auto shape_of = [](const int32_t *dims) {
      Channels(dims, 4);
      return BHWC(dims[0], dims[1], dims[2], dims[3]);
    };
    // The program's value numbers are inputs followed by one result per
    // instruction. Recognize the last-axis RMS calculation in that SSA form,
    // then retain any original intermediates still exposed or used elsewhere.
    std::vector<NxrtDriftRegionNode> program(nodes, nodes + node_count);
    const auto has_right = [](uint32_t op) {
      return IsBinary(op) || op == NXRT_DRIFT_REGION_MATMUL ||
             op == NXRT_DRIFT_REGION_CONCAT || op == NXRT_DRIFT_REGION_CONV2D ||
             op == NXRT_DRIFT_REGION_PAD_CONSTANT ||
             op == NXRT_DRIFT_REGION_CONV_TRANSPOSE_2D ||
             op == NXRT_DRIFT_REGION_SMALL_ATTENTION ||
             op == NXRT_DRIFT_REGION_COMPARE_SELECT;
    };
    for (size_t i = 0; i < node_count; ++i) {
      const auto &node = program[i].node;
      const size_t earlier = input_count + i;
      if (node.left >= earlier ||
          (has_right(node.op) && node.right >= earlier)) {
        throw std::invalid_argument(
            "ML Drift region input must name an earlier value");
      }
      // RMS is emitted only after verifying the source expression below.
      if (node.op == NXRT_DRIFT_REGION_COMPARE_SELECT &&
          (static_cast<size_t>(program[i].geometry[0]) >= earlier ||
           static_cast<size_t>(program[i].geometry[1]) >= earlier)) {
        throw std::invalid_argument(
            "ML Drift region CompareSelect values must name earlier operands");
      }
      if (node.op >= NXRT_DRIFT_REGION_RMS &&
          node.op != NXRT_DRIFT_REGION_COMPARE_SELECT && !IsUnary(node.op) &&
          !IsBinary(node.op) && node.op != NXRT_DRIFT_REGION_CONV2D &&
          (node.op < NXRT_DRIFT_REGION_MAX_POOL ||
           node.op > NXRT_DRIFT_REGION_AVG_POOL_INCLUDE_PAD) &&
          (node.op < NXRT_DRIFT_REGION_PAD_CONSTANT ||
           node.op > NXRT_DRIFT_REGION_PAD_WRAP) &&
          node.op != NXRT_DRIFT_REGION_CONV_TRANSPOSE_2D &&
          node.op != NXRT_DRIFT_REGION_LOG_SOFTMAX &&
          node.op != NXRT_DRIFT_REGION_HARDMAX &&
          node.op != NXRT_DRIFT_REGION_LP_NORMALIZATION &&
          node.op != NXRT_DRIFT_REGION_MEAN_VARIANCE_NORMALIZATION &&
          node.op != NXRT_DRIFT_REGION_SHRINK &&
          node.op != NXRT_DRIFT_REGION_LP_POOL &&
          (node.op < NXRT_DRIFT_REGION_LRN_HEIGHT ||
           node.op > NXRT_DRIFT_REGION_LRN_CHANNELS)) {
        throw std::invalid_argument(
            "ML Drift region instruction is unsupported");
      }
      shape_of(program[i].output);
    }
    const auto producer =
        [&](uint32_t id, uint32_t operation) -> const NxrtDriftRegionNode * {
      if (id < input_count)
        return nullptr;
      const auto &instruction = program[id - input_count];
      return instruction.node.op == operation ? &instruction : nullptr;
    };
    const auto dims_of = [&](uint32_t id) {
      return id < input_count ? inputs[id].shape
                              : program[id - input_count].output;
    };
    const auto scalar = [&](uint32_t id, float *value) {
      if (id >= input_count || !constant_data[id] ||
          shape_of(dims_of(id)).DimensionsProduct() != 1)
        return false;
      *value = constant_data[id][0];
      return true;
    };
    // An exposed reciprocal must come from the same arithmetic as Y.
    std::vector<size_t> uses(input_count + node_count, 0);
    for (const auto &instruction : program) {
      if (instruction.node.left < uses.size()) ++uses[instruction.node.left];
      if (instruction.node.right < uses.size()) ++uses[instruction.node.right];
    }
    for (size_t i = 0; i < output_count; ++i) {
      if (outputs[i] < uses.size()) ++uses[outputs[i]];
    }
    for (auto &instruction : program) {
      auto &node = instruction.node;
      if (node.op != NXRT_DRIFT_MUL)
        continue;
      uint32_t source = node.left;
      uint32_t reciprocal = node.right;
      const auto *divide = producer(reciprocal, NXRT_DRIFT_DIV);
      if (!divide) {
        source = node.right;
        reciprocal = node.left;
        divide = producer(reciprocal, NXRT_DRIFT_DIV);
      }
      if (!divide || uses[reciprocal] != 1)
        continue;
      float numerator;
      if (!scalar(divide->node.left, &numerator) || numerator != 1.0f)
        continue;
      const auto *sqrt = producer(divide->node.right, NXRT_DRIFT_SQRT);
      const auto *add =
          sqrt ? producer(sqrt->node.left, NXRT_DRIFT_ADD) : nullptr;
      if (!add)
        continue;
      const auto *mean = producer(add->node.left, NXRT_DRIFT_REGION_MEAN);
      uint32_t epsilon_id = add->node.right;
      if (!mean) {
        mean = producer(add->node.right, NXRT_DRIFT_REGION_MEAN);
        epsilon_id = add->node.left;
      }
      if (!mean)
        continue;
      float epsilon, exponent;
      if (!scalar(epsilon_id, &epsilon) || !(epsilon > 0.0f) ||
          !std::isfinite(epsilon))
        continue;
      const auto *square = producer(mean->node.left, NXRT_DRIFT_MUL);
      if (square) {
        if (square->node.left != source || square->node.right != source)
          continue;
      } else {
        square = producer(mean->node.left, NXRT_DRIFT_POW);
        if (!square || square->node.left != source ||
            !scalar(square->node.right, &exponent) || exponent != 2.0f)
          continue;
      }
      const auto source_shape = shape_of(dims_of(source));
      const BHWC reduced(source_shape.b, source_shape.h, source_shape.w, 1);
      if (shape_of(square->output) != source_shape ||
          shape_of(mean->output) != reduced ||
          shape_of(add->output) != reduced ||
          shape_of(sqrt->output) != reduced ||
          shape_of(divide->output) != reduced ||
          shape_of(instruction.output) != source_shape)
        continue;
      node = {NXRT_DRIFT_REGION_RMS, source, 0};
      static_assert(sizeof(epsilon) == sizeof(instruction.geometry[0]));
      std::memcpy(&instruction.geometry[0], &epsilon, sizeof(epsilon));
    }

    for (auto &instruction : program) {
      auto &node = instruction.node;
      if (node.op != NXRT_DRIFT_REGION_MATMUL)
        continue;
      const auto *softmax = producer(node.left, NXRT_DRIFT_REGION_SOFTMAX);
      const auto *add =
          softmax ? producer(softmax->node.left, NXRT_DRIFT_ADD) : nullptr;
      if (!add)
        continue;
      const auto *scores = producer(add->node.left, NXRT_DRIFT_REGION_MATMUL);
      uint32_t mask_id = add->node.right;
      if (!scores) {
        scores = producer(add->node.right, NXRT_DRIFT_REGION_MATMUL);
        mask_id = add->node.left;
      }
      if (!scores || scores->node.right > INT32_MAX || mask_id > INT32_MAX)
        continue;
      const auto *geometry = scores->geometry;
      const int batch = geometry[0], rows = geometry[2], width = geometry[3],
                keys = geometry[4];
      if (keys <= 0 || keys > 16 || rows <= 0 || rows > 4 || width <= 0 ||
          width > 128 || instruction.geometry[4] > 128)
        continue;
      const auto q = shape_of(dims_of(scores->node.left));
      const auto k = shape_of(dims_of(scores->node.right));
      const auto v = shape_of(dims_of(node.right));
      const auto mask = shape_of(dims_of(mask_id));
      const BHWC attention(1, batch, rows, keys);
      if (shape_of(scores->output) != attention ||
          shape_of(add->output) != attention ||
          shape_of(softmax->output) != attention ||
          q != BHWC(1, batch, rows, width) ||
          k != BHWC(1, geometry[1], width, keys) ||
          v !=
              BHWC(1, instruction.geometry[1], keys, instruction.geometry[4]) ||
          shape_of(instruction.output) != BHWC(1, batch, rows, v.c) ||
          (k.h != 1 && k.h != batch) || (v.h != 1 && v.h != batch) ||
          mask.b != 1 || (mask.h != 1 && mask.h != batch) ||
          (mask.w != 1 && mask.w != rows) || (mask.c != 1 && mask.c != keys) ||
          instruction.geometry[0] != batch || instruction.geometry[2] != rows ||
          instruction.geometry[3] != keys)
        continue;
      instruction.geometry[0] = static_cast<int32_t>(scores->node.right);
      instruction.geometry[1] = static_cast<int32_t>(mask_id);
      node = {NXRT_DRIFT_REGION_SMALL_ATTENTION, scores->node.left, node.right};
    }

    // A shared immutable projection is packed by FullyConnected itself.
    const auto projection_weight = [&](const NxrtDriftRegionNode &instruction) {
      const auto &node = instruction.node;
      return node.op == NXRT_DRIFT_REGION_MATMUL && instruction.geometry[1] == 1 &&
                     node.right < input_count
                 ? constant_data[node.right]
                 : nullptr;
    };
    std::vector<bool> live(input_count + node_count);
    for (size_t i = 0; i < output_count; ++i) {
      if (outputs[i] < input_count || outputs[i] >= live.size()) {
        throw std::invalid_argument(
            "ML Drift region output must name a computed value");
      }
      live[outputs[i]] = true;
    }
    for (size_t i = node_count; i-- > 0;) {
      if (!live[input_count + i])
        continue;
      const auto &node = program[i].node;
      live[node.left] = true;
      if (has_right(node.op) && !projection_weight(program[i]))
        live[node.right] = true;
      if (node.op == NXRT_DRIFT_REGION_SMALL_ATTENTION ||
          node.op == NXRT_DRIFT_REGION_COMPARE_SELECT) {
        live[program[i].geometry[0]] = true;
        live[program[i].geometry[1]] = true;
      }
    }
    std::vector<TensorHandle> values;
    values.reserve(input_count + node_count);
    for (size_t i = 0; i < input_count; ++i) {
      const auto shape = shape_of(inputs[i].shape);
      if (inputs[i].storage == NXRT_DRIFT_REGION_INPUT_I64_TO_F32) {
        const int elements = shape.DimensionsProduct();
        if (elements > (INT32_MAX - 3) / 4) {
          throw std::invalid_argument("ML Drift region INT64 import exceeds the cast index capacity");
        }
        const BHWC wire_shape(1, 1, elements, 2);
        const auto source = builder.AddTensor(wire_shape, DataType::kInt32);
        graph->inputs.push_back(source.id);
        graph->input_ports.push_back({wire_shape, DataType::kInt32});
        const auto cast = LowerI64ToF32(builder, source);
        values.push_back(cast.tensor_desc.GetBHWCShape() == shape
                             ? cast : builder.Reshape(cast, shape));
        continue;
      }
      if (constant_data[i]) {
        if (!live[i]) {
          values.emplace_back();
          continue;
        }
        values.push_back(nxrt_drift::AddBufferConstant(
            builder, graph->backend->Info(), shape, constant_data[i]));
        continue;
      }
      values.push_back(builder.AddTensor(shape, DataType::kFloat32));
      graph->inputs.push_back(values.back().id);
      graph->input_ports.push_back({shape});
    }
    const auto reshape = [&](const TensorHandle &value, BHWC shape) {
      const auto previous = value.tensor_desc.GetBHWCShape();
      if (previous.DimensionsProduct() != shape.DimensionsProduct()) {
        throw std::invalid_argument(
            "ML Drift region reshape changes the element count");
      }
      return previous == shape ? value : builder.Reshape(value, shape);
    };
    for (size_t i = 0; i < node_count; ++i) {
      if (!live[input_count + i]) {
        values.emplace_back();
        continue;
      }
      const auto &instruction = program[i];
      const auto &node = instruction.node;
      const auto output_shape = shape_of(instruction.output);
      const bool binary = IsBinary(node.op) ||
                          node.op == NXRT_DRIFT_REGION_MATMUL ||
                          node.op == NXRT_DRIFT_REGION_CONCAT;
      if (node.left >= values.size() ||
          (binary && node.right >= values.size())) {
        throw std::invalid_argument(
            "ML Drift region input must name an earlier value");
      }
      const auto left = values[node.left];
      const auto broadcasts = [&](const TensorHandle &value) {
        const auto shape = value.tensor_desc.GetBHWCShape();
        return (shape.b == 1 || shape.b == output_shape.b) &&
               (shape.h == 1 || shape.h == output_shape.h) &&
               (shape.w == 1 || shape.w == output_shape.w) &&
               (shape.c == 1 || shape.c == output_shape.c);
      };
      if (node.op == NXRT_DRIFT_REGION_COMPARE_SELECT) {
        std::array<TensorHandle, 4> operands{left, values[node.right],
                                             values[instruction.geometry[0]],
                                             values[instruction.geometry[1]]};
        for (auto &operand : operands) {
          if (!broadcasts(operand)) {
            throw std::invalid_argument("ML Drift CompareSelect operand does "
                                        "not broadcast to the result");
          }
          if (operand.tensor_desc.GetBHWCShape() != output_shape)
            operand = builder.Tile(operand, output_shape);
        }
        values.push_back(CompareSelect(builder, operands, output_shape));
      } else if (node.op >= NXRT_DRIFT_REGION_PAD_CONSTANT &&
                 node.op <= NXRT_DRIFT_REGION_PAD_WRAP) {
        const auto source = left.tensor_desc.GetBHWCShape();
        const int32_t source_dims[] = {source.b, source.h, source.w, source.c};
        const auto *params = instruction.geometry;
        for (int axis = 0; axis < 4; ++axis) {
          if (params[axis] < 0 || params[axis + 4] < 0 ||
              int64_t(source_dims[axis]) + params[axis] + params[axis + 4] != instruction.output[axis] ||
              (node.op == NXRT_DRIFT_REGION_PAD_REFLECT &&
               (params[axis] >= source_dims[axis] || params[axis + 4] >= source_dims[axis]))) {
            throw std::invalid_argument("ML Drift Pad output geometry or reflection extent is invalid");
          }
        }
        if (node.op == NXRT_DRIFT_REGION_PAD_WRAP || node.op == NXRT_DRIFT_REGION_PAD_EDGE) {
          values.push_back(IndexedPad(builder, left, output_shape, params,
                                      node.op == NXRT_DRIFT_REGION_PAD_WRAP));
        } else {
          PadAttributes attr;
          attr.prepended = BHWC(params[0], params[1], params[2], params[3]);
          attr.appended = BHWC(params[4], params[5], params[6], params[7]);
          if (node.op == NXRT_DRIFT_REGION_PAD_CONSTANT) {
            if (!scalar(node.right, &attr.constant_values)) {
              throw std::invalid_argument("ML Drift constant Pad needs an immutable FP32 scalar");
            }
          } else {
            attr.type = PaddingContentType::kReflect;
          }
          values.push_back(builder.Padding(left, attr));
        }
      } else if (node.op >= NXRT_DRIFT_REGION_MAX_POOL &&
                 node.op <= NXRT_DRIFT_REGION_AVG_POOL_INCLUDE_PAD) {
        const auto input_shape = left.tensor_desc.GetBHWCShape();
        const auto *params = instruction.geometry;
        if (std::any_of(params, params + 4, [](int v) { return v <= 0; }) ||
            std::any_of(params + 4, params + 8, [](int v) { return v < 0; })) {
          throw std::invalid_argument("ML Drift pooling requires positive kernel and stride and nonnegative padding");
        }
        const auto padded_height = int64_t(input_shape.w) + params[4] + params[6];
        const auto padded_width = int64_t(input_shape.c) + params[5] + params[7];
        if (padded_height > INT32_MAX || padded_width > INT32_MAX ||
            padded_height < params[0] || padded_width < params[1]) {
          throw std::invalid_argument("ML Drift pooling window has invalid padded geometry");
        }
        const int32_t padded[] = {input_shape.b, int32_t(padded_height),
                                  int32_t(padded_width), input_shape.h};
        Channels(padded, 4);
        const BHWC expected(input_shape.b, input_shape.h,
                            (padded[1] - params[0]) / params[2] + 1,
                            (padded[2] - params[1]) / params[3] + 1);
        if (output_shape != expected) {
          throw std::invalid_argument("ML Drift pooling result shape disagrees with the window");
        }
        auto sample = builder.Transpose(left, BHWC(0, 2, 3, 1));
        Pooling2DAttributes attr;
        attr.type = node.op == NXRT_DRIFT_REGION_MAX_POOL
                        ? PoolingType::kMax : PoolingType::kAverage;
        attr.kernel = HW(params[0], params[1]);
        attr.strides = HW(params[2], params[3]);
        if (node.op == NXRT_DRIFT_REGION_AVG_POOL_INCLUDE_PAD) {
          PadAttributes padding;
          padding.prepended = BHWC(0, params[4], params[5], 0);
          padding.appended = BHWC(0, params[6], params[7], 0);
          sample = builder.Padding(sample, padding);
          attr.padding.prepended = HW(0, 0);
          attr.padding.appended = HW(0, 0);
        } else {
          attr.padding.prepended = HW(params[4], params[5]);
          attr.padding.appended = HW(params[6], params[7]);
        }
        values.push_back(builder.Transpose(builder.Pooling(sample, attr),
                                           BHWC(0, 3, 1, 2)));
      } else if (node.op == NXRT_DRIFT_REGION_CONV_TRANSPOSE_2D) {
        const auto &right = values[node.right];
        const auto source = left.tensor_desc.GetBHWCShape();
        const auto weight = right.tensor_desc.GetBHWCShape();
        const auto *params = instruction.geometry;
        const int groups = output_shape.h / weight.h;
        if (output_shape.h % weight.h || groups < 1 || source.h != weight.b ||
            source.h % groups || output_shape.b != source.b ||
            params[0] <= 0 || params[1] <= 0 || params[2] < 0 || params[3] < 0 ||
            params[2] >= params[0] || params[3] >= params[1] ||
            std::any_of(params + 4, params + 8, [](int v) { return v < 0; })) {
          throw std::invalid_argument("ML Drift ConvTranspose has invalid grouping, strides, or padding");
        }
        const auto extent = [](int input, int kernel, int stride, int adjacent,
                               int before, int after) {
          const auto expanded = int64_t(input - 1) * stride + kernel + adjacent;
          if (expanded > INT32_MAX || int64_t(before) + after >= expanded)
            throw std::invalid_argument("ML Drift ConvTranspose output geometry exceeds backend capacity");
          return int(expanded - before - after);
        };
        if (output_shape.w != extent(source.w, weight.w, params[0], params[2], params[4], params[6]) ||
            output_shape.c != extent(source.c, weight.c, params[1], params[3], params[5], params[7])) {
          throw std::invalid_argument("ML Drift ConvTranspose declared output shape differs from inferred geometry");
        }
        ConvolutionTransposedAttributes attr;
        attr.stride = HW(params[0], params[1]);
        attr.adjacent = HW(params[2], params[3]);
        attr.padding.prepended = HW(params[4], params[5]);
        attr.padding.appended = HW(params[6], params[7]);
        const int input_channels = source.h / groups;
        attr.weights.shape = OHWI(weight.h, weight.w, weight.c, input_channels);
        const auto samples = builder.Split(builder.Transpose(left, BHWC(0, 2, 3, 1)),
            Axis::kChannels, std::vector<int>(groups, input_channels));
        const auto kernels = builder.Split(right, Axis::kBatch,
            std::vector<int>(groups, input_channels));
        std::vector<TensorHandle> outputs;
        for (int group = 0; group < groups; ++group) {
          outputs.push_back(builder.ConvolutionTransposed(
              samples[group], builder.Transpose(kernels[group], BHWC(1, 2, 3, 0)), attr));
        }
        const auto convolution = groups == 1 ? outputs[0]
            : builder.Concat(outputs, Axis::kChannels);
        values.push_back(builder.Transpose(convolution, BHWC(0, 3, 1, 2)));
      } else if (node.op == NXRT_DRIFT_REGION_CONV2D) {
        const auto &right = values[node.right];
        const auto input = left.tensor_desc.GetBHWCShape();
        const auto weight = right.tensor_desc.GetBHWCShape();
        const auto *params = instruction.geometry;
        const int groups = input.h / weight.h;
        if (input.h % weight.h || groups < 1 || weight.b % groups ||
            params[0] <= 0 || params[1] <= 0 || params[2] <= 0 || params[3] <= 0 ||
            std::any_of(params + 4, params + 8, [](int value) { return value < 0; })) {
          throw std::invalid_argument("ML Drift Conv has invalid grouping or spatial parameters");
        }
        const auto spatial = [](int in, int kernel, int stride, int dilation,
                                int pad_before, int pad_after) {
          const auto padded = int64_t(in) + pad_before + pad_after;
          const auto effective = int64_t(dilation) * (kernel - 1) + 1;
          if (padded > INT32_MAX || effective > padded)
            throw std::invalid_argument("ML Drift Conv padded input or kernel exceeds backend capacity");
          return int((padded - effective) / stride + 1);
        };
        const int height = spatial(input.w, weight.w, params[0], params[2], params[4], params[6]);
        const int width = spatial(input.c, weight.c, params[1], params[3], params[5], params[7]);
        if (output_shape != BHWC(input.b, weight.b, height, width)) {
          throw std::invalid_argument("ML Drift Conv declared output shape differs from convolution geometry");
        }
        Convolution2DAttributes attr;
        Tensor<OHWI, DataType::kFloat32> converted;
        converted.shape = OHWI(weight.b / groups, weight.w, weight.c, weight.h);
        attr.weights = std::move(converted);
        attr.groups = 1;
        attr.strides = HW(params[0], params[1]);
        attr.dilations = HW(params[2], params[3]);
        attr.padding.prepended = HW(params[4], params[5]);
        attr.padding.appended = HW(params[6], params[7]);
        const BHWC to_nhwc(0, 2, 3, 1);
        const auto samples = builder.Split(builder.Transpose(left, to_nhwc),
            Axis::kChannels, std::vector<int>(groups, weight.h));
        const auto kernels = builder.Split(builder.Transpose(right, to_nhwc),
            Axis::kBatch, std::vector<int>(groups, weight.b / groups));
        std::vector<TensorHandle> outputs;
        outputs.reserve(groups);
        for (int group = 0; group < groups; ++group) {
          const auto convolution = builder.Convolution(
              samples[group], kernels[group], nullptr, attr);
          nxrt_drift::Check("Lower ML Drift Conv", convolution.status());
          outputs.push_back(*convolution);
        }
        const auto convolution = groups == 1 ? outputs[0]
            : builder.Concat(outputs, Axis::kChannels);
        values.push_back(builder.Transpose(convolution, BHWC(0, 3, 1, 2)));
      } else if (node.op == NXRT_DRIFT_REGION_SMALL_ATTENTION) {
        values.push_back(DirectSmallAttention(
            builder, left, values[instruction.geometry[0]], values[node.right],
            values[instruction.geometry[1]], output_shape));
      } else if (node.op == NXRT_DRIFT_REGION_RMS) {
        float epsilon;
        std::memcpy(&epsilon, &instruction.geometry[0], sizeof(epsilon));
        values.push_back(builder.RMSNormalization(left, epsilon));
      } else if (node.op == NXRT_DRIFT_REGION_SLICE) {
        values.push_back(LowerSlice(builder, left, instruction.geometry,
                                    instruction.geometry + 4,
                                    instruction.output));
      } else if (node.op == NXRT_DRIFT_REGION_EXPAND) {
        if (!broadcasts(left)) {
          throw std::invalid_argument(
              "ML Drift region Expand has incompatible geometry");
        }
        values.push_back(left.tensor_desc.GetBHWCShape() == output_shape
                             ? left
                             : builder.Tile(left, output_shape));
      } else if (node.op == NXRT_DRIFT_REGION_CONCAT) {
        const int32_t axis = instruction.geometry[0];
        if (axis < 0 || axis >= 4) {
          throw std::invalid_argument(
              "ML Drift region Concat axis must be in [0, 4)");
        }
        const auto right = values[node.right];
        const auto l = left.tensor_desc.GetBHWCShape();
        const auto r = right.tensor_desc.GetBHWCShape();
        const int32_t left_dims[] = {l.b, l.h, l.w, l.c};
        const int32_t right_dims[] = {r.b, r.h, r.w, r.c};
        for (int dim = 0; dim < 4; ++dim) {
          const int64_t combined =
              dim == axis ? int64_t(left_dims[dim]) + right_dims[dim]
                          : left_dims[dim];
          if ((dim != axis && left_dims[dim] != right_dims[dim]) ||
              combined != instruction.output[dim]) {
            throw std::invalid_argument(
                "ML Drift region Concat has inconsistent dimensions");
          }
        }
        const Axis axes[] = {Axis::kBatch, Axis::kHeight, Axis::kWidth,
                             Axis::kChannels};
        values.push_back(builder.Concat(left, right, axes[axis]));
      } else if (node.op == NXRT_DRIFT_REGION_RESHAPE) {
        values.push_back(reshape(left, output_shape));
      } else if (node.op == NXRT_DRIFT_REGION_TRANSPOSE) {
        const auto *perm = instruction.geometry;
        const std::array<int32_t, 4> permutation{perm[0], perm[1], perm[2],
                                                 perm[3]};
        const std::array<int32_t, 4> axes{0, 1, 2, 3};
        if (!std::is_permutation(permutation.begin(), permutation.end(),
                                 axes.begin())) {
          throw std::invalid_argument(
              "ML Drift region Transpose requires a four-axis permutation");
        }
        values.push_back(
            builder.Transpose(left, BHWC(perm[0], perm[1], perm[2], perm[3])));
      } else if (node.op == NXRT_DRIFT_REGION_SOFTMAX) {
        values.push_back(builder.Softmax(left));
      } else if (node.op >= NXRT_DRIFT_REGION_LRN_HEIGHT &&
                 node.op <= NXRT_DRIFT_REGION_LRN_CHANNELS) {
        values.push_back(LocalResponseNormalization(
            builder, left, 1 + node.op - NXRT_DRIFT_REGION_LRN_HEIGHT,
            instruction.geometry));
      } else if (node.op == NXRT_DRIFT_REGION_LP_NORMALIZATION) {
        values.push_back(LpNormalization(builder, left, instruction.geometry));
      } else if (node.op == NXRT_DRIFT_REGION_MEAN_VARIANCE_NORMALIZATION) {
        values.push_back(MeanVarianceNormalization(builder, left, instruction.geometry));
      } else if (node.op == NXRT_DRIFT_REGION_LP_POOL) {
        values.push_back(LpPool(builder, left, output_shape, instruction.geometry));
      } else if (node.op == NXRT_DRIFT_REGION_SHRINK) {
        values.push_back(Shrink(builder, left, instruction.geometry));
      } else if (node.op == NXRT_DRIFT_REGION_HARDMAX) {
        values.push_back(Hardmax(builder, left, instruction.geometry));
      } else if (node.op == NXRT_DRIFT_REGION_LOG_SOFTMAX) {
        values.push_back(LogSoftmax(builder, left, instruction.geometry));
      } else if (node.op == NXRT_DRIFT_REGION_MEAN) {
        values.push_back(reshape(
            builder.Reduce(left, Reduce::Type::kMean, {Axis::kChannels}),
            output_shape));
      } else if (IsUnary(node.op)) {
        if (left.tensor_desc.GetBHWCShape() != output_shape) {
          throw std::invalid_argument(
              "ML Drift unary output must match its input shape");
        }
        values.push_back(LowerUnary(builder, left, node.op, graph->backend->Info()));
      } else if (node.op == NXRT_DRIFT_REGION_MATMUL) {
        const auto *matrix = instruction.geometry;
        const int32_t batch = matrix[0], right_batch = matrix[1];
        const int32_t rows = matrix[2], inner = matrix[3], columns = matrix[4];
        if (right_batch != 1 && right_batch != batch) {
          throw std::invalid_argument("ML Drift region MatMul requires equal "
                                      "batches or shared weights");
        }
        const int32_t left_dims[] = {1, batch, rows, inner};
        const int32_t right_dims[] = {1, right_batch, inner, columns};
        const int32_t matmul_output_dims[] = {1, batch, rows, columns};
        if (shape_of(matmul_output_dims).DimensionsProduct() !=
            output_shape.DimensionsProduct()) {
          throw std::invalid_argument(
              "ML Drift region MatMul result dimensions disagree with the "
              "region output");
        }
        const auto expected_left = shape_of(left_dims);
        const auto expected_right = shape_of(right_dims);
        const auto *weights = projection_weight(instruction);
        const auto &right = values[node.right];
        const auto right_shape = weights ? shape_of(dims_of(node.right))
                                         : right.tensor_desc.GetBHWCShape();
        if (right_shape.DimensionsProduct() != expected_right.DimensionsProduct()) {
          throw std::invalid_argument("ML Drift region MatMul weight geometry "
                                      "disagrees with the input");
        }
        // ONNX stores an immutable projection as [input, output]. Drift's
        // FullyConnected lowerer packs its OHWI weights for the chosen kernel.
        if (weights) {
          FullyConnectedAttributes projection;
          projection.weights.shape = OHWI(columns, 1, 1, inner);
          projection.weights.data.resize(size_t(inner) * columns);
          // Tile the transpose so both the source and destination cache lines
          // get reused while preparing a wide vocabulary projection.
          constexpr size_t tile = 32;
          const size_t input_channels = inner, output_channels = columns;
          for (size_t input_start = 0; input_start < input_channels;
               input_start += tile) {
            for (size_t output_start = 0; output_start < output_channels;
                 output_start += tile) {
              const size_t input_end =
                  std::min(input_start + tile, input_channels);
              const size_t output_end =
                  std::min(output_start + tile, output_channels);
              for (size_t output = output_start; output < output_end;
                   ++output) {
                for (size_t input = input_start; input < input_end; ++input) {
                  projection.weights.data[size_t(output) * inner + input] =
                      weights[size_t(input) * columns + output];
                }
              }
            }
          }
          const auto flat = reshape(left, BHWC(1, 1, batch * rows, inner));
          values.push_back(
              reshape(builder.FullyConnected(flat, projection), output_shape));
        } else {
          if (rows <= 4 && inner <= 128 && columns <= 128) {
            const auto result = DirectSmallMatMul(
                builder, reshape(left, expected_left),
                reshape(right, expected_right), shape_of(matmul_output_dims));
            values.push_back(reshape(result, output_shape));
          } else {
            const auto result = builder.BatchedMatMul(
                reshape(left, expected_left), reshape(right, expected_right));
            nxrt_drift::Check("Lower ML Drift region MatMul", result.status());
            values.push_back(reshape(*result, output_shape));
          }
        }
      } else if (node.op == NXRT_DRIFT_ADD) {
        const auto right = values[node.right];
        const auto left_shape = left.tensor_desc.GetBHWCShape();
        const auto right_shape = right.tensor_desc.GetBHWCShape();
        const int32_t left_dims[] = {left_shape.b, left_shape.h, left_shape.w,
                                     left_shape.c};
        const int32_t right_dims[] = {right_shape.b, right_shape.h,
                                      right_shape.w, right_shape.c};
        NxrtDriftLoweringBuilder context{&builder};
        const NxrtDriftLoweringValue left_value{&left};
        const NxrtDriftLoweringValue right_value{&right};
        const NxrtDriftLoweringValue *result = nullptr;
        const NxrtDriftLoweringApi api{LoweringTile, LoweringAdd};
        char lowering_error[1024] = {};
        if (lower_add(&api, &context, &left_value, &right_value, left_dims,
                      right_dims, instruction.output, &result, lowering_error,
                      sizeof(lowering_error)) != 0) {
          throw std::invalid_argument(
              std::string("ML Drift region Add lowering failed: ") +
              lowering_error);
        }
        if (!context.result || result != &context.result_view) {
          throw std::invalid_argument(
              "ML Drift region Add lowering returned a foreign builder value");
        }
        values.push_back(std::move(*context.result));
      } else if (binary) {
        const auto right = values[node.right];
        if (!broadcasts(left) || !broadcasts(right)) {
          throw std::invalid_argument(
              "ML Drift region inputs cannot broadcast to the output");
        }
        const auto expanded = left.tensor_desc.GetBHWCShape() == output_shape
                                  ? left
                                  : builder.Tile(left, output_shape);
        if (node.op == NXRT_DRIFT_MAXIMUM || node.op == NXRT_DRIFT_MINIMUM) {
          values.push_back(FloatBinary(builder, expanded, right,
                                  node.op == NXRT_DRIFT_MAXIMUM
                                      ? FloatBinaryAction::kMax : FloatBinaryAction::kMin));
        } else if (node.op >= NXRT_DRIFT_REGION_LEAKY_RELU &&
                   node.op <= NXRT_DRIFT_REGION_THRESHOLD_RELU) {
          const FloatBinaryAction actions[] = {FloatBinaryAction::kLeakyRelu,
              FloatBinaryAction::kElu, FloatBinaryAction::kCelu,
              FloatBinaryAction::kThresholdRelu};
          values.push_back(FloatBinary(builder, expanded, right,
              actions[node.op - NXRT_DRIFT_REGION_LEAKY_RELU]));
        } else {
          values.push_back(
              LowerBinary(builder, expanded, right, node.op));
        }
      } else {
        throw std::invalid_argument(
            "ML Drift region instruction is unsupported");
      }
      if (values.back().tensor_desc.GetBHWCShape() != output_shape) {
        throw std::invalid_argument("ML Drift region instruction output shape "
                                    "disagrees with its descriptor");
      }
    }
    if (graph->inputs.empty()) {
      throw std::invalid_argument(
          "ML Drift region needs at least one runtime input");
    }
    for (size_t i = 0; i < output_count; ++i) {
      if (outputs[i] < input_count || outputs[i] >= values.size()) {
        throw std::invalid_argument(
            "ML Drift region output must name a computed value");
      }
      auto output = values[outputs[i]];
      const auto shape = output.tensor_desc.GetBHWCShape();
      const bool aliases_input = std::any_of(
          values.begin(), values.begin() + input_count,
          [&](const TensorHandle &input) { return input.id == output.id; });
      if (aliases_input ||
          std::find(graph->outputs.begin(), graph->outputs.end(), output.id) !=
              graph->outputs.end()) {
        const auto copy = builder.AddTensor(shape, DataType::kFloat32);
        builder.Copy(output, copy);
        output = copy;
      }
      graph->outputs.push_back(output.id);
      graph->output_ports.push_back({shape});
    }
    GpuModel model;
    nxrt_drift::Check(
        "Finalize ML Drift region",
        builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    // A weight used only by a prepared projection has no remaining reads
    // from its original row-major tensor.
    std::unordered_set<ValueId> device_reads(graph->outputs.begin(),
                                             graph->outputs.end());
    for (const auto &operation : model.nodes) {
      device_reads.insert(operation.inputs.begin(), operation.inputs.end());
    }
    for (size_t i = 0; i < input_count; ++i) {
      if (constant_data[i] && live[i] && !device_reads.count(values[i].id))
        model.const_tensors.erase(values[i].id);
    }
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_broadcast(uint32_t op, const int32_t left[4],
                            const int32_t right[4], char *error,
                            size_t error_size) {
  try {
    using namespace ml_drift;
    if (!left || !right) throw std::invalid_argument("ML Drift broadcast shapes are required");
    Channels(left, 4);
    Channels(right, 4);
    int32_t output[4];
    for (size_t i = 0; i < 4; ++i) {
      if (left[i] != right[i] && left[i] != 1 && right[i] != 1) {
        throw std::invalid_argument("ML Drift inputs have incompatible broadcast dimensions");
      }
      output[i] = std::max(left[i], right[i]);
    }
    Channels(output, 4);
    const BHWC left_shape(left[0], left[1], left[2], left[3]);
    const BHWC right_shape(right[0], right[1], right[2], right[3]);
    const BHWC output_shape(output[0], output[1], output[2], output[3]);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto a = builder.AddTensor(left_shape, DataType::kFloat32);
    const auto b = builder.AddTensor(right_shape, DataType::kFloat32);
    const auto expanded = left_shape == output_shape ? a : builder.Tile(a, output_shape);
    const auto result = LowerBinary(builder, expanded, b, op);
    graph->inputs = {a.id, b.id};
    graph->outputs = {result.id};
    graph->input_ports = {{left_shape}, {right_shape}};
    graph->output_ports = {{output_shape}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift broadcast",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

// The quotient must be bounded before conversion to integer, including infinities.
static std::string QuantizedCode(const std::string &lower,
                                 const std::string &upper,
                                 const std::string &offset,
                                 const std::string &output,
                                 bool nan_code_zero = false) {
  const auto nan_quotient = nan_code_zero ? "ucl::Convert<float>(-" + offset + ")" : "0.0f";
  return std::string(R"(
      uint magnitude = ucl::Reinterpret<float, uint>(quotient) & 0x7fffffffu;
)") + "      if (magnitude > 0x7f800000u) { quotient = " + nan_quotient + "; }\n" +
      "      float bounded = clamp(quotient, ucl::Convert<float>(" +
      lower + " - " + offset + "), ucl::Convert<float>(" + upper + " - " + offset +
      "));\n" + R"(
      float integral = floor(bounded);
      float fraction = bounded - integral;
      bool odd = (ucl::Convert<int>(integral) & 1) != 0;
      if (fraction > 0.5f || (fraction == 0.5f && odd)) { integral += 1.0f; }
)" + "      " + output + " = ucl::Convert<int>(integral) + " + offset + ";\n";
}

static ml_drift::TensorHandle AffineTransform(
    ml_drift::GpuModelBuilder &builder,
    const std::vector<ml_drift::TensorHandle> &sources, int32_t axis,
    int32_t block, int32_t lower, int32_t upper, bool nan_code_zero = false) {
  using namespace ml_drift;
  const bool quantize = lower < upper;
  const bool zero = sources.size() == 3;
  const auto &code = sources[0];
  const auto &scale_tensor = sources[1];
  const auto output_type = quantize ? DataType::kInt32 : DataType::kFloat32;
  const auto result = builder.AddTensor(code.tensor_desc.GetBHWCShape(), output_type);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("code", code.tensor_desc);
  op->AddSrcTensor("scale", scale_tensor.tensor_desc);
  if (zero) op->AddSrcTensor("zero", sources[2].tensor_desc);
  op->AddDstTensor("dst", result.tensor_desc);
  op->args_.AddInt("axis", axis);
  op->args_.AddInt("block", block);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
int linear = ucl::GetGlobalId<0>();
int b = linear % args.dst.Batch();
int x = linear / args.dst.Batch();
int y = ucl::GetGlobalId<1>();
int s = ucl::GetGlobalId<2>();
if (x >= args.dst.Width() || y >= args.dst.Height() ||
    s >= args.dst.Slices()) return;
int sb = b;
int sx = x;
int sy = y;
if (args.axis == 0) { sb = sb / args.block; }
if (args.axis == 1) { sy = sy / args.block; }
if (args.axis == 2) { sx = sx / args.block; }
if (args.scale.Batch() == 1) { sb = 0; }
if (args.scale.Height() == 1) { sy = 0; }
if (args.scale.Width() == 1) { sx = 0; }
args.code::type codes = args.code.Read(x, y, s, b);
args.dst::type result = args.dst::zero_value;
for (int lane = 0; lane < 4; ++lane) {
  int channel = s * 4 + lane;
  if (channel < args.dst.Channels()) {
    int sc = channel;
    if (args.axis == 3) { sc = sc / args.block; }
    if (args.scale.Channels() == 1) { sc = 0; }
    float4 scales = args.scale.Read(sx, sy, sc / 4, sb);
    int offset = 0;
)";
  if (zero) {
    op->code_ += R"(
    args.zero::type zero = args.zero.Read(sx, sy, sc / 4, sb);
    offset = zero[sc % 4];
)";
  }
  if (quantize) {
    op->args_.AddInt("lower", lower);
    op->args_.AddInt("upper", upper);
    op->code_ += R"(
    float quotient = codes[lane] / scales[sc % 4];
)";
    op->code_ += QuantizedCode("args.lower", "args.upper", "offset", "result[lane]", nan_code_zero);
  } else {
    op->code_ += R"(
    result[lane] = ucl::Convert<float>(codes[lane] - offset) * scales[sc % 4];
)";
  }
  op->code_ += R"(
  }
}
args.dst.Write(result, x, y, s, b);
}
)";
  builder.AddGpuOperation(sources, result, std::move(op), quantize ? "onnx_quantize_linear" : "onnx_dequantize_linear");
  return result;
}

static std::array<ml_drift::TensorHandle, 3> DynamicQuantize(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &input) {
  using namespace ml_drift;
  ElementwiseDescriptor finite_range;
  for (char lane : {'x', 'y', 'z', 'w'}) {
    const std::string component(1, lane);
    const std::string value = "in_value." + component;
    finite_range.code += "out_value." + component +
        " = (ucl::Reinterpret<float, uint>(" + value +
        ") & 0x7fffffffu) > 0x7f800000u ? 0.0f : " + value + ";\n";
  }
  const auto clean = builder.Elementwise(input, std::move(finite_range), "onnx_nan_to_zero");
  const std::set<Axis> axes = {Axis::kBatch, Axis::kHeight,
                                        Axis::kWidth, Axis::kChannels};
  const auto minimum = builder.Reduce(clean, Reduce::Type::kMinimum, axes);
  const auto maximum = builder.Reduce(clean, Reduce::Type::kMaximum, axes);
  const BHWC scalar(1, 1, 1, 1);
  const auto scale = builder.AddTensor(scalar, DataType::kFloat32);
  const auto zero = builder.AddTensor(scalar, DataType::kInt32);
  auto parameters = std::make_unique<FixedGridOperation>(int3(1, 1, 1));
  parameters->AddSrcTensor("minimum", minimum.tensor_desc);
  parameters->AddSrcTensor("maximum", maximum.tensor_desc);
  parameters->AddDstTensor("scale", scale.tensor_desc);
  parameters->AddDstTensor("zero", zero.tensor_desc);
  parameters->code_ = R"(
MAIN_FUNCTION($0) {
  if (ucl::GetGlobalId<0>() != 0 || ucl::GetGlobalId<1>() != 0 ||
      ucl::GetGlobalId<2>() != 0) return;
  float4 minima = args.minimum.Read(0, 0, 0, 0);
  float4 maxima = args.maximum.Read(0, 0, 0, 0);
  float low = min(minima.x, 0.0f);
  float high = max(maxima.x, 0.0f);
  float step = (high - low) / 255.0f;
  if (step == 0.0f) { step = 1.0f; }
  float quotient = -low / step;
  int offset = 0;
)";
  parameters->code_ += QuantizedCode("0", "255", "0", "offset");
  parameters->code_ += R"(
  float4 scales = args.scale::zero_value;
  args.zero::type zeros = args.zero::zero_value;
  scales.x = step;
  zeros.x = offset;
  args.scale.Write(scales, 0, 0, 0, 0);
  args.zero.Write(zeros, 0, 0, 0, 0);
}
)";
  builder.AddGpuOperation({minimum, maximum}, std::vector<TensorHandle>{scale, zero},
                          std::move(parameters), "onnx_dynamic_quantization_parameters");
  const auto values = AffineTransform(builder, {input, scale, zero}, 0, 1, 0, 255,
                                      /*nan_code_zero=*/true);
  return {values, scale, zero};
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_layout(uint32_t op, const int32_t input[4],
                         const int32_t permutation[4], char *error,
                         size_t error_size) {
  try {
    using namespace ml_drift;
    if (!input) throw std::invalid_argument("ML Drift layout input shape is required");
    const int elements = Channels(input, 4);
    if (op == NXRT_DRIFT_TRANSPOSE &&
        (!permutation || !std::is_permutation(permutation, permutation + 4,
                                               std::array<int32_t, 4>{0, 1, 2, 3}.begin()))) {
      throw std::invalid_argument("ML Drift Transpose requires a four-axis permutation");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const BHWC shape(input[0], input[1], input[2], input[3]);
    const auto top_k_storage = ParseTopKStorage(
        op == NXRT_DRIFT_TOP_K && permutation ? permutation[3] : 0);
    const bool packed_top_k = top_k_storage.bytes < 4;
    const bool wide_top_k = top_k_storage.bytes == 8;
    if (wide_top_k && elements > (INT32_MAX - 3) / 2) {
      throw std::invalid_argument("ML Drift TopK exceeds GPU word index capacity for 64-bit values");
    }
    const int per_word = packed_top_k ? 4 / top_k_storage.bytes : 1;
    const auto port_shape = packed_top_k ? BHWC(1, 1, 1, (elements + per_word - 1) / per_word)
        : wide_top_k ? BHWC(1, 1, 1, 2 * elements) : shape;
    const auto port_type = top_k_storage.fp32 ? DataType::kFloat32 : DataType::kInt32;
    const auto port = builder.AddTensor(port_shape, port_type);
    auto value = port;
    std::optional<TensorHandle> upper;
    if (packed_top_k) {
      value = builder.Reshape(
          TopKPayloads(builder, port, elements, top_k_storage.bytes, true), shape);
    } else if (wide_top_k) {
      const auto words = builder.Reshape(port, BHWC(1, 1, elements, 2));
      const int strides[] = {1, 1, 1, 1};
      const int counts[] = {1, 1, elements, 1};
      const int lower_starts[] = {0, 0, 0, 0};
      const int upper_starts[] = {0, 0, 0, 1};
      value = builder.Reshape(LowerSlice(builder, words, lower_starts, strides, counts), shape);
      upper = builder.Reshape(LowerSlice(builder, words, upper_starts, strides, counts), shape);
    }
    auto result = value;
    std::vector<TensorHandle> extra_outputs;
    switch (op) {
      case NXRT_DRIFT_TRANSPOSE:
        result = builder.Transpose(value, BHWC(permutation[0], permutation[1],
                                               permutation[2], permutation[3]));
        break;
      case NXRT_DRIFT_SOFTMAX_LAST:
        result = builder.Softmax(value);
        break;
      case NXRT_DRIFT_DYNAMIC_QUANTIZE: {
        const auto quantized = DynamicQuantize(builder, value);
        result = quantized[0];
        extra_outputs = {quantized[1], quantized[2]};
        break;
      }
      case NXRT_DRIFT_TOP_K: {
        if (!permutation || permutation[0] < 0 || permutation[0] >= 4 ||
            permutation[1] <= 0 || permutation[1] > input[permutation[0]] ||
            (permutation[2] != 0 && permutation[2] != 1)) {
          throw std::invalid_argument("ML Drift TopK requires a valid axis, K and largest flag");
        }
        const auto selected = SelectTopK(builder, value, upper, permutation[0],
                                         permutation[1], permutation[2] != 0, top_k_storage);
        result = selected.values;
        const int count = (elements / input[permutation[0]]) * permutation[1];
        if (packed_top_k) {
          const auto words = builder.Reshape(result, BHWC(1, 1, 1, count));
          result = TopKPayloads(builder, words, count, top_k_storage.bytes, false);
        } else if (selected.upper) {
          const auto low = builder.Reshape(result, BHWC(1, 1, count, 1));
          const auto high = builder.Reshape(*selected.upper, BHWC(1, 1, count, 1));
          const auto joined = builder.Concat(low, high, Axis::kChannels);
          result = builder.Reshape(joined, BHWC(1, 1, 1, 2 * count));
        }
        extra_outputs.push_back(selected.indices);
        break;
      }
      case NXRT_DRIFT_ARG_REDUCTION:
        if (!permutation || permutation[0] < 0 || permutation[0] >= 4 ||
            (permutation[1] != 0 && permutation[1] != 1) ||
            (permutation[2] != 0 && permutation[2] != 1)) {
          throw std::invalid_argument("ML Drift ArgMax or ArgMin has invalid axis or comparison parameters");
        }
        result = SelectAxisIndex(builder, value, permutation[0],
                                 permutation[1] != 0, permutation[2] != 0);
        break;
      case NXRT_DRIFT_LRN_HEIGHT:
      case NXRT_DRIFT_LRN_WIDTH:
      case NXRT_DRIFT_LRN_CHANNELS:
        if (!permutation) {
          throw std::invalid_argument("ML Drift LRN requires window and scalar attributes");
        }
        result = LocalResponseNormalization(builder, value,
            1 + op - NXRT_DRIFT_LRN_HEIGHT, permutation);
        break;
      case NXRT_DRIFT_LP_NORMALIZATION:
        result = LpNormalization(builder, value, permutation);
        break;
      case NXRT_DRIFT_MEAN_VARIANCE_NORMALIZATION:
        result = MeanVarianceNormalization(builder, value, permutation);
        break;
      case NXRT_DRIFT_SHRINK:
        result = Shrink(builder, value, permutation);
        break;
      case NXRT_DRIFT_HARDMAX:
        result = Hardmax(builder, value, permutation);
        break;
      case NXRT_DRIFT_LOG_SOFTMAX:
        result = LogSoftmax(builder, value, permutation);
        break;
      case NXRT_DRIFT_MEAN_LAST:
        result = builder.Reduce(value, Reduce::Type::kMean, {Axis::kChannels});
        break;
      case NXRT_DRIFT_REDUCE_SUM:
      case NXRT_DRIFT_REDUCE_PRODUCT:
      case NXRT_DRIFT_REDUCE_MAX:
      case NXRT_DRIFT_REDUCE_MIN:
      case NXRT_DRIFT_REDUCE_MEAN:
      case NXRT_DRIFT_REDUCE_L1:
      case NXRT_DRIFT_REDUCE_L2:
      case NXRT_DRIFT_REDUCE_SUM_SQUARE:
      case NXRT_DRIFT_REDUCE_LOG_SUM:
      case NXRT_DRIFT_REDUCE_LOG_SUM_EXP: {
        if (!permutation || permutation[0] < 0 || permutation[0] > 15 ||
            (permutation[1] != 0 && permutation[1] != 1) ||
            (permutation[1] && permutation[0])) {
          throw std::invalid_argument("ML Drift reduction axes descriptor is invalid");
        }
        const Axis axes[] = {Axis::kBatch, Axis::kHeight, Axis::kWidth,
                             Axis::kChannels};
        std::set<Axis> reduced;
        for (int i = 0; i < 4; ++i) {
          if (permutation[0] & (1 << i))
            reduced.insert(axes[i]);
        }
        if (!permutation[1]) {
          if (op == NXRT_DRIFT_REDUCE_L1)
            result = builder.Elementwise(result, OperationType::kAbs);
          if (op == NXRT_DRIFT_REDUCE_L2 || op == NXRT_DRIFT_REDUCE_SUM_SQUARE)
            result = builder.Elementwise(result, OperationType::kSquare);
          if (!reduced.empty() && op == NXRT_DRIFT_REDUCE_LOG_SUM_EXP) {
            auto maximum = builder.Reduce(value, Reduce::Type::kMaximum, reduced);
            auto shifted = FloatBinary(builder, value, maximum, FloatBinaryAction::kShiftedExp);
            auto sum = builder.Reduce(shifted, Reduce::Type::kSum, reduced);
            auto log_sum = LowerUnary(builder, sum, NXRT_DRIFT_LOG, graph->backend->Info());
            result = builder.Elementwise(log_sum, maximum, OperationType::kAdd);
          } else if (!reduced.empty()) {
            const Reduce::Type operations[] = {
                Reduce::Type::kSum, Reduce::Type::kProduct,
                Reduce::Type::kMaximum, Reduce::Type::kMinimum,
                Reduce::Type::kMean, Reduce::Type::kSum,
                Reduce::Type::kSum, Reduce::Type::kSum, Reduce::Type::kSum};
            result = builder.Reduce(result, operations[op - NXRT_DRIFT_REDUCE_SUM], reduced);
          }
          if (!reduced.empty() &&
              (op == NXRT_DRIFT_REDUCE_MAX || op == NXRT_DRIFT_REDUCE_MIN ||
               op == NXRT_DRIFT_REDUCE_LOG_SUM_EXP)) {
            auto mask = builder.Reduce(NanMask(builder, value), Reduce::Type::kMaximum, reduced);
            result = FloatBinary(builder, result, mask, FloatBinaryAction::kApplyMask);
          }
          if (op == NXRT_DRIFT_REDUCE_LOG_SUM)
            result = LowerUnary(builder, result, NXRT_DRIFT_LOG, graph->backend->Info());
          if (op == NXRT_DRIFT_REDUCE_L2)
            result = builder.Elementwise(result, OperationType::kSqrt);
        }
        if (result.id == value.id) {
          result = builder.AddTensor(shape, DataType::kFloat32);
          builder.Copy(value, result);
        }
        break;
      }
      case NXRT_DRIFT_CUMPROD:
      case NXRT_DRIFT_CUMSUM: {
        if (!permutation || permutation[0] < 0 || permutation[0] >= 4 ||
            (permutation[1] != 0 && permutation[1] != 1) ||
            (permutation[2] != 0 && permutation[2] != 1)) {
          throw std::invalid_argument("ML Drift cumulative operation has invalid scan parameters");
        }
        const int axis = permutation[0];
        const bool exclusive = permutation[1];
        const bool reverse = permutation[2];
        if (op == NXRT_DRIFT_CUMPROD) {
          result = ProductScan(builder, value, axis, exclusive, reverse);
          break;
        }
        const Axis axes[] = {Axis::kBatch, Axis::kHeight, Axis::kWidth, Axis::kChannels};
        const int32_t dimensions[] = {shape.b, shape.h, shape.w, shape.c};
        const auto reverse_axis = [&](const TensorHandle &source) {
          int32_t starts[4] = {};
          int32_t steps[] = {1, 1, 1, 1};
          starts[axis] = dimensions[axis] - 1;
          steps[axis] = -1;
          return LowerSlice(builder, source, starts, steps, dimensions);
        };
        if (reverse && dimensions[axis] > 1)
          result = reverse_axis(result);
        if (exclusive) {
          std::array<int32_t, 4> padded{shape.b, shape.h, shape.w, shape.c};
          if (padded[axis] == std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("ML Drift CumSum padded axis exceeds backend capacity");
          }
          ++padded[axis];
          Channels(padded.data(), padded.size());
          PadAttributes padding;
          padding.prepended = BHWC(0, 0, 0, 0);
          padding.prepended.set(axes[axis], 1);
          padding.appended = BHWC(0, 0, 0, 0);
          result = builder.Padding(result, padding);
        }
        if (exclusive || dimensions[axis] > 1)
          result = builder.Cumsum(result, axes[axis]);
        if (exclusive) {
          const int32_t starts[4] = {};
          const int32_t steps[] = {1, 1, 1, 1};
          result = LowerSlice(builder, result, starts, steps, dimensions);
        }
        if (reverse && dimensions[axis] > 1)
          result = reverse_axis(result);
        if (result.id == value.id) {
          result = builder.AddTensor(shape, DataType::kFloat32);
          builder.Copy(value, result);
        }
        break;
      }
      case NXRT_DRIFT_TILE: {
        if (!permutation) {
          throw std::invalid_argument("ML Drift Tile requires an output shape");
        }
        Channels(permutation, 4);
        for (int axis = 0; axis < 4; ++axis) {
          if (permutation[axis] % input[axis] != 0) {
            throw std::invalid_argument("ML Drift Tile output dimensions must be integer multiples of the input");
          }
        }
        const BHWC tiled(permutation[0], permutation[1], permutation[2], permutation[3]);
        if (tiled == shape) {
          result = builder.AddTensor(shape, DataType::kFloat32);
          builder.Copy(value, result);
        } else {
          result = builder.Tile(value, tiled);
        }
        break;
      }
      default:
        throw std::invalid_argument("ML Drift layout operation is unsupported");
    }
    graph->inputs = {port.id};
    graph->outputs = {result.id};
    graph->input_ports = {{port_shape, port_type}};
    graph->output_ports = {{result.tensor_desc.GetBHWCShape(),
                            result.tensor_desc.GetDataType()}};
    for (const auto &extra : extra_outputs) {
      graph->outputs.push_back(extra.id);
      graph->output_ports.push_back(
          {extra.tensor_desc.GetBHWCShape(), extra.tensor_desc.GetDataType()});
    }
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift layout graph",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_matmul(int32_t batch, int32_t right_batch, int32_t rows,
                         int32_t inner, int32_t columns, char *error,
                         size_t error_size) {
  try {
    using namespace ml_drift;
    if (right_batch != 1 && right_batch != batch) {
      throw std::invalid_argument("ML Drift MatMul requires equal batches or a shared right matrix");
    }
    const int32_t left_dims[] = {batch, rows, inner};
    const int32_t right_dims[] = {right_batch, inner, columns};
    const int32_t output_dims[] = {batch, rows, columns};
    Channels(left_dims, 3);
    Channels(right_dims, 3);
    Channels(output_dims, 3);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const BHWC left_shape(1, batch, rows, inner);
    const BHWC right_shape(1, right_batch, inner, columns);
    const BHWC output_shape(1, batch, rows, columns);
    const auto left = builder.AddTensor(left_shape, DataType::kFloat32);
    const auto right = builder.AddTensor(right_shape, DataType::kFloat32);
    const auto output = builder.BatchedMatMul(left, right);
    nxrt_drift::Check("Lower ML Drift MatMul", output.status());
    graph->inputs = {left.id, right.id};
    graph->outputs = {output->id};
    graph->input_ports = {{left_shape}, {right_shape}};
    graph->output_ports = {{output_shape}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift MatMul",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_gather_rows(int32_t rows, int32_t columns, int32_t count,
                              const float *immutable_data, char *error,
                              size_t error_size) {
  try {
    using namespace ml_drift;
    const int32_t data_dims[] = {rows, columns};
    const int32_t output_dims[] = {count, columns};
    Channels(data_dims, 2);
    Channels(output_dims, 2);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const BHWC data_shape(1, 1, rows, columns);
    const BHWC index_shape(1, 1, 1, count);
    const auto data =
        immutable_data
            ? nxrt_drift::AddBufferConstant(builder, graph->backend->Info(),
                                             data_shape, immutable_data)
            : builder.AddTensor(data_shape, DataType::kFloat32);
    const auto indices = builder.AddTensor(index_shape, DataType::kInt32);
    const auto output = builder.Gather(data, indices, Axis::kWidth);
    if (!immutable_data) {
      graph->inputs.push_back(data.id);
      graph->input_ports.push_back({data_shape});
    }
    graph->inputs.push_back(indices.id);
    graph->input_ports.push_back({index_shape, DataType::kInt32});
    graph->outputs = {output.id};
    graph->output_ports = {{BHWC(1, 1, count, columns)}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Gather",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_gather_elements(int32_t axis, int32_t words, const int32_t *data,
                                  const int32_t *indices, char *error,
                                  size_t error_size) {
  try {
    using namespace ml_drift;
    if (!data || !indices || axis < 0 || axis >= 4 || (words != 1 && words != 2 && words != 4)) {
      throw std::invalid_argument("ML Drift GatherElements requires two BHWC shapes and a valid axis");
    }
    if (int64_t(Channels(data, 4)) * words > INT32_MAX - 3 ||
        int64_t(Channels(indices, 4)) * words > INT32_MAX - 3) {
      throw std::invalid_argument("ML Drift GatherElements exceeds backend word capacity");
    }
    for (int dimension = 0; dimension < 4; ++dimension) {
      if (dimension != axis && indices[dimension] > data[dimension])
        throw std::invalid_argument("ML Drift GatherElements indices exceed an unselected input dimension");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const BHWC data_shape(data[0], data[1], data[2], data[3] * words);
    const BHWC index_shape(indices[0], indices[1], indices[2], indices[3]);
    const BHWC output_shape(indices[0], indices[1], indices[2], indices[3] * words);
    const auto source = builder.AddTensor(data_shape, DataType::kInt32);
    const auto index = builder.AddTensor(index_shape, DataType::kInt32);
    const auto result = builder.AddTensor(output_shape, DataType::kInt32);
    auto operation = std::make_unique<GPUOperation>();
    operation->AddSrcTensor("data", source.tensor_desc);
    operation->AddSrcTensor("indices", index.tensor_desc);
    operation->AddDstTensor("output", result.tensor_desc);
    operation->args_.AddInt("axis", axis);
    operation->args_.AddInt("words", words);
    operation->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    operation->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int batch = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  int4 selected = args.indices.Read(x, y, slice / args.words, batch);
  int4 result_values = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int channel = slice * 4 + lane;
    if (channel < args.output.Channels()) {
      int selected_index = selected[(channel / args.words) % 4];
      int source_batch = args.axis == 0 ? selected_index : batch;
      int source_y = args.axis == 1 ? selected_index : y;
      int source_x = args.axis == 2 ? selected_index : x;
      int source_channel = args.axis == 3 ? selected_index * args.words + channel % args.words : channel;
      int4 packed_lanes = args.data.Read(source_x, source_y, source_channel / 4, source_batch);
      result_values[lane] = packed_lanes[source_channel % 4];
    }
  }
  args.output.Write(result_values, x, y, slice, batch);
}
)";
    builder.AddGpuOperation({source, index}, result, std::move(operation),
                            "onnx_gather_elements");
    graph->inputs = {source.id, index.id};
    graph->outputs = {result.id};
    graph->input_ports = {{data_shape, DataType::kInt32}, {index_shape, DataType::kInt32}};
    graph->output_ports = {{output_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift GatherElements",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

static std::string BitShiftCode(bool right, int width, bool is_signed) {
  std::string code;
  if (width < 64) {
    for (const char lane : {'x', 'y', 'z', 'w'}) {
      code += std::string("  { uint value = ucl::Reinterpret<int, uint>(a.") + lane +
          "); uint amount = ucl::Reinterpret<int, uint>(c." + lane + ");\n";
      code += "    uint shifted = 0u;\n";
      if (right && is_signed) {
        code += R"(
    uint fill = 0u;
    if ((value & (1u << (args.bit_width - 1u))) != 0u) {
      fill = 0xffffffffu;
    }
    shifted = fill;
)";
      }
      code += "    if (amount < args.bit_width) {\n";
      code += right ? "      shifted = value >> amount;\n"
                    : "      shifted = value << amount;\n";
      if (right && is_signed) {
        code += R"(
      if (amount != 0u) {
        shifted |= fill << (args.bit_width - amount);
      }
)";
      }
      code += std::string("    }\n    result.") + lane +
          " = ucl::Reinterpret<uint, int>(shifted); }\n";
    }
    return code;
  }

  // A vector of four words contains two adjacent low/high pairs.
  for (const int lane : {0, 2}) {
    const char lo = "xyzw"[lane];
    const char hi = "xyzw"[lane + 1];
    code += std::string("  { uint low = ucl::Reinterpret<int, uint>(a.") + lo +
        "); uint high = ucl::Reinterpret<int, uint>(a." + hi +
        "); uint amount = ucl::Reinterpret<int, uint>(c." + lo +
        "); uint amount_hi = ucl::Reinterpret<int, uint>(c." + hi + ");\n";
    code += "    uint fill = 0u;\n";
    if (right && is_signed) {
      code += R"(
    if ((high & 0x80000000u) != 0u) {
      fill = 0xffffffffu;
    }
)";
    }
    code += R"(
    uint out_low = fill;
    uint out_high = fill;
    if (amount_hi == 0u && amount < 64u) {
      if (amount == 0u) {
        out_low = low;
        out_high = high;
      } else if (amount < 32u) {
)";
    code += right ? R"(
        out_low = (low >> amount) | (high << (32u - amount));
        out_high = (high >> amount) | (fill << (32u - amount));
)" : R"(
        out_low = low << amount;
        out_high = (high << amount) | (low >> (32u - amount));
)";
    code += "      } else if (amount == 32u) {\n";
    code += right ? "        out_low = high;\n" : "        out_high = low;\n";
    code += "      } else {\n";
    code += right ? R"(
        out_low = (high >> (amount - 32u)) | (fill << (64u - amount));
)" : R"(
        out_high = low << (amount - 32u);
)";
    code += std::string("      }\n    }\n    result.") + lo +
        " = ucl::Reinterpret<uint, int>(out_low);\n    result." + hi +
        " = ucl::Reinterpret<uint, int>(out_high); }\n";
  }
  return code;
}

static std::string IntegerModCode(bool floor, int width, bool is_signed) {
  std::string code;
  if (width < 64) {
    for (const char lane : {'x', 'y', 'z', 'w'}) {
      code += std::string("  { uint value = ucl::Reinterpret<int, uint>(a.") + lane +
          "); uint divisor = ucl::Reinterpret<int, uint>(c." + lane + ");\n";
      if (is_signed) {
        code += R"(
    uint sign_bit = 1u << (args.bit_width - 1u);
    uint mask = 0xffffffffu >> (32u - args.bit_width);
    bool value_negative = (value & sign_bit) != 0u;
    bool divisor_negative = (divisor & sign_bit) != 0u;
    if (value_negative) { value = (0u - value) & mask; }
    if (divisor_negative) { divisor = (0u - divisor) & mask; }
)";
      }
      code += R"(
    uint remainder = 0u;
    if (divisor != 0u) { remainder = value % divisor; }
)";
      if (is_signed) {
        if (floor) {
          code += R"(
    if (remainder != 0u && value_negative != divisor_negative) {
      remainder = divisor - remainder;
    }
)";
        }
        code += floor ? "    if (divisor_negative) { remainder = 0u - remainder; }\n"
                      : "    if (value_negative) { remainder = 0u - remainder; }\n";
      }
      code += std::string("    result.") + lane + " = ucl::Reinterpret<uint, int>(remainder); }\n";
    }
    return code;
  }
  for (const int lane : {0, 2}) {
    const char lo = "xyzw"[lane];
    const char hi = "xyzw"[lane + 1];
    code += std::string("  { uint low = ucl::Reinterpret<int, uint>(a.") + lo +
        "); uint high = ucl::Reinterpret<int, uint>(a." + hi +
        "); uint divisor_low = ucl::Reinterpret<int, uint>(c." + lo +
        "); uint divisor_high = ucl::Reinterpret<int, uint>(c." + hi + ");\n";
    if (is_signed) {
      code += R"(
    bool value_negative = (high & 0x80000000u) != 0u;
    bool divisor_negative = (divisor_high & 0x80000000u) != 0u;
    if (value_negative) {
      high = 0u - high;
      if (low != 0u) { high -= 1u; }
      low = 0u - low;
    }
    if (divisor_negative) {
      divisor_high = 0u - divisor_high;
      if (divisor_low != 0u) { divisor_high -= 1u; }
      divisor_low = 0u - divisor_low;
    }
)";
    }
    code += R"(
    uint rem_low = 0u;
    uint rem_high = 0u;
    if (divisor_low != 0u || divisor_high != 0u) {
      if (high == 0u && divisor_high == 0u) {
        rem_low = low % divisor_low;
      } else {
        // Restore the remainder after appending each dividend bit.
        for (int bit = 0; bit < 64; ++bit) {
          rem_high = (rem_high << 1u) | (rem_low >> 31u);
          rem_low = (rem_low << 1u) | (high >> 31u);
          high = (high << 1u) | (low >> 31u);
          low <<= 1u;
          if (rem_high > divisor_high ||
              (rem_high == divisor_high && rem_low >= divisor_low)) {
            rem_high -= divisor_high;
            if (rem_low < divisor_low) { rem_high -= 1u; }
            rem_low -= divisor_low;
          }
        }
      }
    }
)";
    if (is_signed) {
      if (floor) {
        code += R"(
    if ((rem_low != 0u || rem_high != 0u) && value_negative != divisor_negative) {
      rem_high = divisor_high - rem_high;
      if (divisor_low < rem_low) { rem_high -= 1u; }
      rem_low = divisor_low - rem_low;
    }
)";
      }
      code += floor ? "    if (divisor_negative) {\n" : "    if (value_negative) {\n";
      code += R"(
      rem_high = 0u - rem_high;
      if (rem_low != 0u) { rem_high -= 1u; }
      rem_low = 0u - rem_low;
    }
)";
    }
    code += std::string("    result.") + lo +
        " = ucl::Reinterpret<uint, int>(rem_low);\n    result." + hi +
        " = ucl::Reinterpret<uint, int>(rem_high); }\n";
  }
  return code;
}

static std::string FloatModCode(bool floor) {
  std::string code;
  for (const char lane : {'x', 'y', 'z', 'w'}) {
    code += std::string("  { uint lhs = ucl::Reinterpret<int, uint>(a.") + lane +
        "); uint rhs = ucl::Reinterpret<int, uint>(c." + lane + ");\n";
    code += R"(
    uint x = lhs & 0x7fffffffu;
    uint y = rhs & 0x7fffffffu;
    uint sign_x = lhs & 0x80000000u;
    uint sign_y = rhs & 0x80000000u;
    uint bits = x;
    if (x >= 0x7f800000u || y > 0x7f800000u || y == 0u) {
      bits = 0x7fc00000u;
    } else if (x >= y) {
      // Reduce binary significands without forming a rounded FP32 quotient.
      int exponent_x = ucl::Convert<int>(x >> 23u);
      int exponent_y = ucl::Convert<int>(y >> 23u);
      uint numerator = x & 0x007fffffu;
      uint denominator = y & 0x007fffffu;
      if (exponent_x == 0) {
        exponent_x = 1;
        while (numerator < 0x00800000u) {
          numerator <<= 1u;
          exponent_x -= 1;
        }
      } else {
        numerator |= 0x00800000u;
      }
      if (exponent_y == 0) {
        exponent_y = 1;
        while (denominator < 0x00800000u) {
          denominator <<= 1u;
          exponent_y -= 1;
        }
      } else {
        denominator |= 0x00800000u;
      }
      for (int step = exponent_x; step > exponent_y && numerator != 0u; --step) {
        if (numerator >= denominator) { numerator -= denominator; }
        numerator <<= 1u;
      }
      if (numerator >= denominator) { numerator -= denominator; }
      bits = 0u;
      if (numerator != 0u) {
        while (numerator < 0x00800000u && exponent_y > 1) {
          numerator <<= 1u;
          exponent_y -= 1;
        }
        if (exponent_y < 1) {
          bits = numerator >> ucl::Convert<uint>(1 - exponent_y);
        } else if (numerator < 0x00800000u) {
          bits = numerator;
        } else {
          bits = (ucl::Convert<uint>(exponent_y) << 23u) | (numerator & 0x007fffffu);
        }
      }
    }
)";
    if (floor) {
      code += R"(
    if (bits == 0u) {
      sign_x = sign_y;
    } else if (bits < 0x7f800000u && sign_x != sign_y) {
      // Subtract magnitudes before applying the divisor's sign.
      // Subnormal and first-binade encodings share the same quantum.
      if (y <= 0x00ffffffu) {
        bits = y - bits;
      } else if (y < 0x7f800000u) {
        // Keep three low bits for round-to-nearest-even, including a sticky
        // bit for digits lost when aligning the remainder to the divisor.
        uint exponent = y >> 23u;
        uint rem_exponent = bits >> 23u;
        uint rem = bits & 0x007fffffu;
        if (rem_exponent == 0u) {
          rem_exponent = 1u;
        } else {
          rem |= 0x00800000u;
        }
        rem <<= 3u;
        uint distance = exponent - rem_exponent;
        if (distance >= 27u) {
          rem = 1u;
        } else if (distance != 0u) {
          uint lost = rem & ((1u << distance) - 1u);
          rem >>= distance;
          if (lost != 0u) { rem |= 1u; }
        }
        uint diff = (((y & 0x007fffffu) | 0x00800000u) << 3u) - rem;
        while (diff < 0x04000000u && exponent > 1u) {
          diff <<= 1u;
          exponent -= 1u;
        }
        uint significand = diff >> 3u;
        uint rounding = diff & 7u;
        if (rounding > 4u || (rounding == 4u && (significand & 1u) != 0u)) {
          significand += 1u;
        }
        if (significand >= 0x01000000u) {
          significand >>= 1u;
          exponent += 1u;
        }
        if (significand < 0x00800000u) {
          bits = significand;
        } else {
          bits = (exponent << 23u) | (significand & 0x007fffffu);
        }
      } else {
        bits = y;
      }
      sign_x = sign_y;
    }
)";
    }
    code += std::string("    result.") + lane +
        " = ucl::Reinterpret<uint, int>(bits | sign_x); }\n";
  }
  return code;
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_select(uint32_t select, const int32_t *shapes,
                         const int32_t *output, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    const bool paired = (select & 256u) != 0;
    const bool is_signed = (select & 512u) != 0;
    const int shift_width = 8 << ((select >> 10u) & 3u);
    const uint32_t metadata = select >> 8u;
    select &= 255u;
    const bool bitwise = select >= 15;
    const bool shift = select == 19 || select == 20;
    const bool remainder = select == 21 || select == 22;
    const bool float_remainder = select == 23 || select == 24;
    const bool typed_integer = shift || remainder;
    if (select > 24 || metadata > 15 || (float_remainder && paired) || (paired && !bitwise) ||
        (!typed_integer && (metadata & ~1u) != 0u) ||
        (typed_integer && paired != (shift_width == 64)) || !shapes || !output) {
      throw std::invalid_argument("ML Drift comparison or selection requires input and output shapes");
    }
    const bool where = select == 1;
    const bool logical = (select >= 6 && select <= 9) || bitwise;
    const size_t count = where ? 3 : ((select >= 9 && select <= 14) || select == 18 ? 1 : 2);
    Channels(output, 4);
    const BHWC output_shape(output[0], output[1], output[2], output[3]);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    std::vector<TensorHandle> expanded;
    for (size_t index = 0; index < count; ++index) {
      const auto *dims = shapes + 4 * index;
      Channels(dims, 4);
      for (int axis = 0; axis < 4; ++axis) {
        const int unit = paired && axis == 3 ? 2 : 1;
        if (dims[axis] % unit != 0 || output[axis] % unit != 0 ||
            (dims[axis] != unit && dims[axis] != output[axis])) {
          throw std::invalid_argument("ML Drift comparison or selection cannot broadcast an input");
        }
      }
      const BHWC shape(dims[0], dims[1], dims[2], dims[3]);
      const auto dtype = logical || (where && index == 0) ? DataType::kInt32 : DataType::kFloat32;
      const auto value = builder.AddTensor(shape, dtype);
      graph->inputs.push_back(value.id);
      graph->input_ports.push_back({shape, dtype});
      expanded.push_back(shape == output_shape ? value : builder.Tile(value, output_shape));
    }
    const auto result_dtype = where ? DataType::kFloat32 : DataType::kInt32;
    const auto result = builder.AddTensor(output_shape, result_dtype);
    auto op = std::make_unique<GPUOperation>();
    op->AddSrcTensor("left", expanded[0].tensor_desc);
    if (count >= 2) {
      op->AddSrcTensor("right", expanded[1].tensor_desc);
    }
    if (where) {
      op->AddSrcTensor("other", expanded[2].tensor_desc);
    }
    op->AddDstTensor("output", result.tensor_desc);
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) {
    return;
  }
  args.left::type a = args.left.Read(x, y, s, b);
  args.output::type result;
)";
    if (count >= 2) {
      op->code_ += "  args.right::type c = args.right.Read(x, y, s, b);\n";
    }
    if (where) {
      op->code_ += R"(
  args.other::type d = args.other.Read(x, y, s, b);
  result.x = a.x != 0 ? c.x : d.x;
  result.y = a.y != 0 ? c.y : d.y;
  result.z = a.z != 0 ? c.z : d.z;
  result.w = a.w != 0 ? c.w : d.w;
)";
    } else if (shift) {
      if (!paired) op->args_.AddUint("bit_width", shift_width);
      op->code_ += BitShiftCode(select == 20, shift_width, is_signed);
    } else if (remainder) {
      if (!paired && is_signed) op->args_.AddUint("bit_width", shift_width);
      op->code_ += IntegerModCode(select == 21, shift_width, is_signed);
    } else if (float_remainder) {
      op->code_ += FloatModCode(select == 23);
    } else if (bitwise) {
      const char *expressions[] = {"a & c", "a | c", "a ^ c", "~a"};
      op->code_ += std::string("  result = ") + expressions[select - 15] + ";\n";
    } else {
      const char *tests[] = {"a.$ == c.$", "", "a.$ < c.$", "a.$ <= c.$",
                             "a.$ > c.$", "a.$ >= c.$", "(a.$ & c.$) != 0",
                             "(a.$ | c.$) != 0", "(a.$ ^ c.$) != 0",
                             "a.$ == 0",
                             "(ucl::Reinterpret<float, uint>(a.$) & 0x7fffffffu) > 0x7f800000u",
                             "(ucl::Reinterpret<float, uint>(a.$) & 0x7fffffffu) == 0x7f800000u",
                             "ucl::Reinterpret<float, uint>(a.$) == 0x7f800000u",
                             "ucl::Reinterpret<float, uint>(a.$) == 0xff800000u",
                             "false"};
      for (char lane : {'x', 'y', 'z', 'w'}) {
        std::string test = tests[select];
        std::replace(test.begin(), test.end(), '$', lane);
        op->code_ += std::string("  result.") + lane + " = " + test + " ? 1 : 0;\n";
      }
    }
    op->code_ += R"(
  args.output.Write(result, x, y, s, b);
}
)";
    builder.AddGpuOperation(expanded, result, std::move(op),
                            where ? "onnx_where" : "onnx_predicate");
    graph->outputs = {result.id};
    graph->output_ports = {{output_shape, result_dtype}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift comparison or selection",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_affine_quantization(const int32_t input[4], const int32_t scale[4],
                             int32_t axis, int32_t block, int32_t zero,
                                      int32_t lower, int32_t upper,
                             char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!input || !scale || axis < 0 || axis >= 4 || block <= 0 ||
        (zero != 0 && zero != 1) || lower < -32768 || upper > 65535 ||
        (lower >= upper && (lower != 0 || upper != 0))) {
      throw std::invalid_argument("ML Drift affine quantization requires valid input and scale descriptors");
    }
    Channels(input, 4);
    Channels(scale, 4);
    for (int d = 0; d < 4; ++d) {
      const int32_t extent = d == axis ? 1 + (input[d] - 1) / block : input[d];
      if (scale[d] != 1 && scale[d] != extent) {
        throw std::invalid_argument("ML Drift affine quantization scale dimensions cannot map to the data");
      }
    }
    const BHWC shape(input[0], input[1], input[2], input[3]);
    const BHWC scale_shape(scale[0], scale[1], scale[2], scale[3]);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const bool quantize = lower < upper;
    const auto input_type = quantize ? DataType::kFloat32 : DataType::kInt32;
    const auto output_type = quantize ? DataType::kInt32 : DataType::kFloat32;
    const auto code = builder.AddTensor(shape, input_type);
    const auto scale_tensor = builder.AddTensor(scale_shape, DataType::kFloat32);
    graph->input_ports = {{shape, input_type}, {scale_shape, DataType::kFloat32}};
    std::vector<TensorHandle> sources{code, scale_tensor};
    if (zero) {
      sources.push_back(builder.AddTensor(scale_shape, DataType::kInt32));
      graph->input_ports.push_back({scale_shape, DataType::kInt32});
    }
    const auto result = AffineTransform(builder, sources, axis, block, lower, upper);
    for (const auto &source : sources) graph->inputs.push_back(source.id);
    graph->outputs = {result.id};
    graph->output_ports = {{shape, output_type}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift affine quantization",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_matmul_integer(const int32_t dimensions[8],
                                 const int32_t *batch_map, int32_t lower, int32_t upper,
                                 char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!dimensions || !batch_map ||
        !((lower == 0 && upper == 0) ||
          (lower == -128 && upper == 127) || (lower == 0 && upper == 255))) {
      throw std::invalid_argument("ML Drift MatMulInteger requires geometry and batch indices");
    }
    const int32_t left_batch = dimensions[0], right_batch = dimensions[1];
    const int32_t output_batch = dimensions[2], rows = dimensions[3];
    const int32_t inner = dimensions[4], columns = dimensions[5];
    // Zero-point descriptors encode scalar (0), a shared row or column vector
    // (1), or a distinct vector for each batch (2).
    const int32_t az_mode = dimensions[6], bz_mode = dimensions[7];
    const int32_t a[] = {1, left_batch, rows, inner};
    const int32_t b[] = {1, right_batch, inner, columns};
    const int32_t y[] = {1, output_batch, rows, columns};
    const int32_t map_dims[] = {1, 1, output_batch, 2};
    Channels(a, 4);
    Channels(b, 4);
    Channels(y, 4);
    Channels(map_dims, 4);
    if (az_mode < 0 || az_mode > 2 || bz_mode < 0 || bz_mode > 2) {
      throw std::invalid_argument("ML Drift MatMulInteger has invalid zero point geometry");
    }
    for (int batch = 0; batch < output_batch; ++batch) {
      if (batch_map[2 * batch] < 0 || batch_map[2 * batch] >= left_batch ||
          batch_map[2 * batch + 1] < 0 || batch_map[2 * batch + 1] >= right_batch) {
        throw std::invalid_argument("ML Drift MatMulInteger batch map exceeds its operand");
      }
    }

    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const BHWC left_shape(1, left_batch, rows, inner);
    const BHWC right_shape(1, right_batch, inner, columns);
    const BHWC az_shape(1, az_mode == 2 ? left_batch : 1, 1, az_mode == 0 ? 1 : rows);
    const BHWC bz_shape(1, bz_mode == 2 ? right_batch : 1, 1, bz_mode == 0 ? 1 : columns);
    const BHWC output_shape(1, output_batch, rows, columns);
    const auto left = builder.AddTensor(left_shape, DataType::kInt32);
    const auto right = builder.AddTensor(right_shape, DataType::kInt32);
    const auto az = builder.AddTensor(az_shape, DataType::kInt32);
    const auto bz = builder.AddTensor(bz_shape, DataType::kInt32);
    const auto output = builder.AddTensor(output_shape, DataType::kInt32);
    const BHWC map_shape(1, 1, output_batch, 2);
    const auto map = builder.AddTensor(map_shape, DataType::kInt32);
    std::vector<TensorHandle> sources{left, right, az, bz, map};
    graph->input_ports = {{left_shape, DataType::kInt32}, {right_shape, DataType::kInt32},
                          {az_shape, DataType::kInt32}, {bz_shape, DataType::kInt32},
                          {map_shape, DataType::kInt32}};
    auto op = std::make_unique<GPUOperation>();
    op->AddSrcTensor("left", left.tensor_desc);
    op->AddSrcTensor("right", right.tensor_desc);
    op->AddSrcTensor("az", az.tensor_desc);
    op->AddSrcTensor("bz", bz.tensor_desc);
    op->AddSrcTensor("map", map.tensor_desc);
    if (lower < upper) {
      const BHWC scalar(1, 1, 1, 1);
      const auto a_scale = builder.AddTensor(az_shape, DataType::kFloat32);
      const auto b_scale = builder.AddTensor(bz_shape, DataType::kFloat32);
      const auto ys = builder.AddTensor(scalar, DataType::kFloat32);
      const auto yz = builder.AddTensor(scalar, DataType::kInt32);
      for (const auto &tensor : {a_scale, b_scale, ys, yz}) sources.push_back(tensor);
      graph->input_ports.insert(graph->input_ports.end(), {
          {az_shape, DataType::kFloat32}, {bz_shape, DataType::kFloat32},
          {scalar, DataType::kFloat32}, {scalar, DataType::kInt32}});
      op->AddSrcTensor("a_scale", a_scale.tensor_desc);
      op->AddSrcTensor("b_scale", b_scale.tensor_desc);
      op->AddSrcTensor("ys", ys.tensor_desc);
      op->AddSrcTensor("yz", yz.tensor_desc);
      op->args_.AddInt("lower", lower);
      op->args_.AddInt("upper", upper);
    }
    op->AddDstTensor("dst", output.tensor_desc);
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int batch = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (row >= args.dst.Width() || batch >= args.dst.Height() ||
      s >= args.dst.Slices()) return;
  args.map::type ids = args.map.Read(batch, 0, 0, 0);
  int az_row = row;
  int az_batch = ids.x;
  int bz_batch = ids.y;
  if (args.az.Channels() == 1) { az_row = 0; }
  if (args.az.Height() == 1) { az_batch = 0; }
  if (args.bz.Height() == 1) { bz_batch = 0; }
  args.az::type az = args.az.Read(0, az_batch, az_row / 4, 0);
  int a_zero = az[az_row % 4];
  int bz_slice = s;
  if (args.bz.Channels() == 1) { bz_slice = 0; }
  args.bz::type bz = args.bz.Read(0, bz_batch, bz_slice, 0);
  if (args.bz.Channels() == 1) {
    bz.y = bz.x;
    bz.z = bz.x;
    bz.w = bz.x;
  }
  uint4 acc = ucl::Init<uint4>(0u);
  for (int k = 0; k < args.left.Channels(); ++k) {
    args.left::type a = args.left.Read(row, ids.x, k / 4, 0);
    args.right::type b = args.right.Read(k, ids.y, s, 0);
    int lhs = a[k % 4] - a_zero;
    for (int lane = 0; lane < 4; ++lane) {
      int product = lhs * (b[lane] - bz[lane]);
      acc[lane] += ucl::Reinterpret<int, uint>(product);
    }
  }
  args.dst::type result;
)";
    if (lower < upper) {
      op->code_ += R"(
  float4 a_scales = args.a_scale.Read(0, az_batch, az_row / 4, 0);
  float4 b_scales = args.b_scale.Read(0, bz_batch, bz_slice, 0);
  float4 y_scales = args.ys.Read(0, 0, 0, 0);
  args.yz::type output_zeros = args.yz.Read(0, 0, 0, 0);
  int offset = output_zeros.x;
  for (int lane = 0; lane < 4; ++lane) {
    int b_lane = lane;
    if (args.b_scale.Channels() == 1) { b_lane = 0; }
    float ratio = (a_scales[az_row % 4] * b_scales[b_lane]) / y_scales.x;
    float quotient = ucl::Convert<float>(ucl::Reinterpret<uint, int>(acc[lane])) * ratio;
)";
      op->code_ += QuantizedCode("args.lower", "args.upper", "offset", "result[lane]");
    } else {
      op->code_ += R"(
  for (int lane = 0; lane < 4; ++lane) {
    result[lane] = ucl::Reinterpret<uint, int>(acc[lane]);
)";
    }
    op->code_ += R"(
  }
  args.dst.Write(result, row, batch, s, 0);
}
)";
    builder.AddGpuOperation(sources, output, std::move(op),
                            lower < upper ? "onnx_qlinear_matmul" : "onnx_matmul_integer");
    for (const auto &source : sources) graph->inputs.push_back(source.id);
    graph->outputs = {output.id};
    graph->output_ports = {{output_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift quantized MatMul",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_quantized_conv(const int32_t dimensions[9], const int32_t *axes,
                                 size_t bias, int32_t lower, int32_t upper,
                                 char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    const bool linear = lower < upper;
    if (!dimensions || !axes || bias > 1 || (!linear && bias) ||
        !((lower == 0 && upper == 0) || (lower == -128 && upper == 127) ||
          (lower == 0 && upper == 255))) {
      throw std::invalid_argument("ML Drift quantized convolution requires valid geometry and output bounds");
    }
    const int x_rows = dimensions[0], w_rows = dimensions[1], y_rows = dimensions[2];
    const int channels = dimensions[3], filters = dimensions[4], group_channels = dimensions[5];
    const int group_filters = dimensions[6], parameter_count = dimensions[7], rank = dimensions[8];
    if (x_rows <= 0 || w_rows <= 0 || y_rows <= 0 || channels <= 0 || filters <= 0 ||
        group_channels <= 0 || group_filters <= 0 || rank <= 0 ||
        (parameter_count != 1 && parameter_count != filters) ||
        channels % group_channels || filters % group_filters ||
        channels / group_channels != filters / group_filters ||
        x_rows % channels || y_rows % filters ||
        x_rows / channels != y_rows / filters ||
        int64_t(filters) * group_channels != w_rows) {
      throw std::invalid_argument("ML Drift quantized convolution has inconsistent channel geometry");
    }
    // One BHWC row per ONNX batch/channel or filter/input-channel pair. Its width
    // holds the row-major spatial dimensions, preserving NCHW byte order.
    int spatial[3] = {1, 1, 1};
    for (size_t axis = 0; axis < static_cast<size_t>(rank); ++axis) {
      const int32_t *a = axes + axis * 6;
      if (a[0] <= 0 || a[1] <= 0 || a[2] <= 0 || a[3] <= 0 || a[4] <= 0 || a[5] < 0 ||
          int64_t(a[2] - 1) * a[3] + int64_t(a[1] - 1) * a[4] > INT32_MAX) {
        throw std::invalid_argument("ML Drift quantized convolution has invalid spatial axis");
      }
      for (size_t i = 0; i < 3; ++i) {
        if (spatial[i] > INT32_MAX / a[i]) {
          throw std::invalid_argument("ML Drift quantized convolution exceeds spatial indexing capacity");
        }
        spatial[i] *= a[i];
      }
    }
    const int32_t input_dims[] = {1, x_rows, spatial[0], 1};
    const int32_t weight_dims[] = {1, w_rows, spatial[1], 1};
    const int32_t output_dims[] = {1, y_rows, spatial[2], 1};
    Channels(input_dims, 4);
    Channels(weight_dims, 4);
    Channels(output_dims, 4);

    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    auto op = std::make_unique<GPUOperation>();
    std::vector<TensorHandle> sources;
    const auto add_source = [&](const char *name, const BHWC &shape, DataType type) {
      const auto tensor = builder.AddTensor(shape, type);
      sources.push_back(tensor);
      graph->input_ports.push_back({shape, type});
      op->AddSrcTensor(name, tensor.tensor_desc);
    };
    const BHWC scalar(1, 1, 1, 1);
    const BHWC weight_params(1, 1, parameter_count, 1);
    const BHWC output_shape(1, y_rows, spatial[2], 1);
    const auto output = builder.AddTensor(output_shape, DataType::kInt32);
    add_source("input", BHWC(1, x_rows, spatial[0], 1), DataType::kInt32);
    add_source("weights", BHWC(1, w_rows, spatial[1], 1), DataType::kInt32);
    add_source("xz", scalar, DataType::kInt32);
    add_source("wz", weight_params, DataType::kInt32);
    if (linear) {
      add_source("xs", scalar, DataType::kFloat32);
      add_source("ws", weight_params, DataType::kFloat32);
      add_source("ys", scalar, DataType::kFloat32);
      add_source("yz", scalar, DataType::kInt32);
      if (bias) add_source("bias", BHWC(1, 1, filters, 1), DataType::kInt32);
      op->args_.AddInt("lower", lower);
      op->args_.AddInt("upper", upper);
    }
    op->AddDstTensor("dst", output.tensor_desc);
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    auto &code = op->code_;
    code = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  if (x >= args.dst.Width() || row >= args.dst.Height()) return;
)";
    code += "  int out_channel = row % " + std::to_string(filters) + ";\n";
    code += "  int input_row = (row / " + std::to_string(filters) + ") * " +
            std::to_string(channels) + " + (out_channel / " + std::to_string(group_filters) +
            ") * " + std::to_string(group_channels) + ";\n";
    code += parameter_count == 1 ? "  int param = 0;\n" : "  int param = out_channel;\n";
    code += R"(
  int x_zero = args.xz.Read(0, 0, 0, 0).x;
  int w_zero = args.wz.Read(param, 0, 0, 0).x;
  uint acc = 0u;
  int remaining_output = x;
)";
    for (size_t axis = rank; axis-- > 0;) {
      const int32_t *a = axes + axis * 6;
      const auto suffix = std::to_string(axis);
      code += "  int out" + suffix + " = remaining_output % " + std::to_string(a[2]) + ";\n";
      code += "  remaining_output /= " + std::to_string(a[2]) + ";\n";
    }
    code += "  for (int window = 0; window < " + std::to_string(spatial[1]) + "; ++window) {\n";
    code += "    int remaining_window = window;\n";
    for (size_t axis = rank; axis-- > 0;) {
      const int32_t *a = axes + axis * 6;
      const auto suffix = std::to_string(axis);
      code += "    int coord" + suffix + " = out" + suffix + " * " + std::to_string(a[3]) +
              " + (remaining_window % " + std::to_string(a[1]) + ") * " +
              std::to_string(a[4]) + " - " + std::to_string(a[5]) + ";\n";
      code += "    if (coord" + suffix + " < 0 || coord" + suffix + " >= " +
              std::to_string(a[0]) + ") continue;\n";
      code += "    remaining_window /= " + std::to_string(a[1]) + ";\n";
    }
    code += "    int spatial_index = 0;\n";
    for (int axis = 0; axis < rank; ++axis) {
      code += "    spatial_index = spatial_index * " +
              std::to_string(axes[static_cast<size_t>(axis) * 6]) +
              " + coord" + std::to_string(axis) + ";\n";
    }
    const auto group = std::to_string(group_channels);
    code += "    for (int channel = 0; channel < " + group + "; ++channel) {\n";
    code += "      int weight_row = out_channel * " + group + " + channel;\n";
    code += R"(
      int a = args.input.Read(spatial_index, input_row + channel, 0, 0).x - x_zero;
      int b = args.weights.Read(window, weight_row, 0, 0).x - w_zero;
      acc += ucl::Reinterpret<int, uint>(a * b);
    }
  }
)";
    if (linear) {
      if (bias) {
        code += "  acc += ucl::Reinterpret<int, uint>(args.bias.Read(out_channel, 0, 0, 0).x);\n";
      }
      code += R"(
  float ratio = (args.xs.Read(0, 0, 0, 0).x * args.ws.Read(param, 0, 0, 0).x) /
                args.ys.Read(0, 0, 0, 0).x;
  float quotient = ucl::Convert<float>(ucl::Reinterpret<uint, int>(acc)) * ratio;
  int offset = args.yz.Read(0, 0, 0, 0).x;
  int result;
)";
      code += QuantizedCode("args.lower", "args.upper", "offset", "result");
    } else {
      code += "  int result = ucl::Reinterpret<uint, int>(acc);\n";
    }
    code += R"(
  args.dst::type out_lane = ucl::Init<int4>(0);
  out_lane.x = result;
  args.dst.Write(out_lane, x, row, 0, 0);
}
)";
    builder.AddGpuOperation(sources, output, std::move(op),
                            linear ? "onnx_qlinear_conv" : "onnx_conv_integer");
    for (const auto &source : sources) graph->inputs.push_back(source.id);
    graph->outputs = {output.id};
    graph->output_ports = {{output_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift quantized convolution",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_resident_gather_block_quantized(
    const int32_t geometry[9], const int32_t *immutable_data,
    const float *immutable_scales, const int32_t *immutable_zeros,
    char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) {
      throw std::invalid_argument("ML Drift GatherBlockQuantized requires geometry");
    }
    const int rows = geometry[0], inner = geometry[1], count = geometry[2];
    const int width = geometry[3], groups = geometry[4], block = geometry[5];
    const int bits = geometry[6], words = geometry[7], zero_words = geometry[8];
    if ((!zero_words && immutable_zeros) || rows <= 0 || inner <= 0 || count <= 0 || width <= 0 ||
        (bits != 2 && bits != 4 && bits != 8) || block < 16 || (block & (block - 1)) ||
        groups != (width - 1) / block + 1 || words != (width - 1) / (32 / bits) + 1 ||
        (zero_words != 0 && zero_words != (groups - 1) / (32 / bits) + 1) ||
        rows > INT32_MAX / inner || count > INT32_MAX / inner) {
      throw std::invalid_argument("ML Drift GatherBlockQuantized has invalid packed row geometry");
    }
    const int table_rows = rows * inner;
    const int output_rows = count * inner;
    const int32_t data_dims[] = {1, table_rows, 1, words};
    const int32_t scale_dims[] = {1, table_rows, 1, groups};
    const int32_t output_dims[] = {1, output_rows, 1, width};
    Channels(data_dims, 4);
    Channels(scale_dims, 4);
    Channels(output_dims, 4);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    auto op = std::make_unique<GPUOperation>();
    std::vector<TensorHandle> sources;
    const auto add_source = [&](const char *name, const BHWC &shape, DataType dtype,
                                const auto *constant) {
      const auto tensor = constant
          ? nxrt_drift::AddBufferConstant(builder, graph->backend->Info(), shape, constant)
          : builder.AddTensor(shape, dtype);
      if (!constant) {
        graph->input_ports.push_back({shape, dtype});
        graph->inputs.push_back(tensor.id);
      }
      op->AddSrcTensor(name, tensor.tensor_desc);
      sources.push_back(tensor);
    };
    add_source("words", BHWC(1, table_rows, 1, words), DataType::kInt32, immutable_data);
    add_source("indices", BHWC(1, 1, 1, count), DataType::kInt32, static_cast<const int32_t *>(nullptr));
    add_source("scales", BHWC(1, table_rows, 1, groups), DataType::kFloat32, immutable_scales);
    if (zero_words) {
      add_source("zeros", BHWC(1, table_rows, 1, zero_words), DataType::kInt32, immutable_zeros);
    }
    const BHWC output_shape(1, output_rows, 1, width);
    const auto output = builder.AddTensor(output_shape, DataType::kFloat32);
    op->AddDstTensor("dst", output.tensor_desc);
    op->args_.AddInt("inner", inner);
    op->args_.AddInt("block", block);
    op->args_.AddInt("bits", bits);
    op->args_.AddInt("per_word", 32 / bits);
    op->args_.AddInt("mask", (1 << bits) - 1);
    op->args_.AddInt("zero_point", 1 << (bits - 1));
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<1>();
  int slice_id = ucl::GetGlobalId<2>();
  if (row >= args.dst.Height() || slice_id >= args.dst.Slices()) return;
  int index = row / args.inner;
  int4 indices = args.indices.Read(0, 0, index / 4, 0);
  int source_row = indices[index % 4] * args.inner + row % args.inner;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int column = slice_id * 4 + lane;
    if (column >= args.dst.Channels()) continue;
    int word = column / args.per_word;
    int4 packed_codes = args.words.Read(0, source_row, word / 4, 0);
    uint codes = ucl::Reinterpret<int, uint>(packed_codes[word % 4]);
    int shift = (column % args.per_word) * args.bits;
    int quant = ucl::Convert<int>((codes >> ucl::Convert<uint>(shift)) & ucl::Convert<uint>(args.mask));
    int group_id = column / args.block;
    float4 scales = args.scales.Read(0, source_row, group_id / 4, 0);
)";
    if (zero_words) {
      op->code_ += R"(
    int zero_word = group_id / args.per_word;
    int4 packed_zero = args.zeros.Read(0, source_row, zero_word / 4, 0);
    uint zeros = ucl::Reinterpret<int, uint>(packed_zero[zero_word % 4]);
    int zero_shift = (group_id % args.per_word) * args.bits;
    int zero = ucl::Convert<int>((zeros >> ucl::Convert<uint>(zero_shift)) & ucl::Convert<uint>(args.mask));
)";
    } else {
      op->code_ += "    int zero = args.zero_point;\n";
    }
    op->code_ += R"(
    result[lane] = ucl::Convert<float>(quant - zero) * scales[group_id % 4];
  }
  args.dst.Write(result, 0, row, slice_id, 0);
}
)";
    builder.AddGpuOperation(sources, output, std::move(op), "onnx_gather_block_quantized");
    graph->outputs = {output.id};
    graph->output_ports = {{output_shape, DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift GatherBlockQuantized",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_matmul_nbits(const int32_t geometry[6], char *error,
                               size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) {
      throw std::invalid_argument("ML Drift MatMulNBits requires a geometry descriptor");
    }
    const int32_t rows = geometry[0], k = geometry[1], n = geometry[2];
    const int32_t block = geometry[3], bits = geometry[4], flags = geometry[5];
    constexpr int32_t kZeroPoint = 1, kGroupIndex = 2, kBias = 4;
    if (rows <= 0 || k <= 0 || n <= 0 || block < 16 ||
        (block & (block - 1)) != 0 || (bits != 2 && bits != 4 && bits != 8) ||
        flags < 0 || flags > 7) {
      throw std::invalid_argument("ML Drift MatMulNBits has unsupported packed geometry");
    }
    const int32_t groups = 1 + (k - 1) / block;
    const int64_t words64 = int64_t(groups) * (block / 16) * (bits / 2);
    if (words64 <= 0 || words64 > INT32_MAX) {
      throw std::invalid_argument("ML Drift MatMulNBits packed row exceeds backend capacity");
    }
    const int32_t words = static_cast<int32_t>(words64);
    const int32_t zero_words = 1 + (groups - 1) / (32 / bits);
    const int32_t x_dims[] = {1, 1, rows, k};
    const int32_t w_dims[] = {1, 1, n, words};
    const int32_t scale_dims[] = {1, 1, n, groups};
    const int32_t y_dims[] = {1, 1, rows, n};
    Channels(x_dims, 4);
    Channels(w_dims, 4);
    Channels(scale_dims, 4);
    Channels(y_dims, 4);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    auto operation = std::make_unique<GPUOperation>();
    std::vector<TensorHandle> sources;
    const auto bind = [&](const char *name, BHWC shape, DataType dtype) {
      const auto tensor = builder.AddTensor(shape, dtype);
      operation->AddSrcTensor(name, tensor.tensor_desc);
      sources.push_back(tensor);
      graph->inputs.push_back(tensor.id);
      graph->input_ports.push_back({shape, dtype});
    };
    bind("x", BHWC(1, 1, rows, k), DataType::kFloat32);
    bind("weights", BHWC(1, 1, n, words), DataType::kInt32);
    bind("scale", BHWC(1, 1, n, groups), DataType::kFloat32);
    if (flags & kZeroPoint) bind("zero", BHWC(1, 1, n, zero_words), DataType::kInt32);
    if (flags & kGroupIndex) bind("groups", BHWC(1, 1, 1, k), DataType::kInt32);
    if (flags & kBias) bind("bias", BHWC(1, 1, 1, n), DataType::kFloat32);

    const BHWC output_shape(1, 1, rows, n);
    const auto result = builder.AddTensor(output_shape, DataType::kFloat32);
    operation->AddDstTensor("dst", result.tensor_desc);
    operation->args_.AddInt("block", block);
    operation->args_.AddInt("bits", bits);
    operation->args_.AddInt("values_per_word", 32 / bits);
    operation->args_.AddInt("default_zero", 1 << (bits - 1));
    operation->args_.AddInt("mask", (1 << bits) - 1);
    operation->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    operation->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (ucl::GetGlobalId<1>() != 0 || row >= args.dst.Width() ||
      slice >= args.dst.Slices()) return;
  float4 sums = args.dst::zero_value;
  for (int depth = 0; depth < args.x.Channels(); ++depth) {
    int group = depth / args.block;
)";
    if (flags & kGroupIndex) operation->code_ += R"(
    args.groups::type packed_groups = args.groups.Read(0, 0, depth / 4, 0);
    group = packed_groups[depth % 4];
)";
    operation->code_ += R"(
    float4 activation = args.x.Read(row, 0, depth / 4, 0);
    int word = depth / args.values_per_word;
    int shift = (depth % args.values_per_word) * args.bits;
    for (int lane = 0; lane < 4; ++lane) {
      int feature = slice * 4 + lane;
      if (feature < args.dst.Channels()) {
        args.weights::type words = args.weights.Read(feature, 0, word / 4, 0);
        uint packed_bits = ucl::Reinterpret<int, uint>(words[word % 4]);
        int code = ucl::Convert<int>((packed_bits >> ucl::Convert<uint>(shift)) & ucl::Convert<uint>(args.mask));
        float4 scales = args.scale.Read(feature, 0, group / 4, 0);
        int zero = args.default_zero;
)";
    if (flags & kZeroPoint) operation->code_ += R"(
        int zero_word = group / args.values_per_word;
        int zero_shift = (group % args.values_per_word) * args.bits;
        args.zero::type packed_zeros = args.zero.Read(feature, 0, zero_word / 4, 0);
        uint zero_bits = ucl::Reinterpret<int, uint>(packed_zeros[zero_word % 4]);
        zero = ucl::Convert<int>((zero_bits >> ucl::Convert<uint>(zero_shift)) & ucl::Convert<uint>(args.mask));
)";
    operation->code_ += R"(
        float coefficient = ucl::Convert<float>(code - zero) * scales[group % 4];
        sums[lane] += activation[depth % 4] * coefficient;
      }
    }
  }
)";
    if (flags & kBias) operation->code_ += R"(
  sums += args.bias.Read(0, 0, slice, 0);
)";
    operation->code_ += R"(
  args.dst.Write(sums, row, 0, slice, 0);
}
)";
    builder.AddGpuOperation(sources, result, std::move(operation), "matmul_nbits");
    graph->outputs = {result.id};
    graph->output_ports = {{output_shape}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift MatMulNBits",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

namespace {
ml_drift::TensorHandle UnpackFloat16Words(ml_drift::GpuModelBuilder &builder,
    const ml_drift::TensorHandle &source, int elements, bool bfloat);
ml_drift::TensorHandle PackFloat16Words(ml_drift::GpuModelBuilder &builder,
    const ml_drift::TensorHandle &source, int elements, bool bfloat,
    const ml_drift::TensorHandle *unrotated = nullptr, int head_width = 0, int rotary = 0, int rotary_offset = 0);
} // namespace

static NxrtDriftGraph *CompileRotary(const int32_t *geometry, bool multimodal, int32_t storage,
                                    char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry || storage < 0 || storage > 2) {
      throw std::invalid_argument("ML Drift RotaryEmbedding requires valid geometry and storage");
    }
    const bool packed = storage != 0, bfloat = storage == 2;
    const int32_t batch = geometry[0], sequence = geometry[1], heads = geometry[2];
    const int32_t width = geometry[3], rotary = geometry[4], cache_rows = geometry[5];
    const int32_t flags = geometry[6];
    const bool heads_first = (flags & 1) != 0, interleaved = (flags & 2) != 0;
    const bool indexed = (flags & 4) != 0;
    const int32_t layout = multimodal ? geometry[7] : 0;
    const float scale = multimodal ? std::bit_cast<float>(geometry[11]) : 1.0f;
    const char *op_name = multimodal ? "MRotaryEmbedding" : "RotaryEmbedding";
    if (batch <= 0 || sequence <= 0 || heads <= 0 || width <= 0 ||
        rotary <= 0 || rotary > width || rotary % 2 != 0 || cache_rows <= 0 ||
        flags < 0 || flags > 7) {
      throw std::invalid_argument("ML Drift RotaryEmbedding has invalid head or cache geometry");
    }
    const int32_t half = rotary / 2;
    if (multimodal && (!indexed || (layout != 0 && layout != 1) ||
        geometry[8] < 0 || geometry[9] < 0 || geometry[10] < 0 ||
        int64_t{geometry[8]} + geometry[9] + geometry[10] != half ||
        !std::isfinite(scale))) {
      throw std::invalid_argument("ML Drift MRotaryEmbedding requires indexed caches, a valid layout, three sections summing to half the rotary dimension, and finite scale");
    }
    const int32_t dims[] = {batch, sequence, heads, width};
    const int32_t activation_elements = Channels(dims, 4);
    const int32_t cache_dims[] = {1, 1, cache_rows, rotary / 2};
    const int32_t cache_elements = Channels(cache_dims, 4);
    const int32_t tokens = batch * sequence;
    const int32_t position_dims[] = {multimodal ? 3 : 1, tokens};
    const int32_t position_count = Channels(position_dims, 2);
    if (!indexed && cache_rows != tokens) {
      throw std::invalid_argument("ML Drift RotaryEmbedding requires one cache row per input token");
    }
    const BHWC input_shape(1, 1, tokens * heads, width);
    const BHWC cache_shape(1, 1, cache_rows, rotary / 2);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    auto op = std::make_unique<GPUOperation>();
    std::vector<TensorHandle> inputs;
    const auto bind = [&](const char *name, BHWC shape, DataType dtype, int elements = 0) {
      const BHWC port_shape = packed && elements > 0 ? BHWC(1, 1, 1, (elements + 1) / 2) : shape;
      const auto port_dtype = packed && elements > 0 ? DataType::kInt32 : dtype;
      const auto tensor = builder.AddTensor(port_shape, port_dtype);
      const auto value = packed && elements > 0 ?
          builder.Reshape(UnpackFloat16Words(builder, tensor, elements, bfloat), shape) : tensor;
      op->AddSrcTensor(name, value.tensor_desc);
      inputs.push_back(value);
      graph->inputs.push_back(tensor.id);
      graph->input_ports.push_back({port_shape, port_dtype});
      return tensor;
    };
    const auto activation = bind("src", input_shape, DataType::kFloat32, activation_elements);
    bind("cosine", cache_shape, DataType::kFloat32, cache_elements);
    bind("sine", cache_shape, DataType::kFloat32, cache_elements);
    if (indexed) bind("position", BHWC(1, 1, 1, position_count), DataType::kInt32);
    if (multimodal) {
      op->args_.AddInt("tokens", tokens);
      if (bfloat) {
        int exponent = 0;
        const float mantissa = std::frexp(scale, &exponent);
        op->args_.AddFloat("scale_mantissa", mantissa);
        op->args_.AddInt("scale_exponent", exponent);
      } else if (scale != 1.0f) {
        op->args_.AddFloat("rope_scale", scale);
      }
      if (layout == 0) {
        op->args_.AddInt("section_t", geometry[8]);
        op->args_.AddInt("section_th", geometry[8] + geometry[9]);
      } else {
        op->args_.AddInt("section_h", geometry[9]);
        op->args_.AddInt("section_w", geometry[10]);
      }
    }
    const auto result = builder.AddTensor(input_shape, DataType::kFloat32);
    op->AddDstTensor("dst", result.tensor_desc);
    op->args_.AddInt("sequence", sequence);
    op->args_.AddInt("heads", heads);
    op->args_.AddInt("rotary", rotary);
    op->args_.AddInt("interleaved", interleaved);
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (ucl::GetGlobalId<1>() != 0 || row >= args.dst.Width() ||
      slice >= args.dst.Slices()) return;
)";
    if (heads_first) {
      op->code_ += "  int token = (row / (args.sequence * args.heads)) * args.sequence + row % args.sequence;\n";
    } else {
      op->code_ += "  int token = row / args.heads;\n";
    }
    if (indexed && !multimodal) op->code_ += R"(
  args.position::type positions = args.position.Read(0, 0, token / 4, 0);
  token = positions[token % 4];
)";
    op->code_ += R"(
  float4 current = args.src.Read(row, 0, slice, 0);
  float4 rotated = current;
  int half_width = args.rotary / 2;
  for (int lane = 0; lane < 4; ++lane) {
    int channel = slice * 4 + lane;
    if (channel < args.rotary) {
      int pair = channel % half_width;
      bool high = channel >= half_width;
      int other = pair;
      if (!high) { other += half_width; }
      if (args.interleaved != 0) {
        pair = channel / 2;
        high = (channel % 2) != 0;
        other = channel ^ 1;
      }
      int cache_row = token;
)";
    if (multimodal) {
      if (layout == 0) {
        op->code_ += R"(
      int stream = 2;
      if (pair < args.section_t) {
        stream = 0;
      } else if (pair < args.section_th) {
        stream = 1;
      }
)";
      } else {
        op->code_ += R"(
      int stream = 0;
      int candidate = pair % 3;
      if ((candidate == 1 && pair / 3 < args.section_h) ||
          (candidate == 2 && pair / 3 < args.section_w)) {
        stream = candidate;
      }
)";
      }
      op->code_ += R"(
      int position_index = stream * args.tokens + token;
      int4 positions = args.position.Read(0, 0, position_index / 4, 0);
      cache_row = positions[position_index % 4];
)";
    }
    op->code_ += R"(
      float4 partner = args.src.Read(row, 0, other / 4, 0);
      float4 cosine = args.cosine.Read(cache_row, 0, pair / 4, 0);
      float4 sine = args.sine.Read(cache_row, 0, pair / 4, 0);
      float c = cosine[pair % 4];
      float s = sine[pair % 4];
)";
    if (bfloat) op->code_ += R"(
      uint orthogonal_bits = ucl::Reinterpret<float, uint>(partner[other % 4]);
      if (!high) { orthogonal_bits ^= 0x80000000u; }
      float orthogonal = ucl::Reinterpret<uint, float>(orthogonal_bits);
      // BF16 values can be FP32 subnormals. Split every nonzero finite
      // operand into a normal mantissa and a separately tracked exponent.
      // In particular, keep bitwise input reads away from FP32 arithmetic.
      uint4 bits = ucl::Init<uint4>(0u);
      bits.x = ucl::Reinterpret<float, uint>(current[lane]);
      bits.y = ucl::Reinterpret<float, uint>(c);
      bits.z = ucl::Reinterpret<float, uint>(orthogonal);
      bits.w = ucl::Reinterpret<float, uint>(s);
)";
    if (bfloat && scale == 1.0f) op->code_ += R"(
      // The default scale permits a fast path when products and any
      // nonzero cancellation residual are normal FP32 values.
      bool normal_products = true;
      for (int component = 0; component < 4; ++component) {
        uint raw = bits[component] & 0x7fffffffu;
        uint exponent = (raw >> 23u) & 0xffu;
        if (raw != 0u && (exponent < 80u || exponent > 175u)) {
          normal_products = false;
        }
      }
      if (normal_products) {
        rotated[lane] = current[lane] * c + orthogonal * s;
        continue;
      }
)";
    if (bfloat) op->code_ += R"(
      float4 mantissa = ucl::Init<float4>(0.0f);
      int4 power = ucl::Init<int4>(0);
      bool nonfinite = false;
      for (int component = 0; component < 4; ++component) {
        uint raw = bits[component];
        uint sign = raw & 0x80000000u;
        uint exponent = (raw >> 23u) & 0xffu;
        uint fraction = raw & 0x007fffffu;
        if (exponent == 255u) {
          nonfinite = true;
          mantissa[component] = ucl::Reinterpret<uint, float>(raw);
        } else if (exponent == 0u && fraction == 0u) {
          mantissa[component] = ucl::Reinterpret<uint, float>(sign);
        } else {
          int e = ucl::Convert<int>(max(exponent, 1u)) - 127;
          if (exponent == 0u) {
            while ((fraction & 0x00800000u) == 0u) {
              fraction <<= 1u;
              e -= 1;
            }
          }
          mantissa[component] = ucl::Reinterpret<uint, float>(
              sign | 0x3f800000u | (fraction & 0x007fffffu));
          power[component] = e;
        }
      }
      float a = mantissa.x * mantissa.y;
      float b = mantissa.z * mantissa.w;
      int pa = power.x + power.y;
      int pb = power.z + power.w;
      if (a == 0.0f) { pa = -512; }
      if (b == 0.0f) { pb = -512; }
      int peak = max(pa, pb);
      int da = pa - peak;
      int db = pb - peak;
      float combined = (a * exp2(ucl::Convert<float>(max(da, -100))) +
                        b * exp2(ucl::Convert<float>(max(db, -100)))) * args.scale_mantissa;
      if (nonfinite) {
        // With an infinity or NaN the finite product's magnitude is
        // immaterial. Normal mantissas distinguish signed zero from tiny
        // nonzero operands without relying on denormal arithmetic.
        combined = (a + b) * args.scale_mantissa;
      }
      uint combined_bits = ucl::Reinterpret<float, uint>(combined);
      uint sign = combined_bits & 0x80000000u;
      uint exponent = (combined_bits >> 23u) & 0xffu;
      uint fraction = combined_bits & 0x007fffffu;
      uint output_bits = combined_bits;
      if (!nonfinite && exponent != 0u && exponent != 255u) {
        int e = ucl::Convert<int>(exponent) - 127 + peak + args.scale_exponent;
        if (e > 127) {
          output_bits = sign | 0x7f800000u;
        } else if (e >= -126) {
          output_bits = sign | (ucl::Convert<uint>(e + 127) << 23u) | fraction;
        } else {
          // Round into the BF16 subnormal range directly instead of
          // producing a denormal through FP32 arithmetic.
          output_bits = sign;
          if (e >= -134) {
            uint shift = ucl::Convert<uint>(16 - 126 - e);
            uint significand = fraction | 0x00800000u;
            uint midpoint = 1u << (shift - 1u);
            uint truncated = significand >> shift;
            uint remainder = significand & ((1u << shift) - 1u);
            if (remainder > midpoint || (remainder == midpoint && (truncated & 1u) != 0u)) {
              truncated += 1u;
            }
            output_bits |= truncated << 16u;
          }
        }
      }
      rotated[lane] = ucl::Reinterpret<uint, float>(output_bits);
)";
    if (!bfloat) {
      op->code_ += R"(
      float orthogonal = partner[other % 4];
      if (!high) { orthogonal = -orthogonal; }
)";
      if (multimodal && scale != 1.0f) op->code_ += R"(
      c *= args.rope_scale;
      s *= args.rope_scale;
)";
      op->code_ += R"(
      rotated[lane] = current[lane] * c + orthogonal * s;
)";
    }
    op->code_ += R"(
    }
  }
  args.dst.Write(rotated, row, 0, slice, 0);
}
)";
    builder.AddGpuOperation(inputs, result, std::move(op), op_name);
    const auto output = packed ? PackFloat16Words(
        builder, builder.Reshape(result, BHWC(1, 1, 1, activation_elements)),
        activation_elements, bfloat, rotary < width ? &activation : nullptr, width, rotary) : result;
    graph->outputs = {output.id};
    graph->output_ports = {{output.tensor_desc.GetBHWCShape(), output.tensor_desc.GetDataType()}};
    GpuModel model;
    const auto action = std::string("Finalize ML Drift ") + op_name;
    nxrt_drift::Check(action.c_str(),
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_rotary(const int32_t geometry[8], char *error, size_t error_size) {
  return CompileRotary(geometry, false, 0, error, error_size);
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_mrotary(const int32_t geometry[12], char *error, size_t error_size) {
  return CompileRotary(geometry, true, 0, error, error_size);
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_mrotary_packed(const int32_t geometry[13], char *error, size_t error_size) {
  return CompileRotary(geometry, true, geometry ? geometry[12] : 0, error, error_size);
}

static ml_drift::TensorHandle AppendRaggedAttentionCache(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &current,
    const ml_drift::TensorHandle *past, const ml_drift::TensorHandle &lengths,
    int32_t capacity, int32_t heads_per_batch) {
  using namespace ml_drift;
  const BHWC shape = current.tensor_desc.GetBHWCShape();
  const auto output = builder.AddTensor(BHWC(1, shape.h, capacity, shape.c), DataType::kFloat32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("current", current.tensor_desc);
  op->AddSrcTensor("lengths", lengths.tensor_desc);
  std::vector<TensorHandle> sources{current, lengths};
  if (past) {
    op->AddSrcTensor("past", past->tensor_desc);
    sources.push_back(*past);
  }
  op->AddDstTensor("dst", output.tensor_desc);
  op->args_.AddInt("heads", heads_per_batch);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int token = ucl::GetGlobalId<0>();
  int head = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (token >= args.dst.Width() || head >= args.dst.Height() ||
      slice >= args.dst.Slices()) return;
  int batch = head / args.heads;
  args.lengths::type entries = args.lengths.Read(0, 0, batch / 4, 0);
  int total = entries[batch % 4];
  int offset = total - args.current.Width();
  float4 result = args.dst::zero_value;
  if (token >= offset && token < total) {
    result = args.current.Read(token - offset, head, slice, 0);
  }
)";
  if (past) op->code_ += R"(
  if (token < offset) {
    result = args.past.Read(token, head, slice, 0);
  }
)";
  op->code_ += R"(
  args.dst.Write(result, token, head, slice, 0);
}
)";
  builder.AddGpuOperation(sources, output, std::move(op), "gqa_append_cache");
  return output;
}

struct AttentionPadding {
  ml_drift::TensorHandle tensor;
  int mode;  // 1: lengths, 2: lengths and starts, 3: [B,T], 4: [B,S,T]
  int words_per_index;
  float filter;
};

static ml_drift::TensorHandle AttentionScores(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &query,
    const ml_drift::TensorHandle &key, const ml_drift::TensorHandle *mask,
    const ml_drift::TensorHandle *lengths, int32_t query_heads,
    const int32_t *mask_shape, bool scalar_mask, bool causal, int32_t causal_offset,
    float scale, float softcap, bool split_scale, int32_t local_window,
    const AttentionPadding *padding = nullptr, bool finite_causal_fill = false,
    bool bfloat = false, bool exporter_bias = false, bool empty_external_bias = false) {
  using namespace ml_drift;
  const auto qs = query.tensor_desc.GetBHWCShape();
  const auto ks = key.tensor_desc.GetBHWCShape();
  const auto output = builder.AddTensor(BHWC(qs.b, qs.h, qs.w, ks.w), DataType::kFloat32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("query", query.tensor_desc);
  op->AddSrcTensor("key", key.tensor_desc);
  std::vector<TensorHandle> inputs{query, key};
  if (mask) {
    op->args_.AddInt("mask_batches", mask_shape[0]);
    op->args_.AddInt("mask_heads", mask_shape[1]);
    op->args_.AddInt("scalar_mask", scalar_mask);
    op->AddSrcTensor("mask", mask->tensor_desc);
    inputs.push_back(*mask);
  }
  if (lengths) {
    op->AddSrcTensor("lengths", lengths->tensor_desc);
    inputs.push_back(*lengths);
  }
  if (padding) {
    op->AddSrcTensor("padding", padding->tensor.tensor_desc);
    inputs.push_back(padding->tensor);
    op->args_.AddInt("padding_mode", padding->mode);
    op->args_.AddInt("padding_words", padding->words_per_index);
    op->args_.AddFloat("padding_filter", padding->filter);
  }
  op->AddDstTensor("dst", output.tensor_desc);
  op->args_.AddInt("head_group", qs.h / ks.h);
  op->args_.AddInt("query_heads", query_heads);
  op->args_.AddInt("causal_offset", causal_offset);
  op->args_.AddInt("causal", causal);
  op->args_.AddInt("masked_bits", std::bit_cast<int32_t>(0xff800000u));
  op->args_.AddInt("blocked_bits", finite_causal_fill ?
      std::bit_cast<int32_t>(-std::numeric_limits<float>::max()) :
      std::bit_cast<int32_t>(0xff800000u));
  op->args_.AddFloat("root_scale", split_scale ? std::sqrt(scale) : 1.0f);
  if (!split_scale) op->args_.AddFloat("score_scale", scale);
  if (local_window > 0) op->args_.AddInt("window", local_window);
  if (softcap > 0.0f) op->args_.AddFloat("softcap", softcap);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int qpos = ucl::GetGlobalId<0>();
  int head = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (qpos >= args.dst.Width() || head >= args.dst.Height() ||
      slice >= args.dst.Slices()) return;
  int batch = head / args.query_heads;
  int key_head = head / args.head_group;
  int causal_frontier = args.causal_offset;
  int valid = args.dst.Channels();
)";
  if (lengths) op->code_ += R"(
  args.lengths::type entries = args.lengths.Read(0, 0, batch / 4, 0);
  valid = entries[batch % 4];
  causal_frontier = valid - args.dst.Width();
)";
  op->code_ += R"(
  float negative_infinity = ucl::Reinterpret<int, float>(args.masked_bits);
  float4 result = args.dst::zero_value;
  for (int lane = 0; lane < 4; ++lane) {
    int kpos = slice * 4 + lane;
    if (kpos < args.dst.Channels()) {
      bool blocked = kpos >= valid || (args.causal != 0 && kpos - qpos > causal_frontier);
)";
  if (local_window > 0) op->code_ += R"(
      if (!blocked) {
        blocked = qpos + causal_frontier - kpos >= args.window;
      }
)";
  if (exporter_bias && causal) {
    op->code_ += "      {\n";
  } else {
    op->code_ += R"(
      if (blocked) {
        result[lane] = ucl::Reinterpret<int, float>(args.blocked_bits);
      } else {
)";
  }
  op->code_ += R"(
        float score = 0.0f;
        for (int d = 0; d < args.query.Slices(); ++d) {
)";
  if (bfloat) {
    // Normal BF16 operands multiply directly in FP32. If either
    // operand is a denormal, lift it by an exact power of two before
    // multiplying, so a large partner can still contribute to the score.
    op->code_ += R"(
          float4 q = args.query.Read(qpos, head, d, 0);
          float4 k = args.key.Read(kpos, key_head, d, 0);
          for (int feature = 0; feature < min(4, args.query.Channels() - d * 4); ++feature) {
            uint qb = ucl::Reinterpret<float, uint>(q[feature]);
            uint kb = ucl::Reinterpret<float, uint>(k[feature]);
            uint qmag = qb & 0x7fffffffu;
            uint kmag = kb & 0x7fffffffu;
            bool q_small = qmag != 0u && qmag < 0x00800000u;
            bool k_small = kmag != 0u && kmag < 0x00800000u;
            if (q_small || k_small) {
              // Two finite subnormal FP32 inputs multiply below the FP32 range.
              if (!q_small || !k_small) {
                uint raw = q_small ? qb : kb;
                float other = q_small ? k[feature] : q[feature];
                uint fraction = raw & 0x007fffffu;
                uint exponent = 65u;
                while ((fraction & 0x00800000u) == 0u) {
                  fraction <<= 1u;
                  exponent -= 1u;
                }
                float widened = ucl::Reinterpret<uint, float>(
                    (raw & 0x80000000u) | (exponent << 23u) | (fraction & 0x007fffffu));
                score += (other * widened) * 5.42101086242752217e-20f;
              }
            } else {
              score += q[feature] * k[feature];
            }
          }
)";
  } else {
    op->code_ += R"(
          float4 q = args.query.Read(qpos, head, d, 0) * args.root_scale;
          float4 k = args.key.Read(kpos, key_head, d, 0) * args.root_scale;
          if (d * 4 + 3 < args.query.Channels()) {
            score += dot(q, k);
          } else {
            for (int feature = 0; feature < args.query.Channels() - d * 4; ++feature) {
              score += q[feature] * k[feature];
            }
          }
)";
  }
  op->code_ += R"(
        }
)";
  if (!split_scale) op->code_ += "        score *= args.score_scale;\n";
  if (softcap > 0.0f) op->code_ += R"(
        score = args.softcap * tanh(score / args.softcap);
)";
  if (mask) op->code_ += R"(
        int mb = batch;
        int mh = head % args.query_heads;
        int mq = qpos;
        int mk = kpos;
        if (args.mask_batches == 1) { mb = 0; }
        if (args.mask_heads == 1) { mh = 0; }
        if (args.mask.Width() == 1) { mq = 0; }
        if (args.scalar_mask != 0) { mk = 0; }
        if (mk >= args.mask.Channels()) {
)";
  if (mask) {
    op->code_ += exporter_bias
        ? "          score += negative_infinity;\n"
        : "          score = negative_infinity;\n";
    op->code_ += R"(
        } else {
          float4 bias = args.mask.Read(mq, mb * args.mask_heads + mh, mk / 4, 0);
          score += bias[mk % 4];
        }
)";
  }
  if (empty_external_bias) op->code_ += "        score += negative_infinity;\n";
  if (exporter_bias && causal) {
    // The exported graph adds the causal bias after external mask bias.
    // Nonfinite blocked logits still participate in both additions.
    op->code_ += "        score += blocked ? negative_infinity : 0.0f;\n";
  }
  if (padding) op->code_ += R"(
        bool keep;
        if (args.padding_mode <= 2) {
          int limit = args.dst.Channels();
          int start = 0;
          int end = 0;
          int batches = args.dst.Height() / args.query_heads;
          for (int bound = 0; bound < args.padding_mode; ++bound) {
            int index = (batch + bound * batches) * args.padding_words;
            int4 words = args.padding.Read(0, 0, index / 4, 0);
            int lane = index % 4;
            int low = words[lane];
            int high = low < 0 ? -1 : 0;
            if (args.padding_words == 2) {
              high = words[lane + 1];
            }
            int clamped = 0;
            if (high >= 0) {
              clamped = high > 0 || low < 0 ? limit : min(low, limit);
            }
            if (bound == 0) {
              end = clamped;
            } else {
              start = clamped;
            }
          }
          keep = kpos >= start && kpos < end;
        } else {
          int row = args.padding_mode == 3 ? batch : batch * args.dst.Width() + qpos;
          int index = (row * args.dst.Channels() + kpos) * args.padding_words;
          int4 words = args.padding.Read(0, 0, index / 4, 0);
          int lane = index % 4;
          int low = words[lane];
          keep = low > 0;
          if (args.padding_words == 2) {
            int high = words[lane + 1];
            keep = high > 0 || (high == 0 && low != 0);
          }
        }
        if (!keep) score += args.padding_filter;
)";
  op->code_ += R"(
        result[lane] = score;
      }
    }
  }
  args.dst.Write(result, qpos, head, slice, 0);
}
)";
  builder.AddGpuOperation(inputs, output, std::move(op), "onnx_attention_scores");
  return output;
}

static ml_drift::TensorHandle AttentionSoftmax(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &scores,
    const ml_drift::TensorHandle *sink = nullptr, bool exporter_softmax = false) {
  using namespace ml_drift;
  const auto shape = scores.tensor_desc.GetBHWCShape();
  const auto output = builder.AddTensor(shape, DataType::kFloat32);
  auto op = std::make_unique<FixedGridOperation>(int3(shape.w, shape.h, 1));
  op->AddSrcTensor("scores", scores.tensor_desc);
  if (sink) op->AddSrcTensor("sink", sink->tensor_desc);
  if (exporter_softmax) {
    op->args_.AddInt("exporter_nan_bits", std::bit_cast<int32_t>(0x7fc00000u));
  }
  op->AddDstTensor("dst", output.tensor_desc);
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.dst.Width() || y >= args.dst.Height() ||
      ucl::GetGlobalId<2>() != 0) return;
  float maximum = 0.0f;
  bool any = false;
  bool nonfinite = false;
  float nan_value = 0.0f;
)";
  if (sink) op->code_ += R"(
  float sink_score = args.sink.Read(0, 0, y / 4, 0)[y % 4];
  uint sink_bits = ucl::Reinterpret<float, uint>(sink_score);
  nonfinite = (sink_bits & 0x7fffffffu) > 0x7f800000u;
  if (nonfinite) {
    nan_value = sink_score;
  } else if (sink_bits != 0xff800000u) {
    maximum = sink_score;
    any = true;
  }
)";
  op->code_ += R"(
  for (int slice = 0; slice < args.scores.Slices(); ++slice) {
    float4 scores = args.scores.Read(x, y, slice, 0);
    for (int lane = 0; lane < 4; ++lane) {
      if (slice * 4 + lane < args.scores.Channels()) {
        float score = scores[lane];
        uint bits = ucl::Reinterpret<float, uint>(score);
        if ((bits & 0x7fffffffu) > 0x7f800000u) {
          nonfinite = true;
          nan_value = score;
        } else if (bits != 0xff800000u) {
          if (!any || score > maximum) { maximum = score; }
          any = true;
        }
      }
    }
  }
  bool maximum_infinite = ucl::Reinterpret<float, uint>(maximum) == 0x7f800000u;
)";
  if (exporter_softmax) op->code_ += R"(
  if (maximum_infinite && !nonfinite) {
    nonfinite = true;
    nan_value = ucl::Reinterpret<int, float>(args.exporter_nan_bits);
  }
)";
  op->code_ += R"(
  float total = 0.0f;
  if (any && !nonfinite) {
)";
  if (sink) op->code_ += R"(
    if (maximum_infinite) {
      if (sink_score == maximum) total = 1.0f;
    } else {
      total = exp(sink_score - maximum);
    }
)";
  op->code_ += R"(
    for (int slice = 0; slice < args.scores.Slices(); ++slice) {
      float4 scores = args.scores.Read(x, y, slice, 0);
      for (int lane = 0; lane < 4; ++lane) {
        if (slice * 4 + lane < args.scores.Channels()) {
          if (maximum_infinite) {
            if (scores[lane] == maximum) { total += 1.0f; }
          } else {
            total += exp(scores[lane] - maximum);
          }
        }
      }
    }
  }
  for (int slice = 0; slice < args.scores.Slices(); ++slice) {
    float4 result = args.dst::zero_value;
    if (nonfinite) {
      result = ucl::Init<float4>(nan_value);
    } else if (total > 0.0f) {
      float4 scores = args.scores.Read(x, y, slice, 0);
      for (int lane = 0; lane < 4; ++lane) {
        if (slice * 4 + lane < args.scores.Channels()) {
          if (maximum_infinite) {
            if (scores[lane] == maximum) { result[lane] = 1.0f / total; }
          } else {
            result[lane] = exp(scores[lane] - maximum) / total;
          }
        }
      }
    }
    args.dst.Write(result, x, y, slice, 0);
  }
}
)";
  std::vector<TensorHandle> inputs{scores};
  if (sink) inputs.push_back(*sink);
  builder.AddGpuOperation(inputs, output, std::move(op), "onnx_attention_softmax");
  return output;
}

static ml_drift::TensorHandle AttentionValues(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &probabilities,
    const ml_drift::TensorHandle &value, bool bfloat = false,
    std::optional<float> pullback_root = std::nullopt) {
  using namespace ml_drift;
  const auto p = probabilities.tensor_desc.GetBHWCShape();
  const auto v = value.tensor_desc.GetBHWCShape();
  const auto output = builder.AddTensor(BHWC(p.b, p.h, p.w, v.c), DataType::kFloat32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("probabilities", probabilities.tensor_desc);
  op->AddSrcTensor("values", value.tensor_desc);
  op->AddDstTensor("dst", output.tensor_desc);
  op->args_.AddInt("head_group", p.h / v.h);
  if (pullback_root) op->args_.AddFloat("pullback_root", *pullback_root);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int qpos = ucl::GetGlobalId<0>();
  int head = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (qpos >= args.dst.Width() || head >= args.dst.Height() ||
      slice >= args.dst.Slices()) return;
  int value_head = head / args.head_group;
  float4 sum = args.dst::zero_value;
)";
  if (pullback_root) {
    op->code_ += R"(
  for (int block = 0; block < args.probabilities.Slices(); ++block) {
    float4 grad = args.probabilities.Read(qpos, head, block, 0);
    for (int lane = 0; lane < 4; ++lane) {
      int token = block * 4 + lane;
      if (token < args.values.Width()) {
        float4 scaled = args.values.Read(token, value_head, slice, 0) * args.pullback_root;
        sum += grad[lane] * scaled;
      }
    }
  }
  sum *= args.pullback_root;
)";
  } else if (!bfloat) {
    op->code_ += R"(
  for (int block = 0; block < args.probabilities.Slices(); ++block) {
    float4 prob = args.probabilities.Read(qpos, head, block, 0);
    for (int lane = 0; lane < 4; ++lane) {
      int token = block * 4 + lane;
      if (token < args.values.Width() && prob[lane] != 0.0f) {
        sum += prob[lane] * args.values.Read(token, value_head, slice, 0);
      }
    }
  }
)";
  } else {
    op->code_ += R"(
  // Keep tiny BF16 weighted sums in a normal FP32 range. The storage
  // codecs preserve these bits, but denormal arithmetic may flush on the GPU.
  float4 small = args.dst::zero_value;
)";
  op->code_ += R"(
  for (int block = 0; block < args.probabilities.Slices(); ++block) {
    float4 prob = args.probabilities.Read(qpos, head, block, 0);
    for (int lane = 0; lane < 4; ++lane) {
      int token = block * 4 + lane;
      if (token < args.values.Width() && prob[lane] != 0.0f) {
        float4 value = args.values.Read(token, value_head, slice, 0);
        uint weight_bits = ucl::Reinterpret<float, uint>(prob[lane]);
        uint weight_exp = (weight_bits >> 23u) & 255u;
        for (int feature = 0; feature < 4; ++feature) {
          uint bits = ucl::Reinterpret<float, uint>(value[feature]);
          uint exponent = (bits >> 23u) & 255u;
          if (weight_exp != 0u && weight_exp != 255u && exponent != 255u &&
              exponent + weight_exp < 160u) {
            uint magnitude = bits & 0x7fffffffu;
            if (magnitude != 0u) {
              uint sign = bits & 0x80000000u;
              uint fraction = bits & 0x007fffffu;
              uint widened_exponent = exponent + 64u;
              if (exponent == 0u) {
                widened_exponent = 65u;
                while ((fraction & 0x00800000u) == 0u) {
                  fraction <<= 1u;
                  widened_exponent -= 1u;
                }
              }
              float widened = ucl::Reinterpret<uint, float>(
                  sign | (widened_exponent << 23u) | (fraction & 0x007fffffu));
              small[feature] += prob[lane] * widened;
            }
          } else {
            sum[feature] += prob[lane] * value[feature];
          }
        }
      }
    }
  }
  for (int feature = 0; feature < 4; ++feature) {
    uint bits = ucl::Reinterpret<float, uint>(small[feature]);
    uint sign = bits & 0x80000000u;
    uint exponent = (bits >> 23u) & 255u;
    uint fraction = bits & 0x007fffffu;
    if (exponent > 64u) {
      uint restored = sign | ((exponent - 64u) << 23u) | fraction;
      sum[feature] += ucl::Reinterpret<uint, float>(restored);
    } else if (exponent >= 57u && sum[feature] == 0.0f) {
      // Encode the BF16 subnormal directly, including ties-to-even.
      uint shift = 81u - exponent;
      uint significand = fraction | 0x00800000u;
      uint midpoint = 1u << (shift - 1u);
      uint truncated = significand >> shift;
      uint remainder = significand & ((1u << shift) - 1u);
      if (remainder > midpoint || (remainder == midpoint && (truncated & 1u) != 0u)) {
        truncated += 1u;
      }
      sum[feature] = ucl::Reinterpret<uint, float>(sign | (truncated << 16u));
    }
  }
)";
  }
  op->code_ += R"(
  args.dst.Write(sum, qpos, head, slice, 0);
}
)";
  builder.AddGpuOperation({probabilities, value}, output, std::move(op), "onnx_attention_values");
  return output;
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_attention(const int32_t geometry[16], const int32_t mask_shape[4],
                            char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) throw std::invalid_argument("ML Drift Attention requires a geometry descriptor");
    const int32_t batch = geometry[0], q_heads = geometry[1], kv_heads = geometry[2];
    const int32_t queries = geometry[3], keys = geometry[4], past = geometry[5];
    const int32_t depth = geometry[6], value_depth = geometry[7], flags = geometry[8];
    const float scale = std::bit_cast<float>(geometry[9]);
    const float softcap = std::bit_cast<float>(geometry[10]);
    const bool causal = (flags & 1) != 0, present = (flags & 2) != 0;
    const bool sequence_first = (flags & 4) != 0;
    const bool external_cache = (flags & 8) != 0;
    const bool contrib = (flags & 16) != 0, packed = (flags & 32) != 0;
    const int32_t window = geometry[13];
    if (batch <= 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 ||
        queries <= 0 || keys <= 0 || past < 0 || past > INT32_MAX - keys ||
        depth <= 0 || value_depth <= 0 || flags < 0 || flags > 63 ||
        (packed && (!contrib || queries != keys || !sequence_first)) ||
        (contrib && (!external_cache || geometry[12] < std::max(keys, past))) ||
        (window != -1 && window <= 0) ||
        (external_cache && !contrib && (past != 0 || present)) ||
        !(scale > 0.0f) || !std::isfinite(scale) || softcap < 0.0f || !std::isfinite(softcap)) {
      throw std::invalid_argument("ML Drift Attention has invalid head, cache, or scale geometry");
    }
    const int32_t capacity = contrib ? geometry[12] : keys + past;
    const int32_t scores[] = {batch, q_heads, queries, capacity};
    const int32_t total_k[] = {batch, kv_heads, capacity, depth};
    const int32_t total_v[] = {batch, kv_heads, capacity, value_depth};
    const int32_t q_dims[] = {batch, q_heads, queries, depth};
    const int32_t y_dims[] = {batch, q_heads, queries, value_depth};
    Channels(scores, 4);
    Channels(total_k, 4);
    Channels(total_v, 4);
    Channels(q_dims, 4);
    Channels(y_dims, 4);
    if (mask_shape) {
      Channels(mask_shape, 4);
      for (int i = 0; i < 4; ++i) {
        if (mask_shape[i] != 1 && mask_shape[i] != scores[i] &&
            !(i == 3 && mask_shape[i] < scores[i])) {
          throw std::invalid_argument("ML Drift Attention mask cannot broadcast to scores");
        }
      }
    }

    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto bind = [&](const BHWC &shape, DataType dtype = DataType::kFloat32) {
      const auto tensor = builder.AddTensor(shape, dtype);
      graph->inputs.push_back(tensor.id);
      graph->input_ports.push_back({shape, dtype});
      return tensor;
    };
    const auto bind_activation = [&](int32_t heads, int32_t seq, int32_t channels) {
      const BHWC flattened(1, batch * heads, seq, channels);
      if (sequence_first && seq > 1 && heads > 1) {
        const auto value = bind(BHWC(batch, seq, heads, channels));
        return builder.Reshape(builder.Transpose(value, BHWC(0, 2, 1, 3)), flattened);
      }
      return bind(flattened);
    };
    TensorHandle q, k, v;
    if (packed) {
      const int32_t width = q_heads * depth + kv_heads * depth + kv_heads * value_depth;
      const int32_t packed_dims[] = {batch, queries, 1, width};
      Channels(packed_dims, 4);
      const auto input = bind(BHWC(batch, queries, 1, width));
      const auto select = [&](int32_t offset, int32_t heads, int32_t channels) {
        const int32_t starts[] = {0, 0, 0, offset};
        const int32_t steps[] = {1, 1, 1, 1};
        const int32_t counts[] = {batch, queries, 1, heads * channels};
        const auto slice = LowerSlice(builder, input, starts, steps, counts);
        const auto split = builder.Reshape(slice, BHWC(batch, queries, heads, channels));
        return builder.Reshape(builder.Transpose(split, BHWC(0, 2, 1, 3)),
                               BHWC(1, batch * heads, queries, channels));
      };
      q = select(0, q_heads, depth);
      k = select(q_heads * depth, kv_heads, depth);
      v = select((q_heads + kv_heads) * depth, kv_heads, value_depth);
    } else {
      q = bind_activation(q_heads, queries, depth);
      k = bind_activation(kv_heads, keys, depth);
      v = bind_activation(kv_heads, keys, value_depth);
    }
    std::optional<TensorHandle> mask;
    if (mask_shape) mask = bind(BHWC(1, mask_shape[0] * mask_shape[1], mask_shape[2], mask_shape[3]));
    std::optional<TensorHandle> past_key, past_value;
    if (past > 0) {
      past_key = bind(BHWC(1, batch * kv_heads, past, depth));
      past_value = bind(BHWC(1, batch * kv_heads, past, value_depth));
    }
    std::optional<TensorHandle> lengths;
    if (external_cache) lengths = bind(BHWC(1, 1, 1, batch), DataType::kInt32);
    if (contrib) {
      k = AppendRaggedAttentionCache(builder, k, past_key ? &*past_key : nullptr,
                                     *lengths, capacity, kv_heads);
      v = AppendRaggedAttentionCache(builder, v, past_value ? &*past_value : nullptr,
                                     *lengths, capacity, kv_heads);
    } else if (past_key) {
      k = builder.Concat(*past_key, k, Axis::kWidth);
      v = builder.Concat(*past_value, v, Axis::kWidth);
    }
    const auto logits = AttentionScores(builder, q, k, mask ? &*mask : nullptr,
                                        lengths ? &*lengths : nullptr, q_heads, mask_shape,
                                        geometry[11] != 0, causal, past, scale, softcap, !contrib, window);
    const auto probabilities = AttentionSoftmax(builder, logits);
    auto output = AttentionValues(builder, probabilities, v);
    if (sequence_first && queries > 1 && q_heads > 1) {
      output = builder.Reshape(output, BHWC(batch, q_heads, queries, value_depth));
      output = builder.Transpose(output, BHWC(0, 2, 1, 3));
    }
    graph->outputs = {output.id};
    graph->output_ports = {{output.tensor_desc.GetBHWCShape()}};
    if (present) {
      if (past == 0 && !contrib) {
        const auto key = builder.AddTensor(k.tensor_desc.GetBHWCShape(), DataType::kFloat32);
        const auto value = builder.AddTensor(v.tensor_desc.GetBHWCShape(), DataType::kFloat32);
        builder.Copy(k, key);
        builder.Copy(v, value);
        k = key;
        v = value;
      }
      graph->outputs.push_back(k.id);
      graph->outputs.push_back(v.id);
      graph->output_ports.push_back({k.tensor_desc.GetBHWCShape()});
      graph->output_ports.push_back({v.tensor_desc.GetBHWCShape()});
    }
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Attention",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_multi_head_attention(const int32_t geometry[16], const int32_t mask_shape[4],
                                       char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) throw std::invalid_argument("ML Drift MultiHeadAttention requires geometry");
    const int batch = geometry[0], heads = geometry[1], queries = geometry[2];
    const int keys = geometry[3], past = geometry[4], depth = geometry[5];
    const int value_depth = geometry[6], outputs = geometry[7], flags = geometry[8];
    const float scale = std::bit_cast<float>(geometry[9]);
    const int padding_mode = geometry[10], padding_words = geometry[11];
    const float filter = std::bit_cast<float>(geometry[12]);
    if (batch <= 0 || heads <= 0 || queries <= 0 || keys <= 0 || past < 0 ||
        past > INT32_MAX - keys || depth <= 0 || value_depth <= 0 || outputs < 1 ||
        outputs > 15 || (outputs & 1) == 0 || flags < 0 || flags > 7 ||
        !std::isfinite(scale) || !(scale > 0.0f) || !std::isfinite(filter) ||
        padding_mode < 0 || padding_mode > 4 ||
        (padding_mode == 0 ? padding_words != 0 : (padding_words != 1 && padding_words != 2))) {
      throw std::invalid_argument("ML Drift MultiHeadAttention has invalid geometry, scale, or mask");
    }
    const int total = keys + past;
    const int32_t q_dims[] = {batch, heads, queries, depth};
    const int32_t k_dims[] = {batch, heads, total, depth};
    const int32_t v_dims[] = {batch, heads, total, value_depth};
    const int32_t y_dims[] = {batch, heads, queries, value_depth};
    const int32_t logits_dims[] = {batch, heads, queries, total};
    Channels(q_dims, 4);
    Channels(k_dims, 4);
    Channels(v_dims, 4);
    Channels(y_dims, 4);
    Channels(logits_dims, 4);
    if (mask_shape) {
      Channels(mask_shape, 4);
      if ((mask_shape[0] != 1 && mask_shape[0] != batch) ||
          (mask_shape[1] != 1 && mask_shape[1] != heads) ||
          mask_shape[2] != queries || mask_shape[3] != total) {
        throw std::invalid_argument("ML Drift MultiHeadAttention attention_bias has invalid shape");
      }
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto bind = [&](const BHWC &shape, DataType dtype = DataType::kFloat32) {
      const auto tensor = builder.AddTensor(shape, dtype);
      graph->inputs.push_back(tensor.id);
      graph->input_ports.push_back({shape, dtype});
      return tensor;
    };
    const bool pretransposed = (flags & 1) != 0;
    const auto query = bind(BHWC(batch, queries, 1, heads * depth));
    const auto key = bind(pretransposed ? BHWC(1, batch * heads, keys, depth)
                                        : BHWC(batch, keys, 1, heads * depth));
    const auto value = bind(pretransposed ? BHWC(1, batch * heads, keys, value_depth)
                                          : BHWC(batch, keys, 1, heads * value_depth));
    std::optional<TensorHandle> bias;
    if (flags & 2) {
      const int64_t width = int64_t{heads} * (2LL * depth + value_depth);
      if (width > INT32_MAX - 3) {
        throw std::invalid_argument("ML Drift MultiHeadAttention projection bias is too large");
      }
      bias = bind(BHWC(1, 1, 1, static_cast<int32_t>(width)));
    }
    const auto normalize = [&](TensorHandle input, int seq, int channels, int offset) {
      if (bias) {
        const int32_t starts[] = {0, 0, 0, offset};
        const int32_t steps[] = {1, 1, 1, 1};
        const int32_t counts[] = {1, 1, 1, heads * channels};
        const auto b = LowerSlice(builder, *bias, starts, steps, counts);
        input = builder.Add(input, b);
      }
      const auto split = builder.Reshape(input, BHWC(batch, seq, heads, channels));
      return builder.Reshape(builder.Transpose(split, BHWC(0, 2, 1, 3)),
                             BHWC(1, batch * heads, seq, channels));
    };
    const auto q = normalize(query, queries, depth, 0);
    auto k = pretransposed ? key : normalize(key, keys, depth, heads * depth);
    auto v = pretransposed ? value :
        normalize(value, keys, value_depth, bias ? 2 * heads * depth : 0);
    std::optional<AttentionPadding> padding;
    if (padding_mode) {
      const int32_t padding_dims[] = {
          padding_mode == 2 ? 1 : batch,
          padding_mode == 4 ? queries : 1,
          padding_mode >= 3 ? total : 1,
          padding_words,
      };
      int word_count = Channels(padding_dims, 4);
      if (padding_mode == 2) {
        const int64_t size = (3LL * batch + 2) * padding_words;
        if (size > INT32_MAX - 3) {
          throw std::invalid_argument("ML Drift MultiHeadAttention padding mask is too large");
        }
        word_count = static_cast<int>(size);
      }
      padding = AttentionPadding{
          bind(BHWC(1, 1, 1, word_count), DataType::kInt32), padding_mode, padding_words, filter};
    }
    std::optional<TensorHandle> mask;
    if (mask_shape) mask = bind(BHWC(1, mask_shape[0] * mask_shape[1], queries, total));
    if (past > 0) {
      const auto past_k = bind(BHWC(1, batch * heads, past, depth));
      const auto past_v = bind(BHWC(1, batch * heads, past, value_depth));
      k = builder.Concat(past_k, k, Axis::kWidth);
      v = builder.Concat(past_v, v, Axis::kWidth);
    }
    const auto logits = AttentionScores(builder, q, k, mask ? &*mask : nullptr, nullptr,
                                        heads, mask_shape, false, (flags & 4) && queries > 1,
                                        past, scale, 0.0f, false, -1,
                                        padding ? &*padding : nullptr, true);
    const auto probabilities = AttentionSoftmax(builder, logits);
    const auto joined = AttentionValues(builder, probabilities, v);
    const auto output = builder.Transpose(
        builder.Reshape(joined, BHWC(batch, heads, queries, value_depth)), BHWC(0, 2, 1, 3));
    const auto publish = [&](const TensorHandle &tensor) {
      graph->outputs.push_back(tensor.id);
      graph->output_ports.push_back({tensor.tensor_desc.GetBHWCShape()});
    };
    const auto publish_cache = [&](const TensorHandle &tensor) {
      if (past > 0 || !pretransposed) {
        publish(tensor);
      } else {
        const auto copy = builder.AddTensor(tensor.tensor_desc.GetBHWCShape(), DataType::kFloat32);
        builder.Copy(tensor, copy);
        publish(copy);
      }
    };
    publish(output);
    if (outputs & 2) publish_cache(k);
    if (outputs & 4) publish_cache(v);
    if (outputs & 8) publish(logits);

    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift MultiHeadAttention",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_packed_attention(const int32_t geometry[9], const int32_t *segments,
                                   const int32_t mask_shape[4], char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry || !segments) {
      throw std::invalid_argument("ML Drift PackedMultiHeadAttention requires geometry and sequence lengths");
    }
    const int tokens = geometry[0], heads = geometry[1], depth = geometry[2];
    const int value_depth = geometry[3], batch = geometry[4], padded = geometry[5];
    const int flags = geometry[6], storage = geometry[8];
    const float scale = std::bit_cast<float>(geometry[7]);
    const bool bfloat = storage == 2;
    const bool packed = (flags & 1) != 0, has_bias = (flags & 2) != 0;
    if (tokens <= 0 || heads <= 0 || depth <= 0 || value_depth <= 0 ||
        batch <= 0 || padded <= 0 || flags < 0 || flags > 3 || storage < 0 || storage > 2 ||
        (packed && value_depth != depth) || !std::isfinite(scale) || scale <= 0) {
      throw std::invalid_argument("ML Drift PackedMultiHeadAttention geometry or scale is invalid");
    }
    int64_t sum = 0;
    for (int n = 0; n < batch; ++n) {
      const int length = segments[n];
      if (length < 0 || length > padded) {
        throw std::invalid_argument("ML Drift PackedMultiHeadAttention segment exceeds the padded sequence length");
      }
      if (length != 0) {
        const int32_t scores[] = {heads, length, length};
        Channels(scores, 3);
      }
      sum += length;
    }
    if (sum != tokens) {
      throw std::invalid_argument("ML Drift PackedMultiHeadAttention segment lengths must cover every packed token");
    }
    const int32_t q_dims[] = {tokens, heads, depth};
    const int32_t v_dims[] = {tokens, heads, value_depth};
    Channels(q_dims, 3);
    Channels(v_dims, 3);
    if (mask_shape) {
      Channels(mask_shape, 4);
      if ((mask_shape[0] != 1 && mask_shape[0] != batch) ||
          (mask_shape[1] != 1 && mask_shape[1] != heads) ||
          mask_shape[2] != padded || mask_shape[3] != padded) {
        throw std::invalid_argument("ML Drift PackedMultiHeadAttention attention_bias has invalid shape");
      }
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto bind = [&](const BHWC &shape) {
      const int32_t dims[] = {shape.b, shape.h, shape.w, shape.c};
      const int count = Channels(dims, 4);
      const BHWC port_shape = storage ? BHWC(1, 1, 1, (count + 1) / 2) : shape;
      const auto dtype = storage ? DataType::kInt32 : DataType::kFloat32;
      const auto port = builder.AddTensor(port_shape, dtype);
      graph->inputs.push_back(port.id);
      graph->input_ports.push_back({port_shape, dtype});
      return storage ? builder.Reshape(UnpackFloat16Words(builder, port, count, bfloat), shape) : port;
    };
    const int32_t q_hidden = heads * depth, v_hidden = heads * value_depth;
    const int32_t strides[] = {1, 1, 1, 1};
    TensorHandle q, k, v;
    if (packed) {
      const auto input = bind(BHWC(tokens, heads, 3, depth));
      const auto project = [&](int plane) {
        const int32_t starts[] = {0, 0, plane, 0};
        const int32_t counts[] = {tokens, heads, 1, depth};
        return builder.Reshape(LowerSlice(builder, input, starts, strides, counts),
                               BHWC(1, 1, tokens, q_hidden));
      };
      q = project(0);
      k = project(1);
      v = project(2);
    } else {
      q = bind(BHWC(1, 1, tokens, q_hidden));
      k = bind(BHWC(1, 1, tokens, q_hidden));
      v = bind(BHWC(1, 1, tokens, v_hidden));
    }
    if (has_bias) {
      const int64_t bias_width = 2LL * q_hidden + v_hidden;
      if (bias_width > INT32_MAX - 3) {
        throw std::invalid_argument("ML Drift PackedMultiHeadAttention projection bias exceeds GPU limits");
      }
      const auto bias = bind(BHWC(1, 1, 1, static_cast<int32_t>(bias_width)));
      const auto add_bias = [&](const TensorHandle &input, int begin, int width) {
        const int32_t starts[] = {0, 0, 0, begin};
        const int32_t counts[] = {1, 1, 1, width};
        return builder.Add(input, LowerSlice(builder, bias, starts, strides, counts));
      };
      q = add_bias(q, 0, q_hidden);
      k = add_bias(k, q_hidden, q_hidden);
      v = add_bias(v, 2 * q_hidden, v_hidden);
    }
    std::optional<TensorHandle> mask;
    if (mask_shape) mask = bind(BHWC(1, mask_shape[0] * mask_shape[1], padded, padded));

    std::vector<TensorHandle> parts;
    int start = 0;
    for (int n = 0; n < batch; ++n) {
      const int length = segments[n];
      if (length == 0) continue;
      const auto split = [&](const TensorHandle &input, int channels) {
        auto rows = input;
        if (length != tokens) {
          const int32_t starts[] = {0, 0, start, 0};
          const int32_t counts[] = {1, 1, length, heads * channels};
          rows = LowerSlice(builder, input, starts, strides, counts);
        }
        const auto sequence_first = builder.Reshape(rows, BHWC(1, length, heads, channels));
        return builder.Transpose(sequence_first, BHWC(0, 2, 1, 3));
      };
      const auto qr = split(q, depth), kr = split(k, depth), vr = split(v, value_depth);
      std::optional<TensorHandle> segment_bias;
      const int32_t mask_heads = mask_shape ? mask_shape[1] : 1;
      const int32_t local_shape[] = {1, mask_heads, length, length};
      if (mask) {
        const int32_t starts[] = {0, mask_shape[0] == 1 ? 0 : n * mask_heads, 0, 0};
        segment_bias = LowerSlice(builder, *mask, starts, strides, local_shape);
      }
      const auto scores = AttentionScores(builder, qr, kr, segment_bias ? &*segment_bias : nullptr,
                                          nullptr, heads, local_shape, false, false, 0,
                                          scale, 0.0f, false, -1, nullptr, false, bfloat);
      const auto values = AttentionValues(builder, AttentionSoftmax(builder, scores), vr, bfloat);
      const auto rows = builder.Transpose(values, BHWC(0, 2, 1, 3));
      parts.push_back(builder.Reshape(rows, BHWC(1, 1, length, v_hidden)));
      start += length;
    }
    auto output = parts.size() == 1 ? parts.front() : builder.Concat(parts, Axis::kWidth);
    if (storage) {
      const int count = Channels(v_dims, 3);
      output = PackFloat16Words(builder, builder.Reshape(output, BHWC(1, 1, 1, count)), count, bfloat);
    }
    graph->outputs = {output.id};
    graph->output_ports = {{output.tensor_desc.GetBHWCShape(), output.tensor_desc.GetDataType()}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift PackedMultiHeadAttention",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

namespace {

// Layout is a contiguous array of rows, with two logical 16-bit entries per
// transport word. Read/write per half-lane so odd row widths preserve the
// neighboring row and untouched NaN/sign bits.
ml_drift::TensorHandle CopyPagedCacheRows(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &base,
    const ml_drift::TensorHandle &row_map, int width, int base_rows,
    int result_rows, int map_start, const ml_drift::TensorHandle *updates = nullptr,
    int update_rows = 0) {
  using namespace ml_drift;
  const int32_t extents[] = {result_rows, width};
  const int count = Channels(extents, 2);
  const BHWC packed(1, 1, 1, (count + 1) / 2);
  const auto output = builder.AddTensor(packed, DataType::kInt32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("base", base.tensor_desc);
  op->AddSrcTensor("rows", row_map.tensor_desc);
  if (updates) op->AddSrcTensor("updates", updates->tensor_desc);
  op->AddDstTensor("dst", output.tensor_desc);
  op->args_.AddInt("width", width);
  op->args_.AddInt("elements", count);
  op->args_.AddInt("base_rows", base_rows);
  op->args_.AddInt("map_start", map_start);
  if (updates) op->args_.AddInt("update_rows", update_rows);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.dst.Slices()) return;
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.dst.Channels()) continue;
    uint cache_word = 0u;
    for (int part = 0; part < 2; ++part) {
      int index = word * 2 + part;
      if (index >= args.elements) continue;
      int row = index / args.width;
      int feature = index % args.width;
      int map_row = args.map_start + row;
      int selected = args.rows.Read(0, 0, map_row / 4, 0)[map_row % 4];
      uint bits = 0u;
)";
  if (updates) {
    op->code_ += R"(
      if (selected >= 0 && selected < args.update_rows) {
        int src_index = selected * args.width + feature;
        int source_word = src_index / 2;
        int source = args.updates.Read(0, 0, source_word / 4, 0)[source_word % 4];
        bits = ucl::Reinterpret<int, uint>(source) >> ucl::Convert<uint>(16 * (src_index % 2));
      } else {
        int source = args.base.Read(0, 0, slice, 0)[lane];
        bits = ucl::Reinterpret<int, uint>(source) >> ucl::Convert<uint>(16 * part);
      }
)";
  } else {
    op->code_ += R"(
      if (selected >= 0 && selected < args.base_rows) {
        int src_index = selected * args.width + feature;
        int source_word = src_index / 2;
        int source = args.base.Read(0, 0, source_word / 4, 0)[source_word % 4];
        bits = ucl::Reinterpret<int, uint>(source) >> ucl::Convert<uint>(16 * (src_index % 2));
      }
)";
  }
  op->code_ += R"(
      cache_word |= (bits & 0xffffu) << ucl::Convert<uint>(16 * part);
    }
    result[lane] = ucl::Reinterpret<uint, int>(cache_word);
  }
  args.dst.Write(result, 0, 0, slice, 0);
}
)";
  std::vector<TensorHandle> inputs{base, row_map};
  if (updates) inputs.push_back(*updates);
  builder.AddGpuOperation(inputs, output, std::move(op), "onnx_paged_cache_rows");
  return output;
}

ml_drift::TensorHandle ApplyPagedRotary(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source,
    const ml_drift::TensorHandle &cos, const ml_drift::TensorHandle &sin,
    const ml_drift::TensorHandle &positions, int heads, int depth,
    int offset, int half, bool interleaved) {
  using namespace ml_drift;
  const auto shape = source.tensor_desc.GetBHWCShape();
  const auto output = builder.AddTensor(shape, DataType::kFloat32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("src", source.tensor_desc);
  op->AddSrcTensor("cosine", cos.tensor_desc);
  op->AddSrcTensor("sine", sin.tensor_desc);
  op->AddSrcTensor("positions", positions.tensor_desc);
  op->AddDstTensor("dst", output.tensor_desc);
  op->args_.AddInt("depth", depth);
  op->args_.AddInt("heads", heads);
  op->args_.AddInt("offset", offset);
  op->args_.AddInt("half", half);
  op->args_.AddInt("interleaved", interleaved);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.dst.Slices()) return;
  float4 result = args.src.Read(0, 0, slice, 0);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int channel = index % args.depth - args.offset;
    if (channel < 0 || channel >= 2 * args.half) continue;
    int token = index / args.depth / args.heads;
    int position = args.positions.Read(0, 0, token / 4, 0)[token % 4];
    bool upper = channel >= args.half;
    int pair = channel % args.half;
    int adjacent = channel + args.half;
    if (upper) adjacent = channel - args.half;
    if (args.interleaved != 0) {
      upper = (channel % 2) != 0;
      pair = channel / 2;
      adjacent = channel ^ 1;
    }
    int partner = index - channel + adjacent;
    int angle = position * args.half + pair;
    float other = args.src.Read(0, 0, partner / 4, 0)[partner % 4];
    float c = args.cosine.Read(0, 0, angle / 4, 0)[angle % 4];
    float s = args.sine.Read(0, 0, angle / 4, 0)[angle % 4];
    if (!upper) other = -other;
    result[lane] = result[lane] * c + other * s;
  }
  args.dst.Write(result, 0, 0, slice, 0);
}
)";
  builder.AddGpuOperation({source, cos, sin, positions}, output, std::move(op),
                          "onnx_paged_rotary");
  return output;
}

} // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile_paged_attention_stage(const int32_t geometry[19],
                                        const int32_t *sequence_lengths,
                                        const int32_t *prior_lengths,
                                        char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry || !sequence_lengths || !prior_lengths) {
      throw std::invalid_argument("ML Drift PagedAttention requires geometry and sequence descriptors");
    }
    const int tokens = geometry[0], sequences = geometry[1], heads = geometry[2];
    const int kv_heads = geometry[3], depth = geometry[4], value_depth = geometry[5];
    const int blocks = geometry[6], block_size = geometry[7], storage = geometry[8];
    const float scale = std::bit_cast<float>(geometry[9]);
    const int latent = geometry[10];
    const int rotary_rows = geometry[11], half = geometry[12], offset = geometry[13];
    const int interleaved = geometry[14], has_sink = geometry[15];
    const float norm_epsilon = std::bit_cast<float>(geometry[16]);
    const int window = geometry[17];
    const float softcap = std::bit_cast<float>(geometry[18]);
    if (tokens <= 0 || sequences <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 ||
        depth <= 0 || value_depth <= 0 || blocks <= 0 || block_size <= 0 ||
        (storage != 1 && storage != 2) || scale <= 0.0f || !std::isfinite(scale) ||
        (latent != 0 && latent != 1) || (latent && (kv_heads != 1 || value_depth > depth)) ||
        (has_sink != 0 && has_sink != 1) || norm_epsilon < 0 || !std::isfinite(norm_epsilon) ||
        (window != -1 && window <= 0) || softcap < 0 || !std::isfinite(softcap) ||
        rotary_rows < 0 || (rotary_rows != 0 &&
          (half <= 0 || offset < 0 || offset > depth || half > (depth - offset) / 2 ||
           (interleaved != 0 && interleaved != 1)))) {
      throw std::invalid_argument("ML Drift PagedAttention matrix, cache or storage geometry is invalid");
    }
    const bool bfloat = storage == 2;
    const int slot_dims[] = {blocks, block_size};
    const int slots = Channels(slot_dims, 2);
    int64_t query_total = 0, active_total = 0;
    for (int b = 0; b < sequences; ++b) {
      const int q = sequence_lengths[b], past = prior_lengths[b];
      if (q < 0 || past < 0 || past > slots || q > slots - past || (q == 0 && past != 0)) {
        throw std::invalid_argument("ML Drift PagedAttention segment length exceeds the cache");
      }
      query_total += q;
      active_total += past + q;
      if (q != 0) {
        const int32_t dims[] = {heads, q, past + q};
        Channels(dims, 3);
      }
    }
    if (query_total != tokens || active_total > INT32_MAX - 3) {
      throw std::invalid_argument("ML Drift PagedAttention sequence lengths must cover all packed rows");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto bind = [&](int words) {
      const BHWC shape(1, 1, 1, words);
      const auto tensor = builder.AddTensor(shape, DataType::kInt32);
      graph->inputs.push_back(tensor.id);
      graph->input_ports.push_back({shape, DataType::kInt32});
      return tensor;
    };
    const auto row_elements = [&](int rows, int count_heads, int head_size) {
      const int32_t dims[] = {rows, count_heads, head_size};
      return Channels(dims, 3);
    };
    const auto q_port = bind((row_elements(tokens, heads, depth) + 1) / 2);
    const auto k_port = bind((row_elements(tokens, kv_heads, depth) + 1) / 2);
    const auto v_port = latent ? std::nullopt : std::optional(
        bind((row_elements(tokens, kv_heads, value_depth) + 1) / 2));
    const auto k_cache = bind((row_elements(slots, kv_heads, depth) + 1) / 2);
    const auto v_cache = latent ? std::nullopt : std::optional(
        bind((row_elements(slots, kv_heads, value_depth) + 1) / 2));
    std::optional<TensorHandle> cos, sin;
    int angle_count = 0;
    if (rotary_rows) {
      const int32_t shape[] = {rotary_rows, half};
      angle_count = Channels(shape, 2);
      cos = bind((angle_count - 1) / 2 + 1);
      sin = bind((angle_count - 1) / 2 + 1);
    }
    std::optional<TensorHandle> sink, q_norm, k_norm;
    if (has_sink) sink = bind((heads - 1) / 2 + 1);
    if (norm_epsilon > 0) {
      q_norm = bind((depth - 1) / 2 + 1);
      k_norm = bind((depth - 1) / 2 + 1);
    }
    const auto write = bind(slots);
    const auto read = bind(static_cast<int>(active_total));
    std::optional<TensorHandle> positions;
    if (rotary_rows) positions = bind(tokens);

    const int q_count = row_elements(tokens, heads, depth);
    const int k_count = row_elements(tokens, kv_heads, depth);
    auto query = UnpackFloat16Words(builder, q_port, q_count, bfloat);
    auto key = k_port;
    if (rotary_rows || q_norm) {
      auto key_float = UnpackFloat16Words(builder, k_port, k_count, bfloat);
      if (q_norm) {
        const auto normalize = [&](const TensorHandle &flat, int count, const TensorHandle &weights) {
          auto rows = builder.Reshape(flat, BHWC(1, 1, count / depth, depth));
          auto scale = UnpackFloat16Words(builder, weights, depth, bfloat);
          rows = builder.Elementwise(builder.RMSNormalization(rows, norm_epsilon), scale,
                                     OperationType::kMul);
          return builder.Reshape(rows, BHWC(1, 1, 1, count));
        };
        query = normalize(query, q_count, *q_norm);
        key_float = normalize(key_float, k_count, *k_norm);
      }
      if (rotary_rows) {
        const auto c = UnpackFloat16Words(builder, *cos, angle_count, bfloat);
        const auto s = UnpackFloat16Words(builder, *sin, angle_count, bfloat);
        query = ApplyPagedRotary(builder, query, c, s, *positions, heads, depth,
                                offset, half, interleaved != 0);
        key_float = ApplyPagedRotary(builder, key_float, c, s, *positions, kv_heads, depth,
                                    offset, half, interleaved != 0);
      }
      key = PackFloat16Words(builder, key_float, k_count, bfloat, q_norm ? nullptr : &k_port,
                             depth, 2 * half, offset);
    }
    if (sink) sink = UnpackFloat16Words(builder, *sink, heads, bfloat);
    const auto next_k = CopyPagedCacheRows(builder, k_cache, write, kv_heads * depth,
                                          slots, slots, 0, &key, tokens);
    const auto next_v = latent ? std::nullopt : std::optional(CopyPagedCacheRows(
        builder, *v_cache, write, kv_heads * value_depth, slots, slots, 0, &*v_port, tokens));

    const auto unpack_rows = [&](const TensorHandle &packed, int rows, int count_heads, int head_size) {
      const auto flat = UnpackFloat16Words(builder, packed, row_elements(rows, count_heads, head_size), bfloat);
      return builder.Reshape(flat, BHWC(1, 1, rows, count_heads * head_size));
    };
    const auto q_all = builder.Reshape(query, BHWC(1, 1, tokens, heads * depth));
    const int32_t strides[] = {1, 1, 1, 1};
    const auto heads_first = [&](const TensorHandle &matrix, int start, int rows, int count_heads, int head_size) {
      auto sliced = matrix;
      if (start != 0 || matrix.tensor_desc.GetBHWCShape().w != rows) {
        const int32_t begins[] = {0, 0, start, 0};
        const int32_t counts[] = {1, 1, rows, count_heads * head_size};
        sliced = LowerSlice(builder, matrix, begins, strides, counts);
      }
      return builder.Transpose(builder.Reshape(sliced, BHWC(1, rows, count_heads, head_size)),
                               BHWC(0, 2, 1, 3));
    };

    int query_start = 0, read_start = 0;
    std::vector<TensorHandle> parts;
    for (int b = 0; b < sequences; ++b) {
      const int q = sequence_lengths[b], past = prior_lengths[b];
      if (q == 0) continue;
      const auto qr = heads_first(q_all, query_start, q, heads, depth);
      const int total = past + q;
      // Read from the staged pages after all writes. A token with a
      // suppressed write still sees the preexisting contents of its page.
      const auto collect_cache = [&](const TensorHandle &cache, int head_size) {
        const auto packed = CopyPagedCacheRows(builder, cache, read, kv_heads * head_size,
                                               slots, total, read_start);
        return heads_first(unpack_rows(packed, total, kv_heads, head_size),
                           0, total, kv_heads, head_size);
      };
      const auto kr = collect_cache(next_k, depth);
      const auto vr = [&]() {
        if (next_v) return collect_cache(*next_v, value_depth);
        if (value_depth == depth) return kr;
        const int32_t begins[] = {0, 0, 0, 0};
        const int32_t counts[] = {1, kv_heads, total, value_depth};
        return LowerSlice(builder, kr, begins, strides, counts);
      }();
      const auto scores = AttentionScores(builder, qr, kr, nullptr, nullptr,
                                          heads, nullptr, false, true, past, scale,
                                          softcap, false, window, nullptr, false, bfloat);
      const auto result = AttentionValues(
          builder, AttentionSoftmax(builder, scores, sink ? &*sink : nullptr), vr, bfloat);
      const auto rows = builder.Transpose(result, BHWC(0, 2, 1, 3));
      parts.push_back(builder.Reshape(rows, BHWC(1, 1, q, heads * value_depth)));
      query_start += q;
      read_start += total;
    }
    const auto rows = parts.size() == 1 ? parts.front() : builder.Concat(parts, Axis::kWidth);
    const int result_count = row_elements(tokens, heads, value_depth);
    const auto y = PackFloat16Words(builder, builder.Reshape(rows, BHWC(1, 1, 1, result_count)),
                                    result_count, bfloat);
    const auto add_output = [&](const TensorHandle &output) {
      graph->outputs.push_back(output.id);
      graph->output_ports.push_back({output.tensor_desc.GetBHWCShape(), DataType::kInt32});
    };
    add_output(y);
    add_output(next_k);
    if (next_v) add_output(*next_v);
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift PagedAttention cache stage",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_expand(const int32_t *input, const int32_t *output,
                         char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!input || !output) {
      throw std::invalid_argument("ML Drift Expand requires two shapes");
    }
    Channels(input, 4);
    Channels(output, 4);
    for (int axis = 0; axis < 4; ++axis) {
      if (input[axis] != 1 && input[axis] != output[axis]) {
        throw std::invalid_argument("ML Drift Expand cannot broadcast this dimension");
      }
    }
    const BHWC input_shape(input[0], input[1], input[2], input[3]);
    const BHWC output_shape(output[0], output[1], output[2], output[3]);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto source = builder.AddTensor(input_shape, DataType::kFloat32);
    const auto result = builder.Tile(source, output_shape);
    graph->inputs = {source.id};
    graph->outputs = {result.id};
    graph->input_ports = {{input_shape}};
    graph->output_ports = {{output_shape}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Expand",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_reverse_sequence(int32_t batch, int32_t time, int32_t words,
                                    uint32_t batch_first, char *error,
                                    size_t error_size) {
  try {
    using namespace ml_drift;
    const int32_t dims[] = {batch, time, words};
    Channels(dims, 3);
    if (batch_first > 1) {
      throw std::invalid_argument("ML Drift ReverseSequence requires batch order 0 or 1");
    }
    const BHWC shape(1, 1, batch * time, words);
    const BHWC lengths_shape(1, 1, batch, 1);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto input = builder.AddTensor(shape, DataType::kInt32);
    const auto lengths = builder.AddTensor(lengths_shape, DataType::kInt32);
    const auto output = builder.AddTensor(shape, DataType::kInt32);
    auto op = std::make_unique<GPUOperation>();
    op->AddSrcTensor("input", input.tensor_desc);
    op->AddSrcTensor("lengths", lengths.tensor_desc);
    op->AddDstTensor("output", output.tensor_desc);
    op->args_.AddInt("batch_count", batch);
    op->args_.AddInt("time_count", time);
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int block = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (block >= args.output.Width() || slice >= args.output.Slices()) {
    return;
  }
)";
    op->code_ += batch_first ? R"(
  int b = block / args.time_count;
  int t = block % args.time_count;
)" : R"(
  int b = block % args.batch_count;
  int t = block / args.batch_count;
)";
    op->code_ += R"(
  int length = args.lengths.Read(b, 0, 0).x;
  int src_time = t;
  if (t < length) {
    src_time = length - 1 - t;
  }
)";
    op->code_ += batch_first ? "  int src = b * args.time_count + src_time;\n"
                             : "  int src = src_time * args.batch_count + b;\n";
    op->code_ += R"(
  args.output.Write(args.input.Read(src, 0, slice), block, 0, slice);
}
)";
    builder.AddGpuOperation({input, lengths}, output, std::move(op),
                            "onnx_reverse_sequence");
    graph->inputs = {input.id, lengths.id};
    graph->outputs = {output.id};
    graph->input_ports = {{shape, DataType::kInt32}, {lengths_shape, DataType::kInt32}};
    graph->output_ports = {{shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift ReverseSequence",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_trilu_v2(int32_t matrices, int32_t rows, int32_t columns,
                            uint32_t element_bytes, uint32_t upper, char *error,
                            size_t error_size) {
  try {
    using namespace ml_drift;
    constexpr int limit = std::numeric_limits<int>::max() - 3;
    if (matrices <= 0 || rows <= 0 || columns <= 0 ||
        matrices > limit / rows || int64_t(matrices) * rows > limit / columns) {
      throw std::invalid_argument(
          "ML Drift Trilu requires nonempty matrices with representable dimensions; use a smaller tensor");
    }
    const int elements = matrices * rows * columns;
    if (upper > 1 || (element_bytes != 1 && element_bytes != 2 &&
                      element_bytes != 4 && element_bytes != 8 &&
                      element_bytes != 16)) {
      throw std::invalid_argument(
          "ML Drift Trilu requires upper 0 or 1 and element width 1, 2, 4, 8, or 16 bytes");
    }
    const int64_t words = (int64_t(elements) * element_bytes + 3) / 4;
    if (words > std::numeric_limits<int>::max() - 3) {
      throw std::invalid_argument("ML Drift Trilu exceeds backend word capacity; use a smaller tensor");
    }
    const BHWC shape = element_bytes == 4
                           ? BHWC(1, 1, matrices * rows, columns)
                           : BHWC(1, 1, 1, static_cast<int>(words));
    const BHWC scalar_shape(1, 1, 1, 1);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    // A mask only selects or zeros words. INT32 storage avoids changing NaN
    // payloads, negative zero, or subnormal inputs on any device.
    const auto input = builder.AddTensor(shape, DataType::kInt32);
    const auto diagonal = builder.AddTensor(scalar_shape, DataType::kInt32);
    const auto output = builder.AddTensor(shape, DataType::kInt32);
    auto op = std::make_unique<GPUOperation>();
    op->AddSrcTensor("input", input.tensor_desc);
    op->AddSrcTensor("diagonal", diagonal.tensor_desc);
    op->AddDstTensor("output", output.tensor_desc);
    op->args_.AddInt("matrix_rows", rows);
    op->args_.AddInt("upper", upper);
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    if (element_bytes == 4) {
      op->code_ = R"(
MAIN_FUNCTION($0) {
  int matrix_row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (matrix_row >= args.output.Width() || slice >= args.output.Slices()) {
    return;
  }
  int row = matrix_row % args.matrix_rows;
  int k = args.diagonal.Read(0, 0, 0).x;
  int difference = slice * 4 - row;
  int4 words = args.input.Read(matrix_row, 0, slice);
  bool upper = args.upper != 0;
  if ((upper && difference < k) || (!upper && difference > k)) {
    words.x = 0;
  }
  if ((upper && difference + 1 < k) || (!upper && difference + 1 > k)) {
    words.y = 0;
  }
  if ((upper && difference + 2 < k) || (!upper && difference + 2 > k)) {
    words.z = 0;
  }
  if ((upper && difference + 3 < k) || (!upper && difference + 3 > k)) {
    words.w = 0;
  }
  args.output.Write(words, matrix_row, 0, slice);
}
)";
    } else {
      op->args_.AddInt("matrix_columns", columns);
      op->args_.AddInt("elements", elements);
      op->args_.AddInt("elements_per_word", element_bytes < 4 ? 4 / element_bytes : 1);
      op->args_.AddInt("words_per_element", element_bytes > 4 ? element_bytes / 4 : 1);
      op->args_.AddInt("element_bits", element_bytes < 4 ? element_bytes * 8 : 32);
      op->code_ = R"(
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int4 in_words = args.input.Read(0, 0, slice);
  int4 out_words = args.output::zero_value;
  int k = args.diagonal.Read(0, 0, 0).x;
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    uint mask = 0u;
    for (int part = 0; part < args.elements_per_word; ++part) {
      int element = (word / args.words_per_element) * args.elements_per_word + part;
      if (element >= args.elements) continue;
      int row = (element / args.matrix_columns) % args.matrix_rows;
      int column = element % args.matrix_columns;
      int difference = column - row;
      bool keep = args.upper != 0 ? difference >= k : difference <= k;
      if (keep) {
        if (args.element_bits == 32) {
          mask = 0xffffffffu;
        } else {
          uint bits = ucl::Convert<uint>(args.element_bits);
          uint shift = ucl::Convert<uint>(part * args.element_bits);
          mask |= ((1u << bits) - 1u) << shift;
        }
      }
    }
    uint bits = ucl::Reinterpret<int, uint>(in_words[lane]);
    out_words[lane] = ucl::Reinterpret<uint, int>(bits & mask);
  }
  args.output.Write(out_words, 0, 0, slice);
}
)";
    }
    builder.AddGpuOperation(std::vector<TensorHandle>{input, diagonal}, output,
                            std::move(op), "onnx_trilu");
    graph->inputs = {input.id, diagonal.id};
    graph->outputs = {output.id};
    graph->input_ports = {{shape, DataType::kInt32}, {scalar_shape, DataType::kInt32}};
    graph->output_ports = {{shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Trilu",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_slice(const int32_t *input, const int32_t *starts,
                        const int32_t *strides, const int32_t *counts,
                        char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!input || !starts || !strides || !counts) {
      throw std::invalid_argument("ML Drift Slice requires input shape, starts, strides and counts");
    }
    Channels(input, 4);
    Channels(counts, 4);
    const BHWC input_shape(input[0], input[1], input[2], input[3]);
    const BHWC output_shape(counts[0], counts[1], counts[2], counts[3]);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto source = builder.AddTensor(input_shape, DataType::kFloat32);
    const auto result = LowerSlice(builder, source, starts, strides, counts);

    graph->inputs = {source.id};
    graph->outputs = {result.id};
    graph->input_ports = {{input_shape}};
    graph->output_ports = {{output_shape}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Slice",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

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

extern "C" NxrtDriftGraph *
nxrt_drift_compile_i64_to_f32(int32_t elements, char *error,
                             size_t error_size) {
  try {
    using namespace ml_drift;
    if (elements <= 0 || elements > (std::numeric_limits<int32_t>::max() - 3) / 4) {
      throw std::invalid_argument("ML Drift Cast input count is out of range");
    }
    const BHWC input_shape(1, 1, elements, 2);
    const BHWC output_shape(1, 1, elements, 1);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto source = builder.AddTensor(input_shape, DataType::kInt32);
    const auto output = LowerI64ToF32(builder, source);
    graph->inputs = {source.id};
    graph->outputs = {output.id};
    graph->input_ports = {{input_shape, DataType::kInt32}};
    graph->output_ports = {{output_shape}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Cast",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

namespace {

ml_drift::TensorHandle Binarize(ml_drift::GpuModelBuilder &builder,
                             const ml_drift::TensorHandle &source,
                             int storage, int mode, int low, int high) {
  using namespace ml_drift;
  const auto output = builder.AddTensor(source.tensor_desc.GetBHWCShape(),
                                        source.tensor_desc.GetDataType());
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("source", source.tensor_desc);
  op->AddDstTensor("output", output.tensor_desc);
  op->args_.AddInt("low", low);
  op->args_.AddInt("high", high);
  op->args_.AddInt("mode", mode);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || slice >= args.output.Slices()) return;
  args.source::type values = args.source.Read(x, 0, slice);
  args.output::type result = args.output::zero_value;
)";
  if (storage == 2) {
    op->code_ += R"(
  uint value = ucl::Reinterpret<int, uint>(values.x);
  uint threshold = ucl::Reinterpret<int, uint>(args.low);
  bool greater = values.y > args.high || (values.y == args.high && value > threshold);
  result.x = args.mode > 0 || (args.mode == 0 && greater) ? 1 : 0;
)";
  } else if (storage == 1) {
    op->code_ += R"(
  for (int lane = 0; lane < 4; ++lane) {
    result[lane] = args.mode > 0 || (args.mode == 0 && values[lane] > args.low) ? 1 : 0;
  }
)";
  } else {
    op->code_ += R"(
  float threshold = ucl::Reinterpret<int, float>(args.low);
  for (int lane = 0; lane < 4; ++lane) {
    result[lane] = values[lane] > threshold ? 1.0f : 0.0f;
  }
)";
  }
  op->code_ += R"(
  args.output.Write(result, x, 0, slice);
}
)";
  builder.AddGpuOperation({source}, output, std::move(op), "onnx_ml_binarizer");
  return output;
}

ml_drift::TensorHandle Impute(ml_drift::GpuModelBuilder &builder,
                            const ml_drift::TensorHandle &source, const int32_t *geometry,
                            const int32_t *replacements) {
  using namespace ml_drift;
  const int storage = geometry[1], features = geometry[3], count = geometry[7];
  const BHWC shape = source.tensor_desc.GetBHWCShape();
  const BHWC replacement_shape(1, 1, storage == 2 ? count : 1, storage == 2 ? 2 : count);
  TensorDescriptor replacement_descriptor(DataType::kInt32, TensorStorageType::kBuffer, Layout::kHWC);
  replacement_descriptor.SetBHWCShape(replacement_shape);
  replacement_descriptor.UploadData(replacements);
  const auto values = builder.AddConstantTensor(std::move(replacement_descriptor));
  const auto output = builder.AddTensor(shape, DataType::kInt32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("source", source.tensor_desc);
  op->AddSrcTensor("values", values.tensor_desc);
  op->AddDstTensor("output", output.tensor_desc);
  op->args_.AddInt("features", features);
  op->args_.AddInt("scalar", count == 1);
  op->args_.AddInt("sentinel_low", geometry[5]);
  op->args_.AddInt("sentinel_high", geometry[6]);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || slice >= args.output.Slices()) return;
  int4 result = args.source.Read(x, 0, slice, 0);
)";
  if (storage == 2) {
    op->code_ += R"(
  if (result.x == args.sentinel_low && result.y == args.sentinel_high) {
    int feature = args.scalar != 0 ? 0 : x % args.features;
    result = args.values.Read(feature, 0, 0, 0);
  }
)";
  } else {
    op->code_ += R"(
  int feature_slice = args.scalar != 0 ? 0 : slice;
  int4 replacement = args.values.Read(0, 0, feature_slice, 0);
  for (int lane = 0; lane < 4; ++lane) {
    bool replace = result[lane] == args.sentinel_low;
)";
    if (storage == 0) {
      // Compare zero signs as equal and match all NaN payloads only for a NaN sentinel.
      op->code_ += R"(
    uint bits = ucl::Reinterpret<int, uint>(result[lane]) & 0x7fffffffu;
    uint sentinel = ucl::Reinterpret<int, uint>(args.sentinel_low) & 0x7fffffffu;
    if (sentinel == 0u) {
      replace = bits == 0u;
    } else if (sentinel > 0x7f800000u) {
      replace = bits > 0x7f800000u;
    }
)";
    }
    op->code_ += R"(
    if (replace) {
      int index = args.scalar != 0 ? 0 : lane;
      result[lane] = replacement[index];
    }
  }
)";
  }
  op->code_ += R"(
  args.output.Write(result, x, 0, slice, 0);
}
)";
  builder.AddGpuOperation({source, values}, output, std::move(op), "onnx_ml_imputer");
  return output;
}

} // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile_numeric_cast(int32_t elements, int32_t from, int32_t to,
                                char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    constexpr int kFloat = 1, kInt32 = 6, kFloat16 = 10, kBFloat16 = 16;
    const bool unpack = (from == kFloat16 || from == kBFloat16) && to == kFloat;
    const bool pack = from == kFloat && (to == kFloat16 || to == kBFloat16);
    const bool int_to_float = from == kInt32 && to == kFloat;
    if (elements <= 0 || elements > (std::numeric_limits<int32_t>::max() - 3) / 4 ||
        (!unpack && !pack && !int_to_float)) {
      throw std::invalid_argument("ML Drift Cast received unsupported types or element count");
    }
    const BHWC input_shape(1, 1, 1, unpack ? (elements + 1) / 2 : elements);
    const DataType input_type = from == kFloat ? DataType::kFloat32 : DataType::kInt32;
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto source = builder.AddTensor(input_shape, input_type);
    const auto output = unpack
        ? UnpackFloat16Words(builder, source, elements, from == kBFloat16)
        : pack ? PackFloat16Words(builder, source, elements, to == kBFloat16)
               : builder.Cast(source, DataType::kFloat32);
    graph->inputs = {source.id};
    graph->outputs = {output.id};
    graph->input_ports = {{input_shape, input_type}};
    graph->output_ports = {{output.tensor_desc.GetBHWCShape(), output.tensor_desc.GetDataType()}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift numeric Cast",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

namespace {

enum class LookupKeyMode { kRaw, kCanonicalFloat, kSignExtend, kTruncateFloat };

ml_drift::TensorHandle LowerNumericLookup(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &input,
    int key_words, int value_words, int table_rows, LookupKeyMode mode,
    const int32_t *table) {
  using namespace ml_drift;
  const auto input_shape = input.tensor_desc.GetBHWCShape();
  const auto output = builder.AddTensor(
      BHWC(1, 1, input_shape.w, value_words), DataType::kInt32);
  TensorDescriptor descriptor(DataType::kInt32, TensorStorageType::kBuffer, Layout::kHWC);
  descriptor.SetBHWCShape(BHWC(1, 1, table_rows, 4));
  descriptor.UploadData(table);
  const auto dictionary = builder.AddConstantTensor(std::move(descriptor));
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("source", input.tensor_desc);
  op->AddSrcTensor("dictionary", dictionary.tensor_desc);
  op->AddDstTensor("mapped", output.tensor_desc);
  op->args_.AddInt("entries", table_rows - 1);
  op->args_.AddInt("key_words", key_words);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.mapped.Width()) return;
  int4 input_words = args.source.Read(x, 0, 0, 0);
  uint key_low = ucl::Reinterpret<int, uint>(input_words.x);
  uint key_high = args.key_words == 2 ? ucl::Reinterpret<int, uint>(input_words.y) : 0u;
)";
  if (mode == LookupKeyMode::kCanonicalFloat) {
    op->code_ += R"(
  uint mag = key_low & 0x7fffffffu;
  if (mag == 0u) key_low = 0u;
  if (mag > 0x7f800000u) key_low = 0x7fc00000u;
)";
  } else if (mode == LookupKeyMode::kSignExtend) {
    op->code_ += R"(
  key_high = input_words.x < 0 ? 0xffffffffu : 0u;
)";
  } else if (mode == LookupKeyMode::kTruncateFloat) {
    // Split the IEEE-754 significand before shifting. Portable shader
    // backends have no shared 64-bit integer instruction set.
    op->code_ += R"(
  uint bits = key_low;
  uint fraction = bits & 0x007fffffu;
  int exponent = ucl::Reinterpret<uint, int>((bits >> 23u) & 255u) - 127;
  bool negative = (bits >> 31u) != 0u;
  if (exponent > 63 || (exponent == 63 && (!negative || fraction != 0u))) {
    int4 missing = ucl::Init<int4>(0);
    missing.x = -1;
    args.mapped.Write(missing, x, 0, 0);
    return;
  }
  key_low = 0u;
  key_high = 0u;
  if (exponent >= 0) {
    uint significand = fraction | 0x00800000u;
    if (exponent <= 23) {
      key_low = significand >> ucl::Reinterpret<int, uint>(23 - exponent);
    } else if (exponent < 55) {
      uint shift = ucl::Reinterpret<int, uint>(exponent - 23);
      key_low = significand << shift;
      key_high = significand >> (32u - shift);
    } else {
      key_high = significand << ucl::Reinterpret<int, uint>(exponent - 55);
    }
  }
  if (negative) {
    key_low = 0u - key_low;
    key_high = ~key_high;
    if (key_low == 0u) key_high += 1u;
  }
)";
  }
  op->code_ += R"(
  int left = 0;
  int right = args.entries;
  while (left < right) {
    int middle = left + (right - left) / 2;
    int4 row = args.dictionary.Read(middle, 0, 0, 0);
    uint low_word = ucl::Reinterpret<int, uint>(row.x);
    uint high_word = ucl::Reinterpret<int, uint>(row.y);
    if (high_word < key_high || (high_word == key_high && low_word < key_low)) {
      left = middle + 1;
    } else {
      right = middle;
    }
  }
  int4 pair = args.dictionary.Read(left, 0, 0, 0);
  if (left < args.entries &&
      (ucl::Reinterpret<int, uint>(pair.x) != key_low ||
       ucl::Reinterpret<int, uint>(pair.y) != key_high)) {
    pair = args.dictionary.Read(args.entries, 0, 0, 0);
  }
  int4 result = ucl::Init<int4>(0);
  result.x = pair.z;
  result.y = pair.w;
  args.mapped.Write(result, x, 0, 0);
}
)";
  builder.AddGpuOperation({input, dictionary}, output, std::move(op), "onnx_ml_dictionary_lookup");
  return output;
}

} // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile_label_encoder(int32_t elements, int32_t key_words,
                                int32_t value_words, int32_t table_rows,
                                int32_t canonical_float, const int32_t *table,
                                char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (elements <= 0 || elements > INT32_MAX / 4 || table_rows < 1 ||
        table_rows > INT32_MAX / 4 || !table || key_words < 1 || key_words > 2 ||
        value_words < 1 || value_words > 2 || canonical_float < 0 ||
        canonical_float > 1 || (canonical_float && key_words != 1)) {
      throw std::invalid_argument("ML Drift LabelEncoder has invalid word or table geometry");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto input = builder.AddTensor(BHWC(1, 1, elements, key_words), DataType::kInt32);
    const auto output = LowerNumericLookup(
        builder, input, key_words, value_words, table_rows,
        canonical_float ? LookupKeyMode::kCanonicalFloat : LookupKeyMode::kRaw,
        table);
    graph->inputs = {input.id};
    graph->outputs = {output.id};
    graph->input_ports = {{input.tensor_desc.GetBHWCShape(), DataType::kInt32}};
    graph->output_ports = {{output.tensor_desc.GetBHWCShape(), DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift LabelEncoder",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_one_hot_encoder(int32_t elements, int32_t storage,
                                  int32_t categories, int32_t table_rows,
                                  const int32_t *table, char *error,
                                  size_t error_size) {
  try {
    using namespace ml_drift;
    if (elements <= 0 || storage < 0 || storage > 2 || categories <= 0 ||
        categories >= INT32_MAX / 4 || table_rows < 2 ||
        table_rows > categories + 1 || !table ||
        elements > INT32_MAX / ((categories + 3) / 4 * 4)) {
      throw std::invalid_argument("ML Drift OneHotEncoder has invalid word or table geometry");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const int key_words = storage == 2 ? 2 : 1;
    const auto input = builder.AddTensor(BHWC(1, 1, elements, key_words), DataType::kInt32);
    const auto mode = storage == 0 ? LookupKeyMode::kTruncateFloat
                    : storage == 1 ? LookupKeyMode::kSignExtend
                                   : LookupKeyMode::kRaw;
    const auto indices = LowerNumericLookup(builder, input, key_words, 1,
                                            table_rows, mode, table);
    const auto output = builder.AddTensor(BHWC(1, 1, elements, categories), DataType::kFloat32);
    auto op = std::make_unique<GPUOperation>();
    op->AddSrcTensor("indices", indices.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.dst.Width() || slice >= args.dst.Slices()) return;
  int4 selection = args.indices.Read(x, 0, 0, 0);
  float4 result = ucl::Init<float4>(0.0f);
  int lane = selection.x - 4 * slice;
  if (lane >= 0 && lane < 4) result[lane] = 1.0f;
  args.dst.Write(result, x, 0, slice, 0);
}
)";
    builder.AddGpuOperation({indices}, output, std::move(op), "onnx_ml_one_hot_encoder");
    graph->inputs = {input.id};
    graph->outputs = {output.id};
    graph->input_ports = {{input.tensor_desc.GetBHWCShape(), DataType::kInt32}};
    graph->output_ports = {{output.tensor_desc.GetBHWCShape(), DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift OneHotEncoder",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_ml_preprocess(const int32_t geometry[9], const float *offset,
                               const float *scale, const int32_t *imputation,
                               char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) throw std::invalid_argument("ML Drift preprocessing geometry is missing");
    const int op = geometry[0], storage = geometry[1], rows = geometry[2], features = geometry[3];
    const int count = Channels(geometry + 2, 2);
    if (op < 0 || op > 5 || storage < 0 || storage > 2 ||
        (storage == 2 && count > (INT32_MAX - 3) / 4) ||
        (op == 0 && (geometry[4] < -1 || geometry[4] > 1)) ||
        (op == 5 && (!imputation || (geometry[7] != 1 && geometry[7] != features))) ||
        (op == 4 && (!offset || !scale ||
                     (geometry[7] != 1 && geometry[7] != features) ||
                     (geometry[8] != 1 && geometry[8] != features)))) {
      throw std::invalid_argument("ML Drift preprocessing has invalid storage, operation, or parameters");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    const auto &info = graph->backend->Info();
    GpuModelBuilder builder(info, ModelHints(), CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    const BHWC matrix(1, 1, rows, features);
    const BHWC shape = storage == 2 ? BHWC(1, 1, count, 2) : matrix;
    const auto dtype = storage == 0 && op != 5 ? DataType::kFloat32 : DataType::kInt32;
    const auto input = builder.AddTensor(shape, dtype);
    TensorHandle output;
    if (op == 0) {
      output = Binarize(builder, input, storage, geometry[4], geometry[5], geometry[6]);
    } else if (op == 5) {
      output = Impute(builder, input, geometry, imputation);
    } else {
      auto values = input;
      if (storage == 2) values = builder.Reshape(LowerI64ToF32(builder, input), matrix);
      if (storage == 1) values = builder.Cast(input, DataType::kFloat32);
      if (op == 4) {
        const auto offset_tensor = nxrt_drift::AddBufferConstant(
            builder, info, BHWC(1, 1, 1, geometry[7]), offset);
        const auto scale_tensor = nxrt_drift::AddBufferConstant(
            builder, info, BHWC(1, 1, 1, geometry[8]), scale);
        const auto centered = builder.Elementwise(values, offset_tensor, OperationType::kSub);
        output = builder.Elementwise(centered, scale_tensor, OperationType::kMul);
      } else {
        const auto magnitudes = op == 1 ? values : builder.Elementwise(
            values, op == 2 ? OperationType::kAbs : OperationType::kSquare);
        auto norm = builder.Reduce(magnitudes, op == 1 ? Reduce::Type::kMaximum : Reduce::Type::kSum,
                                   {Axis::kChannels});
        if (op == 3) norm = builder.Elementwise(norm, OperationType::kSqrt);
        output = FloatBinary(builder, values, norm, FloatBinaryAction::kNormalizeUnlessZero);
      }
    }
    graph->inputs = {input.id};
    graph->outputs = {output.id};
    graph->input_ports = {{shape, dtype}};
    graph->output_ports = {{output.tensor_desc.GetBHWCShape(), output.tensor_desc.GetDataType()}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift preprocessing",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

static ml_drift::TensorHandle BindMlFeatures(
    NxrtDriftGraph &graph, ml_drift::GpuModelBuilder &builder,
    int32_t rows, int32_t features, int32_t storage) {
  using namespace ml_drift;
  if (features < 0 || storage < 0 || storage > 2) {
    throw std::invalid_argument("ML Drift ONNX-ML model has invalid input storage or feature width");
  }
  const int32_t dims[] = {rows, features};
  const int count = features ? Channels(dims, 2) : 0;
  if (storage == 2 && count > (INT32_MAX - 3) / 4) {
    throw std::invalid_argument("ML Drift ONNX-ML INT64 input exceeds GPU indexing capacity");
  }
  const DataType dtype = storage == 0 || !features ? DataType::kFloat32 : DataType::kInt32;
  const BHWC matrix(1, 1, rows, features);
  const BHWC input_shape = !features ? BHWC(1, 1, 1, 1)
      : storage == 2 ? BHWC(1, 1, count, 2) : matrix;
  const auto source = builder.AddTensor(input_shape, dtype);
  graph.inputs = {source.id};
  graph.input_ports = {{input_shape, dtype}};
  if (features && storage == 2) return builder.Reshape(LowerI64ToF32(builder, source), matrix);
  if (features && storage == 1) return builder.Cast(source, DataType::kFloat32);
  return source;
}

static ml_drift::TensorHandle MlProjection(
    ml_drift::GpuModelBuilder &builder, const ml_drift::GpuInfo &info,
    const ml_drift::TensorHandle &values, int32_t rows, int32_t features,
    int32_t targets, const float *coefficients, const float *intercepts) {
  using namespace ml_drift;
  const int32_t y_dims[] = {rows, targets};
  Channels(y_dims, 2);
  if (!features) {
    const std::vector<float> zeros(intercepts ? 0 : targets, 0.0f);
    const auto bias = nxrt_drift::AddBufferConstant(
        builder, info, BHWC(1, 1, 1, targets), intercepts ? intercepts : zeros.data());
    return builder.Elementwise(builder.Tile(bias, BHWC(1, 1, rows, targets)),
                               values, OperationType::kAdd);
  }
  if (!coefficients) {
    throw std::invalid_argument("ML Drift ONNX-ML projection requires model coefficients");
  }
  const int32_t w_dims[] = {targets, features};
  FullyConnectedAttributes projection;
  projection.weights.shape = OHWI(targets, 1, 1, features);
  projection.weights.data.assign(coefficients, coefficients + Channels(w_dims, 2));
  if (intercepts) {
    projection.bias.shape = Linear(targets);
    projection.bias.data.assign(intercepts, intercepts + targets);
  }
  return builder.FullyConnected(values, projection);
}

static ml_drift::TensorHandle LowerMlLinear(
    NxrtDriftGraph &graph, ml_drift::GpuModelBuilder &builder, int32_t rows,
    int32_t features, int32_t targets, int32_t storage,
    const float *coefficients, const float *intercepts) {
  return MlProjection(builder, graph.backend->Info(),
      BindMlFeatures(graph, builder, rows, features, storage),
      rows, features, targets, coefficients, intercepts);
}

static ml_drift::TensorHandle ApplyMlLinearTransform(
    ml_drift::GpuModelBuilder &builder, ml_drift::TensorHandle result, int32_t transform) {
    using namespace ml_drift;
    if (transform == 1) {
      result = builder.Elementwise(result, OperationType::kSigmoid);
    } else if (transform == 2) {
      result = builder.Softmax(result);
    } else if (transform == 3) {
      const auto maximum = builder.Reduce(result, Reduce::Type::kMaximum, {Axis::kChannels});
      const auto exponentials = FloatBinary(builder, result, maximum,
                                            FloatBinaryAction::kShiftedExpNonzero);
      const auto total = builder.Reduce(exponentials, Reduce::Type::kSum, {Axis::kChannels});
      result = FloatBinary(builder, exponentials, total, FloatBinaryAction::kNormalizeNaNOnZero);
    } else if (transform == 4) {
      ElementwiseDescriptor descriptor;
      descriptor.args.AddInt("negative_infinity", std::bit_cast<int32_t>(0xff800000u));
      descriptor.args.AddInt("positive_infinity", std::bit_cast<int32_t>(0x7f800000u));
      descriptor.args.AddInt("quiet_nan", std::bit_cast<int32_t>(0x7fc00000u));
      for (char lane : {'x', 'y', 'z', 'w'}) {
        descriptor.code += std::string("{ float probability = in_value.") + lane + ";\n";
        descriptor.code += R"(
  uint bits = ucl::Reinterpret<float, uint>(probability);
  uint magnitude = bits & 0x7fffffffu;
  float quantile;
  if (magnitude == 0u) {
    quantile = ucl::Reinterpret<int, float>(args.negative_infinity);
  } else if (bits == 0x3f800000u) {
    quantile = ucl::Reinterpret<int, float>(args.positive_infinity);
  } else if ((bits & 0x80000000u) != 0u || magnitude > 0x3f800000u) {
    quantile = ucl::Reinterpret<int, float>(args.quiet_nan);
  } else {
    float z = 2.0f * probability - 1.0f;
    float logarithm = log(1.0f - z * z);
    float v = 2.0f / (3.141592653589793f * 0.147f) + 0.5f * logarithm;
    float offset = -logarithm / 0.147f;
    float root = sqrt(v * v + offset);
    // Rationalize the subtraction when v is nonnegative to retain small quantiles.
    float square = v >= 0.0f ? offset / (root + v) : root - v;
    quantile = 1.414213562373095f * sqrt(square);
    if (z < 0.0f) quantile = -quantile;
  }
)";
        descriptor.code += std::string("  out_value.") + lane + " = quantile; }\n";
      }
      result = builder.Elementwise(result, std::move(descriptor), "onnx_ml_probit");
    }
    return result;
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_linear_regressor(int32_t rows, int32_t features, int32_t targets,
                                    int32_t storage, int32_t transform,
                                    const float *coefficients, const float *intercepts,
                                    char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (transform < 0 || transform > 4) {
      throw std::invalid_argument("ML Drift LinearRegressor has an invalid transform");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    const auto &info = graph->backend->Info();
    GpuModelBuilder builder(info, ModelHints(), CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    const auto result = ApplyMlLinearTransform(
        builder, LowerMlLinear(*graph, builder, rows, features, targets, storage,
                               coefficients, intercepts), transform);
    graph->outputs = {result.id};
    graph->output_ports = {{result.tensor_desc.GetBHWCShape(), DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift LinearRegressor",
                       builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

static ml_drift::TensorHandle LinearClassifierLabels(
    ml_drift::GpuModelBuilder &builder, const ml_drift::GpuInfo &info,
    const ml_drift::TensorHandle &scores, const int64_t *labels, int rows, int targets, int svm_threshold = 0) {
  using namespace ml_drift;
  std::vector<int32_t> words;
  for (int i = 0; i < std::max(2, targets); ++i) {
    const auto value = std::bit_cast<uint64_t>(labels[i]);
    words.push_back(std::bit_cast<int32_t>(static_cast<uint32_t>(value)));
    words.push_back(std::bit_cast<int32_t>(static_cast<uint32_t>(value >> 32)));
  }
  const auto names = nxrt_drift::AddBufferConstant(
      builder, info, BHWC(1, 1, std::max(2, targets), 2), words.data());
  const auto output = builder.AddTensor(BHWC(1, 1, rows, 2), DataType::kInt32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("scores", scores.tensor_desc);
  op->AddSrcTensor("labels", names.tensor_desc);
  op->AddDstTensor("dst", output.tensor_desc);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.dst.Width()) return;
  int selected = 0;
  float maximum = args.scores.Read(row, 0, 0, 0).x;
)";
  if (targets == 1) op->code_ += "  if (maximum > 0.0f) selected = 1;\n";
  else op->code_ += R"(
  for (int candidate = 1; candidate < args.scores.Channels(); ++candidate) {
    float4 block = args.scores.Read(row, 0, candidate / 4, 0);
    float score = block[candidate % 4];
    if (score > maximum) {
      maximum = score;
      selected = candidate;
    }
  }
)";
  if (svm_threshold == 1) {
    op->code_ += "  if (maximum > 0.0f) selected = 1;\n";
  } else if (svm_threshold == 2) {
    op->code_ += "  if (maximum >= 0.5f) selected = 1;\n";
  }
  op->code_ += R"(
  args.dst.Write(args.labels.Read(selected, 0, 0, 0), row, 0, 0, 0);
}
)";
  builder.AddGpuOperation({scores, names}, output, std::move(op), "onnx_ml_linear_classifier_labels");
  return output;
}

static ml_drift::TensorHandle BinaryLinearClassifierScores(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &scores,
    int rows, bool logistic, bool negate = false) {
  using namespace ml_drift;
  const auto output = builder.AddTensor(BHWC(1, 1, rows, 2), DataType::kFloat32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("src", scores.tensor_desc);
  op->AddDstTensor("dst", output.tensor_desc);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.dst.Width()) return;
  float raw = args.src.Read(row, 0, 0, 0).x;
  float4 result = ucl::Init<float4>(0.0f);
)";
  if (logistic) op->code_ += R"(
  result.x = 1.0f / (1.0f + exp(raw));
  result.y = 1.0f / (1.0f + exp(-raw));
)";
  else if (negate) op->code_ += R"(
  result.x = -raw;
  result.y = raw;
)";
  else op->code_ += R"(
  result.x = 1.0f - raw;
  result.y = raw;
)";
  op->code_ += R"(
  args.dst.Write(result, row, 0, 0, 0);
}
)";
  builder.AddGpuOperation({scores}, output, std::move(op), "onnx_ml_linear_classifier_binary_scores");
  return output;
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_linear_classifier(int32_t rows, int32_t features, int32_t targets,
                                     int32_t storage, int32_t transform,
                                     const float *coefficients, const float *intercepts,
                                     const int64_t *labels, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!labels || !intercepts || transform < 0 || transform > 4 ||
        rows > (INT32_MAX - 3) / 4 || targets > (INT32_MAX - 3) / 4) {
      throw std::invalid_argument("ML Drift LinearClassifier has invalid label or score geometry");
    }
    const int32_t scores_dims[] = {rows, std::max(2, targets)};
    Channels(scores_dims, 2);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    const auto &info = graph->backend->Info();
    GpuModelBuilder builder(info, ModelHints(), CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    const auto raw = LowerMlLinear(*graph, builder, rows, features, targets, storage,
                                   coefficients, intercepts);
    const auto indices = LinearClassifierLabels(builder, info, raw, labels, rows, targets);
    const auto scores = targets == 1
        ? BinaryLinearClassifierScores(builder, raw, rows, transform == 1)
        : ApplyMlLinearTransform(builder, raw, transform);
    graph->outputs = {indices.id, scores.id};
    graph->output_ports = {{indices.tensor_desc.GetBHWCShape(), DataType::kInt32},
                           {scores.tensor_desc.GetBHWCShape(), DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift LinearClassifier",
                       builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

static ml_drift::TensorHandle SvmSquaredDistances(
    ml_drift::GpuModelBuilder &builder, const ml_drift::GpuInfo &info,
    const ml_drift::TensorHandle &input, int rows, int features, int supports,
    const float *vectors) {
  using namespace ml_drift;
  const int32_t v_dims[] = {supports, features};
  Channels(v_dims, 2);
  const auto weights = nxrt_drift::AddBufferConstant(
      builder, info, BHWC(1, 1, supports, features), vectors);
  const auto output = builder.AddTensor(BHWC(1, 1, rows, supports), DataType::kFloat32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("input", input.tensor_desc);
  op->AddSrcTensor("vectors", weights.tensor_desc);
  op->AddDstTensor("dst", output.tensor_desc);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice_id = ucl::GetGlobalId<2>();
  if (row >= args.dst.Width() || slice_id >= args.dst.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int prototype = 4 * slice_id + lane;
    if (prototype >= args.dst.Channels()) continue;
    float distance = 0.0f;
    for (int channel = 0; channel < args.input.Channels(); ++channel) {
      float4 input_part = args.input.Read(row, 0, channel / 4, 0);
      float4 vector_part = args.vectors.Read(prototype, 0, channel / 4, 0);
      float diff = input_part[channel % 4] - vector_part[channel % 4];
      distance += diff * diff;
    }
    result[lane] = distance;
  }
  args.dst.Write(result, row, 0, slice_id, 0);
}
)";
  builder.AddGpuOperation({input, weights}, output, std::move(op), "onnx_ml_svm_squared_distances");
  return output;
}

static ml_drift::TensorHandle SvmKernelScores(
    ml_drift::GpuModelBuilder &builder, const ml_drift::GpuInfo &info,
    const ml_drift::TensorHandle &input, int rows, int features, int supports,
    int kind, const float *vectors, const float *parameters) {
    using namespace ml_drift;
    const auto scalar = [&](float value) {
      return nxrt_drift::AddBufferConstant(builder, info, BHWC(1, 1, 1, 1), &value);
    };
      auto scores = kind == 2 && features > 0
          ? SvmSquaredDistances(builder, info, input, rows, features, supports, vectors)
          : MlProjection(builder, info, input, rows, features, supports, vectors, nullptr);
      if (kind != 0) {
        const auto gamma = scalar(kind == 2 ? -parameters[0] : parameters[0]);
        scores = builder.Elementwise(scores, gamma, OperationType::kMul);
        if (kind == 2) {
          scores = builder.Elementwise(scores, OperationType::kExp);
        } else {
          const auto offset = scalar(parameters[1]);
          scores = builder.Elementwise(scores, offset, OperationType::kAdd);
          if (kind == 1) {
            const auto degree = scalar(parameters[2]);
            scores = FloatBinary(builder, scores, degree, FloatBinaryAction::kPow);
          } else {
            scores = builder.Elementwise(scores, OperationType::kTanh);
          }
        }
      }
    return scores;
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_svm_regressor(const int32_t geometry[7], const float *coefficients,
                                 const float *vectors, const float *parameters,
                                 float rho, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry || !parameters) {
      throw std::invalid_argument("ML Drift SVMRegressor requires geometry and kernel parameters");
    }
    const int rows = geometry[0], features = geometry[1], supports = geometry[2];
    const int storage = geometry[3], transform = geometry[4], kind = geometry[5];
    const bool one_class = geometry[6] != 0;
    if (supports < 0 || kind < 0 || kind > 3 || transform < 0 || transform > 4 ||
        (supports > 0 && (!coefficients || (features > 0 && !vectors)))) {
      throw std::invalid_argument("ML Drift SVMRegressor has invalid support-vector or transform geometry");
    }
    const int32_t score_dims[] = {rows, std::max(supports, 1)};
    Channels(score_dims, 2);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    const auto &info = graph->backend->Info();
    GpuModelBuilder builder(info, ModelHints(), CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    const auto input = BindMlFeatures(*graph, builder, rows, features, storage);
    TensorHandle result;
    if (supports == 0) {
      result = MlProjection(builder, info, input, rows, features, 1, coefficients, &rho);
    } else {
      const auto scores = SvmKernelScores(builder, info, input, rows, features,
                                         supports, kind, vectors, parameters);
      result = MlProjection(builder, info, scores, rows, supports, 1, coefficients, &rho);
    }
    if (one_class) {
      ElementwiseDescriptor descriptor;
      for (char lane : {'x', 'y', 'z', 'w'}) {
        descriptor.code += std::string("out_value.") + lane + " = in_value." +
            lane + " > 0.0f ? 1.0f : -1.0f;\n";
      }
      result = builder.Elementwise(result, std::move(descriptor), "onnx_ml_svm_one_class");
    } else {
      result = ApplyMlLinearTransform(builder, result, transform);
    }
    graph->outputs = {result.id};
    graph->output_ports = {{result.tensor_desc.GetBHWCShape(), DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift SVMRegressor",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

static std::pair<ml_drift::TensorHandle, ml_drift::TensorHandle> SvmPairsAndVotes(
    ml_drift::GpuModelBuilder &builder, const ml_drift::GpuInfo &info,
    const ml_drift::TensorHandle &kernel, int rows, int classes, int supports,
    const int32_t *counts, const float *coefficient, const float *rho,
    const int64_t *labels) {
  using namespace ml_drift;
  const int64_t pairs64 = int64_t(classes) * (classes - 1) / 2;
  if (pairs64 > INT32_MAX / 4 || supports > (INT32_MAX - 3) / (classes - 1)) {
    throw std::invalid_argument("ML Drift SVMClassifier pair or coefficient capacity exceeded");
  }
  const int pairs = static_cast<int>(pairs64);
  const int32_t pair_dims[] = {rows, pairs};
  Channels(pair_dims, 2);
  std::vector<int32_t> ranges;
  std::vector<int32_t> pair_classes;
  std::vector<int32_t> names;
  int start = 0;
  int pair_start = 0;
  for (int i = 0; i < classes; ++i) {
    if (counts[i] < 0 || counts[i] > supports - start) {
      throw std::invalid_argument("ML Drift SVMClassifier invalid vectors_per_class");
    }
    ranges.insert(ranges.end(), {start, start + counts[i], pair_start});
    start += counts[i];
    pair_start += classes - i - 1;
    for (int j = i + 1; j < classes; ++j) {
      pair_classes.insert(pair_classes.end(), {i, j});
    }
    const auto label = std::bit_cast<uint64_t>(labels[i]);
    names.push_back(std::bit_cast<int32_t>(static_cast<uint32_t>(label)));
    names.push_back(std::bit_cast<int32_t>(static_cast<uint32_t>(label >> 32)));
  }
  if (start != supports) {
    throw std::invalid_argument("ML Drift SVMClassifier class counts do not cover support vectors");
  }
  const auto range_tensor = nxrt_drift::AddBufferConstant(
      builder, info, BHWC(1, 1, classes, 3), ranges.data());
  const auto pair_tensor = nxrt_drift::AddBufferConstant(
      builder, info, BHWC(1, 1, pairs, 2), pair_classes.data());
  const auto coefficient_tensor = nxrt_drift::AddBufferConstant(
      builder, info, BHWC(1, 1, classes - 1, supports), coefficient);
  const auto biases = nxrt_drift::AddBufferConstant(builder, info, BHWC(1, 1, 1, pairs), rho);
  const auto names_tensor = nxrt_drift::AddBufferConstant(
      builder, info, BHWC(1, 1, classes, 2), names.data());
  const auto scores = builder.AddTensor(BHWC(1, 1, rows, pairs), DataType::kFloat32);
  auto projection = std::make_unique<GPUOperation>();
  projection->AddSrcTensor("kernel", kernel.tensor_desc);
  projection->AddSrcTensor("ranges", range_tensor.tensor_desc);
  projection->AddSrcTensor("pairs", pair_tensor.tensor_desc);
  projection->AddSrcTensor("coefficients", coefficient_tensor.tensor_desc);
  projection->AddSrcTensor("rho", biases.tensor_desc);
  projection->AddDstTensor("dst", scores.tensor_desc);
  projection->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  projection->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice_id = ucl::GetGlobalId<2>();
  if (row >= args.dst.Width() || slice_id >= args.dst.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  float4 offsets = args.rho.Read(0, 0, slice_id, 0);
  for (int lane = 0; lane < 4; ++lane) {
    int pair_index = slice_id * 4 + lane;
    if (pair_index >= args.dst.Channels()) continue;
    int4 pair_ids = args.pairs.Read(pair_index, 0, 0, 0);
    int4 first = args.ranges.Read(pair_ids.x, 0, 0, 0);
    int4 second = args.ranges.Read(pair_ids.y, 0, 0, 0);
    float left = 0.0f;
    for (int k = first.x; k < first.y; ++k) {
      float4 values = args.kernel.Read(row, 0, k / 4, 0);
      float4 coeff = args.coefficients.Read(pair_ids.y - 1, 0, k / 4, 0);
      left += values[k % 4] * coeff[k % 4];
    }
    float right = 0.0f;
    for (int k = second.x; k < second.y; ++k) {
      float4 values = args.kernel.Read(row, 0, k / 4, 0);
      float4 coeff = args.coefficients.Read(pair_ids.x, 0, k / 4, 0);
      right += values[k % 4] * coeff[k % 4];
    }
    result[lane] = (left + right) + offsets[lane];
  }
  args.dst.Write(result, row, 0, slice_id, 0);
}
)";
  builder.AddGpuOperation({kernel, range_tensor, pair_tensor, coefficient_tensor, biases},
                          scores, std::move(projection), "onnx_ml_svm_pairwise_scores");

  const auto chosen = builder.AddTensor(BHWC(1, 1, rows, 2), DataType::kInt32);
  auto vote = std::make_unique<GPUOperation>();
  vote->AddSrcTensor("scores", scores.tensor_desc);
  vote->AddSrcTensor("ranges", range_tensor.tensor_desc);
  vote->AddSrcTensor("names", names_tensor.tensor_desc);
  vote->AddDstTensor("dst", chosen.tensor_desc);
  vote->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  vote->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.dst.Width()) return;
  int selected = 0;
  int best = -1;
  for (int candidate = 0; candidate < args.ranges.Width(); ++candidate) {
    int votes = 0;
    for (int other = 0; other < args.ranges.Width(); ++other) {
      if (other == candidate) continue;
      int first = min(candidate, other);
      int second = max(candidate, other);
      int start = args.ranges.Read(first, 0, 0, 0).z;
      int pair_index = start + (second - first - 1);
      float4 scores = args.scores.Read(row, 0, pair_index / 4, 0);
      bool first_won = scores[pair_index % 4] > 0.0f;
      if (first_won == (candidate == first)) votes += 1;
    }
    if (votes > best) {
      best = votes;
      selected = candidate;
    }
  }
  args.dst.Write(args.names.Read(selected, 0, 0, 0), row, 0, 0, 0);
}
)";
  builder.AddGpuOperation({scores, range_tensor, names_tensor}, chosen, std::move(vote),
                          "onnx_ml_svm_vote");
  return {chosen, scores};
}

static ml_drift::TensorHandle SvmBinaryProbability(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &scores,
    int rows, const float *probability) {
  using namespace ml_drift;
  const auto output = builder.AddTensor(BHWC(1, 1, rows, 2), DataType::kFloat32);
  auto op = std::make_unique<GPUOperation>();
  op->AddSrcTensor("src", scores.tensor_desc);
  op->AddDstTensor("dst", output.tensor_desc);
  op->args_.AddFloat("a", probability[0]);
  op->args_.AddFloat("b", probability[1]);
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  if (row >= args.dst.Width()) return;
  float margin = args.src.Read(row, 0, 0, 0).x;
  float r01 = clamp(1.0f - 1.0f / (1.0f + exp(-(args.a * margin + args.b))),
                    1.0e-7f, 1.0f - 1.0e-7f);
  float r10 = 1.0f - r01;
  float q00 = r10 * r10;
  float q11 = r01 * r01;
  float q01 = -r10 * r01;
  float p0 = 0.5f;
  float p1 = 0.5f;
  for (int iteration = 0; iteration < 100; ++iteration) {
    float qp0 = q00 * p0 + q01 * p1;
    float qp1 = q01 * p0 + q11 * p1;
    float pqp = p0 * qp0 + p1 * qp1;
    if (max(fabs(qp0 - pqp), fabs(qp1 - pqp)) < 0.0025f) break;
    for (int coordinate = 0; coordinate < 2; ++coordinate) {
      float qii = coordinate == 0 ? q00 : q11;
      float qpi = coordinate == 0 ? qp0 : qp1;
      float diff = (pqp - qpi) / qii;
      if (coordinate == 0) {
        p0 += diff;
      } else {
        p1 += diff;
      }
      float denominator = 1.0f + diff;
      pqp = (pqp + diff * (diff * qii + 2.0f * qpi)) / (denominator * denominator);
      float qi0 = coordinate == 0 ? q00 : q01;
      float qi1 = coordinate == 0 ? q01 : q11;
      qp0 = (qp0 + diff * qi0) / denominator;
      qp1 = (qp1 + diff * qi1) / denominator;
      p0 /= denominator;
      p1 /= denominator;
    }
  }
  float4 result = ucl::Init<float4>(0.0f);
  result.x = p0;
  result.y = p1;
  args.dst.Write(result, row, 0, 0, 0);
}
)";
  builder.AddGpuOperation({scores}, output, std::move(op), "onnx_ml_svm_binary_probability");
  return output;
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_svm_classifier(
    const int32_t geometry[7], const float *coefficients, const float *vectors,
    const float *rho, const int32_t *counts, const int64_t *labels,
    const float *parameters, const float *probability, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry || !rho || !labels || !parameters) {
      throw std::invalid_argument("ML Drift SVMClassifier requires geometry, labels, biases and kernel parameters");
    }
    const int rows = geometry[0], features = geometry[1], classes = geometry[2];
    const int supports = geometry[3], storage = geometry[4], transform = geometry[5], kind = geometry[6];
    if (classes < 2 || classes > INT32_MAX / 4 || rows > INT32_MAX / 4 ||
        supports < 0 || kind < 0 || kind > 3 || transform < 0 || transform > 4 ||
        (probability && classes != 2) ||
        (supports > 0 && (!counts || !coefficients || (features > 0 && !vectors)))) {
      throw std::invalid_argument("ML Drift SVMClassifier has invalid class, support-vector or transform geometry");
    }
    const int32_t feature_dims[] = {rows, std::max(supports, classes)};
    Channels(feature_dims, 2);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    const auto &info = graph->backend->Info();
    GpuModelBuilder builder(info, ModelHints(), CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    const auto input = BindMlFeatures(*graph, builder, rows, features, storage);
    TensorHandle chosen, scores;
    if (supports == 0) {
      const std::vector<float> intercepts(classes, rho[0]);
      const auto raw = MlProjection(builder, info, input, rows, features, classes,
                                    coefficients, intercepts.data());
      int svm_threshold = 0;
      if (classes == 2) {
        const size_t count = static_cast<size_t>(classes) * features;
        const bool nonnegative = count == 0 ||
            std::all_of(coefficients, coefficients + count, [](float x) { return x >= 0.0f; });
        svm_threshold = nonnegative ? 2 : 1;
      }
      chosen = LinearClassifierLabels(builder, info, raw, labels, rows, classes, svm_threshold);
      scores = ApplyMlLinearTransform(builder, raw, transform);
    } else {
      const auto kernel = SvmKernelScores(builder, info, input, rows, features, supports, kind,
                                         vectors, parameters);
      auto [label_values, margins] =
          SvmPairsAndVotes(builder, info, kernel, rows, classes, supports, counts, coefficients, rho, labels);
      chosen = label_values;
      if (probability) {
        scores = ApplyMlLinearTransform(builder, SvmBinaryProbability(builder, margins, rows, probability), transform);
      } else if (classes == 2) {
        scores = BinaryLinearClassifierScores(builder, margins, rows, transform == 1, transform == 0);
      } else {
        scores = ApplyMlLinearTransform(builder, margins, transform);
      }
    }
    graph->outputs = {chosen.id, scores.id};
    graph->output_ports = {{chosen.tensor_desc.GetBHWCShape(), DataType::kInt32},
                           {scores.tensor_desc.GetBHWCShape(), DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift SVMClassifier",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_feature_vectorizer(int32_t rows, int32_t storage, const int32_t *widths,
                                    const int32_t *capacities, size_t count,
                                    char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!widths || !capacities || count == 0 || rows <= 0 || storage < 0 || storage > 2) {
      throw std::invalid_argument("ML Drift FeatureVectorizer requires nonempty feature matrices");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto dtype = storage == 0 ? DataType::kFloat32 : DataType::kInt32;
    std::vector<TensorHandle> parts;
    int32_t output_width = 0;
    for (size_t i = 0; i < count; ++i) {
      const int32_t size = widths[i], capacity = capacities[i];
      const int32_t dims[] = {rows, size};
      const int32_t elements = Channels(dims, 2);
      if (capacity <= 0 || capacity > INT32_MAX - output_width ||
          (storage == 2 && elements > (INT32_MAX - 3) / 4)) {
        throw std::invalid_argument("ML Drift FeatureVectorizer feature width exceeds GPU limits");
      }
      output_width += capacity;
      const BHWC matrix(1, 1, rows, size);
      const BHWC input_shape = storage == 2 ? BHWC(1, 1, elements, 2) : matrix;
      const auto input = builder.AddTensor(input_shape, dtype);
      graph->inputs.push_back(input.id);
      graph->input_ports.push_back({input_shape, dtype});

      auto value = input;
      if (storage == 2) value = builder.Reshape(LowerI64ToF32(builder, input), matrix);
      if (storage == 1) value = builder.Cast(input, DataType::kFloat32);
      if (size > capacity) {
        const int32_t starts[4] = {};
        const int32_t steps[] = {1, 1, 1, 1};
        const int32_t lengths[] = {1, 1, rows, capacity};
        value = LowerSlice(builder, value, starts, steps, lengths);
      } else if (size < capacity) {
        const int32_t padded_dims[] = {rows, capacity};
        Channels(padded_dims, 2);
        PadAttributes pad;
        pad.prepended = BHWC(0, 0, 0, 0);
        pad.appended = BHWC(0, 0, 0, capacity - size);
        value = builder.Padding(value, pad);
      }
      parts.push_back(value);
    }
    const int32_t output_dims[] = {rows, output_width};
    Channels(output_dims, 2);
    auto output = parts.front();
    if (parts.size() > 1) {
      output = builder.Concat(parts, Axis::kChannels);
    } else if (output.id == graph->inputs.front()) {
      output = builder.AddTensor(parts.front().tensor_desc.GetBHWCShape(), DataType::kFloat32);
      builder.Copy(parts.front(), output);
    }
    graph->outputs = {output.id};
    graph->output_ports = {{output.tensor_desc.GetBHWCShape()}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift FeatureVectorizer",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_concat(const int32_t *shapes, size_t input_count,
                          int32_t axis, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!shapes || input_count == 0 || input_count > UINT32_MAX / 4 ||
        axis < 0 || axis >= 4) {
      throw std::invalid_argument("ML Drift Concat requires BHWC shapes and an axis in [0, 4)");
    }
    const Axis axes[] = {Axis::kBatch, Axis::kHeight, Axis::kWidth, Axis::kChannels};
    std::array<int32_t, 4> output_shape;
    std::copy_n(shapes, 4, output_shape.begin());
    output_shape[axis] = 0;
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    std::vector<TensorHandle> values;
    for (size_t i = 0; i < input_count; ++i) {
      const int32_t *dims = shapes + i * 4;
      Channels(dims, 4);
      for (int j = 0; j < 4; ++j) {
        if (j != axis && dims[j] != output_shape[j])
          throw std::invalid_argument("ML Drift Concat non-axis dimensions must match");
      }
      if (dims[axis] > std::numeric_limits<int32_t>::max() - output_shape[axis])
        throw std::invalid_argument("ML Drift Concat output dimension overflows");
      output_shape[axis] += dims[axis];
      const BHWC shape(dims[0], dims[1], dims[2], dims[3]);
      values.push_back(builder.AddTensor(shape, DataType::kFloat32));
      graph->inputs.push_back(values.back().id);
      graph->input_ports.push_back({shape});
    }
    Channels(output_shape.data(), 4);
    const auto output = builder.Concat(values, axes[axis]);
    graph->outputs = {output.id};
    graph->output_ports = {{output.tensor_desc.GetBHWCShape()}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Concat",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_word_concat(const int32_t *shapes, size_t input_count,
                               int32_t axis, int32_t element_bytes,
                               char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!shapes || input_count == 0 || input_count > UINT32_MAX / 4 ||
        axis < 0 || axis >= 4 ||
        (element_bytes != 1 && element_bytes != 2 && element_bytes != 4 &&
         element_bytes != 8 && element_bytes != 16)) {
      throw std::invalid_argument(
          "ML Drift word Concat requires positive BHWC input shapes, an axis in [0, 4), and a 1-, 2-, 4-, 8- or 16-byte element width; provide a valid descriptor");
    }
    std::array<int32_t, 4> output_shape;
    std::copy_n(shapes, 4, output_shape.begin());
    output_shape[axis] = 0;
    std::vector<int> counts;
    counts.reserve(input_count);
    for (size_t i = 0; i < input_count; ++i) {
      const auto *dims = shapes + i * 4;
      const int count = Channels(dims, 4, "word Concat input");
      for (int j = 0; j < 4; ++j) {
        if (j != axis && dims[j] != output_shape[j]) {
          throw std::invalid_argument(
              "ML Drift word Concat input dimensions differ outside the concatenation axis; use matching shapes");
        }
      }
      if (dims[axis] > INT32_MAX - output_shape[axis]) {
        throw std::invalid_argument(
            "ML Drift word Concat axis exceeds GPU indexing limits; reduce the input shapes");
      }
      output_shape[axis] += dims[axis];
      counts.push_back(count);
    }
    const int elements = Channels(output_shape.data(), 4, "word Concat output");
    const auto words = [element_bytes](int count) {
      const int64_t result = (int64_t{count} * element_bytes + 3) / 4;
      if (result > INT32_MAX - 3) {
        throw std::invalid_argument(
            "ML Drift word Concat exceeds GPU word indexing limits; reduce the input shapes");
      }
      return static_cast<int>(result);
    };
    words(elements);
    int inner = 1;
    for (int i = axis + 1; i < 4; ++i) inner *= output_shape[i];
    int outer = 1;
    for (int i = 0; i < axis; ++i) outer *= output_shape[i];

    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    std::vector<TensorHandle> sources;
    for (int count : counts) {
      const BHWC source_shape(1, 1, 1, words(count));
      sources.push_back(builder.AddTensor(source_shape, DataType::kInt32));
      graph->inputs.push_back(sources.back().id);
      graph->input_ports.push_back({source_shape, DataType::kInt32});
    }
    const auto combine = [&](const std::vector<TensorHandle> &ports,
                             int left_axis, int right_axis) {
      const int axis_total = left_axis + right_axis;
      const int result_elements = outer * axis_total * inner;
      const BHWC result_shape(1, 1, 1, words(result_elements));
      const auto result = builder.AddTensor(result_shape, DataType::kInt32);
      const int slices = (result_shape.c + 3) / 4;
      const int grid_x = std::min(slices, 1024);
      const int rows = (slices + grid_x - 1) / grid_x;
      const int grid_y = std::min(rows, 1024);
      auto op = std::make_unique<FixedGridOperation>(
          int3(grid_x, grid_y, (rows + grid_y - 1) / grid_y));
      op->AddSrcTensor("src0", ports[0].tensor_desc);
      if (ports.size() == 2) op->AddSrcTensor("src1", ports[1].tensor_desc);
      op->AddDstTensor("dst", result.tensor_desc);
      op->args_.AddInt("grid_x", grid_x);
      op->args_.AddInt("grid_y", grid_y);
      op->args_.AddInt("elements", result_elements);
      op->args_.AddInt("inner", inner);
      op->args_.AddInt("axis_total", axis_total);
      op->args_.AddInt("left_axis", left_axis);
      op->args_.AddInt("right_axis", right_axis);
      op->args_.AddInt("parts", std::max(1, 4 / element_bytes));
      op->args_.AddInt("words_per_element", std::max(1, element_bytes / 4));
      op->args_.AddInt("element_bits", element_bytes * 8);
      op->code_ = R"(
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= args.grid_x || gy >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + gy) * args.grid_x + gx;
  if (slice >= args.dst.Slices()) return;
  int4 result_words = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = 4 * slice + lane;
    if (word >= args.dst.Channels()) continue;
    uint bits = 0u;
    for (int part = 0; part < args.parts; ++part) {
      int element = word / args.words_per_element * args.parts + part;
      if (element >= args.elements) continue;
      int coordinate = (element / args.inner) % args.axis_total;
      int batch = element / (args.axis_total * args.inner);
      int offset = element % args.inner;
      int source_index;
      int source_bits;
)";
      const auto read = [element_bytes](const char *name) {
        std::string code;
        if (element_bytes < 4) {
          code = "      int source_word = source_index / args.parts;\n";
        } else {
          code = "      int source_word = source_index * args.words_per_element + word % args.words_per_element;\n";
        }
        code += std::string("      source_bits = args.") + name +
                ".Read(0, 0, source_word / 4)[source_word % 4];\n";
        return code;
      };
      if (ports.size() == 2) op->code_ += "      if (coordinate < args.left_axis) {\n";
      op->code_ += R"(
      source_index = (batch * args.left_axis + coordinate) * args.inner + offset;
)";
      op->code_ += read("src0");
      if (ports.size() == 2) {
        op->code_ += R"(
      } else {
      source_index = (batch * args.right_axis + coordinate - args.left_axis) * args.inner + offset;
)";
        op->code_ += read("src1");
        op->code_ += "      }\n";
      }
      if (element_bytes < 4) {
        op->code_ += R"(
      uint width = ucl::Convert<uint>(args.element_bits);
      uint shift = ucl::Convert<uint>(source_index % args.parts) * width;
      uint mask = (1u << width) - 1u;
      uint value = (ucl::Reinterpret<int, uint>(source_bits) >> shift) & mask;
      bits |= value << (ucl::Convert<uint>(part) * width);
)";
      } else {
        op->code_ += "      bits = ucl::Reinterpret<int, uint>(source_bits);\n";
      }
      op->code_ += R"(
    }
    result_words[lane] = ucl::Reinterpret<uint, int>(bits);
  }
  args.dst.Write(result_words, 0, 0, slice);
}
)";
      builder.AddGpuOperation(ports, result, std::move(op), "onnx_word_concat");
      return result;
    };

    auto result = sources[0];
    int accumulated_axis = shapes[axis];
    if (sources.size() == 1) {
      result = combine({result}, accumulated_axis, 0);
    } else {
      for (size_t i = 1; i < sources.size(); ++i) {
        const int next_axis = shapes[i * 4 + axis];
        result = combine({result, sources[i]}, accumulated_axis, next_axis);
        accumulated_axis += next_axis;
      }
    }
    const BHWC output(1, 1, 1, words(elements));
    graph->outputs = {result.id};
    graph->output_ports = {{output, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift word Concat",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

static NxrtDriftGraph *
CompileWordIndexing(const int32_t *extents, const int32_t *steps, size_t rank,
                    int32_t input_elements, int32_t elements, int32_t element_bytes,
                    bool permutation, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    Channels(&elements, 1);
    Channels(&input_elements, 1);
    if (rank > 30 || (rank != 0 && (!extents || !steps)) ||
        (element_bytes != 1 && element_bytes != 2 && element_bytes != 4 &&
         element_bytes != 8 && (permutation || element_bytes != 16))) {
      throw std::invalid_argument(
          permutation
              ? "ML Drift word permutation has invalid axes or element storage width"
              : "ML Drift word Expand has invalid shape axes or element width; provide a supported descriptor");
    }
    if (permutation) {
      std::vector<std::pair<int32_t, int32_t>> layout;
      for (size_t axis = 0; axis < rank; ++axis) {
        layout.emplace_back(steps[axis], extents[axis]);
      }
      std::sort(layout.begin(), layout.end());
      int64_t span = 1;
      for (const auto &[step, extent] : layout) {
        if (step != span || extent <= 1 || span * extent > elements) {
          throw std::invalid_argument("ML Drift word permutation axes must describe a dense permutation");
        }
        span *= extent;
      }
      if (span != elements) {
        throw std::invalid_argument("ML Drift word permutation axes disagree with the element count");
      }
    } else {
      int64_t count = 1;
      int64_t largest_source_index = 0;
      for (size_t axis = 0; axis < rank; ++axis) {
        const int64_t extent = extents[axis];
        const int64_t step = steps[axis];
        if (extent <= 1 || step < 0 || count > elements / extent) {
          throw std::invalid_argument("ML Drift word Expand has invalid shape axes; use a representable broadcast");
        }
        count *= extent;
        const int64_t contribution = (extent - 1) * step;
        if (contribution >= input_elements ||
            largest_source_index >= input_elements - contribution) {
          throw std::invalid_argument("ML Drift word Expand shape indexes outside its input; use compatible shapes");
        }
        largest_source_index += contribution;
      }
      if (count != elements) {
        throw std::invalid_argument("ML Drift word Expand axes disagree with the output shape; use compatible shapes");
      }
    }
    const int64_t source_words = (int64_t{input_elements} * element_bytes + 3) / 4;
    const int64_t output_words = (int64_t{elements} * element_bytes + 3) / 4;
    if (source_words > INT32_MAX - 3 || output_words > INT32_MAX - 3) {
      throw std::invalid_argument(
          permutation
              ? "ML Drift word permutation exceeds GPU word index capacity"
              : "ML Drift word Expand shape exceeds GPU word index capacity; reduce the shape");
    }
    const BHWC source_shape(1, 1, 1, static_cast<int32_t>(source_words));
    const BHWC output_shape(1, 1, 1, static_cast<int32_t>(output_words));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto source = builder.AddTensor(source_shape, DataType::kInt32);
    const auto output = builder.AddTensor(output_shape, DataType::kInt32);
    const int slices = (output_shape.c + 3) / 4;
    const int grid_x = std::min(slices, 1024);
    const int rows = (slices + grid_x - 1) / grid_x;
    const int grid_y = std::min(rows, 1024);
    auto op = std::make_unique<FixedGridOperation>(
        int3(grid_x, grid_y, (rows + grid_y - 1) / grid_y));
    op->AddSrcTensor("src", source.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->args_.AddInt("grid_x", grid_x);
    op->args_.AddInt("grid_y", grid_y);
    op->args_.AddInt("elements", elements);
    op->args_.AddInt("parts", std::max(1, 4 / element_bytes));
    op->args_.AddInt("words_per_element", std::max(1, element_bytes / 4));
    op->args_.AddInt("element_bits", element_bytes * 8);
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= args.grid_x || gy >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + gy) * args.grid_x + gx;
  if (slice >= args.dst.Slices()) return;
  int4 words = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = 4 * slice + lane;
    if (word >= args.dst.Channels()) continue;
    uint bits = 0u;
    for (int part = 0; part < args.parts; ++part) {
      int remaining = word / args.words_per_element * args.parts + part;
      if (remaining >= args.elements) continue;
      int source_index = 0;
)";
    for (size_t axis = rank; axis-- > 0;) {
      const std::string extent = std::to_string(extents[axis]);
      const std::string step = std::to_string(steps[axis]);
      op->code_ += "      source_index += (remaining % " + extent + ") * " + step + ";\n";
      if (axis != 0) op->code_ += "      remaining /= " + extent + ";\n";
    }
    if (element_bytes < 4) {
      op->code_ += R"(
      int source_word = source_index / args.parts;
      int source_bits = args.src.Read(0, 0, source_word / 4)[source_word % 4];
      uint width = ucl::Convert<uint>(args.element_bits);
      uint shift = ucl::Convert<uint>(source_index % args.parts) * width;
      uint mask = (1u << width) - 1u;
      uint value = (ucl::Reinterpret<int, uint>(source_bits) >> shift) & mask;
      bits |= value << (ucl::Convert<uint>(part) * width);
)";
    } else {
      op->code_ += R"(
      int source_word = source_index * args.words_per_element + word % args.words_per_element;
      int source_bits = args.src.Read(0, 0, source_word / 4)[source_word % 4];
      bits = ucl::Reinterpret<int, uint>(source_bits);
)";
    }
    op->code_ += R"(
    }
    words[lane] = ucl::Reinterpret<uint, int>(bits);
  }
  args.dst.Write(words, 0, 0, slice);
}
)";
    builder.AddGpuOperation({source}, output, std::move(op),
                            permutation ? "onnx_word_permutation" : "onnx_word_expand");
    graph->inputs = {source.id};
    graph->outputs = {output.id};
    graph->input_ports = {{source_shape, DataType::kInt32}};
    graph->output_ports = {{output_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check(permutation ? "Finalize ML Drift word permutation"
                                  : "Finalize ML Drift word Expand",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_word_permutation(const int32_t *extents, const int32_t *steps,
                                   size_t rank, int32_t elements, int32_t element_bytes,
                                   char *error, size_t error_size) {
  return CompileWordIndexing(extents, steps, rank, elements, elements,
                             element_bytes, true, error, error_size);
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_word_expand(const int32_t *input, const int32_t *output,
                              int32_t element_bytes, char *error, size_t error_size) {
  try {
    if (!input || !output ||
        (element_bytes != 1 && element_bytes != 2 &&
         element_bytes != 4 && element_bytes != 8 && element_bytes != 16)) {
      throw std::invalid_argument("ML Drift word Expand requires input/output shape descriptors and 1-, 2-, 4-, 8- or 16-byte elements; provide valid shapes and width");
    }
    int input_elements = 1;
    int output_elements = 1;
    for (int axis = 0; axis < 4; ++axis) {
      if (input[axis] <= 0 || output[axis] <= 0 ||
          (input[axis] != 1 && input[axis] != output[axis]) ||
          input_elements > (INT32_MAX - 3) / input[axis] ||
          output_elements > (INT32_MAX - 3) / output[axis]) {
        throw std::invalid_argument("ML Drift word Expand needs positive, compatible shapes within GPU indexing limits; reduce or correct the shape");
      }
      input_elements *= input[axis];
      output_elements *= output[axis];
    }
    if ((int64_t{input_elements} * element_bytes + 3) / 4 > INT32_MAX - 3 ||
        (int64_t{output_elements} * element_bytes + 3) / 4 > INT32_MAX - 3) {
      throw std::invalid_argument("ML Drift word Expand shape exceeds GPU word indexing limits; reduce the shape");
    }
    std::array<int32_t, 4> input_steps;
    int stride = 1;
    for (int axis = 3; axis >= 0; --axis) {
      input_steps[axis] = stride;
      stride *= input[axis];
    }
    std::vector<int32_t> extents;
    std::vector<int32_t> steps;
    for (int axis = 0; axis < 4; ++axis) {
      if (output[axis] > 1) {
        extents.push_back(output[axis]);
        steps.push_back(input[axis] == 1 ? 0 : input_steps[axis]);
      }
    }
    return CompileWordIndexing(extents.data(), steps.data(), extents.size(),
                               input_elements, output_elements, element_bytes,
                               false, error, error_size);
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

static NxrtDriftGraph *CompileWordCopy(int32_t words, int32_t mask_elements,
                                      char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    const BHWC shape(1, 1, 1, Channels(&words, 1));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto source = builder.AddTensor(shape, DataType::kInt32);
    const auto output = builder.AddTensor(shape, DataType::kInt32);
    builder.Copy(source, output);
    graph->inputs = {source.id};
    graph->outputs = {output.id};
    graph->input_ports = {{shape, DataType::kInt32}};
    graph->output_ports = {{shape, DataType::kInt32}};
    if (mask_elements > 0) {
      const BHWC mask_shape(1, 1, 1, (mask_elements + 3) / 4);
      const auto mask = builder.AddTensor(mask_shape, DataType::kInt32);
      auto op = std::make_unique<GPUOperation>();
      op->AddSrcTensor("src", source.tensor_desc);
      op->AddDstTensor("mask", mask.tensor_desc);
      // Bind the copy source for engines requiring a runtime input; mask
      // construction uses the descriptor and never reads tensor elements.
      const int live_bytes = 1 + (mask_elements - 1) % 4;
      op->args_.AddInt("last_mask", 0x01010101 & (0xffffffffu >> (32 - 8 * live_bytes)));
      op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
      op->code_ = R"(
MAIN_FUNCTION($0) {
  int s = ucl::GetGlobalId<2>();
  if (s >= args.mask.Slices() || args.src.Channels() <= 0) return;
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = s * 4 + lane;
    if (word < args.mask.Channels() - 1) {
      result[lane] = 0x01010101;
    } else if (word == args.mask.Channels() - 1) {
      result[lane] = args.last_mask;
    }
  }
  args.mask.Write(result, 0, 0, s);
}
)";
      builder.AddGpuOperation({source}, mask, std::move(op), "onnx_dropout_mask");
      graph->outputs.push_back(mask.id);
      graph->output_ports.push_back({mask_shape, DataType::kInt32});
    }
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift word copy",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_copy_words(int32_t words, char *error, size_t error_size) {
  return CompileWordCopy(words, 0, error, error_size);
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_dropout(int32_t words, int32_t mask_elements,
                           char *error, size_t error_size) {
  if (mask_elements < 0 || mask_elements > INT32_MAX - 3) {
    SetError(error, error_size, "ML Drift Dropout mask exceeds backend index limits");
    return nullptr;
  }
  return CompileWordCopy(words, mask_elements, error, error_size);
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_fourier(const int32_t geometry[8], const int32_t framing[3],
                           int32_t inverse,
                       int32_t real_inverse, const float *twiddles,
                       const float *chirp, const float *spectrum,
                       char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry || !framing) {
      throw std::invalid_argument("ML Drift Fourier transform requires geometry descriptors");
    }
    const auto [outer, inner, signal_len, components, length, output_len,
                output_components, fft_len] = std::array<int32_t, 8>{
        geometry[0], geometry[1], geometry[2], geometry[3], geometry[4],
        geometry[5], geometry[6], geometry[7]};
    const int frames = framing[0];
    const int frame_step = framing[1];
    const bool windowed = framing[2] != 0;
    if (frames < 0 || framing[2] < 0 || framing[2] > 1 ||
        (frames == 0 && (windowed || frame_step != 0)) ||
        (frames > 0 && (inner != 1 || outer % frames != 0 ||
                       frame_step <= 0 || inverse != 0 || real_inverse != 0 ||
                       int64_t{frames - 1} * frame_step + length > signal_len))) {
      throw std::invalid_argument("ML Drift Fourier transform has invalid frame geometry");
    }
    const bool convolution = fft_len != length;
    if (fft_len <= 0 || (fft_len & (fft_len - 1)) != 0 || length <= 0 ||
        signal_len < 0 || (components != 1 && components != 2) ||
        (output_components != 1 && output_components != 2) ||
        (convolution && fft_len < int64_t{length} * 2 - 1) ||
        !twiddles || (convolution && (!chirp || !spectrum))) {
      throw std::invalid_argument("ML Drift DFT has invalid FFT workspace geometry");
    }
    const int32_t signal_factors[] = {frames == 0 ? outer : outer / frames, inner, signal_len, components};
    const int32_t work_factors[] = {outer, inner, fft_len, 2};
    const int32_t result_factors[] = {outer, inner, output_len, output_components};
    const BHWC signal_shape(1, 1, 1, signal_len == 0 ? 1 : Channels(signal_factors, 4));
    const BHWC work_shape(1, 1, 1, Channels(work_factors, 4));
    const BHWC result_shape(1, 1, 1, Channels(result_factors, 4));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    const auto &info = graph->backend->Info();
    GpuModelBuilder builder(info, ModelHints(), CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    const auto signal = builder.AddTensor(signal_shape, DataType::kFloat32);
    const BHWC window_shape(1, 1, 1, length);
    std::vector<TensorHandle> runtime_inputs = {signal};
    if (windowed) {
      runtime_inputs.push_back(builder.AddTensor(window_shape, DataType::kFloat32));
    }
    const auto twiddle = nxrt_drift::AddBufferConstant(builder, info, BHWC(1, 1, 1, std::max(2, fft_len)),
                                            twiddles);
    int stages = 0;
    for (int span = fft_len; span > 1; span /= 2) ++stages;

    // Fixed grids for contiguous four-word slices. Each
    // butterfly invocation writes two complete complex numbers.
    auto program = [](const TensorHandle &dst, int channels) {
      const int slices = (channels + 3) / 4;
      const int grid_x = std::min(slices, 1024);
      const int rows = (slices + grid_x - 1) / grid_x;
      const int grid_y = std::min(rows, 1024);
      auto op = std::make_unique<FixedGridOperation>(
          int3(grid_x, grid_y, (rows + grid_y - 1) / grid_y));
      op->AddDstTensor("dst", dst.tensor_desc);
      op->args_.AddInt("grid_x", grid_x);
      op->args_.AddInt("grid_y", grid_y);
      op->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.grid_x || y >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + y) * args.grid_x + x;
  if (slice >= args.dst.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
)";
      return op;
    };
    auto finish = [&](std::unique_ptr<FixedGridOperation> op, std::vector<TensorHandle> sources,
                      const TensorHandle &target, const char *label) {
      op->code_ += "  args.dst.Write(result, 0, 0, slice);\n}\n";
      builder.AddGpuOperation(sources, target, std::move(op), label);
    };

    auto work = builder.AddTensor(work_shape, DataType::kFloat32);
    TensorHandle chirp_table, convolution_spectrum;
    auto load = program(work, work_shape.c);
    auto load_inputs = runtime_inputs;
    load->AddSrcTensor("signal", signal.tensor_desc);
    if (windowed) {
      load->AddSrcTensor("window", runtime_inputs[1].tensor_desc);
    }
    if (frames > 0) {
      load->args_.AddInt("frames", frames);
      load->args_.AddInt("frame_step", frame_step);
    } else {
      load->args_.AddInt("inner", inner);
    }
    if (convolution) {
      chirp_table = nxrt_drift::AddBufferConstant(builder, info, BHWC(1, 1, 1, 2 * length), chirp);
      convolution_spectrum = nxrt_drift::AddBufferConstant(builder, info, BHWC(1, 1, 1, 2 * fft_len),
                                               spectrum);
      load->AddSrcTensor("chirp", chirp_table.tensor_desc);
      load_inputs.push_back(chirp_table);
    }
    load->args_.AddInt("signal_len", signal_len);
    load->args_.AddInt("components", components);
    load->args_.AddInt("length", length);
    load->args_.AddInt("fft_len", fft_len);
    load->args_.AddInt("stages", stages);
    load->args_.AddInt("real_inverse", real_inverse);
    load->code_ += R"(
  for (int lane = 0; lane < 4; lane += 2) {
    int word = slice * 4 + lane;
    if (word >= args.dst.Channels()) continue;
    int complex_index = word / 2;
    int batch = complex_index / args.fft_len;
    int bits = complex_index % args.fft_len;
    int j = 0;
    for (int stage = 0; stage < args.stages; ++stage) {
      j = j * 2 + bits % 2;
      bits /= 2;
    }
    if (j >= args.length) continue;
    int k = j;
    float conjugate = 1.0f;
    if (args.real_inverse != 0 && j > args.length / 2) {
      k = args.length - j;
      conjugate = -1.0f;
    }
    if (k >= args.signal_len) continue;
)";
    if (frames > 0) {
      load->code_ += R"(
    int source = (batch / args.frames * args.signal_len +
                  (batch % args.frames) * args.frame_step + k) * args.components;
)";
    } else {
      load->code_ += R"(
    int source = ((batch / args.inner * args.signal_len + k) * args.inner +
                  batch % args.inner) * args.components;
)";
    }
    load->code_ += R"(
    float4 data = args.signal.Read(0, 0, source / 4);
    float re = data[source % 4];
    float im = 0.0f;
    if (args.components == 2) {
      im = data[source % 4 + 1] * conjugate;
      if (args.real_inverse != 0 && (k == 0 || k * 2 == args.length)) im = 0.0f;
    }
)";
    if (windowed) {
      load->code_ += R"(
    float weight = args.window.Read(0, 0, j / 4)[j % 4];
    re *= weight;
    im *= weight;
)";
    }
    if (convolution) {
      load->code_ += R"(
    float4 phase = args.chirp.Read(0, 0, j / 2);
    float c = phase[(j % 2) * 2];
    float s = phase[(j % 2) * 2 + 1];
    result[lane] = re * c - im * s;
    result[lane + 1] = re * s + im * c;
)";
    } else {
      load->code_ += "    result[lane] = re; result[lane + 1] = im;\n";
    }
    load->code_ += "  }\n";
    finish(std::move(load), std::move(load_inputs), work, "onnx_dft_prepare");

    auto transform = [&](TensorHandle source, bool backward) {
      for (int half = 1; half < fft_len; half *= 2) {
        const auto target = builder.AddTensor(work_shape, DataType::kFloat32);
        auto op = program(target, work_shape.c);
        op->AddSrcTensor("input", source.tensor_desc);
        op->AddSrcTensor("twiddle", twiddle.tensor_desc);
        op->args_.AddInt("half_span", half);
        op->args_.AddInt("step", fft_len / (2 * half));
        op->args_.AddFloat("sign", backward ? 1.0f : -1.0f);
        op->code_ += R"(
  for (int lane = 0; lane < 4; lane += 2) {
    int word = slice * 4 + lane;
    if (word >= args.dst.Channels()) continue;
    int index = word / 2;
    int local_index = index % args.half_span;
    int a = index / (2 * args.half_span) * (2 * args.half_span) + local_index;
    int b = a + args.half_span;
    int k = local_index * args.step;
    float4 x = args.input.Read(0, 0, a / 2);
    float4 y = args.input.Read(0, 0, b / 2);
    float4 tw = args.twiddle.Read(0, 0, k / 2);
    float c = tw[(k % 2) * 2];
    float s = tw[(k % 2) * 2 + 1] * args.sign;
    float br = y[(b % 2) * 2];
    float bi = y[(b % 2) * 2 + 1];
    float direction = 1.0f;
    if (index % (2 * args.half_span) >= args.half_span) direction = -1.0f;
    result[lane] = x[(a % 2) * 2] + direction * (br * c - bi * s);
    result[lane + 1] = x[(a % 2) * 2 + 1] + direction * (br * s + bi * c);
  }
)";
        finish(std::move(op), {source, twiddle}, target, "onnx_dft_butterfly");
        source = target;
      }
      return source;
    };
    work = transform(work, !convolution && inverse != 0);
    if (convolution) {
      const auto product = builder.AddTensor(work_shape, DataType::kFloat32);
      auto op = program(product, work_shape.c);
      op->AddSrcTensor("input", work.tensor_desc);
      op->AddSrcTensor("spectrum", convolution_spectrum.tensor_desc);
      op->args_.AddInt("fft_len", fft_len);
      op->args_.AddInt("stages", stages);
      op->code_ += R"(
  for (int lane = 0; lane < 4; lane += 2) {
    int word = slice * 4 + lane;
    if (word >= args.dst.Channels()) continue;
    int index = word / 2;
    int bits = index % args.fft_len;
    int k = 0;
    for (int stage = 0; stage < args.stages; ++stage) {
      k = k * 2 + bits % 2;
      bits /= 2;
    }
    int source = index / args.fft_len * args.fft_len + k;
    float4 data = args.input.Read(0, 0, source / 2);
    float4 weights = args.spectrum.Read(0, 0, k / 2);
    float re = data[(source % 2) * 2];
    float im = data[(source % 2) * 2 + 1];
    float c = weights[(k % 2) * 2];
    float s = weights[(k % 2) * 2 + 1];
    result[lane] = re * c - im * s;
    result[lane + 1] = re * s + im * c;
  }
)";
      finish(std::move(op), {work, convolution_spectrum}, product, "onnx_dft_convolution");
      work = transform(product, true);
    }

    const auto output = builder.AddTensor(result_shape, DataType::kFloat32);
    auto store = program(output, result_shape.c);
    store->AddSrcTensor("input", work.tensor_desc);
    std::vector<TensorHandle> store_inputs = {work};
    if (convolution) {
      store->AddSrcTensor("chirp", chirp_table.tensor_desc);
      store_inputs.push_back(chirp_table);
    }
    store->args_.AddInt("inner", inner);
    store->args_.AddInt("output_len", output_len);
    store->args_.AddInt("output_components", output_components);
    store->args_.AddInt("fft_len", fft_len);
    const double divisor = (convolution ? double(fft_len) : 1.0) * (inverse ? double(length) : 1.0);
    store->args_.AddFloat("scale", static_cast<float>(1.0 / divisor));
    store->code_ += R"(
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.dst.Channels()) continue;
    int element = word / args.output_components;
    int k = (element / args.inner) % args.output_len;
    int batch = (element / args.inner / args.output_len) * args.inner + element % args.inner;
    int source = batch * args.fft_len + k;
    float4 data = args.input.Read(0, 0, source / 2);
    int part = word % args.output_components;
)";
    if (convolution) {
      store->code_ += R"(
    float4 phase = args.chirp.Read(0, 0, k / 2);
    float c = phase[(k % 2) * 2];
    float s = phase[(k % 2) * 2 + 1];
    float re = data[(source % 2) * 2];
    float im = data[(source % 2) * 2 + 1];
    float value = re * c - im * s;
    if (part != 0) value = re * s + im * c;
    result[lane] = value * args.scale;
)";
    } else {
      store->code_ += "    result[lane] = data[(source % 2) * 2 + part] * args.scale;\n";
    }
    store->code_ += "  }\n";
    finish(std::move(store), std::move(store_inputs), output, "onnx_dft_output");

    graph->inputs = {signal.id};
    graph->input_ports = {{signal_shape}};
    if (windowed) {
      graph->inputs.push_back(runtime_inputs[1].id);
      graph->input_ports.push_back({window_shape});
    }
    graph->outputs = {output.id};
    graph->output_ports = {{result_shape}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift DFT", builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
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
                              bool bfloat, const TensorHandle *unrotated,
                              int head_width, int rotary, int rotary_offset) {
  const auto output = builder.AddTensor(BHWC(1, 1, 1, (elements + 1) / 2),
                                        DataType::kInt32);
  auto op = FlatOutputProgram(output);
  op->AddSrcTensor("src", source.tensor_desc);
  if (unrotated) {
    op->AddSrcTensor("unrotated", unrotated->tensor_desc);
    op->args_.AddInt("head_width", head_width);
    op->args_.AddInt("rotary_start", rotary_offset);
    op->args_.AddInt("rotary_end", rotary_offset + rotary);
  }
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
  if (unrotated) op->code_ += R"(
      int channel = index % args.head_width;
      if (channel < args.rotary_start || channel >= args.rotary_end) {
        uint original = ucl::Reinterpret<int, uint>(args.unrotated.Read(0, 0, word / 4)[word % 4]);
        uint shift = ucl::Convert<uint>(16 * part);
        packed_bits |= original & (0xffffu << shift);
        continue;
      }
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
  std::vector<TensorHandle> inputs{source};
  if (unrotated) inputs.push_back(*unrotated);
  builder.AddGpuOperation(inputs, output, std::move(op), "onnx_pack_float16_words");
  return output;
}

} // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile_word_fill(int32_t words, int32_t pattern_words, char *error,
                             size_t error_size) {
  try {
    using namespace ml_drift;
    if (words <= 0 || words > std::numeric_limits<int>::max() - 3 ||
        (pattern_words != 1 && pattern_words != 2)) {
      throw std::invalid_argument(
          "ML Drift word fill requires a positive representable word count and one or two pattern words; reduce the output size or supply a supported pattern width");
    }
    const BHWC source_shape(1, 1, 1, pattern_words);
    const BHWC output_shape(1, 1, 1, words);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto source = builder.AddTensor(source_shape, DataType::kInt32);
    const auto output = builder.AddTensor(output_shape, DataType::kInt32);
    auto op = FlatOutputProgram(output);
    op->AddSrcTensor("src", source.tensor_desc);
    op->args_.AddInt("pattern_words", pattern_words);
    op->code_ += R"(
  int4 pattern = args.src.Read(0, 0, 0);
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word < args.dst.Channels()) result[lane] = pattern[word % args.pattern_words];
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({source}, output, std::move(op), "onnx_word_fill");
    graph->inputs = {source.id};
    graph->outputs = {output.id};
    graph->input_ports = {{source_shape, DataType::kInt32}};
    graph->output_ports = {{output_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift word fill",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_packed_unary(uint32_t op, int32_t elements, char *error,
                                size_t error_size) {
  try {
    using namespace ml_drift;
    if (op != NXRT_DRIFT_SQRT || elements <= 0 ||
        elements > (std::numeric_limits<int>::max() - 3) / 4) {
      throw std::invalid_argument(
          "ML Drift FP16 unary operation requires a supported opcode and representable nonempty element count");
    }
    const BHWC shape(1, 1, 1, (elements + 1) / 2);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto source = builder.AddTensor(shape, DataType::kInt32);
    const auto values = UnpackFloat16Words(builder, source, elements, false);
    const auto result = builder.Elementwise(values, UnaryOperation(op));
    const auto output = PackFloat16Words(builder, result, elements, false);
    graph->inputs = {source.id};
    graph->outputs = {output.id};
    graph->input_ports = {{shape, DataType::kInt32}};
    graph->output_ports = {{shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift FP16 unary operation",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_packed_mean(const int32_t input[4], const int32_t geometry[4],
                               char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!input || !geometry) {
      throw std::invalid_argument("ML Drift FP16 ReduceMean requires input dimensions and axes geometry");
    }
    const int elements = Channels(input, 4, "FP16 ReduceMean input");
    if (geometry[0] < 0 || geometry[0] > 15 ||
        (geometry[1] != 0 && geometry[1] != 1) ||
        (geometry[1] && geometry[0]) || geometry[2] || geometry[3]) {
      throw std::invalid_argument("ML Drift FP16 ReduceMean axes geometry is invalid; provide a BHWC axes mask and valid no-op flag");
    }
    const BHWC shape(input[0], input[1], input[2], input[3]);
    std::array<int32_t, 4> output_dims{input[0], input[1], input[2], input[3]};
    const Axis axes[] = {Axis::kBatch, Axis::kHeight, Axis::kWidth, Axis::kChannels};
    std::set<Axis> reduced;
    for (int i = 0; i < 4; ++i) {
      if (geometry[0] & (1 << i)) {
        reduced.insert(axes[i]);
        output_dims[i] = 1;
      }
    }
    const int output_elements = Channels(output_dims.data(), 4, "FP16 ReduceMean output");
    const BHWC input_shape(1, 1, 1, (elements + 1) / 2);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto source = builder.AddTensor(input_shape, DataType::kInt32);
    auto output = source;
    if (reduced.empty()) {
      output = builder.AddTensor(input_shape, DataType::kInt32);
      builder.Copy(source, output);
    } else {
      const auto values = builder.Reshape(UnpackFloat16Words(builder, source, elements, false), shape);
      const auto mean = builder.Reduce(values, Reduce::Type::kMean, reduced);
      const auto flat = builder.Reshape(mean, BHWC(1, 1, 1, output_elements));
      output = PackFloat16Words(builder, flat, output_elements, false);
    }
    graph->inputs = {source.id};
    graph->outputs = {output.id};
    graph->input_ports = {{input_shape, DataType::kInt32}};
    graph->output_ports = {{output.tensor_desc.GetBHWCShape(), DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift FP16 ReduceMean",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_packed_binary(uint32_t op, const int32_t left[4],
                                 const int32_t right[4], int32_t storage,
                                 char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!left || !right || (storage != 1 && storage != 2) ||
        (op != NXRT_DRIFT_ADD && op != NXRT_DRIFT_SUB &&
         op != NXRT_DRIFT_MUL && op != NXRT_DRIFT_DIV &&
         op != NXRT_DRIFT_POW)) {
      throw std::invalid_argument(
          "ML Drift packed binary requires FP16/BF16 storage, supported operation and shapes");
    }
    if (storage == 2 && op == NXRT_DRIFT_POW) {
      throw std::invalid_argument(
          "ML Drift BF16 Pow cannot yet preserve subnormals; use FP16/FP32 or CPU fallback");
    }
    const int left_count = Channels(left, 4, "packed binary left input");
    const int right_count = Channels(right, 4, "packed binary right input");
    int32_t output[4];
    for (size_t i = 0; i < 4; ++i) {
      if (left[i] != right[i] && left[i] != 1 && right[i] != 1) {
        throw std::invalid_argument(
            "ML Drift packed binary inputs cannot be broadcast; use equal or singleton dimensions");
      }
      output[i] = std::max(left[i], right[i]);
    }
    const int output_count = Channels(output, 4, "packed binary output");
    const int limit = (std::numeric_limits<int32_t>::max() - 3) / 4;
    if (left_count > limit || right_count > limit || output_count > limit) {
      throw std::invalid_argument(
          "ML Drift packed binary exceeds GPU indexing limits; use smaller tensors");
    }
    const BHWC left_shape(left[0], left[1], left[2], left[3]);
    const BHWC right_shape(right[0], right[1], right[2], right[3]);
    const BHWC output_shape(output[0], output[1], output[2], output[3]);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto bind = [&](int count, BHWC shape) {
      const BHWC packed_shape(1, 1, 1, (count + 1) / 2);
      const auto input = builder.AddTensor(packed_shape, DataType::kInt32);
      graph->inputs.push_back(input.id);
      graph->input_ports.push_back({packed_shape, DataType::kInt32});
      return builder.Reshape(UnpackFloat16Words(builder, input, count, storage == 2),
                             shape);
    };
    const auto a = bind(left_count, left_shape);
    const auto b = bind(right_count, right_shape);
    const auto expanded = left_shape == output_shape ? a : builder.Tile(a, output_shape);
    const auto result = storage == 1 ? LowerBinary(builder, expanded, b, op) :
        FloatBinary(builder, expanded, b,
                    op == NXRT_DRIFT_ADD ? FloatBinaryAction::kBfloatAdd :
                    op == NXRT_DRIFT_SUB ? FloatBinaryAction::kBfloatSub :
                    op == NXRT_DRIFT_MUL ? FloatBinaryAction::kBfloatMul :
                                           FloatBinaryAction::kBfloatDiv);
    if (result.tensor_desc.GetBHWCShape() != output_shape) {
      throw std::invalid_argument("ML Drift packed binary produced an unexpected output shape");
    }
    const auto flat = builder.Reshape(result, BHWC(1, 1, 1, output_count));
    const auto packed = PackFloat16Words(builder, flat, output_count, storage == 2);
    graph->outputs = {packed.id};
    graph->output_ports = {{packed.tensor_desc.GetBHWCShape(), DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift packed binary",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

namespace {

std::string PackedByte(const std::string &position, const std::string &source = "src") {
  const std::string word = "((" + position + ") / 4)";
  return "((ucl::Reinterpret<int, uint>(args." + source + ".Read(0, 0, " + word +
      " / 4)[" + word + " % 4]) >> ucl::Convert<uint>(8 * ((" + position +
      ") % 4))) & 255u)";
}

std::string GgufHalf(const std::string &name, int offset, const std::string &source) {
  return "uint " + name + "_bits = " + PackedByte("base + " + std::to_string(offset), source) +
      " | (" + PackedByte("base + " + std::to_string(offset + 1), source) + " << 8u);\n" + R"(
  {
    uint fraction = BITS & 1023u;
    uint sign = (BITS & 0x8000u) << 16u;
    uint exponent = (BITS >> 10u) & 31u;
    uint widened = sign;
    if (exponent == 31u) {
      widened = sign | 0x7f800000u | (fraction << 13u);
    } else if (exponent != 0u) {
      widened = sign | ((exponent + 112u) << 23u) | (fraction << 13u);
    } else if (fraction != 0u) {
      uint power = 113u;
      while (fraction < 1024u) {
        fraction <<= 1u;
        power -= 1u;
      }
      widened = sign | (power << 23u) | ((fraction & 1023u) << 13u);
    }
    VALUE = ucl::Reinterpret<uint, float>(widened);
  }
)";
}

std::string GgufDecodeProgram(int format, const std::string &source = "src") {
  std::string code;
  const auto read = [&](const std::string &name, const std::string &offset) {
    code += "    uint " + name + " = " + PackedByte("base + (" + offset + ")", source) + ";\n";
  };
  const auto half = [&](const std::string &name, int offset) {
    auto expression = GgufHalf(name, offset, source);
    for (const auto &[token, value] : {std::pair{std::string("BITS"), name + "_bits"},
                                        std::pair{std::string("VALUE"), name}}) {
      for (size_t at = expression.find(token); at != std::string::npos;
           at = expression.find(token, at + value.size())) {
        expression.replace(at, token.size(), value);
      }
    }
    code += "    float " + name + " = 0.0f;\n" + expression;
  };
  if (format == 20) {
    half("delta", 0);
    read("packed", "2 + i % 16");
    code += R"(
    uint q = (packed >> ucl::Convert<uint>(4 * (i / 16))) & 15u;
    int quant = q == 0u ? -127 : q == 1u ? -104 : q == 2u ? -83 :
                q == 3u ? -65 : q == 4u ? -49 : q == 5u ? -35 :
                q == 6u ? -22 : q == 7u ? -10 : q == 8u ? 1 :
                q == 9u ? 13 : q == 10u ? 25 : q == 11u ? 38 :
                q == 12u ? 53 : q == 13u ? 69 : q == 14u ? 89 : 113;
    result[lane] = delta * ucl::Convert<float>(quant);
)";
  } else if (format <= 9) {
    const bool affine = format == 3 || format == 7;
    half("delta", 0);
    if (format >= 8) {
      read("byte", format == 8 ? "2 + i" : "4 + i");
      code += R"(
    int q = ucl::Convert<int>(byte ^ 128u) - 128;
    result[lane] = delta * ucl::Convert<float>(q);
)";
    } else {
      const bool five = format >= 6;
      const int metadata = affine ? 4 : 2;
      read("low", std::to_string(metadata + (five ? 4 : 0)) + " + i % 16");
      code += "    uint q = (low >> ucl::Convert<uint>(4 * (i / 16))) & 15u;\n";
      if (five) {
        read("high", std::to_string(metadata) + " + i / 8");
        code += "    q |= ((high >> ucl::Convert<uint>(i % 8)) & 1u) << 4u;\n";
      }
      if (affine) {
        half("minimum", 2);
        code += "    result[lane] = delta * ucl::Convert<float>(q) + minimum;\n";
      } else {
        code += "    result[lane] = delta * ucl::Convert<float>(ucl::Convert<int>(q) - " +
            std::to_string(five ? 16 : 8) + ");\n";
      }
    }
  } else if (format == 10 || format == 11) {
    read("code_byte", std::to_string(format == 10 ? 16 : 32) + " + (i / 128) * 32 + i % 32");
    code += "    uint q = (code_byte >> ucl::Convert<uint>(2 * ((i / 32) % 4))) & 3u;\n";
    if (format == 10) {
      read("scale_byte", "i / 16");
      half("delta", 80);
      half("minimum", 82);
      code += R"(
    float coefficient = delta * ucl::Convert<float>(scale_byte & 15u);
    float offset = minimum * ucl::Convert<float>(scale_byte >> 4u);
    result[lane] = coefficient * ucl::Convert<float>(q) - offset;
)";
    } else {
      read("high", "i % 32");
      read("scale_low", "96 + (i / 16) % 8");
      read("scale_high", "104 + (i / 16) % 4");
      half("delta", 108);
      code += R"(
    uint low = (scale_low >> ucl::Convert<uint>(4 * (i / 128))) & 15u;
    uint upper = (scale_high >> ucl::Convert<uint>(2 * (i / 64))) & 3u;
    int coefficient = ucl::Convert<int>(low | (upper << 4u)) - 32;
    int digit = ucl::Convert<int>(q) -
        4 * (1 - ucl::Convert<int>((high >> ucl::Convert<uint>(i / 32)) & 1u));
    result[lane] = (delta * ucl::Convert<float>(coefficient)) * ucl::Convert<float>(digit);
)";
    }
  } else if (format <= 13) {
    read("code_byte", std::to_string(format == 12 ? 16 : 48) + " + (i / 64) * 32 + i % 32");
    code += "    uint q = (code_byte >> ucl::Convert<uint>(4 * ((i / 32) % 2))) & 15u;\n";
    if (format == 13) {
      read("high", "16 + i % 32");
      code += "    q |= ((high >> ucl::Convert<uint>(i / 32)) & 1u) << 4u;\n";
    }
    half("delta", 0);
    half("minimum", 2);
    read("coeff_byte", "4 + i / 32");
    read("offset_byte", "8 + i / 32");
    read("upper_byte", "i / 32");
    code += R"(
    uint coefficient = coeff_byte & 63u;
    uint offset = offset_byte & 63u;
    if (i >= 128) {
      coefficient = (offset_byte & 15u) | ((upper_byte >> 6u) << 4u);
      offset = (offset_byte >> 4u) | ((coeff_byte >> 6u) << 4u);
    }
    float scaled = delta * ucl::Convert<float>(coefficient);
    result[lane] = scaled * ucl::Convert<float>(q) - minimum * ucl::Convert<float>(offset);
)";
  } else {
    read("low", "(i / 128) * 64 + i % 64");
    read("upper", "128 + (i / 128) * 32 + i % 32");
    read("coeff_byte", "192 + i / 16");
    half("delta", 208);
    code += R"(
    uint q = (low >> ucl::Convert<uint>(4 * ((i / 64) % 2))) & 15u;
    uint high = (upper >> ucl::Convert<uint>(2 * ((i / 32) % 4))) & 3u;
    int digit = ucl::Convert<int>(q | (high << 4u)) - 32;
    int coefficient = ucl::Convert<int>(coeff_byte ^ 128u) - 128;
    result[lane] = (delta * ucl::Convert<float>(coefficient)) * ucl::Convert<float>(digit);
)";
  }
  return code;
}

std::pair<int, int> GgufBlockLayout(int format) {
  switch (format) {
    case 2: return {32, 18};
    case 3: return {32, 20};
    case 6: return {32, 22};
    case 7: return {32, 24};
    case 8: return {32, 34};
    case 9: return {32, 36};
    case 10: return {256, 84};
    case 11: return {256, 110};
    case 12: return {256, 144};
    case 13: return {256, 176};
    case 14: return {256, 210};
    case 20: return {32, 18};
    default: return {0, 0};
  }
}

} // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile_dequantize_packed(const int32_t *geometry, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) throw std::invalid_argument("missing DequantizePacked geometry");
    const int count = geometry[0], format = geometry[1], block = geometry[2];
    const int bytes = geometry[3], storage = geometry[4];
    const auto [expected_block, expected_bytes] = GgufBlockLayout(format);
    if (!expected_bytes || bytes != expected_bytes || block != expected_block ||
        count <= 0 || count > INT32_MAX - 3 || count % block || storage < 0 || storage > 2 ||
        int64_t(count / block) * bytes > INT32_MAX - 3) {
      throw std::invalid_argument("invalid DequantizePacked geometry");
    }
    const BHWC packed_shape(1, 1, 1, (count / block * bytes + 3) / 4);
    const BHWC output_shape(1, 1, 1, count);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto source = builder.AddTensor(packed_shape, DataType::kInt32);
    auto result = builder.AddTensor(output_shape, DataType::kFloat32);
    auto kernel = FlatOutputProgram(result);
    kernel->AddSrcTensor("src", source.tensor_desc);
    kernel->args_.AddInt("block", block);
    kernel->args_.AddInt("bytes", bytes);
    kernel->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int i = index % args.block;
    int base = (index / args.block) * args.bytes;
)" + GgufDecodeProgram(format) + R"(
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({source}, result, std::move(kernel), "onnx_dequantize_packed");
    if (storage) result = PackFloat16Words(builder, result, count, storage == 2);
    graph->inputs = {source.id};
    graph->input_ports = {{packed_shape, DataType::kInt32}};
    graph->outputs = {result.id};
    graph->output_ports = {{result.tensor_desc.GetBHWCShape(),
                            storage ? DataType::kInt32 : DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift DequantizePacked",
                       builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_packed_gather(const int32_t *geometry, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) throw std::invalid_argument("missing packed Gather geometry");
    const int rows = geometry[0], row_elements = geometry[1], format = geometry[2],
              block = geometry[3], bytes = geometry[4], storage = geometry[5];
    const auto [expected_block, expected_bytes] = GgufBlockLayout(format);
    if (rows <= 0 || rows > 8 || row_elements <= 0 || !expected_bytes ||
        block != expected_block || bytes != expected_bytes || row_elements % block ||
        storage < 0 || storage > 2 ||
        int64_t(rows) * row_elements > INT32_MAX - 3 ||
        int64_t(row_elements / block) * bytes > INT32_MAX - 3) {
      throw std::invalid_argument("invalid packed Gather geometry; use complete supported GGUF rows");
    }
    const int row_bytes = row_elements / block * bytes;
    const int count = rows * row_elements;
    const BHWC source_shape(1, 1, 1, (row_bytes + 3) / 4);
    const BHWC output_shape(1, 1, 1, count);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    std::vector<TensorHandle> sources;
    for (int row = 0; row < rows; ++row) {
      auto source = builder.AddTensor(source_shape, DataType::kInt32);
      graph->inputs.push_back(source.id);
      graph->input_ports.push_back({source_shape, DataType::kInt32});
      sources.push_back(source);
    }
    auto result = builder.AddTensor(output_shape, DataType::kFloat32);
    auto kernel = FlatOutputProgram(result);
    for (int row = 0; row < rows; ++row) {
      kernel->AddSrcTensor("src" + std::to_string(row), sources[row].tensor_desc);
    }
    kernel->args_.AddInt("row_elements", row_elements);
    kernel->args_.AddInt("block", block);
    kernel->args_.AddInt("bytes", bytes);
    kernel->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int row = index / args.row_elements;
    int position = index % args.row_elements;
    int i = position % args.block;
    int base = (position / args.block) * args.bytes;
)";
    for (int row = 0; row < rows; ++row) {
      kernel->code_ += "    if (row == " + std::to_string(row) + ") {\n" +
                       GgufDecodeProgram(format, "src" + std::to_string(row)) + "    }\n";
    }
    kernel->code_ += R"(
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation(sources, result, std::move(kernel), "nxrt_packed_gather");
    const auto decoded_rows_id = result.id;
    if (storage) result = PackFloat16Words(builder, result, count, storage == 2);
    graph->outputs = {result.id};
    graph->output_ports = {{result.tensor_desc.GetBHWCShape(),
                            storage ? DataType::kInt32 : DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift packed Gather",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    if (model.nodes.size() != (storage ? 2 : 1) ||
        !model.const_tensors.empty() || !model.subgraphs.empty()) {
      throw std::runtime_error("ML Drift packed Gather introduced an unexpected GPU operation");
    }
    for (const auto &entry : model.tensors) {
      const auto tensor_id = entry.first;
      const bool input = std::any_of(sources.begin(), sources.end(), [&](const auto &source) {
        return source.id == tensor_id;
      });
      if (!input && tensor_id != decoded_rows_id && tensor_id != result.id) {
        throw std::runtime_error(
            "ML Drift packed Gather introduced an intermediate beyond the selected rows");
      }
    }
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    for (size_t row = 0; row < sources.size(); ++row) {
      graph->input_ports[row].borrowed_host_input =
          graph->backend->ConfigureBorrowedHostInput(options, sources[row].id,
                                                      sources[row].tensor_desc);
    }
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_packing(const int32_t *d, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!d) throw std::invalid_argument("missing Pack/Unpack geometry");
    const int outer = d[0], inner = d[1], count = d[2], words = d[3], word_bits = d[4];
    const int group_size = d[5], bits = d[6], radix = d[7], unpack = d[8];
    if (outer <= 0 || inner <= 0 || count <= 0 || words <= 0 ||
        (word_bits != 8 && word_bits != 32) || group_size <= 0 || group_size > 62 ||
        bits <= 0 || bits >= 64 || radix < 2 || radix > 256 || unpack < 0 || unpack > 1) {
      throw std::invalid_argument("invalid Pack/Unpack geometry");
    }
    const int groups = (count - 1) / group_size + 1;
    const int64_t bit_count = int64_t(groups) * bits;
    if (bit_count > INT32_MAX - 32 || words != (bit_count + word_bits - 1) / word_bits) {
      throw std::invalid_argument("Pack/Unpack bitstream exceeds GPU indexing limits");
    }
    const int32_t group_shape[] = {outer, groups, inner, 4};
    const int32_t code_shape[] = {outer, count, inner};
    const int32_t packed_shape[] = {outer, words, inner};
    const int group_channels = Channels(group_shape, 4);
    const int code_channels = Channels(code_shape, 3);
    const int word_channels = Channels(packed_shape, 3);
    const int words_per_buffer_word = 32 / word_bits;
    const auto flat = [](int channels) { return BHWC(1, 1, 1, channels); };
    const auto source_shape = flat(unpack ? (word_channels - 1) / words_per_buffer_word + 1
                                          : (code_channels - 1) / 4 + 1);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto source = builder.AddTensor(source_shape, DataType::kInt32);
    const auto groups_data = builder.AddTensor(flat(group_channels), DataType::kInt32);
    auto grouping = FlatOutputProgram(groups_data);
    grouping->AddSrcTensor("src", source.tensor_desc);
    grouping->args_.AddInt("inner", inner);
    grouping->args_.AddInt("groups", groups);
    grouping->args_.AddInt("count", count);
    grouping->args_.AddInt("words", words);
    grouping->args_.AddInt("word_bits", word_bits);
    grouping->args_.AddInt("radix", radix);
    grouping->args_.AddInt("group_size", group_size);
    grouping->args_.AddInt("bits", bits);
    grouping->args_.AddInt("limit_hi", d[9]);
    grouping->args_.AddInt("limit_lo", d[10]);
    grouping->code_ += R"(
  int suffix = slice % args.inner;
  int group_index = (slice / args.inner) % args.groups;
  int prefix = slice / args.inner / args.groups;
  uint lo = 0u;
  uint hi = 0u;
  int invalid_code = 0;
)";
    if (unpack) {
      const auto encoded = word_bits == 8 ? PackedByte("index")
          : "ucl::Reinterpret<int, uint>(args.src.Read(0, 0, index / 4)[index % 4])";
      grouping->code_ += R"(
  int group_start = group_index * args.bits;
  int remaining = args.bits;
  int written = 0;
  while (remaining > 0) {
    int start = group_start + written;
    int word_offset = start % args.word_bits;
    int index = (prefix * args.words + start / args.word_bits) * args.inner + suffix;
    uint value = )" + std::string(encoded) + R"(;
    int take = min(args.word_bits - word_offset, remaining);
    uint segment = value >> ucl::Convert<uint>(word_offset);
    if (take < 32) {
      segment &= (1u << ucl::Convert<uint>(take)) - 1u;
    }
    if (written < 32) {
      lo |= segment << ucl::Convert<uint>(written);
      if (written != 0 && written + take > 32) {
        hi |= segment >> ucl::Convert<uint>(32 - written);
      }
    } else {
      hi |= segment << ucl::Convert<uint>(written - 32);
    }
    written += take;
    remaining -= take;
  }
  uint limit_hi = ucl::Reinterpret<int, uint>(args.limit_hi);
  uint limit_lo = ucl::Reinterpret<int, uint>(args.limit_lo);
  if (hi > limit_hi || (hi == limit_hi && lo >= limit_lo)) {
    invalid_code = 1;
  }
)";
    } else {
      grouping->code_ += R"(
  uint radix = ucl::Convert<uint>(args.radix);
  for (int lane = args.group_size - 1; lane >= 0; --lane) {
    uint digit = 0u;
    int c = group_index * args.group_size + lane;
    if (c < args.count) {
      int index = (prefix * args.count + c) * args.inner + suffix;
      digit = )" + PackedByte("index") + R"(;
      if (digit >= radix) {
        invalid_code = 1;
        digit = 0u;
      }
    }
    // Horner in two 32-bit words. Split low at 16 bits so the carry
    // is exact even when the native shading language has no uint64.
    uint low_product = (lo & 65535u) * radix + digit;
    uint high_product = (lo >> 16u) * radix + (low_product >> 16u);
    lo = (high_product << 16u) | (low_product & 65535u);
    hi = hi * radix + (high_product >> 16u);
  }
)";
    }
    grouping->code_ += R"(
  int4 encoded = ucl::Init<int4>(0);
  encoded.x = ucl::Reinterpret<uint, int>(lo);
  encoded.y = ucl::Reinterpret<uint, int>(hi);
  encoded.z = invalid_code;
  args.dst.Write(encoded, 0, 0, slice);
}
)";
    builder.AddGpuOperation({source}, groups_data, std::move(grouping), "onnx_packing_groups");

    // Reduce validation on-device and expose only one status value to the host.
    const auto flags = builder.AddTensor(flat(group_channels / 4), DataType::kFloat32);
    auto validation = FlatOutputProgram(flags);
    validation->AddSrcTensor("groups", groups_data.tensor_desc);
    validation->code_ += R"(
  float4 flags = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index < args.dst.Channels()) {
      flags[lane] = ucl::Convert<float>(args.groups.Read(0, 0, index).z);
    }
  }
  args.dst.Write(flags, 0, 0, slice);
}
)";
    builder.AddGpuOperation({groups_data}, flags, std::move(validation), "onnx_packing_check");
    const auto status = builder.Reduce(flags, Reduce::Type::kMaximum, {Axis::kChannels});

    const int lanes = unpack ? 4 : words_per_buffer_word;
    const int output_count = unpack ? code_channels : word_channels;
    const auto output_shape = flat((output_count - 1) / lanes + 1);
    const auto result = builder.AddTensor(output_shape, DataType::kInt32);
    auto encode = FlatOutputProgram(result);
    encode->AddSrcTensor("groups", groups_data.tensor_desc);
    encode->args_.AddInt("inner", inner);
    encode->args_.AddInt("groups_count", groups);
    encode->args_.AddInt("count", count);
    encode->args_.AddInt("words", words);
    encode->args_.AddInt("word_bits", word_bits);
    encode->args_.AddInt("radix", radix);
    encode->args_.AddInt("group_size", group_size);
    encode->args_.AddInt("bits", bits);
    encode->args_.AddInt("lanes", lanes);
    encode->args_.AddInt("result_count", output_count);
    encode->code_ += R"(
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int buffer_word = slice * 4 + lane;
    if (buffer_word >= args.dst.Channels()) continue;
    uint assembled = 0u;
    for (int part = 0; part < args.lanes; ++part) {
      int index = buffer_word * args.lanes + part;
      if (index >= args.result_count) continue;
      int suffix = index % args.inner;
)";
    if (unpack) {
      encode->code_ += R"(
      int axis = (index / args.inner) % args.count;
      int prefix = index / args.inner / args.count;
      int at = (prefix * args.groups_count + axis / args.group_size) * args.inner + suffix;
      int4 data = args.groups.Read(0, 0, at);
      uint lo = ucl::Reinterpret<int, uint>(data.x);
      uint hi = ucl::Reinterpret<int, uint>(data.y);
      uint radix = ucl::Convert<uint>(args.radix);
      uint digit = 0u;
      for (int step = 0; step <= axis % args.group_size; ++step) {
        // Long division in 16-bit limbs. A remainder smaller than radix
        // leaves room for the next limb in portable 32-bit arithmetic.
        uint a = hi >> 16u;
        uint b = ((a % radix) << 16u) | (hi & 65535u);
        uint c = ((b % radix) << 16u) | (lo >> 16u);
        uint d = ((c % radix) << 16u) | (lo & 65535u);
        hi = ((a / radix) << 16u) | (b / radix);
        lo = ((c / radix) << 16u) | (d / radix);
        digit = d % radix;
      }
      assembled |= digit << ucl::Convert<uint>(part * 8);
)";
    } else {
      encode->code_ += R"(
      int axis = (index / args.inner) % args.words;
      int prefix = index / args.inner / args.words;
      int chunk_start = axis * args.word_bits;
      int remaining = min(args.word_bits, args.groups_count * args.bits - chunk_start);
      int written = 0;
      while (remaining > 0) {
        int start = chunk_start + written;
        int at = (prefix * args.groups_count + start / args.bits) * args.inner + suffix;
        int4 data = args.groups.Read(0, 0, at);
        uint lo = ucl::Reinterpret<int, uint>(data.x);
        uint hi = ucl::Reinterpret<int, uint>(data.y);
        int offset = start % args.bits;
        int take = min(args.bits - offset, remaining);
        uint segment = 0u;
        if (offset == 0) {
          segment = lo;
        } else if (offset < 32) {
          segment = (lo >> ucl::Convert<uint>(offset)) |
                    (hi << ucl::Convert<uint>(32 - offset));
        } else {
          segment = hi >> ucl::Convert<uint>(offset - 32);
        }
        if (take < 32) {
          segment &= (1u << ucl::Convert<uint>(take)) - 1u;
        }
        assembled |= segment << ucl::Convert<uint>(part * args.word_bits + written);
        remaining -= take;
        written += take;
      }
)";
    }
    encode->code_ += R"(
    }
    result[lane] = ucl::Reinterpret<uint, int>(assembled);
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({groups_data}, result, std::move(encode), "onnx_packing_store");
    graph->inputs = {source.id};
    graph->input_ports = {{source_shape, DataType::kInt32}};
    graph->outputs = {result.id, status.id};
    graph->output_ports = {{output_shape, DataType::kInt32},
                           {status.tensor_desc.GetBHWCShape(), DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Pack/Unpack",
                       builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_qmoe(const int32_t *dims, const float *activation,
                        const void *const immutable_banks[4], char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!dims || !activation || !immutable_banks) {
      throw std::invalid_argument("ML Drift QMoE requires geometry, activation attributes and four bank bindings");
    }
    const int rows = dims[0], hidden = dims[1], fc1 = dims[2], inter = dims[3];
    const int experts = dims[4], k = dims[5], bits = dims[6], block = dims[7];
    const int normalize = dims[8], function = dims[9], fusion = dims[10];
    const int biases = dims[11], storage = dims[12];
    if (bits != 4 && bits != 8) throw std::invalid_argument("invalid QMoE bit width");
    if (rows <= 0 || hidden <= 0 || experts <= 0 || inter <= 0 || k <= 0 || k > experts ||
        normalize < 0 || normalize > 1 || storage < 0 || storage > 2 || biases < 0 ||
        biases > 3 || function < 0 || function > 4 || fusion < 0 || fusion > 2 ||
        (fusion != 0) != (function == 3) || int64_t(inter) * (fusion ? 2 : 1) != fc1 ||
        block < 0 || (block && (block < 16 || (block & (block - 1)) ||
                                hidden % block || inter % block))) {
      throw std::invalid_argument("invalid QMoE geometry");
    }
    const auto elements = [](std::initializer_list<int32_t> shape) {
      return Channels(shape.begin(), shape.size());
    };
    const auto flat = [](int count) { return BHWC(1, 1, 1, count); };
    const int pack = 8 / bits;
    const int packed1 = (hidden - 1) / pack + 1, packed2 = (inter - 1) / pack + 1;
    const int block1 = block ? block : hidden, block2 = block ? block : inter;
    const int g1 = hidden / block1, g2 = inter / block2;
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto port = [&](int count, bool packed, const void *constant) -> TensorHandle {
      const auto shape = flat(count);
      const auto dtype = packed ? DataType::kInt32 : DataType::kFloat32;
      if (constant) {
        if (packed) {
          return nxrt_drift::AddBufferConstant(
              builder, graph->backend->Info(), shape, static_cast<const int32_t *>(constant));
        }
        return nxrt_drift::AddBufferConstant(
            builder, graph->backend->Info(), shape, static_cast<const float *>(constant));
      }
      auto tensor = builder.AddTensor(shape, dtype);
      graph->inputs.push_back(tensor.id);
      graph->input_ports.push_back({shape, dtype});
      return tensor;
    };
    const auto floats = [&](int count, const void *constant = nullptr) {
      if (!storage) return port(count, false, constant);
      return UnpackFloat16Words(builder, port((count - 1) / 2 + 1, true, constant),
                                count, storage == 2);
    };
    const auto values = floats(elements({rows, hidden}));
    const auto router = floats(elements({rows, experts}));
    const auto w1 = port((elements({experts, fc1, packed1}) - 1) / 4 + 1,
                         true, immutable_banks[0]);
    const auto s1 = floats(elements({experts, fc1, g1}), immutable_banks[1]);
    std::optional<TensorHandle> b1, b2;
    if (biases & 1) b1 = floats(elements({experts, fc1}));
    const auto w2 = port((elements({experts, hidden, packed2}) - 1) / 4 + 1,
                         true, immutable_banks[2]);
    const auto s2 = floats(elements({experts, hidden, g2}), immutable_banks[3]);
    if (biases & 2) b2 = floats(elements({experts, hidden}));

    // One invocation selects a token's routes in descending total float order.
    // The expert index breaks exact ties; only k route records are materialized.
    const auto routes = builder.AddTensor(flat(elements({rows, k, 4})), DataType::kInt32);
    const int route_width = std::min(rows, 1024);
    auto route = std::make_unique<FixedGridOperation>(int3(route_width, (rows + route_width - 1) / route_width, 1));
    route->AddSrcTensor("router", router.tensor_desc);
    route->AddDstTensor("dst", routes.tensor_desc);
    route->args_.AddInt("rows", rows);
    route->args_.AddInt("width", route_width);
    route->args_.AddInt("experts", experts);
    route->args_.AddInt("count", k);
    route->args_.AddInt("normalize", normalize);
    route->args_.AddInt("neg_inf", std::bit_cast<int32_t>(0xff800000u));
    route->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.width) return;
  int row = ucl::GetGlobalId<1>() * args.width + x;
  if (row >= args.rows) return;
  int base = row * args.experts;
  float max_score = ucl::Reinterpret<int, float>(args.neg_inf);
  for (int expert = 0; expert < args.experts; ++expert) {
    int at = base + expert;
    max_score = max(max_score, args.router.Read(0, 0, at / 4)[at % 4]);
  }
  float all_sum = 0.0f;
  if (args.normalize == 0) {
    for (int expert = 0; expert < args.experts; ++expert) {
      int at = base + expert;
      all_sum += exp(args.router.Read(0, 0, at / 4)[at % 4] - max_score);
    }
  }
  uint previous_key = 0u;
  int previous_expert = -1;
  for (int slot = 0; slot < args.count; ++slot) {
    uint best = 0u;
    int selected = -1;
    float selected_score = 0.0f;
    for (int expert = 0; expert < args.experts; ++expert) {
      int at = base + expert;
      float score = args.router.Read(0, 0, at / 4)[at % 4];
      uint key = ucl::Reinterpret<float, uint>(score);
      if ((key & 0x7fffffffu) == 0u) {
        key = 0u;
      }
      if ((key & 0x80000000u) != 0u) {
        key = ~key;
      } else {
        key = key | 0x80000000u;
      }
      bool eligible = slot == 0 || key < previous_key ||
                      (key == previous_key && expert > previous_expert);
      if (eligible && (selected < 0 || key > best)) {
        best = key;
        selected = expert;
        selected_score = score;
      }
    }
    float numerator = exp(selected_score - max_score);
    int4 route = ucl::Init<int4>(0);
    route.x = selected;
    route.y = ucl::Reinterpret<float, int>(numerator);
    route.z = ucl::Reinterpret<float, int>(all_sum);
    args.dst.Write(route, 0, 0, row * args.count + slot);
    previous_key = best;
    previous_expert = selected;
  }
}
)";
    builder.AddGpuOperation({router}, routes, std::move(route), "onnx_qmoe_route");

    const auto activated = builder.AddTensor(flat(elements({rows, k, inter})), DataType::kFloat32);
    const auto add_packed_projection = [&](FixedGridOperation &op, const TensorHandle &weight,
                                          const TensorHandle &scales, const std::optional<TensorHandle> &bias,
                                          int pitch, int group_width, int groups) {
      op.AddSrcTensor("weight", weight.tensor_desc);
      op.AddSrcTensor("scales", scales.tensor_desc);
      if (bias) op.AddSrcTensor("bias", bias->tensor_desc);
      op.args_.AddInt("pitch", pitch);
      op.args_.AddInt("pack", pack);
      op.args_.AddInt("bits", bits);
      op.args_.AddInt("mask", (1 << bits) - 1);
      op.args_.AddInt("midpoint", 1 << (bits - 1));
      op.args_.AddInt("block", group_width);
      op.args_.AddInt("groups", groups);
      op.args_.AddInt("hidden", hidden);
      op.args_.AddInt("inter", inter);
      op.args_.AddInt("count", k);
    };
    // Packed expert bytes are consumed in place, one selected output row at a
    // time. The same low-bit decoding applies to both linear projections.
    const std::string dot = R"(
      int byte_index = weight_row * args.pitch + feature / args.pack;
      int word_index = byte_index / 4;
      uint word = ucl::Reinterpret<int, uint>(args.weight.Read(0, 0, word_index / 4)[word_index % 4]);
      int shift = (byte_index % 4) * 8 + (feature % args.pack) * args.bits;
      int q = ucl::Convert<int>((word >> ucl::Convert<uint>(shift)) & ucl::Convert<uint>(args.mask));
      int scale_index = weight_row * args.groups + feature / args.block;
      float scale = args.scales.Read(0, 0, scale_index / 4)[scale_index % 4];
      int index = source_base + feature;
      float source = args.source.Read(0, 0, index / 4)[index % 4];
      sum += source * (ucl::Convert<float>(q - args.midpoint) * scale);
)";
    const std::string bias = R"(
    sum += args.bias.Read(0, 0, weight_row / 4)[weight_row % 4];
)";
    auto first = FlatOutputProgram(activated);
    first->AddSrcTensor("source", values.tensor_desc);
    first->AddSrcTensor("routes", routes.tensor_desc);
    add_packed_projection(*first, w1, s1, b1, packed1, block1, g1);
    first->args_.AddInt("fc1", fc1);
    first->args_.AddInt("function", function);
    first->args_.AddInt("fusion", fusion);
    first->args_.AddFloat("alpha", activation[0]);
    first->args_.AddFloat("beta", activation[1]);
    first->args_.AddFloat("limit", activation[2]);
    first->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int at = slice * 4 + lane;
    if (at >= args.dst.Channels()) continue;
    int route_index = at / args.inter;
    int column = at % args.inter;
    int expert = args.routes.Read(0, 0, route_index).x;
    int source_base = (route_index / args.count) * args.hidden;
    float gate = 0.0f;
    float linear = 0.0f;
    int projections = 1;
    if (args.fusion != 0) {
      projections = 2;
    }
    for (int branch = 0; branch < projections; ++branch) {
      int weight_row = expert * args.fc1 + column;
      if (args.fusion == 1) {
        weight_row = expert * args.fc1 + 2 * column + branch;
      } else if (args.fusion == 2) {
        weight_row += branch * args.inter;
      }
      float sum = 0.0f;
      for (int feature = 0; feature < args.hidden; ++feature) {
)" + dot + "}\n" + (b1 ? bias : "") + R"(
      if (branch == 0) {
        gate = sum;
      } else {
        linear = sum;
      }
    }
    if (args.function == 0) {
      gate = max(0.0f, gate);
    } else if (args.function == 1) {
      gate = 0.5f * gate * (1.0f + tanh(0.7978845608f * (gate + 0.044715f * gate * gate * gate)));
    } else if (args.function == 2) {
      gate = gate / (1.0f + exp(-gate));
    } else if (args.function == 3) {
      gate = min(gate, args.limit);
      linear = clamp(linear, -args.limit, args.limit);
      gate = gate / (1.0f + exp(-args.alpha * gate)) * (linear + args.beta);
    }
    result[lane] = gate;
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    std::vector<TensorHandle> first_inputs = {values, routes, w1, s1};
    if (b1) first_inputs.push_back(*b1);
    builder.AddGpuOperation(first_inputs, activated, std::move(first), "onnx_qmoe_project_in");

    const int output_count = elements({rows, hidden});
    auto output = builder.AddTensor(flat(output_count), DataType::kFloat32);
    auto second = FlatOutputProgram(output);
    second->AddSrcTensor("source", activated.tensor_desc);
    second->AddSrcTensor("routes", routes.tensor_desc);
    add_packed_projection(*second, w2, s2, b2, packed2, block2, g2);
    second->args_.AddInt("normalize", normalize);
    second->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int at = slice * 4 + lane;
    if (at >= args.dst.Channels()) continue;
    int row = at / args.hidden;
    int column = at % args.hidden;
    float mixture = 0.0f;
    float denominator = 0.0f;
    if (args.normalize == 0) {
      denominator = ucl::Reinterpret<int, float>(args.routes.Read(0, 0, row * args.count).z);
    } else {
      for (int slot = 0; slot < args.count; ++slot) {
        denominator += ucl::Reinterpret<int, float>(args.routes.Read(0, 0, row * args.count + slot).y);
      }
    }
    for (int slot = 0; slot < args.count; ++slot) {
      int route_index = row * args.count + slot;
      int4 routing = args.routes.Read(0, 0, route_index);
      float weight = ucl::Reinterpret<int, float>(routing.y) / denominator;
      int source_base = route_index * args.inter;
      int weight_row = routing.x * args.hidden + column;
      float sum = 0.0f;
      for (int feature = 0; feature < args.inter; ++feature) {
)" + dot + "}\n" + (b2 ? bias : "") + R"(
      mixture += weight * sum;
    }
    result[lane] = mixture;
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    std::vector<TensorHandle> second_inputs = {activated, routes, w2, s2};
    if (b2) second_inputs.push_back(*b2);
    builder.AddGpuOperation(second_inputs, output, std::move(second), "onnx_qmoe_project_out");
    if (storage) output = PackFloat16Words(builder, output, output_count, storage == 2);
    graph->outputs = {output.id};
    graph->output_ports = {{output.tensor_desc.GetBHWCShape(),
                            storage ? DataType::kInt32 : DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift QMoE", builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_block_fp8_matmul(const int32_t geometry[5], char *error,
                                   size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry || geometry[3] <= 0 || geometry[4] < 0 || geometry[4] > 7) {
      throw std::invalid_argument("ML Drift block FP8 MatMul requires valid block geometry");
    }
    const int rows = geometry[0], k = geometry[1], n = geometry[2];
    const int block = geometry[3], flags = geometry[4];
    const bool bfloat = (flags & 1) != 0;
    const int32_t x_dims[] = {rows, k}, w_dims[] = {n, k}, y_dims[] = {rows, n};
    const int x_count = Channels(x_dims, 2);
    const int w_count = Channels(w_dims, 2);
    const int y_count = Channels(y_dims, 2);
    const int groups = 1 + (k - 1) / block;
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto bind = [&](int channels, DataType dtype) {
      const BHWC shape(1, 1, 1, channels);
      const auto input = builder.AddTensor(shape, dtype);
      graph->inputs.push_back(input.id);
      graph->input_ports.push_back({shape, dtype});
      return input;
    };
    const auto packed_input = bind((x_count + 1) / 2, DataType::kInt32);
    const auto packed_weight = bind((w_count + 3) / 4, DataType::kInt32);
    const auto weight_scales = bind(n * groups, DataType::kFloat32);
    const auto round_storage = [&](const TensorHandle &values, int count) {
      return UnpackFloat16Words(builder, PackFloat16Words(builder, values, count, bfloat),
                                count, bfloat);
    };
    auto input = UnpackFloat16Words(builder, packed_input, x_count, bfloat);
    if (flags & 2) {
      const auto scale = bind(1, DataType::kFloat32);
      const auto quantized = builder.AddTensor(BHWC(1, 1, 1, x_count), DataType::kFloat32);
      auto op = FlatOutputProgram(quantized);
      op->AddSrcTensor("src", input.tensor_desc);
      op->AddSrcTensor("scale", scale.tensor_desc);
      op->code_ += R"(
  float factor = args.scale.Read(0, 0, 0).x;
  float4 data = args.src.Read(0, 0, slice);
  float4 values = ucl::Init<float4>(0.0f);
  if (factor != 0.0f) {
    for (int lane = 0; lane < 4; ++lane) {
      float value = data[lane] / factor;
      uint bits = ucl::Reinterpret<float, uint>(value);
      if ((bits & 0x7fffffffu) > 0x7f800000u) {
        values[lane] = value;
        continue;
      }
      float magnitude = min(fabs(value), 448.0f);
      float step = 0.001953125f;
      if (magnitude >= 0.015625f) {
        uint exponent = (ucl::Reinterpret<float, uint>(magnitude) >> 23u) & 255u;
        step = ucl::Reinterpret<uint, float>((exponent - 3u) << 23u);
      }
      float scaled = magnitude / step;
      float base = floor(scaled);
      float fraction = scaled - base;
      if (fraction > 0.5f || (fraction == 0.5f && (ucl::Convert<int>(base) & 1) != 0)) {
        base += 1.0f;
      }
      float rounded = min(base * step, 448.0f);
      uint signed_bits = ucl::Reinterpret<float, uint>(rounded) | (bits & 0x80000000u);
      values[lane] = ucl::Reinterpret<uint, float>(signed_bits) * factor;
    }
  }
  args.dst.Write(values, 0, 0, slice);
}
)";
      builder.AddGpuOperation({input, scale}, quantized, std::move(op), "onnx_fp8_activation_qdq");
      input = round_storage(quantized, x_count);
    }

    const auto weight = builder.AddTensor(BHWC(1, 1, 1, w_count), DataType::kFloat32);
    auto unpack = FlatOutputProgram(weight);
    unpack->AddSrcTensor("packed_weights", packed_weight.tensor_desc);
    unpack->AddSrcTensor("scales", weight_scales.tensor_desc);
    unpack->args_.AddInt("k", k);
    unpack->args_.AddInt("block", block);
    unpack->args_.AddInt("groups", groups);
    unpack->args_.AddInt("nan_bits", 0x7fc00000);
    unpack->code_ += R"(
  float4 values = ucl::Init<float4>(0.0f);
  int4 words = args.packed_weights.Read(0, 0, slice / 4);
  uint raw = ucl::Reinterpret<int, uint>(words[slice % 4]);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    uint code = (raw >> ucl::Convert<uint>(lane * 8)) & 255u;
    uint sign = (code & 128u) << 24u;
    uint exponent = (code >> 3u) & 15u;
    uint mantissa = code & 7u;
    float magnitude = ucl::Convert<float>(mantissa) * 0.001953125f;
    if (exponent != 0u) {
      magnitude = ucl::Reinterpret<uint, float>(((exponent + 120u) << 23u) | (mantissa << 20u));
    }
    if (exponent == 15u && mantissa == 7u) {
      magnitude = ucl::Reinterpret<int, float>(args.nan_bits);
    }
    float signed_value = ucl::Reinterpret<uint, float>(ucl::Reinterpret<float, uint>(magnitude) | sign);
    int scale_index = (index / args.k) * args.groups + (index % args.k) / args.block;
    values[lane] = signed_value * args.scales.Read(0, 0, scale_index / 4)[scale_index % 4];
  }
  args.dst.Write(values, 0, 0, slice);
}
)";
    builder.AddGpuOperation({packed_weight, weight_scales}, weight, std::move(unpack),
                            "onnx_block_fp8_dequantize");
    const auto weights_nk = builder.Reshape(round_storage(weight, w_count), BHWC(1, 1, n, k));
    const auto weights_kn = builder.Transpose(weights_nk, BHWC(0, 1, 3, 2));
    const auto left = builder.Reshape(input, BHWC(1, 1, rows, k));
    const auto product = builder.BatchedMatMul(left, weights_kn);
    nxrt_drift::Check("Lower ML Drift block FP8 MatMul projection", product.status());
    auto output = builder.Reshape(*product, BHWC(1, 1, 1, y_count));
    if (flags & 4) {
      const auto packed_bias = bind((n + 1) / 2, DataType::kInt32);
      const auto bias = UnpackFloat16Words(builder, packed_bias, n, bfloat);
      const auto matrix = builder.Reshape(round_storage(output, y_count), BHWC(1, 1, rows, n));
      output = builder.Reshape(builder.Add(matrix, bias), BHWC(1, 1, 1, y_count));
    }
    const auto packed_output = PackFloat16Words(builder, output, y_count, bfloat);
    graph->outputs = {packed_output.id};
    graph->output_ports = {{packed_output.tensor_desc.GetBHWCShape(), DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift block FP8 MatMul",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_block_fp4_matmul(const int32_t geometry[5], char *error,
                                   size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry || geometry[0] <= 0 || geometry[1] < 0 || (geometry[1] & 1) != 0 ||
        geometry[2] <= 0 || geometry[3] <= 0 || geometry[4] < 0 || geometry[4] > 3) {
      throw std::invalid_argument("ML Drift block FP4 MatMul requires valid row, even K, and block geometry");
    }
    const int rows = geometry[0], k = geometry[1], n = geometry[2], block = geometry[3];
    const bool bfloat = (geometry[4] & 1) != 0, has_bias = (geometry[4] & 2) != 0;
    const int32_t y_dims[] = {rows, n};
    const int y_count = Channels(y_dims, 2);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto bind = [&](int channels, DataType dtype) {
      const BHWC shape(1, 1, 1, channels);
      const auto input = builder.AddTensor(shape, dtype);
      graph->inputs.push_back(input.id);
      graph->input_ports.push_back({shape, dtype});
      return input;
    };
    const auto round_storage = [&](const TensorHandle &source, int count) {
      return UnpackFloat16Words(builder, PackFloat16Words(builder, source, count, bfloat),
                                count, bfloat);
    };
    TensorHandle output;
    if (k != 0) {
      const int32_t x_dims[] = {rows, k}, w_dims[] = {n, k};
      const int x_count = Channels(x_dims, 2), w_count = Channels(w_dims, 2);
      const int groups = 1 + (k - 1) / block;
      const auto activation = bind((x_count + 1) / 2, DataType::kInt32);
      const auto weights = bind((w_count + 7) / 8, DataType::kInt32);
      const auto scales = bind((n * groups + 3) / 4, DataType::kInt32);
      const auto global_scale = bind(1, DataType::kFloat32);
      const auto decoded = builder.AddTensor(BHWC(1, 1, 1, w_count), DataType::kFloat32);
      auto op = FlatOutputProgram(decoded);
      op->AddSrcTensor("weights", weights.tensor_desc);
      op->AddSrcTensor("scales", scales.tensor_desc);
      op->AddSrcTensor("global_scale", global_scale.tensor_desc);
      op->args_.AddInt("k", k);
      op->args_.AddInt("block", block);
      op->args_.AddInt("groups", groups);
      op->args_.AddInt("nan_bits", 0x7fc00000);
      op->code_ += R"(
  int word = slice / 2;
  uint weight_word = ucl::Reinterpret<int, uint>(args.weights.Read(0, 0, word / 4)[word % 4]);
  float global_scale = args.global_scale.Read(0, 0, 0).x;
  float4 result = args.dst::zero_value;
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    uint shift = ucl::Convert<uint>(4 * (index % 8));
    uint nibble = (weight_word >> shift) & 15u;
    uint exponent = (nibble >> 1u) & 3u;
    uint fraction = nibble & 1u;
    uint sign = (nibble & 8u) << 28u;
    uint magnitude = fraction == 0u ? 0u : 0x3f000000u;
    if (exponent != 0u) {
      magnitude = ((exponent + 126u) << 23u) | (fraction << 22u);
    }
    float decoded = ucl::Reinterpret<uint, float>(sign | magnitude);

    // Each logical K element chooses its own block; a nibble pair may
    // straddle a block boundary when the block size is odd.
    int scale_index = (index / args.k) * args.groups + (index % args.k) / args.block;
    int scale_word = scale_index / 4;
    uint raw = ucl::Reinterpret<int, uint>(args.scales.Read(0, 0, scale_word / 4)[scale_word % 4]);
    uint code = (raw >> ucl::Convert<uint>(8 * (scale_index % 4))) & 255u;
    uint exp8 = (code >> 3u) & 15u;
    uint mantissa = code & 7u;
    float scale = ucl::Convert<float>(mantissa) * 0.001953125f;
    if (exp8 != 0u) {
      scale = ucl::Reinterpret<uint, float>(((exp8 + 120u) << 23u) | (mantissa << 20u));
    }
    if (exp8 == 15u && mantissa == 7u) {
      scale = ucl::Reinterpret<int, float>(args.nan_bits);
    }
    scale = ucl::Reinterpret<uint, float>(ucl::Reinterpret<float, uint>(scale) | ((code & 128u) << 24u));
    result[lane] = decoded * (scale * global_scale);
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
      builder.AddGpuOperation({weights, scales, global_scale}, decoded, std::move(op),
                              "onnx_block_fp4_dequantize");
      const auto weights_nk = builder.Reshape(round_storage(decoded, w_count), BHWC(1, 1, n, k));
      const auto weights_kn = builder.Transpose(weights_nk, BHWC(0, 1, 3, 2));
      const auto left = builder.Reshape(UnpackFloat16Words(builder, activation, x_count, bfloat),
                                       BHWC(1, 1, rows, k));
      const auto product = builder.BatchedMatMul(left, weights_kn);
      nxrt_drift::Check("Lower ML Drift block FP4 MatMul projection", product.status());
      output = builder.Reshape(*product, BHWC(1, 1, 1, y_count));
    } else {
      // Empty contraction gives zero before bias. Bind the global scale as
      // a source because GLES does not support a source-free graph.
      const auto global_scale = bind(1, DataType::kFloat32);
      output = builder.AddTensor(BHWC(1, 1, 1, y_count), DataType::kFloat32);
      auto fill = FlatOutputProgram(output);
      fill->AddSrcTensor("global_scale", global_scale.tensor_desc);
      fill->code_ += R"(
  uint raw = ucl::Reinterpret<float, uint>(args.global_scale.Read(0, 0, 0).x);
  float zero = ucl::Reinterpret<uint, float>(raw & 0u);
  args.dst.Write(ucl::Init<float4>(zero), 0, 0, slice);
}
)";
      builder.AddGpuOperation({global_scale}, output, std::move(fill), "onnx_block_fp4_empty_product");
    }
    if (has_bias) {
      const auto bias = UnpackFloat16Words(builder, bind((n + 1) / 2, DataType::kInt32), n, bfloat);
      const auto product = builder.Reshape(round_storage(output, y_count), BHWC(1, 1, rows, n));
      output = builder.Reshape(builder.Add(product, bias), BHWC(1, 1, 1, y_count));
    }
    const auto packed_output = PackFloat16Words(builder, output, y_count, bfloat);
    graph->outputs = {packed_output.id};
    graph->output_ports = {{packed_output.tensor_desc.GetBHWCShape(), DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift block FP4 MatMul",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_packed_grouped_matmul(const int32_t g[8], char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!g || g[0] <= 0 || g[1] <= 0 || g[2] <= 0 || g[3] <= 0 ||
        g[4] <= 0 || g[4] % g[3] != 0) {
      throw std::invalid_argument("ML Drift packed GroupedMatMul requires valid routed geometry");
    }
    const int reduction = g[0], width = g[1], groups = g[2], selections = g[3],
              routes = g[4], format = g[5], block = g[6], bytes = g[7];
    const auto [expected_block, expected_bytes] = GgufBlockLayout(format);
    if (!expected_bytes || bytes != expected_bytes ||
        block != expected_block || reduction % block ||
        int64_t(groups) * width > (INT32_MAX - 3) / reduction) {
      throw std::invalid_argument("ML Drift packed GroupedMatMul has unsupported format or size");
    }
    const int64_t elements = int64_t(groups) * width * reduction;
    if (
        elements / block * bytes > INT32_MAX - 3 ||
        int64_t(routes / selections) * reduction > INT32_MAX - 3 ||
        int64_t(routes) * width > INT32_MAX - 3) {
      throw std::invalid_argument("ML Drift packed GroupedMatMul has unsupported format or size");
    }
    const int packed_bytes = static_cast<int>(elements / block * bytes);
    const int32_t output_dims[] = {routes, width};
    const int lanes = Channels(output_dims, 2);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto bind = [&](int count, DataType type) {
      const BHWC shape(1, 1, 1, count);
      const auto input = builder.AddTensor(shape, type);
      graph->inputs.push_back(input.id);
      graph->input_ports.push_back({shape, type});
      return input;
    };
    const auto indices = bind(routes, DataType::kInt32);
    const auto activation = bind((routes / selections) * reduction, DataType::kFloat32);
    const auto weights = bind((packed_bytes + 3) / 4, DataType::kInt32);
    const BHWC output_shape(1, 1, 1, lanes);
    const auto output = builder.AddTensor(output_shape, DataType::kFloat32);
    auto dot = FlatOutputProgram(output);
    dot->AddSrcTensor("indices", indices.tensor_desc);
    dot->AddSrcTensor("x", activation.tensor_desc);
    dot->AddSrcTensor("src", weights.tensor_desc);
    dot->args_.AddInt("selections", selections);
    dot->args_.AddInt("width", width);
    dot->args_.AddInt("reduction", reduction);
    dot->args_.AddInt("block", block);
    dot->args_.AddInt("bytes", bytes);
    dot->code_ += R"(
  float4 value = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int route = index / args.width;
    int column = index % args.width;
    int token = route / args.selections;
    int group = args.indices.Read(0, 0, route / 4)[route % 4];
    int weight_base = (group * args.width + column) * args.reduction;
    float sum = 0.0f;
    for (int k = 0; k < args.reduction; ++k) {
      int x_index = token * args.reduction + k;
      int weight_index = weight_base + k;
      int i = weight_index % args.block;
      int base = (weight_index / args.block) * args.bytes;
      float4 result = ucl::Init<float4>(0.0f);
)" + GgufDecodeProgram(format) + R"(
      float x = args.x.Read(0, 0, x_index / 4)[x_index % 4];
      sum += x * result[lane];
    }
    value[lane] = sum;
  }
  args.dst.Write(value, 0, 0, slice);
}
)";
    builder.AddGpuOperation({indices, activation, weights}, output, std::move(dot),
                            "nxrt_packed_grouped_matmul");
    graph->outputs = {output.id};
    graph->output_ports = {{output_shape, DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift packed GroupedMatMul",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    if (model.nodes.size() != 1 || !model.const_tensors.empty() ||
        !model.subgraphs.empty()) {
      throw std::runtime_error(
          "ML Drift packed GroupedMatMul must contain one direct GPU operation without weight intermediates");
    }
    for (const auto &entry : model.tensors) {
      const auto id = entry.first;
      if (id != indices.id && id != activation.id && id != weights.id && id != output.id) {
        throw std::runtime_error(
            "ML Drift packed GroupedMatMul introduced an intermediate tensor; keep weights packed");
      }
    }
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->input_ports.back().borrowed_host_input =
        graph->backend->ConfigureBorrowedHostInput(options, weights.id, weights.tensor_desc);
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_grouped_matmul(const int32_t g[8], char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!g || g[0] < 0 || g[1] <= 0 || g[2] <= 0 || g[3] <= 0 || g[4] <= 0 ||
        g[4] % g[3] != 0 || g[5] < 0 || g[5] > 1 || g[6] < 0 || g[6] > 1 ||
        g[7] < 0 || g[7] > 2) {
      throw std::invalid_argument("ML Drift GroupedMatMul requires valid routed geometry");
    }
    const int reduction = g[0], width = g[1], groups = g[2], selections = g[3],
              routes = g[4], storage = g[7];
    const bool transposed = g[5] != 0, bias = g[6] != 0, packed = storage != 0;
    const bool bfloat = storage == 2;
    const int32_t output_dims[] = {routes, width};
    const int lanes = Channels(output_dims, 2);
    const auto dtype = packed ? DataType::kInt32 : DataType::kFloat32;
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto bind_words = [&](int count, DataType type) {
      const BHWC shape(1, 1, 1, count);
      const auto input = builder.AddTensor(shape, type);
      graph->inputs.push_back(input.id);
      graph->input_ports.push_back({shape, type});
      return input;
    };
    const auto bind = [&](int count) {
      auto input = bind_words(packed ? (count + 1) / 2 : count, dtype);
      return packed ? UnpackFloat16Words(builder, input, count, bfloat) : input;
    };
    const auto indices = bind_words(routes, DataType::kInt32);
    const BHWC output_shape(1, 1, 1, lanes);
    auto result = builder.AddTensor(output_shape, DataType::kFloat32);
    auto dot = FlatOutputProgram(result);
    std::vector<TensorHandle> inputs{indices};
    if (reduction != 0) {
      const int32_t input_dims[] = {routes / selections, reduction};
      const int32_t weight_dims[] = {groups, reduction, width};
      auto x = bind(Channels(input_dims, 2));
      auto w = bind(Channels(weight_dims, 3));
      dot->AddSrcTensor("indices", indices.tensor_desc);
      dot->AddSrcTensor("x", x.tensor_desc);
      dot->AddSrcTensor("weights", w.tensor_desc);
      dot->args_.AddInt("selections", selections);
      dot->args_.AddInt("width", width);
      dot->args_.AddInt("reduction", reduction);
      inputs.insert(inputs.end(), {x, w});
    }
    dot->code_ += R"(
  float4 value = ucl::Init<float4>(0.0f);
)";
    if (reduction != 0) {
      dot->code_ += R"(
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int route = index / args.width;
    int column = index % args.width;
    int token = route / args.selections;
    int group = args.indices.Read(0, 0, route / 4)[route % 4];
    int weight_base = group * args.width * args.reduction;
    float sum = 0.0f;
    for (int k = 0; k < args.reduction; ++k) {
      int x_index = token * args.reduction + k;
)";
      if (transposed) {
        dot->code_ += "      int w_index = weight_base + column * args.reduction + k;\n";
      } else {
        dot->code_ += "      int w_index = weight_base + k * args.width + column;\n";
      }
      dot->code_ += R"(
      float x = args.x.Read(0, 0, x_index / 4)[x_index % 4];
      float w = args.weights.Read(0, 0, w_index / 4)[w_index % 4];
      sum += x * w;
    }
    value[lane] = sum;
  }
)";
    }
    dot->code_ += "  args.dst.Write(value, 0, 0, slice);\n}\n";
    if (reduction == 0) {
      // Declare the runtime routing port even when only the optional bias uses it.
      dot->AddSrcTensor("indices", indices.tensor_desc);
    }
    builder.AddGpuOperation(inputs, result, std::move(dot), "onnx_grouped_matmul");
    if (bias) {
      const int32_t bias_dims[] = {groups, width};
      auto bank = bind(Channels(bias_dims, 2));
      if (packed && reduction != 0) {
        // The MatMul result is stored in T before the optional ONNX Add.
        result = UnpackFloat16Words(
            builder, PackFloat16Words(builder, result, lanes, bfloat), lanes, bfloat);
      }
      auto added = builder.AddTensor(output_shape, DataType::kFloat32);
      auto add = FlatOutputProgram(added);
      add->AddSrcTensor("x", result.tensor_desc);
      add->AddSrcTensor("indices", indices.tensor_desc);
      add->AddSrcTensor("bias", bank.tensor_desc);
      add->args_.AddInt("width", width);
      add->code_ += R"(
  float4 result = args.x.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int route = index / args.width;
    int group = args.indices.Read(0, 0, route / 4)[route % 4];
    int b = group * args.width + index % args.width;
    result[lane] += args.bias.Read(0, 0, b / 4)[b % 4];
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
      builder.AddGpuOperation({result, indices, bank}, added, std::move(add),
                              "onnx_grouped_matmul_bias");
      result = added;
    }
    if (packed) result = PackFloat16Words(builder, result, lanes, bfloat);
    graph->outputs = {result.id};
    graph->output_ports = {{result.tensor_desc.GetBHWCShape(), dtype}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift GroupedMatMul",
                     builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

enum class NormalizationKind { Layer, Instance, Group, Rms, SimplifiedRms };

static NxrtDriftGraph *CompileNormalization(const NxrtDriftNormalization *g,
                                           NormalizationKind kind, char *error,
                                           size_t error_size) {
  try {
    using namespace ml_drift;
    const bool instance = kind == NormalizationKind::Instance;
    const bool group = kind == NormalizationKind::Group;
    const bool simplified = kind == NormalizationKind::SimplifiedRms;
    const bool rms = kind == NormalizationKind::Rms || simplified;
    const char *op = instance ? "InstanceNormalization"
                     : group ? "GroupNormalization"
                     : simplified ? "SimplifiedLayerNormalization"
                     : rms ? "RMSNormalization" : "LayerNormalization";
    const std::string context = std::string("ML Drift ") + op;
    if (!g || g->rows <= 0 || g->columns <= 0 || g->flags < 0 || g->flags > 7 ||
        g->storage < 0 || g->storage > 2 ||
        ((instance || group) && (g->flags != 1 || g->storage == 0)) ||
        g->stash < 0 || g->stash > 2 || g->scale_storage < 0 || g->scale_storage > 2 ||
        (!rms && g->storage != g->scale_storage) ||
        (kind == NormalizationKind::Rms && (g->flags != 0 || g->stat_storage != 0)) ||
        (simplified && ((g->flags != 0 && g->flags != 4) || g->stash != 0 ||
                        g->stat_storage != g->storage))) {
      throw std::invalid_argument(context + " has invalid geometry");
    }
    const float epsilon = std::bit_cast<float>(g->epsilon_bits);
    if (!std::isfinite(epsilon) || epsilon < 0.0f) {
      throw std::invalid_argument(context + " requires finite nonnegative epsilon");
    }
    const int count = Channels(g->input, 4);
    if (int64_t(g->rows) * g->columns != count) {
      throw std::invalid_argument(context + " axis geometry disagrees with X");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    const auto &gpu = graph->backend->Info();
    GpuModelBuilder builder(gpu, ModelHints(), CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    const auto shape_of = [](const int32_t *dims) {
      return BHWC(dims[0], dims[1], dims[2], dims[3]);
    };
    const auto reshape = [&](const TensorHandle &value, const BHWC &shape) {
      return value.tensor_desc.GetBHWCShape() == shape ? value : builder.Reshape(value, shape);
    };
    const auto bind = [&](const int32_t *dims, int storage) {
      const bool packed = storage != 0;
      const auto port_type = packed ? DataType::kInt32 : DataType::kFloat32;
      const int elements = Channels(dims, 4);
      const BHWC port_shape(1, 1, 1, packed ? (elements + 1) / 2 : elements);
      auto port = builder.AddTensor(port_shape, port_type);
      graph->inputs.push_back(port.id);
      graph->input_ports.push_back({port_shape, port_type});
      return packed ? UnpackFloat16Words(builder, port, elements, storage == 2) : port;
    };
    const auto affine = [&](const int32_t *dims, int storage) {
      for (int i = 0; i < 4; ++i) {
        if (dims[i] != 1 && dims[i] != g->input[i]) {
          throw std::invalid_argument(context + " affine shape cannot broadcast to X");
        }
      }
      return reshape(bind(dims, storage), shape_of(dims));
    };
    const BHWC matrix(1, 1, g->rows, g->columns);
    const BHWC scalar(1, 1, 1, 1);
    const BHWC output_shape = shape_of(g->input);
    const BHWC flat(1, 1, 1, count);
    const auto round_to = [&](const TensorHandle &value, int storage) {
      if (storage == 0) return value;
      const auto shape = value.tensor_desc.GetBHWCShape();
      const int elements = shape.DimensionsProduct();
      const BHWC packed_flat(1, 1, 1, elements);
      const bool bfloat = storage == 2;
      const auto words = PackFloat16Words(builder, reshape(value, packed_flat),
                                         elements, bfloat);
      return reshape(UnpackFloat16Words(builder, words, elements, bfloat), shape);
    };
    const auto round_stash = [&](const TensorHandle &value) {
      return round_to(value, g->stash);
    };
    const auto x = reshape(bind(g->input, g->storage), matrix);
    const auto compute = (group || rms) && g->stash != g->storage ? round_stash(x) : x;
    const auto reduce_mean = [&](const TensorHandle &value) {
      return round_stash(builder.Reduce(value, Reduce::Type::kMean, {Axis::kChannels}));
    };
    const auto scale = affine(g->scale, g->scale_storage);
    TensorHandle mean;
    auto centered = compute;
    if (!rms) {
      mean = reduce_mean(compute);
      centered = round_stash(LowerBinary(builder, compute, mean, NXRT_DRIFT_SUB));
    }
    if (instance) {
      const auto residual = reduce_mean(centered);
      centered = LowerBinary(builder, centered, residual, NXRT_DRIFT_SUB);
    }
    TensorHandle variance;
    if (group) {
      // Both ONNX versions express variance as E[X²] - E[X]².
      const auto squared = round_stash(LowerBinary(builder, compute, compute, NXRT_DRIFT_MUL));
      const auto mean_squared = reduce_mean(squared);
      const auto squared_mean = round_stash(LowerBinary(builder, mean, mean, NXRT_DRIFT_MUL));
      variance = round_stash(LowerBinary(builder, mean_squared, squared_mean, NXRT_DRIFT_SUB));
    } else {
      const auto squared = round_stash(LowerBinary(builder, centered, centered, NXRT_DRIFT_MUL));
      variance = reduce_mean(squared);
    }
    const auto eps = round_stash(builder.AddConstantTensor(
        nxrt_drift::InputTensor(scalar, &epsilon), DataType::kFloat32));
    const auto stable = round_stash(LowerBinary(builder, variance, eps, NXRT_DRIFT_ADD));
    const auto stddev = round_stash(LowerUnary(builder, stable, NXRT_DRIFT_SQRT, gpu));
    TensorHandle inverse;
    TensorHandle normalized;
    if (kind == NormalizationKind::Layer || (g->flags & 4)) {
      inverse = LowerUnary(builder, stddev, NXRT_DRIFT_RECIPROCAL, gpu);
    }
    if (kind == NormalizationKind::Layer) {
      normalized = LowerBinary(builder, centered, inverse, NXRT_DRIFT_MUL);
    } else {
      normalized = round_stash(LowerBinary(builder, centered, stddev, NXRT_DRIFT_DIV));
    }
    const auto round_storage = [&](const TensorHandle &value) {
      return (instance || simplified) ? value : round_to(value, g->scale_storage);
    };
    // LayerNormalization stores each affine stage in T. InstanceNormalization
    // keeps the spatial reduction and affine work in FP32 until the final cast.
    auto y = LowerBinary(builder, round_storage(reshape(normalized, output_shape)),
                         scale, NXRT_DRIFT_MUL);
    if (g->flags & 1) {
      const auto bias = affine(g->bias, g->storage);
      y = LowerBinary(builder, round_storage(y), bias, NXRT_DRIFT_ADD);
    }
    y = reshape(y, flat);
    const int output_storage = simplified ? g->storage : g->scale_storage;
    const bool packed_output = output_storage != 0;
    if (packed_output) y = PackFloat16Words(builder, y, count, output_storage == 2);
    graph->outputs = {y.id};
    graph->output_ports = {{y.tensor_desc.GetBHWCShape(),
                            packed_output ? DataType::kInt32 : DataType::kFloat32}};
    const auto add_statistic = [&](const TensorHandle &value) {
      const BHWC shape(1, 1, 1, g->rows);
      auto handle = reshape(value, shape);
      const bool packed = g->stat_storage != 0;
      if (packed) handle = PackFloat16Words(builder, handle, g->rows, g->stat_storage == 2);
      graph->outputs.push_back(handle.id);
      graph->output_ports.push_back({handle.tensor_desc.GetBHWCShape(),
                                    packed ? DataType::kInt32 : DataType::kFloat32});
    };
    if (g->flags & 2) add_statistic(mean);
    if (g->flags & 4) add_statistic(inverse);
    GpuModel model;
    nxrt_drift::Check(("Finalize " + context).c_str(),
                     builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *nxrt_drift_compile_layer_normalization(
    const NxrtDriftNormalization *g, char *error, size_t error_size) {
  return CompileNormalization(g, NormalizationKind::Layer, error, error_size);
}

extern "C" NxrtDriftGraph *nxrt_drift_compile_instance_normalization(
    const NxrtDriftNormalization *g, char *error, size_t error_size) {
  return CompileNormalization(g, NormalizationKind::Instance, error, error_size);
}

extern "C" NxrtDriftGraph *nxrt_drift_compile_group_normalization(
    const NxrtDriftNormalization *g, char *error, size_t error_size) {
  return CompileNormalization(g, NormalizationKind::Group, error, error_size);
}

extern "C" NxrtDriftGraph *nxrt_drift_compile_rms_normalization(
    const NxrtDriftNormalization *g, char *error, size_t error_size) {
  return CompileNormalization(g, NormalizationKind::Rms, error, error_size);
}

extern "C" NxrtDriftGraph *nxrt_drift_compile_simplified_rms_normalization(
    const NxrtDriftNormalization *g, char *error, size_t error_size) {
  return CompileNormalization(g, NormalizationKind::SimplifiedRms, error, error_size);
}

enum class PackedNormalization { Lp, Softmax, LogSoftmax };

static NxrtDriftGraph *CompilePackedNormalization(
    int32_t count, int32_t length, int32_t inner, int32_t storage,
    PackedNormalization operation, int32_t power, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    const char *name = operation == PackedNormalization::Lp ? "LpNormalization"
                       : operation == PackedNormalization::Softmax ? "Softmax" : "LogSoftmax";
    const std::string context = std::string("ML Drift packed ") + name;
    const int64_t stride = int64_t(length) * inner;
    if (count <= 0 || count > std::numeric_limits<int32_t>::max() - 3 ||
        length <= 0 || inner <= 0 || stride > count || count % stride != 0 ||
        (storage != 1 && storage != 2)) {
      throw std::invalid_argument(context + " has invalid axis geometry or storage");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(), CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    const BHWC packed_shape(1, 1, 1, (count + 1) / 2);
    const bool bfloat = storage == 2;
    const auto input = builder.AddTensor(packed_shape, DataType::kInt32);
    const auto values = UnpackFloat16Words(builder, input, count, bfloat);
    const BHWC axis_shape(1, static_cast<int>(count / stride), length, inner);
    const auto shaped = builder.Reshape(values, axis_shape);
    TensorHandle normalized;
    if (operation == PackedNormalization::Lp) {
      const int32_t parameters[] = {2, power};
      normalized = LpNormalization(builder, shaped, parameters,
                                    FloatBinaryAction::kNormalizeToZero);
    } else {
      normalized = AxisSoftmax(builder, shaped, Axis::kWidth,
                               operation == PackedNormalization::LogSoftmax, true);
    }
    const auto output = PackFloat16Words(
        builder, builder.Reshape(normalized, BHWC(1, 1, 1, count)), count, bfloat);
    graph->inputs = {input.id};
    graph->outputs = {output.id};
    graph->input_ports = graph->output_ports = {{packed_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check(("Finalize " + context).c_str(),
                     builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *nxrt_drift_compile_lp_normalization(
    int32_t count, int32_t length, int32_t inner, int32_t storage, int32_t power,
    char *error, size_t error_size) {
  return CompilePackedNormalization(count, length, inner, storage,
                                    PackedNormalization::Lp, power, error, error_size);
}

extern "C" NxrtDriftGraph *nxrt_drift_compile_softmax(
    int32_t count, int32_t length, int32_t inner, int32_t storage, int32_t logarithmic,
    char *error, size_t error_size) {
  if (logarithmic != 0 && logarithmic != 1) {
    SetError(error, error_size, "ML Drift packed Softmax logarithmic flag must be 0 or 1");
    return nullptr;
  }
  const auto op = logarithmic ? PackedNormalization::LogSoftmax : PackedNormalization::Softmax;
  return CompilePackedNormalization(count, length, inner, storage, op, 0, error, error_size);
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_log_cum_sum_exp(int32_t count, int32_t length, int32_t inner,
                                 int32_t storage, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (count <= 0 || count > INT32_MAX - 3 || length <= 0 || inner <= 0 ||
        int64_t(length) * inner > count || count % (length * inner) != 0 ||
        storage < 0 || storage > 2) {
      throw std::invalid_argument("ML Drift LogCumSumExp requires valid flat scan geometry");
    }
    const bool packed = storage != 0;
    const auto dtype = packed ? DataType::kInt32 : DataType::kFloat32;
    const BHWC port_shape(1, 1, 1, packed ? (count + 1) / 2 : count);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto input = builder.AddTensor(port_shape, dtype);
    graph->inputs = {input.id};
    graph->input_ports = {{port_shape, dtype}};
    // An axis of length one has no work and preserves the original bit pattern.
    auto values = input;
    if (length == 1) {
      values = builder.AddTensor(port_shape, dtype);
      auto copy = FlatOutputProgram(values);
      copy->AddSrcTensor("src", input.tensor_desc);
      copy->code_ += R"(
  args.dst.Write(args.src.Read(0, 0, slice), 0, 0, slice);
}
)";
      builder.AddGpuOperation({input}, values, std::move(copy), "onnx_log_cum_sum_exp_identity");
    } else {
      if (packed) values = UnpackFloat16Words(builder, values, count, storage == 2);
      const BHWC value_shape(1, 1, 1, count);
      // Keep max and shifted sum separate across the scan to avoid dropping
      // a small contribution when the running log result has a large offset.
      // The sum excludes one maximum so the final log1p preserves small tails.
      std::optional<TensorHandle> tails;
      for (int64_t distance = 1; distance < length; distance *= 2) {
        auto maximum = builder.AddTensor(value_shape, DataType::kFloat32);
        auto tail = builder.AddTensor(value_shape, DataType::kFloat32);
        auto scan = FlatOutputProgram(maximum);
        scan->AddDstTensor("dst_tail", tail.tensor_desc);
        scan->AddSrcTensor("src", values.tensor_desc);
        std::vector<TensorHandle> sources{values};
        if (tails) {
          scan->AddSrcTensor("src_tail", tails->tensor_desc);
          sources.push_back(*tails);
        }
        scan->args_.AddInt("inner", inner);
        scan->args_.AddInt("length", length);
        scan->args_.AddInt("distance", static_cast<int>(distance));
        scan->code_ += R"(
  float4 high = args.src.Read(0, 0, slice);
  float4 tail = ucl::Init<float4>(0.0f);
)";
        if (tails) scan->code_ += "  tail = args.src_tail.Read(0, 0, slice);\n";
        scan->code_ += R"(
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int position = (index / args.inner) % args.length;
    if (position < args.distance) continue;
    int offset = index - args.distance * args.inner;
    float left = args.src.Read(0, 0, offset / 4)[offset % 4];
    float right = high[lane];
    float left_tail = 0.0f;
)";
        if (tails) scan->code_ += R"(
    left_tail = args.src_tail.Read(0, 0, offset / 4)[offset % 4];
)";
        scan->code_ += R"(
    uint left_bits = ucl::Reinterpret<float, uint>(left);
    uint right_bits = ucl::Reinterpret<float, uint>(right);
    uint left_abs = left_bits & 0x7fffffffu;
    uint right_abs = right_bits & 0x7fffffffu;
    // Test the encodings so backend fast math cannot hide NaNs or infinities.
    if (left_abs > 0x7f800000u) {
      high[lane] = left;
      tail[lane] = 0.0f;
    } else if (right_abs > 0x7f800000u) {
      tail[lane] = 0.0f;
    } else if (left_bits == 0x7f800000u || right_bits == 0xff800000u) {
      high[lane] = left;
      tail[lane] = left_tail;
    } else if (right_bits == 0x7f800000u || left_bits == 0xff800000u) {
      continue;
    } else if (left >= right) {
      high[lane] = left;
      tail[lane] = left_tail + exp(right - left) * (1.0f + tail[lane]);
    } else {
      tail[lane] += exp(left - right) * (1.0f + left_tail);
    }
  }
  args.dst.Write(high, 0, 0, slice);
  args.dst_tail.Write(tail, 0, 0, slice);
}
)";
        builder.AddGpuOperation(sources, std::vector<TensorHandle>{maximum, tail},
                                std::move(scan), "onnx_log_cum_sum_exp_scan");
        values = maximum;
        tails = tail;
      }
      const auto committed = builder.AddTensor(value_shape, DataType::kFloat32);
      auto finish = FlatOutputProgram(committed);
      finish->AddSrcTensor("maximum", values.tensor_desc);
      finish->AddSrcTensor("tail", tails->tensor_desc);
      finish->code_ += R"(
  float4 result = args.maximum.Read(0, 0, slice);
  float4 tails = args.tail.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    float x = tails[lane];
    if (x == 0.0f) continue;
    float correction;
    if (x <= 0.0625f) {
      correction = x * (1.0f + x * (-0.5f + x * (0.333333333333f +
          x * (-0.25f + x * (0.2f + x * (-0.166666666667f + x * 0.142857142857f))))));
    } else {
      float sum = 1.0f + x;
      correction = log(sum) + (x - (sum - 1.0f)) / sum;
    }
    result[lane] += correction;
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
      builder.AddGpuOperation({values, *tails}, committed, std::move(finish),
                              "onnx_log_cum_sum_exp_finish");
      values = committed;
      if (packed) values = PackFloat16Words(builder, values, count, storage == 2);
    }
    graph->outputs = {values.id};
    graph->output_ports = {{port_shape, dtype}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift LogCumSumExp",
                     builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_stable_unary(int32_t count, uint32_t opcode, int32_t storage,
                               char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (count <= 0 || count > INT32_MAX - 3 || storage < 0 || storage > 2 ||
        (opcode != NXRT_DRIFT_EXPM1 && opcode != NXRT_DRIFT_LOG1P)) {
      throw std::invalid_argument("ML Drift Expm1/Log1p requires valid element count, opcode, and storage");
    }
    const bool narrow = storage != 0, bfloat = storage == 2;
    const auto dtype = narrow ? DataType::kInt32 : DataType::kFloat32;
    const BHWC shape(1, 1, 1, narrow ? (count + 1) / 2 : count);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto port = builder.AddTensor(shape, dtype);
    const auto input = narrow ? UnpackFloat16Words(builder, port, count, bfloat) : port;
    const auto values = builder.AddTensor(BHWC(1, 1, 1, count), DataType::kFloat32);
    auto op = FlatOutputProgram(values);
    op->AddSrcTensor("src", input.tensor_desc);
    if (opcode == NXRT_DRIFT_LOG1P) {
      op->args_.AddInt("nan_bits", 0x7fc00000);
      op->args_.AddInt("negative_infinity_bits", -8388608);
    }
    op->code_ += R"(
  float4 items = args.src.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    float x = items[lane];
    uint bits = ucl::Reinterpret<float, uint>(x);
    uint magnitude = bits & 0x7fffffffu;
    // Preserve signed zero, very small inputs, and NaN payloads.
    if (magnitude < 0x33000000u || magnitude > 0x7f800000u) continue;
)";
    if (opcode == NXRT_DRIFT_EXPM1) {
      op->code_ += R"(
    if (magnitude == 0x7f800000u) {
      if ((bits & 0x80000000u) != 0u) items[lane] = -1.0f;
    } else if (fabs(x) <= 0.5f) {
      items[lane] = x * (1.0f + x * (0.5f + x * (0.166666666667f +
          x * (0.041666666667f + x * (0.008333333333f + x * (0.001388888889f +
          x * (0.000198412698f + x * (0.0000248015873f + x * 0.000002755732f))))))));
    } else {
      items[lane] = exp(x) - 1.0f;
    }
)";
    } else {
      op->code_ += R"(
    if (x < -1.0f) {
      items[lane] = ucl::Reinterpret<int, float>(args.nan_bits);
    } else if (x == -1.0f) {
      // Some GPU log intrinsics saturate at the minimum finite input.
      items[lane] = ucl::Reinterpret<int, float>(args.negative_infinity_bits);
    } else if (magnitude == 0x7f800000u) {
      continue;
    } else if (fabs(x) <= 0.0625f) {
      items[lane] = x * (1.0f + x * (-0.5f + x * (0.333333333333f +
          x * (-0.25f + x * (0.2f + x * (-0.166666666667f + x * 0.142857142857f))))));
    } else {
      float sum = 1.0f + x;
      items[lane] = log(sum) + (x - (sum - 1.0f)) / sum;
    }
)";
    }
    op->code_ += R"(
  }
  args.dst.Write(items, 0, 0, slice);
}
)";
    builder.AddGpuOperation({input}, values, std::move(op),
                            opcode == NXRT_DRIFT_EXPM1 ? "onnx_expm1" : "onnx_log1p");
    const auto output = narrow ? PackFloat16Words(builder, values, count, bfloat) : values;
    graph->inputs = {port.id};
    graph->input_ports = {{shape, dtype}};
    graph->outputs = {output.id};
    graph->output_ports = {{shape, dtype}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Expm1/Log1p",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

// One invocation writes four pairwise distances. Direct differences avoid
// cancellation and need only the two input matrices and output storage.
extern "C" NxrtDriftGraph *
nxrt_drift_compile_cdist(const int32_t geometry[4], char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) throw std::invalid_argument("ML Drift CDist requires matrix geometry");
    const int m = geometry[0], k = geometry[1], features = geometry[2];
    const int euclidean = geometry[3];
    if (features < 0 || (euclidean != 0 && euclidean != 1)) {
      throw std::invalid_argument("ML Drift CDist feature width or metric is invalid");
    }
    const int32_t output_dims[] = {m, k}, a_dims[] = {m, features}, b_dims[] = {k, features};
    const BHWC out_shape(1, 1, 1, Channels(output_dims, 2));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto output = builder.AddTensor(out_shape, DataType::kFloat32);
    auto op = FlatOutputProgram(output);
    auto add_source = [&](const char *name, int count) {
      const BHWC shape(1, 1, 1, count);
      const auto tensor = builder.AddTensor(shape, DataType::kFloat32);
      graph->inputs.push_back(tensor.id);
      graph->input_ports.push_back({shape, DataType::kFloat32});
      op->AddSrcTensor(name, tensor.tensor_desc);
      return tensor;
    };
    std::vector<TensorHandle> sources;
    if (features == 0) {
      // A live zero transport word supports the empty contraction on GLES.
      sources.push_back(add_source("zero", 1));
      op->code_ += R"(
  args.dst.Write(ucl::Init<float4>(args.zero.Read(0, 0, 0).x), 0, 0, slice);
}
)";
    } else {
      sources.push_back(add_source("a", Channels(a_dims, 2)));
      sources.push_back(add_source("b", Channels(b_dims, 2)));
      op->args_.AddInt("k", k);
      op->args_.AddInt("features", features);
      op->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int pair = slice * 4 + lane;
    if (pair >= args.dst.Channels()) continue;
    int ai = pair / args.k * args.features;
    int bi = pair % args.k * args.features;
    uint sum = 0u;
    for (int n = 0; n < args.features; ++n) {
      int x = ai + n;
      int y = bi + n;
      float delta = args.a.Read(0, 0, x / 4)[x % 4] - args.b.Read(0, 0, y / 4)[y % 4];
      uint magnitude = ucl::Reinterpret<float, uint>(delta) & 0x7fffffffu;
      uint term = 0u;
      if (magnitude >= 0x20000000u) {
        term = ucl::Reinterpret<float, uint>(delta * delta);
      } else if (magnitude >= 0x1a000000u) {
        // |delta| in [2^-75, 2^-63): round its exact 48-bit significand
        // square directly in subnormal units (2^-149), independent of FTZ.
        uint sig = (magnitude & 0x007fffffu) | 0x00800000u;
        uint low = sig & 4095u;
        uint high = sig >> 12u;
        uint low_product = low * low;
        uint middle = 2u * low * high + (low_product >> 12u);
        uint lower = ((middle & 4095u) << 12u) | (low_product & 4095u);
        uint upper = high * high + (middle >> 12u);
        uint shift = 23u - 2u * ((magnitude >> 23u) - 52u);
        term = upper >> shift;
        uint halfway = 1u << (shift - 1u);
        uint trailing = upper & ((1u << shift) - 1u);
        if (trailing > halfway ||
            (trailing == halfway && (lower != 0u || (term & 1u) != 0u))) {
          term += 1u;
        }
      }
      if (sum == 0u) {
        sum = term;
      } else if (term != 0u) {
        if (sum >= 0x00800000u && term >= 0x00800000u) {
          sum = ucl::Reinterpret<float, uint>(
              ucl::Reinterpret<uint, float>(sum) + ucl::Reinterpret<uint, float>(term));
        } else if (sum >= 0x0d000000u || term >= 0x0d000000u) {
          // At this exponent a subnormal cannot change the rounded larger addend.
          sum = max(sum, term);
        } else {
          // Scale by 2^24 before adding so neither operand is flushed. A
          // subnormal sum is still an exact integer number of 2^-149 units.
          float unit = ucl::Reinterpret<uint, float>(0x01000000u);
          float a = ucl::Convert<float>(sum) * unit;
          float b = ucl::Convert<float>(term) * unit;
          if (sum >= 0x00800000u) a = ucl::Reinterpret<uint, float>(sum + 0x0c000000u);
          if (term >= 0x00800000u) b = ucl::Reinterpret<uint, float>(term + 0x0c000000u);
          float lifted = a + b;
          uint lifted_bits = ucl::Reinterpret<float, uint>(lifted);
          if (lifted_bits >= 0x0c800000u) {
            sum = lifted_bits - 0x0c000000u;
          } else {
            sum = ucl::Convert<uint>(lifted * ucl::Reinterpret<uint, float>(0x7e000000u));
          }
        }
      }
    }
)";
      if (euclidean) {
        op->code_ += R"(
    if (sum > 0u && sum < 0x00800000u) {
      float lifted = ucl::Convert<float>(sum) * ucl::Reinterpret<uint, float>(0x01000000u);
      result[lane] = sqrt(lifted) * 0.000244140625f;
    } else {
      result[lane] = sqrt(ucl::Reinterpret<uint, float>(sum));
    }
)";
      } else {
        op->code_ += "    result[lane] = ucl::Reinterpret<uint, float>(sum);\n";
      }
      op->code_ += R"(
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    }
    builder.AddGpuOperation(sources, output, std::move(op), "onnx_cdist");
    graph->outputs = {output.id};
    graph->output_ports = {{out_shape, DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift CDist", builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_inverse(const int32_t geometry[4], char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) throw std::invalid_argument("ML Drift Inverse requires matrix geometry");
    const int batch = geometry[0], order = geometry[1];
    const int32_t matrix_dims[] = {batch, order, order};
    const int32_t tableau_dims[] = {batch, order, order, 2};
    const int matrix_elements = Channels(matrix_dims, 3);
    const int tableau_elements = Channels(tableau_dims, 4);
    const BHWC matrix_shape(1, 1, 1, matrix_elements);
    const BHWC tableau_shape(1, 1, 1, tableau_elements);
    const int32_t pivot_dims[] = {batch, 4};
    const BHWC pivot_shape(1, 1, 1, Channels(pivot_dims, 2));
    const BHWC status_shape(1, 1, 1, batch);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto input = builder.AddTensor(matrix_shape, DataType::kFloat32);
    auto tableau = builder.AddTensor(tableau_shape, DataType::kFloat32);
    auto augment = FlatOutputProgram(tableau);
    augment->AddSrcTensor("matrix", input.tensor_desc);
    augment->args_.AddInt("order", order);
    augment->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.dst.Channels()) continue;
    int width = 2 * args.order;
    int col = i % width;
    int row = i / width;
    if (col < args.order) {
      int at = row * args.order + col;
      result[lane] = args.matrix.Read(0, 0, at / 4)[at % 4];
    } else if (col - args.order == row % args.order) {
      result[lane] = 1.0f;
    }
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({input}, tableau, std::move(augment), "onnx_inverse_augment");

    TensorHandle previous;
    // Partial-pivot Gauss-Jordan on [X|I]. Each pass selects one pivot per
    // matrix and computes all output lanes in parallel from the old tableau.
    for (int step = 0; step < order; ++step) {
      const auto pivots = builder.AddTensor(pivot_shape, DataType::kInt32);
      auto select = FlatOutputProgram(pivots);
      select->AddSrcTensor("tableau", tableau.tensor_desc);
      select->args_.AddInt("step", step);
      select->args_.AddInt("order", order);
      std::vector<TensorHandle> inputs{tableau};
      if (step == 0) {
        select->AddSrcTensor("matrix", input.tensor_desc);
        inputs.push_back(input);
        select->code_ += R"(
  int4 pivot = ucl::Init<int4>(0);
  int count = args.order * args.order;
  int base = slice * count;
  for (int i = 0; i < count; ++i) {
    int at = base + i;
    float value = args.matrix.Read(0, 0, at / 4)[at % 4];
    if ((ucl::Reinterpret<float, uint>(value) & 0x7fffffffu) >= 0x7f800000u) {
      pivot.z = 2;
      break;
    }
  }
)";
      } else {
        select->AddSrcTensor("previous", previous.tensor_desc);
        inputs.push_back(previous);
        select->code_ += "  int4 pivot = args.previous.Read(0, 0, slice);\n";
      }
      select->code_ += R"(
  if (pivot.z == 0) {
    int width = 2 * args.order;
    int base = slice * args.order * width;
    uint largest = 0u;
    for (int row = args.step; row < args.order; ++row) {
      int at = base + row * width + args.step;
      uint bits = ucl::Reinterpret<float, uint>(args.tableau.Read(0, 0, at / 4)[at % 4]);
      uint magnitude = bits & 0x7fffffffu;
      if (magnitude >= 0x7f800000u) {
        pivot.z = 3;
        break;
      }
      if (magnitude > largest) {
        largest = magnitude;
        pivot.x = row;
        pivot.y = ucl::Reinterpret<uint, int>(bits);
      }
    }
    if (pivot.z == 0 && largest == 0u) pivot.z = 1;
  }
  args.dst.Write(pivot, 0, 0, slice);
}
)";
      builder.AddGpuOperation(inputs, pivots, std::move(select), "onnx_inverse_select_pivot");

      const auto reduced = builder.AddTensor(tableau_shape, DataType::kFloat32);
      auto eliminate = FlatOutputProgram(reduced);
      eliminate->AddSrcTensor("tableau", tableau.tensor_desc);
      eliminate->AddSrcTensor("pivots", pivots.tensor_desc);
      eliminate->args_.AddInt("step", step);
      eliminate->args_.AddInt("order", order);
      eliminate->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.dst.Channels()) continue;
    int width = 2 * args.order;
    int row = (i / width) % args.order;
    int column = i % width;
    int batch = i / (width * args.order);
    int4 pivot = args.pivots.Read(0, 0, batch);
    if (pivot.z != 0) continue;
    if (column == args.step) {
      if (row == args.step) result[lane] = 1.0f;
      continue;
    }
    int base = batch * width * args.order;
    int top_at = base + pivot.x * width + column;
    float top = args.tableau.Read(0, 0, top_at / 4)[top_at % 4];
    float diagonal = ucl::Reinterpret<int, float>(pivot.y);
    if (row == args.step) {
      result[lane] = top / diagonal;
    } else {
      if (row == pivot.x) row = args.step;
      int start = base + row * width;
      int at = start + column;
      float value = args.tableau.Read(0, 0, at / 4)[at % 4];
      at = start + args.step;
      float factor = args.tableau.Read(0, 0, at / 4)[at % 4];
      if (factor != 0.0f) value -= (factor / diagonal) * top;
      result[lane] = value;
    }
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
      builder.AddGpuOperation({tableau, pivots}, reduced, std::move(eliminate), "onnx_inverse_eliminate");
      tableau = reduced;
      previous = pivots;
    }

    const auto output = builder.AddTensor(matrix_shape, DataType::kFloat32);
    auto extract = FlatOutputProgram(output);
    extract->AddSrcTensor("tableau", tableau.tensor_desc);
    extract->args_.AddInt("order", order);
    extract->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.dst.Channels()) continue;
    int at = (i / args.order) * (2 * args.order) + args.order + i % args.order;
    result[lane] = args.tableau.Read(0, 0, at / 4)[at % 4];
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({tableau}, output, std::move(extract), "onnx_inverse_extract");
    const auto status = builder.AddTensor(status_shape, DataType::kInt32);
    auto gather = FlatOutputProgram(status);
    gather->AddSrcTensor("pivots", previous.tensor_desc);
    gather->code_ += R"(
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i < args.dst.Channels()) result[lane] = args.pivots.Read(0, 0, i).z;
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({previous}, status, std::move(gather), "onnx_inverse_status");
    graph->inputs = {input.id};
    graph->input_ports = {{matrix_shape, DataType::kFloat32}};
    graph->outputs = {output.id, status.id};
    graph->output_ports = {{matrix_shape, DataType::kFloat32}, {status_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Inverse", builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

// Portable onnax derivative. Replacing both pivot contributions mirrors
// ScatterND in the verified function, including a first-maximum tie break.
static ml_drift::TensorHandle CenteredAttentionDerivative(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &probability,
    const ml_drift::TensorHandle &gradient) {
  using namespace ml_drift;
  const auto shape = probability.tensor_desc.GetBHWCShape();
  const auto output = builder.AddTensor(shape, DataType::kFloat32);
  auto op = std::make_unique<FixedGridOperation>(int3(shape.w, shape.h, 1));
  op->AddSrcTensor("p", probability.tensor_desc);
  op->AddSrcTensor("dp", gradient.tensor_desc);
  op->AddDstTensor("dst", output.tensor_desc);
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.dst.Width() || y >= args.dst.Height() ||
      ucl::GetGlobalId<2>() != 0) return;
  int pivot = 0;
  float maximum = args.p.Read(x, y, 0, 0).x;
  for (int slice = 0; slice < args.dst.Slices(); ++slice) {
    float4 p = args.p.Read(x, y, slice, 0);
    for (int lane = 0; lane < 4; ++lane) {
      int key = 4 * slice + lane;
      if (key < args.dst.Channels() && p[lane] > maximum) {
        maximum = p[lane];
        pivot = key;
      }
    }
  }
  float pivot_dp = args.dp.Read(x, y, pivot / 4, 0)[pivot % 4];
  float center = 0.0f;
  for (int slice = 0; slice < args.dst.Slices(); ++slice) {
    float4 p = args.p.Read(x, y, slice, 0);
    float4 dp = args.dp.Read(x, y, slice, 0);
    for (int lane = 0; lane < 4; ++lane) {
      int key = 4 * slice + lane;
      if (key < args.dst.Channels()) {
        float diff = key == pivot ? 0.0f : dp[lane] - pivot_dp;
        center += p[lane] * diff;
      }
    }
  }
  float remainder = 0.0f;
  for (int slice = 0; slice < args.dst.Slices(); ++slice) {
    float4 p = args.p.Read(x, y, slice, 0);
    float4 dp = args.dp.Read(x, y, slice, 0);
    for (int lane = 0; lane < 4; ++lane) {
      int key = 4 * slice + lane;
      if (key < args.dst.Channels() && key != pivot) {
        remainder += p[lane] * ((dp[lane] - pivot_dp) - center);
      }
    }
  }
  for (int slice = 0; slice < args.dst.Slices(); ++slice) {
    float4 p = args.p.Read(x, y, slice, 0);
    float4 dp = args.dp.Read(x, y, slice, 0);
    float4 result = args.dst::zero_value;
    for (int lane = 0; lane < 4; ++lane) {
      int key = 4 * slice + lane;
      if (key < args.dst.Channels()) {
        result[lane] = key == pivot ? -remainder : p[lane] * ((dp[lane] - pivot_dp) - center);
      }
    }
    args.dst.Write(result, x, y, slice, 0);
  }
}
)";
  builder.AddGpuOperation({probability, gradient}, output, std::move(op),
                          "onnax_attention_vjp_centered_derivative");
  return output;
}

// Packed/explicit-head tensor views are normalized to [1,B*H,T,D] so the
// forward attention helpers can share their masks, grouping, and causal logic.
extern "C" NxrtDriftGraph *
nxrt_drift_compile_attention_vjp(const int32_t *dims, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!dims) throw std::invalid_argument("ML Drift AttentionVJP requires geometry");
    const int batch = dims[0], sq = dims[1], sk = dims[2];
    const int qheads = dims[3], kheads = dims[4], depth = dims[5], rank = dims[6];
    const int recompute = dims[7], mode = dims[8], mask_type = dims[9], outputs = dims[10];
    const bool causal = (mode & 1) != 0, exporter_pullback = (mode & 2) != 0;
    const float scale = std::bit_cast<float>(dims[11]);
    const int *mask_dims = dims + 12;
    if (batch <= 0 || sq <= 0 || sk <= 0 || kheads <= 0 || qheads <= 0 ||
        qheads % kheads != 0 || depth < 8 || depth % 8 != 0 || depth > 256 ||
        !(scale > 0.0f) || !std::isfinite(scale) || (rank != 3 && rank != 4) ||
        (recompute != 0 && recompute != 1) || mode < 0 || mode > 3 ||
        mask_type < 0 || mask_type > 2 || outputs < 1 || outputs > 7 ||
        (recompute && depth < 32)) {
      throw std::invalid_argument("ML Drift AttentionVJP has invalid rank, head, scale, or output configuration");
    }
    const auto elements = [](std::initializer_list<int32_t> shape) {
      return Channels(shape.begin(), shape.size());
    };
    elements({batch, qheads, sq, sk});
    elements({batch, qheads, sq, depth});
    elements({batch, kheads, sk, depth});
    const bool empty_mask = mask_type != 0 && mask_dims[3] == 0;
    if (mask_type &&
        ((mask_dims[0] != 1 && mask_dims[0] != batch) ||
         (mask_dims[1] != 1 && mask_dims[1] != qheads) ||
         (mask_dims[2] != 1 && mask_dims[2] != sq) ||
         mask_dims[3] < 0 || (!exporter_pullback && empty_mask) ||
         ((!exporter_pullback || recompute) && mask_dims[3] != 1 && mask_dims[3] > sk))) {
      throw std::invalid_argument("ML Drift AttentionVJP mask does not broadcast to the attention scores");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto bind = [&](BHWC shape, DataType dtype = DataType::kFloat32) {
      auto handle = builder.AddTensor(shape, dtype);
      graph->inputs.push_back(handle.id);
      graph->input_ports.push_back({shape, dtype});
      return handle;
    };
    const auto bind_heads = [&](int heads, int time) {
      if (rank == 4) return bind(BHWC(1, batch * heads, time, depth));
      auto raw = bind(BHWC(1, batch, time, heads * depth));
      auto split = builder.Reshape(raw, BHWC(batch, time, heads, depth));
      auto transposed = builder.Transpose(split, BHWC(0, 2, 1, 3));
      return builder.Reshape(transposed, BHWC(1, batch * heads, time, depth));
    };
    const auto q = bind_heads(qheads, sq);
    const auto k = bind_heads(kheads, sk);
    const auto v = bind_heads(kheads, sk);
    auto y = recompute ? std::nullopt : std::optional(bind_heads(qheads, sq));
    const auto g = bind_heads(qheads, sq);
    std::optional<TensorHandle> mask;
    if (mask_type && !empty_mask) {
      const int count = Channels(mask_dims, 4);
      const BHWC mask_shape(1, mask_dims[0] * mask_dims[1], mask_dims[2], mask_dims[3]);
      if (mask_type == 2) {
        mask = bind(mask_shape);
      } else {
        const auto bits = bind(BHWC(1, 1, 1, (count - 1) / 4 + 1), DataType::kInt32);
        const auto flat = builder.AddTensor(BHWC(1, 1, 1, count), DataType::kFloat32);
        auto unpack = FlatOutputProgram(flat);
        unpack->AddSrcTensor("bits", bits.tensor_desc);
        unpack->args_.AddInt("masked", std::bit_cast<int32_t>(0xff800000u));
        unpack->code_ += R"(
  int4 words = args.bits.Read(0, 0, slice / 4);
  uint mask_word = ucl::Reinterpret<int, uint>(words[slice % 4]);
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    if (((mask_word >> ucl::Convert<uint>(lane * 8)) & 255u) == 0u) {
      result[lane] = ucl::Reinterpret<int, float>(args.masked);
    }
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
        builder.AddGpuOperation({bits}, flat, std::move(unpack), "onnax_attention_vjp_bool_mask");
        mask = builder.Reshape(flat, mask_shape);
      }
    }
    const auto raw = AttentionScores(builder, q, k, mask ? &*mask : nullptr, nullptr,
                                      qheads, mask_dims, mask_dims[3] == 1,
                                      causal, 0, scale, 0.0f, true, -1,
                                      nullptr, false, false, exporter_pullback, empty_mask);
    const auto p = AttentionSoftmax(builder, raw, nullptr, exporter_pullback);
    std::optional<TensorHandle> ds;
    if (exporter_pullback && (outputs & 3)) {
      const auto dp = AttentionScores(builder, g, v, nullptr, nullptr, qheads,
                                       nullptr, false, false, 0, 1.0f, 0.0f, false, -1);
      ds = CenteredAttentionDerivative(builder, p, dp);
    } else if (outputs & 3) {
      if (recompute) y = AttentionValues(builder, p, v);
      const auto delta = builder.Reduce(builder.Elementwise(*y, g, OperationType::kMul),
                                        Reduce::Type::kSum, {Axis::kChannels});
      auto ds_shape = p.tensor_desc.GetBHWCShape();
      ds = builder.AddTensor(ds_shape, DataType::kFloat32);
      auto op = std::make_unique<GPUOperation>();
      op->AddSrcTensor("p", p.tensor_desc);
      op->AddSrcTensor("g", g.tensor_desc);
      op->AddSrcTensor("v", v.tensor_desc);
      op->AddSrcTensor("delta", delta.tensor_desc);
      op->AddDstTensor("dst", ds->tensor_desc);
      op->args_.AddInt("groups", qheads / kheads);
      op->args_.AddFloat("scale", scale);
      op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
      op->code_ = R"(
MAIN_FUNCTION($0) {
  int pos = ucl::GetGlobalId<0>();
  int head = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (pos >= args.dst.Width() || head >= args.dst.Height() || slice >= args.dst.Slices()) return;
  float4 prob = args.p.Read(pos, head, slice);
  float4 result = ucl::Init<float4>(0.0f);
  float delta = args.delta.Read(pos, head, 0).x;
  int kh = head / args.groups;
  for (int lane = 0; lane < 4; ++lane) {
    int key = slice * 4 + lane;
    if (key >= args.dst.Channels() || prob[lane] == 0.0f) continue;
    float dp = 0.0f;
    for (int d = 0; d < args.g.Slices(); ++d) {
      dp += dot(args.g.Read(pos, head, d), args.v.Read(key, kh, d));
    }
    result[lane] = args.scale * (prob[lane] * (dp - delta));
  }
  args.dst.Write(result, pos, head, slice);
}
)";
      builder.AddGpuOperation({p, g, v, delta}, *ds, std::move(op), "onnax_attention_vjp_ds");
    }
    const auto key_gradient = [&](const TensorHandle &weights, const TensorHandle &rows,
                                  std::optional<float> pullback_root = std::nullopt) {
      auto result = builder.AddTensor(BHWC(1, batch * kheads, sk, depth), DataType::kFloat32);
      auto op = std::make_unique<GPUOperation>();
      op->AddSrcTensor("weights", weights.tensor_desc);
      op->AddSrcTensor("rows", rows.tensor_desc);
      op->AddDstTensor("dst", result.tensor_desc);
      op->args_.AddInt("groups", qheads / kheads);
      if (pullback_root) op->args_.AddFloat("pullback_root", *pullback_root);
      op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
      op->code_ = R"(
MAIN_FUNCTION($0) {
  int pos = ucl::GetGlobalId<0>();
  int head = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (pos >= args.dst.Width() || head >= args.dst.Height() || slice >= args.dst.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int group = 0; group < args.groups; ++group) {
    int qh = head * args.groups + group;
)";
      if (exporter_pullback) {
        // MatMul sums token products before ReduceSum combines head groups.
        // A zero probability still participates in IEEE multiplication.
        op->code_ += R"(
    float4 group_result = ucl::Init<float4>(0.0f);
    for (int q = 0; q < args.rows.Width(); ++q) {
      float weight = args.weights.Read(q, qh, pos / 4)[pos % 4];
      float4 value = args.rows.Read(q, qh, slice);
)";
        if (pullback_root) op->code_ += "      value *= args.pullback_root;\n";
        op->code_ += R"(
      group_result += weight * value;
    }
)";
        if (pullback_root) op->code_ += "    group_result *= args.pullback_root;\n";
        op->code_ += "    result += group_result;\n";
      } else {
        op->code_ += R"(
    for (int q = 0; q < args.rows.Width(); ++q) {
      float weight = args.weights.Read(q, qh, pos / 4)[pos % 4];
      if (weight != 0.0f) result += weight * args.rows.Read(q, qh, slice);
    }
)";
      }
      op->code_ += R"(
  }
  args.dst.Write(result, pos, head, slice);
}
)";
      builder.AddGpuOperation({weights, rows}, result, std::move(op), "onnax_attention_vjp_grouped_kv_grad");
      return result;
    };
    const auto add_output = [&](TensorHandle grad, int heads, int time) {
      if (rank == 3) {
        grad = builder.Reshape(grad, BHWC(batch, heads, time, depth));
        grad = builder.Transpose(grad, BHWC(0, 2, 1, 3));
        grad = builder.Reshape(grad, BHWC(1, batch, time, heads * depth));
      }
      graph->outputs.push_back(grad.id);
      graph->output_ports.push_back({grad.tensor_desc.GetBHWCShape(), DataType::kFloat32});
    };
    const auto pullback_root = exporter_pullback ? std::optional(std::sqrt(scale)) : std::nullopt;
    if (outputs & 1) add_output(AttentionValues(builder, *ds, k, false, pullback_root), qheads, sq);
    if (outputs & 2) add_output(key_gradient(*ds, q, pullback_root), kheads, sk);
    if (outputs & 4) add_output(key_gradient(p, g), kheads, sk);
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift AttentionVJP",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_sum_to_shape(const int32_t geometry[3], const int32_t *stages,
                               size_t stage_count, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry || (stage_count != 0 && !stages)) {
      throw std::invalid_argument("ML Drift SumToShape requires geometry and reduction stages");
    }
    const int input_count = geometry[0], output_count = geometry[1], storage = geometry[2];
    if (input_count < 0 || output_count <= 0 || storage < 0 || storage > 2 ||
        ((stage_count == 0) != (input_count == 0))) {
      throw std::invalid_argument("ML Drift SumToShape has invalid reduction geometry");
    }
    Channels(&output_count, 1);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const DataType dtype = storage ? DataType::kInt32 : DataType::kFloat32;
    const BHWC output_shape(1, 1, 1, storage ? (output_count + 1) / 2 : output_count);
    const BHWC input_shape(1, 1, 1, std::max(1, storage ? (input_count + 1) / 2 : input_count));
    const auto input = builder.AddTensor(input_shape, dtype);
    TensorHandle output;
    if (input_count == 0) {
      output = builder.AddTensor(output_shape, dtype);
      auto fill = FlatOutputProgram(output);
      fill->AddSrcTensor("placeholder", input.tensor_desc);
      if (storage) {
        fill->code_ += R"(
  args.dst.Write(ucl::Init<int4>(args.placeholder.Read(0, 0, 0).x), 0, 0, slice);
}
)";
      } else {
        fill->code_ += R"(
  args.dst.Write(ucl::Init<float4>(args.placeholder.Read(0, 0, 0).x), 0, 0, slice);
}
)";
      }
      builder.AddGpuOperation({input}, output, std::move(fill), "onnax_sum_to_shape_zero");
    } else {
      auto values = storage ? UnpackFloat16Words(builder, input, input_count, storage == 2)
                            : input;
      int count = input_count;
      for (size_t stage = 0; stage < stage_count; ++stage) {
        const auto *shape = stages + stage * 3;
        if (Channels(shape, 3) != count || shape[1] <= 1) {
          throw std::invalid_argument("ML Drift SumToShape reduction stage does not match its input");
        }
        auto matrix = builder.Reshape(values, BHWC(1, shape[0], shape[1], shape[2]));
        values = builder.Reduce(matrix, Reduce::Type::kSum, {Axis::kWidth});
        count /= shape[1];
      }
      if (count != output_count) {
        throw std::invalid_argument("ML Drift SumToShape reduction stages do not reach the target count");
      }
      values = builder.Reshape(values, BHWC(1, 1, 1, count));
      output = storage ? PackFloat16Words(builder, values, count, storage == 2) : values;
    }
    graph->inputs = {input.id};
    graph->input_ports = {{input_shape, dtype}};
    graph->outputs = {output.id};
    graph->output_ports = {{output_shape, dtype}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift SumToShape",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_determinant(int32_t batch, int32_t order, int32_t storage,
                              char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (order < 0) {
      throw std::invalid_argument("ML Drift Det requires nonnegative matrix order");
    }
    if (storage != 0 && storage != 1) {
      throw std::invalid_argument("ML Drift Det storage must be 0 (FP32) or 1 (FP16)");
    }
    const bool fp16 = storage == 1;
    const int32_t state_factors[] = {batch, 4};
    const int32_t matrix_factors[] = {batch, order, order};
    const int state_channels = Channels(state_factors, 2);
    const int matrix_channels = order == 0 ? 0 : Channels(matrix_factors, 3);
    const BHWC input_shape(1, 1, 1, order == 0 ? 1 :
                           (fp16 ? (matrix_channels + 1) / 2 : matrix_channels));
    const BHWC state_shape(1, 1, 1, state_channels);
    const BHWC result_shape(1, 1, 1, fp16 ? (batch + 1) / 2 : batch);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);

    // Supply one zero word for the empty matrix fill. OpenGL ES requires a
    // bound input buffer even though the logical matrix has no elements.
    const auto input_type = order == 0 || fp16 ? DataType::kInt32 : DataType::kFloat32;
    auto remaining = builder.AddTensor(input_shape, input_type);
    TensorHandle state;
    graph->inputs = {remaining.id};
    graph->input_ports = {{input_shape, input_type}};

    if (fp16 && order > 1)
      remaining = UnpackFloat16Words(builder, remaining, matrix_channels, false);

    // Each step chooses the largest absolute pivot in the leading column,
    // then writes the next trailing Schur complement into a separate tensor.
    // State per matrix stores pivot row, signed normalized product bits,
    // a base-two exponent, and the finite/zero/NaN/infinite status.
    for (int span = order; order > 1 && span > 0; --span) {
      const auto next = builder.AddTensor(state_shape, DataType::kInt32);
      auto pivot = FlatOutputProgram(next);
      pivot->AddSrcTensor("src", remaining.tensor_desc);
      pivot->args_.AddInt("span", span);
      std::vector<TensorHandle> pivot_inputs{remaining};
      if (span == order) {
        pivot->code_ += R"(
  int4 saved = ucl::Init<int4>(0);
  saved.y = 0x3f800000;
  int base = slice * args.span * args.span;
  // A NaN anywhere in the input makes the determinant NaN, even if the
  // first column is identically zero or later elimination would skip it.
  for (int i = 0; i < args.span * args.span; ++i) {
    int offset = base + i;
    uint bits = ucl::Reinterpret<float, uint>(args.src.Read(0, 0, offset / 4)[offset % 4]);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
      saved.w = 2;
      break;
    }
  }
)";
      } else {
        pivot->AddSrcTensor("previous", state.tensor_desc);
        pivot_inputs.push_back(state);
        pivot->code_ += R"(
  int4 saved = args.previous.Read(0, 0, slice);
  int base = slice * args.span * args.span;
)";
      }
      pivot->code_ += R"(
  if (saved.w == 1 || saved.w == 2) {
    args.dst.Write(saved, 0, 0, slice);
    return;
  }
  uint best = 0u;
  uint selected = 0u;
  int row = 0;
  for (int candidate = 0; candidate < args.span; ++candidate) {
    int offset = base + candidate * args.span;
    uint bits = ucl::Reinterpret<float, uint>(args.src.Read(0, 0, offset / 4)[offset % 4]);
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) {
      saved.w = 2;
      args.dst.Write(saved, 0, 0, slice);
      return;
    }
    if (magnitude > best) {
      best = magnitude;
      selected = bits;
      row = candidate;
    }
  }
  saved.x = row;
  if (best == 0u) {
    if (saved.w == 3) { saved.w = 2; }
    else { saved.w = 1; }
  } else {
    uint sign = (ucl::Reinterpret<int, uint>(saved.y) ^ selected) & 0x80000000u;
    if (row != 0) { sign ^= 0x80000000u; }
    if (saved.w == 3 || best == 0x7f800000u) {
      saved.y = ucl::Reinterpret<uint, int>(sign | 0x7f800000u);
      saved.w = 3;
    } else {
      int power = ucl::Convert<int>(best >> 23u) - 127;
      if (best < 0x00800000u) {
        power = -126;
        while (best < 0x00800000u) {
          best <<= 1u;
          power -= 1;
        }
      }
      float a = ucl::Reinterpret<uint, float>(
          (ucl::Reinterpret<int, uint>(saved.y) & 0x007fffffu) | 0x3f800000u);
      float b = ucl::Reinterpret<uint, float>((best & 0x007fffffu) | 0x3f800000u);
      uint mantissa = ucl::Reinterpret<float, uint>(a * b);
      saved.y = ucl::Reinterpret<uint, int>(sign | (mantissa & 0x007fffffu) | 0x3f800000u);
      saved.z += power + ucl::Convert<int>(mantissa >> 23u) - 127;
    }
  }
  args.dst.Write(saved, 0, 0, slice);
}
)";
      builder.AddGpuOperation(pivot_inputs, next, std::move(pivot), "onnx_det_pivot");
      state = next;
      if (span == 1) break;
      const BHWC reduced_shape(1, 1, 1, batch * (span - 1) * (span - 1));
      const auto reduced = builder.AddTensor(reduced_shape, DataType::kFloat32);
      auto eliminate = FlatOutputProgram(reduced);
      eliminate->AddSrcTensor("src", remaining.tensor_desc);
      eliminate->AddSrcTensor("state", state.tensor_desc);
      eliminate->args_.AddInt("span", span);
      eliminate->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  int width = args.span - 1;
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.dst.Channels()) continue;
    int matrix_index = i / (width * width);
    int4 saved = args.state.Read(0, 0, matrix_index);
    if (saved.w == 1 || saved.w == 2) continue;
    int row = (i / width) % width + 1;
    int column = i % width + 1;
    if (row == saved.x) row = 0;
    int base = matrix_index * args.span * args.span;
    int row_start = base + row * args.span;
    int pivot_start = base + saved.x * args.span;
    int current_offset = row_start + column;
    float current = args.src.Read(0, 0, current_offset / 4)[current_offset % 4];
    float left = args.src.Read(0, 0, row_start / 4)[row_start % 4];
    if (left != 0.0f) {
      float diagonal = args.src.Read(0, 0, pivot_start / 4)[pivot_start % 4];
      float factor = left / diagonal;
      if (factor != 0.0f) {
        int top_offset = pivot_start + column;
        float top = args.src.Read(0, 0, top_offset / 4)[top_offset % 4];
        current -= factor * top;
      }
    }
    result[lane] = current;
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
      builder.AddGpuOperation({remaining, state}, reduced, std::move(eliminate), "onnx_det_eliminate");
      remaining = reduced;
    }

    // Use raw bits to round outputs at the subnormal boundary and to retain
    // exact values in the order-one case.
    const auto output = builder.AddTensor(result_shape, DataType::kInt32);
    auto write = FlatOutputProgram(output);
    std::vector<TensorHandle> write_inputs;
    if (order == 0) {
      write->AddSrcTensor("src", remaining.tensor_desc);
      write_inputs = {remaining};
      write->args_.AddInt("one_bits", fp16 ? 0x3c003c00 : 0x3f800000);
      write->code_ += R"(
  int one_bits = args.src.Read(0, 0, 0).x | args.one_bits;
  args.dst.Write(ucl::Init<int4>(one_bits), 0, 0, slice);
}
)";
    } else if (order == 1) {
      write->AddSrcTensor("src", remaining.tensor_desc);
      write_inputs = {remaining};
      write->code_ += fp16 ? R"(
  args.dst.Write(args.src.Read(0, 0, slice), 0, 0, slice);
}
)" : R"(
  args.dst.Write(ucl::Reinterpret<float4, int4>(args.src.Read(0, 0, slice)), 0, 0, slice);
}
)";
    } else if (fp16) {
      write->AddSrcTensor("state", state.tensor_desc);
      write->args_.AddInt("batch_count", batch);
      write_inputs = {state};
      write->code_ += R"(
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.dst.Channels()) continue;
    uint packed_bits = 0u;
    for (int part = 0; part < 2; ++part) {
      int i = word * 2 + part;
      if (i >= args.batch_count) continue;
      int4 saved = args.state.Read(0, 0, i);
      uint bits = ucl::Reinterpret<int, uint>(saved.y);
      uint sign = (bits >> 16u) & 0x8000u;
      uint encoded = sign;
      if (saved.w == 2) { encoded = 0x7e00u; }
      else if (saved.w == 1) { encoded = 0u; }
      else if (saved.w == 3 || saved.z > 15) { encoded = sign | 0x7c00u; }
      else if (saved.z >= -25) {
        // One ties-to-even rounding directly from the scaled product avoids
        // a second rounding at the FP16 normal/subnormal boundary.
        uint shift = ucl::Convert<uint>(13 + max(0, -14 - saved.z));
        uint significand = (bits & 0x007fffffu) | 0x00800000u;
        uint halfway = 1u << (shift - 1u);
        uint truncated = significand >> shift;
        uint remainder = significand & ((1u << shift) - 1u);
        if (remainder > halfway || (remainder == halfway && (truncated & 1u) != 0u)) {
          truncated += 1u;
        }
        uint exponent_base = 0u;
        if (saved.z >= -14) { exponent_base = ucl::Convert<uint>(saved.z + 14) << 10u; }
        encoded = sign | (exponent_base + truncated);
      }
      packed_bits |= encoded << ucl::Convert<uint>(16 * part);
    }
    result[lane] = ucl::Reinterpret<uint, int>(packed_bits);
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    } else {
      write->AddSrcTensor("state", state.tensor_desc);
      write_inputs = {state};
      write->code_ += R"(
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.dst.Channels()) continue;
    int4 saved = args.state.Read(0, 0, i);
    uint bits = ucl::Reinterpret<int, uint>(saved.y);
    uint sign = bits & 0x80000000u;
    uint fraction = bits & 0x007fffffu;
    uint encoded = sign;
    if (saved.w == 2) { encoded = 0x7fc00000u; }
    else if (saved.w == 1) { encoded = 0u; }
    else if (saved.w == 3 || saved.z > 127) { encoded = sign | 0x7f800000u; }
    else if (saved.z >= -126) {
      encoded = sign | (ucl::Convert<uint>(saved.z + 127) << 23u) | fraction;
    } else if (saved.z >= -150) {
      uint shift = ucl::Convert<uint>(-126 - saved.z);
      uint halfway = 1u << (shift - 1u);
      uint significand = fraction | 0x00800000u;
      uint truncated = significand >> shift;
      uint remainder = significand & ((1u << shift) - 1u);
      if (remainder > halfway || (remainder == halfway && (truncated & 1u) != 0u)) {
        truncated += 1u;
      }
      encoded = sign | truncated;
    }
    result[lane] = ucl::Reinterpret<uint, int>(encoded);
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    }
    builder.AddGpuOperation(write_inputs, output, std::move(write), "onnx_det_result");
    graph->outputs = {output.id};
    graph->output_ports = {{result_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Det",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

namespace {

using namespace ml_drift;

void EinsumCoordinates(std::string &code, const std::string &linear,
                       const int32_t *dimensions, size_t start, size_t end) {
  if (start == end)
    return;
  code += "    int remaining = " + linear + ";\n";
  for (size_t axis = end; axis-- > start;) {
    auto extent = std::to_string(dimensions[axis]);
    code += "    int coordinate" + std::to_string(axis) + " = remaining % " +
            extent + ";\n";
    if (axis != start)
      code += "    remaining /= " + extent + ";\n";
  }
}

std::string EinsumOffset(const int32_t *strides, size_t rank, int base = 0) {
  std::string offset = std::to_string(base);
  for (size_t axis = 0; axis < rank; ++axis) {
    if (strides[axis] != 0) {
      offset += " + coordinate" + std::to_string(axis) + " * " +
                std::to_string(strides[axis]);
    }
  }
  return offset;
}

bool ValidateEinsumMap(const NxrtDriftEinsumMap &map, int input_elements,
                       int output_elements) {
  if (map.rank != 0 && (!map.dimensions || !map.strides)) {
    throw std::invalid_argument(
        "ML Drift Einsum index map is missing dimensions or strides");
  }
  if (Channels(map.dimensions, map.rank) != output_elements) {
    throw std::invalid_argument(
        "ML Drift Einsum index map disagrees with output tensor size");
  }
  bool identity = input_elements == output_elements;
  int64_t last_index = 0;
  int64_t dense_stride = 1;
  for (size_t axis = map.rank; axis-- > 0;) {
    if (map.strides[axis] < 0) {
      throw std::invalid_argument(
          "ML Drift Einsum index map has a negative stride");
    }
    last_index += int64_t(map.dimensions[axis] - 1) * map.strides[axis];
    if (last_index >= input_elements) {
      throw std::invalid_argument(
          "ML Drift Einsum index map exceeds its source tensor");
    }
    if (map.dimensions[axis] > 1)
      identity &= map.strides[axis] == dense_stride;
    dense_stride *= map.dimensions[axis];
  }
  return identity;
}

TensorHandle EinsumMap(GpuModelBuilder &builder, const TensorHandle &source,
                       const NxrtDriftEinsumMap &map, const BHWC &target) {
  const auto source_shape = source.tensor_desc.GetBHWCShape();
  const int input_size = source_shape.DimensionsProduct();
  const int output_size = target.DimensionsProduct();
  const bool identity = ValidateEinsumMap(map, input_size, output_size);
  const auto type = source.tensor_desc.GetDataType();
  if (identity && type == DataType::kFloat32) {
    // A reshape still accounts for possible vec4 padding in the new geometry.
    return source_shape == target ? source : builder.Reshape(source, target);
  }
  const BHWC flat_input_shape(1, 1, 1, input_size);
  const BHWC flat_output_shape(1, 1, 1, output_size);
  const auto flat_input = source_shape == flat_input_shape
                              ? source
                              : builder.Reshape(source, flat_input_shape);
  const auto flat_output = builder.AddTensor(flat_output_shape, type);
  auto op = FlatOutputProgram(flat_output);
  op->AddSrcTensor("src", flat_input.tensor_desc);
  const std::string vector = type == DataType::kInt32 ? "int4" : "float4";
  op->code_ += "  " + vector + " values = ucl::Init<" + vector + ">(0);\n";
  op->code_ += R"(
  for (int lane = 0; lane < 4; ++lane) {
    int dst_index = 4 * slice + lane;
    if (dst_index >= args.dst.Channels()) continue;
)";
  EinsumCoordinates(op->code_, "dst_index", map.dimensions, 0, map.rank);
  op->code_ +=
      "    int src_index = " + EinsumOffset(map.strides, map.rank) + ";\n";
  op->code_ += R"(
    values[lane] = args.src.Read(0, 0, src_index / 4)[src_index % 4];
  }
  args.dst.Write(values, 0, 0, slice);
}
)";
  builder.AddGpuOperation({flat_input}, flat_output, std::move(op),
                          "onnx_einsum_map");
  return flat_output_shape == target ? flat_output
                                     : builder.Reshape(flat_output, target);
}

TensorHandle EinsumMatMul(GpuModelBuilder &builder,
                          const std::vector<TensorHandle> &inputs,
                          const NxrtDriftEinsumGemm &gemm, int output_size) {
  const int32_t left_dims[] = {gemm.batch, gemm.rows, gemm.inner};
  const int32_t right_dims[] = {gemm.batch, gemm.inner, gemm.columns};
  const int32_t output_dims[] = {gemm.batch, gemm.rows, gemm.columns};
  Channels(left_dims, 3);
  Channels(right_dims, 3);
  if (inputs.size() != 2 || Channels(output_dims, 3) != output_size) {
    throw std::invalid_argument(
        "ML Drift Einsum GEMM geometry disagrees with the equation");
  }
  const auto left = EinsumMap(builder, inputs[0], gemm.left,
                              BHWC(1, gemm.batch, gemm.rows, gemm.inner));
  const auto right = EinsumMap(builder, inputs[1], gemm.right,
                               BHWC(1, gemm.batch, gemm.inner, gemm.columns));
  auto matrix = builder.BatchedMatMul(left, right);
  nxrt_drift::Check("Lower ML Drift Einsum GEMM", matrix.status());
  return ValidateEinsumMap(gemm.output, output_size, output_size)
             ? *matrix
             : EinsumMap(builder, *matrix, gemm.output,
                         BHWC(1, 1, 1, output_size));
}

TensorHandle EinsumGeneric(GpuModelBuilder &builder,
                           const std::vector<TensorHandle> &inputs,
                           const NxrtDriftEinsum &plan) {
  const BHWC output_shape(1, 1, 1, plan.output_elements);
  if (plan.reduction_elements == 1 && inputs.size() == 1) {
    const NxrtDriftEinsumMap map{plan.dimensions, plan.strides,
                                 plan.output_rank};
    return EinsumMap(builder, inputs.front(), map, output_shape);
  }

  // Keep the number of storage bindings independent of operand count. A
  // balanced pairwise pack avoids copying every prefix for high-arity inputs.
  const bool packed = inputs.size() > 2;
  std::vector<TensorHandle> sources = inputs;
  if (packed) {
    int64_t packed_size = 0;
    for (const auto &input : inputs) {
      packed_size += input.tensor_desc.GetBHWCShape().c;
      if (packed_size > INT32_MAX - 3) {
        throw std::invalid_argument(
            "ML Drift Einsum packed GPU operands exceed addressing limits");
      }
    }
    while (sources.size() > 1) {
      std::vector<TensorHandle> next;
      for (size_t i = 0; i < sources.size(); i += 2) {
        next.push_back(
            i + 1 == sources.size()
                ? sources[i]
                : builder.Concat(sources[i], sources[i + 1], Axis::kChannels));
      }
      sources = std::move(next);
    }
  }

  const auto output = builder.AddTensor(output_shape, DataType::kFloat32);
  auto op = FlatOutputProgram(output);
  for (size_t i = 0; i < sources.size(); ++i) {
    op->AddSrcTensor("src" + std::to_string(i), sources[i].tensor_desc);
  }
  op->code_ += R"(
  float4 values = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int dst_index = 4 * slice + lane;
    if (dst_index >= args.dst.Channels()) continue;
)";
  EinsumCoordinates(op->code_, "dst_index", plan.dimensions, 0,
                    plan.output_rank);
  op->code_ += "    float sum = 0.0f;\n";
  op->code_ += "    for (int term = 0; term < " +
               std::to_string(plan.reduction_elements) + "; ++term) {\n";
  EinsumCoordinates(op->code_, "term", plan.dimensions, plan.output_rank,
                    plan.rank);
  std::string product;
  int offset = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const std::string index = "index" + std::to_string(i);
    const auto *strides = plan.strides + i * plan.rank;
    const std::string source = "args.src" + std::to_string(packed ? 0 : i);
    op->code_ += "      int " + index + " = " +
                 EinsumOffset(strides, plan.rank, offset) + ";\n";
    if (packed)
      offset += inputs[i].tensor_desc.GetBHWCShape().c;
    if (!product.empty())
      product += " * ";
    product += source + ".Read(0, 0, " + index + " / 4)[" + index + " % 4]";
  }
  op->code_ += plan.reduction_elements == 1 ? "      sum = " : "      sum += ";
  op->code_ += product + ";\n";
  op->code_ += R"(
    }
    values[lane] = sum;
  }
  args.dst.Write(values, 0, 0, slice);
}
)";
  builder.AddGpuOperation(sources, output, std::move(op),
                          "onnx_einsum_product_sum");
  return output;
}

} // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile_fused_matmul(const NxrtDriftFusedMatMul *plan, char *error,
                              size_t error_size) {
  try {
    using namespace ml_drift;
    if (!plan || plan->storage < 0 || plan->storage > 2 ||
        plan->output_elements <= 0 || plan->output_elements > INT32_MAX - 3 ||
        plan->inner < 0) {
      throw std::invalid_argument(
          "ML Drift FusedMatMul has invalid storage, output size, or contraction dimension");
    }

    const bool narrow = plan->storage != 0;
    const bool bfloat = plan->storage == 2;
    const auto port_type = narrow ? DataType::kInt32 : DataType::kFloat32;
    const auto channels = [narrow](int elements) {
      return narrow ? (elements + 1) / 2 : elements;
    };
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto add_port = [&](int count, DataType type) {
      const BHWC shape(1, 1, 1, count);
      const auto port = builder.AddTensor(shape, type);
      graph->inputs.push_back(port.id);
      graph->input_ports.push_back({shape, type});
      return port;
    };
    const BHWC flat_shape(1, 1, 1, plan->output_elements);
    const BHWC output_shape(1, 1, 1, channels(plan->output_elements));
    TensorHandle result;
    if (plan->inner == 0) {
      const auto dummy = add_port(1, port_type);
      result = builder.AddTensor(output_shape, port_type);
      auto op = FlatOutputProgram(result);
      op->AddSrcTensor("dummy", dummy.tensor_desc);
      op->code_ +=
          "  args.dst.Write(args.dummy.Read(0, 0, 0), 0, 0, slice);\n}\n";
      builder.AddGpuOperation({dummy}, result, std::move(op), "onnx_fused_matmul_empty");
    } else {
      const int operands[] = {plan->batch, plan->rows, plan->inner};
      const int right_dims[] = {plan->batch, plan->inner, plan->columns};
      const int outputs[] = {plan->batch, plan->rows, plan->columns};
      Channels(operands, 3);
      Channels(right_dims, 3);
      if (Channels(outputs, 3) != plan->output_elements) {
        throw std::invalid_argument(
            "ML Drift FusedMatMul output geometry is inconsistent with the matrix product");
      }
      const auto map_input = [&](size_t index, const NxrtDriftEinsumMap &map,
                                 const BHWC &target) {
        const int elements = plan->input_elements[index];
        Channels(&elements, 1);
        const auto port = add_port(channels(elements), port_type);
        const auto unpacked = narrow ? UnpackFloat16Words(builder, port, elements, bfloat) : port;
        return EinsumMap(builder, unpacked, map, target);
      };
      const auto left = map_input(0, plan->left, BHWC(1, plan->batch, plan->rows, plan->inner));
      const auto right = map_input(1, plan->right, BHWC(1, plan->batch, plan->inner, plan->columns));
      auto product = builder.BatchedMatMul(left, right);
      nxrt_drift::Check("Lower ML Drift FusedMatMul batch contraction", product.status());
      result = builder.Reshape(*product, flat_shape);
      if (plan->alpha != 1.0f) {
        const auto scaled = builder.AddTensor(flat_shape, DataType::kFloat32);
        auto op = FlatOutputProgram(scaled);
        op->AddSrcTensor("src", result.tensor_desc);
        op->args_.AddFloat("alpha", plan->alpha);
        op->code_ += R"(
  args.dst.Write(args.src.Read(0, 0, slice) * args.alpha, 0, 0, slice);
}
)";
        builder.AddGpuOperation({result}, scaled, std::move(op), "onnx_fused_matmul_scale");
        result = scaled;
      }
      if (narrow) {
        result = PackFloat16Words(builder, result, plan->output_elements, bfloat);
      }
    }
    graph->outputs = {result.id};
    graph->output_ports = {{output_shape, port_type}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift FusedMatMul",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_einsum(const NxrtDriftEinsum *plan, char *error,
                          size_t error_size) {
  try {
    using namespace ml_drift;
    if (!plan || plan->output_elements <= 0 ||
        plan->output_elements > INT32_MAX - 3 || plan->reduction_elements < 0) {
      throw std::invalid_argument(
          "ML Drift Einsum has invalid output or reduction size");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    std::vector<TensorHandle> inputs;
    auto add_input = [&](int elements, DataType type) {
      Channels(&elements, 1);
      const BHWC shape(1, 1, 1, elements);
      inputs.push_back(builder.AddTensor(shape, type));
      graph->inputs.push_back(inputs.back().id);
      graph->input_ports.push_back({shape, type});
    };
    TensorHandle output;
    if (plan->reduction_elements == 0) {
      // Bind the dummy input explicitly for backends that require one.
      add_input(1, DataType::kInt32);
      output = builder.AddTensor(BHWC(1, 1, 1, plan->output_elements),
                                 DataType::kInt32);
      auto op = FlatOutputProgram(output);
      op->AddSrcTensor("dummy", inputs.front().tensor_desc);
      op->code_ +=
          "  args.dst.Write(args.dummy.Read(0, 0, 0), 0, 0, slice);\n}\n";
      builder.AddGpuOperation(inputs, output, std::move(op),
                              "onnx_einsum_empty_reduction");
    } else {
      if (!plan->elements || !plan->dimensions || !plan->strides ||
          plan->operand_count == 0 || plan->output_rank > plan->rank ||
          Channels(plan->dimensions, plan->output_rank) !=
              plan->output_elements ||
          Channels(plan->dimensions + plan->output_rank,
                   plan->rank - plan->output_rank) !=
              plan->reduction_elements) {
        throw std::invalid_argument(
            "ML Drift Einsum has invalid iteration geometry");
      }
      const auto dtype = !plan->gemm && plan->operand_count == 1 &&
                                 plan->reduction_elements == 1
                             ? DataType::kInt32
                             : DataType::kFloat32;
      for (size_t i = 0; i < plan->operand_count; ++i) {
        int64_t max_index = 0;
        for (size_t axis = 0; axis < plan->rank; ++axis) {
          const int stride = plan->strides[i * plan->rank + axis];
          max_index += int64_t(plan->dimensions[axis] - 1) * stride;
          if (stride < 0 || max_index >= plan->elements[i]) {
            throw std::invalid_argument(
                "ML Drift Einsum index program exceeds its operand");
          }
        }
        add_input(plan->elements[i], dtype);
      }
      output = plan->gemm ? EinsumMatMul(builder, inputs, *plan->gemm,
                                         plan->output_elements)
                          : EinsumGeneric(builder, inputs, *plan);
    }
    graph->outputs = {output.id};
    graph->output_ports = {
        {output.tensor_desc.GetBHWCShape(), output.tensor_desc.GetDataType()}};
    GpuModel model;
    nxrt_drift::Check(
        "Finalize ML Drift Einsum",
        builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

namespace {

using namespace ml_drift;

TensorHandle RecurrentZero(GpuModelBuilder &builder, const BHWC &shape) {
  TensorFloat32 value;
  value.shape = shape;
  value.data.resize(shape.DimensionsProduct(), 0.0f);
  return builder.AddConstantTensor(value, DataType::kFloat32);
}

TensorHandle RecurrentMatMul(GpuModelBuilder &builder, const TensorHandle &left,
                             const TensorHandle &right) {
  BatchedMatMulAttributes attrs;
  attrs.transpose_right = true;
  auto product = builder.BatchedMatMul(left, right, attrs);
  nxrt_drift::Check("Lower ML Drift recurrent projection", product.status());
  return *product;
}

TensorHandle RecurrentJoin(GpuModelBuilder &builder,
                           std::vector<TensorHandle> values, Axis axis) {
  while (values.size() > 1) {
    std::vector<TensorHandle> next;
    for (size_t i = 0; i < values.size(); i += 2) {
      next.push_back(i + 1 == values.size()
                         ? values[i]
                         : builder.Concat(values[i], values[i + 1], axis));
    }
    values = std::move(next);
  }
  return values.front();
}

void RecurrentActivation(GPUOperation &op, const std::string &value,
                         const NxrtDriftRecurrentActivation &activation,
                         bool clip) {
  const auto alpha = "alpha_" + value;
  const auto beta = "beta_" + value;
  if (clip) {
    op.code_ += "if (" + value + " < -args.clip_limit) { " + value +
                " = -args.clip_limit; } else if (" + value +
                " > args.clip_limit) { " + value + " = args.clip_limit; }\n";
  }
  if (activation.kind >= 3 && activation.kind <= 8)
    op.args_.AddFloat(alpha, activation.alpha);
  if (activation.kind == 3 || activation.kind == 6 || activation.kind == 7)
    op.args_.AddFloat(beta, activation.beta);

  // Emit explicit branch blocks. ML Drift's WGSL converter cannot lower
  // parenthesized or nested C-style conditional expressions reliably.
  std::string result;
  switch (activation.kind) {
  case 0:
    result = "tanh(" + value + ")";
    break;
  case 1:
    op.code_ += "if (" + value + " < 0.0f) { " + value + " = 0.0f; }\n";
    return;
  case 2:
    result = "1.0f / (1.0f + exp(-" + value + "))";
    break;
  case 3:
    result = "args." + alpha + " * " + value + " + args." + beta;
    break;
  case 4:
    op.code_ += "if (!(" + value + " >= 0.0f)) { " + value + " *= args." +
                alpha + "; }\n";
    return;
  case 5:
    op.code_ += "if (!(" + value + " >= args." + alpha + ")) { " + value +
                " = 0.0f; }\n";
    return;
  case 6:
    result = "args." + alpha + " * tanh(args." + beta + " * " + value + ")";
    break;
  case 7:
    result = "clamp(args." + alpha + " * " + value + " + args." + beta +
             ", 0.0f, 1.0f)";
    break;
  case 8:
    op.code_ += "if (!(" + value + " >= 0.0f)) { " + value + " = args." +
                alpha + " * (exp(" + value + ") - 1.0f); }\n";
    return;
  case 9:
    // Avoid inf/inf in the limiting case while preserving NaNs.
    op.code_ += "if (ucl::Reinterpret<float, uint>(fabs(" + value +
                ")) == 0x7f800000u) { " + value + " = sign(" + value +
                "); } else { " + value + " /= 1.0f + fabs(" + value + "); }\n";
    return;
  case 10: {
    const auto exponential = "exp_" + value;
    const auto correction = "correction_" + value;
    op.code_ += "float " + exponential + " = exp(-fabs(" + value + "));\n";
    op.code_ += "float " + correction + " = log(1.0f + " + exponential +
                ");\nif (" + exponential + " < 0.0001f) { " + correction +
                " = " + exponential + " * (1.0f - 0.5f * " + exponential + "); }\n";
    result = "max(" + value + ", 0.0f) + " + correction;
    break;
  }
  default:
    throw std::invalid_argument(
        "ML Drift recurrent activation kind is invalid");
  }
  op.code_ += value + " = " + result + ";\n";
}

std::unique_ptr<GPUOperation> RecurrentProgram(const TensorHandle &dst) {
  auto op = std::make_unique<GPUOperation>();
  op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  op->AddDstTensor("dst", dst.tensor_desc);
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.dst.Width() || slice >= args.dst.Slices()) return;
)";
  return op;
}

TensorHandle RecurrentMask(GpuModelBuilder &builder, const TensorHandle &active,
                           const std::optional<TensorHandle> &inactive,
                           const TensorHandle &lengths, int time) {
  const auto output =
      builder.AddTensor(active.tensor_desc.GetBHWCShape(), DataType::kFloat32);
  auto op = RecurrentProgram(output);
  op->AddSrcTensor("active_state", active.tensor_desc);
  op->AddSrcTensor("lengths", lengths.tensor_desc);
  op->args_.AddInt("time", time);
  std::vector<TensorHandle> inputs{active, lengths};
  if (inactive) {
    inputs.push_back(*inactive);
    op->AddSrcTensor("inactive_state", inactive->tensor_desc);
  }
  op->code_ += R"(
  int actual_length = args.lengths.Read(0, 0, row / 4)[row % 4];
  float4 choice = ucl::Init<float4>(0.0f);
  if (args.time < actual_length) {
    choice = args.active_state.Read(row, 0, slice);
  }
)";
  if (inactive) {
    op->code_ +=
        "  else { choice = args.inactive_state.Read(row, 0, slice); }\n";
  }
  op->code_ += "  args.dst.Write(choice, row, 0, slice);\n}\n";
  builder.AddGpuOperation(inputs, output, std::move(op),
                          "onnx_recurrent_sequence_mask");
  return output;
}

enum class RecurrentStage { Cell, GruReset, GruFinish };

std::pair<TensorHandle, TensorHandle>
RecurrentStep(GpuModelBuilder &builder, const NxrtDriftRecurrent &plan,
              int direction, const TensorHandle &x_projection,
              const TensorHandle &h_projection, const TensorHandle &previous_h,
              const std::optional<TensorHandle> &previous_c,
              const std::optional<TensorHandle> &peepholes,
              RecurrentStage stage,
              const std::optional<TensorHandle> &update_gate = std::nullopt,
              const std::optional<TensorHandle> &rnn_bias = std::nullopt) {
  const auto shape = previous_h.tensor_desc.GetBHWCShape();
  auto output_h = builder.AddTensor(shape, DataType::kFloat32);
  auto op = RecurrentProgram(output_h);
  std::vector<TensorHandle> sources;
  std::vector<TensorHandle> outputs{output_h};
  auto source = [&](const char *name, const TensorHandle &tensor) {
    sources.push_back(tensor);
    op->AddSrcTensor(name, tensor.tensor_desc);
  };
  source("x_proj", x_projection);
  source("h_proj", h_projection);
  if (plan.cell == 1)
    source("previous_h", previous_h);
  if (previous_c)
    source("previous_c", *previous_c);
  if (peepholes)
    source("peephole_weights", *peepholes);
  if (update_gate)
    source("update_gate", *update_gate);
  if (rnn_bias)
    source("rnn_bias", *rnn_bias);
  TensorHandle extra{};
  const bool output_extra = plan.cell == 2 || stage == RecurrentStage::GruReset;
  if (output_extra) {
    extra = builder.AddTensor(shape, DataType::kFloat32);
    outputs.push_back(extra);
    op->AddDstTensor("extra", extra.tensor_desc);
    op->code_ += "  float4 extra_values = ucl::Init<float4>(0.0f);\n";
  }
  const bool clip = std::isfinite(plan.clip) && plan.clip >= 0;
  if (clip)
    op->args_.AddFloat("clip_limit", plan.clip);
  op->code_ += R"(
  float4 state = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int channel = 4 * slice + lane;
    if (channel >= args.dst.Channels()) continue;
)";
  auto read = [](const std::string &name, const std::string &at,
                 const std::string &row = "row") {
    return "args." + name + ".Read(" + row + ", 0, (" + at + ") / 4)[(" + at +
           ") % 4]";
  };
  auto index = [&](int gate) {
    return gate == 0 ? std::string("channel")
                     : "channel + " + std::to_string(gate * plan.hidden);
  };
  auto gates = [&](int gate) {
    auto at = index(gate);
    return read("x_proj", at) + " + " + read("h_proj", at);
  };
  auto activate = [&](const std::string &name, int slot,
                      bool clip_input = true) {
    RecurrentActivation(*op, name, plan.activations[direction][slot],
                        clip && clip_input);
  };
  if (plan.cell == 0) {
    op->code_ += "float hidden_value = " + gates(0) + ";\n";
    if (rnn_bias) {
      op->code_ += "hidden_value += args.rnn_bias.Read(0, 0, slice)[lane];\n";
    }
    activate("hidden_value", 0);
    op->code_ += "state[lane] = hidden_value;\n";
  } else if (plan.cell == 1) {
    if (stage != RecurrentStage::GruFinish) {
      op->code_ += "float update_value = " + gates(0) + ";\n";
      op->code_ += "float reset_value = " + gates(1) + ";\n";
      activate("update_value", 0);
      activate("reset_value", 0);
    } else {
      op->code_ +=
          "float update_value = args.update_gate.Read(row, 0, slice)[lane];\n";
    }
    op->code_ +=
        "float previous_value = args.previous_h.Read(row, 0, slice)[lane];\n";
    if (stage == RecurrentStage::GruReset) {
      op->code_ += "state[lane] = reset_value * "
                   "previous_value;\nextra_values[lane] = update_value;\n";
    } else {
      const auto x_candidate = read("x_proj", index(2));
      const auto h_candidate =
          stage == RecurrentStage::GruFinish
              ? read("h_proj", "channel")
              : "reset_value * " + read("h_proj", index(2));
      op->code_ +=
          "float candidate = " + x_candidate + " + " + h_candidate + ";\n";
      activate("candidate", 1);
      op->code_ += "state[lane] = (1.0f - update_value) * candidate + "
                   "update_value * previous_value;\n";
    }
  } else {
    op->code_ +=
        "float previous_value = args.previous_c.Read(row, 0, slice)[lane];\n";
    op->code_ += "float input_value = " + gates(0) + ";\n";
    if (peepholes) {
      op->code_ += "input_value += previous_value * " +
                   read("peephole_weights", index(0), "0") + ";\n";
    }
    activate("input_value", 0);
    if (plan.input_forget) {
      op->code_ += "float forget_value = 1.0f - input_value;\n";
    } else {
      op->code_ += "float forget_value = " + gates(2) + ";\n";
      if (peepholes) {
        op->code_ += "forget_value += previous_value * " +
                     read("peephole_weights", index(2), "0") + ";\n";
      }
      activate("forget_value", 0);
    }
    op->code_ += "float candidate = " + gates(3) + ";\n";
    activate("candidate", 1);
    op->code_ += "float cell_value = forget_value * previous_value + "
                 "input_value * candidate;\n";
    op->code_ += "float output_value = " + gates(1) + ";\n";
    if (peepholes) {
      op->code_ += "output_value += cell_value * " +
                   read("peephole_weights", index(1), "0") + ";\n";
    }
    activate("output_value", 0);
    op->code_ += "extra_values[lane] = cell_value;\n";
    activate("cell_value", 2, false);
    op->code_ += "state[lane] = output_value * cell_value;\n";
  }
  op->code_ += "  }\n  args.dst.Write(state, row, 0, slice);\n";
  if (output_extra)
    op->code_ += "  args.extra.Write(extra_values, row, 0, slice);\n";
  op->code_ += "}\n";
  builder.AddGpuOperation(sources, outputs, std::move(op),
                          "onnx_recurrent_cell");
  return {output_h, extra};
}

} // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile_recurrent(const NxrtDriftRecurrent *plan, char *error,
                             size_t error_size) {
  try {
    using namespace ml_drift;
    if (!plan || plan->cell < 0 || plan->cell > 2 || plan->time < 0 ||
        plan->batch <= 0 || plan->hidden <= 0 || plan->input < 0 ||
        plan->directions < 1 || plan->directions > 2 || plan->outputs == 0 ||
        (plan->outputs & ~(plan->cell == 2 ? 7u : 3u)) != 0 ||
        (plan->inputs & ~(plan->cell == 2 ? 255u : 63u)) != 0) {
      throw std::invalid_argument(
          "ML Drift recurrent graph has invalid cell or shape descriptors");
    }
    const int t = plan->time, b = plan->batch, i = plan->input,
              h = plan->hidden, d = plan->directions;
    const int gates = plan->cell == 0 ? 1 : (plan->cell == 1 ? 3 : 4);
    const int32_t gate_dims[] = {gates, h};
    const int gh = Channels(gate_dims, 2);
    const int32_t state_dims[] = {d, b, h};
    Channels(state_dims, 3);
    if (t != 0) {
      const int32_t project_dims[] = {t, b, gh};
      Channels(project_dims, 3);
      if (plan->outputs & 1u) {
        const int32_t sequence_dims[] = {t, d, b, h};
        Channels(sequence_dims, 4);
      }
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    auto input = [&](const BHWC &shape, DataType dtype = DataType::kFloat32) {
      const int32_t dims[] = {shape.b, shape.h, shape.w, shape.c};
      Channels(dims, 4);
      auto handle = builder.AddTensor(shape, dtype);
      graph->inputs.push_back(handle.id);
      graph->input_ports.push_back({shape, dtype});
      return handle;
    };
    auto publish = [&](const TensorHandle &handle) {
      graph->outputs.push_back(handle.id);
      graph->output_ports.push_back({handle.tensor_desc.GetBHWCShape(),
                                     handle.tensor_desc.GetDataType()});
    };
    const BHWC state_shape(1, plan->batch_first ? b : d,
                           plan->batch_first ? d : b, h);
    if (t == 0) {
      if (plan->inputs != 0 || (plan->outputs & 1u) != 0) {
        throw std::invalid_argument(
            "ML Drift empty recurrent sequence requires only state outputs");
      }
      // A one-word source keeps the fill valid on GLES as well.
      const auto dummy = input(BHWC(1, 1, 1, 1), DataType::kInt32);
      const auto flat_shape = BHWC(1, 1, d * b, h);
      for (auto slot : {1u, 2u}) {
        if ((plan->outputs & (1u << slot)) == 0)
          continue;
        const auto dst = builder.AddTensor(flat_shape, DataType::kInt32);
        auto op = RecurrentProgram(dst);
        op->AddSrcTensor("dummy", dummy.tensor_desc);
        op->code_ +=
            "  args.dst.Write(args.dummy.Read(0, 0, 0), row, 0, slice);\n}\n";
        builder.AddGpuOperation({dummy}, dst, std::move(op),
                                "onnx_recurrent_empty_state");
        publish(dst);
      }
    } else {
      const auto present = [&](unsigned slot) {
        return (plan->inputs & (1u << slot)) != 0;
      };
      if (!present(2) || (i != 0 && (!present(0) || !present(1)))) {
        throw std::invalid_argument(
            "ML Drift recurrent graph requires X, W and R when nonempty");
      }
      std::optional<TensorHandle> x, w, bias, lengths, h_initial, c_initial,
          peepholes;
      if (i != 0) {
        const BHWC x_shape(1, plan->batch_first ? b : t,
                           plan->batch_first ? t : b, i);
        x = input(x_shape);
        w = input(BHWC(1, d, gh, i));
      }
      const auto r = input(BHWC(1, d, gh, h));
      if (present(3)) {
        const int32_t bias_dims[] = {2, gh};
        bias = input(BHWC(1, d, 1, Channels(bias_dims, 2)));
      }
      if (present(4))
        lengths = input(BHWC(1, 1, 1, b), DataType::kInt32);
      if (present(5))
        h_initial = input(state_shape);
      if (present(6))
        c_initial = input(state_shape);
      if (present(7)) {
        const int32_t peephole_dims[] = {3, h};
        peepholes = input(BHWC(1, d, 1, Channels(peephole_dims, 2)));
      }
      if (plan->batch_first) {
        if (x)
          x = builder.Transpose(*x, BHWC(0, 2, 1, 3));
        if (h_initial)
          h_initial = builder.Transpose(*h_initial, BHWC(0, 2, 1, 3));
        if (c_initial)
          c_initial = builder.Transpose(*c_initial, BHWC(0, 2, 1, 3));
      }
      if (x)
        x = builder.Reshape(*x, BHWC(1, 1, t * b, i));

      auto direction = [&](const TensorHandle &source, int dir) {
        auto shape = source.tensor_desc.GetBHWCShape();
        if (d == 1)
          return source;
        shape.h = 1;
        return builder.SubTensor(source, BHWC(0, dir, 0, 0), shape);
      };
      const auto zero_state = RecurrentZero(builder, BHWC(1, 1, b, h));
      std::vector<TensorHandle> final_h, final_c, sequence;
      for (int dir = 0; dir < d; ++dir) {
        const auto rd = direction(r, dir);
        const auto gd = i == 0
                            ? RecurrentZero(builder, BHWC(1, 1, t * b, gh))
                            : RecurrentMatMul(builder, *x, direction(*w, dir));
        auto x_proj = gd;
        std::optional<TensorHandle> r_bias, rnn_bias, p;
        if (bias) {
          const auto bd = direction(*bias, dir);
          const auto w_bias =
              builder.SubTensor(bd, BHWC(0, 0, 0, 0), BHWC(1, 1, 1, gh));
          const auto rb =
              builder.SubTensor(bd, BHWC(0, 0, 0, gh), BHWC(1, 1, 1, gh));
          if (plan->cell == 0) {
            rnn_bias = builder.Add(w_bias, rb);
          } else {
            r_bias = rb;
            x_proj = builder.Add(x_proj, w_bias);
          }
        }
        if (peepholes)
          p = direction(*peepholes, dir);
        auto previous_h = h_initial ? direction(*h_initial, dir) : zero_state;
        std::optional<TensorHandle> previous_c;
        if (plan->cell == 2)
          previous_c = c_initial ? direction(*c_initial, dir) : zero_state;
        std::optional<TensorHandle> candidate_weights, candidate_bias;
        if (plan->cell == 1 && !plan->linear_before_reset) {
          candidate_weights =
              builder.SubTensor(rd, BHWC(0, 0, 2 * h, 0), BHWC(1, 1, h, h));
          if (r_bias)
            candidate_bias = builder.SubTensor(*r_bias, BHWC(0, 0, 0, 2 * h),
                                               BHWC(1, 1, 1, h));
        }
        std::vector<TensorHandle> steps;
        if (plan->outputs & 1u)
          steps.resize(t);
        for (int step = 0; step < t; ++step) {
          const int time =
              plan->reverse_first || dir == 1 ? t - 1 - step : step;
          const auto xp = builder.SubTensor(x_proj, BHWC(0, 0, time * b, 0),
                                            BHWC(1, 1, b, gh));
          auto hp = RecurrentMatMul(builder, previous_h, rd);
          if (r_bias)
            hp = builder.Add(hp, *r_bias);
          TensorHandle next_h{}, next_c{};
          if (candidate_weights) {
            const auto [reset_h, update] = RecurrentStep(
                builder, *plan, dir, xp, hp, previous_h, std::nullopt,
                std::nullopt, RecurrentStage::GruReset);
            auto candidate =
                RecurrentMatMul(builder, reset_h, *candidate_weights);
            if (candidate_bias)
              candidate = builder.Add(candidate, *candidate_bias);
            next_h = RecurrentStep(builder, *plan, dir, xp, candidate,
                                   previous_h, std::nullopt, std::nullopt,
                                   RecurrentStage::GruFinish, update)
                         .first;
          } else {
            std::tie(next_h, next_c) = RecurrentStep(
                builder, *plan, dir, xp, hp, previous_h, previous_c, p,
                RecurrentStage::Cell, std::nullopt, rnn_bias);
          }
          if (!steps.empty()) {
            steps[time] = lengths ? RecurrentMask(builder, next_h, std::nullopt,
                                                  *lengths, time)
                                  : next_h;
          }
          previous_h = lengths ? RecurrentMask(builder, next_h, previous_h,
                                               *lengths, time)
                               : next_h;
          if (previous_c) {
            previous_c = lengths ? RecurrentMask(builder, next_c, previous_c,
                                                 *lengths, time)
                                 : next_c;
          }
        }
        if (!steps.empty()) {
          sequence.push_back(builder.Reshape(
              RecurrentJoin(builder, std::move(steps), Axis::kHeight),
              BHWC(1, t, 1, b * h)));
        }
        if (plan->outputs & 2u) {
          final_h.push_back(lengths ? RecurrentMask(builder, previous_h,
                                                    std::nullopt, *lengths, 0)
                                    : previous_h);
        }
        if (plan->outputs & 4u) {
          final_c.push_back(lengths ? RecurrentMask(builder, *previous_c,
                                                    std::nullopt, *lengths, 0)
                                    : *previous_c);
        }
      }
      if (!sequence.empty()) {
        auto y = RecurrentJoin(builder, std::move(sequence), Axis::kWidth);
        if (plan->batch_first) {
          y = builder.Transpose(builder.Reshape(y, BHWC(t, d, b, h)),
                                BHWC(2, 0, 1, 3));
        }
        publish(y);
      }
      auto publish_state = [&](std::vector<TensorHandle> states) {
        if (states.empty())
          return;
        auto state = RecurrentJoin(builder, std::move(states), Axis::kHeight);
        if (plan->batch_first)
          state = builder.Transpose(state, BHWC(0, 2, 1, 3));
        publish(state);
      };
      publish_state(std::move(final_h));
      publish_state(std::move(final_c));
    }
    GpuModel model;
    nxrt_drift::Check(
        "Finalize ML Drift recurrent graph",
        builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

namespace {

void AddRandomState(FixedGridOperation &op, const ml_drift::TensorHandle &state,
                    int words_per_sample) {
  op.AddSrcTensor("seed_words", state.tensor_desc);
  op.args_.AddInt("words_per_sample", words_per_sample);
  op.code_ += R"(
  int4 state_bits = args.seed_words.Read(0, 0, 0);
  uint key_lo = ucl::Reinterpret<int, uint>(state_bits.x);
  uint key_hi = ucl::Reinterpret<int, uint>(state_bits.y);
  uint start_lo = ucl::Reinterpret<int, uint>(state_bits.z);
  uint start_hi = ucl::Reinterpret<int, uint>(state_bits.w);
)";
}

void AppendRandomWords(std::string &code) {
  // SplitMix64 has the same key/counter permutation as the native RNG.
  // Two u32 halves keep the shader portable to devices without u64.
  code += R"(
    uint2 random_bits = ucl::Init<uint2>(0u);
    for (int word_index = 0; word_index < args.words_per_sample; ++word_index) {
      uint advance = ucl::Convert<uint>(element) * ucl::Convert<uint>(args.words_per_sample) +
                     ucl::Convert<uint>(word_index);
      uint lo = start_lo + advance;
      uint hi = start_hi;
      if (lo < start_lo) { hi += 1u; }
      for (int stage = 0; stage < 3; ++stage) {
        uint multiplier_lo = 0x7f4a7c15u;
        uint multiplier_hi = 0x9e3779b9u;
        if (stage > 0) {
          uint shift = 30u;
          multiplier_lo = 0x1ce4e5b9u;
          multiplier_hi = 0xbf58476du;
          if (stage == 2) {
            shift = 27u;
            multiplier_lo = 0x133111ebu;
            multiplier_hi = 0x94d049bbu;
          }
          lo ^= (lo >> shift) | (hi << (32u - shift));
          hi ^= hi >> shift;
        }
        // High word of lo * multiplier_lo via four 16-bit products.
        uint a_lo = lo & 0xffffu;
        uint a_hi = lo >> 16u;
        uint b_lo = multiplier_lo & 0xffffu;
        uint b_hi = multiplier_lo >> 16u;
        uint cross_lo = a_hi * b_lo + ((a_lo * b_lo) >> 16u);
        uint cross_hi = a_lo * b_hi + (cross_lo & 0xffffu);
        uint carry = a_hi * b_hi + (cross_lo >> 16u) + (cross_hi >> 16u);
        hi = hi * multiplier_lo + lo * multiplier_hi + carry;
        lo *= multiplier_lo;
        if (stage == 0) {
          lo += key_lo;
          hi += key_hi;
          if (lo < key_lo) { hi += 1u; }
        }
      }
      random_bits[word_index] = hi ^ (hi >> 31u);
    }
)";
}

} // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile_random(int32_t count, int32_t mode, float offset,
                         float endpoint, char *error, size_t error_size) {
  using namespace ml_drift;
  try {
    if (count < 1 || count > INT32_MAX - 3 || (mode != 0 && mode != 1) ||
        !std::isfinite(offset) || !std::isfinite(endpoint) ||
        (mode == 0 ? endpoint < offset : endpoint < 0.0f)) {
      throw std::invalid_argument("ML Drift random generator needs a nonempty FP32 output and valid finite distribution parameters");
    }
    const bool normal = mode == 1;
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    const BHWC state_shape(1, 1, 1, 4);
    const BHWC result_shape(1, 1, 1, count);
    const auto state = builder.AddTensor(state_shape, DataType::kInt32);
    const auto output = builder.AddTensor(result_shape, DataType::kFloat32);
    auto op = FlatOutputProgram(output);
    AddRandomState(*op, state, normal ? 2 : 1);
    op->args_.AddFloat("offset", offset);
    op->args_.AddFloat("endpoint", endpoint);
    if (!normal) {
      op->args_.AddFloat("highest_value", std::nextafter(endpoint, offset));
    }
    op->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int element = 4 * slice + lane;
    if (element >= args.dst.Channels()) continue;
)";
    AppendRandomWords(op->code_);
    if (normal) {
      op->code_ += R"(
    // Half-bin offsets keep the Box-Muller transform away from log(0).
    float radial = (ucl::Convert<float>(random_bits.x >> 9u) + 0.5f) * 0.00000011920928955078125f;
    float angle = (ucl::Convert<float>(random_bits.y >> 9u) + 0.5f) * 0.00000011920928955078125f;
    // Normalize the positive, normal radial input to a tight interval
    // around one. This also keeps log stable when radial is close to one.
    uint radial_bits = ucl::Reinterpret<float, uint>(radial);
    int exponent = ucl::Convert<int>(radial_bits >> 23u) - 127;
    float mantissa = ucl::Reinterpret<uint, float>((radial_bits & 0x7fffffu) | 0x3f800000u);
    if (mantissa > 1.41421356237f) {
      mantissa *= 0.5f;
      exponent += 1;
    }
    float z = (mantissa - 1.0f) / (mantissa + 1.0f);
    float zz = z * z;
    float radial_log = ucl::Convert<float>(exponent) * 0.69314718056f +
        2.0f * z * (1.0f + zz * (1.0f / 3.0f + zz * (1.0f / 5.0f +
                                               zz * (1.0f / 7.0f + zz / 9.0f))));
    float value = 6.283185307179586f * angle;
)";
      AppendPortableTrig(op->code_, false);
      op->code_ += R"(
    float standard = sqrt(-2.0f * radial_log) * value;
    result[lane] = args.offset + args.endpoint * standard;
)";
    } else {
      op->code_ += R"(
    float unit = ucl::Convert<float>(random_bits.x >> 8u) * 0.000000059604644775390625f;
    // Interpolate across zero without overflowing high - low in FP32.
    float value = args.offset * (1.0f - unit) + args.endpoint * unit;
    result[lane] = clamp(value, args.offset, args.highest_value);
)";
    }
    op->code_ += "  }\n  args.dst.Write(result, 0, 0, slice);\n}\n";
    builder.AddGpuOperation({state}, output, std::move(op), "onnx_random_generator");
    graph->inputs = {state.id};
    graph->input_ports = {{state_shape, DataType::kInt32}};
    graph->outputs = {output.id};
    graph->output_ports = {{result_shape, DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift random generator",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

namespace {

ml_drift::TensorHandle MultinomialCdf(ml_drift::GpuModelBuilder &builder,
                                    const ml_drift::TensorHandle &logits,
                                    const ml_drift::BHWC &shape) {
  using namespace ml_drift;
  const auto output = builder.AddTensor(shape, DataType::kFloat32);
  const int grid_x = std::min(shape.w, 1024);
  const int grid_rows = (shape.w + grid_x - 1) / grid_x;
  const int grid_y = std::min(grid_rows, 1024);
  auto op = std::make_unique<FixedGridOperation>(
      int3(grid_x, grid_y, (grid_rows + grid_y - 1) / grid_y));
  op->AddSrcTensor("logits", logits.tensor_desc);
  op->AddDstTensor("cdf", output.tensor_desc);
  op->args_.AddInt("grid_x", grid_x);
  op->args_.AddInt("grid_y", grid_y);
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.grid_x || y >= args.grid_y) return;
  uint row_id = (ucl::Convert<uint>(ucl::GetGlobalId<2>()) *
                 ucl::Convert<uint>(args.grid_y) + ucl::Convert<uint>(y)) *
                ucl::Convert<uint>(args.grid_x) + ucl::Convert<uint>(x);
  if (row_id >= ucl::Convert<uint>(args.cdf.Width())) return;
  int row = ucl::Convert<int>(row_id);
  int classes = args.cdf.Channels();
  float best = -3.4028234663852886e38f;
  for (int s = 0; s < args.logits.Slices(); ++s) {
    float4 values = args.logits.Read(row, 0, s);
    for (int lane = 0; lane < 4; ++lane) {
      if (4 * s + lane < classes) { best = max(best, values[lane]); }
    }
  }
  float total = 0.0f;
  for (int s = 0; s < args.logits.Slices(); ++s) {
    float4 values = args.logits.Read(row, 0, s);
    float4 cumulative = ucl::Init<float4>(0.0f);
    for (int lane = 0; lane < 4; ++lane) {
      if (4 * s + lane < classes) {
        total += exp(values[lane] - best);
        cumulative[lane] = total;
      }
    }
    args.cdf.Write(cumulative, row, 0, s);
  }
}
)";
  builder.AddGpuOperation({logits}, output, std::move(op), "onnx_multinomial_cdf");
  return output;
}

} // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile_sampler(int32_t mode, int32_t rows, int32_t classes,
                          int32_t samples, int32_t result_words,
                          char *error, size_t error_size) {
  using namespace ml_drift;
  try {
    const bool multinomial = mode == 1;
    if ((mode != 0 && !multinomial) ||
        (result_words != 1 && (!multinomial || result_words != 2)) ||
        (!multinomial && (classes != 1 || samples != 1))) {
      throw std::invalid_argument("ML Drift sampler has an unsupported mode or output type");
    }
    const int32_t result_factors[] = {rows, samples, result_words};
    const int32_t input_factors[] = {rows, classes};
    const BHWC state_shape(1, 1, 1, 4);
    const BHWC source_shape = multinomial
        ? BHWC(1, 1, rows, classes)
        : BHWC(1, 1, 1, Channels(input_factors, 2));
    const BHWC result_shape(1, 1, 1, Channels(result_factors, 3));
    if (multinomial) {
      Channels(input_factors, 2);
      const int32_t padded_factors[] = {rows, ((classes + 3) / 4) * 4};
      Channels(padded_factors, 2);
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    const auto input = builder.AddTensor(source_shape, DataType::kFloat32);
    const auto state = builder.AddTensor(state_shape, DataType::kInt32);
    const auto data = multinomial ? MultinomialCdf(builder, input, source_shape) : input;
    const auto result_type = multinomial ? DataType::kInt32 : DataType::kFloat32;
    const auto output = builder.AddTensor(result_shape, result_type);
    auto op = FlatOutputProgram(output);
    AddRandomState(*op, state, 1);
    op->AddSrcTensor("data", data.tensor_desc);
    op->code_ += multinomial ? "  int4 result = ucl::Init<int4>(0);\n"
                             : "  float4 result = ucl::Init<float4>(0.0f);\n";
    op->code_ += R"(
  for (int lane = 0; lane < 4; ++lane) {
    int index = 4 * slice + lane;
    if (index >= args.dst.Channels()) continue;
)";
    if (result_words == 2) {
      // Class IDs fit in the low u32 of each little-endian INT64 result.
      op->code_ += "    if (index % 2 != 0) continue;\n    int element = index / 2;\n";
    } else {
      op->code_ += "    int element = index;\n";
    }
    AppendRandomWords(op->code_);
    if (multinomial) {
      op->args_.AddInt("samples", samples);
      op->args_.AddInt("last_class", classes - 1);
      op->code_ += R"(
    float unit = ucl::Convert<float>(random_bits.x >> 8u) * 0.000000059604644775390625f;
    int row = element / args.samples;
    float total = args.data.Read(row, 0, args.last_class / 4)[args.last_class % 4];
    float below_total = ucl::Reinterpret<uint, float>(ucl::Reinterpret<float, uint>(total) - 1u);
    float draw_threshold = min(total * unit, below_total);
    int lo = 0;
    int hi = args.last_class;
    while (lo < hi) {
      int middle = lo + (hi - lo) / 2;
      float bound = args.data.Read(row, 0, middle / 4)[middle % 4];
      if (draw_threshold < bound) { hi = middle; } else { lo = middle + 1; }
    }
    result[lane] = lo;
)";
    } else {
      op->code_ += R"(
    float unit = (ucl::Convert<float>(random_bits.x >> 9u) + 0.5f) * 0.00000011920928955078125f;
    float probability = args.data.Read(0, 0, slice)[lane];
    result[lane] = unit < probability ? 1.0f : 0.0f;
)";
    }
    op->code_ += "  }\n  args.dst.Write(result, 0, 0, slice);\n}\n";
    builder.AddGpuOperation({state, data}, output, std::move(op),
                            multinomial ? "onnx_multinomial" : "onnx_bernoulli");
    graph->inputs = {state.id, input.id};
    graph->input_ports = {{state_shape, DataType::kInt32},
                          {source_shape, DataType::kFloat32}};
    graph->outputs = {output.id};
    graph->output_ports = {{result_shape, result_type}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift sampler",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_loss(const int32_t geometry[3], int32_t reduction,
                       uint32_t flags, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry || geometry[0] < 0 || geometry[1] < 0 || geometry[2] < 0 ||
        reduction < 0 || reduction > 2 || (flags & ~7u) != 0) {
      throw std::invalid_argument("ML Drift classification loss has invalid geometry, reduction, or flags");
    }
    const int batch = geometry[0], classes = geometry[1], spatial = geometry[2];
    const bool weighted = (flags & 1u) != 0;
    const bool softmax = (flags & 2u) != 0;
    const bool return_log_prob = (flags & 4u) != 0;
    const bool mean = reduction == 2;
    const int32_t target_dims[] = {batch, spatial};
    const int elements = batch == 0 || spatial == 0 ? 0 : Channels(target_dims, 2);
    const bool has_scores = elements != 0 && classes != 0;
    const int loss_count = reduction == 0 ? elements : 1;
    if (loss_count == 0 || (!has_scores && weighted) ||
        (return_log_prob && (!softmax || !has_scores))) {
      throw std::invalid_argument("ML Drift classification loss has inconsistent empty geometry or log_prob request");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    auto input = [&](const BHWC &shape, DataType type) {
      auto port = builder.AddTensor(shape, type);
      graph->inputs.push_back(port.id);
      graph->input_ports.push_back({shape, type});
      return port;
    };
    auto publish = [&](const TensorHandle &tensor) {
      graph->outputs.push_back(tensor.id);
      graph->output_ports.push_back({tensor.tensor_desc.GetBHWCShape(),
                                     tensor.tensor_desc.GetDataType()});
    };

    // The logical input can be empty or have zero classes with all labels
    // ignored. GLES still requires a bound input buffer for the GPU fill.
    const auto labels = input(BHWC(1, 1, 1, has_scores ? elements : 1), DataType::kInt32);
    if (!has_scores) {
      const auto result = builder.AddTensor(BHWC(1, 1, 1, loss_count), DataType::kInt32);
      auto fill = FlatOutputProgram(result);
      fill->AddSrcTensor("labels", labels.tensor_desc);
      fill->args_.AddInt("fill_bits", mean ? 0x7fc00000 : 0);
      fill->code_ += R"(
  int bits = args.labels.Read(0, 0, 0).x | args.fill_bits;
  args.dst.Write(ucl::Init<int4>(bits), 0, 0, slice);
}
)";
      builder.AddGpuOperation({labels}, result, std::move(fill), "onnx_loss_empty");
      publish(result);
    } else {
      Channels(geometry, 3);
      // Map N,C,... to height, width, channels. Reducing width preserves the
      // ONNX class axis, including every distinct spatial position.
      const auto scores = input(BHWC(1, batch, classes, spatial), DataType::kFloat32);
      const int32_t log_softmax[] = {2, 0, 0};
      const auto log_probs = softmax ? LogSoftmax(builder, scores, log_softmax) : scores;
      const BHWC per_item_shape(1, 1, 1, elements);
      const auto per_item = builder.AddTensor(per_item_shape, DataType::kFloat32);
      auto gather = FlatOutputProgram(per_item);
      gather->AddSrcTensor("labels", labels.tensor_desc);
      gather->AddSrcTensor("log_probs", log_probs.tensor_desc);
      gather->args_.AddInt("spatial", spatial);
      std::vector<TensorHandle> sources{labels, log_probs};
      std::vector<TensorHandle> destinations{per_item};
      if (weighted) {
        const auto weights = input(BHWC(1, 1, 1, classes), DataType::kFloat32);
        sources.push_back(weights);
        gather->AddSrcTensor("weights", weights.tensor_desc);
      }
      if (mean) {
        const auto per_item_scale = builder.AddTensor(per_item_shape, DataType::kFloat32);
        destinations.push_back(per_item_scale);
        gather->AddDstTensor("per_item_scale", per_item_scale.tensor_desc);
        gather->code_ += "  float4 scales = ucl::Init<float4>(0.0f);\n";
      }
      gather->code_ += R"(
  float4 values = ucl::Init<float4>(0.0f);
  int4 ids = args.labels.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    int item = slice * 4 + lane;
    int class_id = ids[lane];
    if (item >= args.dst.Channels() || class_id < 0 ||
        class_id >= args.log_probs.Width()) continue;
    int b = item / args.spatial;
    int s = item % args.spatial;
    float log_prob = args.log_probs.Read(class_id, b, s / 4)[s % 4];
)";
      if (weighted) {
        gather->code_ += "    float scale = args.weights.Read(0, 0, class_id / 4)[class_id % 4];\n";
        gather->code_ += "    values[lane] = -log_prob * scale;\n";
      } else {
        gather->code_ += "    values[lane] = -log_prob;\n";
      }
      if (mean) {
        gather->code_ += weighted ? "    scales[lane] = scale;\n" : "    scales[lane] = 1.0f;\n";
      }
      gather->code_ += "  }\n  args.dst.Write(values, 0, 0, slice);\n";
      if (mean) {
        gather->code_ += "  args.per_item_scale.Write(scales, 0, 0, slice);\n";
      }
      gather->code_ += "}\n";
      builder.AddGpuOperation(sources, destinations, std::move(gather), "onnx_loss_gather");
      if (reduction == 0) {
        publish(per_item);
      } else {
        const auto total = builder.Reduce(per_item, Reduce::Type::kSum, {Axis::kChannels});
        if (!mean) {
          publish(total);
        } else {
          const auto denominator = builder.Reduce(destinations[1], Reduce::Type::kSum, {Axis::kChannels});
          const auto result = builder.AddTensor(BHWC(1, 1, 1, 1), DataType::kInt32);
          auto divide = FlatOutputProgram(result);
          divide->AddSrcTensor("numerator", total.tensor_desc);
          divide->AddSrcTensor("denominator", denominator.tensor_desc);
          divide->code_ += R"(
  float numerator = args.numerator.Read(0, 0, 0).x;
  float denominator = args.denominator.Read(0, 0, 0).x;
  uint nbits = ucl::Reinterpret<float, uint>(numerator);
  uint dbits = ucl::Reinterpret<float, uint>(denominator);
  uint numerator_abs = nbits & 0x7fffffffu;
  uint denominator_abs = dbits & 0x7fffffffu;
  uint bits = 0u;
  // Write raw FP32 payloads so WGSL need not evaluate 0/0 or inf/inf.
  if (numerator_abs > 0x7f800000u || denominator_abs > 0x7f800000u ||
      (numerator_abs == 0x7f800000u && denominator_abs == 0x7f800000u)) {
    bits = 0x7fc00000u;
  } else if (denominator_abs == 0u) {
    if (numerator_abs == 0u) { bits = 0x7fc00000u; }
    else { bits = ((nbits ^ dbits) & 0x80000000u) | 0x7f800000u; }
  } else if (numerator_abs == 0x7f800000u) {
    bits = ((nbits ^ dbits) & 0x80000000u) | 0x7f800000u;
  } else if (denominator_abs == 0x7f800000u || numerator_abs == 0u) {
    bits = (nbits ^ dbits) & 0x80000000u;
  } else {
    bits = ucl::Reinterpret<float, uint>(numerator / denominator);
  }
  args.dst.Write(ucl::Init<int4>(ucl::Reinterpret<uint, int>(bits)), 0, 0, slice);
}
)";
          builder.AddGpuOperation({total, denominator}, result, std::move(divide), "onnx_loss_weighted_mean");
          publish(result);
        }
      }
      if (return_log_prob) {
        publish(log_probs);
      }
    }
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift classification loss",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_tfidf(const int32_t geometry[8], int32_t mode,
                        const int32_t *groups, const int32_t *grams,
                        const int32_t *pool, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry || mode < 0 || mode > 2) {
      throw std::invalid_argument("ML Drift TfIdfVectorizer has invalid geometry or weighting mode");
    }
    const int batch = geometry[0], row_size = geometry[1], width = geometry[2];
    const int words = geometry[3], max_stride = geometry[4], group_count = geometry[5];
    const int gram_count = geometry[6], pool_words = geometry[7];
    if (row_size < 0 || (words != 1 && words != 2) || max_stride <= 0 ||
        group_count < 0 || gram_count < 0 || pool_words < 0 || pool_words % 2 != 0 ||
        (group_count == 0) != (gram_count == 0) ||
        (gram_count == 0) != (pool_words == 0)) {
      throw std::invalid_argument("ML Drift TfIdfVectorizer has inconsistent row or vocabulary geometry");
    }
    const int32_t result_dims[] = {batch, width};
    const int32_t token_dims[] = {batch, row_size, words};
    const int32_t group_dims[] = {group_count, 4};
    const int32_t gram_dims[] = {gram_count, 4};
    const bool active = row_size != 0 && group_count != 0;
    const BHWC token_shape(1, 1, 1, active ? Channels(token_dims, 3) : 1);
    const BHWC result_shape(1, 1, 1, Channels(result_dims, 2));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto tokens = builder.AddTensor(token_shape, DataType::kInt32);
    const auto result = builder.AddTensor(result_shape, DataType::kInt32);
    auto op = FlatOutputProgram(result);
    op->AddSrcTensor("tokens", tokens.tensor_desc);
    std::vector<TensorHandle> sources{tokens};
    if (!active) {
      // GLES still needs a bound input buffer. The dummy contains one zero.
      op->code_ += R"(
  args.dst.Write(ucl::Init<int4>(args.tokens.Read(0, 0, 0).x), 0, 0, slice);
}
)";
    } else {
      Channels(group_dims, 2);
      Channels(gram_dims, 2);
      if (!groups || !grams || !pool || pool_words > INT32_MAX - 3) {
        throw std::invalid_argument("ML Drift TfIdfVectorizer vocabulary buffers must be valid");
      }
      // Validate the sparse directory before uploading it. Each group owns a
      // disjoint, nonempty range of increasing-length n-grams.
      int previous_output = -1;
      int next_gram = 0;
      for (int g = 0; g < group_count; ++g) {
        const int32_t *group = groups + g * 4;
        if (group[0] <= previous_output || group[0] >= width ||
            group[1] != next_gram || group[2] <= group[1] || group[2] > gram_count) {
          throw std::invalid_argument("ML Drift TfIdfVectorizer has an invalid sparse output directory");
        }
        int last_length = 0;
        int shortest_skipping = 0;
        for (int i = group[1]; i < group[2]; ++i) {
          const int32_t *gram = grams + i * 4;
          if (gram[0] < 0 || gram[1] <= 0 || gram[1] < last_length ||
              int64_t{gram[0]} + gram[1] > pool_words / 2) {
            throw std::invalid_argument("ML Drift TfIdfVectorizer n-gram is outside the token pool");
          }
          last_length = gram[1];
          if (gram[1] > 1 && shortest_skipping == 0) shortest_skipping = gram[1];
        }
        if (group[3] != shortest_skipping) {
          throw std::invalid_argument("ML Drift TfIdfVectorizer has invalid minimum skip-gram length");
        }
        previous_output = group[0];
        next_gram = group[2];
      }
      if (next_gram != gram_count) {
        throw std::invalid_argument("ML Drift TfIdfVectorizer sparse directory does not cover the pool");
      }
      auto constant = [&](const char *name, const int32_t *data, int size) {
        TensorDescriptor contents(DataType::kInt32, TensorStorageType::kBuffer, Layout::kHWC);
        contents.SetBHWCShape(BHWC(1, 1, 1, size));
        contents.UploadData(data);
        const auto tensor = builder.AddConstantTensor(std::move(contents));
        sources.push_back(tensor);
        op->AddSrcTensor(name, tensor.tensor_desc);
      };
      constant("groups", groups, group_count * 4);
      constant("grams", grams, gram_count * 4);
      constant("pool", pool, pool_words);
      op->args_.AddInt("width", width);
      op->args_.AddInt("row_size", row_size);
      op->args_.AddInt("word_count", words);
      op->args_.AddInt("max_stride", std::min(max_stride, std::max(1, row_size - 1)));
      op->args_.AddInt("mode", mode);
      op->code_ += R"(
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int item = 4 * slice + lane;
    if (item >= args.dst.Channels()) continue;
    int feature = item % args.width;
    int row_start = (item / args.width) * args.row_size;
    int lo = 0;
    int hi = args.groups.Slices();
    while (lo < hi) {
      int mid = lo + (hi - lo) / 2;
      int key = args.groups.Read(0, 0, mid).x;
      if (key < feature) { lo = mid + 1; }
      else { hi = mid; }
    }
    if (lo >= args.groups.Slices()) continue;
    int4 group = args.groups.Read(0, 0, lo);
    if (group.x != feature) continue;
    int first_length = args.grams.Read(0, 0, group.y).y;
    if (first_length > args.row_size) continue;
    int max_distance = 1;
    if (group.w > 1) {
      max_distance = max(1, min(args.max_stride, (args.row_size - 1) / (group.w - 1)));
    }
    float accumulated = 0.0f;
    uint special_bits = 0u;
    for (int distance = 1; distance <= max_distance; ++distance) {
      int min_length = first_length;
      if (distance != 1) { min_length = group.w; }
      int last_start = args.row_size - 1 - (min_length - 1) * distance;
      for (int start = 0; start <= last_start; ++start) {
        int reach = (args.row_size - 1 - start) / distance;
        for (int g = group.y; g < group.z; ++g) {
          int4 gram = args.grams.Read(0, 0, g);
          if (distance != 1 && gram.y == 1) continue;
          if (gram.y - 1 > reach) break;
          bool same = true;
          for (int part = 0; part < gram.y; ++part) {
            int token_index = row_start + start + part * distance;
            int word = token_index * args.word_count;
            int4 token_slice = args.tokens.Read(0, 0, word / 4);
            int low_word = token_slice[word % 4];
            int high_word = 0;
            if (args.word_count == 2) { high_word = token_slice[(word % 4) + 1]; }
            else if (low_word < 0) { high_word = -1; }
            int at = 2 * (gram.x + part);
            int4 expected_slice = args.pool.Read(0, 0, at / 4);
            if (low_word != expected_slice[at % 4] ||
                high_word != expected_slice[(at % 4) + 1]) {
              same = false;
              break;
            }
          }
          if (!same) continue;
          if (args.mode == 0) {
            accumulated += 1.0f;
          } else {
            uint weight_bits = ucl::Reinterpret<int, uint>(gram.z);
            uint magnitude = weight_bits & 0x7fffffffu;
            if (args.mode == 1) {
              // Preserve the latest match in distance/start/length order,
              // including when distinct grams share an output index.
              special_bits = weight_bits;
            } else if (magnitude >= 0x7f800000u) {
              if (magnitude > 0x7f800000u ||
                  (special_bits != 0u && special_bits != weight_bits)) {
                special_bits = 0x7fc00000u;
              } else {
                special_bits = weight_bits;
              }
            } else if (special_bits == 0u) {
              accumulated += ucl::Reinterpret<uint, float>(weight_bits);
            }
          }
        }
      }
    }
    if (args.mode != 1 && special_bits == 0u) {
      special_bits = ucl::Reinterpret<float, uint>(accumulated);
    }
    result[lane] = ucl::Reinterpret<uint, int>(special_bits);
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    }
    builder.AddGpuOperation(sources, result, std::move(op), "onnx_tfidf_vectorize");
    graph->inputs = {tokens.id};
    graph->input_ports = {{token_shape, DataType::kInt32}};
    graph->outputs = {result.id};
    graph->output_ports = {{result_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift TfIdfVectorizer",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_linear_attention(const int32_t geometry[15], float scale,
                                    char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) throw std::invalid_argument("ML Drift LinearAttention geometry is missing");
    const int b_count = geometry[0], seq = geometry[1], q_heads = geometry[2];
    const int k_heads = geometry[3], state_heads = geometry[4];
    const int dk = geometry[5], dv = geometry[6];
    const int decay = geometry[7], beta = geometry[8];
    const bool past = geometry[9] != 0, present = geometry[10] != 0;
    const bool trajectory = geometry[11] != 0;
    const int window = geometry[12], storage = geometry[13], state_storage = geometry[14];
    if (b_count <= 0 || seq <= 0 || q_heads <= 0 || k_heads <= 0 ||
        state_heads <= 0 || dk <= 0 || dv <= 0 ||
        state_heads % k_heads != 0 ||
        std::max(q_heads, state_heads) % std::min(q_heads, state_heads) != 0 ||
        (decay < 0 || decay > 2) || (beta < 0 || beta > 2) ||
        window < 0 || int64_t(seq) + window > INT32_MAX ||
        (window > 0 && trajectory) || storage < 0 || storage > 2 ||
        state_storage < 0 || state_storage > 2 || !std::isfinite(scale)) {
      throw std::invalid_argument("ML Drift LinearAttention has invalid head, state, or storage geometry");
    }
    const auto size = [](const BHWC &shape) {
      const int dims[] = {shape.b, shape.h, shape.w, shape.c};
      return Channels(dims, 4);
    };
    const int window_dims[] = {b_count, std::max(1, window)};
    const int state_batches = Channels(window_dims, 2);
    const int work_dims[] = {b_count, state_heads};
    const int work_rows = Channels(work_dims, 2);
    const int token_dims[] = {b_count, seq};
    const int token_rows = Channels(token_dims, 2);
    const int present_dims[] = {state_batches, state_heads};
    const int present_rows = Channels(present_dims, 2);
    const int slices = 1 + (dv - 1) / 4;
    const int out_heads = std::max(q_heads, state_heads);
    const BHWC q_shape(1, token_rows, q_heads, dk);
    const BHWC k_shape(1, token_rows, k_heads, dk);
    const BHWC v_shape(1, token_rows, state_heads, dv);
    const BHWC present_shape(1, present_rows, dk, dv);
    const BHWC y_shape(1, token_rows, out_heads, dv);
    const int trajectory_dims[] = {b_count, seq, state_heads};
    const BHWC states_shape(1, trajectory ? Channels(trajectory_dims, 3) : 1, dk, dv);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto input = [&](const BHWC &shape, int type) {
      const int count = size(shape);
      const auto dtype = type ? DataType::kInt32 : DataType::kFloat32;
      const auto port_shape = type ? BHWC(1, 1, 1, (count + 1) / 2) : shape;
      const auto port = builder.AddTensor(port_shape, dtype);
      graph->inputs.push_back(port.id);
      graph->input_ports.push_back({port_shape, dtype});
      if (!type) return port;
      return builder.Reshape(UnpackFloat16Words(builder, port, count, type == 2), shape);
    };
    const auto q = input(q_shape, storage);
    const auto k = input(k_shape, storage);
    const auto v = input(v_shape, storage);
    const auto y = builder.AddTensor(y_shape, DataType::kFloat32);
    std::vector<TensorHandle> sources{q, k, v};
    std::vector<TensorHandle> destinations{y};
    auto op = std::make_unique<FixedGridOperation>(int3(work_rows, slices, 1));
    op->AddSrcTensor("q", q.tensor_desc);
    op->AddSrcTensor("k", k.tensor_desc);
    op->AddSrcTensor("v", v.tensor_desc);
    op->AddDstTensor("dst", y.tensor_desc);
    const auto add_operand = [&](const char *name, const BHWC &shape, int type) {
      const auto tensor = input(shape, type);
      sources.push_back(tensor);
      op->AddSrcTensor(name, tensor.tensor_desc);
    };
    if (past) add_operand("past", present_shape, state_storage);
    if (decay) add_operand("decay", BHWC(1, token_rows, state_heads, decay == 2 ? dk : 1), storage);
    if (beta) add_operand("beta", BHWC(1, token_rows, beta == 2 ? state_heads : 1, 1), storage);
    if (present) {
      size(present_shape);
      const auto tensor = builder.AddTensor(present_shape, DataType::kFloat32);
      destinations.push_back(tensor);
      op->AddDstTensor("present", tensor.tensor_desc);
    }
    if (trajectory) {
      size(states_shape);
      const auto tensor = builder.AddTensor(states_shape, DataType::kFloat32);
      destinations.push_back(tensor);
      op->AddDstTensor("history", tensor.tensor_desc);
    }
    op->args_.AddInt("state_heads", state_heads);
    op->args_.AddInt("k_repeat", state_heads / k_heads);
    op->args_.AddInt("query_group", std::max(q_heads / state_heads, 1));
    op->args_.AddInt("query_repeat", std::max(state_heads / q_heads, 1));
    op->args_.AddInt("key_width", dk);
    op->args_.AddInt("batch_count", b_count);
    op->args_.AddInt("sequence", seq);
    if (window && present) op->args_.AddInt("window", window);
    if (window && past) op->args_.AddInt("past_row_offset", (window - 1) * work_rows);
    op->args_.AddFloat("scale", scale);
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<1>();
  if (row >= args.batch_count * args.state_heads || slice >= args.dst.Slices()) return;
  int batch_index = row / args.state_heads;
  int head = row % args.state_heads;
  int key_head = head / args.k_repeat;
)" + std::string("  float4 state[") + std::to_string(dk) + R"(];
  for (int key_dim = 0; key_dim < args.key_width; ++key_dim) {
)";
    if (past) {
      op->code_ += window
          ? "    state[key_dim] = args.past.Read(key_dim, args.past_row_offset + row, slice);\n"
          : "    state[key_dim] = args.past.Read(key_dim, row, slice);\n";
    } else op->code_ += "    state[key_dim] = ucl::Init<float4>(0.0f);\n";
    op->code_ += "  }\n";
    if (window && present) op->code_ += R"(
  for (int slot = 0; slot < args.window - args.sequence; ++slot) {
    for (int key_dim = 0; key_dim < args.key_width; ++key_dim) {
      args.present.Write(ucl::Init<float4>(0.0f), key_dim, slot * args.batch_count * args.state_heads + row, slice);
    }
  }
)";
    op->code_ += "  for (int time = 0; time < args.sequence; ++time) {\n    int token_row = batch_index * args.sequence + time;\n";
    if (decay == 1) op->code_ += R"(
    float factor = exp(args.decay.Read(head, token_row, 0).x);
    for (int key_dim = 0; key_dim < args.key_width; ++key_dim) {
      state[key_dim] = state[key_dim] * factor;
    }
)";
    if (decay == 2) op->code_ += R"(
    for (int key_dim = 0; key_dim < args.key_width; ++key_dim) {
      float g = args.decay.Read(head, token_row, key_dim / 4)[key_dim % 4];
      state[key_dim] = state[key_dim] * exp(g);
    }
)";
    op->code_ += "    float4 delta = args.v.Read(head, token_row, slice);\n";
    if (beta) {
      op->code_ += R"(
    float4 retrieved = ucl::Init<float4>(0.0f);
    for (int key_dim = 0; key_dim < args.key_width; ++key_dim) {
      float key = args.k.Read(key_head, token_row, key_dim / 4)[key_dim % 4];
      retrieved += state[key_dim] * key;
    }
)";
      op->code_ += beta == 2 ? "    float rate = args.beta.Read(head, token_row, 0).x;\n"
                             : "    float rate = args.beta.Read(0, token_row, 0).x;\n";
      op->code_ += "    delta = (delta - retrieved) * rate;\n";
    }
    op->code_ += R"(
    for (int key_dim = 0; key_dim < args.key_width; ++key_dim) {
      float key = args.k.Read(key_head, token_row, key_dim / 4)[key_dim % 4];
      state[key_dim] += delta * key;
    }
    for (int group = 0; group < args.query_group; ++group) {
      int output_head = head * args.query_group + group;
      int query_head = output_head / args.query_repeat;
      float4 readout = ucl::Init<float4>(0.0f);
      for (int key_dim = 0; key_dim < args.key_width; ++key_dim) {
        float query = args.q.Read(query_head, token_row, key_dim / 4)[key_dim % 4];
        readout += state[key_dim] * query;
      }
      args.dst.Write(readout * args.scale, output_head, token_row, slice);
    }
)";
    if (trajectory) op->code_ += R"(
    for (int key_dim = 0; key_dim < args.key_width; ++key_dim) {
      args.history.Write(state[key_dim], key_dim, token_row * args.state_heads + head, slice);
    }
)";
    if (window && present) op->code_ += R"(
    int slot = time + args.window - args.sequence;
    if (slot >= 0) {
      for (int key_dim = 0; key_dim < args.key_width; ++key_dim) {
        args.present.Write(state[key_dim], key_dim, slot * args.batch_count * args.state_heads + row, slice);
      }
    }
)";
    op->code_ += "  }\n";
    if (present && !window) op->code_ += R"(
  for (int key_dim = 0; key_dim < args.key_width; ++key_dim) {
    args.present.Write(state[key_dim], key_dim, row, slice);
  }
)";
    op->code_ += "}\n";
    builder.AddGpuOperation(sources, destinations, std::move(op), "nxrt_linear_attention");
    for (size_t i = 0; i < destinations.size(); ++i) {
      auto result = destinations[i];
      const int type = i == 0 ? storage : state_storage;
      const int count = size(result.tensor_desc.GetBHWCShape());
      if (type) {
        const auto flat = builder.Reshape(result, BHWC(1, 1, 1, count));
        result = PackFloat16Words(builder, flat, count, type == 2);
      }
      graph->outputs.push_back(result.id);
      graph->output_ports.push_back({result.tensor_desc.GetBHWCShape(),
                                     type ? DataType::kInt32 : DataType::kFloat32});
    }
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift LinearAttention",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

namespace {

struct PackedSsmGraph {
  std::unique_ptr<NxrtDriftGraph> graph =
      std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
  GpuModelBuilder builder{graph->backend->Info(), ModelHints(),
                          CalculationsPrecision::kF32, TensorStorageType::kBuffer};

  static BHWC Flat(int n) { return BHWC(1, 1, 1, n); }

  TensorHandle Bind(const BHWC &shape, DataType dtype) {
    auto value = builder.AddTensor(shape, dtype);
    graph->inputs.push_back(value.id);
    graph->input_ports.push_back({shape, dtype});
    return value;
  }

  std::pair<TensorHandle, TensorHandle> FloatInput(const BHWC &shape, int storage) {
    const int count = shape.DimensionsProduct();
    if (!storage) {
      auto value = Bind(shape, DataType::kFloat32);
      return {value, value};
    }
    auto bits = Bind(Flat((count + 1) / 2), DataType::kInt32);
    auto value = UnpackFloat16Words(builder, bits, count, storage == 2);
    return {bits, shape == Flat(count) ? value : builder.Reshape(value, shape)};
  }

  void Output(TensorHandle value, bool packed) {
    graph->outputs.push_back(value.id);
    graph->output_ports.push_back({value.tensor_desc.GetBHWCShape(),
                                   packed ? DataType::kInt32 : DataType::kFloat32});
  }

  void FloatOutput(TensorHandle value, int storage) {
    if (storage) {
      const int count = value.tensor_desc.GetBHWCShape().DimensionsProduct();
      value = PackFloat16Words(builder, builder.Reshape(value, Flat(count)), count, storage == 2);
    }
    Output(value, storage != 0);
  }

  NxrtDriftGraph *Compile(const char *description) {
    GpuModel model;
    nxrt_drift::Check(description, builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  }
};

int PackedCount(std::initializer_list<int32_t> dims) {
  return Channels(dims.begin(), dims.size());
}

std::string FlatRead(const std::string &name, const std::string &index) {
  return "args." + name + ".Read(0, 0, (" + index + ") / 4)[(" + index + ") % 4]";
}

std::string PackedStateRead(const std::string &name, const std::string &index, bool packed) {
  if (!packed) return FlatRead(name, index);
  return "((ucl::Reinterpret<int, uint>(" + FlatRead(name, "(" + index + ") / 2") +
      ") >> ucl::Convert<uint>(16 * ((" + index + ") % 2))) & 65535u)";
}

} // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile_varlen_conv(const int32_t *d, float, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!d) throw std::invalid_argument("missing VarlenCausalConvWithState geometry");
    const int tokens = d[0], batch = d[1], channels = d[2], taps = d[3];
    const int history = d[4], dilation = d[5], storage = d[6], capacity = d[7];
    const bool has_bias = d[8] != 0, silu = d[9] != 0;
    if (batch <= 0 || batch >= INT32_MAX - 3 || taps <= 0 || dilation <= 0 ||
        history != int64_t(taps - 1) * dilation || int64_t(tokens) + history >= INT32_MAX ||
        storage < 0 || storage > 2 || capacity < 0 || capacity > 8) {
      throw std::invalid_argument("invalid VarlenCausalConvWithState geometry");
    }
    PackedSsmGraph plan;
    auto &builder = plan.builder;
    const int x_count = PackedCount({tokens, channels});
    const int weight_count = PackedCount({channels, taps});
    const auto x = plan.FloatInput(plan.Flat(x_count), storage);
    const auto w = plan.FloatInput(plan.Flat(weight_count), storage).second;
    const auto offsets = plan.Bind(plan.Flat(batch + 1), DataType::kInt32);
    std::optional<TensorHandle> bias, counts;
    std::optional<std::pair<TensorHandle, TensorHandle>> past;
    if (has_bias) bias = plan.FloatInput(plan.Flat(channels), storage).second;
    if (history) past = plan.FloatInput(plan.Flat(PackedCount({batch, channels, history})), storage);
    if (capacity) counts = plan.Bind(plan.Flat(batch), DataType::kInt32);
    const auto y = builder.AddTensor(plan.Flat(x_count), DataType::kFloat32);
    auto conv = FlatOutputProgram(y);
    std::vector<TensorHandle> operands;
    const auto bind = [&](FixedGridOperation &op, const std::string &name, const TensorHandle &input) {
      op.AddSrcTensor(name, input.tensor_desc);
      operands.push_back(input);
    };
    bind(*conv, "x", x.second);
    bind(*conv, "w", w);
    bind(*conv, "offsets", offsets);
    if (bias) bind(*conv, "bias", *bias);
    if (past) bind(*conv, "past", past->second);
    conv->args_.AddInt("batch_count", batch);
    conv->args_.AddInt("channels", channels);
    conv->args_.AddInt("history", history);
    conv->args_.AddInt("taps", taps);
    conv->args_.AddInt("dilation", dilation);
    conv->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int token = index / args.channels;
    int channel = index % args.channels;
    int first = 0;
    int last = args.batch_count;
    while (first < last) {
      int mid = first + (last - first) / 2;
      int next = mid + 1;
      if ()" + FlatRead("offsets", "next") + R"( <= token) {
        first = mid + 1;
      } else {
        last = mid;
      }
    }
    int start = )" + FlatRead("offsets", "first") + R"(;
    float sum = )" + (bias ? FlatRead("bias", "channel") : "0.0f") + R"(;
    for (int tap = 0; tap < args.taps; ++tap) {
      int relative = token - start + tap * args.dilation;
      float value = 0.0f;
      if (relative >= args.history) {
        int x_index = (start + relative - args.history) * args.channels + channel;
        value = )" + FlatRead("x", "x_index") + R"(;
      }
)";
    if (past) conv->code_ += "      else {\n"
        "        int past_index = (first * args.channels + channel) * args.history + relative;\n"
        "        value = " + FlatRead("past", "past_index") + ";\n      }\n";
    conv->code_ += "      int w_index = channel * args.taps + tap;\n"
        "      sum += value * " + FlatRead("w", "w_index") + ";\n    }\n";
    if (silu) conv->code_ += "    sum = sum / (1.0f + exp(-sum));\n";
    conv->code_ += "    result[lane] = sum;\n  }\n  args.dst.Write(result, 0, 0, slice);\n}\n";
    builder.AddGpuOperation(operands, y, std::move(conv), "onnx_varlen_causal_conv");
    plan.FloatOutput(y, storage);

    for (const bool capture : {false, true}) {
      const int extent = capture ? capacity : history;
      if (!extent) continue;
      const int count = PackedCount({batch, channels, extent});
      const bool packed = storage != 0;
      const auto state = builder.AddTensor(plan.Flat(packed ? (count + 1) / 2 : count),
                                           packed ? DataType::kInt32 : DataType::kFloat32);
      auto copy = FlatOutputProgram(state);
      operands.clear();
      bind(*copy, "x", x.first);
      bind(*copy, "offsets", offsets);
      if (capture) bind(*copy, "counts", *counts);
      else bind(*copy, "past", past->first);
      copy->args_.AddInt("channels", channels);
      copy->args_.AddInt("extent", extent);
      copy->args_.AddInt("count", count);
      copy->code_ += packed ? "  int4 result = ucl::Init<int4>(0);\n"
          : "  float4 result = ucl::Init<float4>(0.0f);\n";
      copy->code_ += "  for (int lane = 0; lane < 4; ++lane) {\n    int word = slice * 4 + lane;\n";
      if (packed) copy->code_ += "    uint combined = 0u;\n    for (int part = 0; part < 2; ++part) {\n"
          "      int index = 2 * word + part;\n";
      else copy->code_ += "      int index = word;\n";
      copy->code_ += "      if (index >= args.count) continue;\n"
          "      int batch_index = index / (args.channels * args.extent);\n"
          "      int end_index = batch_index + 1;\n"
          "      int start = " + FlatRead("offsets", "batch_index") + ";\n"
          "      int end = " + FlatRead("offsets", "end_index") + ";\n";
      copy->code_ += packed ? "      uint item = 0u;\n" : "      float item = 0.0f;\n";
      if (capture) {
        copy->code_ += "      int token = index / args.channels % args.extent;\n"
            "      int channel = index % args.channels;\n"
            "      int limit = min(end - start, " + FlatRead("counts", "batch_index") + ");\n"
            "      if (token < limit) {\n"
            "        int x_index = (start + token) * args.channels + channel;\n"
            "        item = " + PackedStateRead("x", "x_index", packed) + ";\n      }\n";
      } else {
        copy->code_ += "      int channel = index / args.extent % args.channels;\n"
            "      int relative = end - start - args.extent + index % args.extent;\n"
            "      if (relative >= 0) {\n"
            "        int x_index = (start + relative) * args.channels + channel;\n"
            "        item = " + PackedStateRead("x", "x_index", packed) + ";\n"
            "      } else {\n"
            "        int past_index = (batch_index * args.channels + channel) * args.extent + args.extent + relative;\n"
            "        item = " + PackedStateRead("past", "past_index", packed) + ";\n      }\n";
      }
      copy->code_ += packed ? "      combined |= item << ucl::Convert<uint>(16 * part);\n    }\n"
          "    result[lane] = ucl::Reinterpret<uint, int>(combined);\n" : "    result[lane] = item;\n";
      copy->code_ += "  }\n  args.dst.Write(result, 0, 0, slice);\n}\n";
      builder.AddGpuOperation(operands, state, std::move(copy), capture ? "onnx_varlen_conv_capture"
                                                                      : "onnx_varlen_conv_state");
      plan.Output(state, packed);
    }
    return plan.Compile("Finalize ML Drift VarlenCausalConvWithState");
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_gated_delta(const int32_t *d, float scale, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!d) throw std::invalid_argument("missing GatedDeltaNet geometry");
    const int tokens = d[0], batch = d[1], heads = d[2], q_heads = d[3];
    const int dv = d[4], dk = d[5], width = d[6], storage = d[7], capacity = d[8], flags = d[9];
    const int capsule_width = d[10], decay_type = ((flags >> 6) & 3) - 1;
    const int beta_type = ((flags >> 8) & 3) - 1;
    const bool retrieve = flags & 1, norm = flags & 2, sigmoid = flags & 4;
    const bool softplus = (flags & 8) && decay_type >= 0;
    const bool state_output = flags & 16, active_input = flags & 32;
    if (tokens <= 0 || batch <= 0 || batch >= INT32_MAX - 3 || heads <= 0 || q_heads <= 0 ||
        heads % q_heads || dv <= 0 || dk <= 0 || dk > 256 || storage < 0 || storage > 2 ||
        capacity < 0 || capacity > 8 || (active_input && !capacity) || !std::isfinite(scale) ||
        width != int64_t(2) * q_heads * dk + int64_t(heads) * dv ||
        capsule_width != int64_t(capacity) * (heads + int64_t(q_heads) * dk + int64_t(heads) * dv)) {
      throw std::invalid_argument("invalid GatedDeltaNet geometry");
    }
    PackedCount({tokens, width});
    PackedCount({tokens, heads, dv});
    PackedCount({tokens, q_heads, dk});
    PackedCount({tokens, heads, 4});
    PackedCount({batch, heads, dv, dk});
    if (capacity) PackedCount({batch, capsule_width});
    PackedSsmGraph plan;
    auto &builder = plan.builder;
    const auto packed = plan.FloatInput(plan.Flat(tokens * width), storage).second;
    const auto offsets = plan.Bind(plan.Flat(batch + 1), DataType::kInt32);
    const auto initial = plan.Bind(BHWC(1, batch * heads, dv, dk), DataType::kFloat32);
    const auto initial_k_major = builder.Transpose(initial, BHWC(0, 1, 3, 2));
    std::optional<TensorHandle> decay, beta, a_log, dt_bias, counts, active;
    const auto gate_shape = plan.Flat(tokens * heads);
    if (decay_type >= 0) decay = plan.FloatInput(gate_shape, decay_type).second;
    if (beta_type >= 0) beta = plan.FloatInput(gate_shape, beta_type).second;
    if (softplus) {
      a_log = plan.FloatInput(plan.Flat(heads), 0).second;
      dt_bias = plan.FloatInput(plan.Flat(heads), 0).second;
    }
    if (capacity) {
      counts = plan.Bind(plan.Flat(batch), DataType::kInt32);
      if (active_input) active = plan.Bind(plan.Flat(1), DataType::kInt32);
    }

    const BHWC qk_shape(1, tokens, q_heads, dk);
    const auto q = builder.AddTensor(qk_shape, DataType::kFloat32);
    const auto k = builder.AddTensor(qk_shape, DataType::kFloat32);
    const int qk_work = tokens * q_heads, qk_grid = std::min(qk_work, 1024);
    auto qk = std::make_unique<FixedGridOperation>(int3(qk_grid, (qk_work - 1) / qk_grid + 1, 1));
    qk->AddSrcTensor("packed_qkv", packed.tensor_desc);
    qk->AddDstTensor("q", q.tensor_desc);
    qk->AddDstTensor("k", k.tensor_desc);
    qk->args_.AddInt("grid", qk_grid);
    qk->args_.AddInt("work", qk_work);
    qk->args_.AddInt("heads", q_heads);
    qk->args_.AddInt("keys", dk);
    qk->args_.AddInt("width", width);
    qk->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.grid) return;
  int at = ucl::GetGlobalId<1>() * args.grid + x;
  if (at >= args.work) return;
  int token = at / args.heads;
  int head = at % args.heads;
  int q_start = token * args.width + head * args.keys;
  int k_start = q_start + args.heads * args.keys;
  float q_scale = 1.0f;
  float k_scale = 1.0f;
)";
    if (norm) qk->code_ += R"(
  float q_square = 0.0f;
  float k_square = 0.0f;
  for (int i = 0; i < args.keys; ++i) {
    float query = )" + FlatRead("packed_qkv", "q_start + i") + R"(;
    float key = )" + FlatRead("packed_qkv", "k_start + i") + R"(;
    q_square += query * query;
    k_square += key * key;
  }
  q_scale = 1.0f / sqrt(q_square + 1.0e-12f);
  k_scale = 1.0f / sqrt(k_square + 1.0e-12f);
)";
    qk->code_ += R"(
  for (int slice = 0; slice < args.q.Slices(); ++slice) {
    float4 queries = ucl::Init<float4>(0.0f);
    float4 keys = ucl::Init<float4>(0.0f);
    for (int lane = 0; lane < 4; ++lane) {
      int i = slice * 4 + lane;
      if (i < args.keys) {
        queries[lane] = q_scale * )" + FlatRead("packed_qkv", "q_start + i") + R"(;
        keys[lane] = k_scale * )" + FlatRead("packed_qkv", "k_start + i") + R"(;
      }
    }
    args.q.Write(queries, head, token, slice);
    args.k.Write(keys, head, token, slice);
  }
}
)";
    builder.AddGpuOperation({packed}, std::vector<TensorHandle>{q, k}, std::move(qk),
                            "onnx_gated_delta_qk");

    // One dense scalar record per token/head avoids repeating the nonlinear
    // gate work in every vector of the recurrence.
    const auto gate_rates = builder.AddTensor(plan.Flat(tokens * heads * 4), DataType::kFloat32);
    auto gates = FlatOutputProgram(gate_rates);
    gates->args_.AddInt("heads", heads);
    std::vector<TensorHandle> gate_sources;
    const auto attach = [](FixedGridOperation &op, std::vector<TensorHandle> &srcs,
                           const char *name, const TensorHandle &tensor) {
      srcs.push_back(tensor);
      op.AddSrcTensor(name, tensor.tensor_desc);
    };
    if (decay) attach(*gates, gate_sources, "decay", *decay);
    if (beta) attach(*gates, gate_sources, "beta", *beta);
    if (a_log) {
      attach(*gates, gate_sources, "a_log", *a_log);
      attach(*gates, gate_sources, "dt_bias", *dt_bias);
    }
    if (gate_sources.empty()) attach(*gates, gate_sources, "packed_qkv", packed);
    gates->code_ += "  float4 result = ucl::Init<float4>(1.0f);\n";
    if (decay) gates->code_ += "  float log_decay = " + FlatRead("decay", "slice") + ";\n";
    if (softplus) gates->code_ += "  int head = slice % args.heads;\n"
        "  log_decay += " + FlatRead("dt_bias", "head") + ";\n"
        "  float tail = exp(-fabs(log_decay));\n"
        "  float activated = tail;\n"
        "  if (tail >= 0.0001f) { activated = log(1.0f + tail); }\n"
        "  log_decay = -exp(" + FlatRead("a_log", "head") + ") * (max(log_decay, 0.0f) + activated);\n";
    if (decay) gates->code_ += "  result.x = exp(log_decay);\n";
    if (beta) {
      gates->code_ += "  float rate = " + FlatRead("beta", "slice") + ";\n";
      gates->code_ += sigmoid ? "  result.y = 1.0f / (1.0f + exp(-rate));\n" : "  result.y = rate;\n";
    }
    gates->code_ += "  args.dst.Write(result, 0, 0, slice);\n}\n";
    builder.AddGpuOperation(gate_sources, gate_rates, std::move(gates), "onnx_gated_delta_gates");

    const BHWC y_shape(1, tokens, heads, dv);
    const auto y = builder.AddTensor(y_shape, DataType::kFloat32);
    const int rows = batch * heads, slices = (dv + 3) / 4;
    const int grid_x = std::min(rows, 1024);
    const auto &gpu = plan.graph->backend->Info();
    // A Metal SIMD group can split the key dimension across registers that
    // remain private to each lane. Short decode keeps the low-overhead kernel.
    const bool subgroup = gpu.IsApiMetal() && gpu.IsWaveSizeEqualTo32() &&
                          gpu.metal_info.IsMslVersionEqualOrHigher(2) && norm &&
                          (!decay || softplus) && (!beta || sigmoid) &&
                          dk >= 32 && tokens / batch >= 32;
    const int key_step = subgroup ? 32 : 1;
    const auto group = subgroup ? std::optional<int3>(int3(128, 1, 1)) : std::nullopt;
    auto delta = std::make_unique<FixedGridOperation>(
        int3(grid_x * key_step, (rows - 1) / grid_x + 1, slices), group);
    std::vector<TensorHandle> delta_sources, delta_outputs{y};
    attach(*delta, delta_sources, "q", q);
    attach(*delta, delta_sources, "k", k);
    attach(*delta, delta_sources, "packed_qkv", packed);
    attach(*delta, delta_sources, "initial", initial_k_major);
    attach(*delta, delta_sources, "offsets", offsets);
    attach(*delta, delta_sources, "rates", gate_rates);
    delta->AddDstTensor("dst", y.tensor_desc);
    std::optional<TensorHandle> final, changes;
    if (state_output) {
      final = builder.AddTensor(initial_k_major.tensor_desc.GetBHWCShape(), DataType::kFloat32);
      delta_outputs.push_back(*final);
      delta->AddDstTensor("final_state", final->tensor_desc);
    }
    if (capacity) {
      changes = builder.AddTensor(y_shape, DataType::kFloat32);
      delta_outputs.push_back(*changes);
      delta->AddDstTensor("changes", changes->tensor_desc);
    }
    delta->args_.AddInt("grid", grid_x);
    delta->args_.AddInt("rows", rows);
    delta->args_.AddInt("heads", heads);
    delta->args_.AddInt("repeat", heads / q_heads);
    delta->args_.AddInt("width", width);
    delta->args_.AddInt("value_start", 2 * q_heads * dk);
    delta->args_.AddInt("values", dv);
    delta->args_.AddFloat("scale", scale);
    delta->code_ = R"(
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int x = linear / KEY_STEP;
  int start_key = linear % KEY_STEP;
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.grid || slice >= args.dst.Slices()) return;
  int row = ucl::GetGlobalId<1>() * args.grid + x;
  if (row >= args.rows) return;
  int batch_index = row / args.heads;
  int head = row % args.heads;
  int key_head = head / args.repeat;
  int end_index = batch_index + 1;
  int start = )" + FlatRead("offsets", "batch_index") + R"(;
  int end = )" + FlatRead("offsets", "end_index") + R"(;
  float4 state[)" + std::to_string((dk + key_step - 1) / key_step) + R"(];
  for (int i = start_key; i < args.k.Channels(); i += KEY_STEP) {
    state[i / KEY_STEP] = args.initial.Read(i, row, slice);
  }
  for (int token = start; token < end; ++token) {
    float4 rates = args.rates.Read(0, 0, token * args.heads + head);
    float4 fetched = ucl::Init<float4>(0.0f);
    for (int i = start_key; i < args.k.Channels(); i += KEY_STEP) {
      state[i / KEY_STEP] *= rates.x;
)" + (retrieve ? std::string("      fetched += state[i / KEY_STEP] * args.k.Read(key_head, token, i / 4)[i % 4];\n")
               : std::string()) + R"(
    }
)";
    const auto reduce = [](const std::string &name) {
      std::string code;
      for (const char lane : {'x', 'y', 'z', 'w'}) {
        const std::string value = name + "." + lane;
        code += "    " + value + " = ucl::SubGroupReduceAdd(" + value + ");\n";
      }
      return code;
    };
    if (subgroup && retrieve) delta->code_ += reduce("fetched");
    delta->code_ += R"(
    float4 change = ucl::Init<float4>(0.0f);
    for (int lane = 0; lane < 4; ++lane) {
      int value = slice * 4 + lane;
      if (value < args.values) {
        int packed_index = token * args.width + args.value_start + head * args.values + value;
        change[lane] = ()" + FlatRead("packed_qkv", "packed_index") + R"( - fetched[lane]) * rates.y;
      }
    }
    float4 readout = ucl::Init<float4>(0.0f);
    for (int i = start_key; i < args.k.Channels(); i += KEY_STEP) {
      state[i / KEY_STEP] += change * args.k.Read(key_head, token, i / 4)[i % 4];
      readout += state[i / KEY_STEP] * args.q.Read(key_head, token, i / 4)[i % 4];
    }
)";
    if (subgroup) {
      delta->code_ += reduce("readout");
      delta->code_ += "    if (start_key == 0) {\n";
    }
    delta->code_ += "    args.dst.Write(readout * args.scale, head, token, slice);\n";
    if (changes) delta->code_ += "    args.changes.Write(change, head, token, slice);\n";
    if (subgroup) delta->code_ += "    }\n";
    delta->code_ += "  }\n";
    if (final) delta->code_ += R"(
  for (int i = start_key; i < args.k.Channels(); i += KEY_STEP) {
    args.final_state.Write(state[i / KEY_STEP], i, row, slice);
  }
)";
    delta->code_ += "}\n";
    // Keep the stride constant in each specialized GPU program without
    // relying on backend-specific local constant declaration syntax.
    constexpr char stride_placeholder[] = "KEY_STEP";
    const auto stride = std::to_string(key_step);
    for (size_t at = delta->code_.find(stride_placeholder); at != std::string::npos;
         at = delta->code_.find(stride_placeholder, at + stride.size())) {
      delta->code_.replace(at, sizeof(stride_placeholder) - 1, stride);
    }
    builder.AddGpuOperation(delta_sources, delta_outputs, std::move(delta), "onnx_gated_delta_scan");
    plan.FloatOutput(y, storage);
    if (final) plan.Output(builder.Transpose(*final, BHWC(0, 1, 3, 2)), false);

    if (capacity) {
      const auto capsule = builder.AddTensor(plan.Flat(batch * capsule_width), DataType::kFloat32);
      auto capture = FlatOutputProgram(capsule);
      std::vector<TensorHandle> capture_sources;
      attach(*capture, capture_sources, "offsets", offsets);
      attach(*capture, capture_sources, "counts", *counts);
      attach(*capture, capture_sources, "rates", gate_rates);
      attach(*capture, capture_sources, "k", k);
      attach(*capture, capture_sources, "changes", *changes);
      if (active) attach(*capture, capture_sources, "enabled", *active);
      capture->args_.AddInt("capacity", capacity);
      capture->args_.AddInt("capsule", capsule_width);
      capture->args_.AddInt("heads", heads);
      capture->args_.AddInt("key_span", q_heads * dk);
      capture->args_.AddInt("value_span", heads * dv);
      capture->args_.AddInt("keys", dk);
      capture->args_.AddInt("values", dv);
      capture->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
)";
      if (active) capture->code_ += R"(
  if (args.enabled.Read(0, 0, 0).x == 0) {
    args.dst.Write(result, 0, 0, slice);
    return;
  }
)";
      capture->code_ += R"(
  for (int lane = 0; lane < 4; ++lane) {
    int at = slice * 4 + lane;
    if (at >= args.dst.Channels()) continue;
    int batch_index = at / args.capsule;
    int column = at % args.capsule;
    int end_index = batch_index + 1;
    int start = )" + FlatRead("offsets", "batch_index") + R"(;
    int end = )" + FlatRead("offsets", "end_index") + R"(;
    int captured = min(end - start, )" + FlatRead("counts", "batch_index") + R"();
    int gate_limit = args.capacity * args.heads;
    int key_limit = gate_limit + args.capacity * args.key_span;
    if (column < gate_limit) {
      int slot = column / args.heads;
      if (slot < captured) {
        int head = column % args.heads;
        result[lane] = args.rates.Read(0, 0, (start + slot) * args.heads + head).x;
      }
    } else if (column < key_limit) {
      int slot = (column - gate_limit) / args.key_span;
      if (slot < captured) {
        int key = (column - gate_limit) % args.key_span;
        int feature = key % args.keys;
        result[lane] = args.k.Read(key / args.keys, start + slot, feature / 4)[feature % 4];
      }
    } else {
      int slot = (column - key_limit) / args.value_span;
      if (slot < captured) {
        int value = (column - key_limit) % args.value_span;
        int feature = value % args.values;
        result[lane] = args.changes.Read(value / args.values, start + slot, feature / 4)[feature % 4];
      }
    }
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
      builder.AddGpuOperation(capture_sources, capsule, std::move(capture), "onnx_gated_delta_capsule");
      plan.Output(capsule, false);
    }
    return plan.Compile("Finalize ML Drift GatedDeltaNet");
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_causal_conv(const int32_t geometry[11], char *error,
                              size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) {
      throw std::invalid_argument("ML Drift CausalConvWithState requires geometry");
    }
    const int batch = geometry[0], channels = geometry[1], length = geometry[2];
    const int taps = geometry[3], history = geometry[4], dilation = geometry[5];
    const bool has_bias = geometry[6] != 0, has_past = geometry[7] != 0;
    const bool has_present = geometry[8] != 0;
    const int storage = geometry[9], activation = geometry[10];
    const bool half = storage != 0, bfloat = storage == 2;
    if (taps < 1 || dilation < 1 || history < 0 || int64_t(taps - 1) * dilation != history ||
        int64_t(length) + history > INT32_MAX || ((has_past || has_present) && history == 0) ||
        storage < 0 || storage > 2 || activation < 0 || activation > 2 ||
        (activation == 2 && !half)) {
      throw std::invalid_argument("ML Drift CausalConvWithState has invalid dilation, state or storage geometry");
    }
    const int32_t x_dims[] = {batch, channels, length};
    const int32_t w_dims[] = {channels, taps};
    const int32_t s_dims[] = {batch, channels, history};
    const int y_count = Channels(x_dims, 3);
    const int w_count = Channels(w_dims, 2);
    const int state_count = has_past || has_present ? Channels(s_dims, 3) : 0;
    const DataType port_type = half ? DataType::kInt32 : DataType::kFloat32;
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto add_input = [&](int count) {
      const BHWC shape(1, 1, 1, half ? (count + 1) / 2 : count);
      const auto source = builder.AddTensor(shape, port_type);
      graph->inputs.push_back(source.id);
      graph->input_ports.push_back({shape, port_type});
      const auto floats = half ? UnpackFloat16Words(builder, source, count, bfloat) : source;
      return std::make_pair(source, floats);
    };
    const auto x = add_input(y_count);
    const auto weights = add_input(w_count).second;
    std::optional<TensorHandle> bias;
    std::optional<std::pair<TensorHandle, TensorHandle>> past;
    if (has_bias) bias = add_input(channels).second;
    if (has_past) past = add_input(state_count);
    const BHWC y_shape(1, 1, 1, y_count);
    const auto depthwise = builder.AddTensor(y_shape, DataType::kFloat32);
    auto op = FlatOutputProgram(depthwise);
    std::vector<TensorHandle> convolution_inputs{x.second, weights};
    op->AddSrcTensor("x", x.second.tensor_desc);
    op->AddSrcTensor("w", weights.tensor_desc);
    if (bias) {
      op->AddSrcTensor("bias", bias->tensor_desc);
      convolution_inputs.push_back(*bias);
    }
    if (past) {
      op->AddSrcTensor("past", past->second.tensor_desc);
      convolution_inputs.push_back(past->second);
    }
    op->args_.AddInt("length", length);
    op->args_.AddInt("channels", channels);
    op->args_.AddInt("history", history);
    op->args_.AddInt("taps", taps);
    op->args_.AddInt("dilation", dilation);
    op->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int row = index / args.length;
    int channel = row % args.channels;
    int time = index % args.length;
    float total = 0.0f;
)";
    if (bias) {
      op->code_ += "    total = args.bias.Read(0, 0, channel / 4)[channel % 4];\n";
    }
    op->code_ += R"(
    for (int tap = 0; tap < args.taps; ++tap) {
      int position = time + tap * args.dilation;
      float value = 0.0f;
      if (position >= args.history) {
        int x_index = row * args.length + (position - args.history);
        value = args.x.Read(0, 0, x_index / 4)[x_index % 4];
      } else {
)";
    if (past) op->code_ += R"(
        int past_index = row * args.history + position;
        value = args.past.Read(0, 0, past_index / 4)[past_index % 4];
)";
    op->code_ += R"(
      }
      int weight_index = channel * args.taps + tap;
      float coefficient = args.w.Read(0, 0, weight_index / 4)[weight_index % 4];
      total += coefficient * value;
    }
)";
    if (activation == 1) op->code_ += "    total = total / (1.0f + exp(-total));\n";
    op->code_ += R"(
    result[lane] = total;
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation(convolution_inputs, depthwise, std::move(op),
                            "onnx_causal_conv_with_state");
    auto y = depthwise;
    if (activation == 2) {
      // Standard ONNX exposes the rounded convolution as the SiLU function input.
      const auto rounded = PackFloat16Words(builder, y, y_count, bfloat);
      const auto widened = UnpackFloat16Words(builder, rounded, y_count, bfloat);
      y = builder.AddTensor(y_shape, DataType::kFloat32);
      auto silu = FlatOutputProgram(y);
      silu->AddSrcTensor("src", widened.tensor_desc);
      silu->code_ += R"(
  float4 value = args.src.Read(0, 0, slice);
  args.dst.Write(value / (1.0f + exp(-value)), 0, 0, slice);
}
)";
      builder.AddGpuOperation({widened}, y, std::move(silu), "onnx_causal_conv_silu");
    }
    if (half) y = PackFloat16Words(builder, y, y_count, bfloat);
    graph->outputs = {y.id};
    graph->output_ports = {{y.tensor_desc.GetBHWCShape(), port_type}};

    if (has_present) {
      const BHWC present_shape(1, 1, 1, half ? (state_count + 1) / 2 : state_count);
      const auto present = builder.AddTensor(present_shape, port_type);
      auto state = FlatOutputProgram(present);
      state->AddSrcTensor("x", x.first.tensor_desc);
      std::vector<TensorHandle> state_inputs{x.first};
      if (past) {
        state->AddSrcTensor("past", past->first.tensor_desc);
        state_inputs.push_back(past->first);
      }
      state->args_.AddInt("length", length);
      state->args_.AddInt("history", history);
      state->args_.AddInt("elements", state_count);
      if (half) state->code_ += R"(
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    uint bits = 0u;
    for (int part = 0; part < 2; ++part) {
      int index = word * 2 + part;
      if (index >= args.elements) continue;
)";
      else state->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.elements) continue;
)";
      state->code_ += R"(
      int row = index / args.history;
      int position = args.length + index % args.history;
      int source_index = row * args.length + max(position - args.history, 0);
)";
      if (half) {
        state->code_ += R"(
      uint value = 0u;
      if (position >= args.history) {
        int source_word = source_index / 2;
        value = ucl::Reinterpret<int, uint>(args.x.Read(0, 0, source_word / 4)[source_word % 4]);
      }
)";
        if (past) state->code_ += R"(
      else {
        source_index = row * args.history + position;
        int source_word = source_index / 2;
        value = ucl::Reinterpret<int, uint>(args.past.Read(0, 0, source_word / 4)[source_word % 4]);
      }
)";
        state->code_ += R"(
      uint half_bits = (value >> ucl::Convert<uint>(16 * (source_index % 2))) & 0xffffu;
      bits |= half_bits << ucl::Convert<uint>(16 * part);
    }
    result[lane] = ucl::Reinterpret<uint, int>(bits);
)";
      } else {
        state->code_ += R"(
    if (position >= args.history) result[lane] = args.x.Read(0, 0, source_index / 4)[source_index % 4];
)";
        if (past) state->code_ += R"(
    else {
      source_index = row * args.history + position;
      result[lane] = args.past.Read(0, 0, source_index / 4)[source_index % 4];
    }
)";
      }
      state->code_ += R"(
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
      builder.AddGpuOperation(state_inputs, present, std::move(state), "onnx_causal_conv_present");
      graph->outputs.push_back(present.id);
      graph->output_ports.push_back({present_shape, port_type});
    }
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift CausalConvWithState",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_deform_convolution(const NxrtDriftDeformConv *descriptor,
                              char *error, size_t error_size) {
  using namespace ml_drift;
  try {
    if (!descriptor) {
      throw std::invalid_argument("ML Drift DeformConv needs a geometry descriptor");
    }
    const auto &g = *descriptor;
    if (g.storage < 0 || g.storage > 2)
      throw std::invalid_argument("ML Drift DeformConv has an unsupported storage type");
    const bool packed16 = g.storage != 0;
    const bool bfloat = g.storage == 2;
    const auto port_dtype = packed16 ? DataType::kInt32 : DataType::kFloat32;
    if (g.batch <= 0 || g.input_channels < 0 || g.output_channels <= 0 ||
        g.groups <= 0 || g.offset_groups <= 0 ||
        g.input_channels % g.groups != 0 ||
        g.output_channels % g.groups != 0 ||
        g.input_channels % g.offset_groups != 0) {
      throw std::invalid_argument("ML Drift DeformConv has invalid batch or channel groups");
    }
    for (int axis = 0; axis < 2; ++axis) {
      if (g.input[axis] < 0 || g.output[axis] <= 0 || g.kernel[axis] <= 0 ||
          g.strides[axis] <= 0 || g.dilations[axis] <= 0 || g.pads[axis] < 0) {
        throw std::invalid_argument("ML Drift DeformConv has invalid spatial extents or stepping");
      }
      const int64_t last_center =
          int64_t(g.output[axis] - 1) * g.strides[axis] +
          int64_t(g.kernel[axis] - 1) * g.dilations[axis] - g.pads[axis];
      if (last_center > INT32_MAX) {
        throw std::invalid_argument("ML Drift DeformConv sampling center exceeds GPU index range");
      }
    }
    const int input_per_group = g.input_channels / g.groups;
    const int output_per_group = g.output_channels / g.groups;
    const int input_per_offset_group = g.input_channels / g.offset_groups;
    const int output_area = Channels(g.output, 2);
    const int kernel_area = Channels(g.kernel, 2);
    const int32_t mask_factors[] = {g.offset_groups, kernel_area};
    const int mask_channels = Channels(mask_factors, 2);
    const int32_t offset_factors[] = {g.batch, mask_channels, 2, output_area};
    const int32_t mask_count_factors[] = {g.batch, mask_channels, output_area};
    const int32_t source_factors[] = {g.batch, g.input_channels, g.input[0], g.input[1]};
    const int32_t weight_factors[] = {g.output_channels, input_per_group, kernel_area};
    const int32_t result_factors[] = {g.batch, g.output_channels, output_area};
    const bool empty_source = g.input_channels == 0 || g.input[0] == 0 || g.input[1] == 0;
    const int source_count = empty_source ? 1 : Channels(source_factors, 4);
    const int weight_count = input_per_group == 0 ? 1 : Channels(weight_factors, 3);

    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    std::vector<TensorHandle> inputs;
    auto add_input = [&](int count) {
      const BHWC shape(1, 1, 1, packed16 ? (count + 1) / 2 : count);
      const auto source = builder.AddTensor(shape, port_dtype);
      graph->inputs.push_back(source.id);
      graph->input_ports.push_back({shape, port_dtype});
      inputs.push_back(packed16 ? UnpackFloat16Words(builder, source, count, bfloat) : source);
    };
    add_input(source_count);
    add_input(weight_count);
    add_input(Channels(offset_factors, 4));
    if (g.has_bias) add_input(g.output_channels);
    if (g.has_mask) add_input(Channels(mask_count_factors, 3));
    const BHWC output_shape(1, 1, 1, Channels(result_factors, 3));
    const auto output = builder.AddTensor(output_shape, DataType::kFloat32);
    auto op = FlatOutputProgram(output);
    op->AddSrcTensor("image", inputs[0].tensor_desc);
    op->AddSrcTensor("weights", inputs[1].tensor_desc);
    op->AddSrcTensor("offsets", inputs[2].tensor_desc);
    int optional = 3;
    if (g.has_bias) op->AddSrcTensor("bias", inputs[optional++].tensor_desc);
    if (g.has_mask) op->AddSrcTensor("mask", inputs[optional].tensor_desc);
    op->args_.AddInt("input_h", g.input[0]);
    op->args_.AddInt("input_w", g.input[1]);
    op->args_.AddInt("input_c", g.input_channels);
    op->args_.AddInt("output_c", g.output_channels);
    op->args_.AddInt("output_w", g.output[1]);
    op->args_.AddInt("output_area", output_area);
    op->args_.AddInt("kernel_h", g.kernel[0]);
    op->args_.AddInt("kernel_w", g.kernel[1]);
    op->args_.AddInt("kernel_area", kernel_area);
    op->args_.AddInt("stride_y", g.strides[0]);
    op->args_.AddInt("stride_x", g.strides[1]);
    op->args_.AddInt("dilation_y", g.dilations[0]);
    op->args_.AddInt("dilation_x", g.dilations[1]);
    op->args_.AddInt("pad_y", g.pads[0]);
    op->args_.AddInt("pad_x", g.pads[1]);
    op->args_.AddInt("group_input_c", input_per_group);
    op->args_.AddInt("group_output_c", output_per_group);
    op->args_.AddInt("offset_input_c", std::max(1, input_per_offset_group));
    op->args_.AddInt("offset_planes_per_batch", mask_channels);
    // One invocation gathers and accumulates directly into the output. This
    // avoids an expanded spatial-by-kernel workspace and intermediate transfers.
    op->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int element = 4 * slice + lane;
    if (element >= args.dst.Channels()) continue;
    int point = element % args.output_area;
    int output_c = (element / args.output_area) % args.output_c;
    int batch = (element / args.output_area) / args.output_c;
    int group_start = (output_c / args.group_output_c) * args.group_input_c;
    int output_y = point / args.output_w;
    int output_x = point % args.output_w;
    int2 extents = ucl::Init<int2>(args.input_h, args.input_w);
    float acc = 0.0f;
    for (int local_c = 0; local_c < args.group_input_c; ++local_c) {
      int channel = group_start + local_c;
      int offset_group = channel / args.offset_input_c;
      for (int ky = 0; ky < args.kernel_h; ++ky) {
        for (int kx = 0; kx < args.kernel_w; ++kx) {
          int kernel_index = ky * args.kernel_w + kx;
          int mask_channel = batch * args.offset_planes_per_batch +
                             offset_group * args.kernel_area + kernel_index;
          int offset_index = (mask_channel * 2) * args.output_area + point;
          int next_offset = offset_index + args.output_area;
          float2 delta = ucl::Init<float2>(
              args.offsets.Read(0, 0, offset_index / 4)[offset_index % 4],
              args.offsets.Read(0, 0, next_offset / 4)[next_offset % 4]);
          float2 integral = floor(delta);
          float2 fraction = delta - integral;
          uint2 center = ucl::Init<uint2>(
              ucl::Convert<uint>(output_y) * ucl::Convert<uint>(args.stride_y) +
                  ucl::Convert<uint>(ky) * ucl::Convert<uint>(args.dilation_y) -
                  ucl::Convert<uint>(args.pad_y),
              ucl::Convert<uint>(output_x) * ucl::Convert<uint>(args.stride_x) +
                  ucl::Convert<uint>(kx) * ucl::Convert<uint>(args.dilation_x) -
                  ucl::Convert<uint>(args.pad_x));
          int2 lower = ucl::Init<int2>(0);
          bool valid = true;
          for (int dimension = 0; dimension < 2; ++dimension) {
            float shift = integral[dimension];
            if (!(shift > -4294967296.0f && shift < 4294967296.0f)) {
              valid = false;
              break;
            }
            // Compose the integer parts without losing spatial precision
            // when a large center and an opposite offset cancel.
            uint biased = center[dimension] ^ 0x80000000u;
            uint magnitude = ucl::Convert<uint>(fabs(shift));
            if (shift < 0.0f) {
              if (magnitude > biased) { valid = false; break; }
              biased -= magnitude;
            } else {
              if (magnitude > 0xffffffffu - biased) { valid = false; break; }
              biased += magnitude;
            }
            lower[dimension] = ucl::Reinterpret<uint, int>(biased ^ 0x80000000u);
            if (lower[dimension] < -1 || lower[dimension] >= extents[dimension]) {
              valid = false;
              break;
            }
          }
          float sampled = 0.0f;
          if (valid) {
            float4 stencil = ucl::Init<float4>(0.0f);
            for (int sy = 0; sy < 2; ++sy) {
              int py = lower.x + sy;
              if (py < 0 || py >= args.input_h || (sy == 1 && fraction.x == 0.0f)) continue;
              for (int sx = 0; sx < 2; ++sx) {
                int px = lower.y + sx;
                if (px < 0 || px >= args.input_w || (sx == 1 && fraction.y == 0.0f)) continue;
                int source = ((batch * args.input_c + channel) * args.input_h + py) *
                             args.input_w + px;
                stencil[2 * sy + sx] = args.image.Read(0, 0, source / 4)[source % 4];
              }
            }
            sampled =
                (stencil.x * (1.0f - fraction.y) + stencil.y * fraction.y) *
                    (1.0f - fraction.x) +
                (stencil.z * (1.0f - fraction.y) + stencil.w * fraction.y) *
                    fraction.x;
          }
)";
    if (g.has_mask) {
      op->code_ += R"(
          int mask_index = mask_channel * args.output_area + point;
          sampled *= args.mask.Read(0, 0, mask_index / 4)[mask_index % 4];
)";
    }
    op->code_ += R"(
          int weight = (output_c * args.group_input_c + local_c) * args.kernel_area +
                       kernel_index;
          acc += sampled * args.weights.Read(0, 0, weight / 4)[weight % 4];
        }
      }
    }
)";
    if (g.has_bias)
      op->code_ += "    acc += args.bias.Read(0, 0, output_c / 4)[output_c % 4];\n";
    op->code_ += "    result[lane] = acc;\n  }\n  args.dst.Write(result, 0, 0, slice);\n}\n";
    builder.AddGpuOperation(inputs, output, std::move(op), "onnx_deform_conv");
    const auto result = packed16 ? PackFloat16Words(builder, output, output_shape.c, bfloat) : output;
    graph->outputs = {result.id};
    graph->output_ports = {{result.tensor_desc.GetBHWCShape(), port_dtype}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift DeformConv",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

namespace {
using namespace ml_drift;

// Separate the storage rounding from stage arithmetic so packed FP16 and
// BF16 both retain their intermediate rounding on drivers without native half.
TensorHandle ElementaryStage(GpuModelBuilder &builder, int count,
                             const std::vector<TensorHandle> &inputs,
                             const std::string &name, const std::string &code,
                             int channels = 0) {
  auto output = builder.AddTensor(BHWC(1, 1, 1, count), DataType::kFloat32);
  auto op = FlatOutputProgram(output);
  op->AddSrcTensor("x", inputs[0].tensor_desc);
  if (inputs.size() > 1) op->AddSrcTensor("y", inputs[1].tensor_desc);
  if (channels != 0) op->args_.AddInt("channels", channels);
  op->code_ += code;
  op->code_ += "\n}\n";
  builder.AddGpuOperation(inputs, output, std::move(op), name);
  return output;
}

TensorHandle FiniteChunks(GpuModelBuilder &builder, TensorHandle input,
                          int count, int storage, int flags) {
  constexpr int chunk = 64;
  auto output = builder.AddTensor(BHWC(1, 1, 1, 1 + (count - 1) / chunk),
                                  DataType::kInt32);
  auto op = FlatOutputProgram(output);
  op->AddSrcTensor("src", input.tensor_desc);
  op->args_.AddInt("count", count);
  op->args_.AddInt("flags", flags);
  op->code_ += R"(
  int4 accepted = ucl::Init<int4>(1);
  for (int lane = 0; lane < 4; ++lane) {
    int cell = slice * 4 + lane;
    if (cell >= args.dst.Channels()) continue;
    int base = cell * 64;
    for (int i = base; i < base + min(64, args.count - base); ++i) {
)";
  switch (storage) {
    case -1:
      op->code_ += R"(
      if (args.src.Read(0, 0, i / 4)[i % 4] == 0) { accepted[lane] = 0; break; }
)";
      break;
    case 0:
      op->code_ += R"(
      uint bits = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, i / 4)[i % 4]);
      bool special = (bits & 0x7f800000u) == 0x7f800000u;
      bool nan = (bits & 0x007fffffu) != 0u;
)";
      break;
    case 1:
    case 2:
      op->code_ += R"(
      int word = i / 2;
      uint pair = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, word / 4)[word % 4]);
      uint bits = (pair >> ucl::Convert<uint>(16 * (i % 2))) & 0xffffu;
)";
      op->code_ += storage == 1
          ? R"(
      bool special = (bits & 0x7c00u) == 0x7c00u;
      bool nan = (bits & 0x03ffu) != 0u;
)"
          : R"(
      bool special = (bits & 0x7f80u) == 0x7f80u;
      bool nan = (bits & 0x007fu) != 0u;
)";
      break;
    case 3:
      op->code_ += R"(
      int word = i * 2;
      int4 words = args.src.Read(0, 0, word / 4);
      uint low = ucl::Reinterpret<int, uint>(words[word % 4]);
      uint high = ucl::Reinterpret<int, uint>(words[word % 4 + 1]);
      bool special = (high & 0x7ff00000u) == 0x7ff00000u;
      bool nan = (high & 0x000fffffu) != 0u || low != 0u;
)";
      break;
  }
  if (storage != -1) op->code_ += R"(
      if (special && (args.flags == 0 || (args.flags == 1 && nan) ||
          (args.flags == 2 && !nan))) { accepted[lane] = 0; break; }
)";
  op->code_ += R"(
    }
  }
  args.dst.Write(accepted, 0, 0, slice);
}
)";
  builder.AddGpuOperation({input}, output, std::move(op), "onnx_finite_chunks");
  return output;
}

TensorHandle MergeFinite(GpuModelBuilder &builder, TensorHandle left, TensorHandle right) {
  auto output = builder.AddTensor(BHWC(1, 1, 1, 1), DataType::kInt32);
  auto op = FlatOutputProgram(output);
  op->AddSrcTensor("left", left.tensor_desc);
  op->AddSrcTensor("right", right.tensor_desc);
  op->code_ += R"(
  args.dst.Write(args.left.Read(0, 0, 0) & args.right.Read(0, 0, 0), 0, 0, 0);
}
)";
  builder.AddGpuOperation({left, right}, output, std::move(op), "onnx_merge_finite");
  return output;
}
} // namespace

extern "C" NxrtDriftGraph *nxrt_drift_compile_elementary_contrib(
    const int32_t config[5], const int32_t *sizes, size_t arity,
    char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!config || !sizes || arity == 0 || config[0] < 0 || config[0] > 3 ||
        config[1] < 0 || config[1] > 3) {
      throw std::invalid_argument("ML Drift elementary contrib requires valid operator geometry");
    }
    const int opcode = config[0], storage = config[1], channels = config[3];
    const float alpha = std::bit_cast<float>(config[2]);
    const int scale_storage = config[4];
    if ((opcode == 0 && arity != 1) ||
        (opcode == 1 && (arity != 3 || channels <= 0 || sizes[1] != channels ||
                        sizes[0] != sizes[2] || sizes[0] % channels != 0)) ||
        (opcode == 2 && (scale_storage < -1 || scale_storage > 2 ||
                         arity != size_t(scale_storage == -1 ? 1 : 2) ||
                         (arity == 2 && sizes[1] != 1))) ||
        (opcode == 3 && (config[2] < 0 || config[2] > 2)) ||
        (opcode != 3 && storage == 3)) {
      throw std::invalid_argument("ML Drift elementary contrib ports do not match the operator");
    }
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto bind = [&](int count, int kind, bool word_bits) {
      const int width = kind == 1 || kind == 2 ? (count + 1) / 2 : kind == 3 ? count * 2 : count;
      const auto type = kind == 0 && !word_bits ? DataType::kFloat32 : DataType::kInt32;
      const BHWC shape(1, 1, 1, width);
      auto input = builder.AddTensor(shape, type);
      graph->inputs.push_back(input.id);
      graph->input_ports.push_back({shape, type});
      return kind == 0 || word_bits ? input : UnpackFloat16Words(builder, input, count, kind == 2);
    };
    for (size_t i = 0; i < arity; ++i) {
      if (sizes[i] <= 0 || sizes[i] > (std::numeric_limits<int>::max() - 3) / (storage == 3 ? 2 : 1)) {
        throw std::invalid_argument("ML Drift elementary input exceeds GPU indexing limits");
      }
    }
    TensorHandle result;
    if (opcode == 3) {
      std::vector<TensorHandle> scalars;
      for (size_t i = 0; i < arity; ++i) {
        auto source = bind(sizes[i], storage, true);
        auto scalar = FiniteChunks(builder, source, sizes[i], storage, config[2]);
        while (scalar.tensor_desc.GetBHWCShape().c > 1) {
          scalar = FiniteChunks(builder, scalar, scalar.tensor_desc.GetBHWCShape().c, -1, 0);
        }
        scalars.push_back(scalar);
      }
      while (scalars.size() > 1) {
        std::vector<TensorHandle> merged;
        for (size_t i = 0; i < scalars.size(); i += 2) {
          merged.push_back(i + 1 < scalars.size()
              ? MergeFinite(builder, scalars[i], scalars[i + 1]) : scalars[i]);
        }
        scalars = std::move(merged);
      }
      result = scalars.front();
    } else {
      const int count = sizes[0];
      auto x = bind(count, storage, false);
      const auto round = [&](TensorHandle value, int elements) {
        if (storage == 0) return value;
        return UnpackFloat16Words(
            builder, PackFloat16Words(builder, value, elements, storage == 2),
            elements, storage == 2);
      };
      if (opcode == 1) {
        const auto bias = bind(channels, storage, false);
        const auto skip = bind(count, storage, false);
        auto biased = ElementaryStage(builder, count, {x, bias}, "onnx_bias_add_bias", R"(
  float4 result = args.x.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i < args.dst.Channels()) {
      int index = i % args.channels;
      result[lane] += args.y.Read(0, 0, index / 4)[index % 4];
    }
  }
  args.dst.Write(result, 0, 0, slice);
 )", channels);
        result = ElementaryStage(builder, count, {round(biased, count), skip}, "onnx_bias_add_skip", R"(
  args.dst.Write(args.x.Read(0, 0, slice) + args.y.Read(0, 0, slice), 0, 0, slice);
)");
      } else {
        const BHWC scalar_shape(1, 1, 1, 1);
        TensorHandle factor;
        if (scale_storage != -1) {
          factor = bind(1, scale_storage, false);
        } else {
          factor = builder.AddConstantTensor(nxrt_drift::InputTensor(scalar_shape, &alpha), DataType::kFloat32);
          if (opcode == 0) factor = round(factor, 1);
        }
        auto z = ElementaryStage(builder, count, {x, factor}, "onnx_elementary_scale", R"(
  args.dst.Write(args.x.Read(0, 0, slice) * args.y.Read(0, 0, 0).x, 0, 0, slice);
)");
        z = round(z, count);
        auto gate = ElementaryStage(builder, count, {z}, "onnx_elementary_sigmoid", R"(
  float4 value = args.x.Read(0, 0, slice);
  float4 e = exp(-fabs(value));
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    float numerator = 1.0f;
    if (value[lane] < 0.0f) numerator = e[lane];
    result[lane] = numerator / (1.0f + e[lane]);
  }
  args.dst.Write(result, 0, 0, slice);
)");
        result = ElementaryStage(builder, count, {opcode == 0 ? x : z, round(gate, count)},
            "onnx_elementary_gate", R"(
  args.dst.Write(args.x.Read(0, 0, slice) * args.y.Read(0, 0, slice), 0, 0, slice);
)");
      }
      if (storage != 0) result = PackFloat16Words(builder, result, count, storage == 2);
    }
    graph->outputs = {result.id};
    graph->output_ports = {{result.tensor_desc.GetBHWCShape(),
        opcode == 3 || storage != 0 ? DataType::kInt32 : DataType::kFloat32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift elementary contrib",
                     builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_nms(int32_t count, int32_t rows, char *error,
                       size_t error_size) {
  try {
    using namespace ml_drift;
    const int32_t coordinate_factors[] = {count, 4};
    Channels(coordinate_factors, 2);
    if (rows <= 0 || rows > count) {
      throw std::invalid_argument("ML Drift NonMaxSuppression has invalid tile geometry");
    }
    const int words = (count + 31) / 32;
    const int32_t output_factors[] = {rows, words};
    const BHWC coords_shape(1, 1, count, 4);
    const BHWC control_shape(1, 1, 1, 2);
    const BHWC output_shape(1, 1, 1, Channels(output_factors, 2));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto boxes = builder.AddTensor(coords_shape, DataType::kFloat32);
    const auto controls = builder.AddTensor(control_shape, DataType::kInt32);
    const auto output = builder.AddTensor(output_shape, DataType::kInt32);
    const int slices = (output_shape.c + 3) / 4;
    const int grid_x = std::min(slices, 1024);
    const int grid_rows = (slices + grid_x - 1) / grid_x;
    const int grid_y = std::min(grid_rows, 1024);
    auto op = std::make_unique<FixedGridOperation>(
        int3(grid_x, grid_y, (grid_rows + grid_y - 1) / grid_y));
    op->AddSrcTensor("boxes", boxes.tensor_desc);
    op->AddSrcTensor("controls", controls.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->args_.AddInt("words", words);
    op->args_.AddInt("grid_x", grid_x);
    op->args_.AddInt("grid_y", grid_y);
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= args.grid_x || gy >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + gy) * args.grid_x + gx;
  if (slice >= args.dst.Slices()) return;
  int4 control = args.controls.Read(0, 0, 0);
  float threshold = ucl::Reinterpret<int, float>(control.y);
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int left = control.x + index / args.words;
    int first = (index % args.words) * 32;
    if (left >= args.boxes.Width() || first + 31 <= left) continue;
    float4 a = args.boxes.Read(left, 0, 0);
    float area_a = max(0.0f, a.z - a.x) * max(0.0f, a.w - a.y);
    uint mask = 0u;
    for (int bit = 0; bit < 32; ++bit) {
      int right = first + bit;
      if (right <= left || right >= args.boxes.Width()) continue;
      float4 b = args.boxes.Read(right, 0, 0);
      float height = max(0.0f, min(a.z, b.z) - max(a.x, b.x));
      float width = max(0.0f, min(a.w, b.w) - max(a.y, b.y));
      float area_b = max(0.0f, b.z - b.x) * max(0.0f, b.w - b.y);
      float intersection = height * width;
      float union_area = area_a + area_b - intersection;
      float overlap = 0.0f;
      if (union_area > 0.0f) overlap = intersection / union_area;
      if (!(overlap <= threshold)) mask |= 1u << ucl::Convert<uint>(bit);
    }
    result[lane] = ucl::Reinterpret<uint, int>(mask);
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({boxes, controls}, output, std::move(op), "onnx_nms_overlap");
    graph->inputs = {boxes.id, controls.id};
    graph->input_ports = {{coords_shape}, {control_shape, DataType::kInt32}};
    graph->outputs = {output.id};
    graph->output_ports = {{output_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift NonMaxSuppression",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_nonzero(int32_t rank, int32_t count, char *error,
                           size_t error_size) {
  try {
    using namespace ml_drift;
    const int32_t table_factors[] = {rank, 2};
    const int32_t result_factors[] = {rank, count, 2};
    const BHWC position_shape(1, 1, 1, Channels(&count, 1));
    const BHWC geometry_shape(1, 1, 1, Channels(table_factors, 2));
    const BHWC output_shape(1, 1, 1, Channels(result_factors, 3));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto positions = builder.AddTensor(position_shape, DataType::kInt32);
    const auto geometry = builder.AddTensor(geometry_shape, DataType::kInt32);
    const auto output = builder.AddTensor(output_shape, DataType::kInt32);
    const int slices = (output_shape.c + 3) / 4;
    const int grid_x = std::min(slices, 1024);
    const int rows = (slices + grid_x - 1) / grid_x;
    const int grid_y = std::min(rows, 1024);
    auto op = std::make_unique<FixedGridOperation>(
        int3(grid_x, grid_y, (rows + grid_y - 1) / grid_y));
    op->AddSrcTensor("positions", positions.tensor_desc);
    op->AddSrcTensor("geometry", geometry.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->args_.AddInt("count", count);
    op->args_.AddInt("grid_x", grid_x);
    op->args_.AddInt("grid_y", grid_y);
    // Each result coordinate fits in the low word of its INT64 slot. Its
    // high word is zero, including on backends without native 64-bit integers.
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= args.grid_x || gy >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + gy) * args.grid_x + gx;
  if (slice >= args.dst.Slices()) return;
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; lane += 2) {
    int word = slice * 4 + lane;
    if (word >= args.dst.Channels()) continue;
    int index = word / 2;
    int column = index % args.count;
    int axis = index / args.count;
    int linear = args.positions.Read(0, 0, column / 4)[column % 4];
    int4 dimensions = args.geometry.Read(0, 0, axis / 2);
    int pair = (axis % 2) * 2;
    result[lane] = (linear / dimensions[pair]) % dimensions[pair + 1];
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({positions, geometry}, output, std::move(op), "onnx_nonzero");
    graph->inputs = {positions.id, geometry.id};
    graph->input_ports = {{position_shape, DataType::kInt32},
                          {geometry_shape, DataType::kInt32}};
    graph->outputs = {output.id};
    graph->output_ports = {{output_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift NonZero",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_word_gather(const int32_t shape[3], int32_t selected_rows,
                               int32_t bytes_per_element, char *error,
                               size_t error_size) {
  try {
    using namespace ml_drift;
    if (!shape || shape[1] < 0 ||
        (bytes_per_element != 1 && bytes_per_element != 2 &&
         bytes_per_element != 4 && bytes_per_element != 8)) {
      throw std::invalid_argument("ML Drift word gather has invalid geometry");
    }
    const int32_t out_extents[] = {shape[0], selected_rows, shape[2]};
    const int elements = Channels(out_extents, 3);
    const int input_elements = shape[1] == 0 ? 0 : Channels(shape, 3);
    const auto words = [&](int elements) {
      const int64_t count = (int64_t{elements} * bytes_per_element + 3) / 4;
      if (count > INT32_MAX - 3) {
        throw std::invalid_argument("ML Drift word gather exceeds GPU word index limits");
      }
      return static_cast<int>(count);
    };
    const int output_words = words(elements);
    const BHWC input_shape(1, 1, 1, std::max(1, words(input_elements)));
    const BHWC output_shape(1, 1, 1, output_words);
    const BHWC lookup_shape(1, 1, 1, selected_rows);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto input = builder.AddTensor(input_shape, DataType::kInt32);
    const auto lookup = builder.AddTensor(lookup_shape, DataType::kInt32);
    const auto output = builder.AddTensor(output_shape, DataType::kInt32);
    const int slices = (output_words + 3) / 4;
    const int grid_x = std::min(slices, 1024);
    const int rows = (slices + grid_x - 1) / grid_x;
    const int grid_y = std::min(rows, 1024);
    auto op = std::make_unique<FixedGridOperation>(
        int3(grid_x, grid_y, (rows + grid_y - 1) / grid_y));
    op->AddSrcTensor("input", input.tensor_desc);
    op->AddSrcTensor("lookup", lookup.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->args_.AddInt("bytes_per_element", bytes_per_element);
    op->args_.AddInt("elements", elements);
    op->args_.AddInt("rows", shape[1]);
    op->args_.AddInt("inner", shape[2]);
    op->args_.AddInt("grid_x", grid_x);
    op->args_.AddInt("grid_y", grid_y);
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= args.grid_x || gy >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + gy) * args.grid_x + gx;
  if (slice >= args.dst.Slices()) return;
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.dst.Channels()) continue;
    int width = args.bytes_per_element;
    if (width < 4) {
      uint packed_bits = 0u;
      int per_word = 4 / width;
      uint bits_per_element = ucl::Convert<uint>(8 * width);
      uint mask = (1u << bits_per_element) - 1u;
      for (int part = 0; part < per_word; ++part) {
        int element = word * per_word + part;
        if (element >= args.elements) continue;
        int flat_row = element / args.inner;
        int row = flat_row % args.lookup.Channels();
        int selected = args.lookup.Read(0, 0, row / 4)[row % 4];
        if (selected < 0) continue;
        int batch = flat_row / args.lookup.Channels();
        int source = (batch * args.rows + selected) * args.inner + element % args.inner;
        int source_word = source / per_word;
        int bits = args.input.Read(0, 0, source_word / 4)[source_word % 4];
        uint shift = ucl::Convert<uint>(source % per_word) * bits_per_element;
        uint value = (ucl::Reinterpret<int, uint>(bits) >> shift) & mask;
        packed_bits |= value << (ucl::Convert<uint>(part) * bits_per_element);
      }
      result[lane] = ucl::Reinterpret<uint, int>(packed_bits);
    } else {
      int words_per_element = width / 4;
      int element = word / words_per_element;
      int flat_row = element / args.inner;
      int row = flat_row % args.lookup.Channels();
      int selected = args.lookup.Read(0, 0, row / 4)[row % 4];
      if (selected < 0) continue;
      int batch = flat_row / args.lookup.Channels();
      int source = (batch * args.rows + selected) * args.inner + element % args.inner;
      int source_word = source * words_per_element + word % words_per_element;
      result[lane] = args.input.Read(0, 0, source_word / 4)[source_word % 4];
    }
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({input, lookup}, output, std::move(op), "onnx_word_gather");
    graph->inputs = {input.id, lookup.id};
    graph->input_ports = {{input_shape, DataType::kInt32}, {lookup_shape, DataType::kInt32}};
    graph->outputs = {output.id};
    graph->output_ports = {{output_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift word gather",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_roi_pool(const int32_t shape[5], int32_t output_height,
                             int32_t output_width, int32_t pool_kind,
                             int32_t output_elements, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (shape[0] <= 0 || shape[1] <= 0 || shape[2] < 0 || shape[3] < 0 ||
        shape[4] < 1 || shape[4] > (INT32_MAX - 3) / 8 ||
        (pool_kind < 0 || pool_kind > 2)) {
      throw std::invalid_argument("ML Drift ROI pooling has invalid feature or ROI geometry");
    }
    const bool empty_plane = shape[2] == 0 || shape[3] == 0;
    const int32_t output_factors[] = {shape[4], shape[1], output_height, output_width};
    const int32_t actual_output = Channels(output_factors, 4);
    if (actual_output != output_elements) {
      throw std::invalid_argument("ML Drift ROI pooling output does not match the pooled geometry");
    }
    const BHWC input_shape(1, 1, 1, empty_plane ? 1 : Channels(shape, 4));
    const BHWC output_shape(1, 1, 1, actual_output);
    const bool integer_bins = pool_kind == 2;
    const int64_t bins_per_roi = int64_t{output_width} + output_height;
    if (integer_bins && bins_per_roi > INT32_MAX) {
      throw std::invalid_argument("ML Drift MaxRoiPool has too many bins per ROI");
    }
    const int32_t table_factors[] = {shape[4],
        integer_bins ? static_cast<int32_t>(bins_per_roi) : 2, 4};
    const BHWC metadata_shape(1, 1, 1, Channels(table_factors, 3));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto data = builder.AddTensor(input_shape, DataType::kFloat32);
    const auto boxes = builder.AddTensor(metadata_shape, DataType::kInt32);
    const auto output = builder.AddTensor(output_shape, DataType::kFloat32);
    const int slices = (actual_output + 3) / 4;
    const int grid_x = std::min(slices, 1024);
    const int rows = (slices + grid_x - 1) / grid_x;
    const int grid_y = std::min(rows, 1024);
    auto op = std::make_unique<FixedGridOperation>(
        int3(grid_x, grid_y, (rows + grid_y - 1) / grid_y));
    op->AddSrcTensor("data", data.tensor_desc);
    op->AddSrcTensor("boxes", boxes.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->args_.AddInt("channels", shape[1]);
    op->args_.AddInt("height", shape[2]);
    op->args_.AddInt("width", shape[3]);
    op->args_.AddInt("out_h", output_height);
    op->args_.AddInt("out_w", output_width);
    if (integer_bins) {
      // WGSL rejects infinite constant expressions; reconstruct the value at runtime.
      op->args_.AddInt("negative_infinity_bits", std::bit_cast<int32_t>(
          -std::numeric_limits<float>::infinity()));
    } else {
      op->args_.AddInt("max_pool", pool_kind);
    }
    op->args_.AddInt("grid_x", grid_x);
    op->args_.AddInt("grid_y", grid_y);
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= args.grid_x || gy >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + gy) * args.grid_x + gx;
  if (slice >= args.dst.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels() || args.height == 0 || args.width == 0) continue;
    int px = index % args.out_w;
    index /= args.out_w;
    int py = index % args.out_h;
    index /= args.out_h;
    int channel = index % args.channels;
    int roi = index / args.channels;
)";
    if (integer_bins) {
      op->code_ += R"(
    int bin_base = roi * (args.out_h + args.out_w);
    int4 rows = args.boxes.Read(0, 0, bin_base + py);
    int4 cols = args.boxes.Read(0, 0, bin_base + args.out_h + px);
    if (rows.x >= rows.y || cols.x >= cols.y) continue;
    int base = ((rows.z * args.channels + channel) * args.height) * args.width;
    float best = ucl::Reinterpret<int, float>(args.negative_infinity_bits);
    for (int iy = rows.x; iy < rows.y; ++iy) {
      for (int ix = cols.x; ix < cols.y; ++ix) {
        int offset = base + iy * args.width + ix;
        float value = args.data.Read(0, 0, offset / 4)[offset % 4];
        if (value > best) best = value;
      }
    }
    result[lane] = best;
)";
    } else {
      op->code_ += R"(
    int4 bounds = args.boxes.Read(0, 0, 2 * roi);
    int4 sampling = args.boxes.Read(0, 0, 2 * roi + 1);
    int nx = sampling.y;
    int ny = sampling.z;
    if (nx == 0 || ny == 0) continue;
    float bin_x = ucl::Reinterpret<int, float>(bounds.z);
    float bin_y = ucl::Reinterpret<int, float>(bounds.w);
    float origin_x = ucl::Reinterpret<int, float>(bounds.x) + ucl::Convert<float>(px) * bin_x;
    float origin_y = ucl::Reinterpret<int, float>(bounds.y) + ucl::Convert<float>(py) * bin_y;
    int base = ((sampling.x * args.channels + channel) * args.height) * args.width;
    float sum = 0.0f;
    for (int iy = 0; iy < ny; ++iy) {
      float sy = origin_y + ((ucl::Convert<float>(iy) + 0.5f) / ucl::Convert<float>(ny)) * bin_y;
      for (int ix = 0; ix < nx; ++ix) {
        float sx = origin_x + ((ucl::Convert<float>(ix) + 0.5f) / ucl::Convert<float>(nx)) * bin_x;
        float sampled_value = 0.0f;
        if (sy >= -1.0f && sy <= ucl::Convert<float>(args.height) &&
            sx >= -1.0f && sx <= ucl::Convert<float>(args.width)) {
          float y = clamp(sy, 0.0f, ucl::Convert<float>(args.height - 1));
          float x = clamp(sx, 0.0f, ucl::Convert<float>(args.width - 1));
          int yl = args.height - 1;
          int xl = args.width - 1;
          if (y < 2147483648.0f) yl = min(yl, ucl::Convert<int>(y));
          if (x < 2147483648.0f) xl = min(xl, ucl::Convert<int>(x));
          int yh = min(yl + 1, args.height - 1);
          int xh = min(xl + 1, args.width - 1);
          float ly = y - ucl::Convert<float>(yl);
          float lx = x - ucl::Convert<float>(xl);
          float hy = 1.0f - ly;
          float hx = 1.0f - lx;
          int a = base + yl * args.width + xl;
          int b = base + yl * args.width + xh;
          int c = base + yh * args.width + xl;
          int d = base + yh * args.width + xh;
          float va = hy * hx * args.data.Read(0, 0, a / 4)[a % 4];
          float vb = hy * lx * args.data.Read(0, 0, b / 4)[b % 4];
          float vc = ly * hx * args.data.Read(0, 0, c / 4)[c % 4];
          float vd = ly * lx * args.data.Read(0, 0, d / 4)[d % 4];
          sampled_value = va + vb + vc + vd;
          if (args.max_pool != 0) {
            sampled_value = va;
            if (vb > sampled_value) sampled_value = vb;
            if (vc > sampled_value) sampled_value = vc;
            if (vd > sampled_value) sampled_value = vd;
          }
        } else {
          sampled_value = 0.0f * args.data.Read(0, 0, base / 4)[base % 4];
        }
        if (args.max_pool == 0) {
          sum += sampled_value;
        } else if ((iy == 0 && ix == 0) || sampled_value > sum) {
          sum = sampled_value;
        }
      }
    }
    if (args.max_pool == 0) {
      sum /= ucl::Convert<float>(nx) * ucl::Convert<float>(ny);
    }
    result[lane] = sum;
)";
    }
    op->code_ += R"(
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({data, boxes}, output, std::move(op),
                            integer_bins ? "onnx_max_roi_pool" : "onnx_roi_align");
    graph->inputs = {data.id, boxes.id};
    graph->input_ports = {{input_shape}, {metadata_shape, DataType::kInt32}};
    graph->outputs = {output.id};
    graph->output_ports = {{output_shape}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift ROI pooling",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_resize(int32_t inputs, int32_t outputs, int32_t words,
                         int32_t rank, int32_t flags, float extrapolation,
                         char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    const uint32_t bits = static_cast<uint32_t>(flags);
    const int nearest = bits & 1u;
    const int storage = (bits >> 1u) & 3u;
    if (rank < 1 || rank > 4 || words < rank * 4 || words % 4 != 0 ||
        inputs <= 0 || outputs <= 0 || storage > 2 ||
        (bits & 0xfff8u) != 0u ||
        ((storage == 0 || nearest == 0) && (bits >> 16u) != 0u)) {
      throw std::invalid_argument("ML Drift Resize sampling table geometry is invalid");
    }
    const int input_words = storage ? (inputs - 1) / 2 + 1 : inputs;
    const int output_words = storage ? (outputs - 1) / 2 + 1 : outputs;
    const BHWC input_shape(1, 1, 1, Channels(&input_words, 1));
    const BHWC output_shape(1, 1, 1, Channels(&output_words, 1));
    const BHWC table_shape(1, 1, 1, Channels(&words, 1));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto storage_dtype = storage ? DataType::kInt32 : DataType::kFloat32;
    const auto input = builder.AddTensor(input_shape, storage_dtype);
    const auto table = builder.AddTensor(table_shape, DataType::kInt32);
    TensorHandle output;
    if (nearest && storage) {
      output = builder.AddTensor(output_shape, storage_dtype);
      auto op = FlatOutputProgram(output);
      op->AddSrcTensor("data", input.tensor_desc);
      op->AddSrcTensor("table", table.tensor_desc);
      op->args_.AddInt("rank", rank);
      op->args_.AddInt("elements", outputs);
      op->args_.AddInt("extrapolation_bits", bits >> 16u);
      op->code_ += R"(
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    uint result_word = 0u;
    for (int part = 0; part < 2; ++part) {
      int remaining = (slice * 4 + lane) * 2 + part;
      if (remaining >= args.elements) continue;
      int source = 0;
      bool outside = false;
      for (int axis = args.rank - 1; axis >= 0; --axis) {
        int4 header = args.table.Read(0, 0, axis);
        int coordinate = remaining % header.x;
        remaining /= header.x;
        if (header.w != 0) {
          source += coordinate * header.y;
        } else {
          int4 record = args.table.Read(0, 0, header.z + coordinate * 3);
          if (record.x == 0) {
            outside = true;
            break;
          }
          source += record.y * header.y;
        }
      }
      uint value_bits = ucl::Convert<uint>(args.extrapolation_bits);
      if (!outside) {
        int word = source / 2;
        uint source_word = ucl::Reinterpret<int, uint>(args.data.Read(0, 0, word / 4)[word % 4]);
        value_bits = (source_word >> ucl::Convert<uint>(16 * (source % 2))) & 65535u;
      }
      result_word |= value_bits << ucl::Convert<uint>(16 * part);
    }
    result[lane] = ucl::Reinterpret<uint, int>(result_word);
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
      builder.AddGpuOperation({input, table}, output, std::move(op), "onnx_resize_nearest_words");
    } else {
      const auto data = storage ? UnpackFloat16Words(builder, input, inputs, storage == 2) : input;
      const auto sampled = builder.AddTensor(BHWC(1, 1, 1, outputs), DataType::kFloat32);
      auto op = FlatOutputProgram(sampled);
      op->AddSrcTensor("data", data.tensor_desc);
      op->AddSrcTensor("table", table.tensor_desc);
      op->args_.AddInt("rank", rank);
      op->args_.AddInt("nearest", nearest);
      op->args_.AddFloat("extrapolation", extrapolation);
      op->code_ += R"(
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int remaining = index;
    int fixed_offset = 0;
    int combinations = 1;
    int4 locations = ucl::Init<int4>(-1);
    int4 counts = ucl::Init<int4>(1);
    int4 strides = ucl::Init<int4>(0);
    for (int axis = args.rank - 1; axis >= 0; --axis) {
      int4 header = args.table.Read(0, 0, axis);
      int coordinate = remaining % header.x;
      remaining /= header.x;
      if (header.w != 0) {
        fixed_offset += coordinate * header.y;
      } else {
        int at = header.z + coordinate * 3;
        int4 record = args.table.Read(0, 0, at);
        if (record.x == 0) {
          combinations = 0;
          break;
        }
        if (args.nearest != 0) {
          fixed_offset += record.y * header.y;
        } else {
          locations[axis] = at;
          counts[axis] = record.x;
          strides[axis] = header.y;
          combinations *= record.x;
        }
      }
    }
    if (combinations == 0) {
      result[lane] = args.extrapolation;
    } else if (args.nearest != 0) {
      result[lane] = args.data.Read(0, 0, fixed_offset / 4)[fixed_offset % 4];
    } else {
      float value = 0.0f;
      for (int sample_id = 0; sample_id < combinations; ++sample_id) {
        int sample_remaining = sample_id;
        int source = fixed_offset;
        float weight = 1.0f;
        for (int axis = args.rank - 1; axis >= 0; --axis) {
          int at = locations[axis];
          if (at < 0) continue;
          int tap = sample_remaining % counts[axis];
          sample_remaining /= counts[axis];
          int offset = 0;
          if (tap < 3) {
            offset = args.table.Read(0, 0, at)[tap + 1];
          } else {
            offset = args.table.Read(0, 0, at + 1).x;
          }
          source += offset * strides[axis];
          int bits = args.table.Read(0, 0, at + 2)[tap];
          weight *= ucl::Reinterpret<int, float>(bits);
        }
        value += weight * args.data.Read(0, 0, source / 4)[source % 4];
      }
      result[lane] = value;
    }
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
      builder.AddGpuOperation({data, table}, sampled, std::move(op), "onnx_resize");
      output = storage ? PackFloat16Words(builder, sampled, outputs, storage == 2) : sampled;
    }
    graph->inputs = {input.id, table.id};
    graph->input_ports = {{input_shape, storage_dtype}, {table_shape, DataType::kInt32}};
    graph->outputs = {output.id};
    graph->output_ports = {{output_shape, storage_dtype}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Resize",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_grid_sample(const int32_t shape[5], int32_t points,
                              int32_t rank, int32_t mode, int32_t padding,
                              int32_t align_corners, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if ((rank != 2 && rank != 3) || mode < 0 || mode > 2 ||
        (mode == 2 && rank != 2) || padding < 0 || padding > 2 ||
        (align_corners != 0 && align_corners != 1) || (rank == 2 && shape[2] != 1)) {
      throw std::invalid_argument("ML Drift GridSample has unsupported rank or sampling attributes");
    }
    const int32_t grid_factors[] = {shape[0], points, rank};
    const int32_t result_factors[] = {shape[0], shape[1], points};
    const BHWC input_shape(1, 1, 1, Channels(shape, 5));
    const BHWC grid_shape(1, 1, 1, Channels(grid_factors, 3));
    const BHWC result_shape(1, 1, 1, Channels(result_factors, 3));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto data = builder.AddTensor(input_shape, DataType::kFloat32);
    const auto coordinates = builder.AddTensor(grid_shape, DataType::kFloat32);
    const auto output = builder.AddTensor(result_shape, DataType::kFloat32);
    const int slices = (result_shape.c + 3) / 4;
    const int grid_x = std::min(slices, 1024);
    const int rows = (slices + grid_x - 1) / grid_x;
    const int grid_y = std::min(rows, 1024);
    auto op = std::make_unique<FixedGridOperation>(
        int3(grid_x, grid_y, (rows + grid_y - 1) / grid_y));
    op->AddSrcTensor("data", data.tensor_desc);
    op->AddSrcTensor("coordinates", coordinates.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->args_.AddInt("channels", shape[1]);
    op->args_.AddInt("depth", shape[2]);
    op->args_.AddInt("height", shape[3]);
    op->args_.AddInt("width", shape[4]);
    op->args_.AddInt("points", points);
    op->args_.AddInt("rank", rank);
    op->args_.AddInt("mode", mode);
    op->args_.AddInt("padding", padding);
    op->args_.AddInt("align", align_corners);
    op->args_.AddInt("grid_x", grid_x);
    op->args_.AddInt("grid_y", grid_y);
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= args.grid_x || gy >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + gy) * args.grid_x + gx;
  if (slice >= args.dst.Slices()) return;
  int4 extent = ucl::Init<int4>(1);
  extent.x = args.width;
  extent.y = args.height;
  extent.z = args.depth;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int location = index % args.points;
    int batch_channel = index / args.points;
    int batch = batch_channel / args.channels;
    int grid_index = (batch * args.points + location) * args.rank;
    float4 position = ucl::Init<float4>(0.0f);
    bool in_range = true;
    for (int axis = 0; axis < args.rank; ++axis) {
      int offset = grid_index + axis;
      float coordinate = args.coordinates.Read(0, 0, offset / 4)[offset % 4];
      if (!(fabs(coordinate) <= 3.402823466e38f)) {
        in_range = false;
        break;
      }
      float size = ucl::Convert<float>(extent[axis]);
      if (args.padding == 2 && (coordinate < -1.0f || coordinate > 1.0f)) {
        // Reflect in normalized space to avoid overflow from scaling a distant coordinate.
        float cycle = coordinate + 1.0f;
        cycle -= 4.0f * floor(cycle * 0.25f);
        coordinate = min(cycle, 4.0f - cycle) - 1.0f;
      }
      if (args.padding == 1) coordinate = clamp(coordinate, -1.0f, 1.0f);
      float scale = 0.5f * (size - ucl::Convert<float>(args.align));
      float pixel = coordinate * scale + (size - 1.0f) * 0.5f;
      if (args.padding != 0) pixel = clamp(pixel, 0.0f, size - 1.0f);
      if (pixel < -2.0f || pixel > size + 1.0f) {
        in_range = false;
        break;
      }
      position[axis] = pixel;
    }
    if (!in_range) continue;
    int taps = 1;
    int first = 0;
    if (args.mode == 1) taps = 2;
    if (args.mode == 2) { taps = 4; first = -1; }
    int tap_count = taps * taps;
    if (args.rank == 3) tap_count *= taps;
    int base = batch_channel * args.depth * args.height * args.width;
    float sum = 0.0f;
    for (int tap = 0; tap < tap_count; ++tap) {
      int remaining = tap;
      int4 pixel_index = ucl::Init<int4>(0);
      float weight = 1.0f;
      bool valid = true;
      for (int axis = 0; axis < args.rank; ++axis) {
        float lower = floor(position[axis]);
        float fraction = position[axis] - lower;
        float pixel = lower;
        if (args.mode == 0) {
          float even = 2.0f * floor(0.5f * lower);
          if (fraction > 0.5f || (fraction == 0.5f && lower != even)) pixel += 1.0f;
        } else {
          int displacement = first + remaining % taps;
          remaining /= taps;
          pixel += ucl::Convert<float>(displacement);
          float distance = fabs(fraction - ucl::Convert<float>(displacement));
          if (args.mode == 1) {
            weight *= 1.0f - distance;
          } else if (distance <= 1.0f) {
            weight *= ((1.25f * distance - 2.25f) * distance) * distance + 1.0f;
          } else if (distance < 2.0f) {
            weight *= ((-0.75f * distance + 3.75f) * distance - 6.0f) * distance + 3.0f;
          } else {
            weight = 0.0f;
          }
        }
        float size = ucl::Convert<float>(extent[axis]);
        if (args.padding == 2 && extent[axis] > 1) {
          float low = -0.5f * ucl::Convert<float>(1 - args.align);
          float span = size - ucl::Convert<float>(args.align);
          float cycle = pixel - low;
          cycle -= (2.0f * span) * floor(cycle / (2.0f * span));
          pixel = low + min(cycle, 2.0f * span - cycle);
        }
        if (args.padding != 0) pixel = clamp(pixel, 0.0f, size - 1.0f);
        // Bound the conversion independently of rounded-up FP32 extents.
        if (pixel < 0.0f || pixel >= 2147483648.0f) { valid = false; break; }
        int coordinate = ucl::Convert<int>(pixel);
        if (coordinate >= extent[axis]) {
          if (args.padding == 0) { valid = false; break; }
          coordinate = extent[axis] - 1;
        }
        pixel_index[axis] = coordinate;
      }
      if (valid) {
        int source = base + (pixel_index.z * args.height + pixel_index.y) * args.width + pixel_index.x;
        float sampled_value = args.data.Read(0, 0, source / 4)[source % 4];
        if (args.mode == 0) {
          sum = sampled_value;
        } else {
          sum += weight * sampled_value;
        }
      }
    }
    result[lane] = sum;
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({data, coordinates}, output, std::move(op), "onnx_grid_sample");
    graph->inputs = {data.id, coordinates.id};
    graph->input_ports = {{input_shape}, {grid_shape}};
    graph->outputs = {output.id};
    graph->output_ports = {{result_shape}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift GridSample",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_col2im(int32_t inputs, int32_t outputs, int32_t rank,
                         char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (rank < 2 || rank >= INT32_MAX / 8) {
      throw std::invalid_argument("ML Drift Col2Im spatial rank is outside GPU limits");
    }
    const BHWC input_shape(1, 1, 1, Channels(&inputs, 1));
    const BHWC output_shape(1, 1, 1, Channels(&outputs, 1));
    const BHWC metadata_shape(1, 1, 1, 4 + rank * 8);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto columns = builder.AddTensor(input_shape, DataType::kFloat32);
    const auto geometry = builder.AddTensor(metadata_shape, DataType::kInt32);
    const auto output = builder.AddTensor(output_shape, DataType::kFloat32);
    const int slices = (outputs + 3) / 4;
    const int grid_x = std::min(slices, 1024);
    const int rows = (slices + grid_x - 1) / grid_x;
    const int grid_y = std::min(rows, 1024);
    auto op = std::make_unique<FixedGridOperation>(
        int3(grid_x, grid_y, (rows + grid_y - 1) / grid_y));
    op->AddSrcTensor("columns", columns.tensor_desc);
    op->AddSrcTensor("geometry", geometry.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->args_.AddInt("rank", rank);
    op->args_.AddInt("grid_x", grid_x);
    op->args_.AddInt("grid_y", grid_y);
    // Each invocation owns one packed output and gathers its contributing
    // blocks. Descending kernel offsets visit locations in ascending order.
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.grid_x || y >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + y) * args.grid_x + x;
  if (slice >= args.dst.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  int4 totals = args.geometry.Read(0, 0, 0);
  if (totals.z > 0) {
    for (int lane = 0; lane < 4; ++lane) {
      int index = slice * 4 + lane;
      if (index >= args.dst.Channels()) continue;
      int image = index % totals.x;
      int batch_channel = index / totals.x;
      float sum = 0.0f;
      for (int tap = totals.y - 1; tap >= 0; --tap) {
        int image_remaining = image;
        int kernel_remaining = tap;
        int location = 0;
        int location_stride = 1;
        bool valid = true;
        for (int axis = args.rank - 1; axis >= 0; --axis) {
          int4 extents = args.geometry.Read(0, 0, 1 + axis * 2);
          int4 positions = args.geometry.Read(0, 0, 2 + axis * 2);
          int image_coordinate = image_remaining % extents.x;
          int kernel_coordinate = kernel_remaining % extents.y;
          int origin = image_coordinate + positions.x - kernel_coordinate * extents.z;
          if (origin < 0 || origin % extents.w != 0 || origin / extents.w >= positions.y) {
            valid = false;
            break;
          }
          location += (origin / extents.w) * location_stride;
          location_stride *= positions.y;
          image_remaining /= extents.x;
          kernel_remaining /= extents.y;
        }
        if (valid) {
          int source = (batch_channel * totals.y + tap) * totals.z + location;
          sum += args.columns.Read(0, 0, source / 4)[source % 4];
        }
      }
      result[lane] = sum;
    }
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({columns, geometry}, output, std::move(op), "onnx_col2im");
    graph->inputs = {columns.id, geometry.id};
    graph->input_ports = {{input_shape}, {metadata_shape, DataType::kInt32}};
    graph->outputs = {output.id};
    graph->output_ports = {{output_shape}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Col2Im",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_affine_grid(int32_t batch, int32_t rank, int32_t depth,
                              int32_t height, int32_t width, int32_t align_corners,
                              char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if ((rank != 2 && rank != 3) || (rank == 2 && depth != 1) ||
        (align_corners != 0 && align_corners != 1)) {
      throw std::invalid_argument("ML Drift AffineGrid requires rank 2 or 3 and align_corners 0 or 1");
    }
    const int32_t theta_factors[] = {batch, rank, rank + 1};
    const int32_t grid_factors[] = {batch, depth, height, width, rank};
    const BHWC theta_shape(1, 1, 1, Channels(theta_factors, 3));
    const BHWC grid_shape(1, 1, 1, Channels(grid_factors, 5));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto theta = builder.AddTensor(theta_shape, DataType::kFloat32);
    const auto output = builder.AddTensor(grid_shape, DataType::kFloat32);
    // Keep each dispatch dimension bounded even for high-resolution volumes.
    const int slices = (grid_shape.c + 3) / 4;
    const int grid_x = std::min(slices, 1024);
    const int rows = (slices + grid_x - 1) / grid_x;
    const int grid_y = std::min(rows, 1024);
    auto op = std::make_unique<FixedGridOperation>(
        int3(grid_x, grid_y, (rows + grid_y - 1) / grid_y));
    op->AddSrcTensor("theta", theta.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->args_.AddInt("rank", rank);
    op->args_.AddInt("width", width);
    op->args_.AddInt("height", height);
    op->args_.AddInt("depth", depth);
    op->args_.AddInt("align_corners", align_corners);
    op->args_.AddInt("grid_x", grid_x);
    op->args_.AddInt("grid_y", grid_y);
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.grid_x || y >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + y) * args.grid_x + x;
  if (slice >= args.dst.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int point = index / args.rank;
    int row = index % args.rank;
    int matrix_stride = args.rank * (args.rank + 1);
    int volume = args.width * args.height * args.depth;
    int batch = point / volume;
    int coefficient = batch * matrix_stride + row * (args.rank + 1);
    float value = 0.0f;
    for (int axis = 0; axis < args.rank; ++axis) {
      int extent = args.width;
      if (axis == 1) extent = args.height;
      if (axis == 2) extent = args.depth;
      float position = ucl::Convert<float>(point % extent);
      point /= extent;
      float coordinate = 0.0f;
      if (args.align_corners == 0) {
        coordinate = (2.0f * position + 1.0f) / ucl::Convert<float>(extent) - 1.0f;
      } else if (extent > 1) {
        coordinate = 2.0f * position / ucl::Convert<float>(extent - 1) - 1.0f;
      }
      float weight = args.theta.Read(0, 0, coefficient / 4)[coefficient % 4];
      value += weight * coordinate;
      ++coefficient;
    }
    result[lane] = value + args.theta.Read(0, 0, coefficient / 4)[coefficient % 4];
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({theta}, output, std::move(op), "onnx_affine_grid");
    graph->inputs = {theta.id};
    graph->input_ports = {{theta_shape}};
    graph->outputs = {output.id};
    graph->output_ports = {{grid_shape}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift AffineGrid",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_mel_weight_matrix(int32_t rows, int32_t bins, char *error,
                                     size_t error_size) {
  try {
    using namespace ml_drift;
    if (bins <= 0 || bins > INT32_MAX - 5) {
      throw std::invalid_argument("ML Drift MelWeightMatrix has an invalid bin count");
    }
    const int32_t factors[] = {rows, bins};
    const BHWC edge_shape(1, 1, 1, bins + 2);
    const BHWC result_shape(1, 1, 1, Channels(factors, 2));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto edges = builder.AddTensor(edge_shape, DataType::kInt32);
    const auto output = builder.AddTensor(result_shape, DataType::kFloat32);
    auto op = std::make_unique<GPUOperation>();
    op->AddSrcTensor("edges", edges.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->args_.AddInt("bins", bins);
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.dst.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index < args.dst.Channels()) {
      int bin = index % args.bins;
      int row = index / args.bins;
      int lower = args.edges.Read(0, 0, bin / 4)[bin % 4];
      int center = args.edges.Read(0, 0, (bin + 1) / 4)[(bin + 1) % 4];
      int upper = args.edges.Read(0, 0, (bin + 2) / 4)[(bin + 2) % 4];
      if (row == center) {
        result[lane] = 1.0f;
      } else if (row >= lower && row < center) {
        result[lane] = ucl::Convert<float>(row - lower) / ucl::Convert<float>(center - lower);
      } else if (row > center && row < upper) {
        result[lane] = ucl::Convert<float>(upper - row) / ucl::Convert<float>(upper - center);
      }
    }
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({edges}, output, std::move(op), "onnx_mel_weight_matrix");
    graph->inputs = {edges.id};
    graph->input_ports = {{edge_shape, DataType::kInt32}};
    graph->outputs = {output.id};
    graph->output_ports = {{result_shape}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift MelWeightMatrix",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_window(int32_t count, int32_t kind, char *error,
                          size_t error_size) {
  try {
    using namespace ml_drift;
    if (count <= 0 || count > INT32_MAX - 3 || kind < 0 || kind > 2) {
      throw std::invalid_argument("ML Drift window has an invalid extent or kind");
    }
    const BHWC scalar(1, 1, 1, 1), shape(1, 1, 1, count);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto input = builder.AddTensor(scalar, DataType::kFloat32);
    const auto output = builder.AddTensor(shape, DataType::kInt32);
    auto op = std::make_unique<GPUOperation>();
    op->AddSrcTensor("parameter", input.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.dst.Slices()) return;
  float denominator = args.parameter.Read(0, 0, 0).x;
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index < args.dst.Channels()) {
      if (denominator == 0.0f) {
        result[lane] = 2143289344;
      } else {
        float n = ucl::Convert<float>(index);
        float pi = 3.14159265358979323846f;
)";
    const auto append_wave = [&](const char *name, const char *angle, bool sine) {
      op->code_ += std::string("float ") + name + "; { float value = " + angle + ";\n";
      AppendPortableTrig(op->code_, sine);
      op->code_ += std::string(name) + " = value; }\n";
    };
    if (kind == 0) {
      append_wave("wave", "n * pi / denominator", true);
      op->code_ += "result[lane] = ucl::Reinterpret<float, int>(wave * wave);\n";
    } else if (kind == 1) {
      append_wave("wave", "n * pi * 2.0f / denominator", false);
      op->code_ += R"(
        float alpha = 25.0f / 46.0f;
        result[lane] = ucl::Reinterpret<float, int>(alpha - wave * (1.0f - alpha));
)";
    } else {
      append_wave("first", "n * (pi * 2.0f) / denominator", false);
      append_wave("second", "n * (pi * 4.0f) / denominator", false);
      op->code_ += R"(
        float a = first * -0.5f;
        float b = second * 0.08f;
        result[lane] = ucl::Reinterpret<float, int>((a + b) + 0.42f);
)";
    }
    op->code_ += R"(
      }
    }
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({input}, output, std::move(op), "onnx_signal_window");
    graph->inputs = {input.id};
    graph->input_ports = {{scalar}};
    graph->outputs = {output.id};
    // The degenerate symmetric singleton carries NaN bits. WGSL rejects
    // nonfinite float constants, so the output travels as raw FP32 words.
    graph->output_ports = {{shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift window",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_one_hot(const int32_t geometry[4], char *error,
                          size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) {
      throw std::invalid_argument("ML Drift OneHot geometry is missing");
    }
    const auto [indices, depth, inner, width] = std::array<int32_t, 4>{
        geometry[0], geometry[1], geometry[2], geometry[3]};
    if (inner <= 0 || indices <= 0 || depth <= 0 || indices % inner != 0 ||
        (width != 1 && width != 2)) {
      throw std::invalid_argument("ML Drift OneHot geometry is invalid");
    }
    const int32_t factors[] = {indices, depth, width};
    const BHWC output_shape(1, 1, 1, Channels(factors, 3));
    const BHWC index_shape(1, 1, 1, indices);
    const BHWC value_shape(1, 1, 1, 2 * width);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto selection = builder.AddTensor(index_shape, DataType::kInt32);
    const auto values = builder.AddTensor(value_shape, DataType::kInt32);
    const auto output = builder.AddTensor(output_shape, DataType::kInt32);
    auto op = std::make_unique<GPUOperation>();
    op->AddSrcTensor("indices", selection.tensor_desc);
    op->AddSrcTensor("values", values.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->args_.AddInt("depth", depth);
    op->args_.AddInt("inner", inner);
    op->args_.AddInt("width", width);
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int s = ucl::GetGlobalId<2>();
  if (s >= args.dst.Slices()) return;
  int4 result = ucl::Init<int4>(0);
  int4 values = args.values.Read(0, 0, 0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = s * 4 + lane;
    if (word < args.dst.Channels()) {
      int element = word / args.width;
      int group = element / args.inner;
      int index = group / args.depth * args.inner + element % args.inner;
      int4 choices = args.indices.Read(0, 0, index / 4);
      int offset = word % args.width;
      if (choices[index % 4] == group % args.depth) offset += args.width;
      result[lane] = values[offset];
    }
  }
  args.dst.Write(result, 0, 0, s);
}
)";
    builder.AddGpuOperation({selection, values}, output, std::move(op), "onnx_one_hot");
    graph->inputs = {selection.id, values.id};
    graph->input_ports = {{index_shape, DataType::kInt32}, {value_shape, DataType::kInt32}};
    graph->outputs = {output.id};
    graph->output_ports = {{output_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift OneHot",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_eye_like(const int32_t geometry[4], uint32_t one_low,
                            uint32_t one_high, char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) throw std::invalid_argument("ML Drift EyeLike geometry is missing");
    const auto [rows, cols, diagonal, width] =
        std::array<int32_t, 4>{geometry[0], geometry[1], geometry[2], geometry[3]};
    Channels(geometry, 2);
    if (width != 1 && width != 2 && width != 4 && width != 8) {
      throw std::invalid_argument("ML Drift EyeLike needs 1-, 2-, 4-, or 8-byte elements");
    }
    const int64_t words = (int64_t(rows) * cols * width + 3) / 4;
    if (words > INT32_MAX - 3) {
      throw std::invalid_argument("ML Drift EyeLike exceeds backend word capacity");
    }
    const BHWC shape(1, 1, 1, int(words));
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    // GLES requires a bound runtime source even for a generated tensor.
    const BHWC scalar_shape(1, 1, 1, 1);
    const auto zero = builder.AddTensor(scalar_shape, DataType::kInt32);
    const auto output = builder.AddTensor(shape, DataType::kInt32);
    auto op = std::make_unique<GPUOperation>();
    op->AddSrcTensor("zero", zero.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->args_.AddInt("columns", cols);
    op->args_.AddInt("diagonal", diagonal);
    op->args_.AddInt("elements", rows * cols);
    op->args_.AddUint("one_low", one_low);
    if (width == 8) {
      op->args_.AddUint("one_high", one_high);
    } else {
      op->args_.AddInt("per_word", 4 / width);
      op->args_.AddUint("bits_per_element", 8 * width);
    }
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int s = ucl::GetGlobalId<2>();
  if (s >= args.dst.Slices()) return;
  int4 packed_lanes = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word_index = s * 4 + lane;
    if (word_index < args.dst.Channels()) {
      uint word = ucl::Reinterpret<int, uint>(args.zero.Read(0, 0, 0).x);
)";
    if (width == 8) {
      op->code_ += R"(
      int index = word_index / 2;
      if (index % args.columns - index / args.columns == args.diagonal) {
        if (word_index % 2 == 0) {
          word = args.one_low;
        } else {
          word = args.one_high;
        }
      }
)";
    } else {
      op->code_ += R"(
      for (int i = 0; i < args.per_word; ++i) {
        int index = word_index * args.per_word + i;
        if (index < args.elements &&
            index % args.columns - index / args.columns == args.diagonal) {
          word |= args.one_low << (ucl::Convert<uint>(i) * args.bits_per_element);
        }
      }
)";
    }
    op->code_ += R"(
      packed_lanes[lane] = ucl::Reinterpret<uint, int>(word);
    }
  }
  args.dst.Write(packed_lanes, 0, 0, s);
}
)";
    builder.AddGpuOperation({zero}, output, std::move(op), "onnx_eye_like");
    graph->inputs = {zero.id};
    graph->input_ports = {{scalar_shape, DataType::kInt32}};
    graph->outputs = {output.id};
    graph->output_ports = {{shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift EyeLike",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_range(int32_t count, int32_t mode, char *error,
                         size_t error_size) {
  try {
    using namespace ml_drift;
    const int32_t width = std::max(mode, 1);
    if (mode < 0 || mode > 2 || count <= 0 ||
        count > (INT32_MAX - 3) / width) {
      throw std::invalid_argument("ML Drift Range exceeds GPU word capacity");
    }
    const BHWC parameters(1, 1, 1, 4), shape(1, 1, 1, count * width);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto input = builder.AddTensor(parameters, DataType::kInt32);
    const auto output_type = mode == 0 ? DataType::kFloat32 : DataType::kInt32;
    const auto output = builder.AddTensor(shape, output_type);
    if (mode == 0) {
      // Materialize the rounded product before adding start, matching the
      // CPU float arithmetic even on drivers that contract multiply-add.
      const auto product = builder.AddTensor(shape, DataType::kFloat32);
      auto multiply = std::make_unique<GPUOperation>();
      multiply->AddSrcTensor("params", input.tensor_desc);
      multiply->AddDstTensor("dst", product.tensor_desc);
      multiply->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
      multiply->code_ = R"(
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.dst.Slices()) return;
  float step = ucl::Reinterpret<int, float>(args.params.Read(0, 0, 0).z);
  float4 value = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    value[lane] = ucl::Convert<float>(index) * step;
  }
  args.dst.Write(value, 0, 0, slice);
}
)";
      builder.AddGpuOperation({input}, product, std::move(multiply), "onnx_range_product");

      auto add = std::make_unique<GPUOperation>();
      add->AddSrcTensor("params", input.tensor_desc);
      add->AddSrcTensor("product", product.tensor_desc);
      add->AddDstTensor("dst", output.tensor_desc);
      add->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
      add->code_ = R"(
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.dst.Slices()) return;
  float start = ucl::Reinterpret<int, float>(args.params.Read(0, 0, 0).x);
  float4 value = args.product.Read(0, 0, slice) + ucl::Init<float4>(start);
  args.dst.Write(value, 0, 0, slice);
}
)";
      builder.AddGpuOperation({input, product}, output, std::move(add), "onnx_range_add");
    } else {
      auto op = std::make_unique<GPUOperation>();
      op->AddSrcTensor("params", input.tensor_desc);
      op->AddDstTensor("dst", output.tensor_desc);
      op->args_.AddInt("words", width);
      op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
      op->code_ = R"(
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.dst.Slices()) return;
  int4 parameters = args.params.Read(0, 0, 0);
  uint start_low = ucl::Reinterpret<int, uint>(parameters.x);
  uint start_high = ucl::Reinterpret<int, uint>(parameters.y);
  uint step_low = ucl::Reinterpret<int, uint>(parameters.z);
  uint step_high = ucl::Reinterpret<int, uint>(parameters.w);
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word < args.dst.Channels()) {
      uint index = ucl::Convert<uint>(word / args.words);
      uint low = start_low + index * step_low;
      uint value = low;
      if (args.words == 2 && (word & 1) != 0) {
        // Upper half of a 32-by-32 product using 16-bit limbs.
        uint index_low = index & 65535u;
        uint index_high = index >> 16u;
        uint delta_low = step_low & 65535u;
        uint delta_high = step_low >> 16u;
        uint middle = index_high * delta_low + ((index_low * delta_low) >> 16u);
        uint cross = index_low * delta_high + (middle & 65535u);
        uint high_product = index_high * delta_high + (middle >> 16u) + (cross >> 16u);
        value = start_high + index * step_high + high_product;
        if (low < start_low) value += 1u;
      }
      result[lane] = ucl::Reinterpret<uint, int>(value);
    }
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
      builder.AddGpuOperation({input}, output, std::move(op), "onnx_integer_range");
    }
    graph->inputs = {input.id};
    graph->input_ports = {{parameters, DataType::kInt32}};
    graph->outputs = {output.id};
    graph->output_ports = {{shape, output_type}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Range",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception& failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_indexed_copy(const int32_t geometry[4], char *error,
                           size_t error_size) {
  try {
    using namespace ml_drift;
    if (!geometry) throw std::invalid_argument("ML Drift indexed copy geometry is missing");
    const int outer = geometry[0], rows = geometry[1];
    const int inner = geometry[2], count = geometry[3];
    Channels(geometry, 3);
    const int32_t output_dims[] = {outer, count, inner};
    Channels(output_dims, 3);
    const BHWC data_shape(1, outer, rows, inner);
    const BHWC index_shape(1, 1, count, 1);
    const BHWC out_shape(1, outer, count, inner);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto input = builder.AddTensor(data_shape, DataType::kInt32);
    const auto indices = builder.AddTensor(index_shape, DataType::kInt32);
    const auto output = builder.AddTensor(out_shape, DataType::kInt32);
    auto op = std::make_unique<GPUOperation>();
    op->AddSrcTensor("input", input.tensor_desc);
    op->AddSrcTensor("indices", indices.tensor_desc);
    op->AddDstTensor("output", output.tensor_desc);
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int outer = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || outer >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  int selected = args.indices.Read(row, 0, 0).x;
  int4 words = args.input.Read(selected, outer, slice);
  args.output.Write(words, row, outer, slice);
}
)";
    builder.AddGpuOperation({input, indices}, output, std::move(op), "onnx_indexed_copy");
    graph->inputs = {input.id, indices.id};
    graph->outputs = {output.id};
    graph->input_ports = {{data_shape, DataType::kInt32},
                          {index_shape, DataType::kInt32}};
    graph->output_ports = {{out_shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift indexed copy",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" NxrtDriftGraph *
nxrt_drift_compile_scatter_elements(int32_t count, int32_t updates,
                                   int32_t reduction, char *error,
                                   size_t error_size) {
  try {
    using namespace ml_drift;
    Channels(&count, 1);
    Channels(&updates, 1);
    if (reduction < 0 || reduction > 4) {
      throw std::invalid_argument("ML Drift ScatterElements has an unsupported reduction");
    }
    const BHWC shape(1, 1, 1, count), update_shape(1, 1, 1, updates);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const auto data = builder.AddTensor(shape, DataType::kInt32);
    const auto value = builder.AddTensor(update_shape, DataType::kInt32);
    const auto heads = builder.AddTensor(shape, DataType::kInt32);
    const auto next = builder.AddTensor(update_shape, DataType::kInt32);
    const auto output = builder.AddTensor(shape, DataType::kInt32);
    auto op = std::make_unique<GPUOperation>();
    op->AddSrcTensor("data", data.tensor_desc);
    op->AddSrcTensor("values", value.tensor_desc);
    op->AddSrcTensor("heads", heads.tensor_desc);
    op->AddSrcTensor("next", next.tensor_desc);
    op->AddDstTensor("dst", output.tensor_desc);
    op->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.dst.Slices()) return;
  int4 result = args.data.Read(0, 0, slice);
  int4 starts = args.heads.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    if (slice * 4 + lane < args.dst.Channels()) {
      int index = starts[lane];
      int bits = result[lane];
      while (index >= 0) {
        int4 packed_lanes = args.values.Read(0, 0, index / 4);
        int update = packed_lanes[index % 4];
)";
    if (reduction == 0) {
      op->code_ += "        bits = update;\n";
    } else if (reduction <= 2) {
      const char *arithmetic = reduction == 1 ? " + " : " * ";
      op->code_ += std::string("        float value = ucl::Reinterpret<int, float>(bits)") +
          arithmetic + "ucl::Reinterpret<int, float>(update);\n"
          "        bits = ucl::Reinterpret<float, int>(value);\n";
    } else {
      op->code_ += R"(
        uint a = ucl::Reinterpret<int, uint>(bits);
        uint b = ucl::Reinterpret<int, uint>(update);
        if ((a & 0x7fffffffu) > 0x7f800000u || (b & 0x7fffffffu) > 0x7f800000u) {
          bits = 2143289344;
        } else {
          float left = ucl::Reinterpret<int, float>(bits);
          float right = ucl::Reinterpret<int, float>(update);
)";
      op->code_ += reduction == 3 ? "          if (right > left) { bits = update; }\n"
                                  : "          if (right < left) { bits = update; }\n";
      op->code_ += "        }\n";
    }
    op->code_ += R"(
        int4 links = args.next.Read(0, 0, index / 4);
        index = links[index % 4];
      }
      result[lane] = bits;
    }
  }
  args.dst.Write(result, 0, 0, slice);
}
)";
    builder.AddGpuOperation({data, value, heads, next}, output, std::move(op),
                            "onnx_scatter_elements");
    graph->inputs = {data.id, value.id, heads.id, next.id};
    graph->outputs = {output.id};
    graph->input_ports = {{shape, DataType::kInt32}, {update_shape, DataType::kInt32},
                          {shape, DataType::kInt32}, {update_shape, DataType::kInt32}};
    graph->output_ports = {{shape, DataType::kInt32}};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift ScatterElements",
                      builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" int nxrt_drift_run(NxrtDriftGraph *graph, const void *const *inputs,
                              void *const *outputs, char *error,
                              size_t error_size) {
  try {
    if (!graph || !inputs || !outputs) {
      throw std::invalid_argument("Invalid ML Drift run arguments");
    }
    for (size_t i = 0; i < graph->inputs.size(); ++i) {
      if (!inputs[i])
        throw std::invalid_argument("Null ML Drift input");
    }
    for (size_t i = 0; i < graph->outputs.size(); ++i) {
      if (!outputs[i])
        throw std::invalid_argument("Null ML Drift output");
    }
    std::lock_guard<std::mutex> guard(graph->run_lock);
    graph->backend->Run(graph->input_ports, graph->output_ports,
                        graph->inputs, graph->outputs, inputs, outputs);
    return 0;
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return 1;
  }
}

struct NxrtDriftSharedTensor {
  std::shared_ptr<nxrt_drift::SharedTensor> tensor;
};

extern "C" NxrtDriftSharedTensor *
nxrt_drift_allocate_shared_tensor(size_t bytes, void **data, char *error,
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

extern "C" void
nxrt_drift_release_shared_tensor(NxrtDriftSharedTensor *tensor) {
  delete tensor;
}

extern "C" void
nxrt_drift_shared_tensor_transfers(const NxrtDriftSharedTensor *tensor,
                                   uint64_t *device_reads,
                                   uint64_t *device_writes) {
  if (device_reads)
    *device_reads = tensor ? tensor->tensor->DeviceReads() : 0;
  if (device_writes)
    *device_writes = tensor ? tensor->tensor->DeviceWrites() : 0;
}

extern "C" void nxrt_drift_release(NxrtDriftGraph *graph) { delete graph; }
