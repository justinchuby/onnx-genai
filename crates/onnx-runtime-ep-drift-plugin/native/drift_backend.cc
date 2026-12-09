#include "drift_ffi_internal.h"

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
#include <span>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_set>

#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/kernels/strided_slice.h"

namespace {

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

}  // namespace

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

enum class FloatBinaryAction { kNormalizeUnlessZero,
  kShiftedExpNonzero, kNormalizeNaNOnZero,
  kNormalize, kPow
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
    if (action == FloatBinaryAction::kPow) {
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
    } else if (action == FloatBinaryAction::kNormalize) {
      const std::string denominator = std::string("denom_") + lane;
      op->code_ += "  float " + denominator + " = " + b + ";\n"
                   "  if (" + denominator + " < tiny) { " + denominator + " = tiny; }\n"
                   "  " + result_lane + " = " + a + " / " + denominator + ";\n";
    } else if (action == FloatBinaryAction::kShiftedExpNonzero) {
      op->code_ += "  " + result_lane + " = fabs(" + a + ") > 1.0e-7f ? exp(" + a +
                   " - " + b + ") : 0.0f;\n";
    } else if (action == FloatBinaryAction::kNormalizeNaNOnZero) {
      op->code_ += "  " + result_lane + " = " + b +
                   " == 0.0f ? ucl::Reinterpret<int, float>(args.quiet_nan) : " +
                   a + " / " + b + ";\n";
    } else if (action == FloatBinaryAction::kNormalizeUnlessZero) {
      op->code_ += "  " + result_lane + " = " + b + " == 0.0f ? " + a +
                   " : " + a + " / " + b + ";\n";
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

int Channels(const int32_t *shape, size_t rank) {
  int channels = 1;
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] <= 0 ||
        channels > (std::numeric_limits<int>::max() - 3) / shape[i]) {
      throw std::invalid_argument("ML Drift requires a nonempty FP32 tensor "
                                  "with a representable element count");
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

static ml_drift::TensorHandle LowerI64ToF32(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &source);

namespace {
struct NamedShaderOperand {
  std::string_view name;
  const ml_drift::TensorHandle *value;
};

ml_drift::TensorHandle AddNamedShader(
    ml_drift::GpuModelBuilder &builder, std::span<const NamedShaderOperand> operands,
    const ml_drift::BHWC &shape, const char *code, size_t code_len,
    const char *label, std::optional<ml_drift::int3> grid = std::nullopt,
    ml_drift::DataType dtype = ml_drift::DataType::kFloat32,
    bool subgroup = false) {
  using namespace ml_drift;
  if (!code || code_len == 0) {
    throw std::invalid_argument(
        "ML Drift custom operation requires nonempty shader code");
  }
  const auto output = builder.AddTensor(shape, dtype);
  std::unique_ptr<GPUOperation> operation;
  if (grid) {
    operation = std::make_unique<FixedGridOperation>(*grid, subgroup ? std::optional(int3(32, 1, 1)) : std::nullopt);
  } else {
    operation = std::make_unique<GPUOperation>();
  }
  std::vector<TensorHandle> sources;
  sources.reserve(operands.size());
  for (const auto &operand : operands) {
    operation->AddSrcTensor(std::string(operand.name), operand.value->tensor_desc);
    sources.push_back(*operand.value);
  }
  operation->AddDstTensor("output", output.tensor_desc);
  operation->tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  operation->code_.assign(code, code_len);
  builder.AddGpuOperation(sources, output, std::move(operation), label);
  return output;
}

ml_drift::TensorHandle AddShapedBinaryShader(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &left,
    const ml_drift::TensorHandle &right, const ml_drift::BHWC &shape,
    const char *code, size_t code_len) {
  const NamedShaderOperand operands[] = {{"left", &left}, {"right", &right}};
  return AddNamedShader(builder, operands, shape, code, code_len,
                         "onnx_float_binary");
}

ml_drift::TensorHandle AddBinaryShader(
    ml_drift::GpuModelBuilder &builder, const ml_drift::TensorHandle &left,
    const ml_drift::TensorHandle &right, const char *code, size_t code_len) {
  return AddShapedBinaryShader(builder, left, right,
                               left.tensor_desc.GetBHWCShape(), code, code_len);
}

}  // namespace

namespace {
ml_drift::TensorHandle UnpackFloat16Words(ml_drift::GpuModelBuilder &builder,
    const ml_drift::TensorHandle &source, int elements, bool bfloat);
ml_drift::TensorHandle PackFloat16Words(ml_drift::GpuModelBuilder &builder,
    const ml_drift::TensorHandle &source, int elements, bool bfloat,
    const ml_drift::TensorHandle *unrotated = nullptr, int head_width = 0, int rotary = 0, int rotary_offset = 0);
} // namespace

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

namespace nxrt_drift_ffi {
ml_drift::TensorHandle LowerLog(ml_drift::GpuModelBuilder &builder,
                               const ml_drift::TensorHandle &source,
                               const ml_drift::GpuInfo &gpu) {
  return LowerUnary(builder, source, NXRT_DRIFT_LOG, gpu);
}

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
