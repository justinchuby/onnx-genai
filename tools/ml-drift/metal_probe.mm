#import <Metal/Metal.h>

#include <cstdio>

#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/metal/environment.h"
#include "ml_drift/metal/inference_context.h"

namespace {

bool Check(const char* operation, const absl::Status& status) {
  if (status.ok()) return true;
  std::fprintf(stderr, "%s: %s\n", operation, status.ToString().c_str());
  return false;
}

bool Run(id<MTLDevice> device, int channels) {
  using namespace ml_drift;
  metal::Environment environment(device);
  GpuModelBuilder builder(environment.GetInfo(), ModelHints(),
                          CalculationsPrecision::kF32,
                          TensorStorageType::kBuffer);
  const BHWC shape(1, 1, 1, channels);
  const auto left = builder.AddTensor(shape, DataType::kFloat32);
  const auto right = builder.AddTensor(shape, DataType::kFloat32);
  const auto sum = builder.Elementwise(left, right, OperationType::kAdd);
  const auto result = builder.Elementwise(sum, right, OperationType::kMul);

  GpuModel model;
  if (!Check("Lower Add + Mul", builder.GetGpuModel(
          std::vector<ValueId>{left.id, right.id},
          std::vector<ValueId>{result.id}, &model))) return false;

  CreateGpuModelInfo options{};
  options.precision = CalculationsPrecision::kF32;
  options.storage_type = TensorStorageType::kBuffer;
  metal::InferenceContext inference;
  if (!Check("Compile Metal subgraph",
             inference.InitFromGpuModel(options, &model, &environment))) {
    return false;
  }
  id<MTLCommandQueue> queue = [device newCommandQueue];
  if (!queue) {
    std::fprintf(stderr, "Create Metal command queue failed\n");
    return false;
  }

  for (int run = 0; run < 3; ++run) {
    TensorFloat32 a, b, output;
    a.shape = b.shape = output.shape = shape;
    for (int i = 0; i < channels; ++i) {
      a.data.push_back(i - run);
      b.data.push_back(2 * i + run + 1);
    }
    if (!Check("Upload Add left input", inference.SetInputTensor(left.id, a)) ||
        !Check("Upload Add right input", inference.SetInputTensor(right.id, b))) {
      return false;
    }
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    if (!commands) {
      std::fprintf(stderr, "Create Metal command buffer failed\n");
      return false;
    }
    inference.EncodeWithCommandBuffer(commands);
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
      NSLog(@"Execute ML Drift subgraph: %@", commands.error);
      return false;
    }
    if (!Check("Read Metal output", inference.GetOutputTensor(result.id, &output))) {
      return false;
    }
    if (output.data.size() != a.data.size()) {
      std::fprintf(stderr, "Unexpected output size for %d channels\n", channels);
      return false;
    }
    for (int i = 0; i < channels; ++i) {
      const float expected = (a.data[i] + b.data[i]) * b.data[i];
      if (output.data[i] != expected) {
        std::fprintf(stderr, "Output %d for %d channels: got %g, expected %g\n",
                     i, channels, output.data[i], expected);
        return false;
      }
    }
  }
  std::printf("PASS: %d FP32 channels, 3 runs on one compiled subgraph\n", channels);
  return true;
}

}  // namespace

int main() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      std::fprintf(stderr, "No Metal device found. Run on a Metal-capable Mac.\n");
      return 1;
    }
    std::printf("Metal device: %s\n", device.name.UTF8String);
    return Run(device, 5) && Run(device, 16) ? 0 : 1;
  }
}
