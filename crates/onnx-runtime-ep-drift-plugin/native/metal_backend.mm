#include "drift_backend.h"

#include "backend_internal.h"

#import <Metal/Metal.h>

#include <stdexcept>

#include "ml_drift/metal/environment.h"
#include "ml_drift/metal/inference_context.h"

namespace nxrt_drift {
namespace {

class MetalBackend final : public Backend {
public:
  explicit MetalBackend(id<MTLDevice> device)
      : queue_([device newCommandQueue]), environment_(device) {
    if (!queue_)
      throw std::runtime_error("Metal could not create a command queue");
  }

  const ml_drift::GpuInfo &Info() const override {
    return environment_.GetInfo();
  }

  void Compile(const ml_drift::CreateGpuModelInfo &options,
               ml_drift::GpuModel &model) override {
    @autoreleasepool {
      Check("Compile ML Drift Metal graph",
            inference_.InitFromGpuModel(options, &model, &environment_));
    }
  }

  void Run(const ml_drift::BHWC &shape,
           const std::vector<ml_drift::ValueId> &input_ids,
           const std::vector<ml_drift::ValueId> &output_ids,
           const float *const *inputs, float *const *outputs) override {
    @autoreleasepool {
      for (size_t i = 0; i < input_ids.size(); ++i) {
        Check("Upload ML Drift Metal input",
              inference_.SetInputTensor(input_ids[i],
                                        InputTensor(shape, inputs[i])));
      }
      id<MTLCommandBuffer> commands = [queue_ commandBuffer];
      if (!commands)
        throw std::runtime_error("Metal could not create a command buffer");
      inference_.EncodeWithCommandBuffer(commands);
      [commands commit];
      [commands waitUntilCompleted];
      if (commands.status != MTLCommandBufferStatusCompleted) {
        const char *detail = commands.error.localizedDescription.UTF8String;
        throw std::runtime_error(
            std::string("Execute ML Drift Metal graph: ") +
            (detail ? detail : "command did not complete"));
      }
      ml_drift::TensorFloat32 tensor;
      tensor.shape = shape;
      for (size_t i = 0; i < output_ids.size(); ++i) {
        Check("Read ML Drift Metal output",
              inference_.GetOutputTensor(output_ids[i], &tensor));
        CopyOutput(shape, tensor, outputs[i]);
      }
    }
  }

private:
  id<MTLCommandQueue> queue_;
  ml_drift::metal::Environment environment_;
  ml_drift::metal::InferenceContext inference_;
};

} // namespace

std::unique_ptr<Backend> CreateBackend() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device)
      throw std::runtime_error("ML Drift needs a Metal-capable GPU");
    return std::make_unique<MetalBackend>(device);
  }
}

} // namespace nxrt_drift

extern "C" const char *nxrt_drift_backend_name() { return "metal"; }
