#include "drift_backend.h"

#include "backend_internal.h"

#import <Metal/Metal.h>

#include <mutex>
#include <stdexcept>

#include "ml_drift/metal/environment.h"
#include "ml_drift/metal/inference_context.h"

namespace nxrt_drift {
namespace {

struct MetalDevice {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];

  MetalDevice() {
    if (!device)
      throw std::runtime_error("ML Drift needs a Metal-capable GPU");
    if (!queue)
      throw std::runtime_error("Metal could not create a command queue");
  }
};

std::shared_ptr<MetalDevice> SharedMetalDevice() {
  static std::mutex mutex;
  static std::weak_ptr<MetalDevice> previous;
  std::lock_guard<std::mutex> lock(mutex);
  auto device = previous.lock();
  if (!device) {
    device = std::make_shared<MetalDevice>();
    previous = device;
  }
  return device;
}

class MetalBackend final : public Backend {
public:
  MetalBackend() : device_(SharedMetalDevice()), environment_(device_->device) {}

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

  void Run(const std::vector<InputPort>& input_ports,
           const std::vector<ml_drift::BHWC>& output_shapes,
           const std::vector<ml_drift::ValueId> &input_ids,
           const std::vector<ml_drift::ValueId> &output_ids,
           const void *const *inputs, float *const *outputs) override {
    @autoreleasepool {
      for (size_t i = 0; i < input_ids.size(); ++i) {
        const auto& port = input_ports[i];
        auto upload = [&](const auto& tensor) { return inference_.SetInputTensor(input_ids[i], tensor); };
        Check("Upload ML Drift Metal input",
              port.dtype == ml_drift::DataType::kInt32
                  ? upload(IndexTensor(port.shape, inputs[i]))
                  : upload(InputTensor(port.shape, inputs[i])));
      }
      id<MTLCommandBuffer> commands = [device_->queue commandBuffer];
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
      for (size_t i = 0; i < output_ids.size(); ++i) {
        tensor.shape = output_shapes[i];
        Check("Read ML Drift Metal output",
              inference_.GetOutputTensor(output_ids[i], &tensor));
        CopyOutput(output_shapes[i], tensor, outputs[i]);
      }
    }
  }

private:
  std::shared_ptr<MetalDevice> device_;
  ml_drift::metal::Environment environment_;
  ml_drift::metal::InferenceContext inference_;
};

} // namespace

std::unique_ptr<Backend> CreateBackend() {
  @autoreleasepool {
    return std::make_unique<MetalBackend>();
  }
}

} // namespace nxrt_drift

extern "C" const char *nxrt_drift_backend_name() { return "metal"; }
