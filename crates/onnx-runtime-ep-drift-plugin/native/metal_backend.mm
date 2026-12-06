#include "drift_backend.h"

#include "backend_internal.h"

#import <Metal/Metal.h>

#include <mutex>
#include <stdexcept>

#include "ml_drift/metal/environment.h"
#include "ml_drift/metal/gpu_object.h"
#include "ml_drift/metal/inference_context.h"
#include "ml_drift/metal/metal_spatial_tensor.h"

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

struct MetalUpload {
  id<MTLBuffer> source;
  id<MTLBuffer> destination;
  size_t offset;
  size_t bytes;
};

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

  void Run(const std::vector<TensorPort>& input_ports,
           const std::vector<TensorPort>& output_ports,
           const std::vector<ml_drift::ValueId> &input_ids,
           const std::vector<ml_drift::ValueId> &output_ids,
           const void *const *inputs, void *const *outputs) override {
    @autoreleasepool {
      std::vector<MetalUpload> uploads;
      for (size_t i = 0; i < input_ids.size(); ++i) {
        const auto& port = input_ports[i];
        auto *tensor = inference_.GetTensor(input_ids[i]);
        if (!tensor) {
          throw std::runtime_error(
              "ML Drift Metal has no allocated tensor for an input");
        }
        auto descriptor = tensor->GetDescriptor();
        if (port.dtype == ml_drift::DataType::kInt32) {
          descriptor.UploadData(IndexTensor(port.shape, inputs[i]));
        } else {
          descriptor.UploadData(InputTensor(port.shape, inputs[i]));
        }
        if (tensor->GetStorageType() != ml_drift::TensorStorageType::kBuffer) {
          Check("Upload ML Drift Metal texture input",
                tensor->UploadDescriptorData(descriptor, device_->queue, true));
          continue;
        }
        ml_drift::metal::GPUResourcesWithValue resources;
        Check("Resolve ML Drift Metal input buffer",
              tensor->GetGPUResources(&descriptor, &resources));
        const auto packed = descriptor.GetData();
        if (resources.buffers.size() != 1 ||
            packed.size() != tensor->GetMemorySizeInBytes()) {
          throw std::runtime_error("ML Drift Metal input buffer or packed size "
                                   "disagrees with its descriptor");
        }
        const auto &target = resources.buffers.front().second;
        if (!target.handle || target.offset > target.handle.length ||
            packed.size() > target.handle.length - target.offset) {
          throw std::runtime_error(
              "ML Drift Metal input does not fit its allocated buffer");
        }
        if (target.handle.storageMode == MTLStorageModeShared &&
            target.handle.contents) {
          // Native Run serializes the graph and waits for the previous
          // submission. Shared storage is CPU/GPU coherent and this tensor is
          // live at graph entry.
          std::memcpy(static_cast<uint8_t *>(target.handle.contents) +
                          target.offset,
                      packed.data(), packed.size());
        } else {
          id<MTLBuffer> staging =
              [device_->device newBufferWithBytes:packed.data()
                                           length:packed.size()
                                          options:MTLResourceStorageModeShared];
          if (!staging) {
            throw std::runtime_error("Metal could not allocate staging storage "
                                     "for an ML Drift input");
          }
          uploads.push_back({staging, target.handle,
                             static_cast<size_t>(target.offset),
                             packed.size()});
        }
      }
      id<MTLCommandBuffer> commands = [device_->queue commandBuffer];
      if (!commands)
        throw std::runtime_error("Metal could not create a command buffer");
      if (!uploads.empty()) {
        id<MTLBlitCommandEncoder> encoder = [commands blitCommandEncoder];
        if (!encoder) {
          throw std::runtime_error(
              "Metal could not encode ML Drift input transfers");
        }
        for (const auto &upload : uploads) {
          [encoder copyFromBuffer:upload.source
                     sourceOffset:0
                         toBuffer:upload.destination
                destinationOffset:upload.offset
                             size:upload.bytes];
        }
        [encoder endEncoding];
      }
      inference_.EncodeWithCommandBuffer(commands);
      [commands commit];
      [commands waitUntilCompleted];
      if (commands.status != MTLCommandBufferStatusCompleted) {
        const char *detail = commands.error.localizedDescription.UTF8String;
        throw std::runtime_error(
            std::string("Execute ML Drift Metal graph: ") +
            (detail ? detail : "command did not complete"));
      }
      for (size_t i = 0; i < output_ids.size(); ++i) {
        Download(output_ports[i], outputs[i],
                 [&](auto* tensor) { return inference_.GetOutputTensor(output_ids[i], tensor); },
                 "Read ML Drift Metal output");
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
