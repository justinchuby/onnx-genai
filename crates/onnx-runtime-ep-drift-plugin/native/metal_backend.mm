#include "drift_backend.h"

#include "backend_internal.h"

#import <Metal/Metal.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "ml_drift/metal/environment.h"
#include "ml_drift/metal/gpu_object.h"
#include "ml_drift/metal/inference_context.h"
#include "ml_drift/metal/metal_spatial_tensor.h"

namespace nxrt_drift {
namespace {

struct MetalDevice {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  std::mutex shared_copy_mutex;
  id<MTLComputePipelineState> shared_copy = nil;

  id<MTLComputePipelineState> SharedCopyPipeline() {
    std::lock_guard<std::mutex> lock(shared_copy_mutex);
    if (shared_copy)
      return shared_copy;
    constexpr const char *source = R"(
#include <metal_stdlib>
using namespace metal;
struct Parameters {
  uint height, width, channels, batch_stride, height_stride, width_stride;
  uint slice_stride, count, pack;
};
kernel void nxrt_copy_drift_tensor(device uint *logical [[buffer(0)]],
                                   device uint *packed [[buffer(1)]],
                                   constant Parameters &p [[buffer(2)]],
                                   uint index [[thread_position_in_grid]]) {
  if (index >= p.count) return;
  uint row_channels = p.pack ? (p.channels + 3) / 4 * 4 : p.channels;
  uint channel = index % row_channels;
  uint row = index / row_channels;
  uint x = row % p.width;
  uint y = (row / p.width) % p.height;
  uint b = row / p.width / p.height;
  uint packed_index = b * p.batch_stride + y * p.height_stride +
                      x * p.width_stride + channel / 4 * p.slice_stride +
                      channel % 4;
  if (p.pack) {
    packed[packed_index] = channel < p.channels ? logical[row * p.channels + channel] : 0;
  } else {
    logical[index] = packed[packed_index];
  }
}
)";
    NSError *error = nil;
    id<MTLLibrary> library =
        [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                             options:nil
                               error:&error];
    id<MTLFunction> copy =
        [library newFunctionWithName:@"nxrt_copy_drift_tensor"];
    if (copy)
      shared_copy = [device newComputePipelineStateWithFunction:copy
                                                          error:&error];
    if (!shared_copy) {
      const char *detail = error.localizedDescription.UTF8String;
      throw std::runtime_error(
          std::string("Compile ML Drift shared tensor transfer: ") +
          (detail ? detail : "missing Metal pipeline"));
    }
    return shared_copy;
  }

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

struct MetalSharedTensor;
struct SharedTensors {
  std::mutex mutex;
  std::unordered_map<const void *, std::weak_ptr<MetalSharedTensor>> entries;
};

SharedTensors &SharedTensorRegistry() {
  static SharedTensors registry;
  return registry;
}

struct MetalSharedTensor final : SharedTensor {
  std::shared_ptr<MetalDevice> device;
  id<MTLBuffer> buffer;
  std::atomic<uint64_t> reads{0};
  std::atomic<uint64_t> writes{0};
  bool registered = false;

  MetalSharedTensor(std::shared_ptr<MetalDevice> device, id<MTLBuffer> buffer)
      : device(std::move(device)), buffer(buffer) {}
  ~MetalSharedTensor() override {
    if (!registered)
      return;
    auto &registry = SharedTensorRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.entries.erase(Data());
  }
  void *Data() const override { return buffer.contents; }
  uint64_t DeviceReads() const override {
    return reads.load(std::memory_order_relaxed);
  }
  uint64_t DeviceWrites() const override {
    return writes.load(std::memory_order_relaxed);
  }
};

std::shared_ptr<MetalSharedTensor> LookupSharedTensor(const void *address) {
  auto &registry = SharedTensorRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  const auto it = registry.entries.find(address);
  return it == registry.entries.end() ? nullptr : it->second.lock();
}

struct SharedCopy {
  struct Parameters {
    uint32_t height, width, channels, batch_stride, height_stride, width_stride;
    uint32_t slice_stride, count, pack;
  } params;
  std::shared_ptr<MetalSharedTensor> logical;
  ml_drift::metal::GPUResourcesWithValue::BufferParameter packed;
};

SharedCopy PrepareSharedCopy(std::shared_ptr<MetalSharedTensor> shared,
                             const MetalDevice &device,
                             ml_drift::metal::MetalSpatialTensor *tensor,
                             const TensorPort &port, bool pack) {
  using namespace ml_drift;
  if (!tensor || shared->device.get() != &device ||
      tensor->GetStorageType() != TensorStorageType::kBuffer ||
      tensor->GetDataType() != port.dtype ||
      tensor->GetDescriptor().GetBHWCShape() != port.shape) {
    throw std::runtime_error("ML Drift shared tensor requires a matching "
                             "packed buffer on the same Metal device");
  }
  const auto descriptor = tensor->GetDescriptor();
  const auto shape = descriptor.GetBHWDCShape();
  if (shape.b <= 0 || shape.h <= 0 || shape.w <= 0 || shape.c <= 0 ||
      shape.d != 1) {
    throw std::runtime_error(
        "ML Drift shared tensor requires a nonempty BHWC layout");
  }
  const uint64_t logical_count = port.shape.DimensionsProduct();
  const uint64_t packed_count =
      tensor->GetMemorySizeInBytes() / sizeof(uint32_t);
  const uint64_t expected_packed =
      logical_count / shape.c * ((uint64_t(shape.c) + 3) / 4 * 4);
  if (logical_count * sizeof(uint32_t) != shared->buffer.length ||
      packed_count != expected_packed ||
      packed_count > std::numeric_limits<uint32_t>::max()) {
    throw std::runtime_error("ML Drift shared tensor does not match the Metal "
                             "buffer length or layout");
  }
  metal::GPUResourcesWithValue resources;
  Check("Resolve ML Drift shared transfer buffer",
        tensor->GetGPUResources(&descriptor, &resources));
  if (resources.buffers.size() != 1) {
    throw std::runtime_error(
        "ML Drift shared tensor requires exactly one packed Metal buffer");
  }
  const auto target = resources.buffers.front().second;
  if (!target.handle || target.offset > target.handle.length ||
      packed_count * sizeof(uint32_t) > target.handle.length - target.offset) {
    throw std::runtime_error(
        "ML Drift shared transfer exceeds the packed Metal buffer");
  }
  const auto stride = [&](int b, int x, int y, int s) {
    return static_cast<uint32_t>(
        descriptor.GetLinearIndex(shape, b, x, y, 0, s, 0));
  };
  return {{static_cast<uint32_t>(shape.h), static_cast<uint32_t>(shape.w),
           static_cast<uint32_t>(shape.c), stride(shape.b > 1, 0, 0, 0),
           stride(0, 0, shape.h > 1, 0), stride(0, shape.w > 1, 0, 0),
           stride(0, 0, 0, shape.c > 4),
           static_cast<uint32_t>(pack ? packed_count : logical_count),
           pack ? 1u : 0u},
          std::move(shared),
          target};
}

void EncodeSharedCopies(id<MTLCommandBuffer> commands, MetalDevice &device,
                        const std::vector<SharedCopy> &copies) {
  if (copies.empty())
    return;
  id<MTLComputePipelineState> pipeline = device.SharedCopyPipeline();
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  if (!encoder) {
    throw std::runtime_error(
        "Metal could not encode ML Drift shared tensor transfers");
  }
  [encoder setComputePipelineState:pipeline];
  for (const auto &copy : copies) {
    [encoder setBuffer:copy.logical->buffer offset:0 atIndex:0];
    [encoder setBuffer:copy.packed.handle offset:copy.packed.offset atIndex:1];
    [encoder setBytes:&copy.params length:sizeof(copy.params) atIndex:2];
    const NSUInteger width = pipeline.threadExecutionWidth;
    [encoder dispatchThreadgroups:MTLSizeMake(
                                      (size_t(copy.params.count) + width - 1) /
                                          width,
                                      1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
  }
  [encoder endEncoding];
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

  std::shared_ptr<SharedTensor> AllocateSharedTensor(size_t bytes) override {
    @autoreleasepool {
      id<MTLBuffer> buffer =
          [device_->device newBufferWithLength:bytes
                                       options:MTLResourceStorageModeShared];
      if (!buffer || !buffer.contents) {
        throw std::runtime_error(
            "Metal could not allocate the requested shared tensor bytes");
      }
      auto shared = std::make_shared<MetalSharedTensor>(device_, buffer);
      auto &registry = SharedTensorRegistry();
      std::lock_guard<std::mutex> lock(registry.mutex);
      shared->registered =
          registry.entries.emplace(shared->Data(), shared).second;
      if (!shared->registered) {
        throw std::runtime_error(
            "Metal returned a shared buffer address already in use");
      }
      return shared;
    }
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

  void Run(const std::vector<TensorPort>& input_ports,
           const std::vector<TensorPort>& output_ports,
           const std::vector<ml_drift::ValueId> &input_ids,
           const std::vector<ml_drift::ValueId> &output_ids,
           const void *const *inputs, void *const *outputs) override {
    @autoreleasepool {
      static const bool trace =
          std::getenv("NXRT_DRIFT_METAL_TIMING") != nullptr;
      using Clock = std::chrono::steady_clock;
      const auto begin = trace ? Clock::now() : Clock::time_point{};
      std::vector<MetalUpload> uploads;
      std::vector<SharedCopy> shared_inputs, shared_outputs;
      std::vector<bool> has_shared_output(output_ids.size(), false);
      std::vector<bool> has_staged_output(output_ids.size(), false);
      output_staging_.resize(output_ids.size());
      for (size_t i = 0; i < output_ids.size(); ++i) {
        if (auto shared = LookupSharedTensor(outputs[i])) {
          shared_outputs.push_back(PrepareSharedCopy(
              std::move(shared), *device_, inference_.GetTensor(output_ids[i]),
              output_ports[i], false));
          has_shared_output[i] = true;
          continue;
        }
        // Large slice-major outputs otherwise require a scalar CPU unpack.
        // Read back a contiguous logical tensor through reusable staging.
        constexpr size_t min_staged_bytes = 64 * 1024;
        const size_t bytes =
            size_t(output_ports[i].shape.DimensionsProduct()) * sizeof(uint32_t);
        auto *tensor = inference_.GetTensor(output_ids[i]);
        if (bytes >= min_staged_bytes && tensor &&
            tensor->GetStorageType() == ml_drift::TensorStorageType::kBuffer) {
          auto &staging = output_staging_[i];
          if (!staging) {
            id<MTLBuffer> buffer =
                [device_->device newBufferWithLength:bytes
                                             options:MTLResourceStorageModeShared];
            if (buffer && buffer.contents)
              staging = std::make_shared<MetalSharedTensor>(device_, buffer);
          }
          if (staging) {
            shared_outputs.push_back(PrepareSharedCopy(
                staging, *device_, tensor, output_ports[i], false));
            has_staged_output[i] = true;
          }
        }
      }
      for (size_t i = 0; i < input_ids.size(); ++i) {
        const auto& port = input_ports[i];
        auto *tensor = inference_.GetTensor(input_ids[i]);
        if (!tensor) {
          throw std::runtime_error(
              "ML Drift Metal has no allocated tensor for an input");
        }
        if (auto shared = LookupSharedTensor(inputs[i])) {
          shared_inputs.push_back(PrepareSharedCopy(std::move(shared), *device_,
                                                    tensor, port, true));
          continue;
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
      EncodeSharedCopies(commands, *device_, shared_inputs);
      // Dispatches use a serial compute encoder on hazard-tracked resources.
      // Opening an encoder per operator adds submission work even inside one
      // command buffer.
      id<MTLComputeCommandEncoder> inference_encoder =
          [commands computeCommandEncoder];
      if (!inference_encoder) {
        throw std::runtime_error("Metal could not encode the ML Drift graph");
      }
      inference_.EncodeWithEncoder(inference_encoder);
      [inference_encoder endEncoding];
      EncodeSharedCopies(commands, *device_, shared_outputs);
      const auto encoded = trace ? Clock::now() : Clock::time_point{};
      [commands commit];
      [commands waitUntilCompleted];
      const auto complete = trace ? Clock::now() : Clock::time_point{};
      if (commands.status != MTLCommandBufferStatusCompleted) {
        const char *detail = commands.error.localizedDescription.UTF8String;
        throw std::runtime_error(
            std::string("Execute ML Drift Metal graph: ") +
            (detail ? detail : "command did not complete"));
      }
      for (const auto &copy : shared_inputs)
        copy.logical->reads.fetch_add(1, std::memory_order_relaxed);
      for (const auto &copy : shared_outputs)
        copy.logical->writes.fetch_add(1, std::memory_order_relaxed);
      for (size_t i = 0; i < output_ids.size(); ++i) {
        if (has_shared_output[i])
          continue;
        if (has_staged_output[i]) {
          const auto &staging = output_staging_[i];
          std::memcpy(outputs[i], staging->Data(), staging->buffer.length);
          continue;
        }
        Download(output_ports[i], outputs[i],
                 [&](auto* tensor) { return inference_.GetOutputTensor(output_ids[i], tensor); },
                 "Read ML Drift Metal output");
      }
      if (trace) {
        const auto milliseconds = [](auto duration) {
          return std::chrono::duration<double, std::milli>(duration).count();
        };
        std::fprintf(stderr,
                     "drift-metal inputs=%zu outputs=%zu encode_ms=%.3f "
                     "wait_ms=%.3f gpu_ms=%.3f read_ms=%.3f\n",
                     input_ids.size(), output_ids.size(),
                     milliseconds(encoded - begin),
                     milliseconds(complete - encoded),
                     (commands.GPUEndTime - commands.GPUStartTime) * 1000.0,
                     milliseconds(Clock::now() - complete));
      }
    }
  }

private:
  std::shared_ptr<MetalDevice> device_;
  ml_drift::metal::Environment environment_;
  ml_drift::metal::InferenceContext inference_;
  std::vector<std::shared_ptr<MetalSharedTensor>> output_staging_;
};

} // namespace

std::unique_ptr<Backend> CreateBackend() {
  @autoreleasepool {
    return std::make_unique<MetalBackend>();
  }
}

} // namespace nxrt_drift

extern "C" const char *nxrt_drift_backend_name() { return "metal"; }
