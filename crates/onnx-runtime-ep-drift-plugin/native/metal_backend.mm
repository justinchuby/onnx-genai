#include "drift_ffi_internal.h"

#include "backend_internal.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unistd.h>

#include "ml_drift/metal/environment.h"
#include "ml_drift/metal/gpu_object.h"
#include "ml_drift/metal/inference_context.h"
#include "ml_drift/metal/metal_spatial_tensor.h"

namespace nxrt_drift {
namespace {

bool MetalTimingEnabled() {
  static const bool enabled = std::getenv("NXRT_DRIFT_METAL_TIMING") != nullptr;
  return enabled;
}

constexpr const char *kSharedCopySource = R"(
#include <metal_stdlib>
using namespace metal;
struct Parameters {
  uint height, width, channels, batch_stride, height_stride, width_stride;
  uint slice_stride, count, pack;
};
inline void copy_word(device uint *logical, device uint *packed,
                      constant Parameters &p, uint index) {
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
kernel void nxrt_copy_drift_tensor(device uint *logical [[buffer(0)]],
                                   device uint *packed [[buffer(1)]],
                                   constant Parameters &p [[buffer(2)]],
                                   uint index [[thread_position_in_grid]]) {
  copy_word(logical, packed, p, index);
}
#if NXRT_BATCH_COPY
struct CopyEntry {
  device uint *logical;
  device uint *packed;
  Parameters params;
  uint reserved;
};
kernel void nxrt_copy_drift_tensors(constant CopyEntry *copies [[buffer(0)]],
                                    uint2 position [[thread_position_in_grid]]) {
  constant CopyEntry &copy = copies[position.y];
  copy_word(copy.logical, copy.packed, copy.params, position.x);
}
#endif
)";

struct MetalDevice {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  std::mutex shared_copy_mutex;
  id<MTLComputePipelineState> shared_copy = nil;
  std::once_flag batch_copy_once;
  id<MTLComputePipelineState> batch_copy = nil;

  id<MTLComputePipelineState> BatchCopyPipeline() {
    static const bool force_serial =
        std::getenv("NXRT_DRIFT_METAL_SERIAL_SHARED_COPY") != nullptr;
    if (force_serial)
      return nil;
    std::call_once(batch_copy_once, [&] {
      if (@available(macOS 13.0, iOS 16.0, tvOS 16.0, *)) {
        if (![device supportsFamily:MTLGPUFamilyMetal3] ||
            device.argumentBuffersSupport != MTLArgumentBuffersTier2)
          return;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_0;
        options.preprocessorMacros = @{@"NXRT_BATCH_COPY" : @1};
        id<MTLLibrary> library =
            [device newLibraryWithSource:[NSString stringWithUTF8String:kSharedCopySource]
                                 options:options
                                   error:nullptr];
        id<MTLFunction> copy = [library newFunctionWithName:@"nxrt_copy_drift_tensors"];
        if (copy)
          batch_copy = [device newComputePipelineStateWithFunction:copy error:nullptr];
      }
    });
    return batch_copy;
  }

  id<MTLComputePipelineState> SharedCopyPipeline() {
    std::lock_guard<std::mutex> lock(shared_copy_mutex);
    if (shared_copy)
      return shared_copy;
    NSError *error = nil;
    id<MTLLibrary> library =
        [device newLibraryWithSource:[NSString stringWithUTF8String:kSharedCopySource]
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
  uint64_t packed_bytes;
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
          target, packed_count * sizeof(uint32_t)};
}

// Flat, four-channel-aligned buffers have the same logical and Metal layout.
auto FlatSharedBuffer(ml_drift::metal::MetalSpatialTensor &tensor,
                     const TensorPort &port, size_t bytes)
    -> std::optional<ml_drift::metal::GPUResourcesWithValue::BufferParameter> {
  const auto descriptor = tensor.GetDescriptor();
  const auto shape = descriptor.GetBHWDCShape();
  if (shape.b != 1 || shape.h != 1 || shape.w != 1 || shape.d != 1 ||
      shape.c <= 0 || shape.c % 4 != 0 ||
      descriptor.GetBHWCShape() != port.shape ||
      tensor.GetMemorySizeInBytes() != bytes) {
    return std::nullopt;
  }
  ml_drift::metal::GPUResourcesWithValue resources;
  Check("Resolve ML Drift flat shared buffer",
        tensor.GetGPUResources(&descriptor, &resources));
  if (resources.buffers.size() != 1) return std::nullopt;
  const auto &target = resources.buffers.front().second;
  if (!target.handle || target.handle.storageMode != MTLStorageModeShared ||
      !target.handle.contents || target.offset > target.handle.length ||
      bytes > target.handle.length - target.offset) {
    return std::nullopt;
  }
  return target;
}

// The Metal 3 argument buffer layout is the natural C layout of two GPU
// addresses followed by the existing by-value transfer parameters.
struct alignas(8) BatchCopyEntry {
  uint64_t logical, packed;
  SharedCopy::Parameters params;
  uint32_t reserved;
};
static_assert(sizeof(BatchCopyEntry) == 56);
constexpr size_t kMaxBatchCopies = 64;
static_assert(kMaxBatchCopies * sizeof(BatchCopyEntry) <= 4096);

struct AddressRange {
  uint64_t start, end;
  bool writes;
};

bool HasAliasedWrites(std::array<AddressRange, 2 * kMaxBatchCopies> &ranges,
                      size_t count) {
  std::sort(ranges.begin(), ranges.begin() + count,
            [](const auto &a, const auto &b) { return a.start < b.start; });
  uint64_t read_end = 0, write_end = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto &range = ranges[i];
    if (range.start < write_end || (range.writes && range.start < read_end))
      return true;
    auto &end = range.writes ? write_end : read_end;
    end = std::max(end, range.end);
  }
  return false;
}

bool EncodeSharedBatch(id<MTLComputeCommandEncoder> encoder,
                       id<MTLComputePipelineState> pipeline,
                       const SharedCopy *copies, size_t count, uint32_t width)
    API_AVAILABLE(macos(13.0), ios(16.0), tvos(16.0)) {
  std::array<BatchCopyEntry, kMaxBatchCopies> entries;
  std::array<AddressRange, 2 * kMaxBatchCopies> ranges;
  id<MTLResource> reads[kMaxBatchCopies];
  id<MTLResource> writes[kMaxBatchCopies];
  for (size_t i = 0; i < count; ++i) {
    const auto &copy = copies[i];
    id<MTLBuffer> logical = copy.logical->buffer;
    id<MTLBuffer> packed = copy.packed.handle;
    if (logical.gpuAddress == 0 || packed.gpuAddress == 0)
      return false;
    const uint64_t packed_start = packed.gpuAddress + copy.packed.offset;
    entries[i] = {logical.gpuAddress, packed_start, copy.params, 0};
    ranges[2 * i] = {entries[i].logical, entries[i].logical + logical.length,
                     !copy.params.pack};
    ranges[2 * i + 1] = {packed_start, packed_start + copy.packed_bytes,
                         copy.params.pack != 0};
    reads[i] = copy.params.pack ? logical : packed;
    writes[i] = copy.params.pack ? packed : logical;
  }
  // The original dispatches have serial semantics. In-place aliases and
  // overlapping writes retain that ordering rather than racing in one grid.
  if (HasAliasedWrites(ranges, 2 * count))
    return false;

  [encoder useResources:reads count:count usage:MTLResourceUsageRead];
  [encoder useResources:writes count:count usage:MTLResourceUsageWrite];
  [encoder setComputePipelineState:pipeline];
  [encoder setBytes:entries.data() length:count * sizeof(entries[0]) atIndex:0];
  const NSUInteger lanes = pipeline.threadExecutionWidth;
  [encoder dispatchThreadgroups:MTLSizeMake((size_t(width) + lanes - 1) / lanes,
                                           count, 1)
          threadsPerThreadgroup:MTLSizeMake(lanes, 1, 1)];
  return true;
}

size_t EncodeSharedCopies(id<MTLCommandBuffer> commands, MetalDevice &device,
                        const std::vector<SharedCopy> &copies) {
  if (copies.empty())
    return 0;
  size_t dispatches = 0;
  id<MTLComputePipelineState> serial = nil;
  bool serial_selected = false;
  id<MTLComputePipelineState> batch = copies.size() >= 4 ? device.BatchCopyPipeline() : nil;
  id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
  if (!encoder) {
    throw std::runtime_error(
        "Metal could not encode ML Drift shared tensor transfers");
  }
  for (size_t start = 0; start < copies.size();) {
    size_t end = start + 1;
    if (@available(macOS 13.0, iOS 16.0, tvOS 16.0, *)) {
      if (batch) {
        uint32_t min_count = copies[start].params.count;
        uint32_t max_count = min_count;
        while (end < copies.size() && end - start < kMaxBatchCopies) {
          const uint32_t next = copies[end].params.count;
          const auto lo = std::min(min_count, next);
          const auto hi = std::max(max_count, next);
          if (hi > uint64_t(lo) * 2)
            break;
          min_count = lo;
          max_count = hi;
          ++end;
        }
        if (end - start >= 4 &&
            EncodeSharedBatch(encoder, batch, copies.data() + start,
                              end - start, max_count)) {
          ++dispatches;
          serial_selected = false;
          start = end;
          continue;
        }
      }
    }
    if (!serial)
      serial = device.SharedCopyPipeline();
    if (!serial_selected) {
      [encoder setComputePipelineState:serial];
      serial_selected = true;
    }
    const NSUInteger lanes = serial.threadExecutionWidth;
    dispatches += end - start;
    for (; start < end; ++start) {
      const auto &copy = copies[start];
      [encoder setBuffer:copy.logical->buffer offset:0 atIndex:0];
      [encoder setBuffer:copy.packed.handle offset:copy.packed.offset atIndex:1];
      [encoder setBytes:&copy.params length:sizeof(copy.params) atIndex:2];
      [encoder dispatchThreadgroups:MTLSizeMake(
                                        (size_t(copy.params.count) + lanes - 1) /
                                            lanes,
                                        1, 1)
              threadsPerThreadgroup:MTLSizeMake(lanes, 1, 1)];
    }
  }
  [encoder endEncoding];
  return dispatches;
}

struct MetalUpload {
  id<MTLBuffer> source;
  id<MTLBuffer> destination;
  size_t offset;
  size_t bytes;
};

struct ImportedInput {
  id<MTLBuffer> buffer;
  size_t offset;
};

// Metal only accepts complete pages. Import a window wholly inside the
// loader-certified extent and retain the buffer until command completion.
std::optional<ImportedInput> ImportFlatInput(
    id<MTLDevice> device, const NxrtDriftInputMapping &mapping, const void *input,
    size_t bytes) {
  const size_t page = getpagesize();
  const uintptr_t base = reinterpret_cast<uintptr_t>(mapping.base);
  const uintptr_t data = reinterpret_cast<uintptr_t>(input);
  if (base % page != 0 || data < base || data % 16 != 0)
    return std::nullopt;
  const size_t offset = data - base;
  const size_t complete_bytes = mapping.bytes / page * page;
  if (offset > complete_bytes || bytes > complete_bytes - offset)
    return std::nullopt;
  const size_t page_start = offset / page * page;
  const size_t end = offset + bytes;
  const size_t page_end = end + (page - end % page) % page;
  const auto *start = static_cast<const uint8_t *>(mapping.base) + page_start;
  id<MTLBuffer> borrowed =
      [device newBufferWithBytesNoCopy:const_cast<uint8_t *>(start)
                               length:page_end - page_start
                              options:MTLResourceStorageModeShared
                          deallocator:nil];
  if (!borrowed) return std::nullopt;
  return ImportedInput{borrowed, offset - page_start};
}

// Restore the graph's own descriptor before the borrowed mapping expires.
// A failed rebind leaves the graph unusable instead of reusing stale arguments.
struct ScopedInputBinding {
  ScopedInputBinding(ml_drift::metal::InferenceContext &inference, bool &valid)
      : inference(inference), valid(valid) {}

  ml_drift::metal::InferenceContext &inference;
  bool &valid;
  ml_drift::ValueId id{};
  ml_drift::metal::MetalSpatialTensor *idle = nullptr;
  ml_drift::metal::MetalSpatialTensor borrowed;

  absl::Status Restore() {
    if (!idle) return absl::OkStatus();
    auto *previous = idle;
    idle = nullptr;
    auto status = inference.SetTensor(id, previous);
    if (!status.ok()) valid = false;
    return status;
  }

  ~ScopedInputBinding() {
    (void)Restore();
  }
};

constexpr size_t kMinStagedBytes = 64 * 1024;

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
      if (MetalTimingEnabled()) {
        timing_graph_nodes_ = model.nodes.size();
        if (!model.nodes.empty()) {
          const auto &first = model.nodes.front();
          timing_first_op_ = first.op_name.empty() ? first.name : first.op_name;
          const auto &last = model.nodes.back();
          timing_last_op_ = last.op_name.empty() ? last.name : last.op_name;
        }
      }
      auto compile_options = options;
      if (device_->device.hasUnifiedMemory && model.subgraphs.empty()) {
        for (const auto &[id, ref] : model.input_ids_and_refs) {
          const auto found = model.tensors.find(id);
          if (found == model.tensors.end()) continue;
          const auto &descriptor = found->second;
          const auto shape = descriptor.GetBHWDCShape();
          if (descriptor.GetDataType() != ml_drift::DataType::kInt32 ||
              descriptor.GetStorageType() != ml_drift::TensorStorageType::kBuffer ||
              shape.b != 1 || shape.h != 1 || shape.w != 1 || shape.d != 1 ||
              shape.c <= 0 || shape.c % 4 != 0 ||
              size_t(shape.c) * sizeof(uint32_t) < kMinStagedBytes)
            continue;
          const auto writes_input = [id](const auto &node) {
            return std::find(node.outputs.begin(), node.outputs.end(), id) !=
                   node.outputs.end();
          };
          const auto exposes_input = [id, ref](const auto &output) {
            return output.first == id || output.second == ref;
          };
          if (std::any_of(model.nodes.begin(), model.nodes.end(), writes_input) ||
              std::any_of(model.output_ids_and_refs.begin(),
                          model.output_ids_and_refs.end(), exposes_input))
            continue;
          compile_options.external_mutable_tensors.emplace(id, descriptor);
        }
      }
      Check("Compile ML Drift Metal graph",
            inference_.InitFromGpuModel(compile_options, &model, &environment_));
      for (const auto &[id, descriptor] : compile_options.external_mutable_tensors) {
        auto idle = std::make_unique<ml_drift::metal::MetalSpatialTensor>();
        Check("Create idle ML Drift Metal input",
              ml_drift::metal::CreateTensorSharedBuffer(nil, descriptor, idle.get()));
        Check("Install idle ML Drift Metal input", inference_.SetTensor(id, idle.get()));
        external_inputs_.emplace(id, std::move(idle));
      }
    }
  }

  void Run(const std::vector<TensorPort>& input_ports,
           const std::vector<TensorPort>& output_ports,
           const std::vector<ml_drift::ValueId> &input_ids,
           const std::vector<ml_drift::ValueId> &output_ids,
           const void *const *inputs, void *const *outputs) override {
    RunMapped(input_ports, output_ports, input_ids, output_ids, inputs, outputs,
              {});
  }

  bool SupportsSharedBatch() const override { return true; }

  bool RunSharedBatch(std::span<const SharedGraphRun> runs) override {
    @autoreleasepool {
      if (runs.empty()) return true;
      struct PreparedRun {
        MetalBackend *backend;
        std::vector<SharedCopy> inputs;
        std::vector<SharedCopy> outputs;
      };
      std::vector<PreparedRun> prepared;
      prepared.reserve(runs.size());

      // Resolve all bindings before encoding. An ineligible graph leaves the
      // logical buffers untouched so the caller can execute the serial path.
      for (const auto &run : runs) {
        auto *graph = dynamic_cast<MetalBackend *>(run.backend);
        if (!graph || graph->device_.get() != device_.get()) return false;
        if (!graph->bindings_valid_)
          throw std::runtime_error(
              "ML Drift Metal input binding is invalid; recreate the graph");
        if (run.inputs.size() != run.input_ids.size() ||
            run.inputs.size() != run.input_ports.size() ||
            run.outputs.size() != run.output_ids.size() ||
            run.outputs.size() != run.output_ports.size()) {
          throw std::invalid_argument(
              "ML Drift Metal ordered batch requires one buffer per executable port");
        }

        auto &entry = prepared.emplace_back(PreparedRun{graph, {}, {}});
        const auto bind = [&](auto ids, auto ports, auto buffers, bool pack,
                              std::vector<SharedCopy> &copies) {
          copies.reserve(ids.size());
          for (size_t i = 0; i < ids.size(); ++i) {
            auto shared = std::dynamic_pointer_cast<MetalSharedTensor>(buffers[i]);
            if (!shared || shared->device.get() != device_.get()) return false;
            if (pack) {
              auto external = graph->external_inputs_.find(ids[i]);
              if (external != graph->external_inputs_.end()) {
                // Use stable graph-owned storage even if this executable
                // appears again with different logical buffers.
                graph->EnsureOwnedInput(ids[i], *external->second, ports[i],
                                        shared->buffer.length);
              }
            }
            auto *tensor = graph->inference_.GetTensor(ids[i]);
            if (!tensor ||
                tensor->GetStorageType() != ml_drift::TensorStorageType::kBuffer ||
                tensor->GetDataType() != ports[i].dtype ||
                tensor->GetDescriptor().GetBHWCShape() != ports[i].shape)
              return false;
            copies.push_back(PrepareSharedCopy(std::move(shared), *device_,
                                               tensor, ports[i], pack));
          }
          return true;
        };
        if (!bind(run.input_ids, run.input_ports, run.inputs, true, entry.inputs) ||
            !bind(run.output_ids, run.output_ports, run.outputs, false, entry.outputs))
          return false;
      }

      id<MTLCommandBuffer> commands = [device_->queue commandBuffer];
      if (!commands)
        throw std::runtime_error(
            "Metal could not create an ordered batch command buffer");
      for (const auto &entry : prepared) {
        EncodeSharedCopies(commands, *device_, entry.inputs);
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        if (!encoder)
          throw std::runtime_error(
              "Metal could not encode an ordered Drift batch graph");
        entry.backend->inference_.EncodeWithEncoder(encoder);
        [encoder endEncoding];
        // Serial encoders and tracked buffers order these writes before the
        // next graph's input packs, including reuse of graph-owned storage.
        EncodeSharedCopies(commands, *device_, entry.outputs);
      }
      [commands commit];
      [commands waitUntilCompleted];
      if (commands.status != MTLCommandBufferStatusCompleted) {
        const char *detail = commands.error.localizedDescription.UTF8String;
        throw std::runtime_error(
            std::string("Execute ML Drift Metal ordered batch: ") +
            (detail ? detail : "command did not complete"));
      }
      for (const auto &entry : prepared) {
        for (const auto &copy : entry.inputs)
          copy.logical->reads.fetch_add(1, std::memory_order_relaxed);
        for (const auto &copy : entry.outputs)
          copy.logical->writes.fetch_add(1, std::memory_order_relaxed);
      }
      if (MetalTimingEnabled())
        std::fprintf(stderr, "drift-metal-batch commands=%zu submissions=1\n",
                     runs.size());
      return true;
    }
  }

  void *WritableInput(const TensorPort &port, ml_drift::ValueId id,
                      size_t bytes) override {
    @autoreleasepool {
      if (!bindings_valid_)
        throw std::runtime_error("ML Drift Metal input binding is invalid; recreate the graph");
      const auto found = external_inputs_.find(id);
      if (found == external_inputs_.end() || bytes < kMinStagedBytes)
        return nullptr;
      auto target = EnsureOwnedInput(id, *found->second, port, bytes);
      return static_cast<uint8_t *>(target.handle.contents) + target.offset;
    }
  }

  void RunMapped(const std::vector<TensorPort> &input_ports,
                 const std::vector<TensorPort> &output_ports,
                 const std::vector<ml_drift::ValueId> &input_ids,
                 const std::vector<ml_drift::ValueId> &output_ids,
                 const void *const *inputs, void *const *outputs,
                 std::span<const NxrtDriftInputMapping> mappings) override {
    @autoreleasepool {
      if (!bindings_valid_)
        throw std::runtime_error("ML Drift Metal input binding is invalid; recreate the graph");
      const bool trace = MetalTimingEnabled();
      using Clock = std::chrono::steady_clock;
      const auto begin = trace ? Clock::now() : Clock::time_point{};
      std::vector<MetalUpload> uploads;
      size_t mapped_inputs = 0;
      size_t filled_inputs = 0;
      std::vector<SharedCopy> shared_inputs, shared_outputs;
      std::vector<bool> has_shared_output(output_ids.size(), false);
      std::vector<bool> has_staged_output(output_ids.size(), false);
      std::vector<std::optional<ml_drift::metal::GPUResourcesWithValue::BufferParameter>>
          flat_outputs(output_ids.size());
      std::vector<std::unique_ptr<ScopedInputBinding>> borrowed_inputs;
      borrowed_inputs.reserve(mappings.size());
      output_staging_.resize(output_ids.size());
      input_staging_.resize(input_ids.size());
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
        const size_t bytes =
            size_t(output_ports[i].shape.DimensionsProduct()) * sizeof(uint32_t);
        auto *tensor = inference_.GetTensor(output_ids[i]);
        if (bytes >= kMinStagedBytes && tensor &&
            tensor->GetDataType() == output_ports[i].dtype &&
            tensor->GetStorageType() == ml_drift::TensorStorageType::kBuffer) {
          flat_outputs[i] = FlatSharedBuffer(*tensor, output_ports[i], bytes);
          if (flat_outputs[i]) continue;
          auto &staging = output_staging_[i];
          EnsureStaging(bytes, staging);
          if (staging) {
            shared_outputs.push_back(PrepareSharedCopy(
                staging, *device_, tensor, output_ports[i], false));
            has_staged_output[i] = true;
          }
        }
      }
      auto next_mapping = mappings.begin();
      for (size_t i = 0; i < input_ids.size(); ++i) {
        const auto& port = input_ports[i];
        const auto *mapping =
            next_mapping != mappings.end() && next_mapping->input_index == i
                ? &*next_mapping++
                : nullptr;
        const size_t bytes = size_t(port.shape.DimensionsProduct()) * sizeof(uint32_t);
        if (auto external = external_inputs_.find(input_ids[i]);
            external != external_inputs_.end()) {
          auto &idle = *external->second;
          auto descriptor = idle.GetDescriptor();
          if (mapping) {
            if (auto imported = ImportFlatInput(device_->device, *mapping, inputs[i], bytes)) {
              auto &binding = *borrowed_inputs.emplace_back(
                  std::make_unique<ScopedInputBinding>(inference_, bindings_valid_));
              Check("Create borrowed ML Drift Metal input",
                    ml_drift::metal::CreateTensorSharedBuffer(
                        imported->buffer, descriptor, &binding.borrowed, imported->offset));
              binding.id = input_ids[i];
              binding.idle = &idle;
              Check("Bind borrowed ML Drift Metal input",
                    inference_.SetTensor(binding.id, &binding.borrowed));
              ++mapped_inputs;
              continue;
            }
          }
          EnsureOwnedInput(input_ids[i], idle, port, bytes);
        }
        auto *tensor = inference_.GetTensor(input_ids[i]);
        if (!tensor) {
          throw std::runtime_error(
              "ML Drift Metal has no allocated tensor for an input");
        }
        // An immutable host import may alias a larger registered allocation.
        // If it could not be borrowed directly, upload exactly this port.
        if (auto shared = mapping ? nullptr : LookupSharedTensor(inputs[i])) {
          shared_inputs.push_back(PrepareSharedCopy(std::move(shared), *device_,
                                                    tensor, port, true));
          continue;
        }
        // Copy a large host input once into reusable shared storage. The
        // same GPU pack operation used for shared Session inputs converts
        // the logical layout into the allocated inference tensor.
        if (bytes >= kMinStagedBytes &&
            tensor->GetStorageType() == ml_drift::TensorStorageType::kBuffer &&
            tensor->GetDataType() == port.dtype &&
            tensor->GetDescriptor().GetBHWCShape() == port.shape &&
            (port.dtype == ml_drift::DataType::kFloat32 ||
             port.dtype == ml_drift::DataType::kInt32)) {
          if (auto target = FlatSharedBuffer(*tensor, port, bytes)) {
            auto *storage = static_cast<uint8_t *>(target->handle.contents) +
                            target->offset;
            if (storage == inputs[i])
              ++filled_inputs;
            else
              std::memcpy(storage, inputs[i], bytes);
            continue;
          }
          auto &staging = input_staging_[i];
          EnsureStaging(bytes, staging);
          if (staging) {
            std::memcpy(staging->Data(), inputs[i], bytes);
            shared_inputs.push_back(PrepareSharedCopy(staging, *device_, tensor, port, true));
            continue;
          }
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
      const auto input_copy_dispatches =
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
      const auto output_copy_dispatches =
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
      for (auto &binding : borrowed_inputs) {
        Check("Restore ML Drift Metal input after borrowed run", binding->Restore());
      }
      for (const auto &copy : shared_inputs)
        copy.logical->reads.fetch_add(1, std::memory_order_relaxed);
      for (const auto &copy : shared_outputs)
        copy.logical->writes.fetch_add(1, std::memory_order_relaxed);
      for (size_t i = 0; i < output_ids.size(); ++i) {
        if (has_shared_output[i])
          continue;
        if (const auto &flat = flat_outputs[i]) {
          const auto *source = static_cast<const uint8_t *>(flat->handle.contents) + flat->offset;
          const size_t bytes =
              size_t(output_ports[i].shape.DimensionsProduct()) * sizeof(uint32_t);
          std::memcpy(outputs[i], source, bytes);
          continue;
        }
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
                     "wait_ms=%.3f gpu_ms=%.3f read_ms=%.3f "
                     "in_copies=%zu/%zu out_copies=%zu/%zu mapped_inputs=%zu filled_inputs=%zu "
                     "graph_nodes=%zu first_op=%s last_op=%s\n",
                     input_ids.size(), output_ids.size(),
                     milliseconds(encoded - begin),
                     milliseconds(complete - encoded),
                     (commands.GPUEndTime - commands.GPUStartTime) * 1000.0,
                     milliseconds(Clock::now() - complete),
                     input_copy_dispatches, shared_inputs.size(),
                     output_copy_dispatches, shared_outputs.size(),
                     mapped_inputs, filled_inputs,
                     timing_graph_nodes_, timing_first_op_.c_str(), timing_last_op_.c_str());
      }
    }
  }

private:
  auto EnsureOwnedInput(ml_drift::ValueId input_id,
                        ml_drift::metal::MetalSpatialTensor &idle,
                        const TensorPort &port, size_t bytes)
      -> ml_drift::metal::GPUResourcesWithValue::BufferParameter {
    if (auto target = FlatSharedBuffer(idle, port, bytes)) return *target;
    id<MTLBuffer> buffer = [device_->device newBufferWithLength:bytes
                                                options:MTLResourceStorageModeShared];
    if (!buffer || !buffer.contents)
      throw std::runtime_error("Metal could not allocate a flat ML Drift input buffer");
    const auto descriptor = idle.GetDescriptor();
    Check("Create owned ML Drift Metal input",
          ml_drift::metal::CreateTensorSharedBuffer(buffer, descriptor, &idle));
    bindings_valid_ = false;
    Check("Bind owned ML Drift Metal input", inference_.SetTensor(input_id, &idle));
    auto target = FlatSharedBuffer(idle, port, bytes);
    if (!target)
      throw std::runtime_error("Owned ML Drift Metal input disagrees with its flat buffer port");
    bindings_valid_ = true;
    return *target;
  }

  void EnsureStaging(size_t bytes, std::shared_ptr<MetalSharedTensor> &staging) {
    if (staging && staging->buffer.length == bytes) return;
    staging.reset();
    id<MTLBuffer> buffer =
        [device_->device newBufferWithLength:bytes
                                     options:MTLResourceStorageModeShared];
    if (buffer && buffer.contents)
      staging = std::make_shared<MetalSharedTensor>(device_, buffer);
  }

  std::shared_ptr<MetalDevice> device_;
  ml_drift::metal::Environment environment_;
  std::unordered_map<ml_drift::ValueId,
                     std::unique_ptr<ml_drift::metal::MetalSpatialTensor>> external_inputs_;
  ml_drift::metal::InferenceContext inference_;
  bool bindings_valid_ = true;
  size_t timing_graph_nodes_ = 0;
  std::string timing_first_op_, timing_last_op_;
  std::vector<std::shared_ptr<MetalSharedTensor>> input_staging_;
  std::vector<std::shared_ptr<MetalSharedTensor>> output_staging_;
};

} // namespace

std::unique_ptr<Backend> CreateBackend() {
  @autoreleasepool {
    return std::make_unique<MetalBackend>();
  }
}

} // namespace nxrt_drift

namespace nxrt_drift_ffi {
const char *BackendName() { return "metal"; }
}
