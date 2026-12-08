#include "drift_backend.h"

#include "backend_internal.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <sys/mman.h>
#include <unistd.h>

#include "ml_drift/metal/environment.h"
#include "ml_drift/metal/compute_task.h"
#include "ml_drift/metal/gpu_object.h"
#include "ml_drift/metal/inference_context.h"
#include "ml_drift/metal/metal_spatial_tensor.h"

namespace nxrt_drift {
namespace {

bool MetalTimingEnabled() {
  static const bool enabled = std::getenv("NXRT_DRIFT_METAL_TIMING") != nullptr;
  return enabled;
}

bool MetalMemoryEnabled() {
  static const bool enabled = std::getenv("NXRT_DRIFT_METAL_MEMORY") != nullptr;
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

struct BorrowedMetalInput {
  ml_drift::ValueId value_id;
  id<MTLBuffer> buffer;
  std::unique_ptr<ml_drift::metal::MetalSpatialTensor> tensor;
  size_t bytes;
  bool zero_copy;
};

std::atomic<uint64_t> borrowed_zero_copy_total{0};
std::atomic<uint64_t> borrowed_direct_compiles{0};

// InferenceContext creates full-sized temporary external tensors while
// compiling. Direct ComputeTasks bind borrowed inputs only for each invocation.
class DirectMetalGraph {
public:
  DirectMetalGraph(const ml_drift::CreateGpuModelInfo &options,
                   ml_drift::GpuModel &model,
                   ml_drift::metal::Environment &environment)
      : environment_(environment) {
    for (const auto &[id, descriptor] : model.tensors) {
      auto tensor = std::make_unique<ml_drift::metal::MetalSpatialTensor>();
      if (options.external_mutable_tensors.contains(id)) {
        Check("Create unbound ML Drift Metal input",
              ml_drift::metal::CreateTensorSharedBuffer(nil, descriptor, tensor.get()));
      } else {
        Check("Allocate ML Drift Metal operation tensor",
              ml_drift::metal::CreateTensor(environment.device(), descriptor, tensor.get()));
      }
      current_.emplace(id, tensor.get());
      tensors_.emplace(id, std::move(tensor));
    }
    nodes_.reserve(model.nodes.size());
    for (auto &source : model.nodes) {
      nodes_.emplace_back();
      auto &node = nodes_.back();
      node.inputs = source.inputs;
      node.outputs = source.outputs;
      node.task.Init(std::move(source.gpu_operation), options.hints.use_metal_argument_buffers);
      Check("Compile direct ML Drift Metal operation", node.task.Compile(&environment_));
      for (size_t i = 0; i < node.inputs.size(); ++i)
        Check("Bind direct ML Drift Metal input", node.task.SetSrcTensor(GetTensor(node.inputs[i]), i));
      for (size_t i = 0; i < node.outputs.size(); ++i)
        Check("Bind direct ML Drift Metal output", node.task.SetDstTensor(GetTensor(node.outputs[i]), i));
      Check("Initialize direct ML Drift Metal parameters", node.task.UpdateParams());
      Check("Tune direct ML Drift Metal operation",
            node.task.Tune(ml_drift::TuningType::kFast, &environment_));
    }
  }

  ml_drift::metal::MetalSpatialTensor *GetTensor(ml_drift::ValueId id) {
    const auto found = current_.find(id);
    return found == current_.end() ? nullptr : found->second;
  }

  absl::Status SetTensor(ml_drift::ValueId id, ml_drift::metal::MetalSpatialTensor *tensor) {
    const auto found = current_.find(id);
    if (found == current_.end() || !tensor)
      return absl::InvalidArgumentError("direct Metal operation has no matching external tensor");
    for (auto &node : nodes_) {
      for (size_t i = 0; i < node.inputs.size(); ++i) {
        if (node.inputs[i] == id) {
          const auto status = node.task.SetSrcTensor(tensor, i);
          if (!status.ok()) return status;
        }
      }
    }
    found->second = tensor;
    return absl::OkStatus();
  }

  void EncodeWithEncoder(id<MTLComputeCommandEncoder> encoder) {
    for (auto &node : nodes_) node.task.Encode(encoder);
  }

  template <typename Tensor>
  absl::Status GetOutputTensor(ml_drift::ValueId id, Tensor *result) {
    auto *tensor = GetTensor(id);
    if (!tensor)
      return absl::InvalidArgumentError("direct Metal operation has no matching output tensor");
    ml_drift::TensorDescriptor descriptor;
    const auto status = tensor->ToDescriptor(&descriptor, environment_.device());
    if (!status.ok()) return status;
    result->id = id;
    descriptor.DownloadData(result);
    return absl::OkStatus();
  }

private:
  struct Node {
    std::vector<ml_drift::ValueId> inputs, outputs;
    ml_drift::metal::ComputeTask task;
  };
  ml_drift::metal::Environment &environment_;
  std::unordered_map<ml_drift::ValueId,
                     std::unique_ptr<ml_drift::metal::MetalSpatialTensor>> tensors_;
  std::unordered_map<ml_drift::ValueId, ml_drift::metal::MetalSpatialTensor *> current_;
  std::vector<Node> nodes_;
};

class MetalGraph {
public:
  absl::Status InitFromGpuModel(const ml_drift::CreateGpuModelInfo &options,
                                ml_drift::GpuModel *model,
                                ml_drift::metal::Environment *environment) {
    if (CanRunDirect(options, *model)) {
      direct_ = std::make_unique<DirectMetalGraph>(options, *model, *environment);
      borrowed_direct_compiles.fetch_add(1, std::memory_order_relaxed);
      return absl::OkStatus();
    }
    for (const auto &[id, descriptor] : options.external_mutable_tensors) {
      if (descriptor.GetMemorySizeInBytes() > 64 * 1024) {
        return absl::FailedPreconditionError(
            "ML Drift cannot compile this graph without a packed-input-sized temporary buffer; "
            "use a direct packed GPU graph or reduce the input size");
      }
    }
    managed_ = std::make_unique<ml_drift::metal::InferenceContext>();
    return managed_->InitFromGpuModel(options, model, environment);
  }

  ml_drift::metal::MetalSpatialTensor *GetTensor(ml_drift::ValueId id) {
    return direct_ ? direct_->GetTensor(id) : managed_->GetTensor(id);
  }

  absl::Status SetTensor(ml_drift::ValueId id, ml_drift::metal::MetalSpatialTensor *tensor) {
    return direct_ ? direct_->SetTensor(id, tensor) : managed_->SetTensor(id, tensor);
  }

  void EncodeWithEncoder(id<MTLComputeCommandEncoder> encoder) {
    if (direct_) direct_->EncodeWithEncoder(encoder);
    else managed_->EncodeWithEncoder(encoder);
  }

  template <typename Tensor>
  absl::Status GetOutputTensor(ml_drift::ValueId id, Tensor *result) {
    return direct_ ? direct_->GetOutputTensor(id, result) : managed_->GetOutputTensor(id, result);
  }

private:
  static bool CanRunDirect(const ml_drift::CreateGpuModelInfo &options,
                           const ml_drift::GpuModel &model) {
    if (options.external_mutable_tensors.empty() || !options.external_immutable_tensors.empty() ||
        model.nodes.empty() || !model.const_tensors.empty() || !model.subgraphs.empty())
      return false;
    std::unordered_set<ml_drift::ValueId> inputs, outputs, used, available, produced;
    for (const auto &[id, ref] : model.input_ids_and_refs) inputs.insert(id);
    for (const auto &[id, ref] : model.output_ids_and_refs) outputs.insert(id);
    available = inputs;
    for (const auto &node : model.nodes) {
      if (!node.gpu_operation || !node.optional_tag.empty() || !node.subgraph_id.empty())
        return false;
      for (const auto id : node.inputs) {
        if (!available.contains(id) || !model.tensors.contains(id)) return false;
        used.insert(id);
      }
      for (const auto id : node.outputs) {
        if (available.contains(id) || !model.tensors.contains(id)) return false;
        available.insert(id);
        produced.insert(id);
        used.insert(id);
      }
    }
    if (used.size() != model.tensors.size() || inputs.size() != model.input_ids_and_refs.size() ||
        outputs.size() != model.output_ids_and_refs.size())
      return false;
    for (const auto &[id, descriptor] : options.external_mutable_tensors) {
      if (!inputs.contains(id) || outputs.contains(id) || produced.contains(id) ||
          !used.contains(id)) return false;
      const auto &actual = model.tensors.at(id);
      if (descriptor.GetStorageType() != actual.GetStorageType() ||
          descriptor.GetDataType() != actual.GetDataType() ||
          descriptor.GetLayout() != actual.GetLayout() ||
          descriptor.GetBHWCShape() != actual.GetBHWCShape() ||
          descriptor.GetMemorySizeInBytes() != actual.GetMemorySizeInBytes())
        return false;
    }
    for (const auto id : outputs)
      if (!available.contains(id)) return false;
    return true;
  }

  std::unique_ptr<DirectMetalGraph> direct_;
  std::unique_ptr<ml_drift::metal::InferenceContext> managed_;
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

  bool ConfigureBorrowedHostInput(ml_drift::CreateGpuModelInfo &options,
                                  ml_drift::ValueId id,
                                  const ml_drift::TensorDescriptor &descriptor) override {
    const auto shape = descriptor.GetBHWCShape();
    if (descriptor.GetStorageType() != ml_drift::TensorStorageType::kBuffer ||
        descriptor.GetDataType() != ml_drift::DataType::kInt32 ||
        shape.b != 1 || shape.h != 1 || shape.w != 1) {
      throw std::runtime_error(
          "ML Drift packed input must be a flat INT32 buffer; cannot bind it without copying");
    }
    if (!device_->device.hasUnifiedMemory &&
        descriptor.GetMemorySizeInBytes() > 64 * 1024) {
      throw std::runtime_error(
          "ML Drift cannot bind a large packed bank without a copy on this Metal device; "
          "use a unified-memory device or reduce the bank size");
    }
    options.external_mutable_tensors[id] = descriptor;
    return true;
  }

  void Compile(const ml_drift::CreateGpuModelInfo &options,
               ml_drift::GpuModel &model) override {
    @autoreleasepool {
      const bool memory = MetalMemoryEnabled();
      const uint64_t before = memory ? device_->device.currentAllocatedSize : 0;
      if (MetalTimingEnabled() || memory) {
        timing_graph_nodes_ = model.nodes.size();
        if (!model.nodes.empty()) {
          const auto &first = model.nodes.front();
          timing_first_op_ = first.op_name.empty() ? first.name : first.op_name;
          const auto &last = model.nodes.back();
          timing_last_op_ = last.op_name.empty() ? last.name : last.op_name;
        }
      }
      Check("Compile ML Drift Metal graph",
            inference_->InitFromGpuModel(options, &model, &environment_));
      for (const auto &[id, descriptor] : options.external_mutable_tensors) {
        auto idle = std::make_unique<ml_drift::metal::MetalSpatialTensor>();
        Check("Create idle ML Drift Metal external tensor",
              ml_drift::metal::CreateTensorSharedBuffer(nil, descriptor, idle.get()));
        Check("Detach idle ML Drift Metal external tensor",
              inference_->SetTensor(id, idle.get()));
        borrowed_descriptors_.emplace(id, descriptor);
        borrowed_idle_.emplace(id, std::move(idle));
      }
      if (memory) {
        std::fprintf(stderr,
                     "drift-metal-memory phase=compile graph=%p nodes=%zu first_op=%s "
                     "last_op=%s device_allocated_before=%llu device_allocated_after=%llu\n",
                     static_cast<void *>(this), timing_graph_nodes_,
                     timing_first_op_.c_str(), timing_last_op_.c_str(),
                     static_cast<unsigned long long>(before),
                     static_cast<unsigned long long>(device_->device.currentAllocatedSize));
      }
    }
  }

  void Run(const std::vector<TensorPort>& input_ports,
           const std::vector<TensorPort>& output_ports,
           const std::vector<ml_drift::ValueId> &input_ids,
           const std::vector<ml_drift::ValueId> &output_ids,
           const void *const *inputs, void *const *outputs) override {
    @autoreleasepool {
      if (!inference_) {
        throw std::runtime_error(
            "ML Drift Metal graph was invalidated after a failed external binding; recreate the Session");
      }
      std::vector<BorrowedMetalInput> borrowed;
      try {
      const bool trace = MetalTimingEnabled();
      const bool memory = MetalMemoryEnabled();
      const uint64_t allocated_before = memory ? device_->device.currentAllocatedSize : 0;
      uint64_t host_to_shared_bytes = 0;
      uint64_t shared_to_host_bytes = 0;
      uint64_t descriptor_input_bytes = 0;
      uint64_t borrowed_zero_copy_bytes = 0;
      using Clock = std::chrono::steady_clock;
      const auto begin = trace ? Clock::now() : Clock::time_point{};
      std::vector<MetalUpload> uploads;
      std::vector<SharedCopy> shared_inputs, shared_outputs;
      std::vector<bool> has_shared_output(output_ids.size(), false);
      std::vector<bool> has_staged_output(output_ids.size(), false);
      constexpr size_t min_staged_bytes = 64 * 1024;
      output_staging_.resize(output_ids.size());
      input_staging_.resize(input_ids.size());
      for (size_t i = 0; i < output_ids.size(); ++i) {
        if (auto shared = LookupSharedTensor(outputs[i])) {
          shared_outputs.push_back(PrepareSharedCopy(
              std::move(shared), *device_, inference_->GetTensor(output_ids[i]),
              output_ports[i], false));
          has_shared_output[i] = true;
          continue;
        }
        // Large slice-major outputs otherwise require a scalar CPU unpack.
        // Read back a contiguous logical tensor through reusable staging.
        const size_t bytes =
            size_t(output_ports[i].shape.DimensionsProduct()) * sizeof(uint32_t);
        auto *tensor = inference_->GetTensor(output_ids[i]);
        if (bytes >= min_staged_bytes && tensor &&
            tensor->GetStorageType() == ml_drift::TensorStorageType::kBuffer) {
          auto &staging = output_staging_[i];
          EnsureStaging(bytes, staging);
          if (staging) {
            shared_outputs.push_back(PrepareSharedCopy(
                staging, *device_, tensor, output_ports[i], false));
            has_staged_output[i] = true;
          }
        }
      }
      for (size_t i = 0; i < input_ids.size(); ++i) {
        const auto& port = input_ports[i];
        if (port.borrowed_host_input) {
          borrowed.push_back(BorrowHostInput(input_ids[i], port, inputs[i]));
          auto &binding = borrowed.back();
          Check("Bind ML Drift Metal packed input",
                inference_->SetTensor(binding.value_id, binding.tensor.get()));
          if (memory) {
            const uint64_t bytes = uint64_t(port.shape.DimensionsProduct()) * sizeof(uint32_t);
            if (binding.zero_copy) borrowed_zero_copy_bytes += bytes;
            else host_to_shared_bytes += bytes;
          }
          continue;
        }
        auto *tensor = inference_->GetTensor(input_ids[i]);
        if (!tensor) {
          throw std::runtime_error(
              "ML Drift Metal has no allocated tensor for an input");
        }
        if (auto shared = LookupSharedTensor(inputs[i])) {
          shared_inputs.push_back(PrepareSharedCopy(std::move(shared), *device_,
                                                    tensor, port, true));
          continue;
        }
        // Copy a large host input once into reusable shared storage. The
        // same GPU pack operation used for shared Session inputs converts
        // the logical layout into the allocated inference tensor.
        const size_t bytes = size_t(port.shape.DimensionsProduct()) * sizeof(uint32_t);
        if (bytes >= min_staged_bytes &&
            tensor->GetStorageType() == ml_drift::TensorStorageType::kBuffer &&
            tensor->GetDataType() == port.dtype &&
            tensor->GetDescriptor().GetBHWCShape() == port.shape &&
            (port.dtype == ml_drift::DataType::kFloat32 ||
             port.dtype == ml_drift::DataType::kInt32)) {
          auto &staging = input_staging_[i];
          EnsureStaging(bytes, staging);
          if (staging) {
            std::memcpy(staging->Data(), inputs[i], bytes);
            if (memory) host_to_shared_bytes += bytes;
            shared_inputs.push_back(PrepareSharedCopy(staging, *device_, tensor, port, true));
            continue;
          }
        }
        auto descriptor = tensor->GetDescriptor();
        if (memory) descriptor_input_bytes += bytes;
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
          if (memory) host_to_shared_bytes += packed.size();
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
          if (memory) host_to_shared_bytes += packed.size();
        }
      }
      const uint64_t allocated_after_bind = memory ? device_->device.currentAllocatedSize : 0;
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
      inference_->EncodeWithEncoder(inference_encoder);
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
          if (memory) shared_to_host_bytes += staging->buffer.length;
          continue;
        }
        Download(output_ports[i], outputs[i],
                 [&](auto* tensor) { return inference_->GetOutputTensor(output_ids[i], tensor); },
                 "Read ML Drift Metal output");
      }
      for (const auto &binding : borrowed) {
        if (binding.zero_copy)
          borrowed_zero_copy_total.fetch_add(binding.bytes, std::memory_order_relaxed);
      }
      if (trace) {
        const auto milliseconds = [](auto duration) {
          return std::chrono::duration<double, std::milli>(duration).count();
        };
        std::fprintf(stderr,
                     "drift-metal inputs=%zu outputs=%zu encode_ms=%.3f "
                     "wait_ms=%.3f gpu_ms=%.3f read_ms=%.3f "
                     "in_copies=%zu/%zu out_copies=%zu/%zu graph_nodes=%zu first_op=%s last_op=%s\n",
                     input_ids.size(), output_ids.size(),
                     milliseconds(encoded - begin),
                     milliseconds(complete - encoded),
                     (commands.GPUEndTime - commands.GPUStartTime) * 1000.0,
                     milliseconds(Clock::now() - complete),
                     input_copy_dispatches, shared_inputs.size(),
                     output_copy_dispatches, shared_outputs.size(),
                     timing_graph_nodes_, timing_first_op_.c_str(), timing_last_op_.c_str());
      }
      if (memory) {
        const auto report_ports = [&](const char *direction,
                                      const std::vector<TensorPort> &ports,
                                      const std::vector<ml_drift::ValueId> &ids) {
          for (size_t i = 0; i < ids.size(); ++i) {
            const auto *tensor = inference_->GetTensor(ids[i]);
            const auto &port = ports[i];
            const char *dtype = port.dtype == ml_drift::DataType::kFloat32
                                    ? "Float32"
                                    : port.dtype == ml_drift::DataType::kInt32 ? "Int32" : "other";
            std::fprintf(stderr,
                         "drift-metal-memory phase=port graph=%p direction=%s slot=%zu "
                         "physical_dtype=%s logical_bytes=%llu tensor_storage_bytes=%llu\n",
                         static_cast<void *>(this), direction, i, dtype,
                         static_cast<unsigned long long>(
                             uint64_t(port.shape.DimensionsProduct()) * sizeof(uint32_t)),
                         static_cast<unsigned long long>(
                             tensor ? tensor->GetMemorySizeInBytes() : 0));
          }
        };
        uint64_t input_copy_bytes = 0, output_copy_bytes = 0, blit_bytes = 0;
        uint64_t retained_staging_bytes = 0;
        for (const auto &copy : shared_inputs) input_copy_bytes += copy.packed_bytes;
        for (const auto &copy : shared_outputs) output_copy_bytes += copy.packed_bytes;
        for (const auto &upload : uploads) blit_bytes += upload.bytes;
        for (const auto &staging : input_staging_)
          if (staging) retained_staging_bytes += staging->buffer.length;
        for (const auto &staging : output_staging_)
          if (staging) retained_staging_bytes += staging->buffer.length;
        report_ports("input", input_ports, input_ids);
        report_ports("output", output_ports, output_ids);
        std::fprintf(stderr,
                     "drift-metal-memory phase=run graph=%p "
                     "device_allocated_before=%llu device_allocated_after_bind=%llu "
                     "device_allocated_after=%llu retained_staging_bytes=%llu "
                     "host_to_shared_memcpy_bytes=%llu shared_to_host_memcpy_bytes=%llu "
                     "descriptor_input_logical_bytes=%llu encoded_input_pack_bytes=%llu "
                     "encoded_output_unpack_bytes=%llu encoded_input_blit_bytes=%llu "
                     "borrowed_zero_copy_bytes=%llu\n",
                     static_cast<void *>(this),
                     static_cast<unsigned long long>(allocated_before),
                     static_cast<unsigned long long>(allocated_after_bind),
                     static_cast<unsigned long long>(device_->device.currentAllocatedSize),
                     static_cast<unsigned long long>(retained_staging_bytes),
                     static_cast<unsigned long long>(host_to_shared_bytes),
                     static_cast<unsigned long long>(shared_to_host_bytes),
                     static_cast<unsigned long long>(descriptor_input_bytes),
                     static_cast<unsigned long long>(input_copy_bytes),
                     static_cast<unsigned long long>(output_copy_bytes),
                     static_cast<unsigned long long>(blit_bytes),
                     static_cast<unsigned long long>(borrowed_zero_copy_bytes));
      }
      } catch (...) {
        const auto failure = std::current_exception();
        DetachBorrowed(borrowed);
        std::rethrow_exception(failure);
      }
      DetachBorrowed(borrowed);
    }
  }

private:
  BorrowedMetalInput BorrowHostInput(ml_drift::ValueId value_id, const TensorPort &port,
                                     const void *input) {
    const auto found = borrowed_descriptors_.find(value_id);
    if (found == borrowed_descriptors_.end() || !input) {
      throw std::runtime_error(
          "ML Drift Metal packed input has no external descriptor or host storage; bind a valid tensor");
    }
    const auto &descriptor = found->second;
    const size_t bytes = size_t(port.shape.DimensionsProduct()) * sizeof(uint32_t);
    const size_t storage = descriptor.GetMemorySizeInBytes();
    id<MTLBuffer> buffer = nil;
    size_t offset = 0;
    const long page = sysconf(_SC_PAGESIZE);
    if (device_->device.hasUnifiedMemory && page > 0 &&
        (page & (page - 1)) == 0 && bytes == storage &&
        reinterpret_cast<uintptr_t>(input) % 16 == 0) {
      const uintptr_t address = reinterpret_cast<uintptr_t>(input);
      const uintptr_t base = address & ~static_cast<uintptr_t>(page - 1);
      offset = address - base;
      if (bytes <= std::numeric_limits<size_t>::max() - offset - size_t(page - 1)) {
        const size_t length = (offset + bytes + size_t(page - 1)) & ~size_t(page - 1);
        std::vector<char> resident(length / size_t(page));
        if (length <= device_->device.maxBufferLength &&
            mincore(reinterpret_cast<void *>(base), length, resident.data()) == 0) {
          buffer = [device_->device newBufferWithBytesNoCopy:reinterpret_cast<void *>(base)
                                                      length:length
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
        }
      }
    }
    const bool zero_copy = buffer != nil;
    if (!buffer) {
      constexpr size_t max_small_copy = 64 * 1024;
      if (storage > max_small_copy) {
        throw std::runtime_error(
            "ML Drift Metal cannot bind this packed bank without a full copy; use a readable, "
            "16-byte-aligned page-mapped tensor whose byte count is a multiple of 16");
      }
      buffer = [device_->device newBufferWithLength:storage
                                           options:MTLResourceStorageModeShared];
      if (!buffer || !buffer.contents) {
        throw std::runtime_error(
            "Metal could not allocate a small packed input; reduce the input or free device memory");
      }
      std::memset(buffer.contents, 0, storage);
      std::memcpy(buffer.contents, input, bytes);
      offset = 0;
    }
    auto tensor = std::make_unique<ml_drift::metal::MetalSpatialTensor>();
    Check("Create ML Drift Metal packed input",
          ml_drift::metal::CreateTensorSharedBuffer(buffer, descriptor, tensor.get(), offset));
    return {value_id, buffer, std::move(tensor), bytes, zero_copy};
  }

  void DetachBorrowed(const std::vector<BorrowedMetalInput> &borrowed) {
    for (const auto &binding : borrowed) {
      const auto idle = borrowed_idle_.find(binding.value_id);
      if (idle == borrowed_idle_.end()) {
        inference_.reset();
        throw std::runtime_error(
            "ML Drift Metal lost a packed-input binding; recreate the Session");
      }
      const auto status = inference_->SetTensor(binding.value_id, idle->second.get());
      if (!status.ok()) {
        inference_.reset();
        throw std::runtime_error(
            std::string("ML Drift Metal could not detach a packed input; recreate the Session: ") +
            std::string(status.message()));
      }
    }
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
  std::unordered_map<ml_drift::ValueId, ml_drift::TensorDescriptor> borrowed_descriptors_;
  std::unordered_map<ml_drift::ValueId,
                     std::unique_ptr<ml_drift::metal::MetalSpatialTensor>> borrowed_idle_;
  std::unique_ptr<MetalGraph> inference_ = std::make_unique<MetalGraph>();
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

extern "C" const char *nxrt_drift_backend_name() { return "metal"; }

extern "C" uint64_t nxrt_drift_metal_borrowed_zero_copy_bytes() {
  return nxrt_drift::borrowed_zero_copy_total.load(std::memory_order_relaxed);
}

extern "C" uint64_t nxrt_drift_metal_borrowed_direct_compiles() {
  return nxrt_drift::borrowed_direct_compiles.load(std::memory_order_relaxed);
}
