#include "drift_ffi_internal.h"

#include "backend_internal.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <sys/mman.h>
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

size_t MetalDispatchesPerRange() {
  static const size_t dispatches = []() -> size_t {
    // This overrides scheduling even without a trace. Use the actual dispatch
    // count so a one-dispatch probe doesn't inadvertently submit 256.
    const char *value = std::getenv("NXRT_DRIFT_METAL_DISPATCHES_PER_RANGE");
    if (!value) return 0;
    const std::string_view input(value);
    const char *last = input.data() + input.size();
    size_t count = 0;
    const auto [end, error] = std::from_chars(input.data(), last, count);
    if (error != std::errc{} || end != last || count == 0 || count > 65536)
      throw std::invalid_argument(
          "NXRT_DRIFT_METAL_DISPATCHES_PER_RANGE requires 1..=65536 dispatches per range; unset it for adaptive sizing");
    return count;
  }();
  return dispatches;
}

// Optional mid-graph in-flight command-buffer cap on split Metal graphs.
// Defaults to 0 (no mid-graph waitUntilCompleted) because mid-graph drains on
// Apple Paravirtual Metal evict/re-pin large 4 GiB NoCopy weight slabs. Bare-
// metal callers may set NXRT_DRIFT_METAL_MAX_INFLIGHT=1..=64 explicitly.
size_t MetalMaxInflight() {
  static const size_t limit = []() -> size_t {
    const char *value = std::getenv("NXRT_DRIFT_METAL_MAX_INFLIGHT");
    if (!value) return 0;
    char *end = nullptr;
    const auto count = std::strtoul(value, &end, 10);
    if (value == end || *end || count > 64)
      throw std::invalid_argument(
          "NXRT_DRIFT_METAL_MAX_INFLIGHT requires 0 (unlimited) or 1..=64");
    return static_cast<size_t>(count);
  }();
  return limit;
}

// Target GPU duration (ms) per split command buffer for the closed-loop
// adaptive range-size controller. Default 4.0 ms keeps per-CB duration bounded
// across arbitrary model architectures. Set NXRT_DRIFT_METAL_TARGET_CB_MS=0 to
// disable adaptive resizing.
double MetalTargetCbMs() {
  static const double target_ms = []() -> double {
    const char *value = std::getenv("NXRT_DRIFT_METAL_TARGET_CB_MS");
    if (!value) return 4.0;
    char *end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (value == end || *end || !(parsed == 0.0 || (parsed >= 0.5 && parsed <= 100.0)))
      throw std::invalid_argument(
          "NXRT_DRIFT_METAL_TARGET_CB_MS requires 0 (disabled) or a value in 0.5..=100.0");
    return parsed;
  }();
  return target_ms;
}

// Brief compositor breathing yield (ms) applied AFTER a heavy Metal forward
// pass (>= 20 ms GPU time, e.g., prefill chunks or multi-token verify steps)
// completes. Zero overhead on fast S=1 decode (< 20 ms) and zero mid-graph
// NoCopy slab residency thrashing, while giving macOS WindowServer a guaranteed
// uncontended GPU window between heavy bursts. Default 1.5 ms; set 0 to disable.
double MetalInterRunYieldMs() {
  static const double yield_ms = []() -> double {
    const char *value = std::getenv("NXRT_DRIFT_METAL_INTER_RUN_YIELD_MS");
    if (!value) return 1.5;
    char *end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (value == end || *end || parsed < 0.0 || parsed > 50.0)
      throw std::invalid_argument(
          "NXRT_DRIFT_METAL_INTER_RUN_YIELD_MS requires 0..=50.0");
    return parsed;
  }();
  return yield_ms;
}

constexpr const char *kSharedCopySource = R"(
#include <metal_stdlib>
using namespace metal;
struct Parameters {
  uint height, width, channels, batch_stride, height_stride, width_stride;
  uint slice_stride, count, pack;
  uint vectorized;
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
inline void copy_tensor(device uint *logical, device uint *packed,
                        constant Parameters &p, uint index) {
  if (!p.vectorized) {
    copy_word(logical, packed, p, index);
    return;
  }
  if (index >= p.count / 4) return;
  uint slices = p.channels / 4;
  uint row = index / slices;
  uint x = row % p.width;
  uint y = (row / p.width) % p.height;
  uint b = row / p.width / p.height;
  uint packed_index = (b * p.batch_stride + y * p.height_stride +
                       x * p.width_stride + (index % slices) * p.slice_stride) / 4;
  auto logical_quads = reinterpret_cast<device uint4 *>(logical);
  auto packed_quads = reinterpret_cast<device uint4 *>(packed);
  if (p.pack) {
    packed_quads[packed_index] = logical_quads[index];
  } else {
    logical_quads[index] = packed_quads[packed_index];
  }
}
kernel void nxrt_copy_drift_tensor(device uint *logical [[buffer(0)]],
                                   device uint *packed [[buffer(1)]],
                                   constant Parameters &p [[buffer(2)]],
                                   uint index [[thread_position_in_grid]]) {
  copy_tensor(logical, packed, p, index);
}
#if NXRT_BATCH_COPY
struct CopyEntry {
  device uint *logical;
  device uint *packed;
  Parameters params;
};
kernel void nxrt_copy_drift_tensors(constant CopyEntry *copies [[buffer(0)]],
                                    uint2 position [[thread_position_in_grid]]) {
  constant CopyEntry &copy = copies[position.y];
  copy_tensor(copy.logical, copy.packed, copy.params, position.x);
}
#endif
)";

struct MetalDevice {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  // Persistent residency set (macOS 15+ / iOS 18+) keeping large NoCopy
  // weight slabs pinned on device queues across command-buffer boundaries.
  std::mutex residency_mutex;
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) || \
    (defined(__TV_OS_VERSION_MAX_ALLOWED) && __TV_OS_VERSION_MAX_ALLOWED >= 180000)
  id<MTLResidencySet> slab_residency_set API_AVAILABLE(macos(15.0), ios(18.0), tvos(18.0)) = nil;
#endif
  std::unordered_map<const void *, size_t> resident_slab_counts;
  // Deduplicate immutable NoCopy slabs and aligned fallback buffers across
  // graphs/sessions sharing the same mapped weight shards on this device.
  // Ownership stays in each importer's HostImportCache; weak references drop
  // automatically once the last owning import releases.
  std::mutex shared_slabs_mutex;
  std::map<std::tuple<const void *, size_t, bool>, std::weak_ptr<void>> shared_slabs;
  // Bounded pool of large (>= 4 MiB) transient staging buffers shared across
  // single-op executables so dozens of Conv/VAE kernels do not retain separate
  // multi-hundred-MB staging allocations simultaneously. Stores raw MTLBuffer
  // handles (not MetalSharedTensor) to avoid a strong reference cycle with
  // MetalDevice.
  std::mutex staging_pool_mutex;
  std::vector<id<MTLBuffer>> staging_pool;
  // Steady-clock nanosecond timestamp before which the next GPU submission
  // should briefly wait after a heavy forward (>= 20 ms GPU time), giving
  // macOS WindowServer an uncontended compositing window without holding
  // per-graph binding locks or delaying output readback.
  std::atomic<int64_t> next_submit_after_ns{0};
  std::mutex shared_copy_mutex;
  id<MTLComputePipelineState> shared_copy = nil;
  std::once_flag batch_copy_once;
  id<MTLComputePipelineState> batch_copy = nil;

  void AttachResidencySet(id<MTLCommandQueue> target_queue) {
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) || \
    (defined(__TV_OS_VERSION_MAX_ALLOWED) && __TV_OS_VERSION_MAX_ALLOWED >= 180000)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
      if (slab_residency_set && target_queue) {
        [target_queue addResidencySet:slab_residency_set];
      }
    }
#else
    (void)target_queue;
#endif
  }

  void DetachResidencySet(id<MTLCommandQueue> target_queue) {
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) || \
    (defined(__TV_OS_VERSION_MAX_ALLOWED) && __TV_OS_VERSION_MAX_ALLOWED >= 180000)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
      if (slab_residency_set && target_queue) {
        [target_queue removeResidencySet:slab_residency_set];
      }
    }
#else
    (void)target_queue;
#endif
  }

  void PinSlab(id<MTLBuffer> buffer) {
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) || \
    (defined(__TV_OS_VERSION_MAX_ALLOWED) && __TV_OS_VERSION_MAX_ALLOWED >= 180000)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
      if (!slab_residency_set || !buffer) return;
      std::lock_guard<std::mutex> lock(residency_mutex);
      const void *key = (__bridge const void *)buffer;
      if (++resident_slab_counts[key] == 1) {
        [slab_residency_set addAllocation:buffer];
        [slab_residency_set commit];
        [slab_residency_set requestResidency];
      }
    }
#else
    (void)buffer;
#endif
  }

  void UnpinSlab(id<MTLBuffer> buffer) {
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) || \
    (defined(__TV_OS_VERSION_MAX_ALLOWED) && __TV_OS_VERSION_MAX_ALLOWED >= 180000)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
      if (!slab_residency_set || !buffer) return;
      std::lock_guard<std::mutex> lock(residency_mutex);
      const void *key = (__bridge const void *)buffer;
      auto it = resident_slab_counts.find(key);
      if (it != resident_slab_counts.end() && --it->second == 0) {
        resident_slab_counts.erase(it);
        [slab_residency_set removeAllocation:buffer];
        [slab_residency_set commit];
      }
    }
#else
    (void)buffer;
#endif
  }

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
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) || \
    (defined(__TV_OS_VERSION_MAX_ALLOWED) && __TV_OS_VERSION_MAX_ALLOWED >= 180000)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
      MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
      desc.label = @"nxrt-drift-weight-slabs";
      desc.initialCapacity = 32;
      NSError *err = nil;
      slab_residency_set = [device newResidencySetWithDescriptor:desc error:&err];
      if (slab_residency_set) {
        [slab_residency_set commit];
        [slab_residency_set requestResidency];
        [queue addResidencySet:slab_residency_set];
      }
      if (MetalTimingEnabled()) {
        std::fprintf(stderr, "drift-metal-residency-set active=%d err=%s\n",
                     slab_residency_set != nil ? 1 : 0,
                     err ? err.localizedDescription.UTF8String : "none");
      }
    }
#endif
  }

  ~MetalDevice() {
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000) || \
    (defined(__TV_OS_VERSION_MAX_ALLOWED) && __TV_OS_VERSION_MAX_ALLOWED >= 180000)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
      if (slab_residency_set) {
        if (queue) [queue removeResidencySet:slab_residency_set];
        [slab_residency_set endResidency];
        slab_residency_set = nil;
      }
    }
#endif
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
  std::mutex bindings_mutex;
  std::vector<std::pair<HostImportBinding *, std::weak_ptr<HostImportBinding>>>
      bindings;

  void AttachBinding(HostImportBinding *key,
                     const std::shared_ptr<HostImportBinding> &binding) {
    std::lock_guard<std::mutex> lock(bindings_mutex);
    for (auto &entry : bindings) {
      if (entry.first == key) {
        entry.second = binding;
        return;
      }
    }
    bindings.emplace_back(key, binding);
  }

  void DetachBinding(HostImportBinding *key) {
    std::lock_guard<std::mutex> lock(bindings_mutex);
    for (size_t i = 0; i < bindings.size(); ++i) {
      if (bindings[i].first == key) {
        bindings[i] = std::move(bindings.back());
        bindings.pop_back();
        return;
      }
    }
  }

  MetalSharedTensor(std::shared_ptr<MetalDevice> device, id<MTLBuffer> buffer)
      : device(std::move(device)), buffer(buffer) {}
  ~MetalSharedTensor() override {
    std::vector<std::pair<HostImportBinding *, std::weak_ptr<HostImportBinding>>>
        stale;
    {
      std::lock_guard<std::mutex> lock(bindings_mutex);
      stale.swap(bindings);
    }
    for (auto &[_, weak] : stale) {
      if (auto binding = weak.lock()) binding->Invalidate();
    }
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

void LookupSharedIndices(
    void *const *outputs, const std::vector<size_t> &output_indices,
    const void *const *inputs, const std::vector<size_t> &input_indices,
    std::vector<std::shared_ptr<MetalSharedTensor>> &resolved_outputs,
    std::vector<std::shared_ptr<MetalSharedTensor>> &resolved_inputs) {
  if (output_indices.empty() && input_indices.empty()) return;
  auto &registry = SharedTensorRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  if (registry.entries.empty()) return;
  for (size_t i : output_indices) {
    const auto it = registry.entries.find(outputs[i]);
    if (it != registry.entries.end()) resolved_outputs[i] = it->second.lock();
  }
  for (size_t i : input_indices) {
    const auto it = registry.entries.find(inputs[i]);
    if (it != registry.entries.end()) resolved_inputs[i] = it->second.lock();
  }
}

struct SharedCopy {
  struct Parameters {
    uint32_t height, width, channels, batch_stride, height_stride, width_stride;
    uint32_t slice_stride, count, pack, vectorized;
  } params;
  uint32_t Threads() const { return params.count / (params.vectorized ? 4 : 1); }
  std::shared_ptr<MetalSharedTensor> logical;
  ml_drift::metal::GPUResourcesWithValue::BufferParameter packed;
  uint64_t packed_bytes;
};

constexpr size_t kMinStagedBytes = 64 * 1024;
// Small outputs can use a host copy instead of a separate external port.
constexpr size_t kSmallPortBytes = 4 * 1024;

// Pack a single spatial plane straight into coherent Metal storage. A
// slice-major buffer is a transpose of rows of four-word channel groups.
// Check the active strides before folding H and W into one row index.
bool PackHostPlane(const ml_drift::TensorDescriptor &descriptor,
                   const TensorPort &port, const void *input, size_t bytes,
                   uint8_t *dst, size_t capacity) {
  using namespace ml_drift;
  const auto shape = descriptor.GetBHWDCShape();
  if (descriptor.GetLayout() == Layout::kLinear ||
      descriptor.GetStorageType() != TensorStorageType::kBuffer ||
      descriptor.GetDataType() != port.dtype ||
      (port.dtype != DataType::kFloat32 && port.dtype != DataType::kInt32) ||
      descriptor.GetBHWCShape() != port.shape || shape.b != 1 || shape.d != 1 ||
      shape.h <= 0 || shape.w <= 0 || shape.c <= 0 ||
      bytes >= kMinStagedBytes)
    return false;
  const size_t rows = size_t(shape.h) * shape.w;
  const size_t channels = shape.c;
  const size_t slices = (channels + 3) / 4;
  if (rows > bytes / sizeof(uint32_t) ||
      rows * channels * sizeof(uint32_t) != bytes ||
      rows * slices * 16 != capacity ||
      (shape.w > 1 && descriptor.GetLinearIndex(shape, 0, 1, 0, 0, 0, 0) != 4) ||
      (shape.h > 1 && descriptor.GetLinearIndex(shape, 0, 0, 1, 0, 0, 0) != 4 * shape.w) ||
      (slices > 1 && descriptor.GetLinearIndex(shape, 0, 0, 0, 0, 1, 0) != int(4 * rows)))
    return false;
  const auto *src = static_cast<const uint8_t *>(input);
  // The descriptor fallback snapshots the source if it aliases this port.
  if (uintptr_t(dst) - uintptr_t(src) < bytes ||
      uintptr_t(src) - uintptr_t(dst) < capacity)
    return false;
  const size_t stride = channels * sizeof(uint32_t);
  for (size_t s = 0; s < channels / 4; ++s) {
    for (size_t r = 0; r < rows; ++r) {
      std::memcpy(dst, src + r * stride + s * 16, 16);
      dst += 16;
    }
  }
  const size_t tail = stride % 16;
  if (tail) {
    for (size_t r = 0; r < rows; ++r) {
      std::memset(dst, 0, 16);
      std::memcpy(dst, src + (r + 1) * stride - tail, tail);
      dst += 16;
    }
  }
  return true;
}

bool CanApplySharedCopyOnHost(const SharedCopy &copy) {
  return copy.packed_bytes <= kSmallPortBytes && copy.logical &&
         copy.logical->buffer &&
         copy.logical->buffer.storageMode == MTLStorageModeShared &&
         copy.logical->Data() != nullptr && copy.packed.handle &&
         copy.packed.handle.storageMode == MTLStorageModeShared &&
         copy.packed.handle.contents != nullptr;
}

void ApplySharedCopyOnHost(const SharedCopy &copy) {
  const auto &p = copy.params;
  auto *logical = static_cast<uint32_t *>(copy.logical->Data());
  auto *packed = reinterpret_cast<uint32_t *>(
      static_cast<uint8_t *>(copy.packed.handle.contents) + copy.packed.offset);
  if (p.vectorized && p.height == 1 && p.width == 1 &&
      (p.channels <= 4 || p.slice_stride == 4) &&
      (p.count <= p.channels || p.batch_stride == p.channels)) {
    const size_t bytes = size_t(p.count) * sizeof(uint32_t);
    if (p.pack) {
      std::memcpy(packed, logical, bytes);
    } else {
      std::memcpy(logical, packed, bytes);
    }
    return;
  }
  const uint32_t row_channels =
      p.pack ? ((p.channels + 3u) / 4u * 4u) : p.channels;
  for (uint32_t index = 0; index < p.count; ++index) {
    const uint32_t channel = index % row_channels;
    const uint32_t row = index / row_channels;
    const uint32_t x = row % p.width;
    const uint32_t y = (row / p.width) % p.height;
    const uint32_t b = row / p.width / p.height;
    const uint32_t packed_index = b * p.batch_stride + y * p.height_stride +
                                  x * p.width_stride +
                                  (channel / 4u) * p.slice_stride +
                                  (channel % 4u);
    if (p.pack) {
      packed[packed_index] =
          channel < p.channels ? logical[row * p.channels + channel] : 0u;
    } else {
      logical[index] = packed[packed_index];
    }
  }
}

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
           pack ? 1u : 0u,
           shape.c % 4 == 0 && target.offset % 16 == 0 ? 1u : 0u},
          std::move(shared),
          target, packed_count * sizeof(uint32_t)};
}

// A shared logical buffer can be bound directly when every active BHWC axis
// has the same stride in ML Drift's physical buffer.
size_t FlatPortBytes(const ml_drift::TensorDescriptor &descriptor) {
  using namespace ml_drift;
  const auto shape = descriptor.GetBHWDCShape();
  if (descriptor.GetStorageType() != TensorStorageType::kBuffer ||
      (descriptor.GetDataType() != DataType::kInt32 &&
       descriptor.GetDataType() != DataType::kFloat32) ||
      shape.b <= 0 || shape.h <= 0 || shape.w <= 0 || shape.d != 1 ||
      shape.c <= 0 || shape.c % 4 != 0) {
    return 0;
  }
  const uint64_t row = uint64_t(shape.w) * shape.c;
  const uint64_t max_index = std::numeric_limits<int>::max();
  if (row > max_index / shape.h) return 0;
  const uint64_t batch = row * shape.h;
  if (batch > max_index / shape.b) return 0;
  if ((shape.c > 4 && descriptor.GetLinearIndex(shape, 0, 0, 0, 0, 1, 0) != 4) ||
      (shape.w > 1 && descriptor.GetLinearIndex(shape, 0, 1, 0, 0, 0, 0) != shape.c) ||
      (shape.h > 1 && descriptor.GetLinearIndex(shape, 0, 0, 1, 0, 0, 0) != int(row)) ||
      (shape.b > 1 && descriptor.GetLinearIndex(shape, 1, 0, 0, 0, 0, 0) != int(batch))) {
    return 0;
  }
  return batch * shape.b * sizeof(uint32_t);
}

// Borrow only when the logical port and physical Metal buffer are byte-identical.
auto FlatSharedBuffer(ml_drift::metal::MetalSpatialTensor &tensor,
                     const TensorPort &port, size_t bytes,
                     bool allow_dense_shape = false)
    -> std::optional<ml_drift::metal::GPUResourcesWithValue::BufferParameter> {
  const auto descriptor = tensor.GetDescriptor();
  const auto shape = descriptor.GetBHWDCShape();
  const bool flat = shape.b == 1 && shape.h == 1 && shape.w == 1 &&
                    shape.d == 1 && shape.c > 0 && shape.c % 4 == 0;
  if ((!flat && (!allow_dense_shape || FlatPortBytes(descriptor) != bytes)) ||
      descriptor.GetDataType() != port.dtype ||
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
    entries[i] = {logical.gpuAddress, packed_start, copy.params};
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
        uint32_t min_count = copies[start].Threads();
        uint32_t max_count = min_count;
        while (end < copies.size() && end - start < kMaxBatchCopies) {
          const uint32_t next = copies[end].Threads();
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
                                        (size_t(copy.Threads()) + lanes - 1) /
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

struct CachedSlab {
  using RegistryKey = std::tuple<const void *, size_t, bool>;
  std::shared_ptr<MetalDevice> device;
  id<MTLBuffer> buffer = nil;
  std::optional<RegistryKey> registry_key;
  CachedSlab(std::shared_ptr<MetalDevice> dev, id<MTLBuffer> buf,
             std::optional<RegistryKey> key = std::nullopt)
      : device(std::move(dev)), buffer(buf), registry_key(std::move(key)) {
    if (device && buffer) device->PinSlab(buffer);
  }
  CachedSlab(const CachedSlab &) = delete;
  CachedSlab &operator=(const CachedSlab &) = delete;
  ~CachedSlab() {
    if (device) {
      if (registry_key) {
        std::lock_guard<std::mutex> lock(device->shared_slabs_mutex);
        auto it = device->shared_slabs.find(*registry_key);
        if (it != device->shared_slabs.end() && it->second.expired()) {
          device->shared_slabs.erase(it);
        }
      }
      if (buffer) device->UnpinSlab(buffer);
    }
  }
};

struct ImportedInput {
  id<MTLBuffer> buffer;
  size_t offset;
  bool copied_fallback = false;
};

// Metal only accepts complete pages. When a shared HostImportCache owns a
// mapped file (e.g. a GGUF or safetensors shard), wrap the whole mapping (or
// maxBufferLength page-aligned slab) in a single shared NoCopy MTLBuffer and
// address each tensor via its 64-bit byte offset. Deduplicating slabs on
// MetalDevice prevents multi-component workflows sharing the same shards from
// pinning overlapping 4 GiB MTLBuffers in MTLResidencySet.
std::optional<ImportedInput> ImportFlatInput(
    const std::shared_ptr<MetalDevice> &metal_device,
    const MappedInput &mapping, const void *input, size_t bytes,
    size_t min_align = 16) {
  id<MTLDevice> device = metal_device->device;
  const size_t page = getpagesize();
  const uintptr_t base = reinterpret_cast<uintptr_t>(mapping.base);
  const uintptr_t data = reinterpret_cast<uintptr_t>(input);
  if (base % page != 0 || data < base || data % min_align != 0)
    return std::nullopt;
  const size_t offset = data - base;
  const size_t complete_bytes = mapping.bytes / page * page;
  if (offset > complete_bytes || bytes > complete_bytes - offset)
    return std::nullopt;
  const size_t page_start = offset / page * page;
  const size_t end = offset + bytes;
  const size_t page_end = end + (page - end % page) % page;

  size_t window_start = page_start;
  size_t window_len = page_end - page_start;
  if (mapping.cache) {
    // Group tensors into 4 GiB page-aligned NoCopy slabs (capped by
    // maxBufferLength). This reduces ~750 per-tensor NoCopy buffers to ~8
    // slabs (eliminating Apple Paravirtual Metal handle-table thrashing even
    // at 1M FP8 KV residency) while avoiding pinning unused trailing tensors in
    // a 28+ GiB shard.
    constexpr size_t kTargetSlabBytes = 4ull * 1024 * 1024 * 1024;
    const size_t max_buf =
        std::min(kTargetSlabBytes,
                 static_cast<size_t>(device.maxBufferLength) / page * page);
    if (max_buf >= page) {
      if (complete_bytes <= max_buf) {
        window_start = 0;
        window_len = complete_bytes;
      } else {
        const size_t slab_start = (offset / max_buf) * max_buf;
        const size_t slab_end = std::min(complete_bytes, slab_start + max_buf);
        if (end <= slab_end) {
          window_start = slab_start;
          window_len = slab_end - slab_start;
        }
      }
    }
  }

  // Hint only the actual requested tensor pages rather than the full 4 GiB
  // shard slab so multi-component shards do not fault unused tensors into RSS.
  const auto *tensor_pages =
      static_cast<const uint8_t *>(mapping.base) + page_start;
  if (page_end > page_start) {
    (void)madvise(const_cast<uint8_t *>(tensor_pages), page_end - page_start,
                  MADV_WILLNEED);
  }

  auto try_import_window = [&](size_t win_start, size_t win_len) -> std::optional<ImportedInput> {
    if (win_len == 0) return std::nullopt;
    std::unique_lock<std::mutex> lock;
    const auto key = std::make_pair(win_start, win_len);
    if (mapping.cache) {
      lock = std::unique_lock((*mapping.cache)->mutex);
      const auto it = (*mapping.cache)->ranges.find(key);
      if (it != (*mapping.cache)->ranges.end()) {
        auto cached = std::static_pointer_cast<CachedSlab>(it->second);
        return ImportedInput{cached->buffer, offset - win_start, false};
      }
    }
    const auto *start = static_cast<const uint8_t *>(mapping.base) + win_start;
    if (mapping.cache) {
      const CachedSlab::RegistryKey dev_key{start, win_len, false};
      {
        std::lock_guard<std::mutex> dev_lock(metal_device->shared_slabs_mutex);
        auto it = metal_device->shared_slabs.find(dev_key);
        if (it != metal_device->shared_slabs.end()) {
          if (auto existing = std::static_pointer_cast<CachedSlab>(it->second.lock())) {
            (*mapping.cache)->ranges.emplace(key, existing);
            return ImportedInput{existing->buffer, offset - win_start, false};
          }
        }
      }
      id<MTLBuffer> borrowed =
          [device newBufferWithBytesNoCopy:const_cast<uint8_t *>(start)
                                   length:win_len
                                  options:MTLResourceStorageModeShared
                              deallocator:nil];
      if (!borrowed) return std::nullopt;
      std::shared_ptr<CachedSlab> slab;
      {
        std::lock_guard<std::mutex> dev_lock(metal_device->shared_slabs_mutex);
        auto &slot = metal_device->shared_slabs[dev_key];
        if (auto existing = std::static_pointer_cast<CachedSlab>(slot.lock())) {
          slab = std::move(existing);
        } else {
          slab = std::make_shared<CachedSlab>(metal_device, borrowed, dev_key);
          slot = slab;
        }
      }
      (*mapping.cache)->ranges.emplace(key, slab);
      return ImportedInput{slab->buffer, offset - win_start, false};
    }
    id<MTLBuffer> borrowed =
        [device newBufferWithBytesNoCopy:const_cast<uint8_t *>(start)
                                 length:win_len
                                options:MTLResourceStorageModeShared
                            deallocator:nil];
    if (!borrowed) return std::nullopt;
    return ImportedInput{borrowed, offset - win_start, false};
  };

  if (auto imported = try_import_window(window_start, window_len)) {
    return imported;
  }
  if (window_start != page_start || window_len != page_end - page_start) {
    return try_import_window(page_start, page_end - page_start);
  }
  return std::nullopt;
}

// When an immutable mapped input cannot be bound directly as NoCopy (e.g., an
// 8-byte-aligned safetensors shard with data % 16 == 8, or a tensor touching
// the shard's trailing partial page), materialize one 16-byte-aligned shared
// MTLBuffer per (address, bytes) on MetalDevice so multiple graphs/components
// share a single copy instead of duplicating multi-GB owned ports.
std::optional<ImportedInput> ImportAlignedCopy(
    const std::shared_ptr<MetalDevice> &metal_device,
    const MappedInput &mapping, const void *input, size_t bytes) {
  if (!mapping.cache || bytes == 0) return std::nullopt;
  id<MTLDevice> device = metal_device->device;
  if (bytes > static_cast<size_t>(device.maxBufferLength)) return std::nullopt;
  const uintptr_t base = reinterpret_cast<uintptr_t>(mapping.base);
  const uintptr_t data = reinterpret_cast<uintptr_t>(input);
  if (data < base) return std::nullopt;
  const size_t offset = data - base;
  if (offset > mapping.bytes || bytes > mapping.bytes - offset)
    return std::nullopt;

  const auto key = std::make_pair(offset, bytes);
  std::unique_lock<std::mutex> lock((*mapping.cache)->mutex);
  if (const auto it = (*mapping.cache)->aligned_copies.find(key);
      it != (*mapping.cache)->aligned_copies.end()) {
    auto cached = std::static_pointer_cast<CachedSlab>(it->second);
    return ImportedInput{cached->buffer, 0, false};
  }
  const CachedSlab::RegistryKey dev_key{input, bytes, true};
  {
    std::lock_guard<std::mutex> dev_lock(metal_device->shared_slabs_mutex);
    auto it = metal_device->shared_slabs.find(dev_key);
    if (it != metal_device->shared_slabs.end()) {
      if (auto existing = std::static_pointer_cast<CachedSlab>(it->second.lock())) {
        (*mapping.cache)->aligned_copies.emplace(key, existing);
        return ImportedInput{existing->buffer, 0, false};
      }
    }
  }
  id<MTLBuffer> aligned =
      [device newBufferWithBytes:input
                          length:bytes
                         options:MTLResourceStorageModeShared];
  if (!aligned) return std::nullopt;
  std::shared_ptr<CachedSlab> slab;
  bool copied = false;
  {
    std::lock_guard<std::mutex> dev_lock(metal_device->shared_slabs_mutex);
    auto &slot = metal_device->shared_slabs[dev_key];
    if (auto existing = std::static_pointer_cast<CachedSlab>(slot.lock())) {
      slab = std::move(existing);
    } else {
      slab = std::make_shared<CachedSlab>(metal_device, aligned, dev_key);
      slot = slab;
      copied = true;
    }
  }
  (*mapping.cache)->aligned_copies.emplace(key, slab);
  return ImportedInput{slab->buffer, 0, copied};
}

// Restore the graph's own descriptor before the borrowed mapping expires.
// A failed rebind leaves the graph unusable instead of reusing stale arguments.
struct ScopedTensorBinding {
  ScopedTensorBinding(ml_drift::metal::InferenceContext &inference, bool &valid)
      : inference(inference), valid(valid) {}
  ScopedTensorBinding(const ScopedTensorBinding &) = delete;
  ScopedTensorBinding &operator=(const ScopedTensorBinding &) = delete;

  ml_drift::metal::InferenceContext &inference;
  bool &valid;
  ml_drift::ValueId id{};
  ml_drift::metal::MetalSpatialTensor *idle = nullptr;
  ml_drift::metal::MetalSpatialTensor borrowed;
  bool release_owned_buffer = false;

  absl::Status Restore(bool completed = false) {
    if (!idle) return absl::OkStatus();
    auto *previous = idle;
    idle = nullptr;
    if (completed && release_owned_buffer && previous->GetBufferHandle()) {
      // A successful direct binding supersedes the owned fallback allocation.
      // Restore the descriptor with no backing until an ordinary run needs it.
      const auto descriptor = previous->GetDescriptor();
      auto status = ml_drift::metal::CreateTensorSharedBuffer(nil, descriptor, previous);
      if (!status.ok()) {
        valid = false;
        return status;
      }
    }
    auto status = inference.SetTensor(id, previous);
    if (!status.ok()) valid = false;
    return status;
  }

  ~ScopedTensorBinding() {
    (void)Restore();
  }
};

// A registered host import can keep a read-only external port bound across
// synchronous executions. Releasing the import invalidates every linked port
// before the caller can unmap its backing bytes.
struct MappedTensorBinding final : HostImportBinding {
  MappedTensorBinding(ml_drift::metal::InferenceContext &inference, bool &valid,
                      const std::shared_ptr<HostImportCache> &owner,
                      const void *address, size_t bytes)
      : binding(inference, valid), owner(owner), address(address), bytes(bytes) {}

  bool Matches(const MappedInput *mapping, const void *data, size_t size) const {
    return binding.idle && mapping && mapping->cache && address == data &&
           bytes == size && !owner.owner_before(*mapping->cache) &&
           !mapping->cache->owner_before(owner);
  }

  void Invalidate() noexcept override {
    if (auto cache = owner.lock()) cache->bindings.erase(this);
    owner.reset();
    try {
      (void)binding.Restore();
    } catch (...) {
      binding.valid = false;
    }
    binding.borrowed = ml_drift::metal::MetalSpatialTensor{};
  }

  ~MappedTensorBinding() override { Invalidate(); }

  ScopedTensorBinding binding;
  std::weak_ptr<HostImportCache> owner;
  const void *address;
  size_t bytes;
};

// A long-lived MetalSharedTensor can keep an external port bound across
// consecutive runs without restoring to an idle descriptor after every step.
// Keeps a 2-slot cache so ping-pong KV/state buffers switch with a single
// SetTensor call and zero mutex attach/detach or CreateTensorSharedBuffer churn.
// Dropping any attached shared tensor invalidates the binding under
// backend_mutex before its backing buffer can be reclaimed.
struct SharedPortBinding final : HostImportBinding {
  struct Slot {
    std::weak_ptr<MetalSharedTensor> owner;
    const void *address = nullptr;
    size_t bytes = 0;
    ml_drift::metal::MetalSpatialTensor borrowed;

    bool Matches(const std::shared_ptr<MetalSharedTensor> &shared,
                 size_t size) const {
      return shared && address == shared->Data() && bytes == size &&
             !owner.owner_before(shared) && !shared.owner_before(owner);
    }

    void Clear(HostImportBinding *key) noexcept {
      if (auto shared = owner.lock()) shared->DetachBinding(key);
      owner.reset();
      address = nullptr;
      bytes = 0;
      borrowed = ml_drift::metal::MetalSpatialTensor{};
    }
  };

  std::shared_ptr<MetalSharedTensor> MatchByPointer(const void *data,
                                                    size_t size) const {
    if (active_slot >= 0) {
      const auto &active = slots[active_slot];
      if (active.address == data && active.bytes == size)
        return active.owner.lock();
      const auto &other = slots[1 - active_slot];
      if (other.address == data && other.bytes == size)
        return other.owner.lock();
    }
    return nullptr;
  }

  SharedPortBinding(ml_drift::metal::InferenceContext &inference, bool &valid,
                    const std::shared_ptr<std::mutex> &backend_mutex)
      : binding(inference, valid), backend_mutex(backend_mutex) {}

  bool MatchesActive(const std::shared_ptr<MetalSharedTensor> &shared,
                     size_t size) const {
    return binding.idle && active_slot >= 0 &&
           slots[active_slot].Matches(shared, size);
  }

  // Must be called with *backend_mutex held.
  void InvalidateLocked() noexcept {
    try {
      (void)binding.Restore();
    } catch (...) {
      binding.valid = false;
    }
    slots[0].Clear(this);
    slots[1].Clear(this);
    active_slot = -1;
    binding.borrowed = ml_drift::metal::MetalSpatialTensor{};
  }

  void Invalidate() noexcept override {
    auto mutex = backend_mutex.lock();
    if (!mutex) return;
    std::lock_guard<std::mutex> lock(*mutex);
    InvalidateLocked();
  }

  ~SharedPortBinding() override {
    if (binding.idle || !slots[0].owner.expired() || !slots[1].owner.expired())
      Invalidate();
  }

  ScopedTensorBinding binding;
  std::weak_ptr<std::mutex> backend_mutex;
  std::array<Slot, 2> slots;
  int active_slot = -1;
};

class MetalBackend final : public Backend {
public:
  MetalBackend() : device_(SharedMetalDevice()), environment_(device_->device) {}
  ~MetalBackend() override {
    if (binding_mutex_) {
      std::lock_guard<std::mutex> lock(*binding_mutex_);
      for (auto &[_, port] : external_ports_) {
        if (!port) continue;
        if (port->shared) {
          port->shared->InvalidateLocked();
          port->shared.reset();
        }
        port->mapped.reset();
      }
      cached_input_ports_.clear();
      cached_output_ports_.clear();
    }
    binding_mutex_.reset();
    if (range_queue_) {
      device_->DetachResidencySet(range_queue_);
      range_queue_ = nil;
    }
  }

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

  uint32_t MaxWorkgroupBytes() const override {
    return static_cast<uint32_t>(device_->device.maxThreadgroupMemoryLength);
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
        const auto register_flat_port = [&](ml_drift::ValueId id, size_t min_bytes, bool allow_dense_shape) {
          const auto found = model.tensors.find(id);
          if (found == model.tensors.end()) return;
          const auto &descriptor = found->second;
          const auto shape = descriptor.GetBHWDCShape();
          if (FlatPortBytes(descriptor) < min_bytes ||
              (!allow_dense_shape &&
               (shape.b != 1 || shape.h != 1 || shape.w != 1)))
            return;
          compile_options.external_mutable_tensors.emplace(id, descriptor);
        };
        // Index port aliasing and writes once. A whole decoder can have
        // thousands of operations and over a thousand boundary tensors.
        std::unordered_set<ml_drift::ValueId> written;
        written.reserve(model.nodes.size());
        for (const auto &node : model.nodes)
          written.insert(node.outputs.begin(), node.outputs.end());

        std::unordered_set<ml_drift::ValueId> input_ids, input_refs;
        for (const auto &[id, ref] : model.input_ids_and_refs) {
          input_ids.insert(id);
          input_refs.insert(ref);
        }
        std::unordered_map<ml_drift::ValueId, size_t> output_ids, output_refs;
        for (const auto &[id, ref] : model.output_ids_and_refs) {
          ++output_ids[id];
          ++output_refs[ref];
        }
        for (const auto &[id, ref] : model.input_ids_and_refs) {
          if (!written.contains(id) && !output_ids.contains(id) &&
              !output_refs.contains(ref)) {
            // Mapped vectors can share their existing slab even when smaller
            // than a page. Keeping them outside the scratch allocator avoids
            // re-uploading weights after an intermediate reuses their span.
            register_flat_port(id, /*min_bytes=*/1, /*allow_dense_shape=*/true);
          }
        }
        for (const auto &[id, ref] : model.output_ids_and_refs) {
          if (!input_ids.contains(id) && !input_refs.contains(ref) &&
              output_ids.at(id) == 1 && output_refs.at(ref) == 1)
            register_flat_port(id, kSmallPortBytes, /*allow_dense_shape=*/false);
        }
      }
      const bool want_concurrent =
          std::getenv("NXRT_DRIFT_METAL_CONCURRENT_GRAPH") != nullptr;
      std::vector<bool> known_dispatches;
      if (model.subgraphs.empty()) {
        known_dispatches.reserve(model.nodes.size());
        for (const auto &node : model.nodes) {
          if (!node.gpu_operation) {
            known_dispatches.push_back(false);
            continue;
          }
          const auto &operation = *node.gpu_operation;
          const auto &inputs = operation.GetSrcTensorsNames();
          const auto &outputs = operation.GetDstTensorsNames();
          const auto &references = operation.args_.GetObjectRefs();
          const auto &objects = operation.args_.GetObjects();
          known_dispatches.push_back(
              inputs.size() == node.inputs.size() &&
              outputs.size() == node.outputs.size() &&
              references.size() == inputs.size() + outputs.size() &&
              std::all_of(inputs.begin(), inputs.end(), [&](const auto &name) {
                const auto ref = references.find(name);
                return ref != references.end() &&
                       ref->second->GetAccess() == ml_drift::AccessType::kRead;
              }) &&
              std::all_of(objects.begin(), objects.end(), [](const auto &object) {
                return object.second->GetAccess() == ml_drift::AccessType::kRead;
              }));
        }
      }
      Check("Compile ML Drift Metal graph",
            inference_.InitFromGpuModel(compile_options, &model, &environment_));
      for (const auto &[id, descriptor] : compile_options.external_mutable_tensors) {
        auto port = std::make_unique<ExternalPort>();
        Check("Create idle ML Drift Metal port",
              ml_drift::metal::CreateTensorSharedBuffer(nil, descriptor, &port->idle));
        Check("Install idle ML Drift Metal port", inference_.SetTensor(id, &port->idle));
        external_ports_.emplace(id, std::move(port));
      }
      if (!known_dispatches.empty()) {
        FindStableInputStorage(model, known_dispatches);
        if (want_concurrent) PlanConcurrentRanges(model, known_dispatches);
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
              "ML Drift Metal port binding is invalid; recreate the graph");
        if (run.inputs.size() != run.input_ids.size() ||
            run.inputs.size() != run.input_ports.size() ||
            run.outputs.size() != run.output_ids.size() ||
            run.outputs.size() != run.output_ports.size()) {
          throw std::invalid_argument(
              "ML Drift Metal ordered batch requires one buffer per executable port");
        }

        auto &entry = prepared.emplace_back(PreparedRun{graph, {}, {}});
        std::lock_guard<std::mutex> binding_lock(*graph->binding_mutex_);
        const auto bind = [&](auto ids, auto ports, auto buffers, bool pack,
                              std::vector<SharedCopy> &copies) {
          copies.reserve(ids.size());
          for (size_t i = 0; i < ids.size(); ++i) {
            auto shared = std::dynamic_pointer_cast<MetalSharedTensor>(buffers[i]);
            if (!shared || shared->device.get() != device_.get()) return false;
            if (auto external = graph->external_ports_.find(ids[i]);
                external != graph->external_ports_.end()) {
                // Use stable graph-owned storage even if this executable
                // appears again with different logical buffers.
                auto &ext = *external->second;
                graph->ForgetMappedBindingLocked(ext);
                graph->ForgetSharedBindingLocked(ext);
                graph->copied_imports_.erase(ids[i]);
                graph->EnsureOwnedPort(ids[i], ext.idle, ports[i],
                                       shared->buffer.length);
            }
            graph->stable_imports_.erase(ids[i]);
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
      std::lock_guard<std::mutex> binding_lock(*binding_mutex_);
      if (!bindings_valid_)
        throw std::runtime_error("ML Drift Metal port binding is invalid; recreate the graph");
      const auto found = external_ports_.find(id);
      if (found == external_ports_.end() || bytes < kMinStagedBytes)
        return nullptr;
      auto &ext = *found->second;
      ForgetMappedBindingLocked(ext);
      ForgetSharedBindingLocked(ext);
      copied_imports_.erase(id);
      auto target = EnsureOwnedPort(id, ext.idle, port, bytes);
      return static_cast<uint8_t *>(target.handle.contents) + target.offset;
    }
  }

  void RunMapped(const std::vector<TensorPort> &input_ports,
                 const std::vector<TensorPort> &output_ports,
                 const std::vector<ml_drift::ValueId> &input_ids,
                 const std::vector<ml_drift::ValueId> &output_ids,
                 const void *const *inputs, void *const *outputs,
                 std::span<const MappedInput> mappings) override {
    // Honor any pending post-heavy-run compositor cooldown before acquiring
    // per-graph locks. If CPU/HTTP work between calls already spanned the
    // cooldown, this costs zero sleep time.
    const int64_t wait_until_ns =
        device_->next_submit_after_ns.load(std::memory_order_relaxed);
    if (wait_until_ns > 0) {
      const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch())
                                 .count();
      if (now_ns < wait_until_ns) {
        std::this_thread::sleep_for(std::chrono::nanoseconds(wait_until_ns - now_ns));
      }
      device_->next_submit_after_ns.store(0, std::memory_order_relaxed);
    }
    @autoreleasepool {
      std::lock_guard<std::mutex> binding_lock(*binding_mutex_);
      if (!bindings_valid_)
        throw std::runtime_error("ML Drift Metal port binding is invalid; recreate the graph");
      const bool trace = MetalTimingEnabled();
      using Clock = std::chrono::steady_clock;
      const auto begin = trace ? Clock::now() : Clock::time_point{};
      std::vector<MetalUpload> uploads;
      size_t mapped_inputs = 0;
      size_t filled_inputs = 0;
      std::vector<SharedCopy> shared_inputs, shared_outputs;
      std::vector<SharedCopy> host_shared_inputs, host_shared_outputs;
      struct PendingStableImport {
        size_t slot;
        CopiedImport mapping;
      };
      std::vector<PendingStableImport> pending_stable_imports;
      // Clear member scratch containers on every exit path so no MetalSharedTensor
      // reference outlives RunMapped.
      struct ScratchGuard {
        MetalBackend &self;
        ~ScratchGuard() {
          self.shared_output_lookup_.clear();
          self.shared_input_lookup_.clear();
          self.retained_shared_inputs_.clear();
          self.retained_shared_outputs_.clear();
          constexpr size_t kPoolThresholdBytes = 4ull * 1024 * 1024;
          for (auto &staging : self.output_staging_) {
            if (staging && staging->buffer.length >= kPoolThresholdBytes) {
              self.ReturnPooledStaging(std::move(staging));
            }
          }
          if (self.copied_imports_.empty()) {
            for (auto &staging : self.input_staging_) {
              if (staging && staging->buffer.length >= kPoolThresholdBytes) {
                self.ReturnPooledStaging(std::move(staging));
              }
            }
          }
        }
      } scratch_guard{*this};
      auto &retained_shared_inputs = retained_shared_inputs_;
      auto &retained_shared_outputs = retained_shared_outputs_;
      auto &has_shared_output = has_shared_output_;
      auto &has_staged_output = has_staged_output_;
      auto &flat_outputs = flat_outputs_;
      has_shared_output.assign(output_ids.size(), 0);
      has_staged_output.assign(output_ids.size(), 0);
      flat_outputs.assign(output_ids.size(), std::nullopt);
      // Bindings hold tensor addresses until the command buffer completes.
      std::deque<ScopedTensorBinding> borrowed_ports;
      output_staging_.resize(output_ids.size());
      input_staging_.resize(input_ids.size());
      ResolvePortCache(output_ids, cached_output_ports_);
      ResolvePortCache(input_ids, cached_input_ports_);
      LookupSharedPortsLocked(output_ports, outputs, input_ports, inputs,
                              mappings);
      for (size_t i = 0; i < output_ids.size(); ++i) {
        const auto &port = output_ports[i];
        const size_t bytes = size_t(port.shape.DimensionsProduct()) * sizeof(uint32_t);
        auto shared = std::move(shared_output_lookup_[i]);
        if (auto *ext = cached_output_ports_[i].second) {
          if (shared && shared->device.get() == device_.get() &&
              shared->buffer.length == bytes) {
            output_staging_[i].reset();
            BindSharedPortLocked(output_ids[i], *ext, shared, bytes,
                                 /*is_input=*/false);
            retained_shared_outputs.push_back(std::move(shared));
            has_shared_output[i] = 1;
            continue;
          }
          ForgetSharedBindingLocked(*ext);
          EnsureOwnedPort(output_ids[i], ext->idle, port, bytes);
        }
        if (shared) {
          auto copy = PrepareSharedCopy(
              std::move(shared), *device_, inference_.GetTensor(output_ids[i]),
              port, false);
          if (CanApplySharedCopyOnHost(copy)) {
            host_shared_outputs.push_back(std::move(copy));
          } else {
            shared_outputs.push_back(std::move(copy));
          }
          has_shared_output[i] = 1;
          continue;
        }
        // Large slice-major outputs otherwise require a scalar CPU unpack.
        // Read back a contiguous logical tensor through reusable staging.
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
            has_staged_output[i] = 1;
          }
        }
      }
      const auto outputs_bound = trace ? Clock::now() : Clock::time_point{};
      size_t host_input_bytes = 0;
      size_t host_mapped_fallback_bytes = 0;
      size_t reused_import_bytes = 0;
      size_t packed_input_bytes = 0, direct_pack_bytes = 0;
      auto next_mapping = mappings.begin();
      for (size_t i = 0; i < input_ids.size(); ++i) {
        const auto& port = input_ports[i];
        const auto *mapping =
            next_mapping != mappings.end() && next_mapping->input_index == i
                ? &*next_mapping++
                : nullptr;
        const size_t bytes = size_t(port.shape.DimensionsProduct()) * sizeof(uint32_t);
        if (auto *ext = cached_input_ports_[i].second) {
          auto &idle = ext->idle;
          const auto id = input_ids[i];
          if (ext->mapped) {
            if (ext->mapped->Matches(mapping, inputs[i], bytes)) {
              ++mapped_inputs;
              continue;
            }
            ForgetMappedBindingLocked(*ext);
          }
          if (!mapping) {
            if (auto &shared = shared_input_lookup_[i];
                shared && shared->device.get() == device_.get() &&
                shared->buffer.length == bytes) {
              input_staging_[i].reset();
              BindSharedPortLocked(id, *ext, shared, bytes, /*is_input=*/true);
              retained_shared_inputs.push_back(std::move(shared));
              continue;
            }
          }
          ForgetSharedBindingLocked(*ext);
          auto descriptor = idle.GetDescriptor();
          // Apple Silicon Metal `setBuffer:offset:` requires 4-byte alignment
          // (vs 16-byte for float4/int4 vector reads). Packed raw-word weight
          // ports (`kInt32`, e.g. 8-byte-aligned BF16/FP16/Q8 safetensors
          // weights read via `ushort*`/`packed_ushort4*`/`bfloat*`/`Q8Block*`)
          // can bind directly from the NoCopy shard slab at 4-byte alignment,
          // avoiding multi-GB `ImportAlignedCopy` duplication and swap pressure.
          const size_t min_align =
              (port.dtype == ml_drift::DataType::kInt32 &&
               [device_->device supportsFamily:MTLGPUFamilyApple1])
                  ? 4
                  : 16;
          auto imported = mapping ? ImportFlatInput(device_, *mapping,
                                                    inputs[i], bytes, min_align)
                                  : std::nullopt;
          if (!imported && mapping && mapping->cache) {
            imported = ImportAlignedCopy(device_, *mapping, inputs[i], bytes);
          }
          if (imported) {
            std::shared_ptr<MappedTensorBinding> persistent;
            if (mapping && mapping->cache) {
              persistent = std::make_shared<MappedTensorBinding>(
                  inference_, bindings_valid_, *mapping->cache, inputs[i], bytes);
              (*mapping->cache)->bindings.emplace(persistent.get(), persistent);
            }
            auto &binding = persistent
                                ? persistent->binding
                                : borrowed_ports.emplace_back(inference_, bindings_valid_);
            Check("Create borrowed ML Drift Metal input",
                  ml_drift::metal::CreateTensorSharedBuffer(
                      imported->buffer, descriptor, &binding.borrowed, imported->offset));
            binding.id = input_ids[i];
            binding.idle = &idle;
            binding.release_owned_buffer = idle.GetBufferHandle() != nil;
            // A later fallback must refill the released owned buffer.
            if (binding.release_owned_buffer) copied_imports_.erase(binding.id);
            input_staging_[i].reset();
            Check("Bind borrowed ML Drift Metal input",
                  inference_.SetTensor(binding.id, &binding.borrowed));
            if (persistent) {
              if (binding.release_owned_buffer) {
                // The active tensor has its own backing. The idle descriptor
                // can drop its fallback buffer without rebinding the graph.
                Check("Release owned ML Drift Metal input buffer",
                      ml_drift::metal::CreateTensorSharedBuffer(
                          nil, descriptor, &idle));
              }
              ext->mapped = std::move(persistent);
            }
            if (trace && imported->copied_fallback) {
              host_input_bytes += bytes;
              host_mapped_fallback_bytes += bytes;
            }
            mapped_inputs += mapping != nullptr;
            continue;
          }
          auto target = EnsureOwnedPort(input_ids[i], idle, port, bytes);
          if (mapping && mapping->cache) {
            auto *destination = static_cast<uint8_t *>(target.handle.contents) +
                                target.offset;
            const bool copied =
                CopyInput(input_ids[i], mapping, inputs[i], destination, bytes);
            if (trace) {
              if (copied) {
                host_input_bytes += bytes;
                host_mapped_fallback_bytes += bytes;
              } else {
                reused_import_bytes += bytes;
              }
            }
            continue;
          }
          copied_imports_.erase(input_ids[i]);
        }
        auto *tensor = inference_.GetTensor(input_ids[i]);
        if (!tensor) {
          throw std::runtime_error(
              "ML Drift Metal has no allocated tensor for an input");
        }
        const auto input_id = input_ids[i];
        const bool stable = stable_inputs_.contains(input_id);
        if (stable) {
          auto previous = stable_imports_.find(input_id);
          if (previous != stable_imports_.end()) {
            const auto &copied = previous->second;
            if (mapping && mapping->cache && copied.address == inputs[i] &&
                !copied.owner.owner_before(*mapping->cache) &&
                !mapping->cache->owner_before(copied.owner)) {
              if (trace) reused_import_bytes += bytes;
              continue;
            }
            stable_imports_.erase(previous);
          }
        }
        // An immutable host import may alias a larger registered allocation.
        // If it could not be borrowed directly, upload exactly this port.
        if (auto shared = mapping ? nullptr : std::move(shared_input_lookup_[i])) {
          auto copy = PrepareSharedCopy(std::move(shared), *device_,
                                        tensor, port, true);
          if (CanApplySharedCopyOnHost(copy)) {
            ApplySharedCopyOnHost(copy);
            host_shared_inputs.push_back(std::move(copy));
          } else {
            shared_inputs.push_back(std::move(copy));
          }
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
            else {
              std::memcpy(storage, inputs[i], bytes);
              if (stable && mapping && mapping->cache) {
                stable_imports_.insert_or_assign(
                    input_id, CopiedImport{*mapping->cache, inputs[i], nullptr});
              }
              if (trace) {
                host_input_bytes += bytes;
                if (mapping) host_mapped_fallback_bytes += bytes;
              }
            }
            continue;
          }
          auto &staging = input_staging_[i];
          EnsureStaging(bytes, staging);
          if (staging) {
            const bool copied =
                CopyInput(input_ids[i], mapping, inputs[i], staging->Data(), bytes);
            if (trace) {
              if (copied) {
                host_input_bytes += bytes;
                if (mapping) host_mapped_fallback_bytes += bytes;
              } else {
                reused_import_bytes += bytes;
              }
            }
            auto copy = PrepareSharedCopy(staging, *device_, tensor, port, true);
            if (stable && mapping && mapping->cache)
              pending_stable_imports.emplace_back(
                  i, CopiedImport{*mapping->cache, inputs[i], nullptr});

            // A byte-identical staging layout needs no compute repacking.
            // These staging buffers are private and graph inputs coexist.
            if (FlatPortBytes(tensor->GetDescriptor()) == bytes) {
              uploads.push_back({staging->buffer, copy.packed.handle,
                                 static_cast<size_t>(copy.packed.offset), bytes});
            } else {
              shared_inputs.push_back(std::move(copy));
            }
            continue;
          }
        }
        auto descriptor = tensor->GetDescriptor();
        const bool buffer_storage =
            tensor->GetStorageType() == ml_drift::TensorStorageType::kBuffer;
        const auto shape = descriptor.GetBHWDCShape();
        const bool tight = buffer_storage && tensor->GetDataType() == port.dtype &&
                           descriptor.GetBHWCShape() == port.shape && shape.d == 1 &&
                           shape.b == 1 && shape.h == 1 && shape.w == 1 &&
                           tensor->GetMemorySizeInBytes() == bytes;
        if (trace) {
          host_input_bytes += bytes;
          if (!tight) packed_input_bytes += bytes;
          if (mapping) host_mapped_fallback_bytes += bytes;
        }
        const auto upload = [&] {
          if (port.dtype == ml_drift::DataType::kInt32)
            descriptor.UploadData(IndexTensor(port.shape, inputs[i]));
          else
            descriptor.UploadData(InputTensor(port.shape, inputs[i]));
        };
        if (!buffer_storage) {
          upload();
          Check("Upload ML Drift Metal texture input",
                tensor->UploadDescriptorData(descriptor, device_->queue, true));
          continue;
        }
        ml_drift::metal::GPUResourcesWithValue resources;
        Check("Resolve ML Drift Metal input buffer",
              tensor->GetGPUResources(&descriptor, &resources));
        if (resources.buffers.size() != 1)
          throw std::runtime_error(
              "ML Drift Metal input " + std::to_string(i) + " resolved " +
              std::to_string(resources.buffers.size()) +
              " buffers. Check the backend layout for a single buffer per port.");
        const size_t capacity = tensor->GetMemorySizeInBytes();
        const auto &target = resources.buffers.front().second;
        if (!target.handle || target.offset > target.handle.length ||
            capacity > target.handle.length - target.offset) {
          throw std::runtime_error(
              "ML Drift Metal input does not fit its allocated buffer");
        }
        // Run waits for the previous submission before touching shared inputs.
        auto *dst = target.handle.storageMode == MTLStorageModeShared
                        ? static_cast<uint8_t *>(target.handle.contents)
                        : nullptr;
        if (dst) dst += target.offset;
        const bool direct = dst && !tight && PackHostPlane(
            descriptor, port, inputs[i], bytes, dst, capacity);
        const auto packed_input = [&] {
          if (!tight) upload();
          const auto packed = tight
              ? absl::MakeConstSpan(static_cast<const uint8_t *>(inputs[i]), bytes)
              : descriptor.GetData();
          if (packed.size() != capacity)
            throw std::runtime_error(
                "ML Drift Metal input " + std::to_string(i) + " packed " +
                std::to_string(packed.size()) + " bytes for a " +
                std::to_string(capacity) +
                " byte tensor. Check the input shape and buffer layout.");
          return packed;
        };
        if (dst) {
          if (direct) {
            if (trace) direct_pack_bytes += bytes;
          } else {
            const auto packed = packed_input();
            std::memcpy(dst, packed.data(), packed.size());
          }
          if (stable && mapping && mapping->cache) {
            stable_imports_.insert_or_assign(
                input_id, CopiedImport{*mapping->cache, inputs[i], nullptr});
          }
        } else {
          const auto packed = packed_input();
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
      const auto ports_bound = trace ? Clock::now() : Clock::time_point{};
      const size_t dispatch_count = inference_.DispatchCount();
      const size_t configured_range = MetalDispatchesPerRange();
      const size_t max_inflight = MetalMaxInflight();
      const double target_cb_ms = MetalTargetCbMs();
      // Start execution while later ranges are still being encoded on large
      // graphs (both serial and concurrent encoders), and also split smaller
      // heavy graphs (e.g. ViT / Diffusion) that previously exceeded the CB
      // time budget.
      constexpr size_t kMinSplitGraphDispatches = 128;
      constexpr size_t kMinPromotedSplitDispatches = 16;
      const bool auto_split =
          dispatch_count >= kMinSplitGraphDispatches ||
          (promoted_to_split_ && dispatch_count >= kMinPromotedSplitDispatches);
      const size_t requested_range =
          configured_range ? configured_range : (auto_split ? adaptive_range_size_ : 0);
      const bool split_transfer_trace =
          trace && std::getenv("NXRT_DRIFT_METAL_TRANSFER_TIMING") != nullptr;
      const bool split_graph = requested_range && dispatch_count > requested_range;
      const size_t max_ranges =
          kRangeQueueCapacity - (split_transfer_trace ? 2 : 0);
      const size_t min_range_size = (dispatch_count + max_ranges - 1) / max_ranges;
      const size_t range_size = split_graph
                                    ? std::max(requested_range, min_range_size)
                                    : std::max<size_t>(dispatch_count, 1);

      // Give split runs a private, bounded queue so another executable
      // cannot consume the slots needed to finish encoding this graph.
      id<MTLCommandQueue> queue = device_->queue;
      if (split_graph || split_transfer_trace) {
        if (!range_queue_) {
          range_queue_ = [device_->device
              newCommandQueueWithMaxCommandBufferCount:kRangeQueueCapacity];
          if (range_queue_) device_->AttachResidencySet(range_queue_);
        }
        if (!range_queue_)
          throw std::runtime_error("Metal could not create a split graph command queue");
        queue = range_queue_;
      }
      id<MTLCommandBuffer> commands = [queue commandBuffer];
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
      const auto inputs_encoded = trace ? Clock::now() : Clock::time_point{};
      // Dispatches use a serial compute encoder on hazard-tracked resources.
      // Opening an encoder per operator adds submission work even inside one
      // command buffer.
      std::vector<id<MTLCommandBuffer>> ranges;
      std::deque<id<MTLCommandBuffer>> inflight;
      struct PendingRangeWait {
        id<MTLCommandBuffer> last = nil;
        ~PendingRangeWait() {
          // On an encoding failure, finish submitted work before restoring
          // borrowed ports and releasing the caller's buffer leases.
          if (last) [last waitUntilCompleted];
        }
      } pending;
      const auto next_command_buffer = [&] {
        ranges.push_back(commands);
        if (split_graph) {
          [commands commit];
          pending.last = commands;
          if (max_inflight > 0) {
            inflight.push_back(commands);
            if (inflight.size() >= max_inflight) {
              // Sliding-window backpressure: cap simultaneously queued compute
              // CBs so the OS compositor (WindowServer) can interleave frames
              // between compute slices without starving on a 30-95 CB burst.
              [inflight.front() waitUntilCompleted];
              inflight.pop_front();
            }
          }
        }
        commands = [queue commandBuffer];
        if (!commands)
          throw std::runtime_error("Metal could not create a profiling command buffer");
      };
      if (split_transfer_trace) next_command_buffer();
      for (size_t start = 0; start < dispatch_count; start += range_size) {
        if (start) next_command_buffer();
        const bool concurrent = concurrent_ends_.size() == dispatch_count;
        id<MTLComputeCommandEncoder> encoder = concurrent
            ? [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [commands computeCommandEncoder];
        if (!encoder) {
          throw std::runtime_error("Metal could not encode the ML Drift graph");
        }
        const size_t end = std::min(start + range_size, dispatch_count);
        if (concurrent) {
          for (size_t batch = start; batch < end;) {
            const size_t next = std::min(concurrent_ends_[batch], end);
            for (size_t pos = batch; pos < next;) {
              const size_t first = concurrent_order_[pos];
              size_t run = pos + 1;
              while (run < next && concurrent_order_[run] == first + run - pos)
                ++run;
              inference_.EncodeRange(encoder, first, first + run - pos);
              pos = run;
            }
            if (next < end)
              [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
            batch = next;
          }
        } else {
          inference_.EncodeRange(encoder, start, end);
        }
        [encoder endEncoding];
      }
      const auto graph_encoded = trace ? Clock::now() : Clock::time_point{};
      if (split_transfer_trace) next_command_buffer();
      const auto output_copy_dispatches =
          EncodeSharedCopies(commands, *device_, shared_outputs);
      const auto encoded = trace ? Clock::now() : Clock::time_point{};
      // Split graphs have already submitted each finished range. If only
      // transfers are being profiled, submit those buffers in queue order.
      if (!split_graph) {
        for (auto range : ranges) [range commit];
      }
      [commands commit];
      [commands waitUntilCompleted];
      pending.last = nil;
      const auto complete = trace ? Clock::now() : Clock::time_point{};
      const auto check_completed = [](id<MTLCommandBuffer> buffer) {
        if (buffer.status != MTLCommandBufferStatusCompleted) {
          const char *detail = buffer.error.localizedDescription.UTF8String;
          throw std::runtime_error(
              std::string("Execute ML Drift Metal graph: ") +
              (detail ? detail : "command did not complete"));
        }
      };
      check_completed(commands);
      for (auto range : ranges) check_completed(range);
      const size_t submissions = ranges.size() + 1;
      const double inter_run_yield_ms = MetalInterRunYieldMs();
      const bool need_gpu_timing =
          trace || (target_cb_ms > 0.0 && configured_range == 0) || inter_run_yield_ms > 0.0;
      double gpu_ms =
          need_gpu_timing
              ? (commands.GPUEndTime - commands.GPUStartTime) * 1000.0
              : 0.0;
      double max_range_gpu_ms = gpu_ms;
      if (!ranges.empty() && need_gpu_timing) {
        ranges.push_back(commands);
        gpu_ms = 0.0;
        max_range_gpu_ms = 0.0;
        for (size_t i = 0; i < ranges.size(); ++i) {
          auto buffer = ranges[i];
          const double elapsed = (buffer.GPUEndTime - buffer.GPUStartTime) * 1000.0;
          gpu_ms += elapsed;
          const bool is_transfer =
              split_transfer_trace && (i == 0 || i + 1 == ranges.size());
          if (!is_transfer && elapsed > max_range_gpu_ms) {
            max_range_gpu_ms = elapsed;
          }
          if (trace) {
            if (is_transfer) {
              std::fprintf(stderr, "drift-metal-transfer phase=%s gpu_ms=%.3f\n",
                           i == 0 ? "input" : "output", elapsed);
            } else {
              const size_t start = (i - size_t(split_transfer_trace)) * range_size;
              std::fprintf(stderr, "drift-metal-range start=%zu end=%zu gpu_ms=%.3f\n",
                           start, std::min(start + range_size, dispatch_count), elapsed);
            }
          }
        }
      }
      // Closed-loop adaptive command-buffer time-slicing:
      // - Normally skip `completed_runs_ == 1` (cold page wiring can skew short
      //   LLM passes), EXCEPT when a single CB already exceeded 32 ms — heavy
      //   Diffusion/VAE/Vocoder graphs often run only once per shape and would
      //   otherwise repeat multi-hundred-ms WindowServer freezes on Run 2.
      // - `kMinAdaptiveRange = 2` (down from 8) lets heavy 3D-Conv / Vocoder
      //   graphs slice down to 2 dispatches per CB so macOS WindowServer can
      //   interleave 60/120 Hz frames between heavy kernels.
      ++completed_runs_;
      if ((completed_runs_ > 1 || max_range_gpu_ms > 32.0) && target_cb_ms > 0.0 &&
          configured_range == 0 && max_range_gpu_ms > 0.01) {
        constexpr size_t kMinAdaptiveRange = 2;
        constexpr size_t kMaxAdaptiveRange = 128;
        const size_t current_target =
            std::clamp(adaptive_range_size_, kMinAdaptiveRange, kMaxAdaptiveRange);
        if (!split_graph && dispatch_count >= kMinPromotedSplitDispatches &&
            max_range_gpu_ms > target_cb_ms * 1.5) {
          promoted_to_split_ = true;
          const size_t scaled = static_cast<size_t>(
              static_cast<double>(dispatch_count) * (target_cb_ms / max_range_gpu_ms));
          const size_t upper = std::max(
              kMinAdaptiveRange, std::min(kMaxAdaptiveRange, dispatch_count / 2));
          adaptive_range_size_ = std::clamp(scaled, kMinAdaptiveRange, upper);
        } else if (split_graph && range_size <= kMaxAdaptiveRange) {
          if (max_range_gpu_ms > target_cb_ms * 1.25) {
            const size_t scaled = static_cast<size_t>(
                static_cast<double>(current_target) * (target_cb_ms / max_range_gpu_ms));
            const size_t floor_step =
                std::clamp(current_target / 2, kMinAdaptiveRange, kMaxAdaptiveRange);
            adaptive_range_size_ = std::clamp(scaled, floor_step, kMaxAdaptiveRange);
          } else if (max_range_gpu_ms < target_cb_ms * 0.45 &&
                     current_target < kMaxAdaptiveRange) {
            const size_t step = std::max<size_t>(4, current_target / 4);
            adaptive_range_size_ = std::min(kMaxAdaptiveRange, current_target + step);
          }
        }
        if (trace && max_range_gpu_ms > 16.0) {
          std::fprintf(stderr,
                       "drift-metal-slow-cb max_gpu_ms=%.3f range_size=%zu next_range_size=%zu\n",
                       max_range_gpu_ms, range_size, adaptive_range_size_);
        }
      }
      // Schedule a compositor cooldown for the *next* GPU submission after a
      // heavy forward pass (>= 20 ms GPU time) without holding binding locks or
      // delaying output readback.
      // - Fast S=1 LLM decode (< 20 ms) pays 0 ms cooldown.
      // - Very heavy bursts (>= 80 ms, e.g. Diffusion DiT steps or 5D VAE)
      //   automatically scale up to 8 ms so macOS WindowServer gets an
      //   uncontended display frame between back-to-back multi-hundred-ms passes.
      // - Cap only the automatic contribution at 8 ms before `std::max` so an
      //   explicit `NXRT_DRIFT_METAL_INTER_RUN_YIELD_MS > 8` is never shortened.
      if (inter_run_yield_ms > 0.0 && gpu_ms >= 20.0) {
        const double effective_yield_ms =
            gpu_ms >= 80.0
                ? std::max(inter_run_yield_ms, std::min(8.0, gpu_ms * 0.03))
                : inter_run_yield_ms;
        const int64_t deadline_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count() +
            static_cast<int64_t>(effective_yield_ms * 1e6);
        device_->next_submit_after_ns.store(deadline_ns, std::memory_order_relaxed);
      }
      for (auto &binding : borrowed_ports) {
        Check("Restore ML Drift Metal port after borrowed run", binding.Restore(/*completed=*/true));
      }
      size_t released_input_staging_bytes = 0;
      for (const auto &[slot, copied] : pending_stable_imports) {
        const auto id = input_ids[slot];
        stable_imports_.insert_or_assign(id, copied);
        // The completed command made the device layout authoritative.
        // Forget the stale staging address before releasing that allocation.
        copied_imports_.erase(id);
        released_input_staging_bytes += input_staging_[slot]->buffer.length;
        input_staging_[slot].reset();
      }
      if (trace && released_input_staging_bytes)
        std::fprintf(stderr, "drift-metal-input-staging-released bytes=%zu ports=%zu\n",
                     released_input_staging_bytes, pending_stable_imports.size());
      for (const auto &output : retained_shared_outputs)
        output->writes.fetch_add(1, std::memory_order_relaxed);
      for (const auto &input : retained_shared_inputs)
        input->reads.fetch_add(1, std::memory_order_relaxed);
      for (const auto &copy : shared_inputs)
        copy.logical->reads.fetch_add(1, std::memory_order_relaxed);
      for (const auto &copy : shared_outputs)
        copy.logical->writes.fetch_add(1, std::memory_order_relaxed);
      for (const auto &copy : host_shared_inputs)
        copy.logical->reads.fetch_add(1, std::memory_order_relaxed);
      for (const auto &copy : host_shared_outputs) {
        ApplySharedCopyOnHost(copy);
        copy.logical->writes.fetch_add(1, std::memory_order_relaxed);
      }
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
                     "port_bind_ms=%.3f output_bind_ms=%.3f input_bind_ms=%.3f "
                     "host_input_bytes=%zu mapped_fallback_bytes=%zu reused_import_bytes=%zu repacked_bytes=%zu direct_pack_bytes=%zu "
                     "input_encode_ms=%.3f "
                     "graph_encode_ms=%.3f output_encode_ms=%.3f "
                     "submissions=%zu wait_ms=%.3f gpu_ms=%.3f read_ms=%.3f "
                     "in_copies=%zu/%zu out_copies=%zu/%zu mapped_inputs=%zu shared_inputs=%zu shared_outputs=%zu filled_inputs=%zu "
                     "graph_nodes=%zu first_op=%s last_op=%s\n",
                     input_ids.size(), output_ids.size(),
                     milliseconds(encoded - begin),
                     milliseconds(ports_bound - begin),
                     milliseconds(outputs_bound - begin),
                     milliseconds(ports_bound - outputs_bound),
                     host_input_bytes, host_mapped_fallback_bytes, reused_import_bytes,
                     packed_input_bytes, direct_pack_bytes,
                     milliseconds(inputs_encoded - ports_bound),
                     milliseconds(graph_encoded - inputs_encoded),
                     milliseconds(encoded - graph_encoded),
                     submissions,
                     milliseconds(complete - encoded),
                     gpu_ms,
                     milliseconds(Clock::now() - complete),
                     input_copy_dispatches, shared_inputs.size(),
                     output_copy_dispatches, shared_outputs.size(),
                     mapped_inputs, retained_shared_inputs.size(), retained_shared_outputs.size(), filled_inputs,
                     timing_graph_nodes_, timing_first_op_.c_str(), timing_last_op_.c_str());
      }
    }
  }

private:
  void PlanConcurrentRanges(const ml_drift::GpuModel &model,
                            const std::vector<bool> &known_dispatches) {
    struct Resource {
      const void *identity;
      size_t begin, end;
      bool write;
    };
    const auto conflicts_with = [](const auto &left, const auto &right) {
      return std::any_of(left.begin(), left.end(), [&](const auto &a) {
        return std::any_of(right.begin(), right.end(), [&](const auto &b) {
          return a.identity == b.identity && (a.write || b.write) &&
                 a.begin < b.end && b.begin < a.end;
        });
      });
    };
    constexpr size_t kLookahead = 128;
    constexpr size_t kConcurrentBatchSize = 8;
    std::vector<Resource> current;
    std::vector<std::vector<Resource>> window;
    concurrent_order_.reserve(model.nodes.size());
    size_t batch_start = 0;
    size_t batches = 0;
    size_t parallel_batches = 0;
    concurrent_ends_.resize(model.nodes.size());
    const auto finish = [&](size_t end) {
      if (end == batch_start) return;
      std::fill(concurrent_ends_.begin() + batch_start,
                concurrent_ends_.begin() + end, end);
      ++batches;
      parallel_batches += end - batch_start > 1;
      batch_start = end;
    };
    const auto flush_window = [&] {
      if (window.empty()) return;
      const size_t first = batch_start;
      const size_t count = window.size();
      std::vector<std::vector<size_t>> successors(count);
      std::vector<size_t> indegree(count);
      std::vector<size_t> height(count, 1);
      for (size_t from = count; from-- > 0;) {
        for (size_t to = from + 1; to < count; ++to) {
          // Preserve RAW, WAR and WAW ordering, including allocator reuse.
          if (!conflicts_with(window[from], window[to])) continue;
          successors[from].push_back(to);
          ++indegree[to];
          height[from] = std::max(height[from], height[to] + 1);
        }
      }
      const auto lower_priority = [&](size_t a, size_t b) {
        return height[a] != height[b] ? height[a] < height[b] : a > b;
      };
      std::priority_queue<size_t, std::vector<size_t>, decltype(lower_priority)>
          ready(lower_priority);
      for (size_t i = 0; i < count; ++i)
        if (!indegree[i]) ready.push(i);
      while (!ready.empty()) {
        const size_t begin = concurrent_order_.size();
        const size_t size = std::min(kConcurrentBatchSize, ready.size());
        for (size_t i = 0; i < size; ++i) {
          concurrent_order_.push_back(first + ready.top());
          ready.pop();
        }
        finish(concurrent_order_.size());
        // A successor can run only after the selected batch's barrier.
        for (size_t i = begin; i < begin + size; ++i) {
          for (const size_t next : successors[concurrent_order_[i] - first]) {
            if (!--indegree[next]) ready.push(next);
          }
        }
      }
      window.clear();
    };
    for (size_t i = 0; i < model.nodes.size(); ++i) {
      const auto &node = model.nodes[i];
      current.clear();
      const auto add = [&](const auto &ids, bool write) {
        for (auto id : ids) {
          auto *tensor = inference_.GetTensor(id);
          if (!tensor) return false;
          if (external_ports_.contains(id)) {
            // The dispatch boundary checks for disjoint writable spans.
            current.push_back({tensor, 0, 1, write});
            continue;
          }
          if (tensor->GetStorageType() != ml_drift::TensorStorageType::kBuffer)
            return false;
          auto descriptor = tensor->GetDescriptor();
          ml_drift::metal::GPUResourcesWithValue resources;
          if (!tensor->GetGPUResources(&descriptor, &resources).ok() ||
              resources.buffers.size() != 1)
            return false;
          const auto &buffer = resources.buffers.front().second;
          if (!buffer.handle) return false;
          const auto bytes = tensor->GetMemorySizeInBytes();
          current.push_back({(__bridge const void *)buffer.handle, buffer.offset,
                             buffer.offset + bytes, write});
        }
        return true;
      };
      const bool known =
          known_dispatches[i] && add(node.inputs, false) && add(node.outputs, true);
      if (known) {
        window.push_back(current);
        if (window.size() == kLookahead) flush_window();
      } else {
        flush_window();
        concurrent_order_.push_back(i);
        finish(i + 1);
      }
    }
    flush_window();
    finish(model.nodes.size());
    if (MetalTimingEnabled())
      std::fprintf(stderr, "drift-metal-concurrent nodes=%zu batches=%zu parallel=%zu\n",
                   model.nodes.size(), batches, parallel_batches);
  }
  std::vector<size_t> concurrent_ends_;
  std::vector<size_t> concurrent_order_;

  // The allocator may reuse an input's bytes after its last read. Retain
  // transformed imports only if no GPU write or other input upload can alias
  // the full span. Unknown shader accesses disable this optimization.
  void FindStableInputStorage(const ml_drift::GpuModel &model,
                              const std::vector<bool> &known_dispatches) {
    if (!std::all_of(known_dispatches.begin(), known_dispatches.end(),
                     [](bool known) { return known; }))
      return;
    struct Span {
      const void *buffer;
      size_t begin;
      size_t end;
      bool Overlaps(const Span &other) const {
        return buffer == other.buffer && begin < other.end && other.begin < end;
      }
    };
    const auto span = [&](ml_drift::ValueId value) -> std::optional<Span> {
      auto *tensor = inference_.GetTensor(value);
      if (!tensor || tensor->GetStorageType() != ml_drift::TensorStorageType::kBuffer)
        return std::nullopt;
      const auto descriptor = tensor->GetDescriptor();
      ml_drift::metal::GPUResourcesWithValue resources;
      if (!tensor->GetGPUResources(&descriptor, &resources).ok() ||
          resources.buffers.size() != 1)
        return std::nullopt;
      const auto &resource = resources.buffers.front().second;
      const auto bytes = tensor->GetMemorySizeInBytes();
      if (!resource.handle || resource.offset > resource.handle.length ||
          bytes > resource.handle.length - resource.offset)
        return std::nullopt;
      return Span{(__bridge const void *)resource.handle, resource.offset,
                  resource.offset + bytes};
    };
    std::vector<Span> writes;
    std::unordered_set<ml_drift::ValueId> seen;
    for (const auto &node : model.nodes) {
      for (auto output : node.outputs) {
        if (!seen.insert(output).second || external_ports_.contains(output)) continue;
        auto bytes = span(output);
        if (!bytes) return;
        writes.push_back(*bytes);
      }
    }
    std::vector<std::pair<ml_drift::ValueId, Span>> inputs;
    for (const auto &[input, ref] : model.input_ids_and_refs) {
      if (external_ports_.contains(input)) continue;
      auto bytes = span(input);
      if (!bytes) return;
      inputs.emplace_back(input, *bytes);
    }
    for (const auto &[input, bytes] : inputs) {
      if (std::none_of(writes.begin(), writes.end(),
                       [&](const Span &write) { return bytes.Overlaps(write); }) &&
          std::none_of(inputs.begin(), inputs.end(), [&](const auto &other) {
            return &bytes != &other.second && bytes.Overlaps(other.second);
          }))
        stable_inputs_.insert(input);
    }
  }

  static constexpr size_t kRangeQueueCapacity = 128;

  auto EnsureOwnedPort(ml_drift::ValueId input_id,
                        ml_drift::metal::MetalSpatialTensor &idle,
                        const TensorPort &port, size_t bytes)
      -> ml_drift::metal::GPUResourcesWithValue::BufferParameter {
    if (auto target = FlatSharedBuffer(idle, port, bytes, /*allow_dense_shape=*/true)) return *target;
    id<MTLBuffer> buffer = [device_->device newBufferWithLength:bytes
                                                options:MTLResourceStorageModeShared];
    if (!buffer || !buffer.contents)
      throw std::runtime_error("Metal could not allocate a flat ML Drift port buffer");
    const auto descriptor = idle.GetDescriptor();
    Check("Create owned ML Drift Metal port",
          ml_drift::metal::CreateTensorSharedBuffer(buffer, descriptor, &idle));
    bindings_valid_ = false;
    Check("Bind owned ML Drift Metal port", inference_.SetTensor(input_id, &idle));
    auto target = FlatSharedBuffer(idle, port, bytes, /*allow_dense_shape=*/true);
    if (!target)
      throw std::runtime_error("Owned ML Drift Metal port disagrees with its flat buffer port");
    bindings_valid_ = true;
    return *target;
  }

  struct ExternalPort {
    ml_drift::metal::MetalSpatialTensor idle;
    std::shared_ptr<MappedTensorBinding> mapped;
    std::shared_ptr<SharedPortBinding> shared;
  };

  void ResolvePortCache(
      const std::vector<ml_drift::ValueId> &ids,
      std::vector<std::pair<ml_drift::ValueId, ExternalPort *>> &cache) {
    if (cache.size() == ids.size()) {
      bool match = true;
      for (size_t i = 0; i < ids.size(); ++i) {
        if (cache[i].first != ids[i]) {
          match = false;
          break;
        }
      }
      if (match) return;
    }
    cache.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
      const auto it = external_ports_.find(ids[i]);
      cache[i] = {ids[i], it == external_ports_.end() ? nullptr : it->second.get()};
    }
  }

  void ForgetMappedBindingLocked(ExternalPort &ext) {
    ext.mapped.reset();
    if (!bindings_valid_)
      throw std::runtime_error("ML Drift Metal port binding is invalid; recreate the graph");
  }

  // Must be called with *binding_mutex_ held.
  void LookupSharedPortsLocked(const std::vector<TensorPort> &output_ports,
                               void *const *outputs,
                               const std::vector<TensorPort> &input_ports,
                               const void *const *inputs,
                               std::span<const MappedInput> mappings) {
    shared_output_lookup_.assign(output_ports.size(), nullptr);
    shared_input_lookup_.assign(input_ports.size(), nullptr);
    unresolved_shared_outputs_.clear();
    unresolved_shared_inputs_.clear();
    for (size_t i = 0; i < output_ports.size(); ++i) {
      if (auto *ext = cached_output_ports_[i].second; ext && ext->shared) {
        const size_t bytes =
            size_t(output_ports[i].shape.DimensionsProduct()) * sizeof(uint32_t);
        if (auto cached = ext->shared->MatchByPointer(outputs[i], bytes)) {
          shared_output_lookup_[i] = std::move(cached);
          continue;
        }
      }
      unresolved_shared_outputs_.push_back(i);
    }
    auto next_mapping = mappings.begin();
    for (size_t i = 0; i < input_ports.size(); ++i) {
      if (next_mapping != mappings.end() && next_mapping->input_index == i) {
        ++next_mapping;
        continue;
      }
      if (auto *ext = cached_input_ports_[i].second; ext && ext->shared) {
        const size_t bytes =
            size_t(input_ports[i].shape.DimensionsProduct()) * sizeof(uint32_t);
        if (auto cached = ext->shared->MatchByPointer(inputs[i], bytes)) {
          shared_input_lookup_[i] = std::move(cached);
          continue;
        }
      }
      unresolved_shared_inputs_.push_back(i);
    }
    LookupSharedIndices(outputs, unresolved_shared_outputs_, inputs,
                        unresolved_shared_inputs_, shared_output_lookup_,
                        shared_input_lookup_);
  }

  // Must be called with *binding_mutex_ held.
  void ForgetSharedBindingLocked(ExternalPort &ext) {
    if (ext.shared) {
      ext.shared->InvalidateLocked();
      ext.shared.reset();
    }
    if (!bindings_valid_)
      throw std::runtime_error("ML Drift Metal port binding is invalid; recreate the graph");
  }

  // Must be called with *binding_mutex_ held.
  void BindSharedPortLocked(ml_drift::ValueId id, ExternalPort &ext,
                            const std::shared_ptr<MetalSharedTensor> &shared,
                            size_t bytes, bool is_input) {
    auto &idle = ext.idle;
    if (ext.shared) {
      auto &entry = *ext.shared;
      if (entry.MatchesActive(shared, bytes)) return;
      if (entry.binding.idle && entry.active_slot >= 0) {
        const int other = 1 - entry.active_slot;
        if (entry.slots[other].Matches(shared, bytes)) {
          // Ping-pong fast path: alternate slot is already attached and wrapped.
          if (is_input && entry.binding.release_owned_buffer)
            copied_imports_.erase(id);
          bindings_valid_ = false;
          Check(is_input ? "Bind borrowed ML Drift Metal input"
                         : "Bind borrowed ML Drift Metal output",
                inference_.SetTensor(id, &entry.slots[other].borrowed));
          entry.active_slot = other;
          bindings_valid_ = true;
          return;
        }
        // Populate or replace the inactive slot without disturbing the active one
        // until SetTensor succeeds.
        entry.slots[other].Clear(&entry);
        if (is_input && entry.binding.release_owned_buffer)
          copied_imports_.erase(id);
        bindings_valid_ = false;
        Check(is_input ? "Create borrowed ML Drift Metal input"
                       : "Create borrowed ML Drift Metal output",
              ml_drift::metal::CreateTensorSharedBuffer(
                  shared->buffer, idle.GetDescriptor(),
                  &entry.slots[other].borrowed));
        Check(is_input ? "Bind borrowed ML Drift Metal input"
                       : "Bind borrowed ML Drift Metal output",
              inference_.SetTensor(id, &entry.slots[other].borrowed));
        entry.slots[other].owner = shared;
        entry.slots[other].address = shared->Data();
        entry.slots[other].bytes = bytes;
        shared->AttachBinding(&entry, ext.shared);
        entry.active_slot = other;
        bindings_valid_ = true;
        return;
      }
      ext.shared.reset();
    }

    // Attach backend_mutex only after SetTensor succeeds so unwinding on error
    // lets ~ScopedTensorBinding restore directly without re-locking *binding_mutex_.
    auto persistent = std::make_shared<SharedPortBinding>(
        inference_, bindings_valid_, std::shared_ptr<std::mutex>{});
    auto descriptor = idle.GetDescriptor();
    const bool release_owned = is_input ? (idle.GetBufferHandle() != nil) : true;
    if (is_input && release_owned) copied_imports_.erase(id);
    Check(is_input ? "Create borrowed ML Drift Metal input"
                   : "Create borrowed ML Drift Metal output",
          ml_drift::metal::CreateTensorSharedBuffer(
              shared->buffer, descriptor, &persistent->slots[0].borrowed));
    persistent->binding.id = id;
    persistent->binding.idle = &idle;
    persistent->binding.release_owned_buffer = release_owned;
    Check(is_input ? "Bind borrowed ML Drift Metal input"
                   : "Bind borrowed ML Drift Metal output",
          inference_.SetTensor(id, &persistent->slots[0].borrowed));
    if (release_owned && idle.GetBufferHandle() != nil) {
      Check("Release owned ML Drift Metal port buffer",
            ml_drift::metal::CreateTensorSharedBuffer(nil, descriptor, &idle));
    }
    persistent->slots[0].owner = shared;
    persistent->slots[0].address = shared->Data();
    persistent->slots[0].bytes = bytes;
    persistent->active_slot = 0;
    persistent->backend_mutex = binding_mutex_;
    shared->AttachBinding(persistent.get(), persistent);
    ext.shared = std::move(persistent);
  }

  void ReturnPooledStaging(std::shared_ptr<MetalSharedTensor> staging) {
    if (!staging || !staging->buffer) return;
    id<MTLBuffer> buffer = staging->buffer;
    staging.reset();
    constexpr size_t kMaxPooledBuffers = 4;
    constexpr size_t kMaxPooledBytes = 512ull * 1024 * 1024;
    std::lock_guard<std::mutex> lock(device_->staging_pool_mutex);
    size_t total = buffer.length;
    for (id<MTLBuffer> entry : device_->staging_pool) {
      total += entry.length;
    }
    if (device_->staging_pool.size() < kMaxPooledBuffers && total <= kMaxPooledBytes) {
      device_->staging_pool.push_back(buffer);
    }
  }

  void EnsureStaging(size_t bytes, std::shared_ptr<MetalSharedTensor> &staging) {
    if (staging && staging->buffer.length == bytes) return;
    staging.reset();
    constexpr size_t kPoolThresholdBytes = 4ull * 1024 * 1024;
    if (bytes >= kPoolThresholdBytes) {
      std::lock_guard<std::mutex> lock(device_->staging_pool_mutex);
      for (auto it = device_->staging_pool.begin();
           it != device_->staging_pool.end(); ++it) {
        if ((*it).length == bytes) {
          id<MTLBuffer> buffer = *it;
          device_->staging_pool.erase(it);
          staging = std::make_shared<MetalSharedTensor>(device_, buffer);
          return;
        }
      }
    }
    id<MTLBuffer> buffer =
        [device_->device newBufferWithLength:bytes
                                     options:MTLResourceStorageModeShared];
    if (buffer && buffer.contents)
      staging = std::make_shared<MetalSharedTensor>(device_, buffer);
  }

  std::shared_ptr<MetalDevice> device_;
  ml_drift::metal::Environment environment_;
  id<MTLCommandQueue> range_queue_ = nil;
  std::unordered_map<ml_drift::ValueId, std::unique_ptr<ExternalPort>>
      external_ports_;
  std::vector<std::pair<ml_drift::ValueId, ExternalPort *>> cached_input_ports_;
  std::vector<std::pair<ml_drift::ValueId, ExternalPort *>> cached_output_ports_;
  std::vector<std::shared_ptr<MetalSharedTensor>> shared_output_lookup_;
  std::vector<std::shared_ptr<MetalSharedTensor>> shared_input_lookup_;
  std::vector<size_t> unresolved_shared_outputs_;
  std::vector<size_t> unresolved_shared_inputs_;
  std::vector<std::shared_ptr<MetalSharedTensor>> retained_shared_inputs_;
  std::vector<std::shared_ptr<MetalSharedTensor>> retained_shared_outputs_;
  std::vector<uint8_t> has_shared_output_;
  std::vector<uint8_t> has_staged_output_;
  std::vector<std::optional<ml_drift::metal::GPUResourcesWithValue::BufferParameter>>
      flat_outputs_;
  // The executable owns the copied bytes. The weak import identity only
  // certifies which immutable input populated the graph-owned tensor.
  struct CopiedImport {
    std::weak_ptr<HostImportCache> owner;
    const void *address = nullptr;
    void *destination = nullptr;
  };

  bool CopyInput(ml_drift::ValueId id, const MappedInput *mapping,
                 const void *address, void *destination, size_t bytes) {
    if (mapping && mapping->cache) {
      auto &copied = copied_imports_[id];
      if (copied.address == address && copied.destination == destination &&
          !copied.owner.owner_before(*mapping->cache) &&
          !mapping->cache->owner_before(copied.owner))
        return false;
      std::memcpy(destination, address, bytes);
      copied = CopiedImport{*mapping->cache, address, destination};
    } else {
      copied_imports_.erase(id);
      std::memcpy(destination, address, bytes);
    }
    return true;
  }

  std::unordered_map<ml_drift::ValueId, CopiedImport> copied_imports_;
  std::unordered_set<ml_drift::ValueId> stable_inputs_;
  std::unordered_map<ml_drift::ValueId, CopiedImport> stable_imports_;
  ml_drift::metal::InferenceContext inference_;
  bool bindings_valid_ = true;
  std::shared_ptr<std::mutex> binding_mutex_ = std::make_shared<std::mutex>();
  // Start split-graph CBs conservatively at 8 dispatches (not 32) so Run 1 of a
  // once-per-shape heavy Diffusion/VAE/Vocoder graph never locks Metal GPU for
  // >1 s before closed-loop adaptation runs; fast LLM graphs quickly grow up
  // toward `kMaxAdaptiveRange` on subsequent runs.
  size_t adaptive_range_size_ = 8;
  bool promoted_to_split_ = false;
  uint64_t completed_runs_ = 0;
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
