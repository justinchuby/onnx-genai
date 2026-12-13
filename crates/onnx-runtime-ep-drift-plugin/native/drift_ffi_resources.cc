// SPDX-License-Identifier: MIT
#include "drift_ffi_internal.h"

#include <cstddef>
#include <limits>
#include <string>

struct NxrtDriftBuffer {
  std::shared_ptr<nxrt_drift_ffi::DeviceState> device;
  std::shared_ptr<nxrt_drift::SharedTensor> shared;
  std::vector<std::byte> host;
  const std::byte *imported = nullptr;
  std::shared_ptr<nxrt_drift::HostImportCache> imported_cache;
  const std::byte *borrowed_input = nullptr;
  std::byte *borrowed_output = nullptr;
  size_t bytes = 0;

  std::byte *WritableData() {
    if (borrowed_output) return borrowed_output;
    return shared ? static_cast<std::byte *>(shared->Data()) : host.data();
  }

  const std::byte *ReadableData() {
    if (borrowed_input) return borrowed_input;
    return imported ? imported : WritableData();
  }
};

namespace nxrt_drift_ffi {
namespace {

constexpr size_t kMaxExtent = std::numeric_limits<ptrdiff_t>::max();

void CheckExtent(size_t bytes) {
  if (!bytes || bytes > kMaxExtent) {
    throw std::invalid_argument(
        "ML Drift buffer extent must be positive and fit in ptrdiff_t");
  }
}

const DeviceState &RequireDevice(const NxrtDriftDevice *device) {
  if (!device || !device->device) {
    throw std::invalid_argument("ML Drift requires a live device handle");
  }
  return *device->device;
}

NxrtDriftBuffer &RequireSpan(NxrtDriftBufferSpan span, bool write) {
  if (!span.buffer) {
    throw std::invalid_argument("ML Drift span requires a live buffer handle");
  }
  NxrtDriftBuffer &buffer = *span.buffer;
  if (!span.bytes || span.offset > buffer.bytes ||
      span.bytes > buffer.bytes - span.offset) {
    throw std::invalid_argument(
        "ML Drift span must be nonempty and within its buffer allocation");
  }
  if (write && (buffer.imported || buffer.borrowed_input)) {
    throw std::invalid_argument(
        "ML Drift imported host buffers are read-only; bind owned storage for writes");
  }
  if (!write && buffer.borrowed_output) {
    throw std::invalid_argument("ML Drift borrowed host buffers are output-only");
  }
  return buffer;
}

size_t PortBytes(const nxrt_drift::TensorPort &port) {
  if (port.dtype != ml_drift::DataType::kFloat32 &&
      port.dtype != ml_drift::DataType::kInt32) {
    Unsupported("ML Drift execution currently supports FP32 and INT32 ports");
  }
  size_t bytes = sizeof(uint32_t);
  for (int dim : {port.shape.b, port.shape.h, port.shape.w, port.shape.c}) {
    if (dim <= 0 || bytes > kMaxExtent / static_cast<size_t>(dim)) {
      throw std::runtime_error(
          "ML Drift executable port extent is invalid; recompile the graph");
    }
    bytes *= static_cast<size_t>(dim);
  }
  return bytes;
}

struct Binding {
  const std::byte *data;
  size_t bytes;
  bool write;
  bool needs_staging;
  const std::byte *import_base;
  size_t import_bytes;
  const std::shared_ptr<nxrt_drift::HostImportCache> *import_cache;
  const std::shared_ptr<nxrt_drift::SharedTensor> *complete_shared;
  std::vector<std::byte> staging;

  const void *ReadAddress() const {
    return needs_staging ? staging.data() : data;
  }

  void *WriteAddress() {
    return needs_staging ? staging.data() : const_cast<std::byte *>(data);
  }
};

Binding Bind(const DeviceState &device, NxrtDriftBufferSpan span,
             const nxrt_drift::TensorPort &port, size_t index, bool write) {
  auto &buffer = RequireSpan(span, write);
  const auto label = [&] {
    return std::string("ML Drift ") + (write ? "output " : "input ") +
           std::to_string(index);
  };
  if (buffer.device.get() != &device) {
    throw std::invalid_argument(label() + " belongs to another device");
  }
  const size_t expected = PortBytes(port);
  if (span.bytes != expected) {
    throw std::invalid_argument(
        label() + " requires exactly " + std::to_string(expected) +
        " dense bytes, got " + std::to_string(span.bytes));
  }
  const auto *data = buffer.ReadableData() + span.offset;
  const bool unaligned = reinterpret_cast<uintptr_t>(data) % alignof(uint32_t);
  // Metal recognizes the base of an owned shared allocation as a whole tensor.
  const bool whole_tensor_mismatch =
      buffer.shared && span.offset == 0 && span.bytes != buffer.bytes;
  const bool needs_staging = unaligned || whole_tensor_mismatch;
  const bool whole_shared = !needs_staging && buffer.shared &&
                            span.offset == 0 && span.bytes == buffer.bytes;
  return {data, span.bytes, write, needs_staging, buffer.imported, buffer.bytes,
          buffer.imported_cache ? &buffer.imported_cache : nullptr,
          whole_shared ? &buffer.shared : nullptr, {}};
}

void CheckDisjoint(const std::vector<Binding> &bindings) {
  struct Interval {
    uintptr_t start;
    uintptr_t end;
  };
  std::vector<Interval> outputs;
  outputs.reserve(bindings.size());
  for (const auto &binding : bindings) {
    if (!binding.write) continue;
    const auto start = reinterpret_cast<uintptr_t>(binding.data);
    outputs.push_back({start, start + binding.bytes});
  }
  if (outputs.empty()) return;
  std::sort(outputs.begin(), outputs.end(),
            [](const Interval &a, const Interval &b) {
              return a.start < b.start;
            });
  uintptr_t max_out_end = outputs[0].end;
  for (size_t i = 1; i < outputs.size(); ++i) {
    if (outputs[i].start < outputs[i - 1].end) {
      throw std::invalid_argument(
          "ML Drift dispatch output spans must not overlap another input or output");
    }
    if (outputs[i].end > max_out_end) max_out_end = outputs[i].end;
  }
  const uintptr_t min_out_start = outputs.front().start;
  for (const auto &binding : bindings) {
    if (binding.write || binding.bytes == 0) continue;
    const auto start = reinterpret_cast<uintptr_t>(binding.data);
    const auto end = start + binding.bytes;
    if (end <= min_out_start || start >= max_out_end) continue;
    const auto it = std::upper_bound(
        outputs.begin(), outputs.end(), start,
        [](uintptr_t value, const Interval &interval) {
          return value < interval.start;
        });
    if (it != outputs.begin() && std::prev(it)->end > start) {
      throw std::invalid_argument(
          "ML Drift dispatch output spans must not overlap another input or output");
    }
    if (it != outputs.end() && it->start < end) {
      throw std::invalid_argument(
          "ML Drift dispatch output spans must not overlap another input or output");
    }
  }
}

struct PreparedDispatch {
  const NxrtDriftExecutable *model;
  std::vector<Binding> bindings;
};

PreparedDispatch PrepareDispatch(const DeviceState &device,
                                 const NxrtDriftDispatch &dispatch) {
  if (!dispatch.executable || dispatch.executable->device.get() != &device) {
    throw std::invalid_argument(
        "ML Drift dispatch needs an executable created by the selected device");
  }
  const auto &model = *dispatch.executable;
  if (dispatch.input_count != model.input_ports.size() ||
      dispatch.output_count != model.output_ports.size() ||
      (dispatch.input_count && !dispatch.inputs) ||
      (dispatch.output_count && !dispatch.outputs)) {
    throw std::invalid_argument(
        "ML Drift dispatch requires exactly " +
        std::to_string(model.input_ports.size()) + " input spans and " +
        std::to_string(model.output_ports.size()) + " output spans");
  }
  std::vector<Binding> bindings;
  bindings.reserve(dispatch.input_count + dispatch.output_count);
  for (size_t i = 0; i < dispatch.input_count; ++i) {
    bindings.push_back(Bind(device, dispatch.inputs[i], model.input_ports[i], i,
                            false));
  }
  for (size_t i = 0; i < dispatch.output_count; ++i) {
    bindings.push_back(Bind(device, dispatch.outputs[i], model.output_ports[i],
                            i, true));
  }
  CheckDisjoint(bindings);
  return {&model, std::move(bindings)};
}

void RunDispatch(PreparedDispatch &dispatch) {
  const auto &model = *dispatch.model;
  std::vector<const void *> inputs;
  inputs.reserve(model.input_ports.size());
  std::vector<void *> outputs;
  outputs.reserve(model.output_ports.size());
  std::vector<nxrt_drift::MappedInput> mappings;
  for (auto &binding : dispatch.bindings) {
    if (binding.needs_staging) {
      binding.staging.resize(binding.bytes);
      if (!binding.write) {
        std::memcpy(binding.staging.data(), binding.data, binding.bytes);
      }
    }
    if (binding.write) {
      outputs.push_back(binding.WriteAddress());
    } else {
      if (binding.import_base && !binding.needs_staging) {
        mappings.push_back({inputs.size(), binding.import_base, binding.import_bytes,
                            binding.import_cache});
      }
      inputs.push_back(binding.ReadAddress());
    }
  }
  model.backend->RunMapped(model.input_ports, model.output_ports, model.inputs,
                           model.outputs, inputs.data(), outputs.data(), mappings);
  for (auto &binding : dispatch.bindings) {
    if (binding.write && binding.needs_staging) {
      std::memcpy(const_cast<std::byte *>(binding.data), binding.staging.data(),
                  binding.bytes);
    }
  }
}

bool TryRunSharedBatch(nxrt_drift::Backend &backend,
                       std::vector<PreparedDispatch> &dispatches) {
  size_t buffer_count = 0;
  for (const auto &dispatch : dispatches) {
    if (std::any_of(dispatch.bindings.begin(), dispatch.bindings.end(),
                    [](const Binding &binding) {
                      return !binding.complete_shared;
                    })) {
      return false;
    }
    buffer_count += dispatch.bindings.size();
  }
  std::vector<std::shared_ptr<nxrt_drift::SharedTensor>> buffers;
  buffers.reserve(buffer_count);
  for (const auto &dispatch : dispatches) {
    for (const auto &binding : dispatch.bindings) {
      buffers.push_back(*binding.complete_shared);
    }
  }
  std::vector<nxrt_drift::SharedGraphRun> runs;
  runs.reserve(dispatches.size());
  auto remaining = std::span<const std::shared_ptr<nxrt_drift::SharedTensor>>(buffers);
  for (const auto &dispatch : dispatches) {
    const auto &model = *dispatch.model;
    const auto input_count = model.input_ports.size();
    const auto output_count = model.output_ports.size();
    runs.push_back({model.backend.get(), model.input_ports, model.output_ports,
                    model.inputs, model.outputs, remaining.first(input_count),
                    remaining.subspan(input_count, output_count)});
    remaining = remaining.subspan(input_count + output_count);
  }
  if (backend.RunSharedBatch(runs)) {
    return true;
  }
  // A backend may decline batching when a compiled port is not a packed GPU
  // buffer. Use the host transfer path for those complete shared allocations
  // so fallback does not request the same unsupported direct binding.
  for (auto &dispatch : dispatches) {
    for (auto &binding : dispatch.bindings) {
      binding.needs_staging = true;
    }
  }
  return false;
}

}  // namespace

NxrtDriftStatus OpenDevice(uint32_t ordinal, NxrtDriftDevice **out,
                           NxrtDriftError error) {
  return Guard(error, [&] {
    if (!out) {
      throw std::invalid_argument("ML Drift open_device needs an output handle");
    }
    if (ordinal != 0) {
      Unsupported("ML Drift exposes the default device at ordinal zero only");
    }
    auto handle = std::make_unique<NxrtDriftDevice>();
    handle->device = std::make_shared<DeviceState>();
    handle->device->backend = nxrt_drift::CreateBackend();
    *out = handle.release();
  });
}

void ReleaseDevice(NxrtDriftDevice *device) { delete device; }

NxrtDriftStatus DeviceInfo(const NxrtDriftDevice *device,
                           NxrtDriftDeviceInfo *out, NxrtDriftError error) {
  return Guard(error, [&] {
    const auto &backend = *RequireDevice(device).backend;
    const auto &gpu = backend.Info();
    if (!out) {
      throw std::invalid_argument("ML Drift device_info needs an output descriptor");
    }
    const auto positive = [](int value) {
      return static_cast<uint32_t>(std::max(value, 0));
    };
    *out = {};
    out->capabilities = NXRT_DRIFT_FFI_HOST_VISIBLE | NXRT_DRIFT_FFI_IMPORT_HOST;
    if (gpu.IsApiMetal()) {
      out->capabilities |= NXRT_DRIFT_FFI_THREAD_TRANSFER;
      out->max_workgroup_bytes = backend.MaxWorkgroupBytes();
      if (gpu.IsWaveSizeEqualTo32() && gpu.metal_info.IsMslVersionEqualOrHigher(2)) {
        out->capabilities |= NXRT_DRIFT_FFI_SUBGROUP_32;
      }
      if (gpu.metal_info.IsMslVersionEqualOrHigher(4)) {
        out->capabilities |= NXRT_DRIFT_FFI_TENSOR_OPS;
      }
    }
    if (backend.SupportsSharedBatch()) {
      out->capabilities |= NXRT_DRIFT_FFI_ORDERED_BATCH;
    }
    if (gpu.supported_wave_sizes.size() == 1) {
      out->subgroup_width = positive(gpu.supported_wave_sizes.front());
    }
    out->max_threads_per_group = positive(gpu.GetMaxWorkGroupTotalSize());
    out->max_group_size[0] = positive(gpu.GetMaxWorkGroupSizeForX());
    out->max_group_size[1] = positive(gpu.GetMaxWorkGroupSizeForY());
    out->max_group_size[2] = positive(gpu.GetMaxWorkGroupSizeForZ());
    out->max_buffer_arguments = positive(gpu.GetMaxBufferArguments());
    if (gpu.IsApiWebGpu()) {
      out->max_workgroup_bytes =
          positive(gpu.webgpu_info.max_compute_workgroup_storage_size);
    }
  });
}

NxrtDriftStatus AllocateBuffer(NxrtDriftDevice *device, size_t bytes,
                               uint32_t host_visible, NxrtDriftBuffer **out,
                               NxrtDriftError error) {
  return Guard(error, [&] {
    const auto &state = RequireDevice(device);
    CheckExtent(bytes);
    if (!out || host_visible > 1) {
      throw std::invalid_argument(
          "ML Drift allocate_buffer needs an output handle and a 0 or 1 visibility flag");
    }
    if (!host_visible) {
      Unsupported("ML Drift does not yet expose device-private buffers; request host visibility");
    }
    auto buffer = std::make_unique<NxrtDriftBuffer>();
    buffer->device = device->device;
    buffer->bytes = bytes;
    auto lock = std::lock_guard(buffer->device->mutex);
    if (state.backend->Info().IsApiMetal()) {
      buffer->shared = state.backend->AllocateSharedTensor(bytes);
      if (!buffer->shared || !buffer->shared->Data()) {
        throw std::runtime_error("ML Drift Metal shared allocation returned no address");
      }
      std::memset(buffer->WritableData(), 0, bytes);
    } else {
      buffer->host.resize(bytes);
    }
    *out = buffer.release();
  });
}

NxrtDriftStatus ImportHostBuffer(NxrtDriftDevice *device, const void *data,
                                 size_t bytes, NxrtDriftBuffer **out,
                                 NxrtDriftError error) {
  return Guard(error, [&] {
    RequireDevice(device);
    CheckExtent(bytes);
    if (!data || !out ||
        bytes > std::numeric_limits<uintptr_t>::max() -
                    reinterpret_cast<uintptr_t>(data)) {
      throw std::invalid_argument(
          "ML Drift import_host_buffer needs a valid host address range and an output handle");
    }
    auto buffer = std::make_unique<NxrtDriftBuffer>();
    buffer->device = device->device;
    buffer->bytes = bytes;
    buffer->imported = static_cast<const std::byte *>(data);
    buffer->imported_cache = std::make_shared<nxrt_drift::HostImportCache>();
    *out = buffer.release();
  });
}

void ReleaseBuffer(NxrtDriftBuffer *buffer) {
  if (buffer && buffer->imported_cache) {
    auto device = buffer->device;
    auto lock = std::lock_guard(device->mutex);
    auto &bindings = buffer->imported_cache->bindings;
    while (!bindings.empty()) {
      auto entry = bindings.extract(bindings.begin());
      if (auto binding = entry.mapped().lock()) binding->Invalidate();
    }
    delete buffer;
    return;
  }
  delete buffer;
}

NxrtDriftStatus BufferHostAddress(NxrtDriftBuffer *buffer, void **out,
                                 NxrtDriftError error) {
  return Guard(error, [&] {
    if (!buffer || !out) {
      throw std::invalid_argument(
          "ML Drift buffer_host_address needs a buffer and an output address");
    }
    if (buffer->imported || buffer->borrowed_input || buffer->borrowed_output) {
      Unsupported("ML Drift external buffers expose no owned host address");
    }
    *out = buffer->WritableData();
  });
}

NxrtDriftStatus WriteBuffer(NxrtDriftBufferSpan span, const void *src,
                            NxrtDriftError error) {
  return Guard(error, [&] {
    auto &buffer = RequireSpan(span, true);
    if (!src) {
      throw std::invalid_argument("ML Drift write_buffer needs a readable source");
    }
    auto lock = std::lock_guard(buffer.device->mutex);
    std::memmove(buffer.WritableData() + span.offset, src, span.bytes);
  });
}

NxrtDriftStatus ReadBuffer(NxrtDriftBufferSpan span, void *dst,
                           NxrtDriftError error) {
  return Guard(error, [&] {
    auto &buffer = RequireSpan(span, false);
    if (!dst) {
      throw std::invalid_argument("ML Drift read_buffer needs a writable destination");
    }
    auto lock = std::lock_guard(buffer.device->mutex);
    std::memmove(dst, buffer.ReadableData() + span.offset, span.bytes);
  });
}

void ReleaseExecutable(NxrtDriftExecutable *executable) {
  if (!executable) return;
  auto device = executable->device;
  auto lock = std::lock_guard(device->mutex);
  delete executable;
}

NxrtDriftStatus Execute(NxrtDriftDevice *device, const NxrtDriftDispatch *commands,
                       size_t count, NxrtDriftError error) {
  return Guard(error, [&] {
    const auto &state = RequireDevice(device);
    if ((count && !commands) || count > kMaxExtent / sizeof(*commands)) {
      throw std::invalid_argument(
          "ML Drift execute needs a valid array of dispatch descriptors");
    }
    auto lock = std::lock_guard(device->device->mutex);
    if (count >= 2 && state.backend->SupportsSharedBatch()) {
      std::vector<PreparedDispatch> dispatches;
      dispatches.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        dispatches.push_back(PrepareDispatch(state, commands[i]));
      }
      if (!TryRunSharedBatch(*state.backend, dispatches)) {
        for (auto &dispatch : dispatches) {
          RunDispatch(dispatch);
        }
      }
    } else {
      for (size_t i = 0; i < count; ++i) {
        auto dispatch = PrepareDispatch(state, commands[i]);
        RunDispatch(dispatch);
      }
    }
  });
}

}  // namespace nxrt_drift_ffi


extern "C" NxrtDriftStatus nxrt_drift_borrow_host_buffer_v1(
    NxrtDriftDevice *device, void *data, size_t bytes, uint32_t writable,
    NxrtDriftBuffer **out,
    NxrtDriftError error) {
  using namespace nxrt_drift_ffi;
  return Guard(error, [&] {
    RequireDevice(device);
    CheckExtent(bytes);
    if (!data || !out || writable > 1 ||
        bytes > std::numeric_limits<uintptr_t>::max() -
                    reinterpret_cast<uintptr_t>(data)) {
      throw std::invalid_argument("ML Drift needs a valid host range and access mode");
    }
    auto buffer = std::make_unique<NxrtDriftBuffer>();
    buffer->device = device->device;
    buffer->bytes = bytes;
    if (writable) {
      buffer->borrowed_output = static_cast<std::byte *>(data);
    } else {
      buffer->borrowed_input = static_cast<const std::byte *>(data);
    }
    *out = buffer.release();
  });
}
