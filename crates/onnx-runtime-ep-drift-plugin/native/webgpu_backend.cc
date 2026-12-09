#include "drift_ffi_internal.h"

#include "backend_internal.h"

#include <stdexcept>

#include "ml_drift/webgpu/environment.h"
#include "ml_drift/webgpu/inference_context.h"

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#include <emscripten/em_macros.h>

EM_JS_DEPS(nxrt_webgpu_browser_dependencies, "$WebGPU,$stringToUTF8")

EM_JS(WGPUDevice, NxrtWebGpuImportDevice, (), {
  const device = Module['nxrtWebGpuDevice'];
  if (!device) return 0;
  if (!Module['nxrtWebGpuDeviceStatus']) Module['nxrtWebGpuDeviceStatus'] = new WeakMap();
  const status = Module['nxrtWebGpuDeviceStatus'];
  if (!status.has(device)) {
    const state = {error: ""};
    status.set(device, state);
    device.addEventListener('uncapturederror', event => {
      state.error ||= event.error?.message || 'Uncaptured WebGPU device error';
    });
    device.lost.then(info => {
      state.error ||= info.message || 'WebGPU device lost';
    });
  }
  return WebGPU.importJsDevice(device);
});

EM_JS(int, NxrtWebGpuBrowserError, (WGPUDevice handle, char *error, int capacity), {
  const device = WebGPU.getJsObject(handle);
  const message = Module['nxrtWebGpuDeviceStatus']?.get(device)?.error || "";
  if (!message) return 0;
  stringToUTF8(message, error, capacity);
  return 1;
});
#endif

namespace nxrt_drift {
namespace {

class WebGpuBackend final : public Backend {
public:
  WebGpuBackend() {
#ifdef __EMSCRIPTEN__
    const auto device = wgpu::Device::Acquire(NxrtWebGpuImportDevice());
    if (!device) {
      throw std::runtime_error(
          "ML Drift WebGPU requires Module.nxrtWebGpuDevice; request a browser GPUDevice before creating the Session");
    }
#else
    Check(
        "Select a WebGPU adapter for ML Drift (check Dawn and the GPU driver)",
        environment_.Initialize());
    const auto &device = environment_.device();
#endif
    wgpu::AdapterInfo adapter_info;
    if (device.GetAdapterInfo(&adapter_info) != wgpu::Status::Success) {
      throw std::runtime_error(
          "ML Drift could not identify the selected WebGPU adapter");
    }
    if (adapter_info.adapterType == wgpu::AdapterType::CPU) {
      throw std::runtime_error("ML Drift WebGPU requires a GPU adapter; the host selected a CPU adapter");
    }
#ifdef __EMSCRIPTEN__
    environment_.RequestExtension("shader_f16");
    environment_.RequestExtension("subgroups");
    Check("Initialize ML Drift with the browser WebGPU device",
          environment_.Initialize(device, adapter_info));
#endif
  }

  const ml_drift::GpuInfo &Info() const override {
    return environment_.GetInfo();
  }

  void Compile(const ml_drift::CreateGpuModelInfo &options,
               ml_drift::GpuModel &model) override {
    Check("Compile ML Drift WebGPU graph",
          inference_.InitFromGpuModel(options, &model, &environment_));
    CheckDevice();
  }

  void Run(const std::vector<TensorPort>& input_ports,
           const std::vector<TensorPort>& output_ports,
           const std::vector<ml_drift::ValueId> &input_ids,
           const std::vector<ml_drift::ValueId> &output_ids,
           const void *const *inputs, void *const *outputs) override {
    CheckDevice();
    for (size_t i = 0; i < input_ids.size(); ++i) {
      const auto& port = input_ports[i];
      auto upload = [&](const auto& tensor) { return inference_.SetInputTensor(environment_, input_ids[i], tensor); };
      Check("Upload ML Drift WebGPU input",
            port.dtype == ml_drift::DataType::kInt32
                ? upload(IndexTensor(port.shape, inputs[i]))
                : upload(InputTensor(port.shape, inputs[i])));
    }
    Check("Enqueue ML Drift WebGPU graph", inference_.Execute(environment_));
    for (size_t i = 0; i < output_ids.size(); ++i) {
      Download(output_ports[i], outputs[i],
               [&](auto* tensor) { return inference_.GetOutputTensor(environment_, output_ids[i], tensor); },
               "Read ML Drift WebGPU output");
      CheckDevice();
    }
  }

private:
  void CheckDevice() const {
#ifdef __EMSCRIPTEN__
    char message[512]{};
    if (NxrtWebGpuBrowserError(environment_.device().Get(), message,
                             sizeof(message))) {
      throw std::runtime_error("The browser WebGPU device reported an error: " +
                               std::string(message));
    }
#else
    if (environment_.GetDeviceUnhandledErrorsTotalCount() != 0) {
      throw std::runtime_error(
          "The ML Drift WebGPU device reported an error; inspect the Dawn "
          "diagnostic and recreate the session");
    }
#endif
  }

  ml_drift::webgpu::Environment environment_;
  ml_drift::webgpu::InferenceContext inference_;
};

} // namespace

std::unique_ptr<Backend> CreateBackend() {
  return std::make_unique<WebGpuBackend>();
}

} // namespace nxrt_drift

namespace nxrt_drift_ffi {
const char *BackendName() { return "webgpu"; }
}
