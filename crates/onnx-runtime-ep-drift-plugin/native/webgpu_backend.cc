#include "drift_backend.h"

#include "backend_internal.h"

#include <stdexcept>

#include "ml_drift/webgpu/environment.h"
#include "ml_drift/webgpu/inference_context.h"

namespace nxrt_drift {
namespace {

class WebGpuBackend final : public Backend {
public:
  WebGpuBackend() {
    Check(
        "Select a WebGPU adapter for ML Drift (check Dawn and the GPU driver)",
        environment_.Initialize());
    wgpu::AdapterInfo adapter_info;
    if (environment_.device().GetAdapterInfo(&adapter_info) !=
        wgpu::Status::Success) {
      throw std::runtime_error(
          "ML Drift could not identify the selected WebGPU adapter");
    }
    if (adapter_info.adapterType == wgpu::AdapterType::CPU) {
      throw std::runtime_error("ML Drift WebGPU requires a GPU adapter; Dawn "
                               "selected a CPU adapter");
    }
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

  void Run(const std::vector<InputPort>& input_ports,
           const std::vector<ml_drift::BHWC>& output_shapes,
           const std::vector<ml_drift::ValueId> &input_ids,
           const std::vector<ml_drift::ValueId> &output_ids,
           const void *const *inputs, float *const *outputs) override {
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
    ml_drift::TensorFloat32 tensor;
    for (size_t i = 0; i < output_ids.size(); ++i) {
      tensor.shape = output_shapes[i];
      Check("Read ML Drift WebGPU output",
            inference_.GetOutputTensor(environment_, output_ids[i], &tensor));
      CheckDevice();
      CopyOutput(output_shapes[i], tensor, outputs[i]);
    }
  }

private:
  void CheckDevice() const {
    if (environment_.GetDeviceUnhandledErrorsTotalCount() != 0) {
      throw std::runtime_error(
          "The ML Drift WebGPU device reported an error; inspect the Dawn "
          "diagnostic and recreate the session");
    }
  }

  ml_drift::webgpu::Environment environment_;
  ml_drift::webgpu::InferenceContext inference_;
};

} // namespace

std::unique_ptr<Backend> CreateBackend() {
  return std::make_unique<WebGpuBackend>();
}

} // namespace nxrt_drift

extern "C" const char *nxrt_drift_backend_name() { return "webgpu"; }
