#include "drift_backend.h"

#include "backend_internal.h"

#include "ml_drift/cl/environment.h"
#include "ml_drift/cl/inference_context.h"
#include "ml_drift/cl/opencl_wrapper.h"

namespace nxrt_drift {
namespace {

class OpenCLBackend final : public Backend {
public:
  OpenCLBackend() {
    Check("Load OpenCL for ML Drift (install an OpenCL GPU driver)",
          ml_drift::cl::LoadOpenCL());
    Check("Select an OpenCL GPU for ML Drift (install an OpenCL GPU driver)",
          ml_drift::cl::CreateEnvironment(&environment_));
  }

  const ml_drift::GpuInfo &Info() const override {
    return environment_.device().GetInfo();
  }

  void Compile(const ml_drift::CreateGpuModelInfo &options,
               ml_drift::GpuModel &model) override {
    Check("Compile ML Drift OpenCL graph",
          inference_.InitFromGpuModel(options, &model, &environment_));
  }

  void Run(const std::vector<InputPort>& input_ports,
           const std::vector<ml_drift::BHWC>& output_shapes,
           const std::vector<ml_drift::ValueId> &input_ids,
           const std::vector<ml_drift::ValueId> &output_ids,
           const void *const *inputs, float *const *outputs) override {
    auto *queue = environment_.queue();
    for (size_t i = 0; i < input_ids.size(); ++i) {
      const auto& port = input_ports[i];
      auto upload = [&](const auto& tensor) { return inference_.SetInputTensor(input_ids[i], tensor, queue); };
      Check("Upload ML Drift OpenCL input",
            port.dtype == ml_drift::DataType::kInt32
                ? upload(IndexTensor(port.shape, inputs[i]))
                : upload(InputTensor(port.shape, inputs[i])));
    }
    Check("Enqueue ML Drift OpenCL graph", inference_.AddToQueue(queue));
    Check("Wait for ML Drift OpenCL graph", queue->WaitForCompletion());
    ml_drift::TensorFloat32 tensor;
    for (size_t i = 0; i < output_ids.size(); ++i) {
      tensor.shape = output_shapes[i];
      Check("Read ML Drift OpenCL output",
            inference_.GetOutputTensor(output_ids[i], queue, &tensor));
      CopyOutput(output_shapes[i], tensor, outputs[i]);
    }
  }

private:
  ml_drift::cl::Environment environment_;
  ml_drift::cl::InferenceContext inference_;
};

} // namespace

std::unique_ptr<Backend> CreateBackend() {
  return std::make_unique<OpenCLBackend>();
}

} // namespace nxrt_drift

extern "C" const char *nxrt_drift_backend_name() { return "opencl"; }
