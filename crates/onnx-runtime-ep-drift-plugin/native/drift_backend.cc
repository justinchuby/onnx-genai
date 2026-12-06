#include "drift_backend.h"
#include "backend_internal.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>

#include "ml_drift/common/gpu_model_builder.h"

struct NxrtDriftGraph {
  std::mutex run_lock;
  std::unique_ptr<nxrt_drift::Backend> backend;
  ml_drift::BHWC shape;
  std::vector<ml_drift::ValueId> inputs;
  std::vector<ml_drift::ValueId> outputs;

  NxrtDriftGraph(std::unique_ptr<nxrt_drift::Backend> backend, int channels)
      : backend(std::move(backend)), shape(1, 1, 1, channels) {}
};

namespace nxrt_drift {
void Check(const char *action, const absl::Status &status) {
  if (!status.ok()) {
    throw std::runtime_error(std::string(action) + ": " + status.ToString());
  }
}

ml_drift::TensorFloat32 InputTensor(const ml_drift::BHWC &shape,
                                    const float *input) {
  ml_drift::TensorFloat32 tensor;
  tensor.shape = shape;
  tensor.data.assign(input, input + shape.c);
  return tensor;
}

void CopyOutput(const ml_drift::BHWC &shape,
                const ml_drift::TensorFloat32 &tensor, float *output) {
  if (tensor.data.size() != static_cast<size_t>(shape.c)) {
    throw std::runtime_error("ML Drift output has an unexpected element count");
  }
  std::copy(tensor.data.begin(), tensor.data.end(), output);
}
} // namespace nxrt_drift

namespace {
void SetError(char *buffer, size_t size, const char *message) {
  if (buffer && size)
    std::snprintf(buffer, size, "%s", message);
}

int Channels(const int32_t *shape, size_t rank) {
  int channels = 1;
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] <= 0 ||
        channels > (std::numeric_limits<int>::max() - 3) / shape[i]) {
      throw std::invalid_argument("ML Drift requires a nonempty FP32 tensor "
                                  "with a representable element count");
    }
    channels *= shape[i];
  }
  return channels;
}
} // namespace

extern "C" NxrtDriftGraph *
nxrt_drift_compile(const int32_t *shape, size_t rank, uint32_t input_count,
                   const NxrtDriftNode *nodes, size_t node_count,
                   const uint32_t *outputs, size_t output_count, char *error,
                   size_t error_size) {
  try {
    using namespace ml_drift;
    if ((!shape && rank) || !input_count || !nodes || !node_count || !outputs ||
        !output_count ||
        node_count > std::numeric_limits<uint32_t>::max() - input_count) {
      throw std::invalid_argument("Invalid ML Drift graph arguments");
    }
    const int channels = Channels(shape, rank);
    auto graph =
        std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend(), channels);
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    std::vector<TensorHandle> values;
    values.reserve(input_count + node_count);
    for (uint32_t i = 0; i < input_count; ++i) {
      values.push_back(builder.AddTensor(graph->shape, DataType::kFloat32));
      graph->inputs.push_back(values.back().id);
    }
    for (size_t i = 0; i < node_count; ++i) {
      const auto &node = nodes[i];
      if (node.left >= values.size() || node.right >= values.size()) {
        throw std::invalid_argument(
            "ML Drift node input must refer to an earlier value");
      }
      OperationType op;
      switch (node.op) {
      case NXRT_DRIFT_ADD:
        op = OperationType::kAdd;
        break;
      case NXRT_DRIFT_MUL:
        op = OperationType::kMul;
        break;
      default:
        throw std::invalid_argument("ML Drift node operation is unsupported");
      }
      values.push_back(
          builder.Elementwise(values[node.left], values[node.right], op));
    }
    for (size_t i = 0; i < output_count; ++i) {
      if (outputs[i] < input_count || outputs[i] >= values.size()) {
        throw std::invalid_argument(
            "ML Drift graph output must refer to a computed value");
      }
      graph->outputs.push_back(values[outputs[i]].id);
    }

    GpuModel model;
    nxrt_drift::Check(
        "Lower ML Drift graph",
        builder.GetGpuModel(graph->inputs, graph->outputs, &model));
    CreateGpuModelInfo options{};
    options.precision = CalculationsPrecision::kF32;
    options.storage_type = TensorStorageType::kBuffer;
    graph->backend->Compile(options, model);
    return graph.release();
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return nullptr;
  }
}

extern "C" int nxrt_drift_run(NxrtDriftGraph *graph, const float *const *inputs,
                              float *const *outputs, char *error,
                              size_t error_size) {
  try {
    if (!graph || !inputs || !outputs) {
      throw std::invalid_argument("Invalid ML Drift run arguments");
    }
    for (size_t i = 0; i < graph->inputs.size(); ++i) {
      if (!inputs[i])
        throw std::invalid_argument("Null ML Drift input");
    }
    for (size_t i = 0; i < graph->outputs.size(); ++i) {
      if (!outputs[i])
        throw std::invalid_argument("Null ML Drift output");
    }
    std::lock_guard<std::mutex> guard(graph->run_lock);
    graph->backend->Run(graph->shape, graph->inputs, graph->outputs, inputs,
                        outputs);
    return 0;
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return 1;
  }
}

extern "C" void nxrt_drift_release(NxrtDriftGraph *graph) { delete graph; }
