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
  std::vector<nxrt_drift::InputPort> input_ports;
  std::vector<ml_drift::BHWC> output_shapes;
  std::vector<ml_drift::ValueId> inputs;
  std::vector<ml_drift::ValueId> outputs;

  explicit NxrtDriftGraph(std::unique_ptr<nxrt_drift::Backend> backend)
      : backend(std::move(backend)) {}
};

namespace nxrt_drift {
void Check(const char *action, const absl::Status &status) {
  if (!status.ok()) {
    throw std::runtime_error(std::string(action) + ": " + status.ToString());
  }
}

ml_drift::TensorFloat32 InputTensor(const ml_drift::BHWC &shape,
                                    const void *input) {
  ml_drift::TensorFloat32 tensor;
  tensor.shape = shape;
  const auto *values = static_cast<const float *>(input);
  tensor.data.assign(values, values + shape.DimensionsProduct());
  return tensor;
}

ml_drift::TensorInt32 IndexTensor(const ml_drift::BHWC &shape,
                                 const void *input) {
  ml_drift::TensorInt32 tensor;
  tensor.shape = shape;
  const auto *values = static_cast<const int32_t *>(input);
  tensor.data.assign(values, values + shape.DimensionsProduct());
  return tensor;
}

void CopyOutput(const ml_drift::BHWC &shape,
                const ml_drift::TensorFloat32 &tensor, float *output) {
  if (tensor.data.size() != static_cast<size_t>(shape.DimensionsProduct())) {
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
    const BHWC geometry(1, 1, 1, Channels(shape, rank));
    auto graph =
        std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32,
                            TensorStorageType::kBuffer);
    std::vector<TensorHandle> values;
    values.reserve(input_count + node_count);
    for (uint32_t i = 0; i < input_count; ++i) {
      values.push_back(builder.AddTensor(geometry, DataType::kFloat32));
      graph->inputs.push_back(values.back().id);
    }
    for (size_t i = 0; i < node_count; ++i) {
      const auto &node = nodes[i];
      OperationType op;
      bool unary = false;
      switch (node.op) {
      case NXRT_DRIFT_ADD:
        op = OperationType::kAdd;
        break;
      case NXRT_DRIFT_MUL:
        op = OperationType::kMul;
        break;
      case NXRT_DRIFT_DIV:
        op = OperationType::kDiv;
        break;
      case NXRT_DRIFT_POW:
        op = OperationType::kPow;
        break;
      case NXRT_DRIFT_COS:
        op = OperationType::kCos;
        unary = true;
        break;
      case NXRT_DRIFT_SIN:
        op = OperationType::kSin;
        unary = true;
        break;
      case NXRT_DRIFT_NEG:
        op = OperationType::kNeg;
        unary = true;
        break;
      case NXRT_DRIFT_SIGMOID:
        op = OperationType::kSigmoid;
        unary = true;
        break;
      case NXRT_DRIFT_SQRT:
        op = OperationType::kSqrt;
        unary = true;
        break;
      default:
        throw std::invalid_argument("ML Drift node operation is unsupported");
      }
      if (node.left >= values.size() || (!unary && node.right >= values.size())) {
        throw std::invalid_argument(
            "ML Drift node input must refer to an earlier value");
      }
      values.push_back(unary
          ? builder.Elementwise(values[node.left], op)
          : builder.Elementwise(values[node.left], values[node.right], op));
    }
    for (size_t i = 0; i < output_count; ++i) {
      if (outputs[i] < input_count || outputs[i] >= values.size()) {
        throw std::invalid_argument(
            "ML Drift graph output must refer to a computed value");
      }
      graph->outputs.push_back(values[outputs[i]].id);
    }

    graph->input_ports.assign(input_count, {geometry});
    graph->output_shapes.assign(output_count, geometry);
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

extern "C" NxrtDriftGraph *
nxrt_drift_compile_matmul(int32_t batch, int32_t right_batch, int32_t rows,
                         int32_t inner, int32_t columns, char *error,
                         size_t error_size) {
  try {
    using namespace ml_drift;
    if (right_batch != 1 && right_batch != batch) {
      throw std::invalid_argument("ML Drift MatMul requires equal batches or a shared right matrix");
    }
    const int32_t left_dims[] = {batch, rows, inner};
    const int32_t right_dims[] = {right_batch, inner, columns};
    const int32_t output_dims[] = {batch, rows, columns};
    Channels(left_dims, 3);
    Channels(right_dims, 3);
    Channels(output_dims, 3);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const BHWC left_shape(1, batch, rows, inner);
    const BHWC right_shape(1, right_batch, inner, columns);
    const BHWC output_shape(1, batch, rows, columns);
    const auto left = builder.AddTensor(left_shape, DataType::kFloat32);
    const auto right = builder.AddTensor(right_shape, DataType::kFloat32);
    const auto output = builder.BatchedMatMul(left, right);
    nxrt_drift::Check("Lower ML Drift MatMul", output.status());
    graph->inputs = {left.id, right.id};
    graph->outputs = {output->id};
    graph->input_ports = {{left_shape}, {right_shape}};
    graph->output_shapes = {output_shape};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift MatMul",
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

extern "C" NxrtDriftGraph *
nxrt_drift_compile_gather(int32_t rows, int32_t columns, int32_t count,
                         char *error, size_t error_size) {
  try {
    using namespace ml_drift;
    const int32_t data_dims[] = {rows, columns};
    const int32_t output_dims[] = {count, columns};
    Channels(data_dims, 2);
    Channels(output_dims, 2);
    auto graph = std::make_unique<NxrtDriftGraph>(nxrt_drift::CreateBackend());
    GpuModelBuilder builder(graph->backend->Info(), ModelHints(),
                            CalculationsPrecision::kF32, TensorStorageType::kBuffer);
    const BHWC data_shape(1, 1, rows, columns);
    const BHWC index_shape(1, 1, 1, count);
    const auto data = builder.AddTensor(data_shape, DataType::kFloat32);
    const auto indices = builder.AddTensor(index_shape, DataType::kInt32);
    const auto output = builder.Gather(data, indices, Axis::kWidth);
    graph->inputs = {data.id, indices.id};
    graph->outputs = {output.id};
    graph->input_ports = {{data_shape}, {index_shape, DataType::kInt32}};
    graph->output_shapes = {BHWC(1, 1, count, columns)};
    GpuModel model;
    nxrt_drift::Check("Finalize ML Drift Gather",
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

extern "C" int nxrt_drift_run(NxrtDriftGraph *graph, const void *const *inputs,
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
    graph->backend->Run(graph->input_ports, graph->output_shapes,
                        graph->inputs, graph->outputs, inputs, outputs);
    return 0;
  } catch (const std::exception &failure) {
    SetError(error, error_size, failure.what());
    return 1;
  }
}

extern "C" void nxrt_drift_release(NxrtDriftGraph *graph) { delete graph; }
