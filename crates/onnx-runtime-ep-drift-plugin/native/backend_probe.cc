#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "drift_backend.h"

namespace {
bool Run(int32_t channels) {
  const int32_t shape[] = {1, channels};
  const NxrtDriftNode nodes[] = {{NXRT_DRIFT_ADD, 0, 1},
                                 {NXRT_DRIFT_MUL, 2, 1}};
  const uint32_t result[] = {2, 3};
  char error[1024]{};
  using Graph = std::unique_ptr<NxrtDriftGraph, decltype(&nxrt_drift_release)>;
  Graph graph(nxrt_drift_compile(shape, 2, 2, nodes, 2, result, 2, error,
                                 sizeof(error)),
              nxrt_drift_release);
  if (!graph) {
    std::fprintf(stderr, "Compile: %s\n", error);
    return false;
  }
  std::vector<float> a(channels), b(channels), sum(channels), output(channels);
  const void *inputs[] = {a.data(), b.data()};
  void *outputs[] = {sum.data(), output.data()};
  for (int run = 0; run < 3; ++run) {
    for (int i = 0; i < channels; ++i) {
      a[i] = i - run;
      b[i] = 2 * i + run + 1;
    }
    if (nxrt_drift_run(graph.get(), inputs, outputs, error, sizeof(error))) {
      std::fprintf(stderr, "Run: %s\n", error);
      return false;
    }
    for (int i = 0; i < channels; ++i) {
      const float expected_sum = a[i] + b[i];
      const float expected = expected_sum * b[i];
      if (sum[i] != expected_sum) {
        std::fprintf(stderr,
                     "Add output %d for %d channels: got %g, expected %g\n", i,
                     channels, sum[i], expected_sum);
        return false;
      }
      if (output[i] != expected) {
        std::fprintf(stderr, "Output %d for %d channels: got %g, expected %g\n",
                     i, channels, output[i], expected);
        return false;
      }
    }
  }
  std::printf("PASS: %d FP32 channels, 3 runs on one compiled subgraph\n",
              channels);
  return true;
}
bool RejectBadRegionGeometry() {
  const int32_t input_shapes[] = {1, 1, 2, 3, 1, 1, 3, 4};
  const float *constants[] = {nullptr, nullptr};
  const uint32_t outputs[] = {2};
  const NxrtDriftRegionNode rows[] = {
      {{NXRT_DRIFT_REGION_MATMUL, 0, 1}, {1, 1, 1, 1}, {1, 1, 2, 3, 4}},
      {{NXRT_DRIFT_REGION_CONCAT, 0, 1}, {1, 1, 5, 3}, {2}},
  };
  const char *expected[] = {"MatMul result dimensions",
                            "Concat has inconsistent dimensions"};
  for (size_t i = 0; i < 2; ++i) {
    char error[1024]{};
    auto *graph =
        nxrt_drift_compile_region(input_shapes, 2, constants, &rows[i], 1,
                                  outputs, 1, error, sizeof(error));
    if (graph || !std::strstr(error, expected[i])) {
      nxrt_drift_release(graph);
      std::fprintf(stderr, "Malformed region instruction %zu: %s\n", i, error);
      return false;
    }
  }
  std::puts("PASS: malformed region MatMul and Concat geometry rejected");
  return true;
}
bool SharedTensorHandoff() {
  if (std::strcmp(nxrt_drift_backend_name(), "metal") != 0)
    return true;
  constexpr size_t count = 2 * 3 * 4 * 5;
  const int32_t inputs_shape[] = {2, 3, 4, 5, 2, 3, 4, 5};
  const NxrtDriftRegionNode node = {{NXRT_DRIFT_ADD, 0, 1}, {2, 3, 4, 5}, {}};
  const uint32_t output_slot = 2;
  const float *constants[] = {nullptr, nullptr};
  char error[1024]{};
  using Graph = std::unique_ptr<NxrtDriftGraph, decltype(&nxrt_drift_release)>;
  using Shared = std::unique_ptr<NxrtDriftSharedTensor,
                                 decltype(&nxrt_drift_release_shared_tensor)>;
  Graph first(nxrt_drift_compile_region(inputs_shape, 2, constants, &node, 1,
                                        &output_slot, 1, error, sizeof(error)),
              nxrt_drift_release);
  Graph next(nxrt_drift_compile_region(inputs_shape, 2, constants, &node, 1,
                                       &output_slot, 1, error, sizeof(error)),
             nxrt_drift_release);
  void *cache_data = nullptr, *final_data = nullptr;
  Shared cache(nxrt_drift_allocate_shared_tensor(
                   count * sizeof(float), &cache_data, error, sizeof(error)),
               nxrt_drift_release_shared_tensor);
  Shared result(nxrt_drift_allocate_shared_tensor(
                    count * sizeof(float), &final_data, error, sizeof(error)),
                nxrt_drift_release_shared_tensor);
  if (!first || !next || !cache || !result) {
    std::fprintf(stderr, "Shared cache setup: %s\n", error);
    return false;
  }
  std::vector<float> left(count), right(count);
  for (size_t i = 0; i < count; ++i) {
    left[i] = float(i) + 1;
    right[i] = 2 * float(i % 7) - 7;
  }
  const void *first_inputs[] = {left.data(), right.data()};
  const void *next_inputs[] = {cache_data, right.data()};
  void *first_outputs[] = {cache_data};
  void *next_outputs[] = {final_data};
  void *wrong_data = nullptr;
  Shared wrong_size(
      nxrt_drift_allocate_shared_tensor((count - 1) * sizeof(float),
                                        &wrong_data, error, sizeof(error)),
      nxrt_drift_release_shared_tensor);
  void *wrong_outputs[] = {wrong_data};
  if (!wrong_size ||
      nxrt_drift_run(first.get(), first_inputs, wrong_outputs, error,
                     sizeof(error)) == 0 ||
      !std::strstr(error, "does not match the Metal buffer length")) {
    std::fprintf(stderr,
                 "Expected Metal to reject an undersized shared output: %s\n",
                 error);
    return false;
  }
  if (nxrt_drift_run(first.get(), first_inputs, first_outputs, error,
                     sizeof(error)) ||
      nxrt_drift_run(next.get(), next_inputs, next_outputs, error,
                     sizeof(error))) {
    std::fprintf(stderr, "GPU shared cache handoff: %s\n", error);
    return false;
  }
  uint64_t reads = 0, writes = 0, result_writes = 0;
  nxrt_drift_shared_tensor_transfers(cache.get(), &reads, &writes);
  nxrt_drift_shared_tensor_transfers(result.get(), nullptr, &result_writes);
  if (reads != 1 || writes != 1 || result_writes != 1) {
    std::fprintf(
        stderr,
        "Shared cache was not passed between Metal graphs on the GPU\n");
    return false;
  }
  const auto *values = static_cast<const float *>(final_data);
  for (size_t i = 0; i < count; ++i) {
    if (values[i] != left[i] + 2 * right[i]) {
      std::fprintf(stderr, "Shared cache produced incorrect data at %zu\n", i);
      return false;
    }
  }
  std::puts(
      "PASS: Metal reused a shared tensor between graphs with padded channels");
  return true;
}
bool CheckShortAttention() {
  constexpr int width = 3, heads = 2, keys = 5, channels = 2;
  const int32_t shapes[] = {1, heads, 1,    width,    1, 1, width, keys,
                            1, heads, keys, channels, 1, 1, 1,     keys};
  const NxrtDriftRegionNode nodes[] = {
      {{NXRT_DRIFT_REGION_MATMUL, 0, 1},
       {1, heads, 1, keys},
       {heads, 1, 1, width, keys}},
      {{NXRT_DRIFT_ADD, 4, 3}, {1, heads, 1, keys}, {}},
      {{NXRT_DRIFT_REGION_SOFTMAX, 5, 0}, {1, heads, 1, keys}, {}},
      {{NXRT_DRIFT_REGION_MATMUL, 6, 2},
       {1, heads, 1, channels},
       {heads, heads, 1, keys, channels}},
  };
  const uint32_t output_ids[] = {7, 6};
  const float *constants[] = {nullptr, nullptr, nullptr, nullptr};
  char error[1024]{};
  using Graph = std::unique_ptr<NxrtDriftGraph, decltype(&nxrt_drift_release)>;
  Graph graph(nxrt_drift_compile_region(shapes, 4, constants, nodes, 4,
                                        output_ids, 2, error, sizeof(error)),
              nxrt_drift_release);
  const float q[] = {1, 2, 3, -1, 1, 0};
  const float k[] = {1, 0, 1, 2, 3, 0, 1, 2, -1, 0, 2, 2, 0, 1, 2};
  const float mask[] = {0, -1, 0, -9, -4};
  std::vector<float> v(heads * keys * channels);
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = float(i) * 0.25f;
  float result[heads * channels]{}, probabilities[heads * keys]{};
  const void *inputs[] = {q, k, v.data(), mask};
  void *outputs[] = {result, probabilities};
  if (!graph ||
      nxrt_drift_run(graph.get(), inputs, outputs, error, sizeof(error))) {
    std::fprintf(stderr, "Short attention: %s\n", error);
    return false;
  }
  for (int head = 0; head < heads; ++head) {
    float scores[keys];
    for (int key = 0; key < keys; ++key) {
      scores[key] = mask[key];
      for (int input = 0; input < width; ++input) {
        scores[key] += q[head * width + input] * k[input * keys + key];
      }
    }
    const float max_score = *std::max_element(scores, scores + keys);
    float sum = 0;
    for (auto &score : scores) {
      score = std::exp(score - max_score);
      sum += score;
    }
    for (int key = 0; key < keys; ++key) {
      if (std::abs(scores[key] / sum - probabilities[head * keys + key]) >
          0.00001f) {
        std::fprintf(
            stderr,
            "Short attention changed a separately requested Softmax output\n");
        return false;
      }
    }
    for (int channel = 0; channel < channels; ++channel) {
      float expected = 0;
      for (int key = 0; key < keys; ++key) {
        expected +=
            scores[key] / sum * v[(head * keys + key) * channels + channel];
      }
      if (std::abs(expected - result[head * channels + channel]) > 0.00001f) {
        std::fprintf(stderr, "Short attention output differs from reference\n");
        return false;
      }
    }
  }
  std::puts("PASS: short masked attention with shared keys, channel padding, "
            "and exposed Softmax");
  return true;
}
bool CheckCompareSelect() {
  const int32_t shapes[] = {1, 1, 2, 3, 1, 1, 1, 3,
                            1, 1, 1, 1, 1, 1, 2, 3};
  const NxrtDriftRegionNode node{
      {NXRT_DRIFT_REGION_COMPARE_SELECT, 0, 1}, {1, 1, 2, 3}, {2, 3}};
  const uint32_t output_id = 4;
  const float *constants[] = {nullptr, nullptr, nullptr, nullptr};
  char error[1024]{};
  using Graph = std::unique_ptr<NxrtDriftGraph, decltype(&nxrt_drift_release)>;
  Graph graph(nxrt_drift_compile_region(shapes, 4, constants, &node, 1,
                                       &output_id, 1, error, sizeof(error)),
              nxrt_drift_release);
  const float a[] = {0, 1, 2, 0, 2, 1};
  const float b[] = {0, 1, 1};
  const float yes = -9;
  const float no[] = {1, 2, 3, 4, 5, 6};
  float result[6]{};
  const float expected[] = {-9, -9, 3, -9, 5, -9};
  const void *inputs[] = {a, b, &yes, no};
  void *outputs[] = {result};
  if (!graph ||
      nxrt_drift_run(graph.get(), inputs, outputs, error, sizeof(error))) {
    std::fprintf(stderr, "Broadcast CompareSelect: %s\n", error);
    return false;
  }
  if (!std::equal(result, result + 6, expected)) {
    std::fputs("Broadcast CompareSelect output differs from reference\n", stderr);
    return false;
  }
  std::puts("PASS: fused broadcast CompareSelect");
  return true;
}
} // namespace

int main() {
  return Run(5) && Run(16) && RejectBadRegionGeometry() &&
                 SharedTensorHandoff() && CheckShortAttention() && CheckCompareSelect()
             ? 0
             : 1;
}
