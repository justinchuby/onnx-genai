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
} // namespace

int main() { return Run(5) && Run(16) && RejectBadRegionGeometry() ? 0 : 1; }
