#import <Metal/Metal.h>

#include <cstdio>
#include <memory>
#include <vector>

#include "drift_backend.h"

namespace {
bool Run(int32_t channels) {
  const int32_t shape[] = {1, channels};
  const NxrtDriftNode nodes[] = {{NXRT_DRIFT_ADD, 0, 1}, {NXRT_DRIFT_MUL, 2, 1}};
  const uint32_t result[] = {3};
  char error[1024]{};
  using Graph = std::unique_ptr<NxrtDriftGraph, decltype(&nxrt_drift_release)>;
  Graph graph(nxrt_drift_compile(shape, 2, 2, nodes, 2, result, 1,
                                 error, sizeof(error)), nxrt_drift_release);
  if (!graph) {
    std::fprintf(stderr, "Compile: %s\n", error);
    return false;
  }
  std::vector<float> a(channels), b(channels), output(channels);
  const float* inputs[] = {a.data(), b.data()};
  float* outputs[] = {output.data()};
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
      const float expected = (a[i] + b[i]) * b[i];
      if (output[i] != expected) {
        std::fprintf(stderr, "Output %d for %d channels: got %g, expected %g\n",
                     i, channels, output[i], expected);
        return false;
      }
    }
  }
  std::printf("PASS: %d FP32 channels, 3 runs on one compiled subgraph\n", channels);
  return true;
}
}  // namespace

int main() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      std::fprintf(stderr, "No Metal device found. Run on a Metal-capable Mac.\n");
      return 1;
    }
    std::printf("Metal device: %s\n", device.name.UTF8String);
    return Run(5) && Run(16) ? 0 : 1;
  }
}
