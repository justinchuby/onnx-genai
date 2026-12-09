#include "drift_backend.h"

#include <emscripten.h>

#include <array>
#include <cstdio>

extern "C" EMSCRIPTEN_KEEPALIVE int nxrt_browser_backend_smoke() {
  const int32_t dims[] = {1, 1, 1, 4};
  char error[1024]{};
  const NxrtDriftNode add{NXRT_DRIFT_ADD, 0, 1};
  const uint32_t output = 2;
  auto *graph = nxrt_drift_compile(dims, 4, 2, &add, 1, &output,
                                    1, error, sizeof(error));
  if (!graph) {
    std::fprintf(stderr, "compile Drift WebGPU Add: %s\n", error);
    return 1;
  }
  std::array<float, 4> left{1, 2.5, -3, 4}, right{5, -2.5, 7, 9}, found{};
  const void *inputs[] = {left.data(), right.data()};
  void *outputs[] = {found.data()};
  auto result = nxrt_drift_run(graph, inputs, outputs, error, sizeof(error));
  nxrt_drift_release(graph);
  if (result != 0) {
    std::fprintf(stderr, "run Drift WebGPU Add: %s\n", error);
    return 2;
  }
  if (found != std::array<float, 4>{6, 0, 4, 13}) {
    std::fprintf(stderr, "incorrect GPU result: [%g, %g, %g, %g]\n",
                 found[0], found[1], found[2], found[3]);
    return 3;
  }
  std::puts("PASS production ML Drift WebGPU backend Add dispatch and asynchronous GPU readback");
  return 0;
}
