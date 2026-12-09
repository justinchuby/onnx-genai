#include "mldrift.h"

#include <emscripten.h>

#include <array>
#include <cstdio>
#include <memory>

extern "C" EMSCRIPTEN_KEEPALIVE int nxrt_browser_backend_smoke() {
  const auto *api = nxrt_drift_api_v3();
  if (!api) {
    std::fputs("load Drift WebGPU v3: no primitive API table\n", stderr);
    return 1;
  }
  char message[1024]{};
  const NxrtDriftError error{message, sizeof(message)};
  const auto check = [&](const char *step, NxrtDriftStatus status) {
    if (status == NXRT_DRIFT_FFI_OK) return true;
    std::fprintf(stderr, "Drift WebGPU v3 %s (status %d): %s\n", step, status,
                 message);
    return false;
  };

  NxrtDriftDevice *raw_device = nullptr;
  if (!check("open device", api->open_device(0, &raw_device, error))) return 1;
  const std::unique_ptr<NxrtDriftDevice, decltype(api->release_device)> device(
      raw_device, api->release_device);

  NxrtDriftBuilder *raw_builder = nullptr;
  if (!check("create builder", api->create_builder(device.get(), &raw_builder, error)))
    return 1;
  const std::unique_ptr<NxrtDriftBuilder, decltype(api->release_builder)> builder(
      raw_builder, api->release_builder);
  const NxrtDriftTensorDesc tensor{{1, 1, 1, 4}, NXRT_DRIFT_FFI_F32};
  NxrtDriftValue lhs, rhs, sum;
  if (!check("bind left tensor", api->input(builder.get(), &tensor, &lhs, error)) ||
      !check("bind right tensor", api->input(builder.get(), &tensor, &rhs, error)) ||
      !check("add FP32 tensors",
             api->binary(builder.get(), NXRT_DRIFT_FFI_ADD, lhs, rhs, &sum, error)))
    return 1;
  NxrtDriftExecutable *raw_executable = nullptr;
  if (!check("compile Add", api->compile(builder.get(), &sum, 1, &raw_executable, error)))
    return 1;
  const std::unique_ptr<NxrtDriftExecutable, decltype(api->release_executable)> executable(
      raw_executable, api->release_executable);

  const std::array<float, 4> left{1, 2.5, -3, 4}, right{5, -2.5, 7, 9};
  constexpr size_t bytes = sizeof(left);
  using Buffer = std::unique_ptr<NxrtDriftBuffer, decltype(api->release_buffer)>;
  const auto import = [&](const std::array<float, 4> &host) {
    NxrtDriftBuffer *raw = nullptr;
    if (!check("import immutable input",
               api->import_host_buffer(device.get(), host.data(), bytes, &raw, error)))
      return Buffer(nullptr, api->release_buffer);
    return Buffer(raw, api->release_buffer);
  };
  const auto left_buffer = import(left);
  const auto right_buffer = import(right);
  if (!left_buffer || !right_buffer) return 1;
  NxrtDriftBuffer *raw_output = nullptr;
  if (!check("allocate output", api->allocate_buffer(device.get(), bytes, 1, &raw_output, error)))
    return 1;
  const Buffer output(raw_output, api->release_buffer);

  const NxrtDriftBufferSpan inputs[]{ {left_buffer.get(), 0, bytes},
                                     {right_buffer.get(), 0, bytes} };
  const NxrtDriftBufferSpan destination{output.get(), 0, bytes};
  const NxrtDriftDispatch dispatch{executable.get(), inputs, 2, &destination, 1};
  std::array<float, 4> found{};
  if (!check("execute Add", api->execute(device.get(), &dispatch, 1, error)) ||
      !check("read output", api->read_buffer(destination, found.data(), error)))
    return 2;
  if (found != std::array<float, 4>{6, 0, 4, 13}) {
    std::fprintf(stderr, "incorrect WebGPU v2 result: [%g, %g, %g, %g]\n",
                 found[0], found[1], found[2], found[3]);
    return 3;
  }
  std::puts("PASS production ML Drift WebGPU v3 Add dispatch and asynchronous GPU readback");
  return 0;
}
