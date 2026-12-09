#include "drift_ffi_internal.h"

extern "C" const NxrtDriftApiV2 *nxrt_drift_api_v2() {
  using namespace nxrt_drift_ffi;
  static constexpr NxrtDriftApiV2 api{
      .backend_name = nxrt_drift_backend_name,
      .open_device = OpenDevice,
      .release_device = ReleaseDevice,
      .device_info = DeviceInfo,
      .allocate_buffer = AllocateBuffer,
      .import_host_buffer = ImportHostBuffer,
      .release_buffer = ReleaseBuffer,
      .buffer_host_address = BufferHostAddress,
      .write_buffer = WriteBuffer,
      .read_buffer = ReadBuffer,
      .create_builder = CreateBuilder,
      .release_builder = ReleaseBuilder,
      .input = Input,
      .constant = Constant,
      .reshape = Reshape,
      .transpose = Transpose,
      .tile = Tile,
      .concat = Concat,
      .slice = Slice,
      .pad = Pad,
      .unary = Unary,
      .binary = Binary,
      .reduce = Reduce,
      .softmax = Softmax,
      .matmul = Matmul,
      .rms_normalization = RmsNormalization,
      .fully_connected = FullyConnected,
      .cast_words = CastWords,
      .value_desc = ValueDesc,
      .shader = Shader,
      .compile = Compile,
      .release_executable = ReleaseExecutable,
      .execute = Execute,
  };
  return &api;
}
