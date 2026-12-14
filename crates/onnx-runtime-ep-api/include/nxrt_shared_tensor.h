#ifndef NXRT_SHARED_TENSOR_H
#define NXRT_SHARED_TENSOR_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NXRT_SHARED_TENSOR_VERSION 2u

/* Callbacks return 0 on success and a negative code with a NUL-terminated
 * diagnostic on error. Failure transfers no ownership. dtype is an ONNX
 * TensorProto data type. Allocate returns a unique tensor owner and a dense,
 * writable device binding address valid for the requested number of bytes.
 * Finish all device work before releasing the owner. Releases are synchronous.
 * Allocator contexts can move between threads; the host serializes allocations.
 * Independent tensor owners may be released concurrently.
 *
 * Before calling nxrt_get_shared_tensor_allocator, the caller MUST initialize
 * out->struct_size = sizeof(NxrtSharedTensorApi) and
 * out->version = NXRT_SHARED_TENSOR_VERSION. Future extensions append optional
 * trailing callbacks gated by struct_size. */
typedef struct NxrtSharedTensorApi {
  uint32_t struct_size;
  uint32_t version;
  void *context;
  int32_t (*allocate)(void *context, int32_t dtype, size_t bytes, void **owner,
                      void **data, char *error, size_t error_capacity);
  void (*release_tensor)(void *owner);
  void (*release_allocator)(void *context);
  /* Optional trailing capability queries (NULL means unsupported / device-only).
   * supports_dtype returns 1 if allocate supports the ONNX dtype and 0 otherwise.
   * is_host_accessible returns 1 if allocate returns CPU-accessible Host pointers
   * safe for direct Host reads/writes, and 0 if allocations are device-only. */
  int32_t (*supports_dtype)(void *context, int32_t dtype);
  int32_t (*is_host_accessible)(void *context);
} NxrtSharedTensorApi;

/* Return 1 if the selected registration has no allocator. On success the
 * caller owns context and retains this plugin until all owners are released. */
int32_t nxrt_get_shared_tensor_allocator(uint32_t version,
                                        const char *registration,
                                        NxrtSharedTensorApi *out, char *error,
                                        size_t error_capacity);

#ifdef __cplusplus
}
#endif
#endif
