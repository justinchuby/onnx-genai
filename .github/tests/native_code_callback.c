#include <stdint.h>
#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
EXPORT uint32_t nxrt_callback_roundtrip(void (*release)(void*), void* context) {
  release(context);
  /* This access and return execute after the last export owner was released. */
  static volatile uint32_t after_release = 41;
  return after_release + 1;
}
