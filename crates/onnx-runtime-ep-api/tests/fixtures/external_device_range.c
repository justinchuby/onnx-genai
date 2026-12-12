#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int wheel_configured;

uint32_t nxrt_ep_configure_v1(const char *const *keys, const char *const *values, size_t count) {
    if (count != 1 || strcmp(keys[0], "cuda.wheel_search_paths") ||
        strcmp(values[0], "/fixture/site-packages"))
        return 1;
    wheel_configured = 1;
    return 0;
}

void *nxrt_ep_validate_external_device_range_v1(void *stream, uintptr_t address, size_t bytes) {
    if (!stream || !address || bytes != sizeof(uint32_t)) {
        abort();
    }
    return NULL;
}

void *nxrt_ep_cuda_legacy_stream_fence_v1(
    void *(*create_status)(int, const char *), uint32_t ordinal,
    uintptr_t address, size_t bytes) {
    if (!wheel_configured)
        return create_status(1, "configure wheel roots before calling the standalone fence");
    if (ordinal != 3)
        return create_status(1, "fake legacy stream could not be fenced");
    if ((address || bytes) && (address != 42 || bytes != 4))
        return create_status(1, "fake range is outside the selected primary context");
    return NULL;
}
