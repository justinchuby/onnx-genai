#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

void *nxrt_ep_validate_external_device_range_v1(void *stream, uintptr_t address, size_t bytes) {
    if (!stream || !address || bytes != sizeof(uint32_t)) {
        abort();
    }
    return NULL;
}
