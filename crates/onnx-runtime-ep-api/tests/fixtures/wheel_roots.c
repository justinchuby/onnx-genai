#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Opaque factory storage; the zero version is rejected before callbacks. */
static void *invalid_factory[64];
static int configured;

#if HAS_HOOK
uint32_t nxrt_cuda_set_wheel_search_paths_v1(const char *const *roots, size_t count) {
    if (count != 2 || strcmp(roots[0], "/wheel-b") || strcmp(roots[1], "/wheel-a"))
        return 1;
    configured = 1;
    return 0;
}
#endif

void *CreateEpFactories(const char *name, const void *api, const void *logger,
                        void **factories, size_t capacity, size_t *count) {
    *count = 0;
    if (configured && capacity) {
        factories[0] = invalid_factory;
        *count = 1;
    }
    return NULL;
}
