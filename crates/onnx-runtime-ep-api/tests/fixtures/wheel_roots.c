#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Opaque factory storage; the zero version is rejected before callbacks. */
static void *invalid_factory[64];
static int configured;

#if HAS_HOOK
static int governed_factory_live;

uint32_t nxrt_ep_create_governed_factory_v1(uint32_t ordinal, const char *name,
                                           const void *api, void **factory) {
    *factory = NULL;
    if (ordinal == 8 && !governed_factory_live) {
        governed_factory_live = 1;
        *factory = invalid_factory;
        return 0; /* Deliberate invalid success: the host must still reject. */
    }
    return ordinal == 7 && name && !strcmp(name, "fixture") && api ? 73 : 74;
}

void *ReleaseEpFactory(void *factory) {
    if (factory == invalid_factory)
        governed_factory_live = 0;
    return NULL;
}
#endif

#if HAS_HOOK
uint32_t nxrt_ep_configure_v1(const char *const *keys, const char *const *values, size_t count) {
    if (count != 1 || strcmp(keys[0], "fixture.roots") || strcmp(values[0], "/wheel-b:/wheel-a"))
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
