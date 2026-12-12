#include <stddef.h>
#include <stdint.h>
#include <string.h>

void *CreateEpFactories(const char *name, const void *api, const void *logger,
                        void **factories, size_t capacity, size_t *count) {
    *count = 0;
    return NULL;
}

#if HAS_HOOK
struct Device {
    uint32_t ordinal;
    const void *context;
    void (*retain)(const void *);
    void (*release)(const void *);
    uint32_t (*reserve)(const void *, uint64_t, uint32_t, uint8_t, void **);
    uint32_t (*resize)(void *, uint64_t, uint8_t);
    void (*drop_lease)(void *);
    uint64_t (*stat)(const void *, uint8_t);
};

static _Alignas(void *) uint32_t factory_version = 27;
static struct Device deferred;
static void *lease;
static int factory_live;
static int configured;

uint32_t nxrt_ep_configure_v1(const char *const *keys, const char *const *values,
                             size_t count) {
    if (count != 1 || strcmp(keys[0], "fixture.roots") ||
        strcmp(values[0], "/wheel-b:/wheel-a"))
        return 1;
    configured = 1;
    return 0;
}

void *nxrt_ep_create_governed_factory_v1(const struct Device *device, const char *name,
                                         const void *api, void **factory) {
    *factory = NULL;
    if (!configured || !api || !name || strcmp(name, "fixture") || device->ordinal != 7 || lease)
        return NULL;
    configured = 0;
    if (device->reserve(device->context, 8, 0, 0, &lease))
        return NULL;
    if (device->resize(lease, 4, 1)) {
        device->drop_lease(lease);
        lease = NULL;
        return NULL;
    }
    deferred = *device;
    deferred.retain(deferred.context);
    factory_live = 1;
    *factory = &factory_version;
    return NULL;
}

void *ReleaseEpFactory(void *factory) {
    if (factory == &factory_version)
        factory_live = 0;
    return NULL;
}

int settle_deferred_lease(void) {
    if (factory_live || !lease)
        return 1;
    deferred.drop_lease(lease);
    lease = NULL;
    deferred.release(deferred.context);
    return 0;
}
#endif
