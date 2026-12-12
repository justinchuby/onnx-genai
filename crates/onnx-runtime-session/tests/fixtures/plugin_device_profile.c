#include "onnxruntime_c_api.h"

static const OrtApi *api;
static OrtHardwareDevice *advertised;

static OrtStatus *discover(OrtEpFactory *factory, const OrtHardwareDevice *const *devices,
                           size_t count, OrtEpDevice **out, size_t capacity, size_t *written) {
    if (count || !capacity)
        return api->CreateStatus(ORT_FAIL, "fixture expected empty enumeration");
    const OrtEpApi *ep_api = api->GetEpApi();
    OrtStatus *status = ep_api->CreateHardwareDevice(
        OrtHardwareDeviceType_GPU, 42, 7, "Fixture", NULL, &advertised);
    if (status)
        return status;
    status = ep_api->CreateEpDevice(factory, advertised, NULL, NULL, out);
    ep_api->ReleaseHardwareDevice(advertised);
    *written = status ? 0 : 1;
    return status;
}

static OrtStatus *create_ep(OrtEpFactory *factory, const OrtHardwareDevice *const *devices,
                            const OrtKeyValuePairs *const *metadata, size_t count,
                            const OrtSessionOptions *options, const OrtLogger *logger, OrtEp **ep) {
    if (count == 1 && api->HardwareDevice_Type(devices[0]) == OrtHardwareDeviceType_CPU)
        return api->CreateStatus(ORT_FAIL, "fixture reached Host CreateEp");
    if (count == 1 && devices[0] == advertised && api->HardwareDevice_DeviceId(devices[0]) == 7)
        return api->CreateStatus(ORT_FAIL, "fixture reached Device CreateEp with its exact hardware");
    return api->CreateStatus(ORT_FAIL, "fixture received unexpected hardware");
}

static void release_ep(OrtEpFactory *factory, OrtEp *ep) {}

OrtStatus *CreateEpFactories(const char *name, const OrtApiBase *base,
                             const OrtLogger *logger, OrtEpFactory **out,
                             size_t capacity, size_t *count) {
    static OrtEpFactory factory = {
        .ort_version_supported = ORT_API_VERSION,
        .GetSupportedDevices = discover,
        .CreateEp = create_ep,
        .ReleaseEp = release_ep,
    };
    api = base->GetApi(ORT_API_VERSION);
    *count = capacity ? 1 : 0;
    if (capacity)
        *out = &factory;
    return NULL;
}

OrtStatus *ReleaseEpFactory(OrtEpFactory *factory) { return NULL; }
