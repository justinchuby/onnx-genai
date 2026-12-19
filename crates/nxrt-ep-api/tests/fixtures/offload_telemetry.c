#include "../../include/nxrt_ep_extensions.h"
#include <string.h>

static int32_t probe(uint32_t ordinal) { return ordinal == 0; }

static int32_t stats(void *out) {
    static unsigned calls;
    /* GlobalOffloadStats starts with the uint64_t page-in count. */
    const uint64_t page_ins = 7;
    switch (calls++) {
    case 0: return 0; /* Initialized zero snapshot. */
    case 1: return 1; /* Query failed. */
    default:
        memcpy(out, &page_ins, sizeof(page_ins));
        return 0;
    }
}

static int32_t telemetry(NxrtOffloadTelemetryV1 *out) {
    out->query_stats = stats;
    return 0;
}

int32_t nxrt_ep_query_extensions_v1(NxrtEpExtensionsV1 *out, char *error, size_t size) {
    (void)error;
    (void)size;
    out->capabilities = NXRT_EP_EXT_CAP_DEVICE_PROBE_V1 | NXRT_EP_EXT_CAP_OFFLOAD_TELEMETRY_V1;
    out->probe_device_available = probe;
    out->query_offload_telemetry = telemetry;
    return 0;
}
