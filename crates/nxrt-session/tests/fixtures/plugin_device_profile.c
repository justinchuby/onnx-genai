#include "onnxruntime_c_api.h"
#include <string.h>
#include <stdlib.h>

static const OrtApi *api;
static OrtHardwareDevice *advertised;
static int mode;
static float compiled_weight;
static size_t copies;
static size_t staged_compute_calls;

size_t fixture_staged_compute_calls(void) { return staged_compute_calls; }
static size_t resident_calls;
static size_t resident_uploads, resident_readbacks;
static size_t stream_creations;

size_t fixture_device_stream_creations(void) { return stream_creations; }

#define CHECK(call) do { OrtStatus *s = (call); if (s) return s; } while (0)

struct ResidentStream {
    OrtSyncStreamImpl api;
    float *pending;
};

static void *stream_handle(OrtSyncStreamImpl *stream) { return stream; }
static void stream_release(OrtSyncStreamImpl *stream) { free(stream); }
static OrtStatus *stream_flush(OrtSyncStreamImpl *stream) {
    float *pending = ((struct ResidentStream *)stream)->pending;
    if (!pending)
        return api->CreateStatus(ORT_FAIL, "fixture did not submit resident output");
    *pending += 1;
    return NULL;
}
static bool stream_aware(const OrtEpFactory *factory) { return mode == 1 || mode == 4 || mode == 5 || mode == 7 || mode == 8; }
static OrtStatus *create_stream(OrtEpFactory *factory, const OrtMemoryDevice *device,
                                const OrtKeyValuePairs *options, OrtSyncStreamImpl **out) {
    struct ResidentStream *stream = calloc(1, sizeof(*stream));
    if (!stream)
        return api->CreateStatus(ORT_FAIL, "fixture could not allocate stream");
    stream->api = (OrtSyncStreamImpl){
        .ort_version_supported = ORT_API_VERSION, .GetHandle = stream_handle,
        .Flush = stream_flush, .Release = stream_release,
    };
    *out = &stream->api;
    ++stream_creations;
    return NULL;
}

static OrtStatus *capability(OrtEp *ep, const OrtGraph *graph, OrtEpGraphSupportInfo *support) {
    const OrtNode *nodes[2];
    size_t count;
    OrtStatus *status = api->Graph_GetNumNodes(graph, &count);
    if (status)
        return status;
    if (count != 2)
        return api->CreateStatus(ORT_FAIL, "fixture expected two graph nodes");
    status = api->Graph_GetNodes(graph, nodes, count);
    if (status)
        return status;
    if (mode == 6) {
        const char *op = NULL;
        CHECK(api->Node_GetOperatorType(nodes[0], &op));
        if (strcmp(op, "Add"))
            return api->CreateStatus(ORT_FAIL, "staged fixture claims only Add");
    }
    OrtNodeFusionOptions options = {ORT_API_VERSION, true};
    return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(
        support, nodes, (mode == 2 || mode == 6) ? 1 : count,
        (mode == 3 || mode == 6 || mode == 7) ? &options : NULL);
}

static OrtStatus *create_state(OrtNodeComputeInfo *info, OrtNodeComputeContext *context, void **state) {
    *state = NULL;
    return NULL;
}

static OrtStatus *compute(OrtNodeComputeInfo *info, void *state, OrtKernelContext *context) {
    if (mode == 8) {
        const OrtValue *input;
        const void *token, *past;
        OrtValue *output;
        void *logits, *present, *stream;
        size_t bytes;
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        CHECK(api->GetTensorData(input, &token));
        CHECK(api->KernelContext_GetInput(context, 1, &input));
        CHECK(api->GetTensorData(input, &past));
        CHECK(api->GetTensorSizeInBytes(input, &bytes));
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        int64_t id = *(const int64_t *)token;
        size_t extent = bytes / sizeof(float);
        if (!stream || !past || resident_uploads != resident_calls + 1 ||
            resident_readbacks != resident_calls || (id == 7 && extent != 0) ||
            (id == 9 && (extent != 2 || ((const float *)past)[0] != 7.f ||
                         ((const float *)past)[1] != 0.f)) ||
            (id == 12 && (resident_calls != 6 || extent != 4 || ((const float *)past)[2] != 9.f)))
            return api->CreateStatus(ORT_FAIL, "decoder growing fixture received incorrect seed, committed prefix or transfer counts");
        const int64_t state_shape[] = {1, (int64_t)extent + 1};
        const int64_t logits_shape[] = {1, 1};
        CHECK(api->KernelContext_GetOutput(context, 1, state_shape, 2, &output));
        CHECK(api->GetTensorMutableData(output, &present));
        CHECK(api->KernelContext_GetOutput(context, 0, logits_shape, 2, &output));
        CHECK(api->GetTensorMutableData(output, &logits));
        memcpy(present, past, bytes);
        ((float *)present)[extent] = (float)id;
        *(float *)logits = (float)id;
        ((struct ResidentStream *)stream)->pending = logits;
        ++resident_calls;
        return NULL;
    }
    if (mode == 7) {
        const OrtValue *input;
        const void *src;
        OrtValue *output;
        void *dst, *stream;
        size_t bytes, inputs;
        CHECK(api->KernelContext_GetInputCount(context, &inputs));
        if (inputs != 1 || resident_uploads != 0)
            return api->CreateStatus(ORT_FAIL, "expected one runtime input and no uploads");
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        CHECK(api->GetTensorData(input, &src));
        CHECK(api->GetTensorSizeInBytes(input, &bytes));
        size_t n = bytes / sizeof(float);
        if (n != resident_calls || !src)
            return api->CreateStatus(ORT_FAIL, "expected the next invocation geometry");
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        if (!stream)
            return api->CreateStatus(ORT_FAIL, "expected a Device invocation stream");
        const int64_t shape[] = {(int64_t)n + 1};
        CHECK(api->KernelContext_GetOutput(context, 0, shape, 1, &output));
        CHECK(api->GetTensorMutableData(output, &dst));
        for (size_t i = 0; i < n; ++i)
            ((float *)dst)[i] = ((const float *)src)[i] + compiled_weight;
        ((float *)dst)[n] = compiled_weight;
        ((struct ResidentStream *)stream)->pending = dst;
        ++resident_calls;
        return NULL;
    }
    if (mode == 1) {
        const OrtValue *input;
        const void *src;
        OrtValue *output;
        void *dst, *stream;
        int64_t shape[] = {2};
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        CHECK(api->GetTensorData(input, &src));
        CHECK(api->KernelContext_GetOutput(context, 0, shape, 1, &output));
        CHECK(api->GetTensorMutableData(output, &dst));
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        if (!stream)
            return api->CreateStatus(ORT_FAIL, "fixture expected the external invocation stream");
        if (((const float *)src)[0] != 5.0f || ((const float *)src)[1] != 2.0f)
            return api->CreateStatus(ORT_FAIL, "fixture expected external input payload");
        memcpy(dst, src, sizeof(float) * 2);
        ((struct ResidentStream *)stream)->pending = dst;
        return NULL;
    }
    if (mode == 4 || mode == 5) {
        const OrtValue *input;
        const void *seed;
        OrtValue *output;
        void *value, *stream;
        const int64_t shape[] = {1};
        const int64_t decoder_shape[] = {1, 1};
        size_t input_count = 1;
        if (mode == 5)
            CHECK(api->KernelContext_GetInputCount(context, &input_count));
        const size_t rank = input_count == 2 ? 2 : 1;
        const int64_t *dims = rank == 2 ? decoder_shape : shape;
        CHECK(api->KernelContext_GetInput(context, input_count == 2 ? 1 : 0, &input));
        CHECK(api->GetTensorData(input, &seed));
        if (input_count == 2) {
            const void *token;
            CHECK(api->KernelContext_GetInput(context, 0, &input));
            CHECK(api->GetTensorData(input, &token));
            int64_t expected = *(const int64_t *)token;
            if (expected && *(const float *)seed != (float)expected)
                return api->CreateStatus(ORT_FAIL, "decoder did not resume from the expected committed owner");
        }
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        if (!stream || (mode == 4 && (copies != 1 || *(const float *)seed != (resident_calls ? 8.f : 7.f))))
            return api->CreateStatus(ORT_FAIL, "fixture expected a single upload and a completed resident seed");
        if (mode == 5 && (!stream || resident_readbacks != resident_calls ||
#ifdef FIXTURE_CONFIGURED_CUDA
                          resident_uploads < 1 + resident_calls * (input_count - 1) + (input_count - 1)))
#else
                          resident_uploads != 1 + resident_calls * (input_count - 1) + (input_count - 1)))
#endif
            return api->CreateStatus(ORT_FAIL, "expected one seed upload and one logits readback per completed invocation");
        CHECK(api->KernelContext_GetOutput(context, input_count == 2 ? 1 : 0, dims, rank, &output));
        CHECK(api->GetTensorMutableData(output, &value));
        *(float *)value = *(const float *)seed;
        ((struct ResidentStream *)stream)->pending = value;
        if (mode == 5) {
            CHECK(api->KernelContext_GetOutput(context, input_count == 2 ? 0 : 1, dims, rank, &output));
            CHECK(api->GetTensorMutableData(output, &value));
            *(float *)value = *(const float *)seed;
        }
        ++resident_calls;
        return NULL;
    }
    if (mode == 3) {
        size_t count;
        const OrtValue *a, *b;
        OrtValue *out;
        const void *x, *y;
        void *z;
        int64_t shape[] = {1};
        if (copies % 3 != 2)
            return api->CreateStatus(ORT_FAIL, "expected only explicit inputs to upload");
        CHECK(api->KernelContext_GetInputCount(context, &count));
        if (count != 2)
            return api->CreateStatus(ORT_FAIL, "initializer leaked into runtime inputs");
        CHECK(api->KernelContext_GetInput(context, 0, &a));
        CHECK(api->KernelContext_GetInput(context, 1, &b));
        CHECK(api->GetTensorData(a, &x));
        CHECK(api->GetTensorData(b, &y));
        CHECK(api->KernelContext_GetOutput(context, 0, shape, 1, &out));
        CHECK(api->GetTensorMutableData(out, &z));
        *(float *)z = *(const float *)x + compiled_weight - *(const float *)y;
        return NULL;
    }
    if (mode == 6) {
        size_t count;
        const OrtValue *input;
        OrtValue *output;
        const void *src;
        void *dst;
        const int64_t shape[] = {2};
        CHECK(api->KernelContext_GetInputCount(context, &count));
        if (count != 1)
            return api->CreateStatus(ORT_FAIL, "staged initializer leaked into runtime inputs");
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        CHECK(api->GetTensorData(input, &src));
        CHECK(api->KernelContext_GetOutput(context, 0, shape, 1, &output));
        CHECK(api->GetTensorMutableData(output, &dst));
        for (size_t i = 0; i < 2; ++i)
            ((float *)dst)[i] = ((const float *)src)[i] + compiled_weight;
        ++staged_compute_calls;
        return NULL;
    }
    return api->CreateStatus(ORT_FAIL, "compile-only fixture");
}

static void release_state(OrtNodeComputeInfo *info, void *state) {}

static OrtNodeComputeInfo info = {
    .ort_version_supported = ORT_API_VERSION,
    .CreateState = create_state,
    .Compute = compute,
    .ReleaseState = release_state,
};

static OrtStatus *compile(OrtEp *ep, const OrtGraph **graphs, const OrtNode **fused,
                          size_t count, OrtNodeComputeInfo **infos, OrtNode **contexts) {
    size_t nodes;
    if (count != 1)
        return api->CreateStatus(ORT_FAIL, "fixture expected one compiled region");
    OrtStatus *status = api->Graph_GetNumNodes(graphs[0], &nodes);
    if (status)
        return status;
    if (nodes != (mode == 6 ? 1 : 2))
        return api->CreateStatus(ORT_FAIL, "fixture compiled region had the wrong node count");
    if (mode == 3 || mode == 6) {
        size_t n;
        const OrtValueInfo *inputs[2], *output;
        const char *first, *second;
        CHECK(api->Graph_GetNumInputs(graphs[0], &n));
        if (n != (mode == 6 ? 1 : 2))
            return api->CreateStatus(ORT_FAIL, "unexpected explicit graph input count");
        CHECK(api->Graph_GetInputs(graphs[0], inputs, n));
        CHECK(api->GetValueInfoName(inputs[0], &first));
        if (mode == 3)
            CHECK(api->GetValueInfoName(inputs[1], &second));
        if (strcmp(first, "x") || (mode == 3 && strcmp(second, "y")))
            return api->CreateStatus(ORT_FAIL, "explicit input order changed");
        CHECK(api->Graph_GetNumOutputs(graphs[0], &n));
        if (n != 1)
            return api->CreateStatus(ORT_FAIL, "expected one explicit output");
        CHECK(api->Graph_GetOutputs(graphs[0], &output, 1));
        CHECK(api->GetValueInfoName(output, &first));
        if (mode == 3 && strcmp(first, "out"))
            return api->CreateStatus(ORT_FAIL, "explicit output changed");
    }
    if (mode == 3 || mode == 6 || mode == 7) {
        size_t n;
        const OrtValueInfo *initializer;
        const OrtValue *value;
        const void *data;
        CHECK(api->Graph_GetNumInitializers(graphs[0], &n));
        if (n != 1)
            return api->CreateStatus(ORT_FAIL, "expected one compile-time initializer");
        CHECK(api->Graph_GetInitializers(graphs[0], &initializer, 1));
        CHECK(api->ValueInfo_GetInitializerValue(initializer, &value));
        CHECK(api->GetTensorData(value, &data));
        memcpy(&compiled_weight, data, sizeof(compiled_weight));
    }
    if (mode == 3 || mode == 4 || mode == 5 || mode == 7 || mode == 8) {
        copies = 0;
        resident_calls = 0;
        resident_uploads = 0;
        resident_readbacks = 0;
    }
    infos[0] = &info;
    return NULL;
}

static void release_infos(OrtEp *ep, OrtNodeComputeInfo **infos, size_t count) {}

static int32_t semantic(const OrtNodeComputeInfo *actual, uint32_t *kind, char *error, size_t len) {
    if (actual != &info)
        return 1;
    *kind = 1;
    return 0;
}

struct SemanticApi {
    uint32_t size, version;
    int32_t (*query)(const OrtNodeComputeInfo *, uint32_t *, char *, size_t);
};

int32_t nxrt_get_semantic_state_api(uint32_t version, const struct SemanticApi **out,
                                    char *error, size_t len) {
    static const struct SemanticApi table = {sizeof(table), 1, semantic};
    if (version != 1)
        return 1;
    *out = &table;
    return 0;
}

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
    if (!status && mode) {
        OrtMemoryInfo *memory = NULL;
        status = api->CreateMemoryInfo_V2("Fixture", OrtMemoryInfoDeviceType_GPU, 42, 7,
                                         OrtDeviceMemoryType_DEFAULT, 4, OrtDeviceAllocator, &memory);
        if (!status) {
            status = ep_api->EpDevice_AddAllocatorInfo(*out, memory);
            api->ReleaseMemoryInfo(memory);
        }
    }
    *written = status ? 0 : 1;
    return status;
}

static OrtStatus *create_ep(OrtEpFactory *factory, const OrtHardwareDevice *const *devices,
                            const OrtKeyValuePairs *const *metadata, size_t count,
                            const OrtSessionOptions *options, const OrtLogger *logger, OrtEp **ep) {
    int staged = 0;
    CHECK(api->HasSessionConfigEntry(options, "nxrt.internal.staged_device_partitions", &staged));
    if (staged != (mode == 6))
        return api->CreateStatus(ORT_FAIL, "staged profile marker disagreed with the fixture mode");
    if (count == 1 && api->HardwareDevice_Type(devices[0]) == OrtHardwareDeviceType_CPU)
        return api->CreateStatus(ORT_FAIL, "fixture reached Host CreateEp");
    if (count == 1 && devices[0] == advertised && api->HardwareDevice_DeviceId(devices[0]) == 7) {
        if (mode) {
            static OrtEp compiled = {
                .ort_version_supported = ORT_API_VERSION,
                .GetCapability = capability,
                .Compile = compile,
                .ReleaseNodeComputeInfos = release_infos,
            };
            *ep = &compiled;
            return NULL;
        }
        return api->CreateStatus(ORT_FAIL, "fixture reached Device CreateEp with its exact hardware");
    }
    return api->CreateStatus(ORT_FAIL, "fixture received unexpected hardware");
}

static void release_ep(OrtEpFactory *factory, OrtEp *ep) {}

struct Allocator {
    OrtAllocator api;
    const OrtMemoryInfo *memory;
};
static void *alloc(OrtAllocator *allocator, size_t size) { return malloc(size); }
static void dealloc(OrtAllocator *allocator, void *data) { free(data); }
static const OrtMemoryInfo *memory(const OrtAllocator *allocator) {
    return ((const struct Allocator *)allocator)->memory;
}
static OrtStatus *create_allocator(OrtEpFactory *factory, const OrtMemoryInfo *info,
                                   const OrtKeyValuePairs *options, OrtAllocator **out) {
    struct Allocator *allocator = malloc(sizeof(*allocator));
    if (!allocator)
        return api->CreateStatus(ORT_FAIL, "fixture allocator allocation failed");
    *allocator = (struct Allocator){{.version = ORT_API_VERSION, .Alloc = alloc,
                                     .Free = dealloc, .Info = memory}, info};
    *out = &allocator->api;
    return NULL;
}
static void release_allocator(OrtEpFactory *factory, OrtAllocator *allocator) { free(allocator); }

static bool can_copy(const OrtDataTransferImpl *transfer, const OrtMemoryDevice *src,
                     const OrtMemoryDevice *dst) { return true; }
static OrtStatus *copy(OrtDataTransferImpl *transfer, const OrtValue **src, OrtValue **dst,
                       OrtSyncStream **streams, size_t count) {
    if (count != 1 || (mode == 4 ? !streams || !*streams || copies : mode != 5 && mode != 6 && mode != 7 && mode != 8 && streams != NULL))
        return api->CreateStatus(ORT_FAIL, "expected one synchronous boundary copy");
    if (mode == 5 || mode == 7 || mode == 8) {
        const OrtMemoryDevice *memory = api->GetEpApi()->Value_GetMemoryDevice(src[0]);
        if (api->GetEpApi()->MemoryDevice_GetDeviceType(memory) == OrtMemoryInfoDeviceType_CPU)
            ++resident_uploads;
        else
            ++resident_readbacks;
    }
    const void *from;
    void *to;
    CHECK(api->GetTensorData(src[0], &from));
    CHECK(api->GetTensorMutableData(dst[0], &to));
    size_t bytes = sizeof(float) * (mode == 1 ? 2 : 1);
    if (mode == 5 || mode == 6 || mode == 7 || mode == 8)
        CHECK(api->GetTensorSizeInBytes(src[0], &bytes));
    memcpy(to, from, bytes);
    ++copies;
    return NULL;
}
static void release_transfer(OrtDataTransferImpl *transfer) {}
static OrtStatus *create_transfer(OrtEpFactory *factory, OrtDataTransferImpl **out) {
    static OrtDataTransferImpl transfer = {
        .ort_version_supported = ORT_API_VERSION, .CanCopy = can_copy,
        .CopyTensors = copy, .Release = release_transfer,
    };
    *out = &transfer;
    return NULL;
}

OrtStatus *nxrt_ep_validate_external_device_range_v1(
    OrtSyncStreamImpl *stream, uintptr_t address, size_t bytes) {
    if (!stream || stream->GetHandle != stream_handle || !address || bytes != 2 * sizeof(float))
        return api->CreateStatus(ORT_FAIL, "fixture received the wrong stream or external range");
    return NULL;
}

static OrtCustomOpDomain *custom_domain;
static const OrtCustomOp custom_op = {.version = ORT_API_VERSION};

OrtStatus *CreateEpFactories(const char *name, const OrtApiBase *base,
                             const OrtLogger *logger, OrtEpFactory **out,
                             size_t capacity, size_t *count) {
    static OrtEpFactory factory = {
        .ort_version_supported = ORT_API_VERSION,
        .GetSupportedDevices = discover,
        .CreateEp = create_ep,
        .ReleaseEp = release_ep,
        .CreateAllocator = create_allocator,
        .ReleaseAllocator = release_allocator,
        .CreateDataTransfer = create_transfer,
        .IsStreamAware = stream_aware,
        .CreateSyncStreamForDevice = create_stream,
    };
    api = base->GetApi(ORT_API_VERSION);
    if (name && (!strcmp(name, "domain-success") || !strcmp(name, "domain-add-failure"))) {
        *count = 0;
        if (custom_domain)
            return api->CreateStatus(ORT_FAIL, "previous factory did not release its custom domain");
        if (!api->CreateCustomOpDomain || !api->CustomOpDomain_Add || !api->ReleaseCustomOpDomain)
            return api->CreateStatus(ORT_FAIL, "fixture host lacks custom-domain lifecycle");
        OrtCustomOpDomain *domain = NULL;
        CHECK(api->CreateCustomOpDomain("fixture.private", &domain));
        OrtStatus *status = api->CustomOpDomain_Add(
            domain, !strcmp(name, "domain-success") ? &custom_op : NULL);
        if (status || !capacity) {
            api->ReleaseCustomOpDomain(domain);
            return status;
        }
        custom_domain = domain;
    }
    mode = name && (!strcmp(name, "whole") || !strcmp(name, "domain-success")) ? 1 :
           name && !strcmp(name, "partial") ? 2 :
           name && !strcmp(name, "initializer") ? 3 :
           name && !strcmp(name, "resident") ? 4 :
           name && !strcmp(name, "resident-mixed") ? 5 :
           name && !strcmp(name, "staged") ? 6 :
           name && !strcmp(name, "explicit-extents") ? 7 :
           name && !strcmp(name, "decoder-growing") ? 8 : 0;
    copies = 0;
    *count = capacity ? 1 : 0;
    if (capacity)
        *out = &factory;
    return NULL;
}

OrtStatus *ReleaseEpFactory(OrtEpFactory *factory) {
    if (custom_domain) {
        api->ReleaseCustomOpDomain(custom_domain);
        custom_domain = NULL;
    }
    return NULL;
}

#ifdef FIXTURE_CONFIGURED_CUDA
#include "../../../nxrt-ep-api/include/nxrt_ep_extensions.h"

static OrtStatus *configured_factory(
    const void *governed, const char *name, const OrtApiBase *base,
    const char *const *keys, const char *const *values, size_t count,
    OrtEpFactory **out
) {
    api = base->GetApi(ORT_API_VERSION);
    size_t written = 0;
    if (governed || name || mode)
        return api->CreateStatus(ORT_FAIL, "fixture factory must be configured exactly once");
    for (size_t i = 0; i < count; ++i) {
        if (!strcmp(keys[i], "cuda.device_ordinal") && !strcmp(values[i], "7"))
            return CreateEpFactories("resident-mixed", base, NULL, out, 1, &written);
    }
    return api->CreateStatus(ORT_FAIL, "fixture requires configured CUDA ordinal 7");
}

static uint32_t runtime_ordinal(OrtEpFactory *factory) { return 7; }
static OrtStatus *runtime_allocate(OrtEpFactory *factory, size_t bytes, size_t align, void **out) {
    *out = malloc(bytes);
    return *out ? NULL : api->CreateStatus(ORT_FAIL, "fixture allocation failed");
}
static OrtStatus *runtime_release(OrtEpFactory *factory, void *ptr, size_t bytes, size_t align) {
    free(ptr);
    return NULL;
}
static OrtStatus *runtime_upload(OrtEpFactory *factory, const uint8_t *src, void *dst, size_t len) {
    memcpy(dst, src, len);
    return NULL;
}
static OrtStatus *runtime_upload_at(OrtEpFactory *factory, const uint8_t *src, void *dst,
                                   size_t offset, size_t len) {
    return runtime_upload(factory, src, (uint8_t *)dst + offset, len);
}
static OrtStatus *runtime_download(OrtEpFactory *factory, const void *src, uint8_t *dst, size_t len) {
    memcpy(dst, src, len);
    return NULL;
}
static OrtStatus *runtime_copy(OrtEpFactory *factory, const void *src, size_t src_offset,
                               void *dst, size_t dst_offset, size_t len) {
    memmove((uint8_t *)dst + dst_offset, (const uint8_t *)src + src_offset, len);
    return NULL;
}
static OrtStatus *runtime_sync(OrtEpFactory *factory) { return NULL; }

static int32_t query_runtime(NxrtDeviceRuntimeApiV1 *out) {
    if (!out || out->struct_size < sizeof(*out) || out->version != 1)
        return -1;
    *out = (NxrtDeviceRuntimeApiV1){
        .struct_size = sizeof(*out), .version = 1, .device_ordinal = runtime_ordinal,
        .allocate = runtime_allocate, .deallocate = runtime_release,
        .copy_from_host = runtime_upload, .copy_from_host_at = runtime_upload_at,
        .copy_to_host = runtime_download, .copy_device_to_device = runtime_copy, .sync = runtime_sync,
    };
    return 0;
}

int32_t nxrt_ep_query_extensions_v1(NxrtEpExtensionsV1 *out, char *error, size_t capacity) {
    if (!out || out->struct_size < sizeof(*out) || out->version != 1)
        return -1;
    *out = (NxrtEpExtensionsV1){
        .struct_size = sizeof(*out), .version = 1,
        .capabilities = NXRT_EP_EXT_CAP_CREATE_CONFIGURED_FACTORY_V1 | NXRT_EP_EXT_CAP_DEVICE_RUNTIME_V1,
        .create_configured_factory = configured_factory, .query_device_runtime_api = query_runtime,
    };
    return 0;
}
#endif
