/* Native ORT-ABI fixture. Deliberately exports no Host alias declaration. */
#include "onnxruntime_c_api.h"
#include <stdlib.h>
#include <string.h>

static const OrtApi *api;

#define TRY(call) do { OrtStatus *error = (call); if (error) return error; } while (0)

static OrtStatus *ORT_API_CALL create_state(OrtNodeComputeInfo *info,
                                            OrtNodeComputeContext *ctx,
                                            void **state) {
  (void)info;
  (void)ctx;
  *state = calloc(1, sizeof(int));
  return *state ? NULL : api->CreateStatus(ORT_FAIL, "fixture state allocation failed");
}

static void ORT_API_CALL release_state(OrtNodeComputeInfo *info, void *state) {
  (void)info;
  free(state);
}

static OrtStatus *ORT_API_CALL compute(OrtNodeComputeInfo *info, void *state,
                                       OrtKernelContext *ctx) {
  (void)info;
  const float *past = NULL;
  size_t count = 0;
  TRY(api->KernelContext_GetInputCount(ctx, &count));
  for (size_t i = 0; i < count; ++i) {
    const OrtValue *input = NULL;
    OrtTensorTypeAndShapeInfo *shape = NULL;
    ONNXTensorElementDataType dtype;
    size_t size = 0;
    TRY(api->KernelContext_GetInput(ctx, i, &input));
    if (!input) continue;
    TRY(api->GetTensorTypeAndShape(input, &shape));
    OrtStatus *status = api->GetTensorElementType(shape, &dtype);
    if (!status) status = api->GetTensorShapeElementCount(shape, &size);
    api->ReleaseTensorTypeAndShapeInfo(shape);
    if (status) return status;
    if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && size == 4) {
      const void *bytes = NULL;
      TRY(api->GetTensorData(input, &bytes));
      past = bytes;
    }
  }
  if (!past) return api->CreateStatus(ORT_FAIL, "fixture did not receive the four-row cache");

  const int64_t dims[] = {1, 1, 4, 1};
  OrtValue *output = NULL;
  void *bytes = NULL;
  TRY(api->KernelContext_GetOutput(ctx, 0, dims, 4, &output));
  TRY(api->GetTensorMutableData(output, &bytes));
  float *present = bytes;
  if (!(*(int *)state)++) {
    /* The failed output actually writes a historical row. If the runtime
     * mistakenly aliases it, the caller's committed cache changes. */
    present[0] = -99.0f;
    return api->CreateStatus(ORT_FAIL, "fixture wrote historical output then failed");
  }
  memmove(present, past, sizeof(float) * 4);
  present[2] = 17.0f;
  return NULL;
}

static OrtNodeComputeInfo compute_info = {
    .ort_version_supported = ORT_API_VERSION,
    .CreateState = create_state,
    .Compute = compute,
    .ReleaseState = release_state,
};

static OrtStatus *ORT_API_CALL claim(OrtEp *ep, const OrtGraph *graph,
                                    OrtEpGraphSupportInfo *support) {
  (void)ep;
  const OrtNode *nodes[3];
  size_t count = 0;
  TRY(api->Graph_GetNumNodes(graph, &count));
  if (count != 3) return api->CreateStatus(ORT_FAIL, "fixture expected three scatter nodes");
  TRY(api->Graph_GetNodes(graph, nodes, 3));
  return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, nodes, count, NULL);
}

static OrtStatus *ORT_API_CALL compile(OrtEp *ep, const OrtGraph **graphs,
                                       const OrtNode **fused, size_t count,
                                       OrtNodeComputeInfo **infos, OrtNode **contexts) {
  (void)ep;
  (void)graphs;
  (void)fused;
  for (size_t i = 0; i < count; ++i) {
    infos[i] = &compute_info;
    contexts[i] = NULL;
  }
  return NULL;
}

static const char *ORT_API_CALL ep_name(const OrtEp *ep) {
  (void)ep;
  return "HostAliasFailureFixture";
}

static OrtEp ep = {
    .ort_version_supported = ORT_API_VERSION,
    .GetName = ep_name,
    .GetCapability = claim,
    .Compile = compile,
};

static OrtStatus *ORT_API_CALL create_ep(OrtEpFactory *factory,
    const OrtHardwareDevice *const *devices, const OrtKeyValuePairs *const *metadata,
    size_t count, const OrtSessionOptions *options, const OrtLogger *logger, OrtEp **out) {
  (void)factory; (void)devices; (void)metadata; (void)count; (void)options; (void)logger;
  *out = &ep;
  return NULL;
}

static OrtEpFactory factory = {
    .ort_version_supported = ORT_API_VERSION,
    .CreateEp = create_ep,
};

OrtStatus *ORT_API_CALL CreateEpFactories(const char *name, const OrtApiBase *base,
    const OrtLogger *logger, OrtEpFactory **factories, size_t capacity, size_t *count) {
  (void)name; (void)logger;
  api = base->GetApi(ORT_API_VERSION);
  if (!capacity) return api->CreateStatus(ORT_FAIL, "fixture needs a factory slot");
  factories[0] = &factory;
  *count = 1;
  return NULL;
}

OrtStatus *ORT_API_CALL ReleaseEpFactory(OrtEpFactory *released) {
  (void)released;
  return NULL;
}
