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

#ifdef NXRT_VERIFY_TAIL_FIXTURE
#include "nxrt_host_kv_tail.h"
#include "nxrt_semantic_state.h"
#ifdef NXRT_RETAINED_VERIFY_TAIL_FIXTURE
#include "nxrt_input_backing.h"
#endif

static OrtNodeComputeInfo compute_info;
static NxrtHostBoundOutputExtentV1 bound_extent;
static size_t past_index, ids_index, positions_index, present_index, logits_index;
static size_t counter_index, next_counter_index;
static int hybrid;

#ifdef NXRT_RETAINED_VERIFY_TAIL_FIXTURE
uint32_t nxrt_query_host_retained_kv_tail_v1(const OrtNodeComputeInfo *info,
#else
uint32_t nxrt_query_host_kv_tail_v1(const OrtNodeComputeInfo *info,
#endif
    const char *past, const char *present, const char *positions,
    NxrtHostBoundOutputExtentV1 callback) {
  if (info != &compute_info || strcmp(past, "past") || strcmp(present, "present") || strcmp(positions, "positions"))
    return 0;
  bound_extent = callback;
  return 3;
}

static OrtStatus *read_input(OrtKernelContext *ctx, size_t index, const void **bytes,
                             size_t *count) {
  const OrtValue *input = NULL;
  OrtTensorTypeAndShapeInfo *shape = NULL;
  TRY(api->KernelContext_GetInput(ctx, index, &input));
  TRY(api->GetTensorTypeAndShape(input, &shape));
  OrtStatus *status = api->GetTensorShapeElementCount(shape, count);
  api->ReleaseTensorTypeAndShapeInfo(shape);
  if (status) return status;
  return api->GetTensorData(input, bytes);
}

static OrtStatus *verify_compute(OrtKernelContext *ctx) {
  const void *ids_data, *position_data, *past_data;
  size_t rows, position_count, past_count;
  TRY(read_input(ctx, ids_index, &ids_data, &rows));
  TRY(read_input(ctx, positions_index, &position_data, &position_count));
  TRY(read_input(ctx, past_index, &past_data, &past_count));
  const int64_t *ids = ids_data, *positions = position_data;
  const uint16_t *past = past_data;
  if (!rows || position_count != rows || past_count != 16 || positions[0] < 0 ||
      (size_t)positions[0] + rows > 8)
    return api->CreateStatus(ORT_FAIL, "fixture received invalid verification geometry");
  size_t base = (size_t)positions[0];
  for (size_t i = 0; i < rows; ++i)
    if (positions[i] != (int64_t)(base + i))
      return api->CreateStatus(ORT_FAIL, "fixture requires contiguous append positions");
  int64_t counter = 0;
  if (hybrid) {
    const void *counter_data;
    size_t counter_count;
    TRY(read_input(ctx, counter_index, &counter_data, &counter_count));
    if (counter_count != 1) return api->CreateStatus(ORT_FAIL, "fixture expected one recurrent counter");
    counter = *(const int64_t *)counter_data;
  }
  int64_t bound = bound_extent ? bound_extent(ctx, present_index, 2) : -1;
  int compact = bound > 0 && bound < 8;
  if (compact && (size_t)bound != rows)
    return api->CreateStatus(ORT_FAIL, "fixture requires the exact draft extent");
  if (!compact && rows > 1 && ids[0] == 77)
    return api->CreateStatus(ORT_FAIL, "fixture forbids full-KV materialization for this draft");
#ifdef NXRT_RETAINED_VERIFY_TAIL_FIXTURE
  if (compact && ids[0] == 99)
    return api->CreateStatus(ORT_FAIL, "retained fixture failed before publication");
#endif
  int64_t present_dims[] = {1, 2, compact ? (int64_t)rows : 8, 1};
  int64_t logits_dims[] = {1, (int64_t)rows, 2};
  OrtValue *present_value = NULL, *logits_value = NULL;
  void *present_bytes = NULL, *logits_bytes = NULL;
  TRY(api->KernelContext_GetOutput(ctx, present_index, present_dims, 4, &present_value));
  TRY(api->GetTensorMutableData(present_value, &present_bytes));
  uint16_t *present = present_bytes;
  if (present == past)
    return api->CreateStatus(ORT_FAIL, "fixture history must not alias candidate output");
  if (!compact) memcpy(present, past, past_count * sizeof(uint16_t));
  TRY(api->KernelContext_GetOutput(ctx, logits_index, logits_dims, 3, &logits_value));
  TRY(api->GetTensorMutableData(logits_value, &logits_bytes));
  float *logits = logits_bytes;
  // Sum the visible FP16 bit patterns with exact FP32 arithmetic. Each head
  // has its own stride and rejected/suffix bytes must never affect logits.
  for (size_t head = 0; head < 2; ++head) {
    float sum = 0;
    for (size_t i = 0; i < base; ++i) sum += past[head * 8 + i];
    for (size_t i = 0; i < rows; ++i) {
      uint16_t value = (uint16_t)((head ? 0x4000 : 0x3c00) + ids[i]);
      present[compact ? head * rows + i : head * 8 + base + i] = value;
      sum += value;
      logits[i * 2 + head] = sum + (hybrid ? (float)(counter + (int64_t)i + 1) : 0);
    }
  }
  if (hybrid) {
    const int64_t counter_dims[] = {1};
    OrtValue *next = NULL;
    void *counter_bytes = NULL;
    TRY(api->KernelContext_GetOutput(ctx, next_counter_index, counter_dims, 1, &next));
    TRY(api->GetTensorMutableData(next, &counter_bytes));
    *(int64_t *)counter_bytes = counter + (int64_t)rows;
  }
  if (ids[0] == 99)
    return api->CreateStatus(ORT_FAIL, "fixture failed after writing compact candidates");
  return NULL;
}

static OrtStatus *ORT_API_CALL compute(OrtNodeComputeInfo *info, void *state,
                                       OrtKernelContext *ctx) {
  (void)info;
  (void)state;
#ifdef NXRT_RETAINED_VERIFY_TAIL_FIXTURE
  if (bound_extent && bound_extent(ctx, present_index, 2) > 0) {
    if (bound_extent(ctx, logits_index, 2) != -1 ||
        (hybrid && bound_extent(ctx, next_counter_index, 0) != -1))
      return api->CreateStatus(ORT_FAIL, "retained fixture saw a non-KV extent override");
    const void *table = NULL;
    TRY(api->GetExecutionProviderApi("nxrt.input_backing", NXRT_INPUT_BACKING_API_VERSION, &table));
    const NxrtInputBackingApi *backing = table;
    if (!backing || backing->version != NXRT_INPUT_BACKING_API_VERSION ||
        backing->struct_size < sizeof(*backing))
      return api->CreateStatus(ORT_FAIL, "retained fixture requires input backing API v2");
    const void *past = NULL;
    size_t past_count = 0;
    TRY(read_input(ctx, past_index, &past, &past_count));
    NxrtOwnedInputBacking *owner = NULL;
    TRY(backing->retain_context_input(ctx, past_index, &owner));
    if (!owner)
      return api->CreateStatus(ORT_FAIL, "retained fixture did not receive an original history owner");
    NxrtInputBackingInfo data = {.struct_size = sizeof(data)};
    OrtStatus *status = backing->owned_info(owner, &data);
    if (!status && (!data.present || data.range_bytes != past_count * sizeof(uint16_t) ||
                    (const char *)data.base + data.origin_offset != past))
      status = api->CreateStatus(ORT_FAIL, "retained fixture did not borrow the original history address");
    if (!status) status = verify_compute(ctx);
    OrtStatus *released = backing->release(owner);
    if (!status) return released;
    if (released) api->ReleaseStatus(released);
    return status;
  }
#endif
  return verify_compute(ctx);
}
#else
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
#endif

static OrtNodeComputeInfo compute_info = {
    .ort_version_supported = ORT_API_VERSION,
    .CreateState = create_state,
    .Compute = compute,
    .ReleaseState = release_state,
};

#ifdef NXRT_VERIFY_TAIL_FIXTURE
static int32_t query_semantic_state(const OrtNodeComputeInfo *info,
                                   uint32_t *kind, char *error, size_t capacity) {
  if (capacity && error) error[0] = '\0';
  if (!kind || info != &compute_info) return 1;
  /* The fixture reads the counter and K/V exclusively from carried ports. */
  *kind = NXRT_SEMANTIC_STATELESS;
  return 0;
}

int32_t nxrt_get_semantic_state_api(uint32_t version,
                                  const NxrtSemanticStateApi **out,
                                  char *error, size_t capacity) {
  static const NxrtSemanticStateApi inventory = {
      .struct_size = sizeof(NxrtSemanticStateApi),
      .version = NXRT_SEMANTIC_STATE_API_VERSION,
      .query = query_semantic_state,
  };
  if (capacity && error) error[0] = '\0';
  if (!out) return 1;
  *out = NULL;
  if (version != NXRT_SEMANTIC_STATE_API_VERSION) return 1;
  *out = &inventory;
  return 0;
}
#endif

static OrtStatus *ORT_API_CALL claim(OrtEp *ep, const OrtGraph *graph,
                                    OrtEpGraphSupportInfo *support) {
  (void)ep;
  const OrtNode *nodes[24];
  size_t count = 0;
  TRY(api->Graph_GetNumNodes(graph, &count));
#ifdef NXRT_VERIFY_TAIL_FIXTURE
  if (!count || count > 24) return api->CreateStatus(ORT_FAIL, "fixture exceeded node inventory");
#else
  if (count != 3) return api->CreateStatus(ORT_FAIL, "fixture expected three scatter nodes");
#endif
  TRY(api->Graph_GetNodes(graph, nodes, count));
  return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, nodes, count, NULL);
}

static OrtStatus *ORT_API_CALL compile(OrtEp *ep, const OrtGraph **graphs,
                                       const OrtNode **fused, size_t count,
                                       OrtNodeComputeInfo **infos, OrtNode **contexts) {
  (void)ep;
  (void)graphs;
  (void)fused;
  for (size_t i = 0; i < count; ++i) {
#ifdef NXRT_VERIFY_TAIL_FIXTURE
    const OrtValueInfo *inputs[16], *outputs[3];
    size_t input_count, output_count;
    TRY(api->Graph_GetNumInputs(graphs[i], &input_count));
    TRY(api->Graph_GetNumOutputs(graphs[i], &output_count));
    if (input_count > 16 || (output_count != 2 && output_count != 3))
      return api->CreateStatus(ORT_FAIL, "fixture unexpected compiled ports");
    hybrid = output_count == 3;
    TRY(api->Graph_GetInputs(graphs[i], inputs, input_count));
    TRY(api->Graph_GetOutputs(graphs[i], outputs, output_count));
    for (size_t slot = 0; slot < input_count; ++slot) {
      const char *name;
      TRY(api->GetValueInfoName(inputs[slot], &name));
      if (!strcmp(name, "past")) past_index = slot;
      if (!strcmp(name, "ids")) ids_index = slot;
      if (!strcmp(name, "positions")) positions_index = slot;
      if (!strcmp(name, "counter")) counter_index = slot;
    }
    for (size_t slot = 0; slot < output_count; ++slot) {
      const char *name;
      TRY(api->GetValueInfoName(outputs[slot], &name));
      if (!strcmp(name, "present")) present_index = slot;
      if (!strcmp(name, "logits")) logits_index = slot;
      if (!strcmp(name, "next_counter")) next_counter_index = slot;
    }
#endif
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
