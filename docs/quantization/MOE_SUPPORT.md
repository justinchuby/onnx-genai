# First-Class Mixture-of-Experts Support

**Status:** Standard ONNX GroupedMatMul is the primary representation for future
MoE models. CPU supports grouped floating execution, private affine/packed
projection targets and a supported closed quantized routed-MoE fusion. Existing
Microsoft `MoE`/`QMoE` inputs remain supported. CPU `BlockQuantizedMoE` has explicit
`float32` and `q8_0` activation-arithmetic paths; it is no longer restricted to
materializing dense f32 experts. See
[packed activation arithmetic](PACKED_ACTIVATION_ARITHMETIC.md) for their precise
format, admission and numerical contracts. CUDA supports grouped projections and
its existing QMoE entry, but does not install whole-region RoutedMoeFusion.
Broader streaming/scheduling integration remains ongoing.

## 1. Graph and execution contract

Treat a sparse MoE block as a first-class execution and memory-management unit
while preserving a standard, inspectable source graph:

1. Keep router policy explicit in ONNX. Selection scores and aggregation weights
   may differ; grouped TopK, bias correction, masking and tie rules remain visible.
2. Express expert projections with **standard GroupedMatMul-29**, plus explicit
   activation, routing and weighted reduction. Packed or affine weight decode is
   also explicit. Source models do not need to emit NXRT-private fused operators.
3. Retain `com.microsoft::MoE` and `QMoE` as supported interoperability inputs.
   They are not the primary graph contract for future exports and are not renamed
   into the standard domain. A standard grouped graph remains the executable
   reference when a whole-MoE fusion does not match.
4. EP claim/compile may fuse a closed region only after proving its exact routing,
   weight, bias, activation and accumulation semantics. Rewrites target
   `pkg.nxrt._private`, preserve escaping values and are enabled only where that
   EP implements the target. Model names never decide eligibility.

The EP can then group expert work, coordinate selected-weight residency and admit
coarse operation workspaces without requiring an opaque vendor MoE operator in
serialized source models. An unsupported whole-region fusion keeps the original
grouped execution path; it must not silently evaluate all experts or change router
policy to make a pattern fit.

## 2. What MoE is and why it matters

An MoE transformer replaces some dense feed-forward network (FFN) blocks with:

- a **router** that scores experts for each token;
- a pool of independent FFN **experts**;
- a sparse top-k choice (often 1, 2, 4, or 8 experts per token); and
- a weighted reduction of the selected expert outputs.

The model can therefore have far more parameters than it activates for one token.
That is the key serving opportunity and the key systems challenge: total expert
weights may exceed VRAM or even RAM, while the active expert working set may fit.

First-class support is needed for the Mixtral, Qwen-MoE, DeepSeek-MoE, and related
model families because a naive ONNX lowering loses the sparse structure:

- it may load all expert weights despite activating only top-k;
- it launches many small GEMMs and gather/scatter kernels;
- it cannot coordinate expert residency with the VRAM ceiling;
- continuous batches may repeatedly load the same expert instead of sharing it; and
- hot-expert skew can create load imbalance across devices.

Strong MoE support is also competitive infrastructure. llama.cpp supports local MoE
execution, while vLLM and SGLang have mature high-throughput MoE paths. The standing
goal is to beat llama.cpp on the experiences we control and approach vLLM-class
serving throughput; sparse models cannot remain an opaque generic-graph workload.

## 3. Colibrì: verified ideas and lessons

This study used Colibrì commit
[`3fd47b7`](https://github.com/JustVugg/colibri/tree/3fd47b7bbd0a8c92fa9344589032d6edc33e40e2).
Colibrì is deliberately specialized for very large MoE inference, especially
GLM-5.2, rather than a general ONNX runtime. Its core systems ideas are nevertheless
directly relevant.

### 3.1 Treat storage as a managed expert hierarchy

Colibrì keeps dense weights resident and streams routed experts from disk. Its README
describes dense int4 weights in RAM, routed experts on disk, a per-layer LRU, an
optional pinned hot store, and the OS page cache as another cache level
([README lines 46-53](https://github.com/JustVugg/colibri/blob/3fd47b7bbd0a8c92fa9344589032d6edc33e40e2/README.md#L46-L53)).
It explicitly treats VRAM, RAM, and storage as one hierarchy without silently
changing precision or router semantics
([README lines 5-10](https://github.com/JustVugg/colibri/blob/3fd47b7bbd0a8c92fa9344589032d6edc33e40e2/README.md#L5-L10)).

Its placement planner separates dense and expert bytes by reading safetensors
metadata, then derives RAM cache capacity and hot/warm/cold expert bytes
([`c/resource_plan.py` lines 37-75](https://github.com/JustVugg/colibri/blob/3fd47b7bbd0a8c92fa9344589032d6edc33e40e2/c/resource_plan.py#L37-L75),
[`c/resource_plan.py` lines 209-257](https://github.com/JustVugg/colibri/blob/3fd47b7bbd0a8c92fa9344589032d6edc33e40e2/c/resource_plan.py#L209-L257)).

**Adopt:** preserve dense/shared weights as a resident set; manage routed experts as
individually pageable, immutable weight regions under one explicit resource budget.
Placement may change latency, but not quantization or routing semantics.

### 3.2 Use routing heat, caching, and lookahead

Colibrì tracks expert usage and supports a pinned hot tier. Its tier policy gives
frequency priority, uses recency as a tie-breaker, and adds hysteresis so experts do
not ping-pong between tiers
([`c/tier.h` lines 6-57](https://github.com/JustVugg/colibri/blob/3fd47b7bbd0a8c92fa9344589032d6edc33e40e2/c/tier.h#L6-L57)).
It also implements asynchronous expert readahead and an experimental router-lookahead
prefetch path
([README lines 65-70](https://github.com/JustVugg/colibri/blob/3fd47b7bbd0a8c92fa9344589032d6edc33e40e2/README.md#L65-L70));
the source uses a dedicated pilot queue/worker for future-layer expert prefetch
([`c/glm.c` lines 2770-2829](https://github.com/JustVugg/colibri/blob/3fd47b7bbd0a8c92fa9344589032d6edc33e40e2/c/glm.c#L2770-L2829)).

**Adopt:** collect per-layer expert heat, use LFRU-like admission with hysteresis, and
prefetch only when the predicted latency saving exceeds transfer and eviction cost.
Prediction is a hint; a miss must never change the output.

### 3.3 Union routes across the batch

Colibrì's batch-union MoE reads each unique expert selected by a prefill/speculative
batch once and applies it to every routed position
([README line 70](https://github.com/JustVugg/colibri/blob/3fd47b7bbd0a8c92fa9344589032d6edc33e40e2/README.md#L70)).
Its MoE forward is explicitly batch-aware and tracks selected expert use
([`c/glm.c` lines 2215-2420](https://github.com/JustVugg/colibri/blob/3fd47b7bbd0a8c92fa9344589032d6edc33e40e2/c/glm.c#L2215-L2420)).

**Adopt:** sort/partition token rows by expert, execute one grouped expert operation
per unique expert (or one grouped launch for many experts), then scatter and combine.
The unit of reuse is the whole active batch, not one request.

### 3.4 Quantize experts without changing routing

Colibrì uses packed int4 experts with per-row scales and dequantization on use
([README lines 63-66](https://github.com/JustVugg/colibri/blob/3fd47b7bbd0a8c92fa9344589032d6edc33e40e2/README.md#L63-L66)).
It also reports a real limitation: cold decode can require about 11 GB of disk reads
per token, so storage bandwidth dominates
([README lines 79-89](https://github.com/JustVugg/colibri/blob/3fd47b7bbd0a8c92fa9344589032d6edc33e40e2/README.md#L79-L89)).

**Adopt:** int4 weight-only quantization for expert capacity and bandwidth. **Do not
adopt** disk streaming as the normal fast path: it is a capacity fallback whose
latency must be visible in planning and metrics.

### 3.5 What is intentionally not copied

- Colibrì's GLM-specific router, attention, MTP, and file naming are not portable
  runtime contracts.
- Topic-affinity routing is useful research, not a correctness dependency.
- Speculative expert loading must not reserve or evict uncontrollably.
- onnx-genai must retain ONNX/Mobius portability and multi-EP execution rather than
  becoming a model-specific engine.

## 4. Historical architecture assessment

This section records the original design study's baseline. Current execution and
export direction are described in sections 1 and "EP-private fusion targets";
the observations below are not a current implementation inventory.

There is currently no first-class MoE design in `docs/architecture/DESIGN.md`, and
[`docs/execution/OPERATORS.md`](../execution/OPERATORS.md) does not list `com.microsoft::MoE` or `QMoE`.
It only mentions MoE as a use for `Concat` and documents ordinary `MatMulNBits`
([`docs/execution/OPERATORS.md` lines 15-84](../execution/OPERATORS.md#L15-L84),
[`docs/execution/OPERATORS.md` lines 110-147](../execution/OPERATORS.md#L110-L147)).

Relevant existing seams are:

- CPU `MatMul` already has batched/broadcast semantics and a swappable GEMM backend
  ([`matmul.rs` lines 1-17](../../crates/onnx-runtime-ep-cpu/src/kernels/matmul.rs#L1-L17)).
  CPU `TopK` and `Gather` provide reference routing primitives
  ([`selection.rs` lines 181-216](../../crates/onnx-runtime-ep-cpu/src/kernels/selection.rs#L181-L216),
  [`gather.rs` lines 1-27](../../crates/onnx-runtime-ep-cpu/src/kernels/gather.rs#L1-L27)).
- CUDA `MatMul` uses cuBLASLt strided batches
  ([`matmul.rs` lines 1-15](../../crates/onnx-runtime-ep-cuda/src/kernels/matmul.rs#L1-L15));
  CUDA attention demonstrates two batched cuBLAS GEMMs around a custom dispatch
  stage on one stream
  ([`attention.rs` lines 21-49](../../crates/onnx-runtime-ep-cuda/src/kernels/attention.rs#L21-L49)).
- The in-tree CPU EP registers `MatMulNBits`, grouped float `MoE`, integer `QMoE`,
  and `BlockQuantizedMoE`. Its quantized MoE paths dequantize only routed experts.
  `BlockQuantizedMoE` then runs dense f32 grouped expert compute; it is not a
  quantized-domain CPU compute kernel.
  The in-tree CUDA EP does not yet register grouped `MoE`/`QMoE` kernels; this
  document makes no CUDA completion claim.
- The engine owns generation, KV integration, and the Resource Governor
  ([`engine.rs` lines 24-34](../../crates/onnx-genai-engine/src/engine.rs#L24-L34),
  [`engine.rs` lines 56-117](../../crates/onnx-genai-engine/src/engine.rs#L56-L117)).
- Continuous batching already maintains stable physical rows and a FIFO admission
  queue ([`batched.rs` lines 91-140](../../crates/onnx-genai-engine/src/batched.rs#L91-L140)).
- The scheduler owns admission, preemption, priorities, and batch formation
  ([`scheduler/lib.rs` lines 1-8](../../crates/onnx-genai-scheduler/src/lib.rs#L1-L8),
  [`scheduler/lib.rs` lines 71-100](../../crates/onnx-genai-scheduler/src/lib.rs#L71-L100)).
- The Resource Governor has structures for VRAM, host RAM, optional disk, fixed
  weight/activation/ORT reservations, and an authoritative KV byte budget
  ([`governor.rs` lines 1-5](../../crates/onnx-genai-scheduler/src/governor.rs#L1-L5),
  [`governor.rs` lines 73-132](../../crates/onnx-genai-scheduler/src/governor.rs#L73-L132)).
  This accounting is **provisional**: the engine currently passes zero bytes for
  model weights, activations, and ORT overhead, and KV disk spill is configuration
  and health reporting only, not an implemented storage tier
  ([`engine.rs` lines 78-88](../../crates/onnx-genai-engine/src/engine.rs#L78-L88),
  [`local_tiered.rs` lines 53-59](../../crates/onnx-genai-kv/src/local_tiered.rs#L53-L59)).
- `onnx-genai-kv` already has page tables, hot/cold promotion, LRU offload, and
  GPU/CPU/Disk tier concepts
  ([`kv/lib.rs` lines 1-8](../../crates/onnx-genai-kv/src/lib.rs#L1-L8),
  [`local_tiered.rs` lines 8-22](../../crates/onnx-genai-kv/src/local_tiered.rs#L8-L22)).
  Expert weights are immutable model data, **not KV**, so the concepts should be
  reused but expert storage must not be inserted into the KV APIs.

## 5. Microsoft interoperability contract

### 5.1 Interoperability input: explicit router + vendor expert op

For existing Microsoft-schema models, retain the following supported input spelling.
Future exports use standard GroupedMatMul as specified in section 1:

```text
hidden [T,H]
   │
   ├── router subgraph ──> selection_scores [T,E]
   │                       aggregation_weights [T,E]
   │
   └────────────────────────────┐
                               ▼
  com.microsoft::QMoE(hidden, selection_scores,
                     fc1_weights, fc1_scales, [fc1_bias],
                     fc2_weights, fc2_scales, [fc2_bias],
                     [fc3_weights], [fc3_scales], [fc3_bias],
                     [fc1_zero_points], [fc2_zero_points], [fc3_zero_points],
                     aggregation_weights)
      attributes: k, expert_weight_bits=4, block_size,
                  activation_type, normalize_routing_weights,
                  swiglu_fusion
                                │
                                ▼
                         sparse_ffn_output [T,H]
```

This aligns with the existing ORT schemas:

- [`com.microsoft::MoE`](https://github.com/microsoft/onnxruntime/blob/rel-1.27.0/docs/ContribOperators.md#commicrosoftmoe)
  consumes one router tensor and expert-major floating-point FC weights.
- [`com.microsoft::QMoE`](https://github.com/microsoft/onnxruntime/blob/rel-1.27.0/docs/ContribOperators.md#commicrosoftqmoe)
  adds 2/4/8-bit packed expert weights, scales, optional zero points, block size,
  and a separate optional aggregation tensor.

The ORT 1.27 `QMoE` positional input contract is exact and must not be compacted:

```text
 0 input                    11 fc1_zero_points?       15 fc1_global_scale?
 1 router_probs             12 fc2_zero_points?       16 fc2_global_scale?
 2 fc1_experts_weights      13 fc3_zero_points?       17 fc1_act_scale?
 3 fc1_scales?              14 router_weights?        18 fc2_act_scale?
 4 fc1_experts_bias?                                  19 fc1_act_block_scale?
 5 fc2_experts_weights                                20 fc2_act_block_scale?
 6 fc2_scales?
 7 fc2_experts_bias?
 8 fc3_experts_weights?
 9 fc3_scales?
10 fc3_experts_bias?
```

ONNX represents an omitted optional input before a later supplied input with an empty
input name; exporters must preserve those placeholders. For example, an integer
SwiGLU node with no biases or FC3 tensors, but with FC1/FC2 zero points and separate
aggregation weights, uses:

```text
[input, selection_scores, fc1_w, fc1_s, "", fc2_w, fc2_s, "", "", "", "",
 fc1_zp, fc2_zp, "", aggregation_weights]
```

For SwiGLU experts, Mobius should select one canonical layout and record it in graph
attributes. Shared experts remain ordinary dense FFN nodes and are added to the
routed output. Dense-only early layers remain dense.

### 5.2 Why the router remains outside

Mixtral-style softmax top-k, DeepSeek-style sigmoid routing, grouped top-k,
router-bias correction, and model-specific scaling are semantically different.
Mobius should lower those operations faithfully into standard ONNX and keep selection
separate from aggregation:

- pass selection-preserving scores as QMoE input 1, `router_probs`; ORT uses it for
  TopK. For grouped TopK, the explicit router must mask experts outside the chosen
  groups/candidate set so QMoE's global TopK returns the same expert IDs;
- pass `aggregation_weights` as optional input 14, `router_weights`; ORT gathers
  values at the selected expert indices and uses them for reduction. Set
  `normalize_routing_weights` to match the model (normally `0` when the tensor already
  contains final weights); and
- omit input 14 only when the same tensor is correct for both operations.

This mapping represents DeepSeek `noaux_tc`, grouped-TopK, and bias-corrected
selection without applying the selection-only bias to aggregation. `QMoE` owns TopK,
dispatch, expert FFN, and weighted reduction, but not model-specific score formation.

The float `com.microsoft::MoE` schema has no `router_weights`; its single input is
softmaxed and used for both TopK and aggregation. An exact encoding is possible only
when Mobius can construct selection-preserving logits: mask non-selected experts to
`-inf`, put `log(aggregation_weight / row_sum)` at selected indices, and multiply the
MoE output by `row_sum` outside the op if the desired positive weights are not
normalized. If weights are not positive or this transformation cannot preserve the
model contract, float `MoE` cannot represent the router exactly; Mobius must use the
dense reference decomposition (or a future schema with separate IDs/weights).

This split gives:

- exact, inspectable router semantics;
- one expert kernel contract across model families;
- easy router-oracle comparisons;
- freedom to optimize dispatch without changing model math; and
- a natural point for future routing telemetry.

### 5.3 Expert weight layout and external data

Expert tensors must be expert-major and independently addressable:

```text
[expert, output_channel, packed_input_channel]
```

Mobius should store each stacked initializer in contiguous expert slices and use
ONNX external data for large payloads. A future expert store can derive each slice's
file offset and byte length from the initializer's external-data descriptor, shape,
packing, block size, and scale/zero-point tensors. Export validation must reject
layouts whose expert slices cannot be addressed without materializing the entire
tensor.

Proposed model/node metadata (schema names are **speculative and NOT IMPLEMENTED**):

```text
onnx_runtime.moe.version = "1"
onnx_runtime.moe.expert_count = "<E>"
onnx_runtime.moe.top_k = "<K>"
onnx_runtime.moe.weight_layout = "expert_major"

MoE/QMoE node:
  onnx_runtime.layer = "<layer>"
  onnx_runtime.group = "moe_<layer>"
  onnx_runtime.offloadable = "true"
  onnx_runtime.memory.priority = "normal"
```

The existing metadata convention already provides layer, group, offloadability, and
memory-priority hints
([`docs/genai/MODEL_METADATA.md` lines 36-63](../genai/MODEL_METADATA.md#L36-L63)).
New keys must be versioned and validated rather than inferred from node names.

### 5.4 Dense reference fallback

Mobius must have a correctness mode that emits an explicit decomposition:

1. compute router probabilities and TopK;
2. form a mask/weight for each expert;
3. execute each expert FFN with `MatMulNBits` or `MatMul`;
4. multiply by routing weights; and
5. sum expert results and add any shared expert.

This may compute all experts. Its purpose is:

- CPU/reference correctness;
- differential testing against `QMoE`;
- support on EPs that lack a fused MoE op; and
- a readable graph for debugging export semantics.

It is not acceptable as the high-performance or streaming representation.

## 6. Kernel design

### 6.1 Common dispatch pipeline

The fused kernel should implement:

1. **Top-k selection** from router probabilities (or accept preselected indices in a
   future schema revision).
2. **Count/prefix-sum** token assignments per expert.
3. **Gather/permutation** of token rows into expert-contiguous segments.
4. **Grouped expert GEMM** for FC1/gate/up, activation, and FC2/down.
5. **Weighted scatter/reduction** back to original token order.

The plan is shaped by `(T, E, K, H, intermediate, quantization, dtype)` and should
special-case decode (`T` small) versus prefill/continuous batches (`T` larger).
Empty experts launch no GEMM.

### 6.2 CPU EP

Implemented integration points:

- `crates/onnx-runtime-ep-cpu/src/kernels/selection.rs`: TopK reference behavior.
- `.../gather.rs` and indexing/movement kernels: correctness building blocks.
- `.../matmul.rs` / `gemm.rs`: dense grouped/batched baseline.
- `.../moe.rs`: grouped floating-point `MoE` execution.
- `.../qmoe.rs`: expert-batched integer `QMoE`, including int4, using a conversion
  established by the Phase 1 packing-validation gate rather than assuming that
  Mobius/`MatMulNBits` storage is already identical.
- `.../block_quantized_moe.rs`: the `pkg.nxrt._private::BlockQuantizedMoE` CPU parity kernel.
- `.../mod.rs`: registrations for `com.microsoft::MoE`, `com.microsoft::QMoE`, and
  `pkg.nxrt._private::BlockQuantizedMoE`.

The implemented kernels route and group the token batch before expert execution.
`QMoE` expands only routed experts. Both retained and temporary complete
projection sets use the same Host source as block expansions, with exact grants
owned by their payloads. The cache's retention ceiling consumes no idle capacity.
Capacity refusal uses row-decoded f32 projections. Serial execution needs at most
one temporary dense expert; streaming-only prefetch preflights a two-slot window.
For a positive cache ceiling, prefetch pins selected hits and splits a preflight
for the complete missing selected set into independent expert grants; refusal
stays serial. Fully cached operations do not query the issuer. Row scratch,
activations and outputs remain separate from these payload grants. Compressed-
domain compute and physical CPU Device/Host quota reconciliation remain open.

### 6.3 CUDA EP

Integration points:

- `crates/onnx-runtime-ep-cuda/src/kernels/matmul.rs`: cuBLASLt batch planning.
- `.../gemm.rs`: shared cuBLASLt mapping and epilogue conventions.
- `.../attention.rs`: precedent for staged batched GEMM plus a custom NVRTC stage
  on one stream.
- `.../mod.rs`: fused-op registration and capability reporting.

The CUDA path needs:

- device TopK/count/prefix-sum;
- token permutation and inverse permutation;
- grouped GEMM (cuBLASLt grouped matmul where suitable, otherwise CUTLASS/custom
  grouped kernels);
- int4 compressed-domain expert GEMM consuming the validated QMoE packing;
- fused activation and routing-weight application where profitable; and
- asynchronous expert H2D copies on a transfer stream with event dependencies.

The kernel must report active-expert counts, tokens/expert, launch count, and scratch
bytes so performance and imbalance are observable.

## 7. Expert residency and streaming

> **Consolidated.** See [MEMORY_ARCHITECTURE.md §2-3](../memory/MEMORY_ARCHITECTURE.md).
> Expert residency, the `ExpertStore` trait, governor integration, cache policy,
> and prefetch design are consolidated there.


## 8. Scheduling, batching, and expert parallelism

### 8.1 Batch formation

The scheduler currently batches by admission, token/KV budget, and priority. Add MoE
affinity only as a **tie-breaker** after SLA/priority constraints:

- prefer requests likely to share resident experts;
- cap waiting time so cache affinity cannot starve rare routes;
- account for expert transfer and scratch bytes in admission;
- preserve stable physical rows used by continuous batching.

Exact routes are unknown until the router runs. Therefore the primary optimization
is inside the fused MoE op: union routes across the already formed token batch.
Cross-request route prediction is optional policy, not a correctness requirement.

### 8.2 Load imbalance

Hot experts may receive far more tokens than others. The execution plan should:

- use token counts to size grouped GEMMs;
- split exceptionally hot experts into multiple work tiles;
- coalesce tiny experts when launch overhead dominates;
- enforce a configurable capacity only if the model contract specifies one;
- never drop or reroute tokens as an implicit overload policy.

Expose per-layer max/mean tokens per active expert and an imbalance ratio.

### 8.3 Expert parallel execution

Single-device is the first target. Multi-GPU expert parallelism later partitions
expert IDs by device and performs all-to-all token dispatch. The placement policy
should favor stable expert ownership and use replication only for measured hot
experts. This requires an explicit distributed design and is not part of Phase 1.

## 9. Quantization

The preferred initial format is per-expert int4 weight-only quantization. Compatibility
between Mobius's existing `MatMulNBits` export and ORT `QMoE` is a **Phase 1
validation requirement**, not an established property. The gate must prove
byte-for-byte weight and zero-point layout, transpose conventions, scale ordering,
and CPU/CUDA prepacking behavior before buffers are reused or converted without a
reference unpack/repack:

- expert-major packed weights;
- explicit block size;
- scales and optional zero points;
- f16/bf16 activations with documented accumulation type;
- no full-expert dequantization buffer.

Mixed precision must be legal per tensor/layer when required for quality. Export and
runtime validation must compare dequantized slices and fused outputs against the
dense reference graph. Quantization may change numerical results within the declared
model format; residency and scheduling must not.

## 10. Attention and KV cache are unchanged

MoE changes the transformer **FFN path only**. Attention semantics, paged attention,
position handling, and KV contents do not change. The existing KV cache remains
authoritative for attention state.

MoE does affect the **shared memory budget** and batch timing: expert residency,
expert scratch, and KV pages compete for VRAM. Reuse the Resource Governor and tiered
memory concepts, not KV tensor formats or KV connector APIs.

## 11. File-level integration map

| Area | Current integration point | Required future work |
|---|---|---|
| Mobius export | External exporter; source contract in section 1 | Emit standard GroupedMatMul with explicit routing/decode/reduction; preserve Microsoft interoperability inputs; expert-major external data and reference validation |
| CPU EP | `crates/onnx-runtime-ep-cpu/src/kernels/{moe,qmoe,block_quantized_moe}.rs`, `mod.rs` | Grouped float and quantized expert execution is implemented; further packing/prepacking optimization remains |
| CUDA EP | `crates/onnx-runtime-ep-cuda/src/kernels/{matmul,gemm,attention}.rs`, `mod.rs` | Device dispatch/scatter, grouped int4 expert GEMM, async residency |
| Engine | `crates/onnx-genai-engine/src/{engine,batched}.rs` | Expert store lifecycle, leases, telemetry, batch residency plan |
| Scheduler | `crates/onnx-genai-scheduler/src/{lib,policy,governor}.rs` | Expert/scratch byte accounting, affinity tie-breaker, imbalance-aware plans |
| KV concepts | `crates/onnx-genai-kv/src/{page_table,local_tiered,paged_cache}.rs` | Reuse concepts only; do not store experts as KV |
| Documentation | `docs/{DESIGN,OPERATORS,MODEL_METADATA}.md` | Add op coverage and finalized metadata when Phase 1 lands |

## 12. Phased implementation plan

### Phase 1 — representation and dense-fallback correctness

**Status: PARTIALLY IMPLEMENTED**

The CPU EP has float `MoE`, integer `QMoE`, and dequantized dense-oracle
coverage. The full cross-toolchain gate below (Mobius export, source-framework
routes/logits, fused ORT parity, and packing proof) is not claimed complete here.

Deliverables:

1. Mobius recognizes supported sparse FFN patterns and preserves separate selection
   scores and aggregation weights for the exact router.
2. Future exports use standard GroupedMatMul with explicit expert-major decode and routing; existing Microsoft MoE/QMoE inputs retain their vendor contract.
3. The standard grouped source graph executes as the reference when whole-region fusion is unavailable.
4. `docs/execution/OPERATORS.md` lists MoE/QMoE capability and fallback behavior.
5. Runtime capability checks fail clearly when no fused op or fallback is available.
6. Tiny deterministic fixtures cover top-1/top-2, softmax and sigmoid routers,
   grouped/bias-corrected selection, shared expert, SwiGLU, empty experts, and int4
   scales/zero points.
7. Differential tests compare selection scores, aggregation weights, selected
   IDs/weights, layer outputs, and final logits between source framework, dense
   fallback, and QMoE.
8. Packing tests prove Mobius `MatMulNBits` and ORT `QMoE` layouts byte-for-byte,
   including transposes, zero points, and EP prepacking, or define an explicit
   tested conversion when they differ.

Acceptance gate: a small Mixtral/Qwen-MoE/DeepSeek-style fixture produces equivalent
routes and logits through the dense fallback and fused ORT op. No offload or custom
grouped kernel is required.

### Phase 2 — grouped-expert kernels

**Status: CPU grouped kernels implemented; whole-region fusion remains pattern-scoped and CUDA is tracked separately.**

The CPU EP routes the complete token batch first, groups routed rows by expert,
and invokes one expert computation per active expert. Float `MoE` and dense
block-MoE groups share the CPU GEMM backend, including single-row groups.
`QMoE` and `BlockQuantizedMoE` process active experts one at a time.

The following dense/streamed discussion concerns explicit `float32` activation
arithmetic. Explicit `q8_0` arithmetic has its own packed-dot, scratch and numerical
contract in [PACKED_ACTIVATION_ARITHMETIC.md](PACKED_ACTIVATION_ARITHMETIC.md).

`BlockQuantizedMoE` admits a complete expert's FC1/FC2/optional-FC3 f32 set only
when it fits `ONNX_GENAI_CPU_DENSE_WEIGHT_CACHE_BYTES` (default 256 MiB). Constant
projections use the existing kernel-local dense LRU. If the complete set does
not fit, the kernel reuses a bounded decoded tile for all tokens in the group:
up to four rows per shard for portable native compute, one for AVX2/MLAS. Budget zero selects this streamed path without
hashing identities or creating full f32 expansions. Dispatch tracing records
`block_moe.dense_resident_set` or `block_moe.streamed_rows` and their byte-budget
reason. Both paths use f32 compute, not quantized-domain dot products.

The cache retention ceiling is local to compiled cache state, not a model-wide
memory cap. A governed Host authority continues charging live payload owners,
including evicted payloads still borrowed by active calls. Metadata, compressed
sources and call-owned scratch are separate from this retention ceiling.
Streamed decoded-weight scratch is
bounded per projection/call, while grouped activations, outputs and compressed
strided copies still consume memory. Contiguous compressed weights are borrowed;
strided inputs copy only selected expert slices. No full all-expert dense buffer
is created. See [CPU measurements and memory limits](../benchmarks/CPU_BLOCK_MOE_ROW_STREAMING.md).

CPU differential coverage:

- `grouped_moe_matches_per_token_dense_fallback_for_eight_experts_top2`
  compares grouped float `MoE` with the per-token dense oracle.
- `grouped_int4_qmoe_matches_per_token_dense_fallback_for_eight_experts_top2`
  compares int4 `QMoE`, grouped float `MoE`, and the per-token dequantized oracle.
- `route_first_bounds_dequantized_residency_when_all_experts_are_selected`
  bounds the mmap/offload transient window to one expert in serial or two with
  single-ahead prefetch.
- `transient_expert_grants_cover_complete_sets_and_stream_all_gates` covers full-set
  grants, active-owner lifetime and dense/row numerical parity.
- `transient_mmap_grants_preserve_prefetch_outputs_and_cache_policy` verifies exact
  serial/prefetch output, cache counters, two-slot grant peaks and warm issuer bypass.

The ignored release-mode characterization
`grouped_moe_measures_benefit_over_dense_fallback_decode_and_prefill` is the
reproducible CPU performance gate. On the implementation host it measured a
4.31x benefit at decode (`M=1`, 8 experts, top-2, H=128, I=256) and 1.71x at
prefill (`M=64`) over the Phase-1 all-expert dense fallback.

Deliverables:

1. CPU `MoE` correctness kernel and int4 `QMoE` grouped kernel.
2. CUDA device routing/permutation/scatter and grouped expert GEMM.
3. Decode and prefill plans with bounded scratch allocation.
4. Differential kernel tests against Phase 1.
5. Benchmarks for active experts, tokens/expert distribution, top-k, and batch size.

Acceptance gate: no per-token expert GEMM launch, no full-expert dequantization, and
measured benefit over the dense fallback at representative decode/prefill shapes.
The CPU portion meets this gate via the grouped/GEMV split and tests above. This
document does not make a CUDA completion claim.

### Phase 3 — expert offload, streaming, and routing-aware scheduling

**Status: NOT YET IMPLEMENTED**

Deliverables:

1. Real EP/model weight, activation/scratch, and ORT overhead accounting wired into
   the Resource Governor; no zero-reservation placeholder accounting.
2. Expert-major external-data paging and `ExpertStore` leases.
3. VRAM/RAM/disk residency under Resource Governor sub-budgets; disk residency
   requires an implemented backing store rather than `DiskTierConfig` alone.
4. Heat-based caching, asynchronous transfer, and budgeted prefetch.
5. Batch-union residency plans and scheduler affinity tie-breakers.
6. Metrics for cache hit rate, transferred bytes, stalls, imbalance, and prefetch
   waste.
7. Stress tests proving the configured VRAM ceiling is not exceeded.

Acceptance gate: models larger than VRAM run without changing routes/precision, hot
working sets converge, and lowering the live ceiling causes deterministic demotion or
an actionable error rather than OOM.

## 13. Open questions and risks

1. **ORT weight ownership:** can an EP/custom `QMoE` kernel lazily access expert
   slices without ORT materializing the full initializer? If not, Phase 3 needs an
   external-data/lazy-initializer extension or an engine-owned custom op.
2. **Fusion coverage:** which standard GroupedMatMul router/FFN structures have
   a complete, boundary-safe lowering proof and a supported private EP target?
   Unrecognized patterns keep their standard execution; Microsoft schemas remain
   separate interoperability inputs.
3. **Packing validation result:** Phase 1 must determine whether Mobius
   `MatMulNBits` packing and ORT `QMoE` packing are byte-identical across zero-point
   defaults, transpose conventions, and EP prepacked layouts; otherwise it must
   specify and test the required conversion.
4. **Numerical reproducibility:** grouped/batched kernels may change rounding versus
   per-token execution. Define tolerance and deterministic modes.
5. **Budget arbitration:** static partitioning wastes memory; fully dynamic
   KV-versus-expert competition may oscillate. Start with governor-controlled
   sub-budgets and measured rebalancing.
6. **Cold-tier latency:** SSD streaming is capacity support, not a throughput claim.
   Surface expected bytes/token and avoid prefetch amplification.
7. **Routing prediction:** prediction quality is workload/model dependent and can
   waste bandwidth. It remains opt-in until measured.
8. **Expert parallelism:** multi-GPU all-to-all can dominate small batches and needs a
   separate topology-aware design.
9. **Security and integrity:** external expert slices need the same bounds checking,
   model-signing, and immutable-file assumptions as other model weights.
10. **Model breadth:** Mixtral-like SwiGLU is only the first target. Tests must cover
    shared experts, dense replacement layers, grouped routing, and nonuniform expert
    shapes before claiming broad compatibility.


## EP-private fusion targets

NXRT-owned operators use `pkg.nxrt._private` (private opset 1). The former
`pkg.nxrt` domain has no runtime alias. Standard ONNX `GroupedMatMul` remains in
the default domain at opset 29; Microsoft `MoE` and `QMoE` remain in
`com.microsoft`. A source spelling does not by itself prove equivalent routing,
tie-breaking, masking, bias, activation or reduction semantics.

MoE models expressed with GroupedMatMul are a primary input representation.
Optimization belongs to each EP's claim/compile pipeline, after receiving the
complete graph (including control flow). Reusable recognition and boundary
checking use the shared IR pattern infrastructure. The provider only installs
rewrites whose target kernels it supports; graph outputs, outside consumers and
lexical captures prevent removal of observable intermediate values.

| Source structure | Execution / lowering target | CPU | CUDA |
| --- | --- | --- | --- |
| Standard dense GroupedMatMul-29 | Standard grouped kernel | supported | supported |
| Eligible affine decode + GroupedMatMul | Private AffineQuantizedGroupedMatMul | supported | supported |
| Eligible DequantizePacked-29 + GroupedMatMul | Private PackedGroupedMatMul | supported | supported |
| Closed supported affine/packed/mixed routed-MoE pattern | Private QuantizedRoutedMoE | whole-region fusion | retains projection-level execution; no whole-region target |
| Closed FLOAT split-bank pattern with full-expert Softmax, TopK and unmasked combine | Private SoftmaxFirstRoutedMoE | whole-region affine/packed/mixed fusion | affine/affine whole-region fusion on standalone CUDA |
| Microsoft MoE | Microsoft MoE entry | supported | no equivalent advertised entry |
| Microsoft QMoE | Microsoft QMoE entry | supported | supported |

QuantizedGroupedFusion precedes RoutedMoeFusion on CPU. The latter is installed
only when its private target is registered. CUDA does not install that whole-MoE
rewrite. The whole-region target uses one shared routing/activation core and an
explicit encoding per expert bank: affine UINT4 or canonical FLOAT32
DequantizePacked. The two banks may use different encodings. Packed scale/zero
slots are absent, and rounded FLOAT16/BFLOAT16 decode paths are not absorbed.
The paired gate/up row count determines logical intermediate width; UINT4
row padding is never treated as another feature. Both banks are checked against
that logical geometry. Encoding dispatch occurs before the token/expert loops; packed dots share the
canonical grouped decoder and keep source block/column accumulation order. The
complete operation workspace binds before payload reads, and output staging
protects overlapping inputs. CPU's ORT-plugin registry continues to expose only
projection-level targets; this whole-region target requires the standalone CPU
registry. Its shape rule preserves symbolic X dimensions in Y without reading
weight payloads; known non-FLOAT activation/router types, invalid ranks, and
missing required input slots are rejected before output inference. The plugin
shape adapter delegates to this same metadata-only rule with no shape-value
operands. This does not register the whole-region target in the ORT plugin or
add compile-time graph rewriting there.

Plugin subgraphs can route an exposed ORT output back into a later node. The
producer writes the original ORT allocation; consumers borrow that payload until
Compute returns. Output-reader slots are resolved at compilation, and ordinary
and kernel-sized output paths use the same publication boundary. No duplicate
intermediate payload or workspace grant is introduced. This removes the former
claim rejection for internally reused subgraph outputs, but does not itself
install whole-MoE rewrites in the ORT plugin.

Standalone CUDA instead installs the softmax-first rewrite: it keeps
the standard Softmax, ranks its rounded FLOAT probabilities, and publishes the
staged output only after scale validation. The shipped ORT CUDA plugin does
not register this private target.

These capability statements do not claim every dense, packed or vendor
MoE graph can be normalized into one arithmetic implementation. CUDA execution
still requires a CUDA device; Host tests and compile checks do not prove GPU
numerics or performance.

Historical benchmark archives retain the domains and source seals actually
measured. Current fixtures and generators author the private domain; pinned
external fixture exporters are explicitly converted before serialization.
