# Independently placed expert bodies

The CPU EP can retain one operator's routing and final reduction while placing
explicit expert IDs on a tensor-body provider. The SelectedLogits MoE pattern
exports a complete interleaved first/activation/down body with FLOAT activations
and either affine UINT4/affine UINT4 or GGUF Q4_0/Q4_0 banks. Independently routed
packed projections export their own complete decoding/MatMul program, preserving
the enclosing graph's separate gate/up/down and activation operations. Source alpha, beta, clipping,
interleaved gate/up rows, threshold masking and multiplication order remain part
of the proved source contract.

## Whole-layer device execution is a separate placement contract

The expert-body configuration below keeps routing and final reduction on the
Host. Even when every expert is eligible, it invokes complete expert programs
separately; eligibility alone does not fuse the whole layer into a device plan.

An explicitly selected primary plugin can instead claim the original standard
ONNX graph, including routing, both GroupedMatMul projections, activation,
weighting and reduction. Validate its actual compiled region and outputs with
CPU fallback disabled. A single plugin region does not prove a single GPU
kernel, absence of internal host reads, device graph capture, or persistent
encoded-weight residency.

Do not select this strategy automatically from a Cached expert policy: claiming
the whole graph may bind all banks and bypass the intended encoded-byte cache
and CPU-miss behavior. Whole-layer admission must establish its own coarse
capacity boundary, backing ownership and completion semantics before replacing
that policy. Index validation must also stay in place unless a region-local
proof establishes the live index range; having observed valid indices on a
previous run is insufficient.

The [Q4_0 whole-layer correctness qualification](../validation/whole-layer-mlx-moe-20261208/README.md)
exercises this separate primary-plugin route on an actual Apple GPU. Its eager
execution result is not evidence of whole-layer capture or bounded residency.
The trace includes internal general-region cache hits despite the outer eager
path. Inspect regional events separately from whole-Compute path counters;
those internal regions do not report captured packed projections.

A [fixed-bank follow-up](../validation/whole-layer-fixed-banks-20261208/README.md)
qualifies immutable encoded initializers with the existing coarse resource
scopes. Its runtime bank-wrap reduction does not establish physical residency,
whole-layer capacity or elimination of internal host reads.

The [shared TopK reflection proof](../validation/topk-reflection-capture-20261208/README.md)
and its consumer are integrated in [MLX EP #188](https://github.com/onnxruntime/onnxruntime-ep-mlx/pull/188).
The live score shape and immutable reflection constant establish the expert
range in the owning EP compile scope. On M1 Max, the integrated plugin captures
both packed projections with fixed and mutable banks; 316 plugin tests and
strict Clippy pass. Existing released plugin binaries require rebuilding or a
new plugin release to acquire this behavior. This does not establish whole-layer
capture, physical residency or speedup. The plugin currently pins the public IR
Git revision; Rust crate publication needs the corresponding registry release.

The [MLX #189 numeric-constant follow-up](https://github.com/onnxruntime/onnxruntime-ep-mlx/pull/189)
removes the remaining scalar/list Constant boundaries by declaring their
immutable semantics. A cold aggregate numeric-list limit keeps large literals
out of template copies. Both whole-layer fixture variants now enter one
30-node internal region, including both packed projections, with one miss and
two hits per fresh process; 318 plugin tests and strict Clippy pass. The frozen
#188 plugin instead yields four internal regions in the same tests. This
establishes complete capture for these fixtures, while the outer dispatcher
still reports eager. It establishes neither a single GPU kernel nor full-model
performance, physical residency, or whole-layer capacity guarantees.

The [dynamic-token recovery qualification](../validation/whole-moe-dynamic-capture-20261208/README.md)
keeps one session alive across `3, 3, 5, 3, 5, 3` rows with changing router and
encoded-bank data. All six outputs match the unfused reference. Larger rows
use typed Host-data deferral on MLX; the small signature retraces after native
family retirement and subsequently hits its cache again. The dynamic source
retains a runtime Shape tail outside its 30-node packed region, so this is not
complete capture of all 31 dynamic-source nodes.

The [paired M1 Max latency cohort](../validation/whole-moe-capture-latency-20261208/README.md)
does not qualify a performance improvement for this small fixture. Its apparent
steady-state median reduction is smaller than within-baseline variation, with
A/A controls and all 2,880 numerical checks retained. Full capture is a validated
capability here, not evidence to change placement policy or a full-model speedup.

The [current-code original-model qualification](../validation/current-mlx-full-model-20261208/README.md)
uses the merged upstream plugin on the original Qwen4 checkpoint, with a fresh
current CPU reference. All four complete vocabulary rows match within tolerance,
with identical argmax IDs, and the trace records 446 packed-region cache hits.
The three device partitions admit 11,664 source nodes including all 120
GroupedMatMul nodes; four source nodes remain on CPU. This short teacher-forced
run validates actual full-model execution and internal capture, not throughput,
free-running generation, bounded GPU residency or selective paging.

## Configuration

Plugin construction takes an explicit `PluginSessionOptions` owner in addition
to its library, registration, names and CPU Host. Native Engine `Plugin` and
`HybridExperts` devices carry the same `session_options` value through decoder,
external-KV, workflow and expert-body creation. Empty options preserve backend
settings; keys and values must be UTF-8 without NUL and keys must be unique.

```rust
use onnx_runtime_ep_api::abi::PluginSessionOptions;
let options = PluginSessionOptions::new([
    ("ep.mlx.cache_limit_bytes".into(), "536870912".into()),
])?;
```

The generic bridge copies neither vendor policy nor quota logic into dispatch.
It supplies ORT's `HasSessionConfigEntry`/`GetSessionConfigEntry` during the cold
`CreateEp` call; the plugin must copy its settings before returning. Capability
queries and compiled plans use the same factory construction and RAII teardown
against a pinned configured image, including when creation or discovery fails. Debug formatting lists keys
without printing potentially sensitive values.

For the checkpoint probe, use `--plugin-option KEY VALUE` for each entry. Native
options belong to the explicitly configured provider, rather than the Session
builder's runtime optimization options. MLX cache and wired settings affect its
shared process allocator and persist after session teardown; choose consistent
settings before starting work. A cache limit controls reusable free buffers,
not total active memory, physical residency or expert placement. No limit is
selected automatically. Cached kernel dispatch never queries options; a lazy
cold compile can create another configured EP instance. No resource reservation
or quota return is added.

The [cold-configuration qualification](../validation/plugin-cold-config-20261208/README.md)
checks standard getters, creation-failure cleanup, actual MLX option precedence,
compile-off behavior and default capture. A configured 512 MiB MLX free-cache
short run of the original model preserves all complete vocabulary outputs.
MLX [#190](https://github.com/onnxruntime/onnxruntime-ep-mlx/pull/190) fixes the
session compile-off switch to remove regional capture as well as whole-plan
capture; it leaves enabled families' independent guards intact.

The standalone Host advertises its actual CPU Host-device identity to the
explicit backend; it does not infer or synthesize a GPU inventory from a provider
name. A backend must accept that Host binding or manage its own accelerator
context. This bridge is not a replacement for ORT's full hardware enumeration.


Configure and initialize the Host CPU provider with the session's resources and
weight store first. The placement fork shares that context and its existing
workspace pool; it does not replace the Host provider used by the plugin.

```rust
use std::{path::PathBuf, sync::Arc};
use onnx_runtime_ep_api::{ExpertPlacementPolicy, Result};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_session::PluginExecutionProvider;

fn place_expert_one(
    host: &Arc<CpuExecutionProvider>,
    mlx_library: PathBuf,
) -> Result<Arc<CpuExecutionProvider>> {
    let target = Arc::new(PluginExecutionProvider::new(
        mlx_library, None, "mlx", "mlx", host.clone(), Default::default(),
    )?);
    host.fork_with_expert_body_provider(
        target, vec![1], ExpertPlacementPolicy::StaticEligible,
    )
}
```

Pass the returned provider to `InferenceSession::from_graph_with_provider` with
the original graph and WeightStore. Expert IDs are global bank IDs, not positions
in a routed batch. Every exporting node validates its IDs against its own expert
count. Factories without an expert-program capability retain ordinary CPU
execution. For an exporting factory, unsupported encoding or geometry fails
with its reason; requested placement is not silently changed to CPU. Omitting
this configuration preserves the existing native CPU path, including its other
encodings.

Affine export requires concrete bank geometry, power-of-two blocks at least 16
that divide the projection depth, and an omitted zero point equal to the target
MatMulNBits default 8. Explicit packed zero points retain their exact row/block
layout, including odd block counts. Packed/GGUF source decoding is not
reinterpreted as affine storage. Target-bound source banks must be contiguous
Host tensors. Unsupported strides are rejected rather than materializing a
whole bank inside the routed operator.

Q4_0 export takes logical expert geometry from each bank's DequantizePacked
metadata and validates its actual byte-shaped source separately. Each body
borrows only one expert's exact encoded byte range and evaluates standard
DequantizePacked-29 -> Transpose -> MatMul before the same complete activation
and down projection. CPU-selected experts keep the existing encoded-bank dot
implementation. This does not reinterpret Q4_0 as MatMulNBits, add per-expert
admission or retain a decoded whole bank. Other/mixed packed formats remain an
explicit placement refusal with the actual source encodings in the diagnostic.
A complete plugin body claim does not imply general compilation or a single GPU
kernel: the MLX packed path may execute eagerly or decode then call GEMM.

## Independently routed dense projections

Standard GroupedMatMul-29 with FLOAT activations, weights and outputs supports
`Cached` expert placement through the same driver as encoded projections.
Each expert program retains its original physical weight slice: [K,N] for
transB=0, or [N,K] followed by standard Transpose for transB=1. MatMul produces
its result before a separate standard Add applies the optional original [N]
bias. Neither bias initialization nor Gemm replaces that arithmetic boundary.
Routing and output occurrence order stay with the original grouped operation.

Every weight and bias operand must have concrete expert-major geometry.
Dynamic M and S may use independent symbolic names: the original runtime
protocol still derives and validates [M,K], [M,S] and [M,S,N] before body
execution. The same cold boundary validator checks all three projection kinds,
rejecting conflicting known static extents and invalid route/output ranks. Live source dtype, exact shape, Host span and contiguity are
checked before any target call. A remaining graph-produced strided bank is explicitly
refused rather than silently copying the entire bank through Session's view
materializer. Strided activations and routes retain their ordinary row/snapshot
support. Bind a contiguous bank or omit expert placement for such source views.

CPU misses share Native's original ascending-K contraction order, then apply
bias. Dense, affine and packed programs reuse the existing certified source
owners, byte-limited cache, bounded operation workspace, scratch checks and
successful-only publication. Larger batches bind actual current weights/bias
without retaining them; uncertified mutable small-batch operands remain on CPU.
No new per-expert admission/return or execution protocol is introduced.

FLOAT16, BFLOAT16 and DOUBLE grouped operations keep their existing native
capabilities and precision; this FLOAT placement boundary does not cast them.
Empty expert/width/depth axes also retain native execution, including zero-K
bias and invalid-route behavior. Empty M/S batches execute no target body and
retain the source kernel's validation rules. Independent projection placement
currently uses Cached policy and declines device graph capture.

## Independently routed packed projections

`PackedGroupedMatMul` supports `Cached` placement over the source operation's
original group indices. Its complete expert program is standard
DequantizePacked-29 -> Transpose -> MatMul. The logical expert-major geometry,
format and precise per-expert byte ranges come from the original bank metadata;
no decoding format is relabeled or repacked. The exporter accepts the runtime's
packed formats, including Q4_K; the selected provider must support the exported
format and graph. FLOAT activation, decoded weights and outputs are required.
Other placement policies currently return an explicit diagnostic for this
projection path. Ordinary native execution retains its original support.

This path does not fuse separate gate/up/down graphs into SelectedLogits or
SoftmaxFirst semantics. Each projection reads its actual route IDs once, groups
complete occurrences, gathers bounded tiles, executes its CPU or target experts,
and scatters results into original output positions. Duplicate IDs, including
more selections than experts, retain every occurrence. Source softmax, explicit
activation, probability multiplication and reduction execute in their original
graph order. Every output is staged until the whole projection succeeds.

Original immutable inline owners and certified mapped sources share the same
cache implementation as complete SelectedLogits bodies. Dynamic output extents are derived from actual input metadata through the
ordinary graph-kernel shape protocol, validated against declared facts before
output allocation. This does not create an output-owning sub-Executor. Workspace preparation
shares the context-keyed scratch prefix cache; target live requirements must fit
the operation's admitted lane. Zero expert/row/depth geometry keeps the native
kernel's existing validation and read-free behavior rather than compiling a
zero-work target body. Cached placement declines device graph capture.

## Independently routed affine projections

`AffineQuantizedGroupedMatMul` uses the same `Cached` placement driver as packed
projections. Its complete expert program is MatMulNBits over the original
UINT4 codes, FLOAT scales and optional packed zero points. Every original
expert-major operand participates in the cache identity and capacity; scales
and zero points are retained with their matching codes, never inferred from a
packed format or decoded into a whole bank.

Export requires a power-of-two block size of at least 16 dividing the original
depth. When zero points are omitted, the source's implicit zero must equal the
target MatMulNBits default 8. Explicit zero points preserve row boundaries,
including odd block counts. Other source geometries retain ordinary CPU support
but explicitly refuse configured placement. Empty banks remain native; empty
row or selection batches retain native affine scale validation and execute no
target body. The same route snapshot, bounded staging, successful-only output
publication and operation workspace apply to both encoded projection kinds.

On Apple M1 Max, the loaded affine projection cache test also passes with a
strict real MLX target for both omitted and explicit packed zero points. Across
four changing route snapshots per case, the test verifies twelve actual target
body calls, retained-program reuse, full-cache CPU misses and nonzero outputs
against an independent scalar source decoder. This establishes numerical
execution on that device; it does not measure latency or GPU allocation bounds.

## Explicit cost-based selection

The configured IDs establish target eligibility; `StaticEligible` retains the
explicit placement above. `EstimatedCosts` compares caller-supplied
`ExpertCostEstimate::new(per_row_ns, per_launch_ns)` values for CPU and target.
These estimates describe the actual source geometry, encoding, provider and
thread configuration, and the intended cold or warm regime. They are not an
automatic profiler or a promise that device weights are resident.

After the source produces its route snapshot, dynamic selection chooses one
target for each complete eligible expert group. Each group's estimate includes
its routed tasks and the actual nonempty token-tile fragments that will execute
it. Sparse rows can therefore cost more invocations than equally many clustered
rows. The fixed per-invocation coefficient includes gathering, binding, transfer,
execution and output handling as applicable to that provider; for CPU this is a
fragment cost, rather than a GPU launch. A strict lower target estimate selects
the target; equal estimates select CPU. Overflow rejects the operation with its
configuration context before any body execution or output publication.

Selection borrows storage from the existing operation workspace. Tile execution
reads the complete-group decision and preserves the original contribution slots
and rank-order reduction. An execution failure returns its error; it does not
retry the group on another provider. The static policy does not scan routed rows
to estimate costs. This synchronous choice adds neither selective paging nor
asynchronous overlap. Explicit estimates need separate calibration and matched
measurements before making a performance claim.

## Bounded hybrid expert cache

`ExpertPlacementPolicy::Cached(ExpertCachePolicy::new(encoded_bytes,
cpu_miss_share, max_batch_rows)?)` opts into a bounded LRU of complete target
programs per compiled routed operator specialization. Configure it through the same placement fork above. Eligibility still
comes from explicit expert IDs. This follows the hot-expert / CPU-miss split in
[llama.cpp's MoE cache](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md).

Small batches warm the cache on the target until it is full. Hits always use
the target. After filling, a fixed-point accumulator applies the configured CPU
share to eligible misses across requests. Selected hits and target misses are
protected for the entire route snapshot; additional misses use CPU when they
cannot fit. Eviction never exceeds the configured entry capacity. Large batches
use the existing uncached target path. A budget smaller than one complete expert
selects CPU. No measured latency improvement is implied by this policy.

Capacity is computed from original dense or encoded operands, including scales and zero
points. It bounds retained programs by encoded weight size, rather than claiming
a hard VRAM or process RSS ceiling. Target-derived allocations remain governed
by the provider allocator and existing execution resource context. There is no
per-expert resource admission.

Cached programs receive activation inputs and immutable original expert slices
as initializers. Retained inline owners or certified mapping leases establish
identity and lifetime; a changed mapping generation invalidates programs.
Mutable or uncertified source operands, including allocator copies that no longer
alias an original inline owner, clear the cache and execute on CPU using
the current bytes. No whole-bank decoding, repacking or copied source cache is
introduced. The exporter still supports only the encodings listed above, and
the target must actually support the complete exported graph and Host output
boundary. This does not enable the CUDA fused MoE path's separate compiler.

Execution remains synchronous. Cached placement explicitly declines device graph
capture because a request can compile, evict or execute CPU experts. Target
failure propagates without fallback and caller Y remains unpublished. A cached
program's live scratch requirement must fit the operation's admitted bound;
its metadata reply is queried afresh rather than reused from a different kernel.

CPU CI compares nonzero cached experts with the original unfused Native graph,
covering warming, hits, fractional CPU misses, capacity, large batches, eviction,
mutable source changes and retry after a target failure. Its reference adapter
uses the existing Native owned-output compiler and copies into the test output;
it does not change production compiler boundaries or establish GPU residency.
The ignored `hybrid_cache_gpu_retains_nonzero_experts_and_splits_cpu_misses`
test requires `NXRT_HYBRID_MOE_TEST_PLUGIN`, with optional
`NXRT_HYBRID_MOE_TEST_PROVIDER` (default `ml_drift`) and
`NXRT_HYBRID_MOE_TEST_DEVICE` (default `metal`). It requests strict target claims
and treats missing libraries, unsupported graphs and numerical mismatches as
failures. A resource-enabled plugin with a Native arena factory is required
for this loaded-model test; ship its matching device runtime assets as well.

On M1 Max, the loaded affine UINT4 test passed four changing route snapshots
against the unfused Native oracle: six actual MLX body calls and three total
body compilations (one unbound body plus two retained experts). The cache held
two experts, and CPU executed the full-cache misses with CPU miss share 1.0.
The test ran with ORT unavailable. This proves mixed numerical execution and
program reuse on this device, rather than a VRAM or latency measurement.

Targeted Native validation passed eight Session tests (seven hardware-only tests
were excluded), three placement API tests, seven CPU dispatch placement/scratch
tests and strict Clippy for EP API, CPU EP
and Session across all targets. The five cache tests include nonzero arithmetic
and a changed mutable operand. The hardware-only cache test was then run
explicitly and passed with no skips or CPU fallback for target bodies.

## Execution and ownership

The selected versioned factory exports a complete tensor graph and finishes the
routed kernel after target compilation. Generic Session code does not recognize
MoE operator or provider names. The target must honor the
`TensorBodyOutputStorage::CallerProvided` Host boundary. The native tensor-body
Executor currently supports `KernelOwned` only and rejects this requirement
before creating an execution plan.

Each immutable expert operand carries canonical contiguous body strides proved
when its source program is exported. The same constructor checks addressable
storage and an exact expert-byte partition of the original source. Complete
MoE bodies and independent projections borrow that layout; uncached projection
tiles do not reconstruct stride vectors or allocate operand-view containers for
the supported signatures. Cached complete bodies bind only activations rather
than constructing and immediately discarding original source views. Live source
offsets/backing, retained owners and target scratch checks remain in their
existing execution boundary. This removes redundant metadata work, not a
measured whole-inference latency result or a new resource-accounting guarantee.

One admitted Host workspace contains the operator's immutable routing decisions,
explicit activity mask, grouping metadata, output staging and bounded token-tile
buffers. Foreign dispatch shares a coarse 1 MiB staging preference for gathered
activations, target outputs and contributions, with a checked one-row minimum.
Execution still chooses the largest tile fitting the actual operation loan; a
larger preference is not mandatory admission or a physical memory ceiling. Global routing and Y
staging are separate parts of the same workspace. Capacity refusal remains an
ordinary operation-level admission failure.
The stock CPU-only tile preference remains separate and unchanged. Prefix
metadata preparation may cover more row counts at cold/context growth; steady
lookup still reuses its bounded stable-context table. See the
[scoped M1 Max A/B study](../benchmarks/2026-12-08-coarse-expert-staging/README.md)
for the observed fewer synchronous fragments, larger retained Host extent and
latency result; these do not establish a full-model or CUDA result.

The source computes routing once. Grouping uses the source's explicit activity
mask, without inferring activity from weights. Tiles borrow stable bucket ranges
using binary searches and retain original contribution slots. CPU experts reuse
the native dot and activation routines. Target experts receive borrowed views
of one global expert's bank slices and write into tile output staging. Each tile
folds active contributions in original rank order using `dot * probability`.
Caller Y is published only after the entire operator succeeds.

Target calls reuse one Host scratch lane inside the same operation loan. The
body declares metadata-ready, step-scoped scratch through the existing kernel
workspace API. Preparation caches a prefix maximum over every possible group
row count, including alignment, because smaller groups can require more scratch
than larger ones. Minimum capacity suffices; preference alone does not force
growth. For static and estimated-cost placement, no metadata query or checkout occurs in the expert loop. The prefix
cache is scoped to the target provider's execution context, with transactional replacement
on context changes. The outer wrapper reports Deferred metadata and resolves
its bound at live preparation, before parent admission; it cannot assume the
outer CPU context covers a different provider's requirements. Each uncached body receives
its original cached metadata reply through live Ready/Bind preparation, resolved
inside the borrowed lane. HostAdmission is rejected, preserving operation-level
admission. Deferred body metadata or persistent requirements fail before
admission with target/row context. A target that declares no scratch receives an explicit zero-byte lane, so an unexpected
plugin Host request fails rather than creating a hidden per-expert loan.
The operator introduces no per-expert resource admission or return. This does
not govern the plugin's internal GPU allocator. Current MLX execution is
synchronous; this implementation does not establish asynchronous CPU/GPU overlap,
persistent device expert residency, selective upstream paging, or a latency win.

## Validation

The CPU test uses the original unfused standard graph as its numerical oracle.
A foreign protocol stub is exact for one deliberately zero down-projection
expert; the other experts remain nonzero. This exercises production placement,
workspace bounds, failure/publication and nested control-flow paths in CPU CI.
It does not simulate GPU arithmetic.

The explicit hardware test uses real MLX for the placed expert and native CPU
for the others, both through the factory-built kernel and native session. It
checks dynamic group rows, changed runtime banks, odd-block zero-point padding,
clipping, threshold/NaN masks, fully inactive batches, minimum/preferred loans,
nested If captures, actual target invocation and stable compile counts.

```sh
NXRT_MLX_PLUGIN_PATH=/path/to/libonnxruntime_mlx_ep.dylib \
  cargo test -p onnx-runtime-session --lib \
  executor::native_graph_tests::mlx_routed_dispatch_matches_original_grouped_matmul_source \
  -- --ignored --exact --test-threads=1
```

Use a plugin built against the configured ORT ABI and an environment with access
to the real Apple GPU. A missing library/device is an explicit test failure, not
a skipped numerical comparison or CPU fallback.

## Certified source-view import reuse

The separate opt-in source-import test supplies real `WeightStore` mappings and
an initializer-source catalog to one factory-built routed kernel. It places
expert 1 on MLX and varies its group size across three, two and one rows.
Distinct packed weights, scales and zero points distinguish banks, experts and
generations; ordinary mutable banks, a second offset and a separate mapping
owner are checked against the unfused graph. Weak references tied to the
actual mapped files observe retention after Store/catalog drop and release
with the last cached kernel owner. The existing operation-wide scopes are
reused; this adds no per-expert admission.

Use a resource-enabled MLX build with structured `mlx.immutable_import` events
([MLX EP #174](https://github.com/onnxruntime/onnxruntime-ep-mlx/pull/174)) and a
fresh trace path:

```sh
NXRT_MLX_PLUGIN_PATH=/path/to/libonnxruntime_mlx_ep.dylib \
ONNXRUNTIME_EP_MLX_TRACE=/tmp/fresh-expert-imports.json \
  cargo test -p onnx-runtime-session --lib \
  executor::native_graph_tests::expert_dispatch_fixture::source_import_tests::placed_mlx_experts_reuse_certified_sources_across_routes_and_mapping_owners \
  -- --ignored --exact --test-threads=1
```

On M1 Max, nine real MLX general-path computes/evals passed. The trace contained
18 unique imported source views across two mapping owners and three owner/offset
sets, totaling 16,416 bytes; every expected key occurred once. This establishes
source-view reuse and mapping lifetime for this placed expert in one resource
context. The file-loading path has separate coverage below. This factory test
does not establish quantized derived-weight materialization reuse, multi-expert
residency, asynchronous overlap, paging, process RSS or a latency improvement.

## Loaded external models

The loaded-model test serializes the original standard graph and six external
weight banks into an ONNX model and one page-aligned bank file. It loads that
file through `SessionBuilder`, with `ResourceMappingAdmission` and three retained
operation scopes. The common cold executor boundary prepares the source catalog
from the actual loaded `WeightStore`. The test supplies no catalog, source-view
tags or factory-built routed kernel. CPU EP passes perform the production
grouped-projection and routed-MoE fusions with generic optimization disabled.

```sh
NXRT_MLX_PLUGIN_PATH=/path/to/libonnxruntime_mlx_ep.dylib \
ONNXRUNTIME_EP_MLX_TRACE=/tmp/fresh-loaded-expert-imports.json \
  cargo test -p onnx-runtime-session --lib \
  executor::native_graph_tests::expert_dispatch_fixture::loaded_source_tests::loaded_external_moe_runs_placed_mlx_experts_and_reuses_source_views \
  -- --ignored --exact --test-threads=1
```

On M1 Max with the production MLX EP, nine Session Runs passed against the
unfused standard-graph oracle while changing activations. Expert 1 received
three, two, one or zero rows; the two entirely unselected batches made no MLX
body call. The trace recorded seven MLX general computes/evals and six imported
views, totaling 5,472 bytes. Every expected owner/offset/bytes/dtype/shape key
occurred once, including both the file offset and expert slice offset. The
owner ID is observed from the loader's actual mapping. The admission-policy
weak reference expires after Session and imported-body destruction.

This covers one configured Session, one mapping owner and one placed expert.
It establishes neither derived-weight caching nor an inference latency gain.
GenAI engine mapping admission and its native resource envelope remain separate
integration work; the test configures these through the Session API.

## Softmax-first consumed routes

The native CPU SoftmaxFirst pattern exposes a `RoutedProgram` over the same
`ExpertRoutes` snapshot consumed by its expert projections. TopK selects from
the original full-axis FLOAT probabilities once; grouping preserves every
occurrence and probability bit, including zero and non-finite weights. There is
no SelectedLogits activity mask or selected-only probability normalization.

One operation workspace owns the route decisions, grouping and projection
staging. A complete coarse partition schedule runs all first projections, then
one full occurrence-ordered activation phase, then all down projections and
original-slot reduction. Exp sees the original complete tensor length: splitting
it into smaller expert groups could change the CPU scalar/SIMD implementation
choice. The driver must successfully execute its supplied operation before Y
is published; refusal, incomplete execution or unwinding leaves caller Y intact.
The existing SelectedLogits native execution remains separate and unchanged.

This is a synchronous CPU routing capability, not a SoftmaxFirst expert-body
exporter. The existing Session catalog builder currently creates exact expert
region catalogs for QMoE, not this private pattern. Exposing consumed routes
therefore does not by itself add residency guards, selective bank paging,
device placement or overlap. Those steps must preserve the same probability,
activation and reduction contracts without a second routing authority.

## Softmax-first standard projection placement

When Cached expert placement is configured, CPU preparation retains a fully
matched standard softmax-first region if both original grouped projections can
export complete expert programs. The existing logical-geometry, target-admission
and closed-region checks still run before this choice. If either source
projection cannot export exactly, ordinary whole-region native fusion remains
available. Ordinary CPU and CUDA fusion configuration is unchanged.

The original full-axis Softmax and one TopK stay in the source graph. Both
projections consume that TopK's indices (the down projection uses the original
flattening reshape), while the selected probability values reach the original
weighted reduction. Split, Neg, complete occurrence-shaped Exp, Add, Div, Mul
and ordered ReduceSum retain their original graph positions. Activation is
never evaluated separately for each expert; zero and non-finite weights are
not masked or renormalized. Each target receives the complete exported
projection graph through the existing strict tensor-body claim/compiler path.

First and down projections use independent existing encoded-operand caches,
route grouping, bounded staging and workspace lifetimes. This is one TopK
routing authority, not one shared ExpertRoutes object or a single whole-layer
workspace loan. Standard intermediate tensors remain live according to normal
Session liveness, so this path is not a claim of lower peak memory or faster
inference. Cache limits remain per compiled projection specialization. It adds
no per-expert quota API, asynchronous overlap or selective paging.

With Cached placement, shared preparation also expands a proved authored private
SoftmaxFirstRoutedMoE into this occurrence-preserving topology. Its router input
already contains probabilities, so expansion adds one TopK and no Softmax. Both
original encoded banks are reused by private grouped projections; no whole-bank
decode is introduced. The complete Exp boundary and slot-ordered weighted
reduction remain outside the independently placed projection programs.

Expansion requires both projection exporters to prove their source geometry.
Unsupported metadata retains the original Native private kernel. Original
output identity is preserved, including downstream and lexical uses. Generated
nodes carry explicit operator versions without changing unrelated graph imports.
The source standard-domain import must already be opset 29, preserving ONNX
serialization consistency without upgrading unrelated operations.
StaticEligible and EstimatedCosts retain their existing native fusion behavior.
This does not add a complete per-expert SoftmaxFirst body exporter: such a body
would move activation across the source occurrence boundary.

## Engine hybrid expert placement

`NativeDecodeDevice::HybridExperts` retains a CPU primary executor and selects a
strict plugin for exported expert programs. With `offload_graph: false`, other
graph operations remain on CPU. With `offload_graph: true`, the same plugin may
claim supported non-expert partitions, with CPU fallback for the remainder.
Sparse-gather and routed-packed normalization precede plugin claims so indirect
embedding lookup does not decode an entire table and expert cache boundaries
remain visible. Both modes preserve original routing, projection boundaries,
activations and state semantics, and execute without ORT.
The explicit choice requires Native support and rejects an ORT backend selection.

```rust
use onnx_genai_engine::{EngineConfig, EngineDecodeBackend, NativeDecodeDevice,
    NativePluginHostArenaCapacities};
use onnx_runtime_ep_api::{CapacityRange, ExpertCachePolicy};

let config = EngineConfig {
    decode_backend: EngineDecodeBackend::Native,
    native_device: Some(NativeDecodeDevice::HybridExperts {
        library: plugin_library,
        registration_name: None,
        session_options: Default::default(),
        provider_name: plugin_provider,
        device_label: plugin_device,
        host_arenas: NativePluginHostArenaCapacities {
            weights: CapacityRange::exact(16 << 20),
            session_workspace: CapacityRange::exact(32 << 20),
            step_workspace: CapacityRange::new(32 << 20, 64 << 20)?,
        },
        cache: ExpertCachePolicy::new(2 << 20, 0.5, 8)?,
        offload_graph: false,
    }),
    ..Default::default()
};
```

These numbers are explicit example capacities, not portable performance defaults.
The cache allowance is **per compiled exporting operation specialization**: 120 independent projections
configured with 2 MiB can retain up to 240 MiB of original operands, plus target
programs and provider-derived storage. Token/selection changes accepted by an explicit kernel rebind capability retain
the same cache within one node and compilation context. Different bank geometry,
shape facts or contexts can still retain separate specializations; these do not
share a whole-model GPU memory allowance.
An expert larger than its operation's cache allowance executes on CPU; choose a
capacity appropriate to the original source geometry and measured device tier.

Actual Host arenas, mapping admission and the initializer source catalog share
the Engine's original Host authority. A target must export the Native arena
factory and support each complete tensor graph it is asked to compile; target
refusal or execution failure propagates rather than retrying that target work on
CPU. Bare GGUF import accepts this CPU-primary placement, while retaining its
refusal of unsupported whole-graph CUDA/plugin import paths. Existing parameter
adapter and shared-KV capabilities remain explicitly admitted separately.

The generic checkpoint probe accepts the same configuration before its positional
model arguments:

```sh
native_checkpoint_probe --hybrid-experts \
  /path/to/plugin.dylib PROVIDER DEVICE 2097152 0.5 8 \
  16777216 33554432 67108864 \
  model.gguf /tmp/fresh-hybrid-output 42949672960 32 100 200 300
```

The three final option values are Host weights/session/step arena capacities: decimal `BYTES` requires that size; `MIN:PREFERRED` explicitly permits a smaller arena. The minimum must be positive. Add
`--plan-only` to compile without a forward. The plan records the exact placement;
normal execution writes two complete logits rows with fixed teacher-forced
inputs for an independent comparison. `--benchmark WARMUPS RUNS DECODE_STEPS`
resets the same prefix between rounds, records synchronous prefill/decode wall
and available process CPU time, and writes each complete logits row outside the
measurement interval. It rejects empty/nonfinite or inconsistent repeated logits.
Use the same binary, checkpoint, inputs and thread configuration for CPU and
hybrid arms; inspect target traces separately to establish actual target calls.
Successful graph construction or a CPU output alone does not establish target
execution or a performance improvement.

The checkpoint probe accepts `--hybrid-graph` together with `--hybrid-experts`
to measure the explicit graph-offload mode. Inspect the compiled graph and
actual target trace before interpreting performance: capability and partition
cost determine which partitions the plugin accepts. Unsupported target expert
programs remain errors; ordinary unclaimed graph nodes use the declared CPU
fallback. This is synchronous execution and does not imply overlap.

On a target with suitable memory sharing and packed grouped kernels, the probe
also accepts `--plugin LIBRARY PROVIDER WEIGHTS_ARENA_BYTES SESSION_ARENA_BYTES
STEP_ARENA_BYTES`. This selects ordinary plugin graph partitioning without the
per-expert CPU cache wrapper. Bare GGUF import requires explicit Host arenas;
unscoped plugin and CUDA selections still fail before source admission. Sparse
gather preparation protects indirect table lookups, while standard grouped
projections remain available to the plugin's capability matcher. Unclaimed
operations retain explicit CPU fallback; inspect the actual compiled partitions
and trace rather than assuming the whole graph executed on the target.

Probe plan output also includes the source topology of each actual retained
plugin partition (node IDs, edges, boundaries and packed metadata, without weight
payloads). This permits a pre-forward audit that packed decoders and their
consumers share a claim, and that a decoded bank has not become an external
partition output. `--plan-only` exports this evidence without executing decode.


## Normalize matrix transposes before grouped preparation

The shared `GroupedMatMulTransposeFusion` folds standard rank-three bank
`Transpose(perm=[0,2,1])` chains into GroupedMatMul-29 by binding the original
bank and toggling `transB` for each transpose. Routes, bias, outputs and scalar
arithmetic remain unchanged. CPU provider preparation runs this before
quantized grouped fusion and Softmax-first region matching, including when
frontend optimization is disabled. Dense placement can therefore slice the
original physical bank; affine, packed and mixed projections can still enter
the existing decoder and routed-MoE fusions.

Removing a transpose requires matching dtypes and exact declared permuted
rank-three dimensions, including symbolic identity. Unknown or independently
named dimensions decline this rewrite: removing an operation must not remove
an unproved validation boundary. Standard explicit Transpose versions 1–29
and the canonical zero/nonzero integer `transB` semantics are supported.
Only bypassed transposes that lose every positional, graph-output and lexical
capture use are pruned. Shared or observed transposes remain live; unrelated
dead nodes are untouched. Expert-axis permutations remain subject to the
original contiguous-bank placement rejection.

This is a cold graph rewrite with no bank copy, resource grant or execution
API. It establishes neither a latency gain nor device residency, selective
paging or asynchronous overlap. See
[validation](../validation/grouped-bank-transpose-20261208.md).


## Expert program recency index

The cache indexes compiled programs directly by the already validated dense
source expert ID. Resident entries carry previous/next IDs; a warm program hit
updates fixed links, without scanning or shifting a queue of kernels. Selected
resident membership is also a direct lookup. Mask preparation still scales with
the bank expert count, and cold eviction still walks recency until it finds an
unselected victim. All current-snapshot hits and selected misses remain pinned.
The fractional CPU-share sequence, including capacity-exhausted misses, is
unchanged. Eviction still precedes compilation so a failed replacement cannot
briefly retain more compiled programs than the configured count.

This uses O(E) cold metadata slots for a nonzero-capacity cache, trading a small
per-expert index for constant-time hot lookup and promotion. A zero-capacity
cache allocates no program slots. The encoded-payload cache byte setting does
not account for this metadata or certify total RSS/device residency. No new
per-expert quota, runtime lock or dependency is introduced. This establishes a
complexity change, not a measured end-to-end latency gain.


## Fixed mapped initializers keep original source ownership

Cached expert slices retain their original SourceLease and expose exact mapped
byte-range metadata through TensorBytes. ExternalMmapRegion has one canonical
IR definition; EP views use that same type. The metadata is a lookup hint,
not proof of ownership, pointer validity, access rights or funding. Transformed
ordinary bytes provide no mapped provenance by default.

For complete tensor bodies, the plugin bridge separates the public caller
boundary from the plugin's fixed input slots. A mapped numeric initializer stays
in the Compile/fused boundary, while the host binds its retained read-only
OrtValue internally during Compute. Callers still supply only the declared
runtime inputs. Original absolute mapping offsets are used once, with a zero
view byte_offset. The existing same-domain source catalogue must validate the
actual pointer, span and original admission before a plugin can retain/import it.
The host keeps source owners through state/info release and rejects mutable
access to fixed storage. Overridable and runtime-rebound weights remain caller
inputs. Strict whole-body claim requirements remain unchanged.

Inline constants, shape literals and strings keep Compile-only handling, which
also preserves existing same-scope initializer sharing. Plugins without an
applicable immutable import still use their existing copy behavior. No C ABI
extension or new source allocation/grant is introduced. This enables the
existing MLX source-import path; it does not guarantee physical GPU residency,
absence of every device copy, selective paging or asynchronous overlap.


## Retain expert programs across row shapes

The selected routed dispatcher and independently placed dense/affine/packed
projections explicitly support token-axis rebinding. Grouped projections also
support varying selection axes. Hidden widths, banks, bias, positional signatures
and ranks stay fixed; actual source geometry, routing and workspace checks remain
mandatory. Other kernels retain exact-shape specialization by default, and a
rebind rejection explains the unsupported boundary rather than guessing.

On a shape miss, Session may move the same kernel Box from its old complete
shape key to the new complete key. It does not alias two cache entries, introduce
a wildcard lookup, or share mutable caches through locks. Node, shape facts,
input dtypes, graph/input identities, constant mask/data descriptions, provider,
opset, executor artifact configuration, scope and resource Arc identity must all
match within the same Session graph/WeightStore lifetime. These cold identity
checks are not ownership or funding proofs; existing owners remain authoritative.

All owned capture tokens reset before any cache/memo/readiness mutation. A reset
failure keeps the old entry and workspace evidence; an earlier successful native
reset is not rolled back. Success revokes old workspace collection subscriptions,
moves the same compiled kernel and node state, and replans workspace from actual
metadata. Steady exact-shape prebinding remains unchanged. Changing T therefore
does not duplicate a proved expert cache or recompile its retained target bodies.
This removes a per-shape source of retained programs, not the distinction between
per-operation encoded cache limits and the actual shared backend Weights arena.


## Publish cold programs after successful execution

A cold cached expert remains a local compiled owner while actual workspace
preparation, bounded binding and its first complete body execution run. Only a
successful return inserts it into the resident LRU. Preparation/execute errors
and unwinds never publish that cold program. The previous unselected victim is
still evicted before compilation, so entries plus the local program never exceed
the configured program count. Selected hits stay protected. A warm hit retains
its existing touch/execute behavior, including keeping its entry after a failed
call.

Both selected MoE and independent grouped projections use the same cache
transaction. The execution closure contains preparation guards, so they settle
before a failed local kernel wrapper drops. Backend owners, deferred releases
and quarantine remain responsible for actual device completion and backing;
dropping the wrapper does not certify completion or immediate physical release.
Errors still propagate. This does not add an automatic CPU fallback for opaque
plugin failures, per-expert resource grants, a readiness flag or a mutable pool.

### Cold native arena capacity selection

`NativeArenaFactory::prepare_scope` and Engine Host arena fields use the existing
`CapacityRange`. The backend certifies rounded minimum and preferred sizes before
funding. A preference gets one exact non-reclaiming admission attempt; an
unsupported or capacity-declined optional admission uses the required minimum.
Only the minimum may invoke the existing pressure policy. No native backing is
created for a declined preference, and no intermediate unverified byte count is
passed to the backend.

Engine prepares its three arenas as a group with `prepare_scopes`. If an earlier
preference crowds out a later required minimum, a typed admission refusal drops
the incomplete group and permits one all-minimum retry. Native create errors,
configuration errors and ownership failures abort without replay. This is cold
preparation before graph compilation or inference; it adds no per-expert or
per-token admission. Chosen sizes remain inspectable through each scope's
capacity. A caller must supply a minimum adequate for its actual workload; this
is not automatic workload sizing, selective paging, a device OOM recovery rule,
or a total process/device memory ceiling.

The scoped CPU and actual Metal evidence is in
[`native-arena-capacity-20261208`](../validation/native-arena-capacity-20261208/README.md).

## Original-model cached expert target execution

The current Native HybridExperts path has been exercised on the original full
Qwen4-35B-A3B-Q4_K_M checkpoint with an explicit 8 MiB encoded cache per exporting
operation, CPU miss share 0.5 and maximum cached batch rows 8. The CPU-primary
graph retains its 120 packed grouped projections. Four complete vocabulary rows
match a fresh same-binary CPU run within the declared tolerance, with actual MLX
source imports and 5,244 target applications. All applications report three-node
internal packed capture regions, including 3,084 capture hits. These are internal
capture hits, not expert-LRU or measured CPU-route counts.

This qualifies the existing live cached-target path, not the standalone CUDA
double-buffer strategy. The candidate still crosses thousands of small target
boundaries and has not qualified a throughput gain. MLX
[PR #192](https://github.com/onnxruntime/onnxruntime-ep-mlx/pull/192) bounds backend
source-cache ownership by current input positions; escaped device data retains
its backing independently. Grouping target work remains a follow-up. The
per-operation encoded limit, native arenas and process-wide MLX free-buffer cache
are distinct controls; none alone proves total physical residency. See the
[complete vectors, raw trace and fixed protocol](../validation/full-model-hybrid-mlx-20261208/README.md).


## Coarse CPU/target overlap for independent projections

Packed, affine and dense grouped projection dispatch can run CPU misses alongside
the synchronous target EP applications. Placement still consumes the same
completed route snapshot; neither side reruns routing. One CPU task covers the
whole projection, rather than issuing a task or resource grant per expert.
The target kernel remains on the caller thread: `Kernel` is Send, not Sync, and
its mutable compilation/cache state is never shared with the CPU task.

The operation declares a minimum/preferred Host workspace range. The minimum
retains serial execution. The preference adds one output-sized CPU staging lane
and one activation-row scratch lane. If that preference is not admitted, either
side has no selected work, or only one Rayon worker is available, execution uses
the serial path. No runtime setting or provider implementation change is needed.
This is optional concurrency headroom, not another mandatory memory limit.

The CPU task borrows validated read-only Host origins and immutable geometry;
it carries no provider callbacks, source-retain calls or resource envelope across
threads. Both sides have disjoint output and row scratch. Rayon joins the CPU
task before returning an error or propagating an unwind from the target. Only a
successful join permits merging CPU slots and publishing the external output.
The same borrowed backing and operation workspace remain live through the join.
This preserves failed-output publication and healthy retries without a host
completion claim about unrelated asynchronous backend work.

This implementation does not batch multiple target experts into one EP call or
connect the standalone CUDA double-buffer strategy. A callback overlap is not a
measured device-utilization or throughput improvement; those need actual target
traces and matched measurement on each hardware tier.
