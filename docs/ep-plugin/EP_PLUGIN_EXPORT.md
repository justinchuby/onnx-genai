# EP Plugin Export Architecture

> **Status (2026-08-10, Roy re-verified — branch `squad/ep-plugin-export`):**
> Both adapter crates **compile cleanly** (`cargo check -p onnx-runtime-ep-plugin`
> and `cargo check -p onnx-runtime-ep-cpu-plugin` pass with warnings only).
> Upstream ORT 1.27.0 now loads, registers, and executes our Rust CPU EP as a
> real plugin library via `RegisterExecutionProviderLibrary` → `GetEpDevices` →
> `SessionOptionsAppendExecutionProvider_V2` → `CreateSession` → `Run`.
> Numerical outputs are correct. See §Validation for exact test results.
>
> **Security status:** Holden's re-audit (2026-08-10T21:30Z) found 3 open
> findings (C1 partially resolved, two new). The EP is **not yet ship-cleared**
> for production. See §Security.
>
> **Author:** Roy (Lead) — 2026-08-10; Implementation: Nabil, Deckard, Leon,
> Pris — 2026-08-10
> **Standing directive:** Extension contract §524 — every extension seam exposes
> a stable dynamic C ABI **and** a first-class Rust trait, shipped in parallel.

## Native pre-factory configuration

Native hosts pass `nxrt.pre_factory.*` options to the optional
`nxrt_ep_configure_v1(keys, values, count) -> uint32_t` export before
`CreateEpFactories`. Keys and values are borrowed arrays of NUL-terminated
UTF-8 strings. The host strips the prefix and does not forward these options
as session configuration. Return zero to accept or nonzero to refuse loading.
Plugins without pre-factory options do not need the export.

The CUDA plugin accepts `nxrt.pre_factory.cuda.wheel_search_paths`, an ordered
platform path list of absolute wheel roots (for example, Python site-packages
directories). This must be configured before the first probe; it does not
invalidate already loaded CUDA libraries or modify the process environment.

Rust hosts can opt into device execution with
`PluginExecutionProvider::new_trusted_device`. The caller must verify the
plugin's documented stream, completion, and resource-lifetime guarantees.
This entry point disables CPU fallback and can explicitly allow plugins to
report hardware when the host supplies no device candidates. The ordinary
constructor still uses the Host profile.

For Native Engine workflows, set `EngineConfig::native_device` to
`NativeDecodeDevice::TrustedDevicePlugin` with a configuration created by
`unsafe { TrustedDevicePlugin::new(...) }`. This selects the same strict
Session path for complete, static, stateless components with synchronous Host
input and output staging. Decoder state, portable state files and private Host
arenas are outside this profile. `NativeDecodeDevice::Plugin` remains the
Host profile even when `require_full_graph` is set.

## TRUE NOW (verified 2026-08-10)

These facts were verified personally by running the commands below on the branch.

| Claim | Evidence |
|-------|---------|
| Both crates compile | `cargo check -p onnx-runtime-ep-cpu-plugin` exits 0 |
| 82 unit tests pass in `onnx-runtime-ep-plugin` | `cargo test -p onnx-runtime-ep-plugin --lib` |
| 10 ORT integration tests pass | individual `cargo test --test plugin_ort_e2e -- <name>` |
| ORT loads and runs our EP end-to-end | `ort_loads_our_ep_and_runs_model` passes |
| `GetEpDevices` finds `cpu_ep` | `ort_register_ep_library` passes |
| Unsupported ops decline, not crash | `ort_unsupported_op_declines_not_crashes` passes |

## CURRENT STATUS (as of 2026-08-11, commit `c1d2556b5`)

| Item | Status |
|------|--------|
| `conformance_two_sessions` | ✅ **Passing** — was `#[ignore]`d due to test-assertion bug (fixed by Pris); `EpDevice_EpName` returns factory name `"cpu_ep"`, not registration key |
| `stress_register_run_unregister_cycles` (25 cycles) | ✅ **Passing** — UAF fix verified; `DeviceType:-112` regression gone |
| CUDA EP | ⛔ Blocked — no CUDA toolkit/GPU; design work (allocator/stream callbacks) also remains |
| nxrt-native Rust trait ABI for EP | 🟡 Partially wired; not independently tested as a Rust trait surface |
| `OrtCompiledModelCompatibilityInfo` | Returns `None`; deferred |
| Holden security sign-off | ✅ **🟡 YELLOW — May ship** (2026-08-10T22:42Z) — all ship-blockers resolved; 2 LOW advisories recorded for post-merge |

---

## Problem

Our in-repo execution providers (`onnx-runtime-ep-cpu`, `onnx-runtime-ep-cuda`)
implement the `ExecutionProvider` Rust trait
(`crates/onnx-runtime-ep-api/src/provider.rs`). They are consumable natively
inside nxrt, but **upstream ONNX Runtime cannot load them at all**: no crate
exports `CreateEpFactories` / `ReleaseEpFactory`, no `Cargo.toml` sets
`crate-type = ["cdylib"]`, and no code projects the Rust trait through the ORT
plugin-EP C ABI.

The **inbound** direction (nxrt loads foreign ORT plugin EPs) is fully
implemented:

- `abi/runtime.rs` resolves `CreateEpFactories` from a foreign dylib, creates
  an `OrtEpFactory` → `OrtEp`, calls `GetCapability` / `Compile`, and wraps
  the `OrtNodeComputeInfo` callbacks as native `Kernel`s.
- `abi/host.rs` projects our IR through the ORT C graph API (`HostGraph`,
  `HostNode`, `HostSupportInfo`) so the foreign plugin sees a standard
  `OrtGraph`.
- `abi/mod.rs` provides convex partition fusion (`UnionFind`, `SubgraphClaim`,
  `OrtGraphView::query_capabilities`).

The **outbound** direction (upstream ORT loads our EPs as plugins) is the gap.

## 1. Adapter Shape

### New crates

| Crate | `crate-type` | Purpose |
|-------|-------------|---------|
| `onnx-runtime-ep-plugin` | `["lib"]` | Shared adapter: owns 100% of the `unsafe` FFI that projects any `ExecutionProvider` out through the ORT plugin-EP C ABI. Pure Rust library; no `cdylib`. |
| `onnx-runtime-ep-cpu-plugin` | `["cdylib", "lib"]` | Thin shim: instantiates `CpuExecutionProvider`, calls the adapter, and exports `CreateEpFactories` / `ReleaseEpFactory`. |
| `onnx-runtime-ep-cuda-plugin` | `["cdylib", "lib"]` | Same pattern for `CudaExecutionProvider`. |

### Dependency graph

```
onnx-runtime-ep-cpu-plugin (cdylib)
  └── onnx-runtime-ep-plugin (adapter, lib)
        └── onnx-runtime-ep-api (trait + abi types)
        └── onnx-genai-ort-sys (vendored ORT C types)
  └── onnx-runtime-ep-cpu (the real EP)

onnx-runtime-ep-cuda-plugin (cdylib)
  └── onnx-runtime-ep-plugin (adapter, lib)
  └── onnx-runtime-ep-cuda (the real EP)
```

### Why one shared adapter crate

The ORT plugin-EP C ABI has ~15 callback slots and requires careful lifetime
management of factory/EP/compute-info objects. Writing this once in
`onnx-runtime-ep-plugin` means:

1. Each EP's shim crate is **mechanical**: instantiate the EP, call
   `ep_plugin::export(ep)`, done.
2. All `unsafe` FFI lives in one reviewed crate.
3. Bug fixes to ABI projection land once, not per-EP.

### The shim pattern

Each `cdylib` shim crate contains exactly one file:

```rust
// crates/onnx-runtime-ep-cpu-plugin/src/lib.rs
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ep_plugin::export_ep_factories;

// Generates #[unsafe(no_mangle)] CreateEpFactories and ReleaseEpFactory.
export_ep_factories!(|| CpuExecutionProvider::with_resources_and_backend(Default::default(), onnx_runtime_ep_cpu::CpuBackend::detect()));
```

The `export_ep_factories!` macro (defined in `onnx-runtime-ep-plugin`) expands
to the two required C entry points and all interior callback wiring.

## 2. ABI Surface — Outbound Entry Points

The exported `cdylib` must provide these symbols and fill these callback slots.
Types reference `onnx_genai_ort_sys` (the same vendored bindings the inbound
path already uses).

### Top-level exported symbols

| Symbol | Signature | Required |
|--------|-----------|----------|
| `CreateEpFactories` | `(registration_name: *const c_char, api_base: *const OrtApiBase, logger: *const OrtLogger, out_factories: *mut *mut OrtEpFactory, max: usize, out_count: *mut usize) -> *mut OrtStatus` | **v1** |
| `ReleaseEpFactory` | `(factory: *mut OrtEpFactory) -> *mut OrtStatus` | **v1** |

### `OrtEpFactory` callback slots

| Slot | Required | Notes |
|------|----------|-------|
| `ort_version_supported` | **v1** | Set to `ORT_API_VERSION` from vendored `ort-sys`. |
| `GetName` | **v1** | Returns the EP's `name()`. |
| `GetSupportedDevices` | **v1** | Enumerates devices; CPU EP returns one CPU device. |
| `CreateEp` | **v1** | Allocates a boxed `ExecutionProvider`, calls `initialize`, returns an opaque `OrtEp*`. |
| `ReleaseEp` | **v1** | Drops the boxed EP. |

### `OrtEp` callback slots

| Slot | v1? | Adapter strategy |
|------|-----|------------------|
| `GetCapability` | **v1** | Call `OrtGraphView::query_capabilities(ep)` on the **inbound** `OrtGraph*` ORT passes us. This is the **mirror** of the inbound path — we receive an `OrtGraph*` from ORT (not from our IR) and must walk it through the ORT C graph API to ask our EP `supports_op` per node. The adapter reads node attributes, input shapes/dtypes from ORT's graph API callbacks and calls `ep.supports_op()`. |
| `Compile` | **v1** | For each claimed subgraph, run `ep.custom_passes()` with boundary/capability admission, then call `ep.get_kernel()` for each resulting node. Return `OrtNodeComputeInfo` with `CreateState`/`Compute`/`ReleaseState` callbacks that dispatch to the Rust `Kernel::execute`. |
| `ReleaseNodeComputeInfos` | **v1** | Drop the adapter-owned kernel state. |

### `OrtNodeComputeInfo` callbacks

| Callback | v1? | Notes |
|----------|-----|-------|
| `CreateState` | **v1** | Allocate per-thread kernel state (or no-op if the kernel is stateless). |
| `Compute` | **v1** | Unpack `OrtKernelContext` inputs → `TensorView`, call `Kernel::execute`, pack outputs. |
| `ReleaseState` | **v1** | Drop kernel state. |

### Deferred (not v1)

| Capability | Reason |
|------------|--------|
| `OrtEp` memory allocator callbacks (`AllocateFunc`, `FreeFunc`) | CPU EP uses host malloc; CUDA needs stream-ordered alloc which is a separate design. |
| Data transfer / `MemCpy` callbacks | Only needed for device EPs where ORT orchestrates H2D/D2H. |
| `OrtEp.SaveContext` / `LoadContext` | EPContext export through ORT's session-option path; requires the §55 plumbing on the ORT side. |
| Custom op registration | Orthogonal to EP export. |

## 3. Symmetry with the Inbound Path

### What is reused

| Component | Location | Reuse |
|-----------|----------|-------|
| `UnionFind` + convex partition fusion | `abi/mod.rs` | **Shared.** `OrtGraphView::query_capabilities` already takes any `&dyn ExecutionProvider`. The outbound `GetCapability` implementation calls this same function after wrapping ORT's inbound `OrtGraph*` in our `GraphView`. |
| `SubgraphClaim` | `abi/mod.rs` | **Shared.** Output of capability discovery, input to `Compile`. Same struct both directions. |
| ORT C type definitions | `onnx_genai_ort_sys` | **Shared.** Both directions use the same vendored bindings. |

### What is new (mirror-image)

| Outbound need | Inbound counterpart | What to write |
|---------------|---------------------|---------------|
| Read ORT's `OrtGraph*` to extract nodes/shapes/dtypes for `supports_op` | `HostGraph` projects **our** IR as an `OrtGraph*` for foreign plugins | **`OutboundGraphReader`**: calls ORT's `OrtGraph` API callbacks to read node/value info from ORT's graph into the shapes/dtypes/layouts that `supports_op` expects. This is the inverse of `HostGraph`. |
| Pack Rust `Kernel::execute` results into `OrtKernelContext` outputs | `PluginCompiledKernel` unpacks `OrtKernelContext` inputs into `TensorView` | **`OutboundKernelContext`**: reads `OrtKernelContext` inputs into `TensorView`, writes `Kernel::execute` outputs back through `OrtKernelContext`. Mirror of the inbound `HostKernelContext`. |
| Fill `OrtEpFactory` / `OrtEp` / `OrtNodeComputeInfo` callback tables | `PluginRuntime` reads these tables from a foreign dylib | **`ExportedFactory`** / **`ExportedEp`**: heap-allocated structs whose raw pointers are returned as opaque `OrtEpFactory*` / `OrtEp*`. Dropped by `ReleaseEpFactory` / `ReleaseEp`. |

### Where it lives

All new outbound code lives in `crates/onnx-runtime-ep-plugin/src/`:

```
crates/onnx-runtime-ep-plugin/
  src/
    lib.rs          -- export_ep_factories! macro, public API
    factory.rs      -- ExportedFactory, CreateEpFactories / ReleaseEpFactory
    ep.rs           -- ExportedEp, GetCapability / Compile dispatch
    graph_reader.rs -- OutboundGraphReader (reads ORT's OrtGraph*)
    kernel_ctx.rs   -- OutboundKernelContext (TensorView ↔ OrtKernelContext)
    compute.rs      -- OrtNodeComputeInfo callback impls
```

### Opt-in Native device I/O

Native plugin calls remain Host-only by default. `PluginLibrary::with_device_execution()`
opts into the experimental device profile. It discovers the system Metal GPU on
Apple Silicon, calls the selected factory's `GetSupportedDevices`, and requires
that the EP's default memory identity match a registered allocator, including
alignment. The plugin must support synchronous Host-to-device and device-to-Host
copies without a stream. `CreateState` receives the compiled fused-node name via
`NodeComputeContext_NodeName`. Transfer implementations should use
`GetTensorMutableData` for destinations.

The profile requires one fully claimed node with concrete contiguous numeric
I/O, one separate output, and an explicit stateless compute declaration. The
runtime owns each opaque allocation token and never treats it as Host bytes.
Upload, Compute, readback, and normal teardown happen on the calling thread.
Only successful synchronous readback of the sole output into private Host
staging permits publication. If completion is unproven, the caller's output is
unchanged and the transaction's owners are quarantined until process exit;
restart the process before retrying. This path does not support persistent
device bindings, aliases, interval writes, or CPU fallback.
The caller must opt in only for a plugin that keeps all work using these
allocations and its Compute state within the sole output's readback dependency.
This readback is not a device-wide fence. Governed execution resources and
borrowed Host scratch are not supported in this profile.

The opt-in `mlx_native_onnx_scatter_admission_roundtrip` test is separate from
the public profile. It requires matching full-width BNSH `ScatterElements`
positions for K and V, compiles each Scatter followed by its proven row-interval
Slice, and submits the exact packed rows through a feature-only Metal writer.
It does not eliminate full Scatter materialization, establish a production
K/V owner transaction, or advertise resident cache writes to ordinary plugins.

The separate test-only paired append fixture recognizes a shared position
`Unsqueeze`, an `Expand` driven by each update's `Shape`, and terminal
full-width BNSH replacement Scatters. It executes only the two compiled
update producers, sends their exact intervals to two distinct dedicated
owners in one Metal command, and publishes both only after matching the
command receipt. A second append uses the same owners; an uncertain commit
quarantines both. This does not register a production capability or expand
the public Device profile.

`PluginResidentKv::compile` is a separate opt-in entry point. It negotiates
`nxrt_get_resident_kv_api(2)` from `nxrt_resident_kv.h`; ordinary plugin
dispatch never invokes it. The profile fixes a batch-one FP16 BNSH pair,
proves shared contiguous ScatterElements positions, and binds the exact two
compiled update ports and allowed reader ports from the same pinned provider
image and matching registered device memory descriptors. The index `Expand`
must take the full `Shape` of a tensor whose proven static extent matches each
exact update, even when that shape source is shared. It executes the
original update producers without running Scatter or Slice. Each input
is staged from its own compiled dtype and extent: a canonical FP32-to-FP16
Cast is allowed, but both complete input byte lengths must be validated
before either producer runs, and only exact FP16 outputs reach the owner.
The provider commits both exact interval sets together before Native
advances the cursor.

Only a certified single-output ONNX Attention v25 reader can lease the full
committed prefix at the physical per-head stride. FP32 Q and accumulation
use explicit K/V Casts; visibility becomes Bool inside the reader. Past/present
and diagnostic outputs are excluded. An unsubmitted append preserves the
cursor and contents; an uncertain append or reader disables both owners.
Reader quarantine clears invocation bindings but pins both leases. Missing
capability or a declined binding leaves ordinary plugin dispatch available.
This opt-in API does not wire a decoder automatically or eliminate the
full-prefix FP32 Cast materialization.

Pass the **whole run's** maximum logical row count to `compile`. The
static route admits at most 16 readers and requires one exact reader for
every reachable committed length, in increasing order. A long run, an
uncovered length, or a plugin that cannot prove a complete body returns
`Ok(None)` before the resident pair is opened. Select ordinary execution
for the entire run in that case; do not switch caches mid-run. Invalid
metadata and runtime failures are errors, not fallback signals.
`step` checks the next reader's visibility and query extents before
appending, and returns the reader result only after the paired commit.
It accepts either prefix-sized numeric visibility or canonical ONNX Bool
bytes from a full-capacity row. For the latter, it borrows only the reader's
prefix after proving all remaining slots are masked out. This does not by
itself prove where the decoder obtains the Bool row.

Build `native_checkpoint_probe` with `native-backend,resident-kv-diagnostics`
and run it with `--plan-only` to report the exact extent proof for K/V
writer edges of the original compiled Attention bodies without a forward.
With `--resident-one-row POSITION_INPUT` it also specializes a copy at one
row of the named position input and rechecks the extracted writer pair.
For axes exposed as a partition input, it follows the exact compiled input
slot to an immutable outer initializer and checks its INT64 `[1,3]` payload
before retaining that initializer in the diagnostic copy.
The one-row plan also lists original and fused state uses, lexical captures,
resolved decoder bindings, and the query/Bool visibility cut dependencies.
For closed candidates it validates a dependency-ordered region extraction
with explicit live boundaries. The schedule rejects a cut that would create
a cycle and leaves unrelated operations after a resident barrier unless
that barrier depends on them. Add `--resident-compile-ordinary` to attempt
each ordinary stage on the original partition's installed Host provider. The
plan lists the stage's runtime ValueIds, successful compiles and exact
refusals; the probe exits unsuccessfully unless all ordinary stages compile.
An attempt requires complete, nonoverlapping coverage and refuses any
dependency between claims, including lexical captures. Each claim receives
its own Compile call on the same pinned provider, without CPU fallback;
all resulting kernels are discarded. An immutable outer initializer exposed
by the original fused ABI is retained behind its exact input ValueId rather
than turned into a caller input. An incomplete or dependent claim refusal
lists claim coverage and cross-claim ValueIds.

Use `--resident-forward-first` instead of `--resident-compile-ordinary` to
attempt the first ordinary stage on the first supplied token at position zero.
This mode requires `--plan-only --resident-one-row POSITION_INPUT`. It
computes the required outer predecessors and feeds the same tensors, bound by
ValueId, to the specialized stage and to the original symbolic stage extracted
from the partition. The report compares the FP32 query within tolerance and
the Bool visibility exactly. This is a comparison between extracted stages,
not a trace from the full fused partition. Internal cut values are not exposed
as Session ports; neither mode runs a resident stage or establishes resident
decoder admission.

The continuation adapter is internal to the diagnostic. It keeps Host tensors
by their original ValueIds until their last consumer, rather than forwarding
only the previous stage's outputs. A resident executor can request extra
ordinary outputs for its append operands and return only the private values
needed by later stages. Resident-only histories and completion are owned by
that executor, not by the continuation table. The adapter can execute
independent claims on the same installed Host provider, including a split
final stage. The first-stage probe does not invoke this resident callback.

Use `--plan-only --resident-one-row POSITION_INPUT --resident-eager-control`
to compare the original unspecialized whole Host partition against the same
operators executed in the staged order, with ordinary Host tensors at every
barrier. Both arms use the same captured one-token boundary values. When a
second prompt token is supplied, both position-1 arms consume the original
position-0 state through the decoder's declared present-to-past wiring and
outer prefix. The report compares every partition output, including logical
state, without publishing any state or exercising the resident Device path.

The separate `--resident-device-control PROBE_DYLIB` diagnostic retains the
same funded pairs for the optional second prompt token. It compares newly
joined rows and the preserved first row directly against the exact Host
feedback, and checks the unwritten suffix as logical zero seeds, never as
Device bytes. A row mismatch withholds the step and reports the last
published cursor. The refusal separates whole-Host row parity from a second
check using the original Cast on the candidate's exact writer taps; an
independent eager trace localizes prior Attention or tap differences. Neither
the diagnostic nor its refusal changes dispatch or retries on the Host path.

The provider must declare the physical funding source for its pair before
opening it. Native reserves two dense FP16 buffer lengths in the model's
registered KV-cache authority. An unavailable authority or insufficient
capacity declines before allocation. The resident route does not create
an ordinary mirror; any simultaneously live ordinary backing must already
be funded in its own authority and counts against the same process policy.
Normal close destroys the backing before releasing its grant; uncertainty
retains the native handle, code, and grant even after the decoder drops.
Providers exposing only the unfunded v1 evidence ABI are not eligible.

The separate owned-reader Metal regression uses an experimental test-only
callback instead of Device K/V tokens. The provider seals an exact eager
reader before the first write, obtains both prefix views and their end from
the same committed pair, and stages the query and canonical Uint8 mask.
The direct proof binds the exact strided FP16 K/V views to one Metal
primitive, with register-local widening instead of whole-prefix Casts.
An independent scaled GQA reference checks finite results at successive
committed rows, including sparse and all-masked Bool visibility.
The separate eager Slice/Cast/Attention control exercises exceptional values.
The direct fixture declines nonfinite completed FP16 producer rows before
either append, and rejects queries that cannot guarantee finite dot/scale
arithmetic before submitting the read. It does not scan committed history.
The separate Qwen4-geometry fixture uses synthetic FP32 Q/output, 16 query
heads, 2 KV heads, width 256, scale 0.0625, and two funded 4096-row FP16
buffers. It compares four short committed prefixes against an eager Metal
body with full-capacity ScatterElements, K/V Casts, and Bool-masked
Attention. An omitted softmax precision resolves to FP32; an explicit
FP16 precision is not sealed. This does not exercise Qwen4 or a 4096-step run.

`mlx_direct_prefix_replays_real_stage_zero` uses a local
`NXRT_RESIDENT_STAGE_CAPTURE` from the separate Native Host probe. It reloads
the audited original append, replays the exact producer inputs for token
position zero, and compares the joined direct reader output to the original
Host Scatter/Cast/Attention output. It preserves the imported opset 29
through compilation; use the schema-attested completion-probe image and
enable Device tensors and the eager-only MLX switches. It does not continue
to later decoder stages or change the ordinary execution route.

A separate test-only two-pair publication barrier passes the first joined
result privately as the second reader's query. It publishes neither result
nor the logical cursor until both reads join. An input refusal before any
write permits retry; a second-stage refusal after the first pair advances
disables the executor without replay. A lost second join retains only that
pair and its Step scope; the known-complete first stage is released normally.
Native lends a resource-only context for the funded Step arena and retains
the actual arena owner alongside the pair on an unknown receipt. The
prototype neither changes SDK v2 nor admits this route into a decoder.

## 4. Dual-ABI Coexistence

An EP simultaneously serves three consumers:

| Consumer | Mechanism | Crate involved |
|----------|-----------|---------------|
| **nxrt native (in-process)** | Direct Rust trait call via `EpRegistry::register(Box::new(CpuExecutionProvider::with_resources_and_backend(Default::default(), onnx_runtime_ep_cpu::CpuBackend::detect())))` | `onnx-runtime-ep-cpu` (lib) |
| **Upstream ORT (plugin dylib)** | `dlopen("libnxrt_ep_cpu.so")` → `CreateEpFactories` | `onnx-runtime-ep-cpu-plugin` (cdylib) |
| **Future nxrt dynamic ABI** | `dlopen` + nxrt-native C ABI entry points (not yet designed) | Same cdylib, additional symbols |

### Feature-flag / crate-type strategy

- The EP crate (`onnx-runtime-ep-cpu`) stays `crate-type = ["lib"]`. A normal
  `cargo build` or `cargo test` never produces a dylib and never requires ORT
  headers or an ORT C library.
- The plugin shim crate (`onnx-runtime-ep-cpu-plugin`) adds
  `crate-type = ["cdylib", "lib"]`. Building it produces `libnxrt_ep_cpu.so` /
  `nxrt_ep_cpu.dll` / `libnxrt_ep_cpu.dylib`. The `lib` target lets the shim's
  own unit tests run without `cdylib` link constraints.
- The shim crate is **not** a workspace default member. `cargo build` at the
  workspace root does not build it. An explicit
  `cargo build -p onnx-runtime-ep-cpu-plugin` produces the dylib.
- The adapter crate (`onnx-runtime-ep-plugin`) depends on `onnx-genai-ort-sys`
  for the C type definitions, but does **not** require a linked ORT library at
  build time — it only uses the type definitions and `ORT_API_VERSION` constant,
  which are generated from vendored headers by `ort-sys`'s `build.rs`.

### Evolution toward the nxrt dynamic ABI

The future nxrt ABI will export richer entry points (e.g., structured kernel
metadata, weight negotiation, capture-region policy). The same `cdylib` shim
crate can export both sets of symbols:

```rust
// ORT plugin ABI (backward compat)
export_ep_factories!(|| CpuExecutionProvider::with_resources_and_backend(Default::default(), onnx_runtime_ep_cpu::CpuBackend::detect()));

// nxrt native ABI (future)
// export_nxrt_ep!(|| CpuExecutionProvider::with_resources_and_backend(Default::default(), onnx_runtime_ep_cpu::CpuBackend::detect()));
```

The ORT ABI evolves toward the nxrt one by adding optional callback slots
to `OrtEpFactory` / `OrtEp` that the adapter populates when the host ORT
version supports them.

## 5. Versioning & Fail-Closed

### ABI version negotiation

1. `CreateEpFactories` receives `*const OrtApiBase`. The adapter calls
   `OrtApiBase::GetApi(ORT_API_VERSION)` to obtain the host's `OrtApi`.
2. If the host's API version is **older** than `ort_version_supported`, the
   adapter returns an `OrtStatus` with code `ORT_FAIL` and message:
   ```
   nxrt EP plugin requires ORT API version {ort_version_supported},
   but the host provides version {host_version}; upgrade the host
   ONNX Runtime or use a plugin built for this ORT version
   ```
3. If `GetApi` returns null, same fail-closed error.
4. `OrtEpFactory::ort_version_supported` is set to the `ORT_API_VERSION`
   constant from our vendored `ort-sys` headers.

### Unsupported-path reporting

- **`GetCapability` claims zero nodes:** The adapter returns an empty
  `OrtEpGraphSupportInfo`. ORT will fall back to its own CPU EP. No silent
  misbehavior.
- **`Compile` receives a subgraph our EP cannot kernel:** The adapter returns
  an `OrtStatus` with code `ORT_NOT_IMPLEMENTED` and a message naming the
  unsupported op/dtype/shape. ORT surfaces this to the user.
- **Kernel `Compute` fails:** Returns `OrtStatus` with code `ORT_FAIL` and
  the `EpError` message. ORT aborts the `Run()`.
- **Memory allocation unsupported (v1 CPU):** The `OrtEp` does not fill
  allocator callbacks. ORT uses its own allocator. If ORT requires device
  alloc callbacks and they are null, ORT will report the missing callback.

### What the adapter must NOT do

- Silently return success when a kernel is missing (fail closed).
- Silently drop nodes from a compile request.
- Return a compute-info with null `Compute` callback.

## 6. What Executes Now (as of 2026-08-10, re-verified by Roy)

### Current compilation state

**Both crates compile cleanly.**

```
cargo check -p onnx-runtime-ep-plugin   # → Finished (1 unused-fn warning)
cargo check -p onnx-runtime-ep-cpu-plugin  # → Finished (no new errors)
```

Previously (before this branch), `ep.rs:34` was missing 9 optional `OrtEp`
fields added in ORT 1.25–1.27 (`CreateProfiler`, `IsGraphCaptureEnabled`,
`IsGraphCaptured`, `ReplayGraph`, `GetGraphCaptureNodeAssignmentPolicy`,
`GetAvailableResource`, `OnSessionInitializationEnd`, `GetDefaultMemoryDevice`,
`ReleaseCapturedGraph`). All are now set to `None`. The compile failure is
resolved.

### What executes end-to-end against real ORT 1.27.0

| Component | File | State |
|-----------|------|-------|
| `export_ep_factories!` macro | `lib.rs` | **Exercised** — `panicking_constructor_caught_and_zero_factories_returned` |
| `ExportedFactory` + `CreateEpFactories` / `ReleaseEpFactory` | `factory.rs` | **Exercised** — `ort_register_ep_library` |
| `ExportedEp` + `GetCapability` / `Compile` / `ReleaseNodeComputeInfos` | `ep.rs` | **Exercised** — `ort_loads_our_ep_and_runs_model` |
| `OrtNodeComputeInfo` (`CreateState`, `Compute`, `ReleaseState`) | `compute.rs` | **Exercised** — all conformance tests |
| `OutboundGraphReader` (ORT `OrtGraph*` → nxrt node/shape/dtype) | `graph_reader.rs` | **Exercised** — shape-inference tests |
| `OutboundKernelContext` (`OrtKernelContext` ↔ `TensorView`/`TensorMut`) | `kernel_ctx.rs` | **Exercised** — kernel read/write roundtrip tests |
| CPU EP shim (`export_ep_factories!(|| CpuExecutionProvider::with_resources_and_backend(Default::default(), onnx_runtime_ep_cpu::CpuBackend::detect()))`) | `onnx-runtime-ep-cpu-plugin/src/lib.rs` | **Exercised** — full e2e suite |

### Known gaps and open issues

| Gap | Impact | Owner | Status |
|-----|--------|-------|--------|
| `conformance_two_sessions` — previously `#[ignore]`d | ✅ **Fixed** — was test-assertion bug (Pris); UAF root-cause fixed by Deckard (`c92838d`); `stress_register_run_unregister_cycles` (25 cycles) passes | Closed |
| Ops requiring non-trivial shape inference (Reshape, Gather, Concat) | `SameAsInput(0)` fallback may produce wrong shape | Nabil/Deckard | Incremental |
| Multi-output ops (Split, TopK) | Only first output shaped correctly | Nabil/Deckard | Deferred |
| Device (GPU) tensors | Requires allocator callback design | CUDA wave | Blocked — no GPU on this host |
| Holden security re-audit | ✅ **🟡 YELLOW — May ship** (2026-08-10T22:42Z) | All resolved; 2 LOW post-merge advisories | Closed |

## 7. Milestone Plan

### M0: Adapter crate skeleton — ✅ DONE

Created `crates/onnx-runtime-ep-plugin/` with the `export_ep_factories!` macro,
`ExportedFactory` / `ExportedEp` / callback scaffolding, and all ABI fields.
Unit test: macro expands, `CreateEpFactories` returns a valid factory pointer
with correct `ort_version_supported`. 82 unit tests pass.

### M1: CPU EP end-to-end through ORT — ✅ DONE

`crates/onnx-runtime-ep-cpu-plugin/` (cdylib shim) builds and runs:
- `OutboundGraphReader`: reads ORT's `OrtGraph*` into shapes/dtypes.
- `OutboundKernelContext`: `OrtKernelContext` ↔ `TensorView` / `TensorMut`.
- `GetCapability` → `query_capabilities` → shape inference pipeline (22 rules).
- `Compile` → admitted EP-scoped rewrites → per-node `get_kernel` → `OrtNodeComputeInfo`.

Compile rewrites use shared immutable IR payload owners. Each pass runs on an
owned graph snapshot, followed by capture-aware dead-node cleanup. Structurally
valid proposals compose across passes, including intermediate operators consumed
by later fusions; only the latest fully executable checkpoint is published. The adapter
adopts the result only when the original ORT input/output order, declared types,
shapes remain intact, changed initializer storage can be bound explicitly,
and the plugin claims every resulting node with a supported shape strategy. Device EPs retain the existing
ban on host-value-reading shape rules. Unsupported candidates leave the original
claimed computation in place; placement never falls back to another provider.
Before per-node partitioning, host-accessible plugins can prove a reducing rewrite
of the complete graph and claim all source nodes together. The final graph must
pass the same boundary, dtype, kernel and shape admission checks; source schema
exclusions remain enforced. This lets `QuantizedGroupedMatMul` and routed MoE
passes compose even when source routing operators cannot execute independently.
Device plugins retain their placement gates.

The CPU plugin exposes `pkg.nxrt._private.QuantizedRoutedMoE` for affine, packed
and mixed expert banks. Slot constraints distinguish float activations/scales,
byte banks/zero points and integer routes. ORT retains expert bank storage;
execution uses the kernel's single planned operation workspace.

`plugin.compile_rewrite` trace events record each pass admission and its reason.
Live transformed numeric initializers are validated and uploaded once into one
provider-owned, aligned arena per compiled partition. Kernels borrow immutable
views during Compute; the originating EP releases the arena when compiled info
is dropped. Unused generated weights need no retained allocation. A rewrite may
not replace an original ORT boundary input with initializer storage, preserving
overridable-input semantics. Non-inline or unsupported payloads are declined
with a trace reason. These decisions run at Compile, without adding inference-time
admission/refund calls.

The graph reader copies at most 512 bytes per immutable Float32/Int64 initializer
with at most 64 dimensions, plus scalar Uint8 bit-manipulation literals (one
byte each). Byte arrays remain excluded. This is an optimization metadata budget, not an
execution tensor limit. ORT constant provenance is checked before obtaining the
initializer value, and host accessibility is checked before reading payload
bytes. Large expert banks, other dtypes and overridable defaults remain under
ORT ownership. Compile gives copied metadata internal initializer identities,
rewiring positional uses while retaining original input/output IDs, ordering and
lexical capture names. Unadmitted proposals never publish these bindings.
Unavailable metadata API facts are inspectable in `plugin.initializer_metadata`
trace events. General source-weight import beyond this bounded metadata remains
separate work.

Recursive graph import retains each body's bounded immutable initializer facts
as inline IR storage for graph-backed structural matching. The same promotion
routine is used at Compile: it creates internal identities while retaining
formal input/output IDs, order and lexical names. Both graph-attribute bodies
and registered subgraphs receive the owned graph. Immutable payload owners are
shared; no ORT pointer survives the callback, byte arrays stay excluded, and the
callback root graph keeps its original bindings.

Body-local initializer identity is retained independently of payload availability.
`WeightRef::Unresolved` records a proven local initializer's dtype and shape when
its source has not supplied storage. It remains a local constant, including when
it shadows an ancestor's tensor name. Bounded immutable metadata binds directly
to an existing local initializer identity; boundary values still receive private
aliases. Literal matching reports missing storage, encoding rejects the unbound
initializer, and native execution requires explicit storage binding. Diagnostic
text round trips preserve the unresolved state rather than fabricating bytes.

When ORT exposes current external-file metadata, the reader retains a
`WeightRef::External` reference. It copies native filesystem paths and validates
static dtype/shape bytes, nonnegative offsets and checked ranges. A relative
weight location requires the absolute source model path reported by ORT. Each
external-info object is released; this path never obtains initializer values or
tensor payloads. A native compiler can resolve file references through the
existing read-only WeightStore mapping seam. ORT graph/value pointers never
become retained weight storage.

The shared mock's real-ORT If test verifies whole-graph transport and dispatch.
The production CPU plugin still needs a general control-flow graph compiler;
retaining these facts supplies matching input rather than implementing that
compiler. Large inline body-local initializer binding and parent-scope constant facts
must be handled explicitly in that work.

Opset-13+ Unsqueeze with runtime axes uses the native shape registry, including
axis validation. Immutable axes may use the metadata-only rule; overridable
initializer axes remain runtime operands. Planning specializes a temporary node
without injecting non-schema attributes into the IR used by fusion matching.
Device plugins retain the existing
host-value-reading shape-rule rejection.
- Integration: ORT loads `libonnx_runtime_ep_cpu_plugin.so`, registers it,
  finds `cpu_ep` via `GetEpDevices`, runs Add/MatMul/broadcast/int32 models,
  outputs verified correct.

### M2: Remaining EPs

| EP | Status | Blocker |
|----|--------|---------|
| `onnx-runtime-ep-cpu-plugin` | **READY (security-pending)** | Holden re-audit: 3 open findings |
| `onnx-runtime-ep-cuda` | **BLOCKED** | No CUDA toolkit/GPU on this host |

### CUDA EP design (no hardware needed)

Work that can proceed without a GPU:
- Allocator callback design (`OrtEpFactory::CreateAllocator`/`ReleaseAllocator`)
- Stream sharing design (`IsStreamAware` + `CreateSyncStreamForDevice`)
- Data transfer registration (`CreateDataTransfer`)
- CUDA graph capture hooks (`IsGraphCaptureEnabled` + `ReplayGraph`)

Work requiring CUDA hardware:
- Runtime validation of the above
- `prefetch_lazy_weight` implementation and testing

## 8. ABI Compatibility Boundary

**ORT version:** 1.27.0 (`ORT_API_VERSION = 27`)

| Item | Value |
|------|-------|
| Required exported symbols | `CreateEpFactories`, `ReleaseEpFactory` |
| Optional exported symbols | none required beyond the two above |
| `OrtEp::ort_version_supported` | Set to 27 |
| `OrtEpFactory::ort_version_supported` | Set to 27 |
| `OrtEp` fields implemented | `GetName`, `GetCapability`, `Compile`, `ReleaseNodeComputeInfos` |
| `OrtEp` fields set to `None` | `GetPreferredDataLayout`, `ShouldConvertDataLayoutForOp`, `SetDynamicOptions`, `OnRunStart`, `OnRunEnd`, `CreateAllocator`, `CreateSyncStreamForDevice`, `GetCompiledModelCompatibilityInfo`, `GetKernelRegistry`, `IsConcurrentRunSupported`, `Sync`, `CreateProfiler`, `IsGraphCaptureEnabled`, `IsGraphCaptured`, `ReplayGraph`, `GetGraphCaptureNodeAssignmentPolicy`, `GetAvailableResource`, `OnSessionInitializationEnd`, `GetDefaultMemoryDevice`, `ReleaseCapturedGraph` |
| ORT host call sequence | `CreateEnv` → `RegisterExecutionProviderLibrary` → `GetEpDevices` → `SessionOptionsAppendExecutionProvider_V2` → `CreateSession` → `Run` |
| Minimum ORT version for plugin EP | 1.22 (when `RegisterExecutionProviderLibrary` was added) |

## 9. Hard-Won ABI Contracts — Guidance for Future EP Authors

These two contracts caused real bugs that required multiple agent-days to diagnose.
Every future EP author should read this before touching device descriptors or graph objects.

### Contract A: `OrtMemoryInfo` passed to `EpDevice_AddAllocatorInfo` must outlive the `OrtEpDevice`

`EpDevice_AddAllocatorInfo(_In_ OrtEpDevice*, _In_ const OrtMemoryInfo*)` **stores
the raw pointer** inside the OrtEpDevice. ORT does NOT copy it. The `EpDevice_MemoryInfo`
API returns this stored pointer directly.

**Bug this caused:** The old code called `ReleaseMemoryInfo` immediately after
`AddAllocatorInfo`. On the first ORT call the freed memory still held valid data (luck).
After ≥6 register/unregister cycles the freed memory was reused, producing garbage
`DeviceType:-112` values — the symptom that identified the bug.

**Rule:** Do NOT release the `OrtMemoryInfo` after a successful `EpDevice_AddAllocatorInfo`.
ORT releases it when it calls `ReleaseEpDevice`. Only release on failure (when the pointer
was not consumed).

**Additionally:** Use `CreateMemoryInfo_V2` with explicit `OrtMemoryInfoDeviceType_CPU` /
`OrtDeviceMemoryType_DEFAULT` / `OrtDeviceAllocator` — the legacy `CreateCpuMemoryInfo`
does not populate the fields the EP device system reads (produces `DeviceType:64,
MemoryType:28` garbage).

### Contract B: `OrtGraph*` / `OrtNode*` must not be cached beyond `Compile`

ORT passes `OrtGraph*` and `OrtNode*` pointers to `GetCapability` and `Compile`.
These pointers are valid only for the duration of the callback. ORT may free or reuse
them after the callback returns.

**Rule:** Copy everything you need from the graph into owned Rust data during `Compile`.
Do not store `OrtGraph*` or `OrtNode*` in your `OrtEp` or `OrtNodeComputeInfo` structs.
The `OutboundGraphReader` design enforces this: it reads graph data into owned `ExportedComputeInfo`
during `Compile` and the `OrtGraph*` reference is never retained.




## Present empty tensor storage

The outbound adapter distinguishes a missing `OrtValue` from a present tensor
whose validated shape has zero elements. ORT may return a null data pointer for
the latter, including CPU tensors it allocates itself. The adapter normalizes
that pointer to an aligned, non-null, zero-byte placeholder before constructing
`TensorView` or `TensorMut`. It preserves the dtype, shape, strides and reported
input residency. The placeholder never authorizes a payload read or transfer.

A missing optional `OrtValue` still produces an absent input. A scalar shape
`[]` has one element and cannot use the empty-storage exception. A nonempty
tensor with a null data pointer fails with its input/output index, dtype, shape
and a binding instruction. The decision uses element count/zero dimensions,
not an unsupported dtype's zero byte width.

Normalization adds no allocation, quota request or ORT API call. Regression
coverage includes both input-shape API routes, preserved device markers,
optional absence, scalar/nonempty refusal and output alignment. Actual CPU
plugin cases use ORT-owned tensors for Concat (empty input), Slice (empty
output) and Add (both), check EP assignment with fallback disabled, repeat each
run and compare the shape and any live output values with plain ORT. These
cases reproduce null-storage refusal in the previous adapter. They do not
establish CUDA execution or model-level performance.
