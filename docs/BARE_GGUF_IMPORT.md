# Bare GGUF preparation

The Native CPU model front door can prepare a regular immutable GGUF file into
an authored decoder graph and normal inference metadata. Conversion is selected
by the bundled recipe catalog and source facts, never by the filename or a model
name. Ordinary ONNX/package resolution keeps its existing confinement rules.

This implementation currently has an authored dense causal RMS/SwiGLU GGUF
recipe. Additional architectures, expert/sliding-window/rotary modes and tensor
roles require their own complete declared products; unsupported semantics fail
with their source field rather than being silently discarded. Bare-import
adapter, proposer and composite products remain separate work.

Native placement is resolved once during preparation from the actual session
options and any explicit device override. An unset device is accepted when the
canonical resolver selects CPU; the prepared source retains that placement for
loading and worker reuse. A resolved or explicitly requested accelerator remains
unsupported by this recipe and is rejected before source/cache admission, without
a CPU fallback. `--device cpu` makes the example below independent of automatic
accelerator selection.

## Explicit resources

For a supported small source, a minimal explicit launch is:

```sh
onnx-genai serve /read-only/models/model.gguf --backend native --device cpu \
  --host-ram-limit 1GiB --disk-spill-limit 32MiB \
  --gguf-import-cache-dir /writable/cache/nxrt-import
```

Choose Host capacity for the actual original weight mapping, CPU tensors and
request state; the example is not a promise that an arbitrary model fits 1GiB.
The Disk allowance funds generated graph/metadata file payloads, not a duplicate
GGUF. `--disk-spill-limit` and `--gguf-import-cache-dir` are explicit **nxrt
resource options**, not claims about upstream llama.cpp flag compatibility.
Their environment variables are `ONNX_GENAI_DISK_SPILL_LIMIT` and
`ONNX_GENAI_GGUF_IMPORT_CACHE_DIR`.

Disk is disabled by default. A default `None` Disk limit accurately refuses cache
creation and names the setting needed for retry; preparation never silently
expands the operator's limit. Programmatic callers set
`EngineConfig.limits.disk_spill_limit` (or
`ServerConfig.engine_config.limits.disk_spill_limit`) and
`EngineConfig.gguf_import.cache_root`. Engine YAML uses the existing
`serving.memory.limits.disk_spill_limit` key. Automatic/fractional import Disk
capacity uses the configured cache filesystem, not the source filesystem or cwd.

`GgufImportPolicy` also exposes explicit header, graph, metadata, fact and render
fuel bounds. `ImportedKvStorage` separately declares Float32/Float16/Bfloat16
ONNX KV storage; the paged logical KV codec remains F32. Input embedding capacity,
output logits width and tokenizer inventory are independent facts. Input-only
token IDs are permitted when the actual embedding table contains their rows.

## Source and cache capabilities

Preparation opens the confined regular source once and retains its admitted
read-only mapping. Canonical header scanning, facts, tokenization, keyed weights
and the complete content digest consume that same source. Worker factories keep
one shared prepared capability instead of reopening the pathname or independently
repeating import. Physical OS filenames need not be UTF-8; portable identity uses
the separate logical label `source.gguf`.

The cache and read-only source are independently authorized roots. No GGUF copy,
hard link, widened common package root or escaping ONNX location is introduced.
A generated directory alone is deliberately not a relocatable complete package:
its normal relative `source.gguf` declaration requires the sealed prepared owner.
The state identity binds actual source bytes, recipe/catalog sources and the
selected semantic/bounded policy rather than source/cache path spelling.

Cache entries are process-local, content-keyed **ephemeral** products. Concurrent
identical construction in the same authority can share the completed Disk owner;
the last owner deletes its entry before releasing that grant. A staging directory
becomes visible only after both bounded files are written, synced and verified,
then renamed as one directory. Existing entries without a live admitted owner,
changed files and incomplete entries are refused. This is not a persistent cache
across process restarts. Filesystem directory/allocator metadata is not included
in the file-payload accounting claim.

A cleanup failure keeps the real backing and its original Disk reservation in
quarantine and reports the cleanup cause. Correcting permissions and retrying
reaps only these transaction-owned entries before returning their reservations.
It does not refund still-present bytes merely because a load failed.

## Load lifetime and accounting limits

`ModelLoadControl` is distinct from generation cancellation. Hashing checks it
per bounded block, and preparation/session/publication have typed checkpoints.
The Server pairs each registration with a load ticket under its registry lock;
registration mutation/unload cancels that ticket, and the final insertion checks
the same ticket and source under the exclusive lock. Dropping an async waiter
explicitly cancels its ticket; dropping a `spawn_blocking` JoinHandle alone is
not treated as synchronous termination. Existing ready handles remain owned by
their consumers until normal shutdown.

An open fd pins pathname replacement, not hostile in-place writes. Ordinary
length/mtime/file-identity checks run during preparation and publication. All
model/cache artifacts remain immutable while loaded; this is not a filesystem
snapshot or protection against adversarial concurrent mutation.

Original mappings, numeric scratch and cache file payloads retain real early
Host/process/Disk admission and their actual storage owners. Lazy decode/verify
siblings follow the declared storage policy; ordinary executor/header wrappers do
not require additional per-object credits. An absent sibling allocates no payload.
The primary executor stays inline. Low-level Session APIs resolve an omitted storage
policy only when an eligible sibling is created. A governed ordinary Host source
must supply funding matching the actual selected buffer allocator and process
manager. Ungoverned sessions may use `SiblingStoragePolicy::SystemHost`; explicit
`HostFunding` is validated against the same source. Managed Engine loading never
silently substitutes the system policy for a missing Host/process capability. Standard fact/index/JSON/tokenizer/protobuf/IR
constructor allocations still have an explicitly bounded **opaque allocation
boundary**. Logical fact/header/output limits and attached ownership do not prove
complete Host allocator, physical residency or aggregate RSS coverage.

## Validation scope

Production-route tests cover scalar logits and full/incremental KV, raw GGUF and
embedded-JSON tokenizer products, input-only IDs, explicit resource refusals,
source/cache identity, cancellation/retry and Native CPU HTTP loading and
publication. These are test sources until their revision-bound execution receipt
passes; older recipe-only or LoRA acceptance is not this import's runtime proof.
Cross-filesystem execution requires an actual available second filesystem and
must be recorded separately from two-directory confinement.
