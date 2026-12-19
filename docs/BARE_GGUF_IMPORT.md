# Bare GGUF in-memory construction

Native GGUF import opens an immutable GGUF source and builds an executable
typed graph with canonical inference metadata in memory. Shared
Rust builders live in `nxrt-mobius`; GGUF is an input frontend. This path
uses neither a generated ONNX file nor a writable conversion-cache directory.
Ordinary ONNX/package resolution retains its existing confinement rules.

The [architecture coverage inventory](genai/MOBIUS_ARCHITECTURE_COVERAGE.md) lists
the accepted structural profiles and their numerical evidence. Additional
architectures, experts, sliding-window/rotary modes and companion components
require complete typed implementations. Unsupported source semantics
fail with their actual field. The former bounded graph recipes remain regression
oracles, rather than the production architecture expansion mechanism.

The loader resolves the native device from session options and explicit
overrides before admitting the source, then retains that choice for worker
reuse. Direct import supports CPU, built-in CUDA in `native-cuda` builds,
hybrid expert placement, and compatible native plugin placement. The selected
route must be available and admit the model's graph and weight bindings. An
unsupported or unavailable device does not silently select CPU. ONNX Runtime
reference execution uses a compatible model package or exported graph rather
than the admitted bare GGUF source.

For legacy GGUF companions declaring `clip.has_llava_projector`, the
`clip.vision.projection_dim` field describes CLIP's own head. The separate
media projector gets its output width from its tensors; that width must match
the decoder's input embedding width.

`nxrt_preprocess::image::ImageGridPlan` resolves rectangular pixel-area resize
and spatial merging together so preprocessing, graph construction, and token
accounting can use the same dimensions. Mobius can specialize a patch-only
windowed MLP projector to one resolved rectangle. Rotary coordinates, clipped
window visibility, and merger groups use the same grid. The graph exposes its
pixel dimensions and projected feature count. The dense lowering requires a
matching batch-one Float32 NCHW input and rejects grids whose score and mask
intermediates exceed its 512 MiB feasibility limit. Windowed GGUF admission still
refuses this profile: the serving path does not yet bind a request's resolved
grid to the corresponding graph or use its feature count for admission.

For NemoChonk Nano, point `nxrt generate` at the first decoder shard and keep
the other shard in the same directory. The importer keeps the original packed
expert banks and uses Float32 KV and recurrent state. Choose a context budget
appropriate for the available memory; at or below the checkpoint's indexer
TopK, the graph omits indexer scoring and state because no causal key is
excluded. Above TopK, sparse selection is supported by the graph, but the
append-cache fallback can copy growing KV and indexer state; short-context
performance does not characterize this path.

For text speculation, load the matching standalone draft with `--mtp-model`
(not as the decoder). The draft consumes the target's normalized hidden rows,
has its own sparse-MQA cache, and proposes tokens that the target verifies.
Use `--speculative-aliases` to compare `nemo@mtp` and `nemo@plain` without
reloading the target. `GET /v1/speculative?model=nemo` reports draft activity.
Partial acceptance on this target can require recurrent-state replay; enabling
MTP does not guarantee a throughput improvement.

```sh
nxrt serve NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --backend native --device cpu --model-id nemo --ctx-size 512 \
  --host-ram-limit 96GiB --parallel 1 --no-mmproj \
  --mtp-model mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --spec-type mtp --spec-draft-max 2 --speculative-aliases
```

In a Native CPU smoke using the published Q4_K_XL target and Q8_0 draft,
both aliases returned the same greedy completion text for "What is the
capital of France?"; MTP accepted 6 of 14 proposals across 10 verification
steps. This checks verification and rollback, not throughput.

For image requests, replace `--no-mmproj` and the speculative options with
`--mmproj mmproj-F16.gguf`. Send one `image_url` content part (a `data:image/png;base64,...`
URL also works) and a text part to `POST /v1/chat/completions`. The Pixtral
companion uses OpenCV-style float bicubic resize, caps the longest edge, and
aligns both edges to whole patch-merge groups without square padding. One
symbolic vision graph uses the actual patch rows and columns for rotary
coordinates and the channel-major merger. A 279×139 image resizes to 280×140
and has a 10×5 merged grid: 50 patch features and four learned row separators,
followed by the lexical `[IMG_END]` token. Context admission uses this actual
feature count. The published chat template moves a single trailing image ahead
of the user text. Using the F16 projector on a red-left, blue-right test image
of that size, NemoChonk answered: "The left side is red, and the right side is
blue."
`/apply-template` does not retrieve the image: it returns the span boundary and
text token count, with `null` for the two counts that depend on image size.

The legacy shared `clip.projector_type=qwen2.5o` names a combination:
`qwen2.5vl_merger` for vision and `qwen2a` for audio. It is not a valid
per-modality selector. Explicit modality selectors take precedence.
Automatic Qwen2A audio admission remains disabled. The Mobius fixed-mel
projector task accepts caller-preprocessed Float32 mel features for a fixed
frame count: its numbered stem uses strides 1 and 2, and non-overlapping
stride-2 average pooling before the final normalization drops an incomplete
pair. The task reports the exact projected frame count without admitting
encoded audio. It rejects nonreference block topology and bounds batch-one
Float32 dense score intermediates to 512 MiB before graph construction.
This per-shape runtime feasibility check is independent of learned position
capacity and the importer node, tensor, and inline byte limits; it does not
guarantee the whole model fits in memory. The vision selection does not bypass
windowed-projector admission checks. Combined companions must bind
audio projector weights through `mm.a.*`; unscoped `mm.*` belongs to vision.
Audio-only companions may use scoped and legacy unscoped names for distinct
projector slots, but duplicate aliases for the same slot are rejected.

For standalone decoder verification, `nxrt_mobius::gguf::build_mrope` lowers
declared `qwen2vl.rope.dimension_sections` into an explicit INT64
`[3, batch, tokens]` position input ordered as temporal, height, width. The
caller supplies the rotary continuation coordinate independently of the
physical KV length. Ordinary GGUF builds retain the linear position contract;
this opt-in graph does not enable multimodal serving.

For an explicit Native CPU image request, `WindowedImageSession` pairs
admitted decoder and projector sources. It accepts one encoded still-image
prefill with caller-tokenized text and its image delimiters, then text-only
appends. The decoder's own embedded `tokenizer.chat_template` must render one
typed image as a literal opener, placeholder and closer, all distinct special
tokens in its tokenizer. The complete image probe must contain this triple
exactly once at the image boundary, and the text control must contain none of
those tokens. A companion config cannot supply or override these
roles. Remove the placeholder, keeping the opener and closer immediately around
the feature insertion. Text-only appends must not contain any of the three
image tokens. This checks token placement, not how the caller rendered the
prompt. The same byte-bound image plan
supplies the projected row count and rotary coordinates. The session returns
last-row logits and keeps physical KV rows separate from rotary continuation.
Set `WindowedImageOptions::max_peak_kv_bytes`
to cap the combined Host payload of committed and replacement K/V tensors.
Requests exceeding that cap are rejected before allocating the position tape,
decoding pixels, or executing an append, independently of the physical context
limit. The cap is not a memory reservation and does not include weights,
activations, or workspace.
This API is not a CLI or HTTP serving route and does not admit audio or mixed
media.

For an explicit Native CPU Engine worker, prepare the original GGUF and its
windowed `mmproj` with `GgufImportPolicy::windowed_image_max_peak_kv_bytes`.
Call `Engine::generate_windowed_cpu` with an optional `WindowedImageInput`
for a stateless image or text request. The Engine binds the prefill tape and
rotary continuation together after checking the exact splice, context, and
peak Host KV including retained rollback state. It acquires a scheduler slot
and the existing Native rollback reservation before decoding pixels or running
the projector. If projection fails or the caller cancels before projection,
the prior decoder is not reset.
The supplied byte slice is bounded before preprocessing;
this cap is not process RSS accounting. Raw workflow inputs cannot enter this
route.

To opt into one still image per stateless `/v1/chat/completions` request:

```sh
nxrt serve /read-only/models/model.gguf --backend native --device cpu \
  --mmproj /read-only/models/mmproj.gguf \
  --gguf-windowed-image-max-peak-kv-bytes 1073741824
```

Send one `image_url` part with text in the user message and request only one
completion (`n` or `n_cmpl` set to 1, or omitted). The decoder's original template
must render its image markers, which the server checks before fetching the image.
Prompt usage counts the exact image features. After a successful turn the
stateless image KV is retired before response content is published.
Use a separate ordinary decoder for text-only serving. Responses and Messages
endpoints do not admit this opt-in image path, nor does it admit audio, mixed
media, persistent sessions, slots, or CUDA.

The separate Engine-only `GgufImportPolicy::windowed_cuda_image_max_peak_kv_bytes`
opt-in requires an explicit single-sequence Native CUDA device with governed,
on-demand Device allocation. Bind the original decoder template and image with
`PreparedModel::prepare_windowed_chat_prompt` and call
`Engine::generate_prepared_windowed_cuda` on a dedicated empty Engine. The
projector and embedding/position producer run on Host; only the decoder runs
on CUDA, through eager routed inputs without CPU decoder fallback. A request
retires its logical KV owner on success or failure instead of publishing a
reusable cache. The worker also enforces the loaded decoder's hard physical
context before projection and shortens the output budget to the remaining
context. The byte ceiling bounds the logical KV payload; the Device
governor separately accounts for actual allocations, including reusable
physical capacity. This opt-in does not enable CUDA image HTTP, capture,
speculation, audio, mixed media, or named continuation.

## Resources

```sh
nxrt serve /read-only/models/model.gguf --backend native --device cpu \
  --host-ram-limit 1GiB
```

Choose Host capacity for original weight mappings, tensors, graph construction
and request state; this example does not imply an arbitrary model fits1GiB.
Bare GGUF loading succeeds with the default absent Disk-spill allowance. Disk
capacity remains available for actual runtime offload features, independently of
this in-memory graph path. No conversion-cache flag, environment variable or policy alias remains.

`nxrt_model_io::gguf_source::GgufSourceSelection` identifies either a discoverable
entry or an exact, complete member role. Header split numbering, not caller
order, determines metadata authority. Engine import and server cache inspection
share Model I/O's default bounds: 256 members per role and 64 MiB per header.
`GgufImportPolicy` lets Engine callers configure these bounds and limits metadata
construction, major inline numeric graph constants and logical expansion
inventory. These are coarse safeguards, not per-node or ordinary-header quota
accounting. `ImportedKvStorage` declares
Float32/Float16/Bfloat16 graph KV storage separately from the paged logical F32
codec. Input embedding capacity, output logits width and tokenizer inventory
remain independent; input-only IDs are legal when their real embedding row exists.

For LFM3, the selected graph KV storage applies to attention keys and values,
not short-convolution history. Keys are rounded after normalization/RoPE and
values after projection, before attention; attention accumulation remains
Float32. Short-convolution history and audio-component state remain Float32.
When no storage is requested, attention KV defaults to Float16, matching
llama.cpp's default KV cache type; convolution and recurrent state remain
Float32. Gemma 4 and NemoChonk keep Float32 until their narrow-KV graphs support
fixed-capacity, graph-captured decode on every Native device, and the windowed
image worker keeps Float32. Select the storage explicitly with
`--gguf-kv-storage f32|f16|bf16|fp8` on `nxrt serve` and the other model-loading
commands, `ONNX_GENAI_GGUF_KV_STORAGE`, or `GgufImportPolicy::kv_storage`; an
explicit choice is honored or rejected, never replaced. That flag sets
the authored graph cache storage for every bare-GGUF model in the invocation;
`models-preset` rejects it per model. It is distinct from `--kv-cache-dtype`,
which selects the paged logical mirror codec and must remain `f32` for bare GGUF. The
Native CPU and CUDA EPs lower compatible attention subgraphs to storage-aware
kernels that read retained Float16/Bfloat16 KV directly and accumulate in
Float32; on CUDA this keeps fixed-capacity KV and CUDA graph capture. Other
paths retain the canonical graph casts.

Native packed projections default to Float32 activation arithmetic.
Set `NXRT_PACKED_ACTIVATION_ARITHMETIC=q8_k,q8_0` before starting the
process to opt into integer activation dots: Q8_K for supported K-quant
weights (including Q2_K on CPU, but not on CUDA), then Q8_0 for supported
Q4_0/Q5_0/Q8_0 weights. Each projection selects the first choice its execution
provider implements; other weight formats retain Float32 arithmetic. See the
[provider capability table](quantization/PACKED_ACTIVATION_ARITHMETIC.md).
Invalid or duplicate choices fail admission. This policy is independent of
`--gguf-kv-storage f16`; both choices can change generated output and must be
included in correctness and performance comparisons.

## Tiered RAM+SSD prefix KV caching

Native decoders (including hybrid GDN+QSA models such as Qwen4 on Drift Metal)
support content-addressed two-tier RAM+SSD prefix block caching via
`--kv-cache-dir` (`ONNX_GENAI_KV_CACHE_DIR`), `--kv-cache-ram-bytes`
(`ONNX_GENAI_KV_CACHE_RAM_BYTES`, default `2GiB`), `--kv-cache-disk-bytes`
(`ONNX_GENAI_KV_CACHE_DISK_BYTES`, default `16GiB`), and
`--kv-cache-block-tokens` (`ONNX_GENAI_KV_CACHE_BLOCK_TOKENS`, default `256`).
Prompts are chained with SHA-256 across 256-token blocks; fixed-capacity KV
tensors are active-row trimmed on disk and paired with exact-boundary recurrent
sidecar files (`_recurrent_sidecars/<sig>/<hash>.nxrec`) written atomically in
the background so warm prefixes survive requests and server restarts.

## Realtime audio companion

For a supported realtime audio GGUF and its matching original `mmproj`, supply
the semantic JSON files explicitly. For example, with the LFM3-Omni sources:

```sh
nxrt serve model.gguf --backend native --device cpu \
  --mmproj mmproj.gguf --hf-config config.json \
  --gguf-source-config processor=processor_config.json \
  --gguf-source-config audio_codec=audio_tokenizer/config.json \
  --gguf-source-config audio_codec_math=codec-math.json
```

`codec-math.json` supplies the two scalar facts not serialized by the original
codec config: `{"rope_base":1000000,"epsilon":0.00001}` for the released
LFM3-Omni codec recipe. The server exposes the profile at `/v1/realtime` with
explicit audio commits; this profile does not advertise Duplex or live
Transcription mode, and it rejects external tool results. Request
`output_modalities: ["audio"]` for speech or
`["text", "audio"]` for interleaved text and speech. Select exactly one file per
role; the loader never discovers nearby JSON files or downloads them. These
options apply to this serve invocation, not to per-model INI preset entries.

The current profile admits text and audio, not image/video, voice/language
selection, external tool results, live transcription or full duplex. Incoming
audio is prefilled incrementally; generation starts after commit. Original
packed weights remain shared across the encoder, decoder, depthformer and
codec graphs. Sliding attention and DSP tails are bounded; the vocabulary head
runs only for text slots. Cancellation discards unfinished PCM and analysis
tails, and the next turn closes any interrupted conversation wrappers.

Original Q4_K_M backbone plus Q8_0 projector acceptance exercises a spoken
arithmetic question yielding `Four.` and PCM, repeated mixed text/audio quotas,
and text recovery after cancellation. Run the opt-in
`gguf_realtime_native` and `lfm3_omni_realtime` tests with the original sources;
the latter requires `LFM3_OMNI_PCM16`, a 16 kHz mono PCM16 spoken question
containing "What is two plus two?".

This is incremental streaming support, not a CPU realtime-speed or llama.cpp
performance-parity claim. Earlier Float32-activation CPU profiles identified
packed projections as the dominant graph-execution cost. Complete packed blocks
decode directly into
bounded row scratch; only partial tails need an intermediate block. Original
source tests log greedy token IDs, PCM bit hashes and dense-expansion counts
to check that optimizations preserve output and packed weight execution.
Q4_K and Q6_K decoding select AVX2 at runtime on capable x86-64 CPUs and retain
portable decoding elsewhere. These paths preserve float32 dequantization
arithmetic unless integer activation arithmetic is explicitly selected; neither
path implies inference parity.

CPU Q8_K projection repacks share immutable node-scoped storage across concrete
activation shapes, including fused projection banks. Retiring a compiled shape
does not rebuild its constant weight repacks; admission, original weight identity
and allocation authority still govern reuse. This does not share mutable
conversation state or change the selected arithmetic.

Measure first visible text, first completed word, first PCM, full-buffer-ready
and response completion separately. Report actual shared slots and audio
amount, worker/affinity settings, KV precision and background load alongside
timings; a budget-limited reply is not natural completion. The browser demo
buffers complete responses before playback, which is separate from the model's
first-PCM latency. Short audio-only prompts can have substantial leading
silence; general perceptual speech-quality parity has not been established.
GPU support and uncontended performance remain unverified for this profile.

## Source and execution ownership

Preparation opens the confined regular source once and retains its original
admitted read-only mapping. Header scanning, tokenizer construction, typed
weight bindings and complete source digest consume that source. Keyed graph
binding resolves original GGUF tensor names/ranges against that same admitted
source into the canonical WeightStore. It does not reopen a path to find weights
and does not serialize an intermediate graph to disk.

Prepared capabilities hold the graph, contracts, tokenizer and original source
owner. Worker factories reuse the capability, retaining actual backing rather
than repeating conversion. Physical filenames need not be UTF-8; portable
identity uses the logical label `source.gguf`. Identity binds original source
bytes, compiler-source inputs and selected semantic policy, with framed labels
and lengths; weights are not hashed a second time for compiler identity.

Pathname replacement does not replace an already-open source. The fd does not
protect against hostile in-place writes: ordinary extent/mtime/file-identity
witnesses are rechecked during preparation and publication, and loaded model
sources must remain immutable. No filesystem snapshot guarantee is claimed.
Prepared capabilities remain bound to their original Host/process authority;
loading through another authority refuses before execution and permits a
corrected retry through the original owner.

## Cancellation and accounting limits

`ModelLoadControl` is separate from generation cancellation. Hashing checks its
capability per bounded block; typed model resolution, graph construction,
metadata, session loading and publication expose actual checkpoints. Registry
load tickets prevent stale constructors or disconnected waiters from publishing
models; blocking owners finish teardown before their completion witness. Existing
active handles retain their own normal lifetime through unload/shutdown.

Original mappings, numeric buffers and imported payloads retain their real early
allocator/process owners. Ordinary graph/header envelopes do not receive tiny
per-object grants. Lazy decode/verify siblings follow the actual selected storage
policy and matching allocator authority; managed Engine loading cannot silently
replace missing funding with an ungoverned system allocation.

Standard index/tokenizer/metadata/IR constructor allocations retain explicit
coarse input/expansion bounds. These logical limits and owned source lifetimes
are not complete allocator accounting, hard physical residency or aggregate RSS
ceilings. A compiled in-memory graph is not a persistent package/cache artifact.

## Multi-model serving memory budget, pinning, and live reload

When serving multiple models (`--models-config` or `--models-dir`), you can cap
combined resident memory across loaded models via `--max-loaded-memory`
(`ONNX_GENAI_MAX_LOADED_MEMORY`, accepting explicit bytes such as `32GiB`, a
host-RAM fraction such as `0.85`, or `auto`) alongside `--max-loaded-models`
(`ONNX_GENAI_MAX_LOADED_MODELS`). Both `--host-ram-limit` (which defaults to
`auto`) and `--max-loaded-memory auto` share one unified OS-headroom formula:
detected host (or Linux cgroup v2/v1) RAM minus `--os-memory-reserve`
(`ONNX_GENAI_OS_MEMORY_RESERVE`; programmatic YAML configs may also set
`serving.memory.limits.os_memory_reserve` via `EngineConfig::from_yaml`).
When `--os-memory-reserve` is omitted, OS headroom adapts monotonically to the
running environment without wasting high-RAM machines:
`clamp(5%, 512MiB..4GiB)` on headless Linux (e.g. `508 GiB` usable on `512 GiB`),
`clamp(12%, 2GiB..8GiB)` on Linux desktop, `clamp(15%, 4GiB..16GiB)` on macOS
unified memory (e.g. `12 GiB` on `16 GiB`, `54.4 GiB` on `64 GiB`, and
`496 GiB` / `96.9%` on a `512 GiB` Mac Studio), and `clamp(15%, 3GiB..12GiB)` on
Windows desktop. Pass `--os-memory-reserve <BYTES>` (for example `8GiB` or `0`)
to override the default reserve explicitly. CPU compute worker pools also apply
interactive-friendly scheduling QoS on desktop OSes (macOS
`QOS_CLASS_USER_INITIATED`, Windows `THREAD_PRIORITY_BELOW_NORMAL`, Linux
desktop nice `+2`, no-op on headless Linux; opt out with
`ONNX_GENAI_CPU_WORKER_QOS=0`). Idle unpinned models are evicted in LRU order
before admitting a new model; models marked `pinned = true` in config (or pinned
via `POST /v1/admin/models/{id}/pin` and unpinned via
`DELETE /v1/admin/models/{id}/pin`) and models currently serving in-flight
requests are never evicted. Call `POST /v1/admin/reload` to re-read
`--models-config` or `--models-dir` live, keeping unchanged models hot while
draining removed or updated entries.

## Metal desktop responsiveness & GPU scheduling

On macOS / Apple Silicon, Drift Metal protects desktop compositor
(`WindowServer`) responsiveness across arbitrary model sizes and architectures
via three controls:
- `NXRT_DRIFT_METAL_INTER_RUN_YIELD_MS` (default `1.5`; `0` disables): yields a
  brief uncontended GPU breathing window after heavy forward passes
  (`>= 20 ms` GPU time, such as prefill chunks or multi-token speculative
  verify) without adding latency to fast `S=1` decode steps or triggering
  mid-graph `NoCopy` weight slab eviction in Apple Paravirtual Metal.
- `NXRT_DRIFT_METAL_TARGET_CB_MS` (default `4.0`; `0` disables adaptive
  resizing): closed-loop target GPU duration per split command buffer so heavy
  prefill, MoE verify, Vision, or Diffusion graphs automatically adapt their
  dispatch slice size across arbitrary model architectures.
- `NXRT_DRIFT_METAL_MAX_INFLIGHT` (default `0`; `1..=64` enables optional
  mid-graph sliding-window CB backpressure on bare-metal GPUs; macOS 15+
  bare-metal hosts also pin imported `NoCopy` weight slabs via
  `MTLResidencySet`).
- `NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR` (default
  `$XDG_CACHE_HOME/nxrt/metal-pipelines` or
  `~/.cache/nxrt/metal-pipelines`, or `NSCachesDirectory` on iOS; set to
  `0`, `off`, `none`, or empty to disable): persistent on-disk
  `MTLBinaryArchive` compute-pipeline cache keyed by Metal device, OS build,
  and Metal language version. Stored in a private user-owned `0700` directory
  with `0600` atomic `fsync`-backed writes (capped at `256 MiB` on disk and
  `4096` newly compiled pipelines per process) to eliminate cold
  `MTLCompilerService` JIT stalls across restarts.

## Validation scope

The maintained Native source tests cover independent scalar logits and
full/incremental KV, mixed runtime head widths, F32/F16/BF16 storage, packed Q4,
embedded/raw tokenizer products, input-only IDs, no-Disk/read-only loading,
resource refusal and retry, source replacement/mutation, foreign authority,
construction cancellation and actual worker/HTTP behavior. Their definitions need
fresh revision-bound execution for the combined typed-builder path; older
recipe-only receipts do not establish that runtime result or all architecture,
mmproj, device and format combinations.
