---
name: "cpu-gguf-optimization"
description: "Profile, diagnose, and optimize native CPU GGUF prefill and decode throughput against llama.cpp and Foundry Local SDK across 0.5B–20B dense, hybrid, and MoE models."
domain: "performance"
confidence: "high"
source: "earned (0.5B–20B CPU GGUF vs llama.cpp and Foundry Local SDK 2.5.0 campaign, #3580 / #3589 / #3598 / #3604)"
---

# CPU GGUF profiling and optimization

Load this skill whenever you benchmark, profile, or optimize native CPU GGUF
inference (`onnx-runtime-ep-cpu`, `onnx-runtime-session`, `onnx-genai-engine`,
or `onnx-genai-model-io`) against `llama.cpp` or Foundry Local. Pair it with
[measurement-discipline](../measurement-discipline/SKILL.md) and
[test-discipline](../test-discipline/SKILL.md).

## 1. Establish a trustworthy, representative baseline

1. **Benchmark against `foundry-local-sdk` (PyPI), not stale CLI builds.**
   Winget/system Foundry Local CLIs can lag by many versions of ONNX Runtime
   and `onnxruntime-genai`. Drive the live SDK (`foundry_local_sdk.FoundryLocalManager`)
   on the same machine, and stop every local server cleanly before exiting.
2. **Serialize every build and timed run in one queue task.**
   On shared dev hosts, run `model load + warmups + timed runs` inside a single
   `tq --data-dir <shared-dir> run ...` task (or `scripts/hostlock.sh` on Linux).
   Keep network downloads outside the queue lock.
3. **Control prompt cache, token counts, and model diversity.**
   - Prepend a unique per-run nonce (`[nonce-...]`) to defeat prefix caching,
     use `temperature=0`, `max_tokens=128`, 2 warmups + 3 timed runs, and
     verify matched `prompt_tokens`/`completion_tokens` (`pt/ct`).
   - Test across **size and architecture classes**, not only 0.5B–3B:
     - **0.5B–4B** expose fixed per-step dispatch, allocator, and thread-pool wake overhead.
     - **8B–14B dense (`qwen3-8b`, `mistral-nemo-12b`, `phi-4`, `qwen3-14b`)** expose
       `dense_f32` LRU cache thrashing, mixed K-quant formats, and DRAM bandwidth ceilings.
     - **Hybrid (`qwen3.5-9b`, Gated DeltaNet + Attention)** and **MoE (`gpt-oss-20b`)**
       expose cross-pool contention, Float32 KV-cache copy regressions, and tokenizer/template gaps.
   - Bound huge declared contexts (e.g. Mistral-Nemo-12B declares 1M context = 167 GB KV)
     explicitly via `--ctx-size 4096`.
4. **Inspect GGUF tensor dtypes by role before profiling.**
   A `Q4_K_M` file is rarely pure `Q4_K` — read the GGUF header table first:
   - `Q6_K` commonly backs `ffn_down`, `attn_v`, and `output` (LM head).
   - `Q5_K` commonly backs `attn_qkv` (`phi-4`, `qwen3.5-9b`) and `ssm_out`.
   - `Q8_0` commonly backs `output` on small models (`qwen2.5-0.5b` has a 145 MB 8-bit LM head)
     and `ssm_alpha`/`ssm_beta` on hybrid models.
   - Compare total weight bytes against the competitor before chasing an
     irreducible bandwidth gap (e.g. 8-bit GGUF LM head vs 4-bit ONNX `MatMulNBits`).

## 2. Two-number triage from `ONNX_GENAI_PROFILE_OPS=1`

Run a short separate profile with `ONNX_GENAI_PROFILE_OPS=1` and check two
invariants before editing kernels:

1. **Wall-clock vs `node execution` gap:** if end-to-end token latency exceeds
   `node execution` by >3 ms, the cost is outside kernels (host allocator
   churn, `present -> past` state copies, or server/tokenizer overhead).
2. **Per-op effective bandwidth (`bytes_touched / op_ms`):** any elementwise,
   conv, or attention op running below ~5 GB/s is a **structural fast-path miss**,
   not an inner-loop instruction tuning problem:
   - `Mul` at `13.2 ms` for `5.7 MB` (`0.4 GB/s`) → strided `Slice` view missed `binary_contiguous`.
   - `CausalConvWithState` at `10.2 ms` for `786 KFLOPs` → cross-pool thread contention.
   - `Attention` growing `+2 ms/token` at `past=24` → O(seq) KV cache alloc+copy.

## 3. Seven earned CPU optimization patterns and traps

### Pattern 1: Unadmitted K-quant formats thrash the 256 MiB `dense_f32` LRU cache (#3598)

- **Symptom (`phi-4` 14B `Q4_K_M`):** Cold first prefill took `44.5 s`; steady
  prefill (`24.2 tok/s`) was 2.9× slower than same-sized `qwen3-14b` (`70.9 tok/s`).
- **Mechanism:** All 40 `attn_qkv` layers (`[5120, 7680]` = `157 MiB` each in FP32,
  `6.29 GiB` total) were `Q5_K`, which was not admitted into `ActivationArithmetic::Q8K`.
  Each layer missed `DEFAULT_DENSE_WEIGHT_CACHE_BYTES` (`256 MiB`), forcing 40×
  `VirtualAlloc` + FP32 dequant + `VirtualFree` per forward pass.
- **Fix:** Admit the weight format into `q8_k`/`q8_0` with a **governed** persistent
  `rows8` layout (`DerivedWeightMemory`), parallelized repack, and AVX-512BW+VNNI
  (`_mm512_movm_epi8` + 512-bit `vpdpbusd` for 5-bit `Q5_K`/`Q5_0`), AVX2, and
  scalar kernels bit-identical (`0 ULP`) to the scalar reference.
  On `phi-4`, this lifted prefill `25.5/24.2 → 65.8/54.3 tok/s` (+158%) and decode `6.8 → 10.8/10.6 tok/s`.

### Pattern 2: Bandwidth-bound M=1 decode punishes bloated repacks; guard AVX2 `maddubs` saturation (#3589)

- **Negative result:** Expanding `Q5_0 rows8` from compact `192 B` to pre-unpacked
  `288 B`/group (+50% memory footprint) **regressed** M=1 decode (`120.5 → 113.1 tok/s`).
  Decode GEMV is DRAM-bandwidth bound; keep persistent `rows8` overhead ≤ ~5%
  (`Q6_K`: +0.95%, `Q5_K`: +4.5%) and unpack bit-masks in 2–3 SIMD instructions.
- **AVX2 saturation trap:** Biased unsigned weights `w_u8 = w_i8 ^ 0x80` (`0..=255`)
  times signed activations `a_i8` (`-128..=127`) overflow 16-bit signed `vpmaddubsw`
  (`2 × 255 × 127 = 64,770 > 32,767`). On AVX2-only hosts (without VNNI `vpdpbusd`),
  recover signed `w_i8 = w_u8 ^ 0x80` and compute
  `vpmaddubsw(vpsignb(w_i8, w_i8), vpsignb(a_i8, w_i8))` (`2 × 128 × 127 = 32,512 <= i16::MAX`,
  exact whenever quantized activations clamp `a ∈ [-127, 127]`).
- **Required test:** Call the AVX2 `rows8` kernel directly with signed byte extremes
  (`w ∈ {-128, -127, 126, 127}`, `a = 127`) against the scalar reference.

### Pattern 3: Never mix `task_runtime` and `decode_spmd::pools()` in the same forward (#3604)

- **Symptom (`qwen3.5-9b` hybrid):** `CausalConvWithState` took `10.2 ms` (24 M=1
  calls) and `LinearAttention` took `5.9 ms`, while adjacent `BlockQuantized*`
  kernels slowed down by ~18%.
- **Mechanism:** `BlockQuantized*` runs on `crate::task_runtime` (16 spinning threads).
  `CausalConvWithState`, `LinearAttention`, and `StorageAttention` still called
  `crate::decode_spmd::pools()`, lazily spawning a *second* 16-thread spinning
  pool (`32` spinning threads contending for `16` physical cores 48+ times/token).
  Even calling `decode_spmd::pools().is_some()` triggers `OnceLock` initialization!
- **Fix:** Dispatch CPU kernels through `crate::task_runtime::for_each_range`
  (falling back to Rayon only when `in_explicit_rayon_pool()` is true). Keep
  `task_runtime/pool.rs` guarded by a `SeqCst` `parked` worker counter so
  `wake_all` syscalls are skipped while workers are spinning (#3589). Keep `4×`
  dynamic micro-sharding restricted to wide LM heads (`N >= 65_536`), not
  intermediate projections like `phi-4` `ffn_up` (`N = 35,840`, #3598).

### Pattern 4: Bind persistent in-place KV caches for Float32 `ai.onnx::Attention` too (#3604)

- **Symptom (`qwen3.5-9b`):** Decode collapsed with prompt length (`7.3 → 4.8 tok/s`);
  `Attention` grew linearly (`4.45 → 6.38 → 8.77 ms` at `past=22..24`, `~125 ms` at `past=242`).
- **Mechanism:** `StorageAttentionFusion` declines pure-Float32 `Attention`, and
  `DecodeCpuKvState::new_storage_attention` only bound fixed-stride in-place KV
  buffers for `pkg.nxrt._private::StorageAttention`, leaving Float32-KV models on
  `AttentionKv::Dense` (full-history `concat_cache` + `write_present` copy every step).
- **Fix:** Admit standard Float32 `ai.onnx::Attention` in
  `eligible_storage_attention_kv_pairs`, route verified BHSD capacity-strided
  outputs (strictly disjoint from current `K`/`V`!) through `AttentionKv::Storage`
  with capacity-sized `write_present` (`out.shape[2] >= seq`), and add direct
  `kv_head`-partitioned AVX-512+AVX2+FMA GQA decode (`D <= 256`, `f16` and `f32`)
  so K/V rows are read in-place without scratch-tile copies. Always check
  `is_x86_feature_detected!("avx2")` alongside `"avx512f"` when calling AVX2 helpers
  like `softmax_in_place_avx512`. On `qwen3.5-9b`, this cut `Attention` to `0.97 ms`
  and tripled med decode (`4.8 → 15.5 tok/s`).

### Pattern 5: Do not reject `Slice` views with strict `input.strides == output.strides` (#3598)

- **Symptom (`phi-4`):** Fused `ffn_up` (`[1, T, 35840]`) sliced into two `[1, T, 17920]`
  views (`strides = [35840*T, 35840, 1]`) spent `13.2 ms` in `Mul` and `3.9 ms` in
  `Swish` on decode (`283 ms` on prefill).
- **Mechanism:** Comparing raw stride slices rejected `T == 1` (physically contiguous
  because `dim == 1` axes never step!) and `T > 1` (2D row-contiguous with `stride[-1] == 1`).
- **Fix:** Match strides only on `dim > 1` axes (`strides_match_nonunit`) for the
  1D contiguous path, and add a 2D row-strided Float32 fast path (`row_strided_layout`,
  parallelized via `task_runtime` above 65,536 elements) in `activations.rs` and
  `elementwise.rs`. This dropped `Mul` `13.2 → 0.69 ms` (`230 → 2.6 ms` prefill).

### Pattern 6: Windows allocator churn, bucketed logical lengths, and stack-frame hygiene (#3580, #3589)

- **Windows `VirtualAlloc` churn:** Keep `LargeAllocCache` floor at `64 KiB` on
  Windows (#3580) and bucket internal host intermediates (`64 KiB` / `256 KiB` / `1 MiB`)
  in `executor/dispatch.rs` (#3589 — doubled `qwen2.5-0.5b` short prefill `526 → 1,079 tok/s`).
- **Soundness invariant (Miri):** Bucketed buffers contain uninitialized trailing
  padding beyond their logical size. Track initialized logical byte length in
  `Executor::buffer_logical_lens` separately from `DeviceBuffer::len()` and enforce
  it at *every* read boundary: `build_input_bindings` (strided materializer),
  `read_shape_input` (`max_bytes`, e.g. `Compress`), `install_view_outputs`,
  `build_output_bindings_into`, `control_flow.rs` view gathers, and
  `sequence_ops.rs` shared-storage promotion (materialize exact-sized owner before
  creating `SeqTensor`).
- **Stack-frame hygiene:** Outline large prefill scratch buffers (`>= 16 KiB`, e.g.
  `run_flash_tiles_f16_avx512`) into `#[inline(never)]` functions so M=1 decode
  never pays `_chkstk` stack probes, and skip zeroing multi-row `M>1` scratch
  arrays when `rows == 1` (`block_quantized_fused.rs`).

### Pattern 7: GGUF tokenizer & chat-template onboarding checklist (#3589, #3598, #3604)

- **Byte-BPE profiles (`gguf_vocabulary.rs`):** When a new GGUF fails with
  `tokenizer.ggml.pre=... has no implemented byte-BPE profile`, verify all four
  fields against `llama.cpp/src/llama-vocab.cpp` — regex (including Unicode
  combining marks `[\p{L}\p{M}]` for Tekken/Qwen3.5), `ignore_merges`, `add_bos`,
  and `clean_spaces`. Test real token IDs for whole-piece lookup, BOS default,
  and decomposed combining marks (`"a\u{0301}b"`), not just ASCII `"ab"`.
- **Chat templates (`chat_template.rs`):**
  - Keep `strftime_now(...)` supporting standard Python/HF directives (`%Y/%m/%d/%b/%B/%H/%I/%p/%M/%S/%j/%a/%A/%w/%u/%f/%Z/%z/%F/%T/%D/%x/%X/%c`).
  - Preserve `reasoning_effort: None` (null) for templates testing `reasoning_effort is none`,
    and omit the key only when the template explicitly checks `is not defined` (e.g. `gpt-oss`).

## 4. Verification checklist before merging any CPU perf PR

1. Run targeted `cargo test` confirming `N > 0` tests ran, with `f32::NAN`-poisoned
   outputs and shapes crossing every SIMD/parallel/tail threshold.
2. Check non-x86 (`aarch64`) build safety: keep `#[cfg(target_arch = "x86_64")]`
   off cross-platform dispatch entrypoints (`rows16_dot() -> Option<...>`) and gate
   x86-only constants/locals so `aarch64` builds cleanly under `-D warnings`.
3. Run `cargo clippy --no-deps --all-targets -- -D warnings` on every touched crate
   (plus `--features native-backend` for `onnx-genai-engine`) and all 3 repo policy
   scripts (`verify_cuda_test_honesty.py --source-scan`, `verify_documented_env_vars.py`,
   `workspace_test_packages.py verify-workflow-integrity`).
4. Run a `gpt-6.2-sol` code review before pushing, and verify zero leftover local
   benchmark servers before calling the task done.
