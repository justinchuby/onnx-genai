# Same-checkpoint GGUF conformance

Compare Rust Mobius through the Engine's Native CPU backend against llama.cpp
on the **same original single-file GGUF**. Both receive the supplied raw token
IDs without tokenization, templates, BOS insertion or sampling. Each runs a
prefill and one separate cached decode on the same context. Decode consumes
the last prompt ID again, even if the engines predict different IDs.

Build the existing Native probe and the llama.cpp adapter from the repository root:

```sh
cargo build --locked -p onnx-genai-engine --no-default-features \
  --features native-backend --example native_checkpoint_probe

git clone https://github.com/ggml-org/llama.cpp.git /path/to/llama.cpp
git -C /path/to/llama.cpp checkout --detach 2d4f84836c8c1d1722496b9eb3d5d99dd1ed1ba5
cmake -S scripts/gguf_llama_conformance -B /path/to/llama-probe-build \
  -DLLAMA_CPP_SOURCE=/path/to/llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build /path/to/llama-probe-build --target llama_checkpoint_probe
```

The driver needs Python 3.11 or newer. Use a fresh result directory whose
parent already exists. On a shared host, hold
`/tmp/onnx-genai-heavy-work.lock` for heavy builds and runs.

```sh
curl -fL -o gpt2.Q4_K_M.gguf \
  https://huggingface.co/RichardErkhov/openai-community_-_gpt2-gguf/resolve/03c7acbc523a4b358c8aad715da707e12c47ad6b/gpt2.Q4_K_M.gguf

python3 scripts/compare_gguf_llama.py \
  --model gpt2.Q4_K_M.gguf \
  --native-probe target/debug/examples/native_checkpoint_probe \
  --llama-probe /path/to/llama-probe-build/llama_checkpoint_probe \
  --out /path/to/new-comparison --host-bytes 4294967296 \
  --context 32 --threads 1 --atol 0.0002 --rtol 0.0002 464 3139 286 4881 318
```

The comparison uses F32 KV, one sequence and CPU placement. The reference
disables Flash Attention, device offload and external BLAS; Native uses default
CPU kernels with the requested Rayon and decode thread settings. Both preserve
the checkpoint's own attention/RoPE settings. llama.cpp may round context
allocation up; its actual capacity is recorded, and both are checked at the
same positions. Kernel implementations and intermediate quantization are not
necessarily identical. This is a correctness check, not a throughput benchmark.

`inputs.json` records the GGUF/executable SHA-256s, commands, token IDs and
settings. Use immutable inputs and record the source revisions and build flags
alongside results. `comparison.json` reports the difference and argmax of each
full, pre-sampling F32 vocabulary row at the last prefill token and at the
cached token. A run fails if any value exceeds `atol + rtol * abs(reference)`.
Choose tolerances before running; quantized kernels may need a different rule
from F32, and matching argmax alone is not numerical parity. Raw rows, receipts,
and subprocess logs are retained, including on numerical failure.

The unmodified GPT-2 checkpoint in the example (SHA-256
`73b8c6f1c90c8cfe21bc381febf21f1db6f48e6e3bdd3c9586d8a7d41701619a`) completed
both forwards on macOS arm64 but failed the declared tolerances: maximum
absolute errors were 3.905 at prefill and 6.455 at cached decode, despite both
engines predicting ID `262` at both positions. This is a detected difference,
not an acceptance result.

Add `--require-packed-plan` for a quantized checkpoint expected to stay packed.
It inspects an actual compiled Native plan before forward and re-checks the
forward's own plan. It rejects explicit full `DequantizePacked` nodes and
requires at least one known packed consumer. Without the flag, the same counts
are reported but not gated, so mixed plans can still be compared numerically.
This is a graph-level guard, not a proof against all hidden allocations or a
measurement of peak memory. `--host-bytes` sets Native backing admission, not a
process RSS ceiling. Split GGUF, external assets, arbitrary decode chains,
and non-CPU comparisons are outside this harness.

## Tiny controls

On macOS arm64, with IDs `[1, 3]` then `[3]`, one CPU thread, context 32
and both tolerances `0.0002`:

| Same input to both engines | Packed-plan result | Prefill / cached-decode max absolute logit error |
| --- | --- | --- |
| TinyLlama `stories260K` float control | Dense; rejected before forward when the gate is enabled | 0.00000858 / 0.00000668 (passes without the gate) |
| TinyLlama `stories15M-q4_0` quantized control | 43 packed matmuls, 1 packed gather, 0 full dequantizations | 0.487 / 0.410 (fails, despite matching argmax) |

These are fixture variants of
[the pinned tinyllamas files](https://huggingface.co/ggml-org/models/tree/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas).
The originals explicitly declare invalid unsigned `padding_token_id` and
`seperator_token_id` values, which Native rejects. In copies, the two values
were set to existing token ID `2`; all weight bytes and tested token IDs were
unchanged. The resulting SHA-256s are
`06f4a130de04c04ff5e8b47481fea758ebdf07de889ab86e5791b4c87c7b6879` (float) and
`dc2d4cd330a981f32771633e580c2c04ebaab3fccd3e97302e622c00e129af04` (Q4_0).
The quantized differences are not diagnosed by this test.

## Matched Qwen4 GGUF timing

Use `scripts/benchmark_gguf_llama.py` for performance comparisons. It accepts
the first shard of a split GGUF and records the identity of every shard. Build
the Native probe with `--release`. For a same-device Metal comparison, configure
the reference with `-DLLAMA_PROBE_METAL=ON`, and use a machine on which both
runtimes can load the complete checkpoint and access the Metal device.

```sh
cargo build --locked --release -p onnx-genai-engine --no-default-features \
  --features native-backend --example native_checkpoint_probe
cmake -S scripts/gguf_llama_conformance -B /path/to/metal-llama-probe \
  -DLLAMA_CPP_SOURCE=/path/to/llama.cpp -DCMAKE_BUILD_TYPE=Release -DLLAMA_PROBE_METAL=ON
cmake --build /path/to/metal-llama-probe --target llama_checkpoint_probe

python3 scripts/benchmark_gguf_llama.py \
  --model /models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --native-probe target/release/examples/native_checkpoint_probe \
  --llama-probe /path/to/metal-llama-probe/llama_checkpoint_probe \
  --out /path/to/fresh-comparison \
  --host-bytes "$HOST_ALLOWANCE_BYTES" --context 128 --threads 4 --gpu-layers 999 \
  --atol "$LOGIT_ATOL" --rtol "$LOGIT_RTOL" \
  --native-env="NXRT_ML_DRIFT_BACKEND_LIBRARY=$DRIFT_METAL_BACKEND" \
  --native-arg=--plugin --native-arg="$DRIFT_PLUGIN" --native-arg=metal --native-arg=none \
  100 200 300
```

Set the Host backing allowance and choose logit tolerances before the run.
Drift uses `none` for its optional plugin arenas. The original GGUF mappings
and Host payloads still use the Engine’s governed Host authority. Supply three
explicit arena capacities in place of `none` for a plugin that provides them.
Use `--gpu-layers 0` and omit the Native plugin options for a CPU control. The
reference records requested offload and retains stderr for inspecting actual
placement. On virtual Metal devices, a full
layer-offload count can still coexist with CPU matrix multiplications. Run a
separate placement check with `GGML_SCHED_DEBUG=2` when the device lacks
expected capabilities. The Native probe writes the compiled graph and plugin
partitions. Check both before attributing a result
to GPU execution. Record the source revisions and build settings of the loaded
Drift libraries alongside the result directory. The standalone `llama_checkpoint_probe` accepts
`--ubatch-size N` to cap the physical prefill microbatch. Benchmark output
records the resolved `ubatch_size`, so comparisons can verify the batch setting.
Use `--kv-storage float16` on the benchmark driver to require F16 K/V on
both probes. For fixed sparse QSA, also pass
`--native-env=NXRT_DRIFT_FIXED_SPARSE_QSA=1` and use a context ceiling that
permits the intended prompt and decode lengths. The Native plan lists the
actual state tensor dtypes.

The driver alternates process order across pairs and excludes warmups from the
reported prefill and steady-state cached decode rates. Both probes use the same
raw prompt IDs and teacher-force the final prompt ID at every decode step.
Timing ends at synchronized host logits, before checking or writing the row.
Load time is separate. Prefill here measures the forward to host logits, so it
does not include tokenization, sampling, streaming, or request-level TTFT.
Peak RSS is the process high-water mark on macOS and Linux and does not include
a separate GPU memory measurement. Retain the full numerical comparison when
interpreting any speed ratio.
