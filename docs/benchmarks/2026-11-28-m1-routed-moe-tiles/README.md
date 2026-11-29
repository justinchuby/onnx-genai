# CPU routed-MoE tile capacity experiment

This measures the complete CPU fused routed-MoE kernel with two different valid
workspace loans to **the same code revision**. It is not a before/after revision
comparison, whole-model token/s measurement, GPU result, or default ORT plugin
cold-start speedup.

Apple M1 Max, 10 logical CPUs, 32 GiB RAM, macOS arm64. The kernel is serial;
`RAYON_NUM_THREADS=4` was set but does not make these projections parallel.
Release optimization, codegen-units=1, native kernels, MLAS disabled. The exact
compiler, binary SHA256, runtime/test source SHA256, raw outputs and process CPU
times are in [results.json](results.json).

## Results

Median milliseconds per kernel call, with 20 sample means per arm. Each sample
averages five calls. Ratios are minimum-loan time divided by larger-loan time.

| Format | Workload | Minimum loan ms | Larger loan ms | Ratio |
|---|---|---:|---:|---:|
| gguf:q8_0 | repeated | 8.67463 | 3.25426 | 2.666x |
| gguf:q8_0 | unique | 1.86012 | 1.87566 | 0.992x |
| gguf:q8_0 | single | 1.23987 | 1.24045 | 1.000x |
| gguf:q4_k | repeated | 25.88406 | 8.74302 | 2.961x |
| gguf:q4_k | unique | 5.49500 | 5.49922 | 0.999x |
| gguf:q4_k | single | 3.67623 | 3.67350 | 1.001x |

The repeated case has seven tokens, three experts and top-k=2. All tokens pick
the same ordered experts. Both projections have hidden/intermediate width 512.
The minimum loan is 16,424 bytes; the larger valid loan is 278,576 bytes (rounded
for backing alignment). The kernel independently limits expansion to 256 KiB
beyond its original minimum and uses a tile of seven tokens here.

The unique control has three tokens, top-k=1, and different experts; its Q8_0
median cost increases by about 0.84%. Singleton cohorts use the original scalar
projection loop, but tile preparation still has a cost. Q4_K unique and both
single-token controls have overlapping sample ranges. The repeat-case benefit
is much larger than the same-arm variation in either process. These small
synthetic shapes do not predict end-to-end model throughput.

## Method and correctness

An exclusive advisory host lock was held across both benchmark processes and
release semantic tests. Each process warms both arms three times, then collects
ten pairs, alternating minimum/larger and larger/minimum order. Every arm checks
exact output bits against the minimum-loan result before timing and after each
sample. Both processes selected exactly one ignored benchmark test and passed.
Process CPU time excludes compilation: approximately 3.85 and 3.88 seconds.

The final release binary also passed all 15 routed-MoE semantic tests (one
profiling test ignored), including all packed formats and mixed affine/packed
banks, multi-block rows, rank ties, NaN/Inf masks/activations, strided/unaligned X,
partial tiles, source/output aliases, capacity caps and overflowing candidate
layouts. Existing single-token admission and error-before-source-read tests stay
in place. A governed retained lane alternates exact-minimum and larger loans
without any new warm issuer callbacks, retains the same owner and trims exactly.

Only the workspace loan size changes between timing arms. This does not prove
that a provider will lend extra capacity. Native execution exposes its retained
backing, and the plugin persistent lane now exposes its own complete backing.
Current CPU plugin step-scoped ORT scratch exposes only the requested minimum,
so it keeps the original scalar path. Preferred-capacity admission is separate
future work; this change issues no additional quota request to obtain a tile.

## Reproduction

Configure the normal repository Rust/ORT environment, then run the ignored
release test twice in a single exclusive profiling window. On this shared
Darwin host the agreed lock is `/tmp/onnx-genai-hostlock-darwin.flock`; do not
replace or remove its inode. Other hosts must use their agreed shared lock.
Compilation occurs before the kernel's internal timing samples.

```bash
RAYON_NUM_THREADS=4 python3 - <<'PYCODE'
import fcntl
import subprocess

command = [
    "cargo", "test", "--release", "-p", "onnx-runtime-ep-cpu", "--lib",
    "profile_routed_tile_capacity_ab", "--", "--ignored", "--nocapture",
    "--test-threads=1",
]
with open("/tmp/onnx-genai-hostlock-darwin.flock", "a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    for _ in range(2):
        subprocess.run(command, check=True, pass_fds=(lock.fileno(),))
PYCODE
```

For process-level CPU accounting, build once with `--no-run`, resolve the single
CPU lib-test executable from Cargo JSON artifacts, and launch that executable
directly, as this experiment did. No executable is committed in this report.
