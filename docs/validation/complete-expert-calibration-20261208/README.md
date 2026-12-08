# Explicit eligible expert sets: CPU/MLX qualification

2026-12-08 on Apple M1 Max (32 GiB), macOS 27.0.1. Native execution, absent ORT
dylib, one requested Rayon/decode/BLAS thread, shared Darwin fcntl lock inode
366497966. This qualification changes no runtime policy or resource API.

The calibration CLI accepts `--eligible-experts ID,ID,...`, default `[1]`, with
nonempty strictly ascending source IDs. Range is checked against the actual
fixture bank. Every active group's rows are checked against independent TopK
oracle populations, rather than an expert-1 constant. Full group decisions and
completed fragments must agree with the declared eligible set and CPU/MLX arm.
Metadata uses `eligible_experts` and per-variant `route_populations`; the old
singular `eligible_expert` field is removed without an alias.

Ten positive processes passed, totaling 192 oracle-checked Runs / 556 group
decisions: default CPU/MLX and Cached default; complete `[0,1,2]` CPU/MLX cost
and Cached arms at 64 rows, 512/512; subset `[0,2]`; inactive `[2]` on a dense
current route with zero eligible rows (its three ordinary clustered warmup
Runs legitimately activate expert 2); and complete Cached MLX 128→64 row rebinding.
Fixed-route variants change X only. All original nonzero independent unfused
A/B/A output, source-bank and workspace checks remain in force.

Six intended refusals passed: empty, duplicate, descending, nonnumeric and
out-of-range sets, plus a 1 MiB Cached GPU budget that fits one complete expert
but cannot place the whole active set. The last case must fail Full target
qualification even though mixed CPU/GPU arithmetic can return correct values.
No success JSON is published for any refusal; the actual errors are retained.

The fresh=false release artifact, its exact source and zero-context source
patch (`git apply --unidiff-zero`) accompany all raw host/native traces and
stdout/stderr. Binary SHA256:
`3766619907ddf50222e4a2b48eb16cf51911935046a3abb29f89eaee54927467`.
Plugin SHA256:
`db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`.
Strict benchmark Clippy, rustfmt, diff checks and `python3 verify.py` passed.

Every result is qualification-only: latency and transition sample arrays are
empty. This proves actual target decisions and original arithmetic; it is not
cache-hit, physical-residency, paging, overlap or full-model performance proof.
No CUDA hardware was used. The separate complete-set cohort uses the same
verified binary and its own predeclared trace-off protocol.
