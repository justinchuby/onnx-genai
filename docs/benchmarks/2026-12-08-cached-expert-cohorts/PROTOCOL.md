# Cached expert timing protocol (declared before execution)

One pinned release executable and resource-enabled MLX plugin from #3182.
Geometries: rows 8 and 64, hidden/intermediate 512/512, three experts. Only
expert 1 is eligible. Four arms: EstimatedCosts CPU/MLX and Cached CPU/MLX.
Cached MLX gets an explicit 8 MiB encoded-source budget; Cached CPU gets one
byte (zero complete experts). This is fixture forcing, not a fitted policy.
Use one requested Rayon/decode/BLAS thread, no profiler or native trace in timed
processes, native runtime and an absent ORT dylib. The same executable is hashed
before each child. Each geometry/arm first passes a fresh Full qualification
process against independent unfused A/B/A oracles and actual policy decisions.

Eight fresh processes per arm/geometry, 20 measured ABA rounds and 6 alternating
warmup calls per process. Each position includes all four arms. Rotate the order
by position modulo four and reverse positions 4..7, preserving every observation.
No reruns, outlier removal or early favourable stopping. Hold the shared stable
Darwin fcntl lock for qualification and the entire cohort. Record process CPU
snapshots and reported AGX utilization before/after each child. Commands are
hashed in snapshots; known foreign build/inference processes are classified.
These boundary snapshots cannot rule out transient activity inside the interval.

The timer brackets synchronous whole Session.run, including input binding,
workspace checkout, CPU/GPU work and Host output production. Output destruction
and numerical checks follow the timer. It is not GPU kernel time, pure quota
cost or full-model throughput. Report process CPU and wall separately. Cold
setup/first-call times are separate and not compared as disk/GPU cold starts.

Qualification gates before any performance attribution, for each geometry:
- Both CPU controls' full process-median range <=10% of median, for CPU and wall.
- A-first/A-last repetition medians agree within 5% in every process/arm.
- No observed foreign build/inference activity at either boundary.
- AGX reported device utilization <=5% before every child, with readable values;
  no claim that this undocumented boundary gauge proves GPU isolation.
- Every process passes original output and stable workspace issuer/owner checks.

For an attributed Cached-versus-transient MLX difference, all eight paired
process-median contrasts must have the same sign and their median magnitude
must exceed both MLX arms' full process-median spread and the largest observed
A/A repeat difference. A failed gate makes the complete geometry unqualified;
retain all diagnostic samples and do not report speedup or regression. Smaller
contrasts are unresolved. No physical residency, paging, overlap or default
placement-policy conclusion follows from these fixtures.
