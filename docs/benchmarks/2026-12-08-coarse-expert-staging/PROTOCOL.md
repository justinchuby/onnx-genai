# Foreign expert staging A/B protocol (declared before execution)

Compare the verified #3184 baseline (256 KiB staging preference) with the
candidate (shared 1 MiB optional foreign staging preference). The benchmark
source, plugin, Cargo profile/features and inputs must be identical. Candidate
benchmark artifact must be fresh=false and have a distinct executable hash;
source/library artifact provenance is retained. No allocator, quota, cache,
worker, routing or numerical algorithm changes belong in the candidate.

Eight build positions: baseline/candidate/candidate/baseline/candidate/baseline/
baseline/candidate. Each runs fresh cost/Cached CPU/MLX processes at rows 8/64,
hidden/intermediate 512/512, eligible experts [0,1,2], fixed clustered router,
serialized Routed source, no prime rows, changing X only. Paired arm rotation
0/0/1/1/0/0/1/1 is shared by each adjacent build pair. Cached MLX budget 8 MiB;
Cached CPU one byte. Trace-off processes use 20 measured ABA rounds; CPU uses
8 warmup ABA rounds, MLX 100. Require >=200 ms of measured warmup work in every
process. Both builds use the same warmup count for each arm. No reruns, exclusions
or favourable stopping. Hold the shared Darwin lock across qualification and
all positions. Snapshot host activity at both ends and hash binaries per child.

First Full-qualify each build/geometry/arm in separate processes against the
independent original oracle and actual policy/fragment fields. Numeric outputs,
source banks/model hashes and Host workspace owner/issuer checks must pass.
Native/external profiling is absent in timed processes. Native runtime, absent
ORT dylib and one requested Rayon/decode/BLAS thread in both builds.

Per geometry: CPU-control full process-median spread <=10% for each build/arm
and CPU/wall clock; every A/A repetition median ratio <=1.05; warmup >=200 ms;
no observed foreign build/inference at boundaries; readable reported AGX device
utilization <=5% before each child. Eight-row GPU arms are unchanged-path
controls and their paired medians must agree within 10% in both clocks before
attributing a 64-row effect. Boundary gauges do not prove GPU isolation.

For each MLX placement/clock, attribute a 64-row staging change only if all four
adjacent baseline/candidate contrasts have one sign and median magnitude exceeds
both builds' full process-median spreads and the largest A/A repeat difference.
A failed gate makes the affected comparison unqualified; smaller contrasts are
unresolved. Preserve every sample and control. The timer brackets synchronous
whole Session.run through Host output production, not pure quota/kernel time;
output destruction and oracle checks follow timing. No full-model throughput,
physical residency, selective paging, overlap or CUDA claim follows.
