# Complete eligible-set timing protocol (declared before execution)

Reuse the #3183 four-arm/eight-position method with one new verified executable.
All three source experts (0,1,2) are eligible; independent Full TopK populations
and per-fragment decisions must prove every active expert targets MLX in GPU
arms. CPU arms explicitly force CPU. Geometry rows 8/64, hidden/intermediate
512/512. Cached MLX budget 8 MiB, Cached CPU budget one byte. Use the existing
funded-window serialized Routed source, no prime rows, fixed clustered router
and changing X only. This differs from #3183's source form, eligible subset and
alternating route; do not interpret cross-study absolute timing as a speedup.

Eight fresh processes per arm/geometry, 20 measured ABA rounds, six warmup ABA
rounds per process plus the existing cold settling sequence. Four arms per
position; rotate by position modulo four and reverse positions 4..7. No reruns,
outlier removal or favourable stopping. All numerical checks, original source
bank/model identity, Host workspace owner and issuer stability must pass.
First run independent Full qualifications for all eight geometry/arm pairs.
Hold the shared stable Darwin fcntl lock across qualification and all timings.
Hash the verified executable/plugin before each child; record host CPU/process
and reported AGX utilization snapshots at both boundaries. One requested
Rayon/decode/BLAS thread, native runtime, absent ORT dylib. Profiling/native
trace is absent in every timed process; separate Full qualification owns traces.

The clock covers synchronous whole Session.run through Host output production;
output destruction and oracle checks follow it. This is not pure quota cost,
GPU kernel time or full-model decoding. Keep cold setup/first call separate.
Report CPU and wall clocks independently. Every observation is retained.

For each geometry, require CPU controls' full process-median range <=10% of
median (both clocks), A-first/A-last repeat medians within 5% in every process,
no known foreign build/inference process at either boundary, and readable AGX
reported utilization <=5% before every child. The undocumented boundary gauge
does not establish GPU isolation. Boundary snapshots miss transient activity.
A failed gate makes the complete geometry unqualified.

Attribute a Cached-versus-transient MLX contrast only if all eight paired
process-median contrasts share one sign and median magnitude exceeds both MLX
arms' full process-median spreads and the largest A/A repeat difference.
Otherwise report unresolved. No default policy, physical residency, paging,
asynchronous overlap or CUDA conclusion follows from this fixture study.
