# nxrt-bench

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Criterion and decode-gap benchmark harness for `nxrt` and native runtime throughput/latency measurement.
- Native checkpoint probes, offline placement experiments and replay of calibrated plans.

## Does not own
- Shipped runtime/library code.

## Dependency boundary
- Dev/benchmark-only crate; may depend on workspace crates to benchmark them, but no shipped crate may depend on it.
