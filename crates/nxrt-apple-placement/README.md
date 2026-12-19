# Apple placement for nxrt

This opt-in Apple Silicon adapter connects calibrated ANE regions and a Drift
host to the engine's `HostPlacement` contract. It owns the Apple deployment
file, device options, program sharing checks and binding to engine policies.

## Planning and replay

1. The [checkpoint probe](../nxrt-bench/examples/native_checkpoint_probe.rs)
   collects graph dependencies and provider estimates. It measures competing
   cuts under the requested workload before exporting a plan.
2. [Scheduler fleet policy](../nxrt-scheduler/src/fleet.rs) accepts ordered
   boundaries, resident bytes, estimated savings and a trial budget. Explicit
   cuts anchor the search. A caller with only aggregate estimates can opt into
   uniform sampling. Proposals alone never authorize a deployment.
3. `FleetPlan::validate` checks the Apple resource and sharing constraints.
   `FleetPlan::configure` translates assignments into engine policies.
   The Apple guard currently exports a primary cut and at most one shared
   shorter prefix.
4. `FixedPipeline::add_prefill_route` registers disjoint groups of measured
   lengths. A group shares one partition per worker. A missing length stays
   on the primary path, subject to the caller's admission policy. All routes
   use the caller's KV and append journal.

See the [ANE guide](../nxrt-ep-ane/README.md) for calibration and serving commands.
