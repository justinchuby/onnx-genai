# Cold native arena capacity selection

This fixture validates explicit minimum/preferred arena capacities before graph
execution. The implementation reuses `CapacityRange` and the existing process
and authority books. Optional preferred admission never invokes pressure; only
the minimum may use the existing required admission policy. Native capacity
queries certify both rounded sizes. No native backing is created for a declined
preference.

A partial group whose preferences crowd out a later required minimum is dropped
before one all-minimum retry. Only typed pre-backing capacity refusal permits
that retry. Native creation, configuration and ownership errors do not replay.
Existing direct callers now pass explicit exact ranges; no old API remains.

## Evidence

The compressed logs retain the full results. `manifest.json` records their
uncompressed SHA-256 values, affected Rust sources, source tree, selected native
image and frozen test-binary hashes. The tests cover process and authority
refusal independently, absence of pressure callbacks for optional admission,
healthy retry, partial-group cleanup, ordinary native errors containing the word
“capacity”, argument validation, and the existing Session suite.

Three separately selected tests ran with actual Metal access under the shared
Darwin host lock:

- API arena fixture: declined preference, accepted preference, whole-group
  all-minimum reconstruction, required rejection, and an escaping MLX array
  retaining actual funded backing through final destruction.
- Engine warm generation: retained arenas reused across both generation requests.
- Engine recovery: a 20 MiB Host authority rejects three exact 8 MiB arenas;
  explicit 4 MiB minima with 16/8/8 MiB preferences then load and decode.
  Independent sessions and KV restoration keep their existing numerical checks.

These are bounded synthetic correctness and lifecycle fixtures, not a full-model
performance experiment. They do not establish a global GPU/RSS ceiling, selective
paging or asynchronous overlap. No dispatch-time capacity request was added.

## Reproduction

The package checks used Rust 1.100.1, offline locked dependencies, release mode,
two build jobs, no incremental compilation and release debug info disabled:

```sh
cargo +1.100.1 test -p onnx-runtime-memory-governor --lib --release --locked --offline
cargo +1.100.1 test -p onnx-runtime-ep-api --lib --release --locked --offline
cargo +1.100.1 test -p onnx-runtime-session --lib --release --locked --offline
cargo +1.100.1 test -p onnx-genai-engine --lib native_decode_device::tests --release --locked --offline
cargo +1.100.1 test -p onnx-genai-engine --example native_checkpoint_probe arena_capacity_tests --release --locked --offline
cargo +1.100.1 check -p onnx-genai-engine -p onnx-runtime-session --tests --examples --benches --release --locked --offline
cargo +1.100.1 clippy -p onnx-runtime-memory-governor -p onnx-runtime-ep-api -p onnx-runtime-session -p onnx-genai-engine --no-deps --lib --tests --examples --release --locked --offline -- -D warnings
```

For the exact
hardware tests, set `NXRT_MLX_PLUGIN_PATH` to a resource-enabled MLX plugin and run
the fully qualified names and arguments in `gpu_receipt.tests`. Device access is
required; a sandbox that cannot enumerate Metal is insufficient. The selected
plugin is upstream MLX #190; this change does not require a new native arena ABI.

`native_checkpoint_probe` accepts decimal exact arena bytes or `MIN:PREFERRED`
for each of the three explicit Host arena arguments. The minimum must be
positive and adequate for the workload; sizing is caller policy.
