# Native CPU implementation policy

The CPU EP owns its kernels and does not depend on MLAS. There is no optional
MLAS research feature or compatibility API. Keep independent numerical oracles,
actual dispatch observations, workspace ownership checks, and complete artifact
symbol checks when changing native implementations. Keep attribution for derived
algorithms. Performance conclusions require new controlled measurements.

See [current validation](CPU_MLAS_MIGRATION.md) and the
[historical absorption methodology](2026-12-03-ABSORBING_MLAS.md).
