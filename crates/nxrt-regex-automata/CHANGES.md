# Maintained changes relative to regex-automata 0.4.16

- Use a distinct private workspace package identity without registry patching.
- Preserve original registry source/license archives and maintained-source hashes.
- Stage complete corresponding source into Cargo OUT_DIR for Python artifacts.
- Compile backtrace-only retained-allocation frame storage only on supported
  platforms; keep payload/layout/refund assertions active on Windows too.

The maintained provider uses the exact `rustfmt.toml` from the pinned regex VCS archive (`40e98238fff903f3e1ec95bbdb487185dd60504a`, SHA-256 `1ca600239a27401c4a43f363cf3f38183a212affc1f31bff3ae93234bbaec228`). This restores upstream formatting on the maintained production source. Differential lint comparisons compile original archive bytes without formatting or syntax normalization; compiler unit provenance is recorded separately.
