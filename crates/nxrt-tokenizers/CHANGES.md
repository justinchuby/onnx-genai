# Maintained changes relative to tokenizers 0.23.2

- Use a distinct private workspace package identity without registry patching.
- Preserve original registry source/license archives and maintained-source hashes.
- Stage complete corresponding source into Cargo OUT_DIR for Python artifacts.
- Add actual Split/token-ID/UTF-8-offset controls for Unicode Lu/Ll categories, including titlecase and Other_Lowercase counterexamples; tokenizer production semantics are unchanged.

- Add immutable canonical TokenIdInventory of occupied original IDs, preserving sparse holes, aliases and high input-only IDs without allocating by maximum ID, with O(1) dense-prefix position lookup. Generation/output authority remains external to this membership.

- Keep downloaded/generated root `data/` as local test input only; exclude it from Cargo packages and corresponding-source staging/scans. Preserve the complete pinned original archive and the distinct `testdata/` source boundary.
