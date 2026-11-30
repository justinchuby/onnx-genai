# Stateful llama.cpp n-gram map oracle

`llama-ngram-map-oracle.json` contains 120 cases and 1,560 transitions from
unmodified `common/ngram-map.cpp` and `common/ngram-map.h` at
`918fe468dbaae80bcdaf975c1b368023f2578ead`. Each transition records the draft,
key/value statistics, sparse hash table and search cursors. Cases cover both
map-k and map-k4v, enabled/disabled hashing, minimum-hit thresholds, repeated
acceptance feedback, shrinking/repeated/empty histories and maximum configured
key/draft widths. Both strategies produce nonempty drafts in the fixture.

To reproduce it under the shared workload lock:

```sh
python3 scripts/generate_ngram_map_oracle.py \
  --upstream /path/to/pinned/llama.cpp \
  --json-include /path/to/include \
  --work-dir /path/to/new/external/oracle-run \
  --check
```

The include root must contain `nlohmann/json.hpp`. The generator checks the
upstream commit and both source hashes, compiles the original source with only
token-type/log/abort shims, and compares the generated fixture bytes. It retains
the copied source, driver, executable, compiler/run logs and hash proof in the
new external directory. Use a fresh directory for every run. Omit `--check`
only when deliberately regenerating the maintained fixture after review.

This fixture establishes algorithm transitions. It does not establish Native
inference, accepted-token accounting, session publication, cancellation,
allocation admission, HTTP compatibility or a passing Rust implementation.
Those behaviors need their own actual tests and execution receipts. The
upstream MIT notice is retained alongside the Rust port in
`crates/onnx-genai-engine/src/speculative/ngram_map/LICENSE.llama.cpp`.
