# Pinned ngram-mod oracle

`llama-ngram-mod-oracle.json` records 20 cases and 84 transitions from llama.cpp
commit `918fe468dbaae80bcdaf975c1b368023f2578ead` (b12843). The generator checks
the actual source bytes against that Git object before compiling them. Source
and generated harness SHA-256 digests are recorded in the corpus.

```sh
python3 scripts/generate_ngram_mod_oracle.py \
  --upstream /path/to/llama.cpp \
  --output tests/fixtures/llama-ngram-mod-oracle.json
```

The harness compiles the original `common/ngram-mod.cpp` and verbatim extracts
of its parameter declaration and `common_speculative_impl_ngram_mod` class.
Only logging, the abstract speculative base, and unrelated graph/server types
are stubbed. Python transports inputs and records outputs; it does not predict
the algorithm's answers.

Every transition records the proposal, occupied table entries, last inserted
position, last draft length and low-acceptance streak. Cases cover deliberate
hash collisions, hash arithmetic, zero and inverted draft limits, key lengths
through 1024, the strict 32-token update threshold, short prompts, the exact
25-percent occupancy boundary, the five-round low-acceptance reset, and feedback
from another strategy. Range descriptors keep million-token occupancy cases
compact without reducing their actual input lengths.

The Rust core test compares all recorded fields. These traces establish the
single-sequence algorithm contract; they do not establish Native transaction,
HTTP, cancellation, device, multi-sequence sharing or performance acceptance.
The upstream MIT permission notice is retained under
`crates/onnx-genai-engine/src/speculative/ngram_map/LICENSE.llama.cpp`.
