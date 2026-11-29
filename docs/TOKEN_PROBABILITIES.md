# Probability reporting and ownership

Probability requests keep their existing HTTP formats. Rust callers request
scores with `GenerateOptions::top_logprobs` and select `Model`, `Processed`, or
`Sampling` through `logprob_source`. Model scores precede processors; processed
scores follow processors; the effective greedy sampling distribution is a point
mass. The selected token remains available even when it is outside the requested
top-k alternatives.

`TokenLogprob` retains immutable, separately allocated primitive token-ID and
`f32` score arrays. The selected entry and alternatives belong to the Engine's
existing Host allocation domain. `token_id()`, `logprob()`, and `top().iter()`
read values without exposing a writable numeric allocation. Cloning a record,
streaming token, or finalized `GenerationLogprobs` shares the numeric owner. Its
capacity remains charged until the last owner drops, including after Engine
destruction. Numerical value equality ignores unused backing capacity.

The Rust API uses explicit allocation scopes for manually constructed numeric
records: `TokenLogprob::new(&scope, token_id, logprob, &alternatives)` is fallible.
Such a numeric record does not itself grant contextual alternative text. Normal
generation prepares that text at the shared decoder publication boundary and
checks the exact selected ID, ordered top IDs, position, and decoder origin
before exposing a finalized probability batch.

## Admission and execution

Host ranking and retained numerical output are admitted before processors or a
sampler can mutate the working RNG or invoke a foreign sampler. Failed partial
admission releases already acquired arrays. An uncommitted device RNG preview
remains uncommitted on refusal. Existing model-logit copy-on-write and sampler
workspace admission occur after this numerical preflight and retain their own
failure boundaries.

For a vocabulary of size N and requested top count k, ordinary numerical scoring
requests one `(N + 1)`-element ID scratch array and two
`min(k, N) + 2`-element output arrays, respectively IDs and scores. These are real
allocations, including spare output capacity used when the selected token must
be appended. The scratch allocation retires after scoring. Greedy `Sampling`
scores need two output slots and no vocabulary ranking allocation. Unlike the
former vocabulary-sized `Vec` truncated to top-k, each retained record keeps
only its admitted bounded output arrays.

These lengths describe requested primitive payloads. Raw model logits, a
copy-on-write replacement, processors, decoder text, output history and other
live owners require their own admission. The Native Host allocator or explicit
reference allocation domain supplies actual funding; no reservation is added a
second time to an already funded Native allocation. This is not an assertion
that allocator headers, record-handle vectors, transport JSON, parser metadata,
ORT internal heaps or process RSS are completely governed.

## Source-linked checks

The Engine controls cover partial-admission refund, shared clones, last-owner
release, point-mass and log-softmax values, and decoder-text provenance. Actual
Native generation also retains a numeric-only record after the Engine and text
capability are dropped; a full canonical quota still observes that owner and a
released final clone restores headroom. Native post-forward refusal cases check
logical/physical rollback and same-request seeded retry, while retaining the
older logits COW and Mirostat-specific refusal controls.

Fixture definitions and this document are not a final-revision execution receipt.
Server/HTTP, explicit ORT, installed artifacts and hardware configurations need
their corresponding revision-bound validation.
