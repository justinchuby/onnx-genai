# Runtime-hosted selection in authored workflows

A workflow can delegate selection to the runtime without delegating its decoder
or preprocessing graphs. This uses the existing `onnx-genai.token-policy@1.0`
component contract. A binding component consumes its explicit `logits` edge and
produces `token` and, when declared, `active`, `done`, and `accepted_len`. The
interpreter validates those input/output contracts and executes every other
node, state transition, effect and emit as authored. It does not recognize a
sampler by its graph shape or component name.

The standalone selector serves one request row. It accepts float32, float16 or
bfloat16 logits in a nonempty `[vocabulary]`, `[sequence, vocabulary]`, or `[1, sequence, vocabulary]`
value and selects from its final position. The graph must expose Host logits
and a package tokenizer for Rust grammar/reasoning processors. Device graphs
need an explicit, supported Host selection boundary; this path never silently
copies device logits or changes the selected backend. Batched policy contracts
and device-resident Rust processor execution remain separate capabilities.

The selector runs the canonical processor chain and selection/commit functions,
including token biases, grammar, reasoning budgets, sampling stages, UTF-8
publication and stopping. Its prompt history follows the interpreter's actual
binding precedence: an explicit `prompt_tokens` tensor wins over
`GenerateRequest.prompt`, otherwise a declared session continuation rejoins the
same history the graph receives. Conflicting prompt tensor authorities reject
before execution.

Decoded regex, Lark and JSON constraints preview the same contextual decoder as
publication. For example, a WordLevel sequence that publishes `world world`
must satisfy that spaced text; concatenating isolated `world` pieces is not a
valid substitute. Raw GBNF requires its separately proven lossless byte codec.
A contextual decoder without that contract rejects raw grammar before admission,
while decoded constraints remain supported.

Only components actually invoked by the declared control flow grant selection
authority. An unused binding cannot change graph-owned execution or advertise
Rust samplers. Every generated-token emit must derive from a delegated token
through authored SSA aliases; a graph-owned or mixed branch cannot bypass the
processor chain. Graph operators are opaque, even if a familiar operator might
look like an identity.

All fixed policies in one generation stream share one output vocabulary, covered
by the tokenizer's defined ID prefix. Extra input-only tokenizer IDs do not
enlarge that fixed model head. Conflicting fixed vocabularies reject before
admission. When all signatures are dynamic, the initial workspace covers the
defined prefix; an actual smaller row receives preparation for its own width,
and an uncovered width rejects after the real provider returns. A maximum-width
fingerprint is never reused for a smaller row. The emitted stream is also
checked against selected history before state/effects commit, so a bad dynamic
row or transformed/duplicated token output cannot publish or poison a retry.
The binding itself requires Host execution and a tokenizer even for default
greedy requests without masks; graph-owned profiles retain their own execution.

## Admission and publication

`PreparedWorkflowGeneration` owns the exact request, compiled processors,
publication decoder, first prepared processor workspace and staged tool
observer. Engine creates it before calling `on_admitted`. Invalid prefixes,
unsupported controls and preparation failures therefore do not release an SSE
first frame. Every preparation exit also returns scheduler admission.

Generic interpreted generation requires `publication_mode: commit_only` and
rejects a provisional-revision transport before admission. It publishes after
the whole semantic transaction commits. A buffered response and SSE replay describe the same committed tokens;
no speculative callback becomes externally visible. A graph or processor error
aborts the workflow's state/effect/output transaction and discards this turn's
processor/RNG history. A fresh turn receives a fresh grammar/reasoning cursor
and live-control authority. The direct Native decoder's committed streaming
quanta retain their separate existing contract.

The immutable tokenizer caches its known-ID prefix during load; request
admission does not clone vocabulary strings to rediscover that fact.
Processor numeric arrays use the execution owner's allocation scope. External
logit copies hold explicit capacity admissions until selection is finished.
These are payload budgets, not allocator metadata or total-RSS measurements.

## Candidate-tree and DFlash

Both specialized workflows retain their admitted transaction and real
proposer/verifier sessions. A valid exported proposal distribution `q` is the
one that actually sampled the proposal; a target mask never rewrites it after
sampling.

Candidate-tree greedy verification processes the declared target scores.
Stochastic verification uses the separately declared target probability output
`p`: authored calibrated distributions need not equal a guessed softmax of an
auxiliary greedy-score tensor. Its log weights enter the canonical requested
transforms. Proposal paths and acceptance/correction draws retain the existing
request RNG order. Each accepted node, residual correction or bonus advances
selection feedback and token/UTF-8 history once. Rejected branches never advance
them. A budget, grammar or stop can end the accepted path without erasing the
full target execution that already happened.

DFlash's actually selected anchor advances the same processor state before its
proposal is verified. Target rows after that anchor receive the canonical
transforms. Rejection compares transformed `p` with the original actual `q`,
then samples the normalized positive residual. Accepted drafts, correction and
bonus tokens advance the processor state; discarded drafts do not. Accepted
state is recomputed from the same retained physical baseline as before.

Both committed block traces expose `verification_rows`, read from the actual
successful target output before accepted-prefix replay. It is independent of
the number of accepted or emitted tokens. These traces do not turn uncovered
raw-workflow metrics into complete metrics: existing explicit incomplete
coverage remains in force.

## Graph-owned samplers

A graph that owns its sampler keeps that graph. Grammar/reasoning controls
without a hostable selection contract fail early with typed
`RuntimeSamplingUnavailable` reasons. Missing tokenizer and missing Host logits
boundaries are distinct from a graph-owned sampler. This refusal prevents a
false successful response; it does **not** complete grammar/reasoning support
for arbitrary graph-owned samplers. Such a profile must export its exact
selection boundary or a separately implemented constraint-input protocol.

Textual Regex/Lark constraints follow canonical decoded response content. A Lark
language whose compiled terminals reference model token IDs instead requires
actual token events: the plain, declared byte-decoder path retains those IDs and
special-token identity in the token matcher. Model references bind before
recognizer-only prefix/EOF cells are added, so those cells never gain model
identity and the byte recognizer does not impose its vocabulary size on model IDs. Invalid or incomplete UTF-8 vocabulary pieces, contextual Strip/Replace, or response
projection combined with model-token terminals needs a synchronized event/text
executor and is refused before admission; spelling a token is not a substitute
for consuming its identity. EOS keeps its real decoder semantics, including
ordinary terminal tokens that contribute response bytes.

## Acceptance definitions

The maintained tests use real ONNX graph execution and an independent ordinary
single-decoder ONNX oracle. They cover computed-media Native CPU and explicit
ORT reference selection, forbidden raw winners, budget 0/1 and live end, UTF-8
continuations, transaction rollback/control isolation, actual proposer rejection,
accepted-prefix history, and full physical verifier output rows. Public HTTP
cases insert real Neg→Neg media processing before the audio decoder so the
single-decoder direct-port shortcut cannot satisfy them.

Test definitions and source inventory are not execution receipts. A final
revision-bound receipt must bind the complete source snapshot, discovery,
nonignored named outcomes, commands and logs. Broader model/device profiles,
arbitrary graph-owned samplers, GPU processors and multirow policies remain
open.
