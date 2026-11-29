# Managed model packages

Start a model catalog with an operator-owned cache:

```sh
nxrt serve --model-cache-dir ./model-cache
```

The cache can also accompany a positional model, `--models-dir`, or
`--models-config`. Downloading and deleting files remain disabled without
`--model-cache-dir`. This option enables the llama-server `/models` management
protocol; it does not enable the separate `/v1/admin/*` API.

Managed downloads distinguish **executable nxrt packages** from **cache-only
GGUF artifact sets**. Packages declare an ONNX graph, metadata, tokenizer and
workflow through supported inference metadata, GenAI configuration or a recognized
model-package manifest. Their colon suffix remains an exact authored variant key.
Native packages may explicitly bind GGUF/SafeTensors weights with `graph_weights`.

Repositories without an executable package declaration can instead cache GGUF
files, select filename quants and manage sidecars as described below. A GGUF
artifact download never constructs a runtime `ModelSpec`: `GET /models` reports
`executable:false`, no invented architecture, and `POST /models/load` (including
lazy inference) returns an actionable 501 explaining the missing explicit ONNX
graph/tensor bindings. Bare GGUF graph import remains unimplemented. `/props`
advertises `gguf_artifact_set` separately from executable package formats.

## Hub files and server presets

Both server entry points accept the upstream source flags and environment names:

```sh
nxrt serve -hf organization/native-package --model-cache-dir ./model-cache
nxrt serve --hf-repo organization/gguf:Q4_K_M -hff weights/model-Q8_0-00002-of-00002.gguf --model-cache-dir ./model-cache
nxrt serve --models-preset ./models.ini --model-cache-dir ./model-cache
```

`-hf`/`-hfr` mean `--hf-repo` (`LLAMA_ARG_HF_REPO`); `-hff` means
`--hf-file` (`LLAMA_ARG_HF_FILE`). Supply single-dash options and values as
separate arguments: upstream does not accept `-hff=file.gguf`. Normalization is
restricted to the server argument surface and preserves argument values, other
subcommands, non-Unicode path arguments and `--` positional boundaries.

For an artifact repository, an explicit file selects its exact case-sensitive
relative path and overrides the repository's filename quant. Any selected GGUF
shard selects the complete validated shard set, including when the selected
anchor is not part one. Missing explicit paths fail without quant fallback.
An explicit non-GGUF file remains an opaque artifact with separately selected
optional sidecars. Exact file selectors have distinct stable managed keys (an
opaque digest of the typed repository, variant and exact file), so two presets can select different files from the same
repository/quant without overwriting each other. Their routing names remain the
INI section names. Repository, variant, revision and exact file path remain
structured manifest fields; the server never reconstructs them from that key.
File-managed keys have no colon, so the pinned INI quant-tag canonicalization
leaves them unchanged, including for repository names containing dots or dashes
and Unicode filenames.
Known cache/transfer keys from `GET /models` can be re-posted as `model` to resume
their stored selection, preserving omitted revision/sidecar policy. Unknown
opaque keys reject without network requests; no filename JSON field is added. `--no-mmproj`/`--no-mmproj-auto` disable automatic projector
selection; `--mmproj-auto` and `LLAMA_ARG_MMPROJ_AUTO` select that policy.
These flags do not remove assets from an authored executable package. An
authored package rejects `--hf-file`; use its exact manifest variant instead.

Root `preset.ini` takes priority over quant and explicit file selection, as in
pinned upstream `common/download.cpp`. Only that bounded configuration file is
downloaded. HTTP `POST /models` retains upstream's `model`, `revision` and
`sidecars` contract; it has no `hf_file` extension. Downloading a preset through
HTTP caches it without silently importing its sections into the running router.
A cached preset or opaque/GGUF file has `executable:false` and an actionable 501
load error. Single-model `-hf` downloads its source before binding HTTP and
loads only an actual executable package; an artifact-only source is retained
in the cache when this startup correctly refuses to execute it.

`--models-preset` (`LLAMA_ARG_MODELS_PRESET`) interprets a local INI file. Starting
with `-hf` against a preset repository interprets its pinned cached INI instead.
For example:

```ini
version = 1
[*]
backend = native
device = cpu
ctx-size = 2048
temp = 0.7

[assistant]
hf-repo = organization/native-package
load-on-startup = false
dedup-cache-models = true

[local]
model = models/exported-package
load-on-startup = true
```

An unloaded remote section is a typed declaration: catalog startup does not
resolve its Hub metadata, create a stage, reserve download credits or invent a
model path. First `/models/load` or inference resolves and downloads its source;
`load-on-startup=true` does that before the listener binds. Concurrent inference
loads share the managed transfer and serialize Engine construction afterwards.
The same routing name as the repository is supported without holding its Engine
load lock across publication. A weak manager connection avoids ownership cycles.
Failed/paused transfers remain visible and resumable at the original immutable
commit, including after restart. Admission preserves HTTP 429/409; network or
paused terminal failures remain actionable unavailable responses. Deleting an
incomplete transfer cancels its stage and refunds quota while retaining its
configured remote declaration, so a later load can resolve it again.

Option priority for propagated model controls is explicit CLI > named section
> cached/directory source fields > `[*]` > inherited environment. Source fields
remain independent: nonempty `hf-repo` takes precedence over `model`; explicitly
empty `hf-repo` clears it. Stored cached commit and exact-file provenance survive
layering until explicitly overridden. Upstream reserves router model/repository
source flags rather than copying them to every child; `hf-file` and projector
policy do propagate. Cached sources and future cache loads apply these typed
source overrides using their stored repository identity, never a path guessed
from the catalog name.
Clap's value source distinguishes a default from an explicit default-valued
argument or `false`; no value-equality heuristic is used. Global options also
cascade to cached and directory-discovered models. Paths are relative to the
server working directory, not the INI directory. Values are literal: quotes
are retained, commas are not lists, `#`/`;` begin comments even within quotes,
and multiline continuations are not shell syntax. Within a section header,
`#` and `;` are literal name characters; comments start only after its first
closing `]`. Trailing noncomment text after that bracket is rejected. Repeated keys keep the last
value; repeated sections replace that section. Source parsing is pinned to
upstream `918fe468`, bounded to 1 MiB and 4096 non-version assignments, with source/line
diagnostics. Named-section quant suffixes use upstream canonicalization without
rewriting an authored package's variant key. A normalized routing section can
inherit an existing uniquely matching catalog source; its original case-sensitive
authored variant remains the executable binding. Ambiguous inherited source
names diagnose rather than choose a variant.

Implemented INI options are model/HF sources, `load-on-startup`,
`dedup-cache-models`, backend/device selection, context caps, temperature/top-p/
top-k defaults (including explicit HTTP zero overriding a positive default), explicit Jinja source/file and `jinja=true`, including their
supported CLI aliases and environment-name spellings. Model context metadata
remains authoritative; excessive caps and per-decoder sampling on composed
workflows reject before Engine construction. An explicit template retains its
declared BOS/EOS tokens. Global inline and file-template text, model paths, and typed Hub
repository/revision/file sources share immutable backing across lazy declarations;
canonical local paths are resolved once per shared source and cache authority.
The existing 1 MiB input and 4096 non-version assignment limits remain unchanged;
header-only sections have no separate 4096-section cap, and their metadata grows
linearly with the bounded input. No resolved-catalog source-size ceiling is
imposed. Template files are read with the same 1 MiB bound only
when their model loads, so an unused declaration does not open its file. Unknown and unsupported options (including GPU-layer
placement, subprocess `stop-timeout` and a non-Jinja interpreter) are diagnosed
rather than ignored. Resolved option origins remain attached to the model
policy and appear in debug logs. Managed packages stay owned by registrations
and workers; preset aliases cannot turn cache paths into unowned configured
models. `dedup-cache-models=true` hides a duplicate cache row while retaining
its actual owner, and configured references prevent destructive asset cleanup.
This does not add bare GGUF graph import or execute tools in the server.

## Download, pause and resume

```http
POST /models
Content-Type: application/json

{"model":"organization/native-package","sidecars":[]}
```

An optional `revision` selects a Git branch, tag or commit; it defaults to
`main`. The server resolves that revision once, validates the complete sized
file plan, reserves cache capacity, persists the plan, and acknowledges with
`{"success":true}`. File transfer then runs in the background. Files are fetched
from that immutable commit; LFS files are checked against their SHA-256. Unsafe
paths, oversized responses, truncated files and mismatched ranges fail before
publication.

`GET /models` includes active transfers as `downloading` and paused or failed
transfers as `incomplete`. An incomplete model is not available for inference;
requests for it receive an actionable unavailable response. After publication,
`in_cache` and `can_remove` are true and `source` is `cache`. It can be loaded
with `POST /models/load` or through ordinary lazy inference when it is an
executable package. Cache-only GGUF entries remain downloadable/removable but
cannot become the default executable model.

Pause a running download with:

```http
POST /models/unload
Content-Type: application/json

{"model":"organization/native-package"}
```

Re-post the original `/models` request to resume. A paused or failed transfer
keeps its immutable plan and existing file prefixes, including across a server
restart. Resume uses HTTP Range when a prefix exists. If the source returns a
complete response instead, the server restarts that owned file; an inconsistent
`Content-Range` is rejected without appending to the prefix. To select a different
revision, delete the old entry first.

## Explicit package variants

```http
POST /models
Content-Type: application/json

{"model":"organization/native-package:Q4_K_M","sidecars":[]}
```

The suffix names the exact `manifest.json` variant key. No filename matching,
architecture inference, quantization conversion or fallback to a different
variant occurs. Named selectors use portable identifier characters (letters,
digits, `.`, `_`, `-`). A flat package rejects a named selector.

The server reads the package index at the resolved immutable commit, using the
same component and variant selection rules as local loading. Inline component
indexes and external `component.json` references are supported. The transfer
contains the index documents, the selected `variant_directory`, standard
`shared_assets/` content and explicitly mapped shared-asset roots. Unrelated
variant directories are excluded. Limits and reservations apply to this selected
transfer; each JSON index is bounded to 4 MiB and checked for exact size and any
LFS SHA-256 before planning. All remote file names are validated before index
requests, including unselected names.

The full selector is the model ID for progress, load, inference, resume and
deletion. Its separate variant and exact file-selector fields persist in cache-manifest **version 4**;
older cache versions are explicitly refused. Use a separate cache directory or a
compatible build to access an older cache; the server does not rewrite or delete
operator files to migrate it. Variants are independent cache entries, including
their shared payloads and quotas. Deleting one entry does not delete another.

For installed packages, `--models-config` accepts the same explicit selection:

```toml
[[models]]
id = "my-model"
path = "/models/native-package"
package_variant = "Q4_K_M"
```

The selected graph, workflow, metadata, tokenizer and serving templates use that
variant consistently. Shared tokenizer assets are supported, with variant-local
prompt assets taking precedence. A contradictory workflow tokenizer declaration
is rejected. Runtime loading validates every selected reference and canonical
path; an explicit full-package audit still checks all declared variants, even
ones that have not been installed.

## Progress and deletion

`GET /models/sse` emits the upstream `{model,event,data}` envelopes. Events
include `model_status`, `status_change`, `download_progress`,
`download_finished`, `download_failed`, `model_remove` and `models_reload`.
Progress uses actual per-file URL counters:

```json
{"model":"organization/native-package","event":"download_progress","data":{"progress":{"https://huggingface.co/organization/native-package/resolve/<commit>/model.onnx":{"done":4096,"total":8192}}}}
```

Every progress snapshot includes the complete file plan, so summing its file
totals gives the package total before later files start. Progress notifications
coalesce while a client is slow. A lagging subscriber
receives a reload signal and a current snapshot. A user-requested pause reports
`download_failed` with `data.stopped: true`; a transfer error retains its files
for retry.

```http
DELETE /models?model=organization%2Fnative-package
```

Deletion pauses any download, removes its persisted partials, or stops an
installed model's workers before removing its published files. An admitted
deletion finishes even if the requesting client disconnects. Operator-configured
model directories cannot be deleted through this API, and configuring a second
model path inside the managed cache is rejected. Interrupted publication and
deletion are recovered from the cache manifests on restart.

## Resource bounds

| Flag | Default | Bound |
| --- | --- | --- |
| `--model-cache-max-bytes` | 64 GiB | Published packages, incomplete reservations and manifests |
| `--model-cache-max-files` | 4096 | All planned package files, including manifests |
| `--model-cache-max-models` | 128 | Published and incomplete models |
| `--model-downloads` | 2 | Concurrent metadata resolutions and transfers |

All bounds are positive. Incomplete transfers reserve their entire planned
capacity, so concurrent downloads cannot overcommit the cache. One server owns
a cache directory at a time. Failed physical cleanup keeps its capacity charged;
repairing permissions and restarting retries the committed cleanup before
admitting new transfers.

## GGUF filename selection and sidecars

```http
POST /models
Content-Type: application/json

{"model":"organization/gguf-repository:Q4_K_M"}
```

For a cache-only GGUF repository, the suffix selects a case-insensitive whole
filename quant token. `F16` does not match `BF16`. Without a suffix the order is
`Q4_K_M`, `Q8_0`, then the first primary GGUF in the repository listing. An
explicit unmatched quant does not fall back to another primary quant. A requested
draft can resolve independently when no matching primary exists, as described
below. Primary selection excludes imatrix and sidecar basenames. Declared `00001-of-NNNNN`
shards must form a complete, unique, bounded sequence and are downloaded together.
These are file-selection rules from llama-server, not architecture inference or
weight conversion. Explicit package manifests take precedence over filename
selection, even if a variant key resembles a quant.

Omitting `sidecars` defaults to `["mmproj"]`; explicit `[]` selects none. Supported
names are `mmproj`, `mtp`, `dflash`, `eagle3`, and `dspark`; an unknown name is a
400 with the accepted names. Missing optional sidecars do not invalidate an
otherwise valid primary. Selection considers only the primary directory and its
ancestors, preferring the deepest directory, exact requested draft quant, then
closest quant bit count, then original listing order. Projectors follow the
primary quant; drafts follow the explicit requested quant. This does not enable
projector/draft execution for cache-only artifacts.

Draft-only requests follow the pinned [upstream planning contract](https://github.com/ggml-org/llama.cpp/blob/918fe468dbaae80bcdaf975c1b368023f2578ead/common/download.cpp#L861):
`{"model":"organization/draft-repo:Q8_0","sidecars":["mtp"]}` can cache a
repository containing only `mtp-Q8_0.gguf`, or one whose primary has a different
quant. The same rule covers `dflash`, `eagle3`, and `dspark`. With no primary,
only root-directory drafts participate in sibling selection; projectors are
skipped. A request that resolves neither a primary nor a requested draft rejects.
Draft-only roles remain non-executable and never construct a `ModelSpec`.

Reposting a cached GGUF ID augments its requested sidecars at the original
immutable commit and retains earlier sidecars. If the same repository/selector/revision
already covers every requested kind, POST succeeds immediately without acquiring
a download permit, reserving a second stage, copying payloads, contacting the Hub
or replacing a retained cache owner. This includes omitted/default `mmproj`,
explicit `[]`, and subsets of an already resolved selection. The typed manifest
persists covered kinds at that exact commit: cached requested files plus optional
kinds proven absent by the same bounded listing (including unrequested absent
kinds). Present but unrequested sidecar files are not covered. Absence is resolved
for the five protocol kinds against real repository paths, never guessed.
Deleting an existing sidecar invalidates that kind's coverage so requesting it
again can fetch it. New unresolved kinds still resolve normally and genuine new
payloads obey full staging peak quotas; Hub/source/hash failures are not converted
to idempotent success. The old publication stays on disk
until the replacement commits. Existing same-commit files are copied into a
fully admitted stage and verified by the normal transfer path, so augmentation
and a second quant do not fetch those payloads again. This implementation stores
independent copies and charges their actual bytes/files; it does **not** claim
physical disk deduplication. Temporary copies and transfer records also count
against peak cache limits, so augmentation can require spare byte/file/model
capacity. Repository metadata and safe-name work have independent bounded limits;
unselected GGUF payload bytes are excluded from the selected transfer quota.

`GET /models` exposes completed `sidecars` and transfer `incomplete_sidecars`.
Pause/restart retains the original full selection and partial prefixes. To change
revision, delete the cached ID first. Downloading a declared executable package
with explicit nonempty GGUF sidecars rejects; its authored assets remain governed
by the package manifest.

```http
DELETE /models?model=organization%2Fgguf-repository%3AQ4_K_M&sidecar=mmproj
```

Sidecar deletion removes that resolved immutable file selection from every
cached GGUF quant sharing the same repository/commit/path, while retaining all
primary files and unrelated sidecars. If a draft-only entry loses its last
remaining sidecar, the same durable transaction removes its catalog record and
owned directory instead of publishing an empty ready model. It disappears from
`GET /models`, subsequent load returns 404, and restart preserves that removal.
Removing one of several drafts retains the other roles; before removal any
nonempty draft-only entry still returns the cache-only 501 load diagnostic. A
model deletion removes only that model's independent copy; other cached quants keep their files. Sidecar deletion rejects
while an incomplete transfer references an affected repository/commit/file, or
while an affected cache owner is retained; finish/cancel/release those owners and
retry. Unrelated repository/commit/file transfers continue normally, including
HTTP payload/Range writes, pause/restart/resume and later publication. Operator-configured paths
and executable package assets cannot be selectively deleted.

Augmentation retains its fully admitted payload stage and directory replacement.
Sidecar deletion instead holds the affected registry owners exclusively and the
cache mutation lock, commits bounded old/new manifest metadata, then unlinks only
removed sidecars and atomically exchanges each retained model's manifest. It
copies no retained payload, keeps primary paths/bytes and Unix inodes, and reserves
no second model slot. Final draft-only removal still unpublishes and purges its
owned directory. Relevant active owners and same-source file transfers conflict;
unrelated transfer HTTP/Range writes continue and publication serializes with the
short cache mutation. Cleanup validates retained file names, sizes and immutable
hash metadata against the owned original plan without rereading large primaries.

Transaction journal version 3 records stage publications, final draft-only
removals and in-place manifest shrinks. The journal is the durable commit point;
startup finishes every recorded unlink/manifest exchange before advertising the
catalog. Missing already-unlinked sidecars, a partial replacement manifest, and an
already-exchanged manifest are recoverable states. Post-commit cleanup failure
requires repair/restart; the catalog and idempotent POST cannot claim completion
from stale pre-commit roles, even if the final directory-sync failure followed
journal removal.

Cleanup has an independent metadata policy: the aggregate raw old/new record
bytes and encoded journal each have an 8 MiB hard bound, and at most one additional
replacement manifest of at most 8 MiB exists while applying it. This metadata
scratch is separate from payload/model admission. These encoded/raw metadata
bounds do not describe process heap or inference workspace; those use separate
resource policies.
The committed manifest's actual bytes remain counted in cache usage. An oversized
shared transaction rejects before mutation; remove cached model entries to reduce
participants, or delete the model itself. Retained payload is never staged merely
to release disk space.

Tightening `--model-cache-max-models`, `--model-cache-max-files` or
`--model-cache-max-bytes` below existing owned usage does not prevent startup,
listing, zero-growth cache hits or cleanup. Existing records still obey the
independent bounded manifest/path/integrity rules. Cleanup participants are the
actual owned affected entries, not the new model-admission ceiling. New model or
sidecar payloads and actual pending-download resume remain refused until current
reservations fit the configured limits; ordinary augmentation still reserves its
true temporary peak. Recovery and cleanup occur before new admission, so a smaller
quota cannot strand committed deletion work.

If transfer registration rejects a retained cache owner after staging, the server
cancels that unregistered stage and refunds its credit before returning 409;
releasing the owner then permits same-process retry. A cleanup failure preserves
the durable stage/quota and explicitly directs repair and restart recovery. Managed names and regular files are checked before recovery removes
anything. Cache schema 4 persists purpose, roles, sidecar policy, exact file selection, immutable commit
and integrity metadata; older schemas reject explicitly without rewriting user
files. No migration shim or automatic graph import is provided.

Package classification and selection consume the same bounded, hash-checked
manifest probe and its admitted index-byte credit; they do not fetch or charge a
second copy just to recognize an executable package. When no explicit legacy
Native entry determines purpose, malformed manifest JSON is an actionable
`parse package index` error; it cannot silently become a GGUF filename fallback.
A valid unrelated application manifest still permits cache-only GGUF selection.
Legacy flat Native entry points retain their existing invalid/oversized unrelated
manifest behavior. Explicit variant-root tests
retain distinct selected roots and distinct synthetic Native graph outputs; an
independent-ID shared-root fixture does not stand in for that behavior.

Source-linked tests cover actual local Hub HTTP payload/progress, selection,
augmentation/restart, interrupted multi-directory commit, capacity and active
owner rejection, cache-only load errors, and retained Native executable package
controls. These definitions require fresh revision-bound execution; adding them
does not establish a passing receipt or broad model/browser/device acceptance.
