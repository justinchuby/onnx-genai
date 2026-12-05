# Third-party source notices

The Rust dependency graph and exact package checksums are recorded in
`Cargo.lock`. Licenses of dependencies remain their own; the repository's MIT
license does not replace them.

## Symphonia Opus

The admitted Ogg/WebM/MP4 Opus decoder uses the unmodified published `symphonia-opus` **0.1.3**
package under the **Mozilla Public License 2.0**. It is a pure-Rust dependency
with no bundled C library or external decoding executable.

- Complete corresponding source, including original notices and license:
  <https://crates.io/api/v1/crates/symphonia-opus/0.1.3/download>
- Upstream repository: <https://github.com/jiztastamablastamarang/symphonia-opus>
- MPL 2.0: <https://www.mozilla.org/en-US/MPL/2.0/>
- Package SHA-256: `5af6bc6d58f41f4f5107f0b58c2f128fd24531b104bc3ef13e1e50785994c63c`

Binary redistributors must retain this source-availability notice and the
dependency's applicable notices. Changes to covered source files, if made in
future distributions, must also be made available under MPL 2.0. The runtime's
separate integration module uses the dependency's public API; it does not copy
the decoder implementation or alter its license.

Symphonia 0.6.1 and its selected codec/container packages are also MPL-2.0;
their exact versions, source URLs and checksums are available through the
`Cargo.lock` crates.io package records and <https://github.com/pdeljanov/Symphonia>.

## Maintained Matroska reader

`onnx-genai-symphonia-mkv` is a maintained **MPL-2.0** format-only derivative of
`symphonia-format-mkv` 0.6.1, copyright 2019–2026 The Project Symphonia Developers.
Original file headers and LICENSE remain in `crates/onnx-genai-symphonia-mkv`.
Its exact upstream source archive is included in the package under `upstream/`,
SHA-256 `d015c5c0558864665894b3f4cbd95e10abb01b9c868e751c72670f326a56360e`;
`UPSTREAM.json` records copied-file hashes and revision. `CHANGES.md` identifies
local modifications, and all modified covered source is distributed in the crate.

- Original archive: <https://crates.io/api/v1/crates/symphonia-format-mkv/0.6.1/download>
- Corresponding maintained source: <https://github.com/justinchuby/onnx-genai/tree/main/crates/onnx-genai-symphonia-mkv>

Binary redistributors must preserve these notices and make the covered maintained
source available under MPL-2.0, including their changes to covered source files.
The repository's MIT license does not replace the reader's MPL-2.0 license.

GenAI Python and CLI wheels carry this notice and the reader's complete maintained
covered source under `<python-package>/_third_party/onnx-genai-symphonia-mkv-<version>/`.
That versioned snapshot includes the license, original source archive/provenance,
change notes and build script. Source distributions carry the canonical reader
crate, including an identical `NOTICE.md`; wheel staging never maintains a second
copy of the reader source. The bundled snapshot identifies the exact covered
source used by that artifact; the repository URL above is additional discovery.

## Maintained Symphonia Ogg reader

`onnx-genai-symphonia-ogg` is a maintained MPL-2.0 derivative of the published
`symphonia-format-ogg` 0.6.1 source. It corrects Opus code-3 packet timing and
RFC 7845 initial granule presentation. Original file notices and license are
retained, and the exact archive and copied-file hashes accompany the source.

- Original archive: <https://crates.io/api/v1/crates/symphonia-format-ogg/0.6.1/download>
- Corresponding maintained source: <https://github.com/justinchuby/onnx-genai/tree/main/crates/onnx-genai-symphonia-ogg>

GenAI Python/CLI wheels carry its full corresponding covered source, original
archive, license and change notes under
`<python-package>/_third_party/onnx-genai-symphonia-ogg-<version>/`. Source
distributions carry the canonical crate. Binary redistributors must preserve
these notices and make their modified covered files available under MPL-2.0.

## Maintained Symphonia ISO MP4 reader

`onnx-genai-symphonia-isomp4` is a maintained MPL-2.0 derivative of
`symphonia-format-isomp4` 0.6.1, copyright 2019–2026 The Project Symphonia Developers.
It canonicalizes dOps identification fields and supplies bounded sample-exact
finite unit-rate Opus edit presentation. Original headers/license remain intact.
The exact upstream archive, SHA-256
`0e681a70e1870d34e02abf1dbc51e4267c3f1827801474e8870be8c689fc4dc3`,
copied-file provenance and local change notes accompany the maintained source.

- Original archive: <https://crates.io/api/v1/crates/symphonia-format-isomp4/0.6.1/download>
- Corresponding maintained source: <https://github.com/justinchuby/onnx-genai/tree/main/crates/onnx-genai-symphonia-isomp4>

GenAI Python/CLI wheels carry its full corresponding covered source, original
archive, license and change notes under
`<python-package>/_third_party/onnx-genai-symphonia-isomp4-<version>/`. Source
distributions carry the canonical crate. Binary redistributors must retain these
notices and make their modified covered files available under MPL-2.0.

## Maintained contextual Regex execution

`onnx-genai-fancy-regex` contains modified `fancy-regex` 0.17.0 source,
Copyright 2016 The Fancy Regex Authors, under MIT. The original copyright
and permission text is retained in `crates/onnx-genai-fancy-regex/LICENSE`.

- Original archive: <https://crates.io/api/v1/crates/fancy-regex/0.17.0/download>
- Archive SHA256: `72cf461f865c862bb7dc573f643dd6a2b6842f7c30b07882b56bd148cc2761b8`
- Maintained source: <https://github.com/justinchuby/onnx-genai/tree/main/crates/onnx-genai-fancy-regex>

The maintained matcher adds request-owned execution/allocation accounting and
cancellation checks. Its change ledger and resource boundaries accompany the
maintained source. Python wheels stage the build-source snapshot, license and
original archive under `<python-package>/_third_party/onnx-genai-fancy-regex-<version>/`.
This source staging is a project reproducibility policy; MIT does not impose
the corresponding-source requirements of the independent MPL audio readers.


The maintained Fancy Regex package also embeds the exact Unicode simple-fold
table from `regex-syntax` 0.8.11 (Unicode 16.0.0). Its original registry archive
(SHA256 `d6f6ff9a378485b298a5286656da665ba74413d36db0979633275d2e708145d4`),
both supplied MIT/Apache-2.0 license files, and original/maintained source mapping
are included in the maintained matcher source staging. This is independent of
the MPL audio reader notices and of any static compiler/RSS coverage claim.


## Maintained Regex program and tokenizer representation

The private `onnx-genai-regex-automata` package is maintained from
`regex-automata` 0.4.16 under MIT/Apache-2.0. Its exact original registry
archive SHA256 is `8fcfdb36bda0c880c5931cdc7a2bcdc8ba4556847b9d912bca70bc94708711ad`.
The additional unchanged upstream test fixtures and Unicode data license are
from regex commit `40e98238fff903f3e1ec95bbdb487185dd60504a`; both origins
and their complete hashes accompany the source. The representation changes
expose actual immutable requested layouts and explicit caller-owned caches.
They do not establish a static compiler peak or process RSS bound.

The private `onnx-genai-tokenizers` package is maintained from Hugging Face
`tokenizers` 0.23.2 under Apache-2.0, original registry archive SHA256
`7afbf6e88718afcc138bad01d6ccc3051dbbc3b2ce9793d8b8a3aeb610969cfc`.
Its Replace accessor borrows the actual compiled program; fallible normalization
preserves original typed matcher failures. `onnx-genai-toktrie-hf-tokenizers`
is maintained from `toktrie_hf_tokenizers` 1.9.1 under MIT, original archive
SHA256 `85f28cf347c69f33cf394747720896be7685e332971e92cabe65f9b5c97f5c20`.
It uses the same private tokenizer type and propagates normalization failures.
Independent registry test oracles are not redirected to these packages.

Each package retains its original archive, license files, maintained source,
provenance ledger and change record under its own crate directory and Python
wheel `<python-package>/_third_party/<package>-<version>/` source staging.
This reproducibility policy does not change the independent MPL reader terms.
The embedded regex-syntax simple-fold table additionally retains the unchanged
Unicode data license explicitly in the maintained Fancy Regex source bundle.

## Native CPU algorithms derived from MLAS

Some native Rust CPU kernels incorporate algorithms from Microsoft's MLAS
library in ONNX Runtime. Their source attribution and the original MIT license
remain in [MLAS_LICENSE](crates/onnx-runtime-ep-cpu/MLAS_LICENSE). The vendored
library and its build bindings are no longer workspace dependencies.
