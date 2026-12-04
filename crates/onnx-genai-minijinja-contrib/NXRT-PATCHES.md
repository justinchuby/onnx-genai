# Maintained minijinja-contrib package

`onnx-genai-minijinja-contrib` is a workspace-owned maintained package derived from the exact published `minijinja-contrib 3.1.0` archive under its unchanged Apache-2.0 license. Original authorship, source files and license remain intact. Its Rust library name remains `minijinja_contrib` for the existing third-party API surface; this is not a claim of an unchanged registry package.

Original archive SHA-256: `64b62a39daf92d02b89f7888ab57f08d15d22dab862e5c95353253f91e9344f0`. `UPSTREAM.json` binds every original member, metadata relocation, exact modified source and maintained manifest. `UPSTREAM-Cargo.toml`, `UPSTREAM-Cargo.source.toml`, `UPSTREAM-Cargo.lock` and `UPSTREAM-VCS.json` retain published metadata byte-for-byte without occupying Cargo's generated filenames. The source archive itself is retained in the review packet, not substituted for current source.

Contrib Rust source is byte-identical to the original archive. Only the maintained manifest identity and both normal/dev MiniJinja dependency edges change, selecting the canonical onnx-genai-minijinja package. This is necessary because pycompat exposes that package's actual Value/State types. No contrib feature or primitive-method implementation is expanded.

The default/optional feature tables and original runtime version constraints are preserved. Both packages use the workspace release version. Consumers use versioned maintained package identities, so a packaged release cannot silently revert to unpatched registry MiniJinja. There is no root [patch.crates-io] illusion.

Source preparation is not runtime/distribution validation. Required gates before publication: resolver-validated lock, exact type closure, primitive/macro/loop/callable non-execution controls, full renderer plus original upstream template suite, native limits, maintained-source differential lint and packaged archive/license/provenance checks. Register these two packages in the existing differential lint/release graph only after review; no generic framework is added here. Remove the maintained packages only when a published upstream version provides the exact capability and all consumers are updated together.

## Distribution and lint integration

The package now retains its exact original `.crate` in `upstream/` for the existing original-source differential compiler. `source_files` in UPSTREAM.json binds the complete original Rust archive inputs, independently from the patched-source hashes. The packaging-only `build.rs` stages this maintained source/license tree into Cargo OUT_DIR for Python notices; it emits only rerun tracking, never Rust cfg, link flags or runtime environment. The explicit managed Cargo build field is `build = "build.rs"`; inherited upstream `build = false` would prevent source staging and is not retained.

`verify_distribution.py` checks the pinned archive/member/license bytes, exact maintained code/packaging footprint, versioned dependency aliases, and real crate/sdist/wheel members. Workspace aliases and versioned publication order remain MiniJinja core, contrib, then ORT. The two explicit package identities join the existing closed differential-lint map; they are not a general vendor exemption.
