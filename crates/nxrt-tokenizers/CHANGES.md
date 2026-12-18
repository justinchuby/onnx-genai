# Packaging changes relative to tokenizers 1.0.0

The upstream Rust sources are unchanged. The workspace supplies a private
package name, a release version, source staging and distribution verification.
The Unicode split regression uses the public 1.0 API. Generated data is local
test input and stays out of corresponding-source packages.

The private build only accepts local assets. It omits the optional Hub client
and keeps the upstream HTTP module in the source archive. Distribution checks
compare the entire src/ directory with the pinned crates.io release.
