# llama.cpp n-gram attribution

The Rust map-k/map-k4v implementation in this package is adapted from
`common/ngram-map.cpp` and `common/ngram-map.h` in
<https://github.com/ggml-org/llama.cpp>, commit
`918fe468dbaae80bcdaf975c1b368023f2578ead` (b12843).

The modulo-table proposer is adapted from `common/ngram-mod.cpp`,
`common/ngram-mod.h` and the `common_speculative_impl_ngram_mod` class in
`common/speculative.cpp` at the same commit. Its checked-in oracle is generated
by compiling the actual upstream table and an unmodified extraction of that
class with unrelated graph/server interfaces stubbed out.

The original copyright and MIT permission notice is retained verbatim in
`LICENSE.llama.cpp` in the source package and as `LICENSE` beside this notice
in binary distributions. The adaptation uses nxrt's governed primitive storage
and Native commit/checkpoint ownership.
