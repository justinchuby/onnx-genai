# Changes from symphonia-format-ogg 0.6.1

- Workspace package identity/version, Rust 2024 formatting and source-availability packaging.
- Opus code-3 count reads all six bits, including legal 32–48 frame packets.
- A codec-declared initial-timestamp policy is used by first-page reading and
  metadata inspection. Opus validates RFC 7845 first-granule/pre-skip bounds and
  infers nonzero origins, including a single EOS page. Other mappings keep the
  original timing algorithm.
- Two equivalent demuxer guards use Rust 2024 let chains for current strict Clippy.
- Actual coded fixtures and independent PCM, timing, invalid-clock regressions.

Copied source remains MPL-2.0 with original file headers and license.
