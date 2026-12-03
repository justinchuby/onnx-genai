# onnx-genai-symphonia-isomp4

Workspace-owned MPL-2.0 derivative of the published Symphonia ISO MP4 0.6.1
reader. Published core/common/metadata remain exact 0.6.1 packages. Only the
GenAI content probe identifies MP4 before constructing this reader with an explicit
packet-copy budget; global registration is unchanged.

The selected default Opus audio track admits complete nonfragmented files with
finite rational-clock edit lists (at most 4096 entries). Signed 16.16 media rates
include reverse playback and zero-rate dwell. Fractional source positions use
linear interpolation on the global 48 kHz output grid; integer unit-rate cuts
remain bit-exact. Movie/media clocks are distinct exact rational axes, so edit
and finite-repeat boundaries never accumulate per-segment rounding. Missing or
empty edit lists imply full valid media; a zero-duration media edit extends to
its media endpoint. One implicit empty/dwell duration resolves against the
finite movie endpoint; an underdetermined list fails with corrective context.
Movie time after a shorter track is silence. Repeat flag bit 0 loops the exact
edit period to the finite movie endpoint without expanding descriptors.
It converts big-endian dOps fields to canonical
little-endian OpusHead, validates supported channel routing, and produces one
raw-clock packet trim contract for a single media edit. General edit lists expose
an owned `OpusTimeline`; decode complete media once, validate EOF, then consume
the PCM backing through `render_interleaved`. Empty edits become silence;
repeats/backward cuts do not seek the decoder. Its explicit PCM ceiling admits
input Vec capacity plus output before allocation. Metadata, packet-copy and PCM
bounds are independent. The independent packet-copy quota is supplied
explicitly to `next_owned_packet`; its non-cloneable owner retains its permit
until the original packet backing drops. The 512 KiB Opus sample cap is a
separate format-profile bound, not a memory grant. Budgeted
`next_owned_packet` reads select only the default audio track and never allocate
unused payloads. Ordinary `FormatReader::next_packet` returns every track in
original-media-clock order, retaining upstream all-track semantics.
dOps preSkip remains informative: the edit,
not a second decoder header skip, owns full-file presentation. Only the final
sample may declare fewer frames than its raw TOC. Preprocessing still decodes
and charges raw packets, including discarded priming and padding.

Canonical CTTS retains at most 4096 compressed runs and compiles at most 8192
STTS/CTTS intersection spans; advertised sample counts never allocate per-sample
indices. Version 0 offsets are unsigned and version 1 offsets are signed; its
INT32_MIN non-output marker retains decoder priming without exposing those PCM
samples. Every packet is decoded in original decode order. Composition intervals
are looked up only after an edit maps the exact global output-grid position.
Negative composition time is excluded from the nonnegative output grid, not from
decoder history. Intervals ending at or before zero are invisible and cannot
make output ambiguous, even if they overlap each other. Reordered intervals are
supported; intervals overlapping at nonnegative presentation time reject before
output publication rather than choosing a source or mixing implicitly. Interpolation remains within a contiguous composition/decode
span and holds its final valid sample instead of leaking into another span.
At a disconnected/reordered boundary it does not blend into the following span;
at a gap boundary it does not fade into silence.

The declared mdhd media duration, actual composition start/end, and STTS decoded
duration are independent facts. An absent/empty edit list maps from 0 to the
declared media duration. Explicit edit media_time retains the original
composition coordinate, including a nonzero origin; a duration is never treated
as an absolute source endpoint. Gaps in this interval produce digital silence as
this runtime's explicit PCM policy: ISO BMFF leaves presentation with no mapped
sample unspecified. For nonzero composition offsets, unknown declared media duration rejects this
complete-file profile; absent or zero-offset CTTS retains the decoded-duration path.
Compressed-run limits and fallible bounded metadata allocations are independent
of the PCM peak ceiling and encoded packet-copy quota; aggregate container/codec
Host allocation accounting remains outside these per-request policies.

Fragmented/live movies and random-access pre-roll still reject actionably. Unselected
Opus timeline restrictions do not poison an existing legacy default audio track;
AAC/ALAC/other codecs keep the upstream packet/seek path. This is a bounded
waveform preprocessing profile, not full ISO BMFF/A/V playback.

UPSTREAM.json records the original revision, copied-file hashes and archive
SHA256. The exact original crate and license are packaged under upstream/;
CHANGES.md records local changes. build.rs stages corresponding maintained
source for Python/CLI wheels. verify_distribution.py validates source availability.
The tiny real FFmpeg stream-copy MP4 in tests/fixtures retains encoded CELT
packets; the workspace tests add independent full-channel libopus PCM references.

```sh
python3 crates/onnx-genai-symphonia-isomp4/verify_upstream.py
python3 -m unittest discover -s crates/onnx-genai-symphonia-isomp4/tests -p 'test_*.py'
cargo test -p onnx-genai-symphonia-isomp4
cargo test -p onnx-genai-preprocess --test audio_mp4_presentation
```

The affine PCM profile evaluates only global output-grid timestamps inside each
movie edit. Source validity is checked at actual sampled positions, including
media time zero; an unsampled exclusive endpoint is not a source read. For
nonrepeated affine segments, monotone first/last sample bounds prove the grid.
Repeated fractional periods validate each actual phase only after the output
PCM peak policy admits its finite size; an invalid later phase drops the private
result before publication. Implicit reverse edits stop at the first global-grid
timestamp past media time zero. An unresolved empty/dwell duration before such
an implicit reverse boundary is underdetermined and requires explicit durations.
This point-sampling/interpolation policy is not a claim of complete ISO BMFF or
QuickTime reverse-playback certification.
