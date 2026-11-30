# onnx-genai-symphonia-isomp4

Workspace-owned MPL-2.0 derivative of the published Symphonia ISO MP4 0.6.1
reader. Published core/common/metadata remain exact 0.6.1 packages. Only the
GenAI content probe identifies MP4 before constructing this reader with an explicit
packet-copy budget; global registration is unchanged.

The selected default Opus audio track admits complete nonfragmented files with
finite positive-duration unit-rate edits (at most 4096 entries). Movie/media timescale conversion
must be sample-exact at 48 kHz. It converts big-endian dOps fields to canonical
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

Implicit-duration/rate/dwell edits, composition offsets,
fragmented/live movies and random-access pre-roll reject actionably. Unselected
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
