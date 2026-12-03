# Executable audio preprocessing

`audio-preprocess@2` executes the package's ordered transform program. Every
transform produces a processor-local value. `inputs: [name]` selects an earlier
value; omitted `inputs` selects the immediately preceding transform. `decode`
reads the adapter's encoded bytes and omits `inputs`. Named outputs select their
exact `source`; their `content` and `dtype` validate that source rather than
choosing another value at runtime. Duplicate producers, dangling inputs and
incompatible output roles/types fail during compilation.

For example, a pure-waveform program can normalize each decoded clip and then
pad the batch to its longest row:

```yaml
transforms:
  - op: decode
    outputs: [decoded]
  - op: resample
    sample_rate: 16000
    outputs: [samples]
  - op: zero_mean_unit_variance
    epsilon: 1.0e-7
    outputs: [normalized]
  - op: pad
    mode: right
    pad_value: 0.0
    outputs: [padded]
  - op: emit_validity_mask
    inputs: [padded]
    outputs: [mask]
  - op: emit_valid_samples
    inputs: [padded]
    outputs: [length]
outputs:
  - {name: waveform, source: padded, content: waveform, dtype: float32}
  - {name: mask, source: mask, content: validity_mask, dtype: int64}
  - {name: length, source: length, content: valid_samples, dtype: int64}
```

Workflow packages additionally declare the tensor contracts and component ports
for these outputs. Version 2 binds component-local output names and permits
repeated invocations; version 1 binds workflow values and admits one invocation.
The same executable program semantics apply to both.

## Waveforms and validity

`decode` accepts [supported encoded audio](#encoded-audio-formats) by content and averages channels to mono.
Decoding runs in portable Rust without external binaries, preserving the
source sample rate and applying declared codec delay/padding metadata. Invalid
packets and changing rate/channel layouts fail with context. An explicit
`downmix` therefore supports `channels: 1`; multichannel waveform outputs
are not yet implemented. `resample` changes the rate at its declared position in the program.
`rescale` multiplies samples by the declared finite scale.
`zero_mean_unit_variance` (also selected by `normalize` with that mode) uses the
valid samples' population variance plus a positive finite epsilon. Existing
padding values are retained instead of being treated as real samples.

`pad` supports `right` and `left`, with any finite fill value. Its optional target
pads short rows without truncating long rows; omitting the target pads to the
batch maximum. `fixed_window` requires a target and both pads and truncates.
`trim` truncates at a declared right boundary without extending short rows.
Sample validity follows these operations. `emit_valid_samples` and
`emit_sample_lengths` publish the surviving real sample count, and
`emit_validity_mask` publishes a batch-aligned int64 mask. Ragged published
waveform/feature/mask rows fail with padding guidance.

## Input windows

`AudioProgram::maximum_input_samples(source_rate)` derives the largest source
clip whose valid samples survive every published path's `trim`/`fixed_window`.
It uses execution's integer resampling lengths and valid intervals, including
multiple resamplers and left/right padding. Trimming padding does not count as
losing real audio. An unpublished branch does not constrain the window. `None`
means no live clipping bound was declared; a caller must choose its own segment
allowance instead of assuming a model-specific duration. Zero source rate and
windows too small to preserve one source sample fail with guidance.

The CLI uses this proof for both file and live transcription after resolving the
recording's actual source rate. Serving encoded audio binds the compiled program,
not a guessed rank-3 mel output or a fixed hop/rate formula.

## Linear spectrograms

`spectrogram` consumes its named waveform and publishes a float32 tensor with
default shape `[batch, n_fft / 2 + 1, floor(samples / hop_length)]`, in frequency-major
order. Declare `mode: power` or `mode: magnitude`, and `window: hann`,
`window: hamming`, `window: hann_symmetric`, `window: hamming_symmetric` or
`window: rectangular`. Both selectors are required; unknown
or missing selectors fail at compilation. Also author positive `n_fft` (at least
2), `hop_length` and `win_length` (at most `n_fft`).

All windows occupy the centered `win_length` positions of the FFT input,
with zero coefficients outside that interval. For `win_length > 1` and
`0 <= j < win_length`, their
explicit coefficient contracts are:

| Selector | Coefficient |
| --- | --- |
| `hann` | `0.5 - 0.5 cos(2πj / win_length)` |
| `hamming` | `0.54 - 0.46 cos(2πj / win_length)` |
| `rectangular` | `1` |

The existing `hann` and `hamming` selectors remain periodic, with denominator
`win_length` in the cosine. Their `_symmetric` variants use `win_length - 1`
instead; the function coefficients stay the same. Every length-one window is
the unit window `[1]`, for both sampling conventions, matching the explicit
[PyTorch singleton definition](https://docs.pytorch.org/docs/2.15/generated/torch.hann_window.html).
This corrects the earlier prerelease periodic-singleton values (zero/`0.08`);
periodic coefficients for lengths above one remain unchanged. The upstream C++
helper's literal length-one formula differs; no singleton bit-parity with that
helper is claimed. Window sampling and placement in
the FFT are independent: shortening a symmetric window does not change the FFT
length or turn the zero padding into reflection. Sample boundaries default to
centered reflection, the forward FFT is unnormalized, and only its nonnegative
frequency bins are emitted without doubling. Power is `re² + im²`; magnitude is
`hypot(re, im)` directly, preserving representable finite magnitudes when squaring
would overflow. A nonfinite projected value still fails with rescaling guidance.
Complex and uncentered analyses have no operation/selector in this contract.
Odd FFT lengths and windows shorter than the FFT are supported.

The analysis rate comes from `sample_rate` or a preceding declared `resample`.
It must match the input rate; the operation does not implicitly resample.
`audio_features`/`features` outputs select the resulting matrix. The spectrum
retains its own valid-frame interval for `emit_valid_frames` and
`emit_validity_mask`, including padding and clipping on the selected branch.
An unpadded ragged batch fails with padding guidance. `whisper_log_mel`
normalization requires a `log_mel` source and rejects a linear spectrum.
The FFT implementation and typed window-function/sampling contract are shared
with log-mel, without materializing a full intermediate spectrum. Window choice
does not change its power projection, mel scale or normalization recipe.

```yaml
- {op: decode, outputs: [decoded]}
- {op: resample, sample_rate: 16000, outputs: [samples]}
- op: spectrogram
  mode: power
  window: hann
  n_fft: 512
  hop_length: 160
  win_length: 400
  outputs: [power]
- {op: emit_valid_frames, inputs: [power], outputs: [frames]}
```

## Log-mel and normalization

`log_mel` consumes its named waveform, using the declared mel count, sample rate,
FFT size, hop, window length and the same explicit `window` selectors as linear
spectra. An omitted log-mel window remains periodic `hann`, including the
`LogMelExtractor::new` convenience API. A public `LogMelConfig` explicitly carries
an `AnalysisWindow` with independent `WindowFunction` and `WindowSampling`.
It does **not** implicitly resample:
its analysis rate must match the input; insert `resample` explicitly when needed.
A preceding `resample` supplies the rate if the analysis transform omits it.
The default geometry uses centered reflection and `floor(samples / hop_length)`
frames; `center_padding` and `frame_count` select the alternatives below. Slaney
filters produce raw log-mel energy, with base ten as the default. To apply dynamic-range clipping
and the established `(log_energy + 4) / 4` scaling, declare a separate
`normalize` transform with `mode: whisper_log_mel`. Earlier raw outputs remain
available even after normalization, so branches retain their own values.

`emit_valid_frames` reads the selected mel value's frame validity. When its input
is a waveform it requires an explicit `hop_length`, avoiding an inferred hop from
another branch. Frame validity maps the surviving sample interval to hop bins,
clamped to the emitted frame count; empty real intervals have zero valid frames.
Sample and frame length output roles are checked as different units.

The public `LogMelExtractor::extract`, `extract_padded` and `extract_fixed_frames`
APIs return normalized features; `extract_log` returns raw log-mel energy;
the executable program applies only the transforms it actually declares.
Unsupported operations fail explicitly instead of being accepted as no-ops.

`preemphasis` applies the lag-one waveform filter
`y[n] = x[n] - coefficient * x[n-1]`. Supply a finite float32 `coefficient` in
metadata. Negative values and values above one are accepted when their output
remains finite. `mode: zero_history` preserves the first real sample and is the
default; `mode: replicate_first` scales it by `1 - coefficient`. For example:

```yaml
- op: preemphasis
  coefficient: 0.97
  mode: zero_history
  inputs: [samples]
  outputs: [emphasized]
```

Each clip has independent history. Filtering operates on its real sample
interval, leaving authored padding unchanged; sample rate, length and validity
stay aligned with the source timeline. Earlier branches keep their original
PCM. An interval containing only padding remains unchanged. A nonfinite input
or arithmetic overflow returns an actionable error before publishing the
transform result. This per-clip operation provides no cross-chunk streaming
history or complete FFT-workspace governance.

Symmetric Hann is required by [llama.cpp's actual Conformer
frontend](https://github.com/ggml-org/llama.cpp/blob/9fde456d34a7b617cd6b3b5a5a25a8674a0fc2a0/tools/mtmd/mtmd-audio.cpp#L1430-L1444).
These primitives do not implement that entire frontend. Further DSP operations, window functions/scales,
codecs and the server's remaining legacy feature-input path remain open.
Declared pure-waveform CTC/greedy packages execute through the
[file transcription API](TRANSCRIPTION.md).

The maintained `audio_waveform` fixture executes actual Native CPU preprocessing
and an ONNX head, checking independently normalized/rescaled branches, padding,
masks and lengths. Direct processor tests cover branching, batching, explicit
rates and failure cases. These establish dataflow and numerical behavior, not
speech-recognition quality or device performance.

### Encoded audio formats

Audio inputs use one content-probed Symphonia decoder, including WAV (integer
and floating point), MP3/MP2, FLAC, Vorbis/Ogg, AAC (ADTS/MP4), ALAC, AIFF, CAF
and supported audio tracks in Matroska. The codec inside the container must also
be supported. Chat `input_audio.format` is a nonempty descriptive label; bytes
determine the actual format. Decoding preserves the source sample rate and uses
the arithmetic channel mean; internal WAV transport uses float32.

Admitted Ogg, WebM and bounded finite-edit MP4 Opus use the published pure-Rust `symphonia-opus` 0.1.3 decoder with the
same Symphonia content probe. This decoder is constructed only after the probe
identifies an admitted container and Opus; it is never globally registered.
Ogg retains its own clip-level contract below; WebM uses normalized packet trims.
Its raw 48 kHz PCM is presented by one clip-level cursor: `OpusHead` pre-skip
can span packets, the exact typed track final granule removes end padding, and
the decoder applies Q7.8 output gain once. Family 0 mono/stereo and fully routed
family 1 layouts with 1–8 output channels are admitted. Family 1's Vorbis plane
order is converted to canonical positioned-channel order before arithmetic
mono averaging. The original recording-rate header does not change the 48 kHz
decoding clock; authored `resample` still controls subsequent conversion.

Ogg Opus uses the maintained MPL-2.0 `onnx-genai-symphonia-ogg` reader with an
exact `1/48000` clock and final granule. The code-3 frame count uses all six RFC
bits, supporting legal 32–48 frame packets within 120 ms. The first page's
granule and decoded duration establish a non-negative coded origin. This includes
positive-origin and cropped streams, and single-EOS streams whose granule exceeds
their raw duration. Pre-skip still discards exactly its declared count from the
remaining decoded packets; it is not subtracted from an absolute granule twice.
The final granule crops the end relative to the coded origin. No leading silence
is synthesized. Invalid negative initial clocks, EOS before pre-skip, missing
exact final granules and discontinuities fail explicitly; backward EOS granules
cannot silently truncate previously declared valid audio.

The maintained source/archive hashes and exact libopus-coded PCM fixtures are
packaged with the reader. Source tests alone are not fresh runtime acceptance;
see its README for exact validation commands.

WebM/Matroska Opus uses the maintained MPL-2.0 `onnx-genai-symphonia-mkv` reader,
registered in one private content probe with unchanged published Symphonia core
and other format factories. Only the canonical default audio track is normalized;
other tracks retain upstream metadata/packet behavior. Full-file playback requires
a zero coded origin, unit track scale, exact integral frame conversion of CodecDelay/DiscardPadding,
explicit CodecDelay matching pre-skip, known matching original recording rate,
no lacing/CodecState changes, and no seeking. The raw 48 kHz decoder output is
cropped once using normalized packet trims. Priming and signed padding intersect
in raw coordinates, so overlaps do not subtract samples twice.

The waveform API concatenates valid decoded packet intervals, as it does for
other codecs: it does not render an A/V timeline or fill timestamp gaps. Actual
container PTS minus CodecDelay is preserved precisely in the normalized packet
clock, independently of the cumulative raw cursor that distributes priming.
Quantized millisecond PTS therefore neither inserts silence nor crops extra PCM.
BlockDuration/DefaultDuration describe presentation timing; their original values
remain in reader debug diagnostics, but never choose decoded sample cuts (see
[Matroska BlockDuration and DiscardPadding](https://www.matroska.org/technical/elements.html#BlockDuration)). TOC
geometry and exact discard padding determine those cuts. Approximate
Segment.Duration is not an endpoint: track duration/frame-count and aggregate
padding stay unknown. Nonintegral conversions and backwards timestamps fail
explicitly rather than being rounded; positive end padding must be terminal.

The real FFmpeg stream-copy WebM fixtures preserve their original 0,21,41,... ms
coded timestamps, rounded final BlockDuration, and unchanged Opus packets. Their
full-channel PCM references use the same fixed independent libopus oracle as Ogg.
This is a bounded packet-concatenation capability, not full Matroska A/V playback
or browser-producer certification. Existing non-Opus codecs in those containers
retain their published reader behavior.

MP4 Opus uses the maintained MPL-2.0 `onnx-genai-symphonia-isomp4` reader in the
same content probe, followed by explicit construction of its typed packet-budget
reader. It converts bounded big-endian `dOps` fields into
canonical little-endian `OpusHead`, with canonical channel routing and 48 kHz
raw decoding. The selected default Opus track requires a complete nonfragmented
file with finite rational-clock edits (at most 4096 entries). Signed 16.16 rates
support fast/slow and reverse playback; rate zero holds the value at media time
(dwell). Fractional source positions use linear interpolation. Integer unit-rate
cuts remain sample-exact. This is affine sample-position conversion, without a
pitch-preserving time-stretch claim. All edits share one global 48 kHz output
grid; exact rational media/movie clocks prevent drift across fractional edits
and finite repeats. Empty edits produce digital silence. Missing/empty lists
imply full valid media, a zero-duration nonzero-rate media edit extends to its
media endpoint, and one implicit empty/dwell duration uses the finite movie
endpoint. Ambiguous implicit boundaries reject with corrective context. A
shorter track leaves implicit trailing silence. Edit flag bit 0 repeats the
exact period to the finite movie endpoint, retaining only the original bounded
descriptor list. Reserved flags reject. Backward physical chunks use canonical
sample-table offsets without changing logical packet order or decoder history.
The decoder runs once from the beginning. One integer unit-rate media edit
retains the packet-trim path. Other edits expose a typed `OpusTimeline`: packets
carry complete media, EOF validates its inventory, then owned PCM is rendered
into movie order. Raw-media backing plus output allocation must fit
`max_decoded_bytes` before output allocation; decoder/staging PCM is dropped
first. Discarded raw work remains charged. Metadata, PCM and packet quotas are
independent; this is not process-wide accounting.
The timeline determines the presented range. `dOps.PreSkip` is informative for whole
playback and is not applied again as an Ogg-style skip. One normalized packet
trim owner clips start and tail, validates raw TOC geometry and checks the
complete declared frame count at EOF. All raw frames, including discarded
priming/padding, consume the existing finite PCM budget.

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

Fragmented/live MP4 and random-access pre-roll remain unsupported and reject
explicitly. Unselected Opus timeline restrictions do not poison a legacy default
AAC/ALAC track; their existing packet/seek behavior remains unchanged. Actual
FFmpeg stream-copy fixtures cover SILK/hybrid/CELT, mono/stereo and family-1
surround with independent full-channel libopus PCM references at a fixed
`1/32768` tolerance. Separate source-linked cases cover crop != pre-skip,
version-1 edits, exact media/movie clock conversion, signed gain, malformed
metadata/packet clocks, budget refusal, corrected retry and Native waveform
workflow execution. They require revision-bound Rust execution before being
reported as passing. The generator explicitly bounds FFmpeg's output by the
independent MP4 edit duration because raw libopus decoding otherwise retains
tail padding; it never uses candidate-runtime output as its oracle.

The maintained package ships
original notices, exact upstream source archive/hash and modified covered source;
see its README and `verify_upstream.py` for provenance.

`decode_audio(bytes, limits)` and `AudioProgram::run(encoded, limits)` require
an explicit `AudioDecodeLimits`. `max_decoded_bytes` bounds cumulative raw
multichannel float32 PCM work (including samples later skipped/trimmed) and the
simultaneously retained mono waveform, interleaved staging and codec PCM packet
capacity. It also bounds packet progress at one packet per four budget bytes;
zero-frame packets cannot evade this bound.
`AudioDecodeLimits.mp4_packet_staging` separately bounds live MP4 encoded packet
copies, with a finite 512 KiB application policy. It is not inferred from the
PCM ceiling. A typed per-request quota reserves the exact packet backing length
before reading/allocating it; an owned, non-cloneable delivery wrapper holds the
permit through decode/error cleanup and frees the packet before the permit.
The original borrowed encoded input does not fund this additional copy. Explicit
external copies are a different allocation domain. MP4 budgeted reads skip
unselected track payloads, including when the default is AAC/ALAC. Opus also has
an independent absolute 512 KiB sample-profile cap (excessive padding rejects),
which alone is not quota admission. These limits do not account for MP4 metadata
or impose a process-wide ledger/aggregate concurrent-memory guarantee. The maximum 120 ms Opus packet PCM
allocation is checked before decoder construction, and each Opus packet's exact
TOC duration is checked before decode/growth. Other codecs retain their existing
decoder path: packet PCM capacity is checked after `decoder.decode`, before our
interleaved/mono buffers grow. This does not bound a non-Opus decoder's first
internal allocation. Codec-private fixed-size state and container metadata are
not exact heap accounting under this PCM policy.

The CLI `generate --audio`, file/stdin transcription and server expose `--max-decoded-audio-bytes` with a finite
64 MiB default. Engine-backed admission additionally intersects the policy with
live host-memory ledger headroom; zero headroom fails. This intersects PCM and MP4 packet policy ceilings separately; their sum is
not thereby reserved or bounded by headroom. This is an admission snapshot,
not a PCM/process-memory lease: concurrent requests can observe the same
headroom, so it does not guarantee atomic aggregate host occupancy. Workflow audio uses the same
configured `EngineConfig.audio_decode_limits` and its existing shared host
authority. A program divides its caller budget across its declared decode
invocations and encoded batch rows. These bounds do not cover every later
authored DSP tensor or all request allocations. The API provides no unbounded
default or compressed-byte expansion guess. Encoding/generation tools are only used to prepare independent test
fixtures, never during runtime decoding. Dependency license/source information
is recorded in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

Non-Opus MP4 edit lists retain upstream behavior and are not applied, so priming
that depends on those edits remains audible to preprocessing. Midstream rate or
channel changes are rejected. Convert such inputs to a supported WAV file first.
Live stdin framing continues to use its documented WAV/PCM16 protocol.

## Feature tensor inputs

Schema v1.16 admits externally executed audio feature programs.
A rank-3 float32 runtime media input also requires `preprocessing.audio`.
The program output whose `name` exactly matches that workflow input must declare
`content: audio_features` and `dtype: float32`. Serving executes that output's
program before binding the tensor and verifies the result against the workflow
shape. The same program determines source-rate clip limits for CLI segmentation.
There is no implicit sample rate, FFT, hop, window or normalization recipe.
Other program outputs do not impose a clip limit on the selected feature branch.

For example, `transcription_features` binds `request.features` after its authored
8 kHz / 128 FFT / 64 hop / 7 mel / 4 frame program. Its Native head and the
encoded-input `transcription_tokens` package produce matching buffered/SSE
transcripts and usage from the same waveform. Missing programs, output-name or
dtype mismatches, and actual feature-shape mismatches fail with repair guidance.

## Centered spectral boundaries and frame selection

`spectrogram` and `log_mel` accept `center_padding: reflect` (default) or
`center_padding: zero`. This controls samples outside the analyzed waveform;
window coefficient padding remains a separate operation.

`frame_count: hop_floor` (default) retains `floor(samples / hop_length)` frames.
`frame_count: complete_windows` retains every complete window after adding
`floor(n_fft / 2)` samples at each end. Its count is
`max(0, floor((samples + 2 * floor(n_fft / 2) - n_fft) / hop_length) + 1)`;
when the padded input is shorter than the FFT, there are zero complete windows.
Odd and even FFT lengths can therefore produce different final-frame counts.
Published frame counts and masks mark hop bins that intersect the real sample
interval, clamped to the emitted frame count. An extra retained window can
overlap real samples while its hop bin is outside that interval; allocating or
computing a frame does not by itself make that frame valid.

These options do not select natural logarithms, additive mel floors, feature-wise
normalization or persistent chunk history. Those remain separate DSP contracts.

`LogMelExtractor::extract_fixed_frames` derives its waveform window from the
selected frame strategy so its normalized result still has the requested frame
count. With `complete_windows`, that window is
`frames * hop_length + (n_fft % 2) - 1` samples. The input clipping bound uses
the same derivation. One frame with an even FFT and hop one uses an empty
waveform window and analyzes only centered padding; its source clip bound is
zero. Fixed-frame extraction therefore supports this geometry without claiming
that the padding-only frame contains any real audio.

## Raw mel logarithm and floor arithmetic

`log_mel` supports `log_base: base10` (default) or `natural`, independently of
`mel_floor_mode: clamp` (default) or `add`. The positive finite float32
`mel_floor` defaults to `1e-10`. Clamp computes `log(max(energy, floor))`;
add computes `log(energy + floor)`. This is raw log-mel output: a subsequent
normalization transform remains a separate authored operation.

The low-level `LogMelConfig` stores a validated `MelLogarithm` value. Its new
`extract_log` entry point returns those unnormalized features; the existing
`extract`, `extract_padded` and `extract_fixed_frames` entry points additionally
apply their documented feature normalization. Per-feature statistics and their frame policies are described below.

`log_mel` also accepts `projection: power` (default) or `magnitude`.
This selects the existing complex-FFT projection before mel filtering, rather
than taking a square root after mixing frequency bins. Geometry, logarithm,
floor arithmetic and normalization remain independent choices.

## Per-feature statistics and frame provenance

`normalize` with `mode: per_feature` normalizes each frequency row independently
inside each clip. It uses float64 statistics over explicitly selected frames,
then emits finite float32 features. `variance_correction` defaults to zero
(population variance); the denominator is selected frames minus that correction.
`epsilon_placement` selects `inside_sqrt` (default) or `after_sqrt` with a positive
finite `epsilon`. A sample/unbiased configuration can be authored explicitly:

```yaml
- op: normalize
  mode: per_feature
  inputs: [raw_mel]
  outputs: [normalized_mel]
  variance_correction: 1
  epsilon: 1.0e-5
  epsilon_placement: after_sqrt
  frame_selection: complete_hop_bins
```

`frame_selection: intersecting_hop_bins` (default) uses the current valid feature
range. `complete_hop_bins` uses only hop intervals fully inside the surviving
real waveform interval. That provenance is recorded during projection, including
left padding and partial trailing hops. It is not reconstructed from rounded
frame counts or feature tensor width. Selected frames receive normalization;
other frames become zero, and the new branch's validity/count follows the
selected range. The earlier raw feature branch remains unchanged.

Statistics require more selected frames than `variance_correction`; insufficient
frames fail with clip/correction guidance. Constant rows with enough frames are
well-defined through epsilon. There is no cross-clip or persistent cross-chunk
statistics, and the underlying FFT/intermediate memory admission remains separate
work.
