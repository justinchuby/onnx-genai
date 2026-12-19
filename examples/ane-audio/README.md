# Whole-graph ANE waveform comparison

Run from the workspace root on Apple Silicon with private ANE and IOSurface
access, Rust, FFmpeg, Python, NumPy and ONNX Runtime. Use the original files
from [BirdNET](https://huggingface.co/justinchuby/BirdNET-onnx/tree/650fcdf750f271205fd12758fcc66953cb223a6f)
and [Perch](https://huggingface.co/justinchuby/Perch-onnx/tree/da88bf8c37c0b3068fc706fe509f633b9fbd28c1).
The [example recording](https://github.com/birdnet-team/birdnet/blob/main/example/soundscape.wav)
is 120 seconds long. Its SHA-256 is
`df312b45bc82ce4c638c3e9e09d748702ea14a91ec29e4e8e0676d3e3e015fd7`.

```sh
python3 examples/ane-audio/compare.py birdnet.onnx soundscape.wav --sample-rate 48000 --require-top1 output
python3 examples/ane-audio/compare.py perch_v2.onnx soundscape.wav --sample-rate 32000 --require-top1 label
python3 examples/ane-audio/compare.py perch_v2_no_dft.onnx soundscape.wav --sample-rate 32000 --require-top1 label
```

FFmpeg decodes mono audio at the requested rate. Both runners receive the
same complete non-overlapping windows. The model defines the window size.
The script drops a trailing partial window and writes only temporary sample
and result files. It checks finiteness, reports error for every output and
optionally requires exact top-1 agreement on the chosen output.

The Rust runner loads the original file through nxrt-loader and directly
invokes the in-process EP. It requires a single compiled ANE program. All
spectrogram computation, feature extraction and classification are in that
program. Host compilation prepares constants. FP32 waveform and result
tensors cross the host boundary through reusable IOSurfaces. The program
uses FP16 arithmetic. This measures partition execution, including boundary
transfers and synchronization. Model loading, compilation, audio decoding,
file I/O and session scheduling are outside the timer.

## Example measurement

M5 Ultra, batch one, 10 warmups and 101 timed calls cycling the clips.
ORT CPU uses eight intra-op threads. Each unique clip contributes once to
the accuracy comparison. All times are milliseconds per clip.

| Original graph | Clip | ANE p50 | ANE p95 | ORT CPU p50 | Class top-1 agreement | Median logit cosine |
|---|---:|---:|---:|---:|---:|---:|
| birdnet.onnx | 3 s | 0.905 | 0.932 | 5.346 | 40/40 | 0.999994 |
| perch_v2.onnx | 5 s | 3.237 | 3.283 | 20.976 | 24/24 | 0.999917 |
| perch_v2_no_dft.onnx | 5 s | 3.295 | 3.372 | 14.889 | 24/24 | 0.999917 |

These are comparisons against FP32 on one recording. No ground-truth labels
are used. Perch returns four outputs. The minimum spatial embedding cosine
was 0.9973 across both versions. Near-tied predictions can change in FP16.
