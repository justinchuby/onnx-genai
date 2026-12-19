"""Compare all outputs of an unmodified FP32 waveform model against ORT CPU."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort


def compare(port, actual, reference, classification):
    if (
        actual.shape != reference.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError(
            f"Invalid output {port.name}, expected finite values of shape {reference.shape}"
        )
    a = actual.reshape(len(actual), -1).astype(np.float64)
    b = reference.reshape(a.shape).astype(np.float64)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.divide(
        (a * b).sum(1), norm, out=(a == b).all(1).astype(float), where=norm != 0
    )
    print(
        f"{port.name} cosine min {cosine.min():.6f} median {np.median(cosine):.6f} max abs {abs(a - b).max():.5f}"
    )
    if port.name == classification:
        matches = a.argmax(1) == b.argmax(1)
        print(f"  top-1 agreement {matches.sum()}/{len(a)}")
        if not matches.all():
            raise ValueError(
                f"Top-1 changed in clips {np.flatnonzero(~matches).tolist()}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--sample-rate", type=int, required=True)
    parser.add_argument(
        "--require-top1",
        metavar="OUTPUT",
        help="Require exact argmax agreement for this classifier output",
    )
    args = parser.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    session = ort.InferenceSession(
        str(args.model), options, providers=["CPUExecutionProvider"]
    )
    if args.require_top1 and not any(
        v.name == args.require_top1 and len(v.shape) == 2 for v in session.get_outputs()
    ):
        parser.error("Choose an existing rank-two classifier output")
    (waveform,) = session.get_inputs()
    batch, width = waveform.shape
    if (
        waveform.type != "tensor(float)"
        or not isinstance(width, int)
        or isinstance(batch, int)
        and batch != 1
    ):
        parser.error(
            "Expected a batch-one FP32 waveform input with static sample count"
        )
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(args.audio),
            "-ac",
            "1",
            "-ar",
            str(args.sample_rate),
            "-f",
            "f32le",
            "-",
        ]
    )
    samples = np.frombuffer(pcm, dtype="<f4")
    count = len(samples) // width
    if not count:
        parser.error(f"Need at least {width} samples")
    clips = samples[: count * width].reshape(count, 1, width)
    print(f"{count} clips of {width} samples")
    reference = []
    elapsed = []
    for i in range(-10, max(101, count)):
        feed = {waveform.name: clips[i % count]}
        start = perf_counter_ns()
        outputs = session.run(None, feed)
        duration = (perf_counter_ns() - start) / 1e6
        if 0 <= i < 101:
            elapsed.append(duration)
        if 0 <= i < count:
            reference.append(outputs)
    print(
        f"ORT CPU p50 {np.median(elapsed):.3f} ms p95 {np.percentile(elapsed, 95):.3f} ms",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as directory:
        clips.tofile(Path(directory) / "input")
        subprocess.run(
            [
                "cargo",
                "test",
                "--locked",
                "--release",
                "-p",
                "nxrt-ep-ane",
                "--test",
                "graph",
                "--",
                "strict_graph",
                "--exact",
                "--ignored",
                "--nocapture",
            ],
            env=dict(
                os.environ,
                NXRT_ANE_MODEL=str(args.model.resolve()),
                NXRT_ANE_IO=directory,
            ),
            check=True,
        )
        for i, port in enumerate(session.get_outputs()):
            expected = np.stack([r[i] for r in reference])
            actual = np.fromfile(Path(directory) / f"output{i}", dtype="<f4").reshape(
                expected.shape
            )
            compare(port, actual, expected, args.require_top1)


if __name__ == "__main__":
    main()
