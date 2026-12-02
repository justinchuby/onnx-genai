"""Generate independent full raw Opus PCM, including priming and tail padding.

Generation tools only: FFmpeg extracts packets; libopus decodes them directly.
No candidate Rust, production container parser, or runtime tool dependency.
"""
import argparse
import array
import ctypes
import ctypes.util
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(arguments):
    result = subprocess.run(arguments, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"independent Opus fixture command {arguments!r} failed: {result.stderr.decode(errors='replace')}; install matching FFmpeg tools and retry")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opus-library", default=ctypes.util.find_library("opus"))
    args = parser.parse_args()
    if not args.opus_library:
        parser.error("libopus was not found; install libopus or pass --opus-library /path/to/library")
    root = Path(__file__).resolve().parent
    source = root / "celt-2.mp4"
    info = json.loads(command(["ffprobe", "-v", "error", "-ignore_editlist", "1", "-select_streams", "a:0", "-show_packets", "-show_streams", "-show_entries", "packet=size:stream=channels,sample_rate", "-of", "json", str(source)]))
    channels = info["streams"][0]["channels"]
    rate = int(info["streams"][0]["sample_rate"])
    if channels not in (1, 2) or rate != 48000:
        raise RuntimeError(f"celt-2 fixture requires family-0 mono/stereo 48k Opus metadata, observed channels={channels}, sample_rate={rate}; restore the authored fixture")
    encoded = command(["ffmpeg", "-v", "error", "-ignore_editlist", "1", "-i", str(source), "-map", "0:a:0", "-c:a", "copy", "-f", "data", "pipe:1"])
    sizes = [int(packet["size"]) for packet in info["packets"]]
    if sum(sizes) != len(encoded):
        raise RuntimeError("FFprobe packet inventory disagrees with FFmpeg stream-copy bytes; restore the fixture/tools before generating an oracle")
    lib = ctypes.CDLL(args.opus_library)
    lib.opus_decoder_create.argtypes = [ctypes.c_int32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.opus_decoder_create.restype = ctypes.c_void_p
    lib.opus_decoder_destroy.argtypes = [ctypes.c_void_p]
    lib.opus_decoder_destroy.restype = None
    lib.opus_decode_float.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int]
    lib.opus_decode_float.restype = ctypes.c_int
    lib.opus_get_version_string.restype = ctypes.c_char_p
    error = ctypes.c_int()
    decoder = lib.opus_decoder_create(rate, channels, ctypes.byref(error))
    if not decoder or error.value:
        raise RuntimeError(f"libopus decoder construction failed with code {error.value}; restore a compatible libopus build")
    samples = array.array("f")
    cursor = 0
    frames = []
    try:
        for index, size in enumerate(sizes):
            packet = ctypes.create_string_buffer(encoded[cursor:cursor + size])
            cursor += size
            pcm = (ctypes.c_float * (5760 * channels))()
            count = lib.opus_decode_float(decoder, packet, size, pcm, 5760, 0)
            if count <= 0:
                raise RuntimeError(f"libopus packet {index} failed with result {count}; inspect fixture packet bytes before regenerating the oracle")
            frames.append(count)
            samples.extend(pcm[:count * channels])
    finally:
        lib.opus_decoder_destroy(decoder)
    reference_path = root / "celt-2.reference.f32"
    reference = array.array("f")
    reference.frombytes(reference_path.read_bytes())
    if sys.byteorder != "little":
        reference.byteswap()
    origin = 120  # Authored fixture edit origin, not a runtime geometry rule.
    selected = samples[origin * channels:origin * channels + len(reference)]
    if len(selected) != len(reference):
        raise RuntimeError("raw libopus output does not cover the archived presented reference; restore complete packets")
    maximum_delta = max(abs(a - b) for a, b in zip(selected, reference))
    tolerance = 1 / 32768  # Fixed before candidate execution; never widen.
    if maximum_delta > tolerance:
        raise RuntimeError(f"independent archived reference differs by {maximum_delta}, above {tolerance}; investigate decoder/tool inputs without widening tolerance")
    if sys.byteorder != "little":
        samples.byteswap()
    output = root / "celt-2.raw-reference.f32"
    output.write_bytes(samples.tobytes())
    manifest = {
        "oracle": "FFmpeg stream-copy packets, directly decoded serially with libopus opus_decode_float; no candidate output",
        "generator_sha256": digest(Path(__file__)),
        "input": {"name": source.name, "sha256": digest(source)},
        "output": {"name": output.name, "sha256": digest(output)},
        "sample_rate": rate, "channels": channels, "raw_frames": sum(frames),
        "packet_sizes": sizes, "packet_frames": frames,
        "packet_bytes_sha256": hashlib.sha256(encoded).hexdigest(),
        "presented_reference": {"name": reference_path.name, "sha256": digest(reference_path), "origin_frames": origin, "frames": len(reference) // channels, "maximum_delta": maximum_delta, "tolerance": tolerance},
        "tools": {"libopus": lib.opus_get_version_string().decode(), "ffmpeg": command(["ffmpeg", "-version"]).decode().splitlines()[0], "ffprobe": command(["ffprobe", "-version"]).decode().splitlines()[0]},
    }
    output.with_name("raw-reference-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
