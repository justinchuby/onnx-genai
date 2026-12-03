"""Author an independent CTTS table over immutable FFmpeg-muxed Opus packets.

FFmpeg 9.0.2 writes CTTS only for video tracks (libavformat/movenc.c), so an
Opus remux with setts does not produce this fixture. This bounded test-only box
writer appends an authored table after the unchanged media payload; ffprobe
independently checks packet identity and actual composition/decode clocks.
No candidate Rust reader or decoder is called. Run under the shared host lock.
"""
from pathlib import Path
import hashlib
import json
import struct
import subprocess
import sys


def capture(args):
    return subprocess.check_output(args, text=True)


def packets(path):
    return json.loads(capture([
        "ffprobe", "-v", "error", "-ignore_editlist", "1", "-select_streams", "a:0",
        "-show_packets", "-show_data_hash", "sha256", "-show_entries",
        "packet=pts,dts,duration,data_hash", "-of", "json", str(path),
    ]))["packets"]


def clock(path):
    streams = json.loads(capture([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
        "stream=index,codec_name,time_base,sample_rate", "-of", "json", str(path),
    ]))["streams"]
    assert len(streams) == 1
    return streams[0]


def boxes(data):
    offset = 0
    while offset < len(data):
        assert offset + 8 <= len(data), "truncated fixture box header"
        length, kind = struct.unpack_from(">I4s", data, offset)
        assert 8 <= length <= len(data) - offset, "fixture requires bounded 32-bit boxes"
        yield kind, data[offset + 8:offset + length]
        offset += length


def box(kind, payload):
    return struct.pack(">I4s", len(payload) + 8, kind) + payload


def author_composition(data, packet_count, offset_ticks):
    top = list(boxes(data))
    kinds = [kind for kind, _ in top]
    assert kinds.count(b"moov") == 1 and kinds.count(b"mdat") == 1
    assert kinds.index(b"mdat") < kinds.index(b"moov"), "metadata resize must preserve chunk offsets"
    inserted = 0

    def rewrite(data):
        nonlocal inserted
        output = bytearray()
        for kind, payload in boxes(data):
            if kind == b"stbl":
                children = list(boxes(payload))
                assert not any(k == b"ctts" for k, _ in children), "preserve existing composition evidence"
                stts = [p for k, p in children if k == b"stts"]
                assert len(stts) == 1
                table = stts[0]
                assert table[:4] == bytes(4)
                runs = struct.unpack_from(">I", table, 4)[0]
                assert len(table) == 8 + 8 * runs
                assert sum(struct.unpack_from(">I", table, 8 + 8 * i)[0] for i in range(runs)) == packet_count
                payload += box(b"ctts", struct.pack(">IIII", 0, 1, packet_count, offset_ticks))
                inserted += 1
            elif kind in (b"moov", b"trak", b"mdia", b"minf"):
                payload = rewrite(payload)
            output.extend(box(kind, payload))
        return bytes(output)

    result = rewrite(data)
    assert inserted == 1, "this authored fixture requires one selected audio sample table"
    return result


def main():
    root = Path(__file__).resolve().parent
    source = root / "celt-2.mp4"
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "celt-2.ctts-shift.mp4"
    assert not output.exists(), "preserve existing evidence; choose a fresh output"
    original = source.read_bytes()
    assert len(original) <= 2 * 1024 * 1024, "fixture generation must remain bounded"
    before = packets(source)
    offset = 120
    output.write_bytes(author_composition(original, len(before), offset))
    after = packets(output)
    assert [p["data_hash"] for p in before] == [p["data_hash"] for p in after]
    assert [p["duration"] for p in before] == [p["duration"] for p in after]
    assert all(p["pts"] - p["dts"] == offset for p in after), "independent demuxer did not observe authored offsets"
    assert [p["dts"] for p in after] == [p["dts"] for p in before], "decode clock changed"
    assert [p["pts"] for p in after] == [p["pts"] + offset for p in before], "presentation clock did not shift exactly"
    source_clock, composition_clock = clock(source), clock(output)
    assert source_clock == composition_clock, "encoded stream identity/timebase changed"
    manifest = {"source": str(source), "generator": "independent Python CTTS box author over immutable FFmpeg source",
                "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "ffmpeg_version": capture(["ffmpeg", "-version"]).splitlines()[0],
                "ffprobe_version": capture(["ffprobe", "-version"]).splitlines()[0],
                "source_sha256": hashlib.sha256(original).hexdigest(),
                "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "offset_ticks": offset, "source_clock": source_clock, "composition_clock": composition_clock,
                "source_packets": before, "composition_packets": after,
                "scope": "Authored container and independent demux timing/packet identity only; candidate PCM remains a separate test."}
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
