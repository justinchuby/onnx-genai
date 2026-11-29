"""Remux real checked-in Opus packets, archive independent libopus PCM checks.

FFmpeg/libopus are fixture-generation tools only; runtime tests read checked-in bytes.
"""
import hashlib
import json
import struct
import subprocess
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    receipt = []
    for case in json.loads((ROOT / "manifest.json").read_text())["cases"]:
        name = case["name"]
        target = ROOT / (name + ".mp4")
        command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                   "-i", str(ROOT / (name + ".ogg")), "-c:a", "copy", str(target)]
        subprocess.run(command, check=True)
        info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration_ts,time_base", "-of", "json", str(target)], check=True, stdout=subprocess.PIPE).stdout)["streams"][0]
        duration = int(info["duration_ts"]) * Fraction(info["time_base"])
        frames = duration * 48000
        assert frames.denominator == 1 and frames == 11520, (name, info)
        # FFmpeg/libopus returns raw last-packet padding unless the output is
        # explicitly bounded by the complete MP4 edit duration. Preserve that
        # independent container duration rather than copying candidate output.
        pcm = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                              "-c:a", "libopus", "-i", str(target), "-t", str(float(duration)), "-f", "f32le", "-c:a", "pcm_f32le", "-"],
                             check=True, stdout=subprocess.PIPE).stdout
        reference = (ROOT / (name + ".reference.f32")).read_bytes()
        assert len(pcm) == len(reference), (name, len(pcm), len(reference))
        actual = struct.unpack("<" + "f" * (len(pcm) // 4), pcm)
        expected = struct.unpack("<" + "f" * (len(reference) // 4), reference)
        error = max(abs(a-b) for a,b in zip(actual,expected))
        assert error <= 1 / 32768, (name,error)
        receipt.append({"name":name,"mp4_sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
                        "reference_sha256":hashlib.sha256(reference).hexdigest(),
                        "full_pcm_samples":len(actual),"explicit_output_duration_seconds":str(duration),"max_error":error,"command":command})
    # A selected legacy AAC track must retain its old packet path even when an
    # unused Opus track carries a timeline outside the new admitted profile.
    mixed = ROOT / "legacy-aac-first.mp4"
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(ROOT.parent / "stereo-tone.mp3"), "-i", str(ROOT / "celt-2.ogg"),
               "-map", "0:a", "-map", "1:a", "-c:a:0", "aac", "-c:a:1", "copy",
               "-disposition:a:0", "default", "-disposition:a:1", "0", str(mixed)]
    subprocess.run(command,check=True)
    legacy = ROOT / "legacy-aac-only.m4a"
    subprocess.run(["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-y","-i",str(mixed),"-map","0:a:0","-c:a","copy",str(legacy)],check=True)
    receipt.append({"name":"legacy-aac-first","mp4_sha256":hashlib.sha256(mixed.read_bytes()).hexdigest(),
                    "aac_only_sha256":hashlib.sha256(legacy.read_bytes()).hexdigest(),"command":command})
    opus_first = ROOT / "opus-first-aac-unused.mp4"
    subprocess.run(["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-y","-i",str(mixed),"-map","0:a:1","-map","0:a:0","-c:a","copy",str(opus_first)],check=True)
    receipt.append({"name":"opus-first-aac-unused","mp4_sha256":hashlib.sha256(opus_first.read_bytes()).hexdigest(),"source_sha256":hashlib.sha256(mixed.read_bytes()).hexdigest()})
    tool = subprocess.run(["ffmpeg","-version"],check=True,stdout=subprocess.PIPE,text=True).stdout.splitlines()[0]
    (ROOT / "mp4-manifest.json").write_text(json.dumps({"oracle":tool+", explicit libopus decoder", "cases":receipt},indent=2)+"\n")


if __name__ == "__main__":
    main()
