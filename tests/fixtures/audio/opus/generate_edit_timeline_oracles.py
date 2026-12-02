"""Exact movie/media sample-position oracles; standard library, no runtime input.

Run from any directory. Fractions are independently evaluated here before any
candidate Rust execution. PCM comes from the separately archived libopus files.
Each case names its independent libopus PCM reference and media-frame origin.
"""
from fractions import Fraction
import json
from pathlib import Path


def positions(edits, movie_scale, movie_duration, repeat=False, origin=120):
    period = sum(duration for _start, duration, _rate in edits)
    count = -(-movie_duration * 48000 // movie_scale)
    result = []
    for frame in range(count):
        movie = Fraction(frame * movie_scale, 48000)
        if repeat:
            movie %= period
        boundary = 0
        for start, duration, rate in edits:
            if movie < boundary + duration:
                if start == -1:
                    result.append(None)
                else:
                    media = Fraction(start - origin) + (movie - boundary) * Fraction(48000, movie_scale) * Fraction(rate, 65536)
                    result.append([media.numerator, media.denominator])
                break
            boundary += duration
        else:
            result.append(None)
    return result


def main():
    cases = {
        "fractional_movie_grid": {
            "edits": [[120 + index * 240, 1, 98304 if index % 2 == 0 else 32768] for index in range(30)],
            "movie_scale": 1001,
            "movie_duration": 30,
            "repeat": False,
        },
        "finite_repeat": {
            "edits": [[120, 42, 98304], [-1, 1, 65536]],
            "movie_scale": 1001,
            "movie_duration": 139,
            "repeat": True,
        },
    }
    cases["reverse_zero"]={"edits":[[479,480,-65536]],"movie_scale":48000,"movie_duration":480,"repeat":False,"origin":0}
    cases["forward_unsampled_endpoint"]={"edits":[[0,639,196608]],"movie_scale":192000,"movie_duration":639,"repeat":False,"origin":0}
    cases["repeat_phase_prefix"]={"edits":[[1,7,-65536]],"movie_scale":240000,"movie_duration":20,"repeat":True,"origin":0}
    for case in cases.values():
        origin=case.get("origin",120)
        case["reference"]={"pcm":"celt-2.raw-reference.f32" if origin==0 else "celt-2.reference.f32","origin_media_frame":origin}
        case["positions"] = positions(case["edits"], case["movie_scale"], case["movie_duration"], case["repeat"],case.get("origin",120))
    payload = {"oracle": "Python standard-library fractions.Fraction, independent of candidate demux/decode", "cases": cases}
    Path(__file__).with_name("edit-timeline-oracles.json").write_text(json.dumps(payload, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
