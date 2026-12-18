#!/usr/bin/env python3
"""Regenerate the checked-in weight-free TextFormat audio workflow fixture."""

import json
import sys
from pathlib import Path

from ace_music_audio_workflow import (
    _save_helper,
    audio_helpers,
    audio_models,
    audio_workflow,
)
from onnx_ir import DataType


def _encode(op, ids):
    return (op.ConstantOfShape(op.Concat(op.Shape(ids), [1024], axis=0)),)


def _prepare(op, prompt, lyrics, codes):
    frames = op.Shape(codes)
    # Each window has its own constant velocity derived from its first code.
    # This makes the change at the locked/editable boundary observable.
    speed = op.Cast(op.Gather(codes, 0), to=DataType.FLOAT)
    return (
        op.ConstantOfShape([1, 1, 2048]),
        op.ConstantOfShape(op.Concat(frames, [6144], axis=0)),
        op.Expand(speed, op.Concat(frames, [2048], axis=0)),
    )


def _velocity(op, value, time, prefix, tail, music):
    return (op.Add(op.Slice(music, [0], [128], [1]), time),)


def _decode(op, latent):
    # Emit two samples per frame, with distinct left and right channels.
    left = op.Slice(latent, [0], [1], [2])
    samples = op.Reshape(op.Concat(left, left, axis=2), [1, 1, -1])
    return (op.Concat(samples, op.Neg(samples), axis=1),)


def build_fixture(out):
    out.mkdir(parents=True, exist_ok=True)
    components = audio_models()
    fns = {
        "prompt_encoder": _encode,
        "lyrics_encoder": _encode,
        "dit_prepare": _prepare,
        "dit_step": _velocity,
        "audio_decoder": _decode,
    }
    for name, fn in fns.items():
        ports = components[name]["ports"]
        inputs, outputs = (
            {port: (c["dtype"], c["shape"]) for port, c in ports[kind].items()}
            for kind in ("inputs", "outputs")
        )
        _save_helper(out, name, fn, inputs, outputs, textproto=True)
    components.update(audio_helpers(out, samples_per_frame=2, textproto=True))
    for component in components.values():
        component["implementation"]["artifact"] += ".textproto"

    render = audio_workflow()
    root = {
        "components": components,
        "inputs": {"prompt_ids": render["inputs"]["prompt_ids"]},
        "outputs": {
            "text": {
                "contract": components["prompt_encoder"]["ports"]["outputs"]["hidden"],
                "role": "tensor",
                "stage": "pre_adapter",
            }
        },
        "steps": [
            {
                "kind": "invoke",
                "component": "prompt_encoder",
                "inputs": {"input_ids": "prompt_ids"},
                "outputs": {"hidden": "encoded"},
            },
            {"kind": "emit", "value": "encoded", "output": "text", "mode": "replace"},
        ],
    }
    metadata = {
        "schema_version": "v1",
        "pipeline": {
            "workflow": root,
            "additional_workflows": {"render_audio": render},
        },
    }
    (out / "inference_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    build_fixture(Path(sys.argv[1]))
