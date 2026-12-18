"""Author the windowed ACE-Music audio program using portable ONNX and workflow IR."""

import json
import textwrap

import numpy as np
import onnx
import onnx_ir as ir
from onnxscript import GraphBuilder

OPSET = 29
LATENT_WIDTH = 128
AUDIO_RATE_HZ = 48_000
CHANNELS = 2
WINDOW = 768
HOP = 512
OVERLAP = WINDOW - HOP
REDO = 16
SOLVER_EVALUATIONS = 16


def solver_schedule(evaluations):
    """Uniform-grid AB3 with midpoint startup, in descending flow time."""
    dt = 1.0 / (evaluations - 1)
    rows = [[1.0, -dt / 2, 0, 0, 1], [1.0 - dt / 2, -dt, dt / 2, 0, 0]]
    for i in range(1, evaluations - 1):
        weights = (1.5, -0.5, 0) if i == 1 else (23 / 12, -16 / 12, 5 / 12)
        rows.append([1 - i * dt, *(-dt * w for w in weights), 1])
    return np.asarray(rows, dtype=np.float32)


I = "int64"
F = "float32"
B = "bool"
COUNT = (I, [1])
IDS = (I, ["frames"])
SONG = (F, ["frames", LATENT_WIDTH])
WINDOW_ROWS = (F, ["window_frames", LATENT_WIDTH])
WINDOW_IDS = (I, ["window_frames"])
SOLVER = (F, [3, "window_frames", LATENT_WIDTH])
MASK = (B, ["window_frames", 1])
WEIGHTS = (F, [3])
TIME = (F, [1])
PCM = (F, [1, CHANNELS, "samples"])
DTYPES = {I: ir.DataType.INT64, F: ir.DataType.FLOAT, B: ir.DataType.BOOL}


def _plan(op, noise, codec_chunk, codec_overlap):
    frames = op.Shape(noise, start=0, end=1)
    # One window covers WINDOW frames; each later window adds HOP new frames.
    remaining = op.Max([0], op.Sub(frames, [WINDOW]))
    count = op.Where(
        op.Greater(frames, [0]),
        op.Add([1], op.Div(op.Add(remaining, [HOP - 1]), [HOP])),
        [0],
    )
    last = op.Max([0], op.Sub(frames, [codec_chunk]))
    codec_hop = codec_chunk - codec_overlap
    chunks = op.Where(
        op.Greater(frames, [0]),
        op.Add([1], op.Div(op.Add(last, [codec_hop - 1]), [codec_hop])),
        [0],
    )
    return op.ConstantOfShape(op.Shape(noise)), count, chunks


def _open_window(op, codes, noise, song, index):
    start = op.Mul(index, [HOP])
    end = op.Min(op.Shape(codes), op.Add(start, [WINDOW]))
    window_noise = op.Slice(noise, start, end, [0])
    previous = op.Slice(song, start, end, [0])
    zeros = op.ConstantOfShape(op.Shape(window_noise))
    state = op.Concat(
        *(op.Unsqueeze(x, [0]) for x in (window_noise, zeros, zeros)), axis=0
    )
    rows = op.Range(op.Squeeze(start, [0]), op.Squeeze(end, [0]), 1)
    locked = op.Where(op.Equal(index, [0]), [0], [OVERLAP - REDO])
    mask = op.Unsqueeze(op.Less(op.Sub(rows, start), locked), [1])
    return op.Slice(codes, start, end, [0]), window_noise, previous, rows, mask, state


def _predict_input(op, state, reference, noise, mask, index):
    schedule = op.Constant(value=ir.tensor(solver_schedule(SOLVER_EVALUATIONS)))
    row = op.Gather(schedule, op.Squeeze(index, [0]))
    time = op.Slice(row, [0], [1], [0])
    weights = op.Slice(row, [1], [4], [0])
    advance = op.Cast(op.Gather(row, 4), to=ir.DataType.BOOL)
    value = op.Where(
        mask,
        op.Add(op.Mul(op.Sub(1.0, time), reference), op.Mul(time, noise)),
        op.Gather(state, 0),
    )
    return value, time, weights, advance


def _advance_solver(op, state, velocity, weights, advance):
    value, prev, older = (op.Gather(state, i) for i in range(3))
    current_w, prev_w, older_w = (op.Gather(weights, i) for i in range(3))
    delta = op.Add(
        op.Add(op.Mul(current_w, velocity), op.Mul(prev_w, prev)),
        op.Mul(older_w, older),
    )
    return (
        op.Concat(
            *(
                op.Unsqueeze(x, [0])
                for x in (
                    op.Add(value, delta),
                    op.Where(advance, velocity, prev),
                    op.Where(advance, prev, older),
                )
            ),
            axis=0,
        ),
    )


def _commit_window(op, song, state, reference, rows, mask):
    values = op.Where(mask, reference, op.Gather(state, 0))
    return (op.ScatterND(song, op.Unsqueeze(rows, [1]), values),)


def _codec_window(op, song, index, chunk, overlap, samples_per_frame):
    hop = chunk - overlap
    frames = op.Shape(song, start=0, end=1)
    last = op.Max([0], op.Sub(frames, [chunk]))
    start = op.Min(last, op.Mul(index, [hop]))
    end = op.Min(frames, op.Add(start, [chunk]))
    stable = op.Where(op.Equal(start, last), end, op.Sub(end, [overlap // 2]))
    previous = op.Where(
        op.Equal(index, [0]),
        [0],
        op.Add(op.Mul(op.Sub(index, [1]), [hop]), [chunk - overlap // 2]),
    )
    latent = op.Unsqueeze(op.Slice(song, start, end, [0]), [0])
    pcm_start = op.Mul(op.Sub(previous, start), [samples_per_frame])
    pcm_end = op.Mul(op.Sub(stable, start), [samples_per_frame])
    return latent, pcm_start, pcm_end


def _trim_pcm(op, pcm, start, end):
    return (op.Slice(pcm, start, end, [2]),)


def _helper_specs(codec_chunk, codec_overlap, samples_per_frame):
    return {
        "audio_plan": (
            lambda op, noise: _plan(op, noise, codec_chunk, codec_overlap),
            {"noise": SONG},
            {"initial": SONG, "windows": COUNT, "chunks": COUNT},
        ),
        "open_denoise_window": (
            _open_window,
            {"codes": IDS, "noise": SONG, "song": SONG, "index": COUNT},
            {
                "codes_window": WINDOW_IDS,
                "noise_window": WINDOW_ROWS,
                "reference": WINDOW_ROWS,
                "rows": WINDOW_IDS,
                "mask": MASK,
                "seed": SOLVER,
            },
        ),
        "flow_input": (
            _predict_input,
            {
                "state": SOLVER,
                "reference": WINDOW_ROWS,
                "noise": WINDOW_ROWS,
                "mask": MASK,
                "index": COUNT,
            },
            {
                "value": WINDOW_ROWS,
                "time": TIME,
                "weights": WEIGHTS,
                "advance": (B, []),
            },
        ),
        "flow_update": (
            _advance_solver,
            {
                "state": SOLVER,
                "velocity": WINDOW_ROWS,
                "weights": WEIGHTS,
                "advance": (B, []),
            },
            {"next_state": SOLVER},
        ),
        "commit_denoise_window": (
            _commit_window,
            {
                "song": SONG,
                "state": SOLVER,
                "reference": WINDOW_ROWS,
                "rows": WINDOW_IDS,
                "mask": MASK,
            },
            {"next_song": SONG},
        ),
        "open_codec_window": (
            lambda op, song, index: _codec_window(
                op, song, index, codec_chunk, codec_overlap, samples_per_frame
            ),
            {"song": SONG, "index": COUNT},
            {
                "latent": (F, [1, "codec_frames", LATENT_WIDTH]),
                "start": COUNT,
                "end": COUNT,
            },
        ),
        "trim_codec_output": (
            _trim_pcm,
            {"pcm": PCM, "start": COUNT, "end": COUNT},
            {"chunk": (F, [1, CHANNELS, "chunk_samples"])},
        ),
    }


def _contract(spec):
    dtype, shape = spec
    return {"dtype": dtype, "shape": shape}


def _artifact(name, textproto):
    return f"{name}.onnx.textproto" if textproto else f"{name}.onnx"


def _component(name, inputs, outputs, *, textproto=False):
    return {
        "implementation": {"kind": "onnx", "artifact": _artifact(name, textproto)},
        "ports": {
            "inputs": {k: _contract(v) for k, v in inputs.items()},
            "outputs": {k: _contract(v) for k, v in outputs.items()},
        },
    }


def _save_helper(out_dir, name, build, inputs, outputs, *, textproto=False):
    g = ir.Graph([], [], nodes=[], opset_imports={"": OPSET}, name=name)
    builder = GraphBuilder(g)
    args = [
        builder.input(port, dtype=DTYPES[dtype], shape=shape)
        for port, (dtype, shape) in inputs.items()
    ]
    values = build(builder.op, *args)
    for (port, (dtype, shape)), value in zip(outputs.items(), values, strict=True):
        value.type = ir.TensorType(DTYPES[dtype])
        value.shape = ir.Shape(shape)
        builder.add_output(value, port)
    proto = ir.serde.serialize_model(ir.Model(g, ir_version=14))
    onnx.checker.check_model(proto, full_check=True)
    onnx.save(
        proto,
        out_dir / _artifact(name, textproto),
        format="textproto" if textproto else "protobuf",
    )


def _invoke(name, inputs, outputs):
    return {"kind": "invoke", "component": name, "inputs": inputs, "outputs": outputs}


def _loop(name, limit, steps, carried=()):
    return {
        "kind": "loop",
        "continue_when": "package.run",
        "max_iterations": limit,
        "iteration": {"value": name, "contract": _contract(COUNT)},
        "carried": list(carried),
        "steps": steps,
    }


def _state(spec, initializer):
    return {
        "contract": _contract(spec),
        "scope": "invocation",
        "initializer": initializer,
        "recurrence": {"kind": "invariant"},
    }


def audio_workflow():
    """Return a named workflow that accepts codebook IDs and explicit flow noise."""

    def app(name, spec):
        return {
            "role": {"kind": "opaque"},
            "source": {"kind": "application", "name": name},
            "contract": _contract(spec),
        }

    def literal(spec, value):
        return {
            "role": {"kind": "opaque"},
            "source": {"kind": "literal"},
            "contract": _contract(spec),
            "required": False,
            "default": value,
        }

    return {
        "inputs": {
            "prompt_ids": app("prompt_ids", (I, [1, "prompt_seq"])),
            "lyric_ids": app("lyric_ids", (I, [1, "lyric_seq"])),
            "music_codes": app("music_codes", IDS),
            "noise": app("noise", SONG),
            "package.run": literal((B, []), True),
            "package.solver_evaluations": literal(COUNT, SOLVER_EVALUATIONS),
        },
        "outputs": {
            "audio": {
                "contract": _contract(PCM),
                "role": "audio",
                "stage": "pre_adapter",
                "media": {
                    "container": "raw",
                    "encoding": "pcm_f32_le",
                    "sample_rate_hz": AUDIO_RATE_HZ,
                    "channels": CHANNELS,
                    "delivery": "buffered",
                },
            },
        },
        "state": {
            "song": _state(SONG, "plan.initial"),
            # Window extents vary across outer iterations but are invariant inside one solver run.
            "solver": _state((F, [3, "Any", LATENT_WIDTH]), "window.seed"),
        },
        "steps": [
            _invoke(
                "prompt_encoder", {"input_ids": "prompt_ids"}, {"hidden": "text.prompt"}
            ),
            _invoke(
                "lyrics_encoder", {"input_ids": "lyric_ids"}, {"hidden": "text.lyrics"}
            ),
            _invoke(
                "audio_plan",
                {"noise": "noise"},
                {
                    "initial": "plan.initial",
                    "windows": "plan.windows",
                    "chunks": "plan.chunks",
                },
            ),
            _loop(
                "window.index",
                "plan.windows",
                [
                    _invoke(
                        "open_denoise_window",
                        {
                            "codes": "music_codes",
                            "noise": "noise",
                            "song": "song",
                            "index": "window.index",
                        },
                        {
                            "codes_window": "window.codes",
                            "noise_window": "window.noise",
                            "reference": "window.reference",
                            "rows": "window.rows",
                            "mask": "window.mask",
                            "seed": "window.seed",
                        },
                    ),
                    _invoke(
                        "dit_prepare",
                        {
                            "prompt_h": "text.prompt",
                            "lyric_h": "text.lyrics",
                            "music_tokens": "window.codes",
                        },
                        {
                            "prefix_h": "condition.prefix",
                            "static_tail": "condition.tail",
                            "music_h": "condition.music",
                        },
                    ),
                    _loop(
                        "flow.index",
                        "package.solver_evaluations",
                        [
                            _invoke(
                                "flow_input",
                                {
                                    "state": "solver",
                                    "reference": "window.reference",
                                    "noise": "window.noise",
                                    "mask": "window.mask",
                                    "index": "flow.index",
                                },
                                {
                                    "value": "flow.value",
                                    "time": "flow.time",
                                    "weights": "flow.weights",
                                    "advance": "flow.advance",
                                },
                            ),
                            _invoke(
                                "dit_step",
                                {
                                    "value": "flow.value",
                                    "time": "flow.time",
                                    "prefix_h": "condition.prefix",
                                    "static_tail": "condition.tail",
                                    "music_h": "condition.music",
                                },
                                {"velocity": "flow.velocity"},
                            ),
                            _invoke(
                                "flow_update",
                                {
                                    "state": "solver",
                                    "velocity": "flow.velocity",
                                    "weights": "flow.weights",
                                    "advance": "flow.advance",
                                },
                                {"next_state": "flow.next"},
                            ),
                        ],
                        [{"cell": "solver", "next": "flow.next"}],
                    ),
                    _invoke(
                        "commit_denoise_window",
                        {
                            "song": "song",
                            "state": "solver",
                            "reference": "window.reference",
                            "rows": "window.rows",
                            "mask": "window.mask",
                        },
                        {"next_song": "window.next"},
                    ),
                ],
                [{"cell": "song", "next": "window.next"}],
            ),
            _loop(
                "codec.index",
                "plan.chunks",
                [
                    _invoke(
                        "open_codec_window",
                        {"song": "song", "index": "codec.index"},
                        {
                            "latent": "codec.latent",
                            "start": "codec.start",
                            "end": "codec.end",
                        },
                    ),
                    _invoke(
                        "audio_decoder",
                        {"latent": "codec.latent"},
                        {"pcm": "codec.pcm"},
                    ),
                    _invoke(
                        "trim_codec_output",
                        {
                            "pcm": "codec.pcm",
                            "start": "codec.start",
                            "end": "codec.end",
                        },
                        {"chunk": "codec.chunk"},
                    ),
                    {
                        "kind": "emit",
                        "value": "codec.chunk",
                        "output": "audio",
                        "mode": "append",
                        "axis": 2,
                    },
                ],
            ),
        ],
    }


def audio_helpers(
    out_dir=None,
    *,
    codec_chunk=128,
    codec_overlap=32,
    samples_per_frame=1920,
    textproto=False,
):
    if not 0 <= codec_overlap < codec_chunk or samples_per_frame <= 0:
        raise ValueError(
            "Decoder requires a positive chunk and samples per frame, with overlap smaller than the chunk"
        )
    specs = _helper_specs(codec_chunk, codec_overlap, samples_per_frame)
    if out_dir is not None:
        for name, (build, inputs, outputs) in specs.items():
            _save_helper(out_dir, name, build, inputs, outputs, textproto=textproto)
    return {
        name: _component(name, inputs, outputs, textproto=textproto)
        for name, (_, inputs, outputs) in specs.items()
    }


def audio_models(*, textproto=False):
    """Port contracts for the five checkpoint-backed audio components."""
    prompt = (F, [1, "prompt_seq", 1024])
    lyrics = (F, [1, "lyric_seq", 1024])
    condition = {
        "prefix_h": (F, [1, "prefix_len", 2048]),
        "static_tail": (F, ["frames", 6144]),
        "music_h": (F, ["frames", 2048]),
    }
    return {
        "prompt_encoder": _component(
            "prompt_encoder",
            {"input_ids": (I, [1, "prompt_seq"])},
            {"hidden": prompt},
            textproto=textproto,
        ),
        "lyrics_encoder": _component(
            "lyrics_encoder",
            {"input_ids": (I, [1, "lyric_seq"])},
            {"hidden": lyrics},
            textproto=textproto,
        ),
        "dit_prepare": _component(
            "dit_prepare",
            {"prompt_h": prompt, "lyric_h": lyrics, "music_tokens": IDS},
            condition,
            textproto=textproto,
        ),
        "dit_step": _component(
            "dit_step",
            {"value": SONG, "time": TIME, **condition},
            {"velocity": SONG},
            textproto=textproto,
        ),
        "audio_decoder": _component(
            "audio_decoder",
            {"latent": (F, [1, "frames", LATENT_WIDTH])},
            {"pcm": PCM},
            textproto=textproto,
        ),
    }


def add_audio_workflow(metadata):
    head, separator, tail = metadata.partition("    state:\n")
    if not separator:
        raise ValueError(
            "ACE-Music metadata must declare the root workflow state after its components"
        )
    components = "".join(
        f"      {name}: {json.dumps(component)}\n"
        for name, component in (audio_models() | audio_helpers()).items()
    )
    return (
        head
        + components
        + separator
        + tail
        + (
            "  additional_workflows:\n    render_audio:\n"
            + textwrap.indent(json.dumps(audio_workflow(), indent=2), "      ")
            + "\n"
        )
    )
