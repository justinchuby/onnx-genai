"""Author an explicit audio-feature decoder fixture; no runtime/backend inference."""

import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import yaml
from google.protobuf import text_format
from onnx import helper, numpy_helper

repo = Path(__file__).resolve().parents[4]
source = repo / "tests/fixtures/tiny-llm"
audio_source = repo / "tests/fixtures/onnx_genai_workflows/transcription_projected"
out = Path(__file__).resolve().parent
metadata = yaml.safe_load((source / "inference_metadata.yaml").read_text())
audio_metadata = json.loads((audio_source / "inference_metadata.yaml").read_text())
metadata["schema_version"] = json.loads(
    (
        repo
        / "tests/fixtures/onnx_genai_workflows/transcription_features/inference_metadata.yaml"
    ).read_text()
)["schema_version"]
metadata["package"] = audio_metadata["package"]
metadata["preprocessing"] = audio_metadata["preprocessing"]
endpoint = "request.audio_features"
metadata["preprocessing"]["audio"]["outputs"][0]["name"] = endpoint
shape = metadata["preprocessing"]["audio"]["outputs"][0]["contract"]["shape"]
layout = {"kind": "request_aligned", "axis": 0}
metadata["preprocessing"]["audio"]["outputs"][0]["contract"]["batch_layout"] = layout
workflow = metadata["pipeline"]["workflow"]
workflow["publication_mode"] = "commit_only"
for output in workflow["outputs"].values():
    output["family"] = {"kind": "materialized"}
workflow["inputs"][endpoint] = {
    "contract": {"dtype": "float32", "shape": shape, "batch_layout": layout},
    "role": {"kind": "runtime", "version": "1.0", "role": "media"},
    "source": {"kind": "request"},
}
ports = workflow["components"]["decoder"]["ports"]
ports["inputs"]["audio_features"] = {
    "dtype": "float32",
    "shape": shape,
    "batch_layout": {"kind": "request_aligned", "axis": 0},
}
ports["roles"]["audio_features"] = "audio_features"
loop = workflow["steps"][0]
assert loop["kind"] == "loop"
decoder = next(step for step in loop["steps"] if step.get("component") == "decoder")
decoder["inputs"]["audio_features"] = endpoint
model = onnx.ModelProto()
text_format.Parse((source / "model.onnx.textproto").read_text(), model)
logits_port = next(name for name, role in ports["roles"].items() if role == "logits")
producers = [node for node in model.graph.node if logits_port in node.output]
assert len(producers) == 1
assert not any(logits_port in node.input for node in model.graph.node)
producer = producers[0]
producer.output[list(producer.output).index(logits_port)] = "audio.base_logits"
model.graph.input.append(
    helper.make_tensor_value_info("audio_features", onnx.TensorProto.FLOAT, shape)
)
tokenizer = json.loads((source / "tokenizer.json").read_text())
vocab = tokenizer["model"]["vocab"]
count = len(vocab)
logits = next(value for value in model.graph.output if value.name == logits_port)
assert logits.type.tensor_type.shape.dim[-1].dim_value == count
for word in ["hello", "world"]:
    assert word in vocab
silence = np.zeros([count], np.float32)
silence[vocab["world"]] = 14
signal = np.zeros([count], np.float32)
signal[vocab["hello"]] = 14
mismatch = np.zeros([count], np.float32)
mismatch[vocab["tok21"]] = 14
# Read state ports from the authored state-service contract, not names/shapes.
state_ports = [
    port
    for group in workflow["serving"]["state_service"]["groups"].values()
    if group["kind"] == "full_attention"
    for port in group["ports"].get("decoder", {}).values()
]
assert state_ports
kv_nodes = []
for index, port in enumerate(state_ports):
    public = port["output"]
    raw = f"audio.original_kv.{index}"
    zero = f"audio.zero_kv.{index}"
    producers = [node for node in model.graph.node if public in node.output]
    assert len(producers) == 1
    producers[0].output[list(producers[0].output).index(public)] = raw
    for node in model.graph.node:
        for offset, name in enumerate(node.input):
            if name == public:
                node.input[offset] = raw
    output = next(value for value in model.graph.output if value.name == public)
    assert output.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    kv_nodes.extend(
        [
            helper.make_node("Mul", [raw, "audio.zero"], [zero]),
            helper.make_node("Add", [zero, "audio.condition_sign"], [public]),
        ]
    )
for name, array in [
    ("audio.zero", np.array(0, np.float32)),
    ("audio.negative", np.array(-1, np.float32)),
    ("audio.positive", np.array(1, np.float32)),
    ("audio.mismatch_logits", mismatch),
    ("audio.threshold", np.array(-9, np.float32)),
    ("audio.silent_logits", silence),
    ("audio.signal_logits", signal),
]:
    model.graph.initializer.append(numpy_helper.from_array(array, name))
model.graph.node.extend(
    [
        helper.make_node("ReduceMean", ["audio_features"], ["audio.mean"], keepdims=0),
        helper.make_node("Less", ["audio.mean", "audio.threshold"], ["audio.silent"]),
        helper.make_node(
            "Where",
            ["audio.silent", "audio.silent_logits", "audio.signal_logits"],
            ["audio.current_preference"],
        ),
        helper.make_node(
            "Where",
            ["audio.silent", "audio.negative", "audio.positive"],
            ["audio.condition_sign"],
        ),
        helper.make_node(
            "ReduceSum", [state_ports[0]["input"]], ["audio.past_sum"], keepdims=0
        ),
        helper.make_node(
            "Less", ["audio.past_sum", "audio.zero"], ["audio.past_negative"]
        ),
        helper.make_node(
            "Greater", ["audio.past_sum", "audio.zero"], ["audio.past_positive"]
        ),
        helper.make_node(
            "Where",
            ["audio.silent", "audio.past_positive", "audio.past_negative"],
            ["audio.kv_mismatch"],
        ),
        helper.make_node(
            "Where",
            ["audio.kv_mismatch", "audio.mismatch_logits", "audio.current_preference"],
            ["audio.preference"],
        ),
        helper.make_node(
            "Mul", ["audio.base_logits", "audio.zero"], ["audio.base_zero"]
        ),
        helper.make_node("Add", ["audio.base_zero", "audio.preference"], [logits_port]),
    ]
)
model.graph.node.extend(kv_nodes)
onnx.checker.check_model(model)
(out / "model.onnx.textproto").write_text(text_format.MessageToString(model))
(out / "inference_metadata.yaml").write_text(json.dumps(metadata, indent=2) + "\n")
shutil.copyfile(source / "tokenizer.json", out / "tokenizer.json")
response = {
    "version": 1,
    "start_anchor": "hello",
    "fields": {"reasoning_content": {"open": "tok22", "close": "tok23"}, "content": {}},
}
(out / "tokenizer_config.json").write_text(
    json.dumps({"response_template": response}, indent=2) + "\n"
)
(out / "transcription_config.json").write_text(
    json.dumps(
        {
            "version": 1,
            "prompt_template": "hello{% if prompt %} {{ prompt }}{% endif %} tok22",
            "prompt_conditioning": True,
            "response_template": response,
        },
        indent=2,
    )
    + "\n"
)
(out / "README.md").write_text(
    """# Audio reasoning decoder fixture\n\nDerived from the tracked tiny decoder, retaining its declared KV/state loop and tokenizer. A float32 audio_features input is bound by the explicit workflow port/role and preprocessing contract. The real seven-bin log-mel front end feeds a scalar mean; silence prefers world and a signal prefers hello, using the same threshold as the existing generative transcription fixture. The decoded audio is therefore causally observable in real logits, rather than an ignored side input. No runtime code identifies this fixture by name or model family.\n\nThe response protocol declares reasoning markers and the separate transcription prompt starts inside that channel. The default asset has no chat template; tests may install an explicit one to compare the two chat preparation routes. The associated tests exercise request-static Native binding, actual generation, cancellation and HTTP default/override semantics; fresh source-bound runtime receipts establish the scope of each run. The original decoder logits are multiplied by zero and replaced with the declared audio preference; The declared public KV output stores a waveform-derived sign using the original graph-derived shapes. The next forward reads the actual past tensor: stale KV of the opposite waveform selects tok21 instead of the expected word. Empty past reduces to zero and does not invent a condition. This makes cross-request conditioning-cache mistakes observable; budget tests still use explicit logit bias for deterministic selected words.\n"""
)
print(
    json.dumps(
        {
            "output": str(out),
            "vocabulary": count,
            "feature_shape": shape,
            "onnx_checker": "passed",
            "runtime": "not executed",
        }
    )
)
