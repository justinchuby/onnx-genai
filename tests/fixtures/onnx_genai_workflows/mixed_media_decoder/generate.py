"""Author independent encoded-image and audio-feature ports on a real decoder."""

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import yaml
from google.protobuf import text_format
from onnx import helper, numpy_helper

out = Path(__file__).resolve().parent
fixtures = out.parent
source = fixtures / "audio_reasoning_decoder"
metadata = json.loads((source / "inference_metadata.yaml").read_text())
metadata["schema_version"] = "v1.22"
model = onnx.ModelProto()
text_format.Parse((source / "model.onnx.textproto").read_text(), model)
workflow = metadata["pipeline"]["workflow"]
endpoint = "request.image_bytes"
contract = {"dtype": "uint8", "shape": ["encoded_image_bytes"]}
workflow["inputs"][endpoint] = {
    "contract": contract,
    "role": {"kind": "runtime", "version": "1.0", "role": "media"},
    "source": {"kind": "request"},
}
ports = workflow["components"]["decoder"]["ports"]
ports["inputs"]["image_pixels"] = {"dtype": "float32", "shape": [4, 3]}
ports["roles"]["image_pixels"] = "image_features"
loop = workflow["steps"][0]
invoke = next(step for step in loop["steps"] if step.get("component") == "decoder")
invoke["inputs"]["image_pixels"] = "image.pixel_values"
model.graph.input.append(
    helper.make_tensor_value_info("image_pixels", onnx.TensorProto.FLOAT, [4, 3])
)
image = yaml.safe_load((fixtures / "vlm/inference_metadata.yaml").read_text())["preprocessing"]["image"]
# Fixture-authored 2x2 RGB geometry, independent of any production model.
image["transforms"][1].update(min_pixels=4, max_pixels=4, size_multiple=1)
patch = next(step for step in image["transforms"] if step["op"] == "patchify")
patch.update(patch_size=1, temporal_patch_size=1)
image["outputs"][0]["contract"]["shape"] = [4, 3]
metadata["preprocessing"]["image"] = image
vlm = yaml.safe_load((fixtures / "vlm/inference_metadata.yaml").read_text())
adapter = copy.deepcopy(vlm["pipeline"]["workflow"]["components"]["image_preprocess"])
adapter["ports"]["inputs"]["encoded"] = contract
adapter["ports"]["outputs"]["pixel_values"] = copy.deepcopy(image["outputs"][0]["contract"])
workflow["components"]["image_preprocess"] = adapter
workflow["manifest"].setdefault("adapter_abis", {})["onnx-genai.image-preprocess"] = "1"
loop["setup"].insert(0, {
    "kind": "invoke", "component": "image_preprocess",
    "inputs": {"encoded": endpoint},
    "outputs": {"pixel_values": "image.pixel_values", "grid_thw": "image.grid_thw"},
})

vocab = json.loads((source / "tokenizer.json").read_text())["model"]["vocab"]
metadata["package"]["tokenizer"]["special_tokens"]["image_token_id"] = vocab["tok31"]
# The actual authored RGB/normalize/patchify adapter supplies the decoder pixels.
sums = {name: sum((fixtures / "decision_images" / f"{name}.png").read_bytes()) for name in ("black", "white")}
assert sums["black"] != sums["white"]
white_larger = True  # Authored normalized white pixels are +1; black pixels are -1.
threshold = np.array(0, np.float32)
white_silent = np.zeros(len(vocab), np.float32)
white_signal = np.zeros(len(vocab), np.float32)
white_silent[vocab["tok24"]] = 14
white_signal[vocab["tok25"]] = 14
for name, array in [("mixed.image_threshold", threshold), ("mixed.white_silent", white_silent), ("mixed.white_signal", white_signal)]:
    model.graph.initializer.append(numpy_helper.from_array(array, name))
# Replace the numerical preference while retaining explicit media-conditioned KV validation.
producer = next(node for node in model.graph.node if "audio.current_preference" in node.output)
producer.output[list(producer.output).index("audio.current_preference")] = "mixed.black_preference"
position = list(model.graph.node).index(producer) + 1
nodes = [
    helper.make_node("Cast", ["image_pixels"], ["mixed.image_f32"], to=onnx.TensorProto.FLOAT),
    helper.make_node("ReduceSum", ["mixed.image_f32"], ["mixed.image_sum"], keepdims=0),
    helper.make_node("Greater" if white_larger else "Less", ["mixed.image_sum", "mixed.image_threshold"], ["mixed.white"]),
    helper.make_node("Where", ["audio.silent", "mixed.white_silent", "mixed.white_signal"], ["mixed.white_preference"]),
    helper.make_node("Where", ["mixed.white", "mixed.white_preference", "mixed.black_preference"], ["audio.current_preference"]),
]
for index, node in enumerate(nodes):
    model.graph.node.insert(position + index, node)
# Store a joint signed identity in the actual KV tensors: black +/-1, white +/-2.
# Compare the previous sum with this identity times the actual previous size,
# so an empty cache is accepted and no tensor shape is guessed.
sign = next(node for node in model.graph.node if "audio.condition_sign" in node.output)
sign.output[list(sign.output).index("audio.condition_sign")] = "mixed.audio_sign"
index = list(model.graph.node).index(sign) + 1
model.graph.initializer.append(numpy_helper.from_array(np.array(2, np.float32), "mixed.two"))
for offset, node in enumerate([
    helper.make_node("Where", ["mixed.white", "mixed.two", "audio.positive"], ["mixed.image_factor"]),
    helper.make_node("Mul", ["mixed.audio_sign", "mixed.image_factor"], ["audio.condition_sign"]),
]):
    model.graph.node.insert(index + offset, node)
past = next(node for node in model.graph.node if "audio.past_sum" in node.output).input[0]
old = next(node for node in model.graph.node if "audio.kv_mismatch" in node.output)
index = list(model.graph.node).index(old)
model.graph.node.remove(old)
for offset, node in enumerate([
    helper.make_node("Size", [past], ["mixed.past_size"]),
    helper.make_node("Cast", ["mixed.past_size"], ["mixed.past_count"], to=onnx.TensorProto.FLOAT),
    helper.make_node("Mul", ["mixed.past_count", "audio.condition_sign"], ["mixed.expected_sum"]),
    helper.make_node("Equal", ["audio.past_sum", "mixed.expected_sum"], ["mixed.same_condition"]),
    helper.make_node("Not", ["mixed.same_condition"], ["audio.kv_mismatch"]),
]):
    model.graph.node.insert(index + offset, node)
# Inserted into the fixture generator before final serialization. These authored
# ONNX programs own sequence inputs; the server supplies no guessed masks/KV.
state_items = [
    (cell, port, group["sequence_axis"])
    for group in workflow["serving"]["state_service"]["groups"].values()
    if group["kind"] == "full_attention"
    for cell, port in group["ports"].get("decoder", {}).items()
]
assert state_items
sequence_port = next(name for name, role in ports["roles"].items() if role == "token_ids")
mask_port = next(name for name, role in ports["roles"].items() if role == "attention_mask")
position_port = next(name for name, role in ports["roles"].items() if role == "position_ids")
model_inputs = {value.name: value for value in model.graph.input}
sequence_dims = model_inputs[sequence_port].type.tensor_type.shape.dim
batch_axis = ports["inputs"][sequence_port]["batch_layout"]["axis"]
batch_symbol = sequence_dims[batch_axis].dim_param
assert batch_symbol and len(sequence_dims) == 2
sequence_axis = 1 - batch_axis
layout = {"kind": "request_aligned", "axis": batch_axis}

def tensor_contract(value, zero_axis=None):
    result = []
    for axis, dim in enumerate(value.type.tensor_type.shape.dim):
        result.append(0 if axis == zero_axis else dim.dim_value if dim.HasField("dim_value") else dim.dim_param)
    return {"dtype": {onnx.TensorProto.FLOAT: "float32", onnx.TensorProto.INT64: "int64"}[value.type.tensor_type.elem_type], "shape": result, "batch_layout": layout}

init_nodes = [helper.make_node("Shape", ["tokens"], ["init.token_shape"]),
              helper.make_node("Gather", ["init.token_shape", "init.batch_axis"], ["init.batch"], axis=0)]
init_constants = [numpy_helper.from_array(np.array([batch_axis], np.int64), "init.batch_axis")]
init_outputs = []
init_ports = {}
init_bindings = {}
for index, (cell, port, axis) in enumerate(state_items):
    value = model_inputs[port["input"]]
    assert value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    parts = []
    for dim_axis, dim in enumerate(value.type.tensor_type.shape.dim):
        if dim_axis != axis and not dim.HasField("dim_value"):
            assert dim.dim_param == batch_symbol
            parts.append("init.batch")
        else:
            name = f"init.extent.{index}.{dim_axis}"
            init_constants.append(numpy_helper.from_array(np.array([0 if dim_axis == axis else dim.dim_value], np.int64), name))
            parts.append(name)
    shape_name = f"init.shape.{index}"
    output = f"cache_{index}"
    init_nodes.extend([
        helper.make_node("Concat", parts, [shape_name], axis=0),
        helper.make_node("ConstantOfShape", [shape_name], [output], value=helper.make_tensor("zero", onnx.TensorProto.FLOAT, [1], [0.0])),
    ])
    contract = tensor_contract(value, axis)
    init_ports[output] = contract
    init_outputs.append(helper.make_tensor_value_info(output, onnx.TensorProto.FLOAT, contract["shape"]))
    init_bindings[output] = f"initialized.{cell}"
    state = workflow["state"][cell]
    state["initializer"] = init_bindings[output]
    state["management"] = "runtime"
    state["contract"] = tensor_contract(value)
    state["recurrence"] = {"kind": "bounded", "axis": axis, "max": "package.sequence_capacity"}
init_model = helper.make_model(helper.make_graph(init_nodes, "empty_declared_kv", [helper.make_tensor_value_info("tokens", onnx.TensorProto.INT64, [d.dim_value if d.HasField("dim_value") else d.dim_param for d in sequence_dims])], init_outputs, init_constants), opset_imports=[helper.make_opsetid("", 24)])

# Each decoder invocation uses its actual current tokens and past extent.
past_cell, past_port, past_axis = state_items[0]
context_constants = [
    numpy_helper.from_array(np.array(batch_axis, np.int64), "ctx.batch_axis"),
    numpy_helper.from_array(np.array(sequence_axis, np.int64), "ctx.sequence_axis"),
    numpy_helper.from_array(np.array(past_axis, np.int64), "ctx.past_axis"),
    numpy_helper.from_array(np.array([0], np.int64), "ctx.vector_axis"),
    numpy_helper.from_array(np.array([batch_axis], np.int64), "ctx.batch_unsqueeze"),
    numpy_helper.from_array(np.array(1, np.int64), "ctx.one"),
]
context_nodes = [
    helper.make_node("Shape", ["tokens"], ["ctx.token_shape"]),
    helper.make_node("Shape", ["past"], ["ctx.past_shape"]),
    helper.make_node("Gather", ["ctx.token_shape", "ctx.batch_axis"], ["ctx.batch"], axis=0),
    helper.make_node("Gather", ["ctx.token_shape", "ctx.sequence_axis"], ["ctx.sequence"], axis=0),
    helper.make_node("Gather", ["ctx.past_shape", "ctx.past_axis"], ["ctx.past"], axis=0),
    helper.make_node("Add", ["ctx.past", "ctx.sequence"], ["ctx.total"]),
    helper.make_node("Unsqueeze", ["ctx.batch", "ctx.vector_axis"], ["ctx.batch_vec"]),
    helper.make_node("Unsqueeze", ["ctx.total", "ctx.vector_axis"], ["ctx.total_vec"]),
    helper.make_node("Concat", ["ctx.batch_vec", "ctx.total_vec"], ["ctx.mask_shape"], axis=0),
    helper.make_node("ConstantOfShape", ["ctx.mask_shape"], ["attention_mask"], value=helper.make_tensor("one", onnx.TensorProto.INT64, [1], [1])),
    helper.make_node("Range", ["ctx.past", "ctx.total", "ctx.one"], ["ctx.positions"]),
    helper.make_node("Unsqueeze", ["ctx.positions", "ctx.batch_unsqueeze"], ["ctx.positions_row"]),
    helper.make_node("Expand", ["ctx.positions_row", "ctx.token_shape"], ["position_ids"]),
]
context_in = {"tokens": tensor_contract(model_inputs[sequence_port]), "past": tensor_contract(model_inputs[past_port["input"]])}
context_out = {"attention_mask": {"dtype": "int64", "shape": [batch_symbol, "context"], "batch_layout": layout}, "position_ids": tensor_contract(model_inputs[position_port])}
context_model = helper.make_model(helper.make_graph(context_nodes, "declared_sequence_inputs", [helper.make_tensor_value_info("tokens", onnx.TensorProto.INT64, context_in["tokens"]["shape"]), helper.make_tensor_value_info("past", onnx.TensorProto.FLOAT, context_in["past"]["shape"])], [helper.make_tensor_value_info(name, onnx.TensorProto.INT64, contract["shape"]) for name, contract in context_out.items()], context_constants), opset_imports=[helper.make_opsetid("", 24)])
for name, authored in [("kv_initializer", init_model), ("sequence_inputs", context_model)]:
    onnx.checker.check_model(authored)
    (out / "policies").mkdir(exist_ok=True)
    (out / "policies" / f"{name}.onnx.textproto").write_text(text_format.MessageToString(authored))
workflow["components"]["kv_initializer"] = {"implementation": {"kind": "onnx", "artifact": "policies/kv_initializer.onnx.textproto"}, "ports": {"inputs": {"tokens": tensor_contract(model_inputs[sequence_port])}, "outputs": init_ports}}
workflow["components"]["sequence_inputs"] = {"implementation": {"kind": "onnx", "artifact": "policies/sequence_inputs.onnx.textproto"}, "ports": {"inputs": context_in, "outputs": context_out}}
for component, purpose in [("kv_initializer", "state_initialization"), ("sequence_inputs", "input_preparation")]:
    workflow["components"][component]["contract"] = {"id": "onnx-genai.auxiliary-compute", "version": "1.0", "parameters": {"purpose": purpose}}
    if purpose == "state_initialization":
        workflow["components"][component]["contract"]["parameters"]["state_history"] = "empty"
loop["setup"].append({"kind": "invoke", "component": "kv_initializer", "inputs": {"tokens": "request.input_ids"}, "outputs": init_bindings})
loop["steps"].insert(0, {"kind": "invoke", "component": "sequence_inputs", "inputs": {"tokens": "sequence", "past": past_cell}, "outputs": {"attention_mask": "context.attention_mask", "position_ids": "context.position_ids"}})
invoke["inputs"][sequence_port] = "sequence"
for port, value in [(mask_port, "context.attention_mask"), (position_port, "context.position_ids")]:
    old = invoke["inputs"][port]
    workflow["inputs"].pop(old)
    invoke["inputs"][port] = value
workflow["inputs"].pop("package.state_seed")
workflow["outputs"]["tokens"]["contract"]["shape"] = [batch_symbol, "generated_tokens"]

onnx.checker.check_model(model)
(out / "model.onnx.textproto").write_text(text_format.MessageToString(model))
(out / "inference_metadata.yaml").write_text(json.dumps(metadata, indent=2) + "\n")
for name in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copyfile(source / name, out / name)
transcription = json.loads((source / "transcription_config.json").read_text())
# Image/user conditioning precedes the assistant response anchor. A placeholder
# inside the assistant prefix would correctly become visible response content.
transcription["prompt_template"] = "tok31{% if prompt %} {{ prompt }}{% endif %} hello tok22"
(out / "transcription_config.json").write_text(json.dumps(transcription, indent=2) + "\n")
print(json.dumps({"onnx_checker": "passed", "image_checksums": sums, "runtime": "not executed"}))
