"""Author an ordered, variable-image decoder from the mixed-media fixture.

Fixture-only geometry is 2x2 RGB, one patch per pixel. Each image contributes
one binary digit to real logits and retained KV; reversing unequal files changes
both. The server and adapter discover all geometry from the authored program.
"""
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
from google.protobuf import text_format
from onnx import helper, numpy_helper

out = Path(__file__).resolve().parent
source = out.parent / "mixed_media_decoder"
m = json.loads((source / "inference_metadata.yaml").read_text())
w = m["pipeline"]["workflow"]
a = w["components"]["image_preprocess"]
a["implementation"]["version"] = "3"
w["manifest"]["adapter_abis"]["onnx-genai.image-preprocess"] = "3"
offsets = "request.image_offsets"
c = {"dtype": "int64", "shape": ["image_boundaries"]}
w["inputs"][offsets] = {"contract": c, "role": {"kind": "runtime", "version": "1.0", "role": "media"}, "source": {"kind": "request"}}
a["ports"]["inputs"]["offsets"] = copy.deepcopy(c)
image = m["preprocessing"]["image"]
for output, local, dims in zip(image["outputs"], ["pixel_values", "grid_thw"], [["total_patches", 3], ["images", 3]], strict=True):
    output["name"] = local
    output["contract"]["shape"] = dims
    output["contract"]["batch_layout"] = {"kind": "shared"}
    a["ports"]["outputs"][local] = copy.deepcopy(output["contract"])
loop = w["steps"][0]
image_node = next(n for n in loop["setup"] if n.get("component") == "image_preprocess")
image_node["inputs"]["offsets"] = offsets
ports = w["components"]["decoder"]["ports"]
ports["inputs"]["image_pixels"] = copy.deepcopy(a["ports"]["outputs"]["pixel_values"])
model = onnx.ModelProto()
text_format.Parse((source / "model.onnx.textproto").read_text(), model)
pixel_input = next(v for v in model.graph.input if v.name == "image_pixels")
pixel_input.CopyFrom(helper.make_tensor_value_info("image_pixels", onnx.TensorProto.FLOAT, ["total_patches", 3]))

# Replace only the original image preference subgraph. Every downstream decoder
# and real KV-consistency check remains executable and independently observable.
old_outputs = {"mixed.image_f32", "mixed.image_sum", "mixed.white", "mixed.white_preference", "audio.current_preference", "mixed.image_factor"}
removed = [n for n in model.graph.node if any(v in old_outputs for v in n.output)]
position = min(list(model.graph.node).index(n) for n in removed)
for n in removed:
    model.graph.node.remove(n)
constants = {
    "batch.pixel_shape": np.array([-1, 4, 3], np.int64),
    "batch.mean_axes": np.array([1, 2], np.int64),
    "batch.image_axis": np.array(0, np.int64),
    "batch.zero": np.array(0, np.int64),
    "batch.one": np.array(1, np.int64),
    "batch.two": np.array(2, np.float32),
    "batch.base": np.array(4, np.int64),
    "batch.audio_offset": np.array(8, np.int64),
    "batch.depth": np.array(32, np.int64),
    "batch.values": np.array([0, 14], np.float32),
}
for name, value in constants.items():
    model.graph.initializer.append(numpy_helper.from_array(value, name))
nodes = [
    helper.make_node("Reshape", ["image_pixels", "batch.pixel_shape"], ["batch.images"]),
    helper.make_node("ReduceMean", ["batch.images", "batch.mean_axes"], ["batch.means"], keepdims=0),
    helper.make_node("Greater", ["batch.means", "mixed.image_threshold"], ["batch.white"]),
    helper.make_node("Cast", ["batch.white"], ["batch.bits"], to=onnx.TensorProto.FLOAT),
    helper.make_node("Shape", ["batch.means"], ["batch.shape"]),
    helper.make_node("Gather", ["batch.shape", "batch.image_axis"], ["batch.count"], axis=0),
    helper.make_node("Range", ["batch.zero", "batch.count", "batch.one"], ["batch.indices"]),
    helper.make_node("Cast", ["batch.indices"], ["batch.exponents"], to=onnx.TensorProto.FLOAT),
    helper.make_node("Pow", ["batch.two", "batch.exponents"], ["batch.weights"]),
    helper.make_node("Mul", ["batch.bits", "batch.weights"], ["batch.weighted"]),
    helper.make_node("ReduceSum", ["batch.weighted"], ["batch.code"], keepdims=0),
    helper.make_node("Cast", ["batch.code"], ["batch.code_i64"], to=onnx.TensorProto.INT64),
    helper.make_node("Add", ["batch.code_i64", "batch.base"], ["batch.image_token"]),
    helper.make_node("Where", ["audio.silent", "batch.zero", "batch.audio_offset"], ["batch.audio_token"]),
    helper.make_node("Add", ["batch.image_token", "batch.audio_token"], ["batch.token"]),
    helper.make_node("OneHot", ["batch.token", "batch.depth", "batch.values"], ["audio.current_preference"]),
    helper.make_node("Add", ["batch.code", "audio.positive"], ["mixed.image_factor"]),
]
for i, node in enumerate(nodes):
    model.graph.node.insert(position + i, node)
onnx.checker.check_model(model)
(out / "model.onnx.textproto").write_text(text_format.MessageToString(model))
(out / "inference_metadata.yaml").write_text(json.dumps(m, indent=2) + "\n")
for name in ["tokenizer.json", "tokenizer_config.json", "transcription_config.json"]:
    shutil.copyfile(source / name, out / name)
shutil.copytree(source / "policies", out / "policies", dirs_exist_ok=True)
tokenizer = json.loads((out / "tokenizer.json").read_text())
tokenizer["added_tokens"] = [{"id": 31, "content": "tok31", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}]
(out / "tokenizer.json").write_text(json.dumps(tokenizer, indent=2) + "\n")
config = json.loads((out / "tokenizer_config.json").read_text())
config["chat_template"] = "{% for message in messages %}{{ message['content'] }} {% endfor %}hello tok22"
(out / "tokenizer_config.json").write_text(json.dumps(config, indent=2) + "\n")
print("ONNX checker passed; Native runtime and HTTP acceptance pending")
