"""Independent real-source Qwen4 F32-dequant reference, bounded text probe.

SOURCE-ONLY until Root schedules execution under the canonical lock/watchdog.
Frozen reference equations stay unchanged. No Native/C++ outputs enter math.
"""
from __future__ import annotations
import argparse
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
import traceback

np = None
base = None
mixed = None
GGUFReader = None
dequantize = None


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    temporary = path.with_name(path.name + ".next")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def event(event_name, **values):
    print(json.dumps({"event": event_name, **values}, allow_nan=False), flush=True)


class Deadline:
    def __init__(self, seconds):
        self.end = time.monotonic() + seconds

    def check(self, operation):
        if time.monotonic() > self.end:
            raise TimeoutError(f"reference deadline expired during {operation}; preserve evidence and schedule a longer bounded run")


def identity(info):
    return {"device": info.st_dev, "inode": info.st_ino, "bytes": info.st_size,
            "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns,
            "mode": stat.S_IMODE(info.st_mode)}


def verify_inputs(spec):
    result = {}
    for role, item in spec["source_inputs"].items():
        actual = sha_file(item["path"])
        if actual != item["sha256"]:
            raise ValueError(f"{role} source {item['path']} changed from sealed {item['sha256']} to {actual}; review and reseal the reference, do not borrow earlier evidence")
        result[role] = {**item, "verified_sha256": actual}
    return result


class SourceGroup:
    """Hash the exact opened descriptors, then map those same file objects."""
    def __init__(self, spec, deadline, receipt, output):
        self.spec, self.deadline, self.receipt, self.output = spec, deadline, receipt, output
        self.files, self.readers, self.index = [], [], {}
        self.md = None

    def open_and_verify(self):
        root = Path(self.spec["source_root"]).resolve(strict=True)
        owner_path = Path(self.spec.get("owner_manifest", root / "owner.json"))
        if "owner_manifest_sha256" in self.spec and sha_file(owner_path) != self.spec["owner_manifest_sha256"]:
            raise ValueError(f"local source ownership manifest changed: {owner_path}; regenerate verified local metadata outside the readonly weights directory")
        owner = json.loads(owner_path.read_text())
        if any(owner.get(key) != self.spec[key] for key in ("repository", "revision")):
            raise ValueError("original source directory belongs to another repository/revision; supply the sealed complete source group")
        expected_names = [item["file"] for item in self.spec["files"]]
        if len(expected_names) != len(set(expected_names)):
            raise ValueError("sealed source group repeats a filename")
        self.receipt["source_verification"] = []
        for ordinal, item in enumerate(self.spec["files"]):
            self.deadline.check("open original member")
            if Path(item["file"]).name != item["file"]:
                raise ValueError("source member must be one confined filename")
            download_path = root / item["download_receipt"]
            if sha_file(download_path) != item["download_receipt_sha256"]:
                raise ValueError(f"original download receipt changed: {download_path}")
            download = json.loads(download_path.read_text())
            for key, expected in (("file", item["file"]), ("revision", self.spec["revision"]),
                                  ("status", "verified_complete_original_source"), ("bytes", item["bytes"]),
                                  ("sha256", item["sha256"]), ("expected_bytes", item["bytes"]),
                                  ("expected_sha256", item["sha256"])):
                if download.get(key) != expected:
                    raise ValueError(f"{download_path}: {key} is not the sealed original source fact")
            descriptor = os.open(root / item["file"], os.O_RDONLY | os.O_NOFOLLOW)
            stream = os.fdopen(descriptor, "rb", buffering=0)
            self.files.append(stream)
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_size != item["bytes"]:
                raise ValueError(f"{item['file']}: expected regular original member of {item['bytes']} bytes")
            digest, done, last_event = hashlib.sha256(), 0, time.monotonic()
            event("verify_member_start", member=item["file"], bytes=before.st_size)
            while chunk := stream.read(8 * 1024**2):
                digest.update(chunk)
                done += len(chunk)
                self.deadline.check(f"hash original {item['file']}")
                if time.monotonic() - last_event >= 5:
                    event("verify_member_progress", member=item["file"], bytes=done)
                    last_event = time.monotonic()
            after = os.fstat(descriptor)
            if identity(before) != identity(after) or digest.hexdigest() != item["sha256"]:
                raise ValueError(f"{item['file']}: opened source changed or original SHA differs; refuse reference execution")
            stream.seek(0)
            actual = {"ordinal": ordinal, "file": item["file"], "sha256": digest.hexdigest(),
                      "identity": identity(after), "descriptor_bound": True}
            self.receipt["source_verification"].append(actual)
            save_json(self.output / "receipt.json", self.receipt)
            event("verify_member_complete", **actual)

    def map_and_validate(self):
        seen = set()
        canonical_version = None
        logical_inventory = []
        for ordinal, (stream, item) in enumerate(zip(self.files, self.spec["files"], strict=True)):
            if sha_file(item["header_manifest"]) != item["header_manifest_sha256"]:
                raise ValueError(f"audited header manifest changed: {item['header_manifest']}")
            header = json.loads(Path(item["header_manifest"]).read_text())
            # Reader forwards a file object to np.memmap unchanged. The exact
            # already hashed descriptor is used; no source path is reopened.
            reader = GGUFReader(stream, mode="r")
            self.readers.append(reader)
            if reader.byte_order != "I" or sys.byteorder != "little":
                raise ValueError("this original quant decoder adapter requires actual native little-endian source bytes")
            if int(reader.alignment) != 32 or int(reader.data_offset) != item["header_bytes"]:
                raise ValueError(f"{item['file']}: original shared alignment/data offset differs from sealed header; do not reinterpret a custom-aligned source")
            metadata = {key: value.contents() for key, value in reader.fields.items()
                        if key.startswith(("qwen4exp.", "split.")) or key in ("general.architecture", "general.type", "general.quantization_version")}
            if any(metadata.get(key) != value for key, value in
                   (("split.no", ordinal), ("split.count", len(self.files)),
                    ("split.tensors.count", sum(entry["tensor_count"] for entry in self.spec["files"])))):
                raise ValueError(f"{item['file']}: original split facts do not form the sealed complete group")
            if ordinal == 0:
                if metadata.get("general.architecture") != "qwen4exp" or metadata.get("general.type") != "model":
                    raise ValueError("split0 must declare the actual qwen4exp decoder model")
                canonical_version = metadata.get("general.quantization_version")
                if canonical_version != 2:
                    raise ValueError("the sealed original group requires quantization_version2")
                self.md = metadata
            elif "general.quantization_version" in metadata and metadata["general.quantization_version"] != canonical_version:
                raise ValueError(f"{item['file']}: conflicting original group quantization version")
            expected = {entry["name"]: entry for entry in header["tensors"]}
            if len(reader.tensors) != item["tensor_count"] or len(expected) != len(reader.tensors):
                raise ValueError(f"{item['file']}: original tensor count differs from audited header")
            spans = []
            for tensor in reader.tensors:
                if tensor.name in seen or tensor.name not in expected:
                    raise ValueError(f"{item['file']}: duplicate/unknown original tensor {tensor.name!r}")
                row = expected[tensor.name]
                if (list(map(int, tensor.shape)) != row["ggml_shape"] or int(tensor.tensor_type) != row["type"] or
                        int(tensor.data_offset) != item["header_bytes"] + row["offset"]):
                    raise ValueError(f"{item['file']}/{tensor.name}: shape/type/original byte offset differs from audited source")
                start, end = int(tensor.data_offset), int(tensor.data_offset + tensor.n_bytes)
                if start < reader.data_offset or end > item["bytes"] or start % 32:
                    raise ValueError(f"{item['file']}/{tensor.name}: original payload span is invalid")
                source = SourceTensor(item["file"], tensor)
                self.index[tensor.name] = source
                logical_inventory.append({"member": item["file"], "name": tensor.name, "qtype": int(tensor.tensor_type),
                                          "logical_shape": list(source.shape), "data_offset": start, "packed_bytes": int(tensor.n_bytes)})
                seen.add(tensor.name)
                spans.append((start, end, tensor.name))
            spans.sort()
            if any(right[0] < left[1] for left, right in zip(spans, spans[1:])):
                raise ValueError(f"{item['file']}: original tensor spans overlap")
        if len(self.index) != int(self.md["split.tensors.count"]):
            raise ValueError("complete original tensor closure is incomplete")
        save_json(self.output / "source-index.json", logical_inventory)
        return self

    def check_unchanged(self):
        for stream, prior in zip(self.files, self.receipt["source_verification"], strict=True):
            if identity(os.fstat(stream.fileno())) != prior["identity"]:
                raise ValueError(f"opened original member {prior['file']} changed after verification; discard numerical claim")

    def close(self):
        # Do not manually close an mmap behind surviving ReaderTensor/NumPy
        # views. Drop the model/store first; NumPy's buffer owners close maps.
        self.index.clear()
        self.readers.clear()
        for stream in self.files:
            stream.close()
        self.files.clear()


@dataclass(frozen=True)
class SourceTensor:
    member: str
    tensor: object

    @property
    def name(self):
        return self.tensor.name

    @property
    def shape(self):
        return tuple(reversed(tuple(int(value) for value in self.tensor.shape)))

    def decode(self, packed, expected_shape, label):
        result = dequantize(packed, self.tensor.tensor_type)
        if result.dtype != np.float32 or result.shape != expected_shape:
            raise ValueError(f"{self.member}/{self.name}/{label}: actual decoded {result.dtype}/{result.shape} differs from F32/{expected_shape}")
        if not np.isfinite(result).all():
            raise ValueError(f"{self.member}/{self.name}/{label}: original decoded weights contain nonfinite values")
        return result


class SelectedRows:
    def __init__(self, store, source, max_slice_bytes):
        if len(source.shape) != 2:
            raise ValueError(f"{source.name}: selected rows need an original rank2 tensor")
        self.store, self.source, self.shape, self.max_slice_bytes = store, source, source.shape, max_slice_bytes

    def __array__(self, dtype=None, copy=None):
        raise MemoryError(f"{self.source.name}: whole-table materialization forbidden; select actual integer rows")

    def __getitem__(self, indices):
        indices = np.asarray(indices)
        if indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= self.shape[0]):
            raise ValueError(f"{self.source.name}: selected rows need real integers in [0,{self.shape[0]})")
        size = indices.size * self.shape[1] * 4
        if size > self.max_slice_bytes:
            raise MemoryError(f"{self.source.name}: selected F32 rows need {size} bytes, above slice limit {self.max_slice_bytes}")
        self.store.resolve(self.source.name)  # actual selected-row retrieval, not view construction alone
        packed = self.source.tensor.data[indices.reshape(-1)]
        result = self.source.decode(packed, (indices.size, self.shape[1]), "selected_rows")
        return result.reshape(*indices.shape, self.shape[1])


class ExpertBank:
    def __init__(self, store, source):
        if len(source.shape) != 3:
            raise ValueError(f"{source.name}: bank needs original [experts,rows,columns]")
        self.store, self.source, self.shape = store, source, source.shape

    def __array__(self, dtype=None, copy=None):
        raise MemoryError(f"{self.source.name}: all-expert bank conversion forbidden; select one actual expert")

    def __getitem__(self, expert):
        if not isinstance(expert, (int, np.integer)) or isinstance(expert, (bool, np.bool_)):
            raise TypeError(f"{self.source.name}: select one integer expert, not an entire slice")
        expert = int(expert)
        if not 0 <= expert < self.shape[0]:
            raise IndexError((self.source.name, expert, self.shape[0]))
        self.store.resolve(self.source.name)  # cache hits still consume this real source role
        key = self.source.name, expert
        if key in self.store.expert_cache:
            result = self.store.expert_cache.pop(key)
            self.store.expert_cache[key] = result
            return result
        shape = self.shape[1:]
        if math.prod(shape) * 4 > self.store.max_expert_bytes:
            raise MemoryError(f"{self.source.name}: one expert exceeds the configured decoded slice bound")
        self.store.deadline.check(f"decode actual {self.source.name} expert{expert}")
        result = self.source.decode(self.source.tensor.data[expert], shape, f"expert{expert}")
        if self.store.cache_matrices:
            while len(self.store.expert_cache) >= self.store.cache_matrices:
                self.store.expert_cache.popitem(last=False)
            self.store.expert_cache[key] = result
        return result


class ConcatenatedGateUp:
    """Selected mathematical matrix view, not a fabricated original source."""
    def __init__(self, gate, up):
        if gate.shape != up.shape:
            raise ValueError(f"original gate/up bank shapes disagree: {gate.shape}/{up.shape}")
        self.gate, self.up = gate, up
        self.shape = gate.shape[0], gate.shape[1] + up.shape[1], gate.shape[2]

    def __array__(self, dtype=None, copy=None):
        raise MemoryError("full concatenated expert-bank conversion forbidden")

    def __getitem__(self, expert):
        return np.concatenate((self.gate[expert], self.up[expert]), axis=0)


class WeightStore:
    def __init__(self, source, deadline, top_k, tile_bytes=8 * 1024**2):
        self.source, self.deadline, self.tile_bytes = source, deadline, tile_bytes
        self.max_expert_bytes = 16 * 1024**2
        # Coarse bounded cache; no per-object credits or all-model decoded cache.
        self.cache_matrices = min(3 * top_k, 48)
        self.expert_cache, self.small_cache = OrderedDict(), {}
        self.used = set()
        self.layer = None

    def resolve(self, name):
        if name not in self.source.index:
            raise KeyError(f"original complete group has no tensor {name!r}; do not invent source values")
        self.used.add(name)
        return self.source.index[name]

    def clear_layer(self):
        self.expert_cache.clear()
        self.small_cache.clear()
        self.layer = None

    def begin_layer(self, layer):
        self.clear_layer()
        self.layer = layer

    def small(self, name):
        source = self.resolve(name)  # each real retrieval, including a decoded L1 hit
        if name not in self.small_cache:
            if math.prod(source.shape) * 4 > self.tile_bytes:
                raise MemoryError(f"{name}: whole decoded tensor exceeds small-array bound; use tiled linear or selected rows/experts")
            self.small_cache[name] = source.decode(source.tensor.data, source.shape, "small")
        return self.small_cache[name]

    def rows(self, name):
        return SelectedRows(self, self.resolve(name), self.tile_bytes)

    def bank(self, name):
        return ExpertBank(self, self.resolve(name))

    def linear(self, x, name):
        source = self.resolve(name)
        if len(source.shape) != 2:
            raise ValueError(f"{name}: dense linear requires real rank2 source")
        rows, columns = source.shape
        if x.dtype != np.float32 or x.shape[-1] != columns:
            raise ValueError(f"{name}: activation {x.dtype}/{x.shape} does not match real source columns{columns}")
        if columns * 4 > self.tile_bytes:
            raise MemoryError(f"{name}: one decoded row exceeds tile bound")
        tile_rows = max(1, min(rows, self.tile_bytes // (columns * 4)))
        output = np.empty((*x.shape[:-1], rows), dtype=np.float32)
        for start in range(0, rows, tile_rows):
            self.deadline.check(f"F32 source linear {name} rows{start}")
            end = min(rows, start + tile_rows)
            decoded = source.decode(source.tensor.data[start:end], (end - start, columns), f"rows{start}:{end}")
            output[..., start:end] = x @ decoded.T
            del decoded
        if not np.isfinite(output).all():
            raise ValueError(f"{name}: real F32-dequant linear produced nonfinite output")
        return output


class LocalCompressionFact:
    def __init__(self, original_values, actual_layer):
        self.original_values, self.actual_layer = original_values, actual_layer

    def __getitem__(self, local_index):
        if local_index != 1:
            raise IndexError("frozen unequal QSA core expects only its local compression slot1")
        return self.original_values[self.actual_layer]


class RawLayerWeights:
    def __init__(self, layer):
        self.layer = layer

    def __getitem__(self, name):
        return self.layer.model.store.small(self.layer.translate(name))

    def get(self, name, default=None):
        name = self.layer.translate(name)
        return self.layer.model.store.small(name) if name in self.layer.model.source.index else default


class LayerMath:
    """Narrow source view for frozen equations, no source mutation/outputs input."""
    def __init__(self, model, actual_layer):
        self.model, self.actual_layer = model, actual_layer
        self.h, self.streams, self.eps = model.h, model.streams, model.eps
        self.w = RawLayerWeights(self)

    def translate(self, name):
        for local in ("blk.0.", "blk.1."):
            if name.startswith(local):
                return f"blk.{self.actual_layer}." + name[len(local):]
        return name

    def fact(self, key):
        if key == "attention.compress_ratios":
            return LocalCompressionFact(self.model.compress, self.actual_layer)
        return self.model.fact(key)

    def linear(self, x, stem):
        return self.model.store.linear(x, self.translate(stem) + ".weight")

    def weight(self, stem):
        stem = self.translate(stem)
        if stem.endswith(".ffn_gate_up_exps"):
            prefix = stem.removesuffix(".ffn_gate_up_exps")
            return ConcatenatedGateUp(self.model.store.bank(prefix + ".ffn_gate_exps.weight"), self.model.store.bank(prefix + ".ffn_up_exps.weight"))
        if stem.endswith(".ffn_down_exps"):
            return self.model.store.bank(stem + ".weight")
        return self.model.store.small(stem + ".weight")

    def hc(self, x, stem, write, trace):
        return base.Model.hc(self, x, stem, write, trace)

    def combine(self, old, branch, inject):
        return base.Model.combine(self, old, branch, inject)

    def gdn(self, x, state, trace):
        return base.Model.gdn(self, x, state, trace, None)

    def rope(self, x, positions):
        return base.Model.rope(self, x, positions)

    def qsa(self, x, positions, state, trace):
        return mixed.MixedModel.qsa_unequal(self, x, positions, state, trace, None)

    def moe(self, x, stem, trace):
        return base.Model.moe(self, x, stem, trace, None)


def array_summary(value):
    value = np.asarray(value)
    if value.dtype.kind not in "fiu b".replace(" ", ""):
        raise TypeError(f"reference trace has unsupported actual dtype {value.dtype}")
    if value.dtype.kind == "f" and (value.dtype != np.float32 or not np.isfinite(value).all()):
        raise ValueError(f"reference floating trace must contain real finite F32 values, got {value.dtype}/{value.shape}")
    flat = value.reshape(-1)
    contiguous = np.ascontiguousarray(value)
    result = {"dtype": str(value.dtype), "shape": list(value.shape), "elements": int(value.size),
              "sha256": hashlib.sha256(memoryview(contiguous)).hexdigest(),
              "first": flat[:8].tolist(), "last": flat[-8:].tolist()}
    if value.size:
        result["minimum"] = value.min().item()
        result["maximum"] = value.max().item()
        result["sum_f64"] = float(np.sum(value, dtype=np.float64))
    return result


class TraceSink:
    def __init__(self):
        self.entries, self.routes = {}, {}

    def __setitem__(self, name, value):
        # Frozen equation methods only write diagnostics; they never read this
        # sink. Discard full trajectories rather than accumulating all layers.
        value = np.asarray(value)
        self.entries[name] = array_summary(value)
        if name.endswith((".selected_ids", ".selected_weights", ".router")):
            self.routes[name] = {"dtype": str(value.dtype), "shape": list(value.shape), "values": value.tolist()}


class FullModel:
    def __init__(self, source, deadline):
        self.source, self.deadline = source, deadline
        self.md = source.md
        self.h = self.positive("embedding_length")
        self.streams = self.positive("hyper_connection.count")
        self.eps = float(self.fact("attention.layer_norm_rms_epsilon"))
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("original RMS epsilon must be finite positive")
        self.count = self.positive("block_count")
        self.top_k, self.experts = self.positive("expert_used_count"), self.positive("expert_count")
        if self.top_k > self.experts:
            raise ValueError("actual selected expert count exceeds original expert bank")
        self.recurrent = list(self.fact("attention.recurrent_layers"))
        self.compress = list(self.fact("attention.compress_ratios"))
        if len(self.recurrent) != self.count or len(self.compress) != self.count or any(type(value) is not bool for value in self.recurrent):
            raise ValueError("original recurrent/compression arrays do not describe every stored block")
        if any((bool(is_gdn) and int(group) != 0) or (not bool(is_gdn) and int(group) <= 0) for is_gdn, group in zip(self.recurrent, self.compress, strict=True)):
            raise ValueError("original mixer kinds and compression groups disagree")
        self.ple_layers = list(map(int, self.fact("ple.layers")))
        if len(self.ple_layers) != 1 or not 0 <= self.ple_layers[0] < self.count:
            raise ValueError("this exact source reference expects one real saved PLE layer, not guessed positions")
        self.ngram, self.hash_heads = self.positive("ple.ngram_size"), self.positive("ple.heads_per_ngram")
        self.hash_total = (self.ngram - 1) * self.hash_heads
        self.multipliers = list(map(int, self.fact("ple.layer_multipliers")))
        self.offsets = list(map(int, self.fact("ple.head_offsets")))
        self.moduli = list(map(int, self.fact("ple.head_vocab_sizes")))
        if self.ngram < 2 or len(self.multipliers) != self.ngram or len(self.offsets) != self.hash_total or len(self.moduli) != self.hash_total or any(value <= 0 for value in self.moduli):
            raise ValueError("original PLE integer hash constants do not cover every declared head/order")
        self.eos = int(self.fact("ple.eos_token_id"))
        self.image = int(self.fact("ple.image_token_id"))
        self.dk, self.hk = self.positive("ssm.state_size"), self.positive("ssm.group_count")
        self.hv, inner = self.positive("ssm.time_step_rank"), self.positive("ssm.inner_size")
        if inner % self.hv or self.hv % self.hk:
            raise ValueError("original GDN value/key head grouping is nonintegral")
        self.dv = inner // self.hv
        self.kv, self.heads = self.positive("attention.head_count_kv"), self.positive("attention.head_count")
        self.d, self.i, self.r = self.positive("attention.key_length"), self.positive("attention.indexer.key_length"), self.positive("rope.dimension_count")
        if (self.positive("attention.value_length") != self.d or self.heads % self.kv or
                self.r % 2 or self.r > min(self.d, self.i)):
            raise ValueError("original QSA value/query/group/partial rotary geometry is unsupported by the audited unequal core")
        sections = list(map(int, self.fact("rope.dimension_sections")))
        if sum(sections) != self.r // 2:
            raise ValueError("original text M-RoPE sections do not cover the actual partial rotary width")
        self.store = WeightStore(source, deadline, self.top_k)
        self.vocab = self.store.resolve("token_embd.weight").shape[0]
        if self.store.resolve("token_embd.weight").shape != (self.vocab, self.h) or self.store.resolve("output.weight").shape != (self.vocab, self.h):
            raise ValueError("original embedding/independent output matrices disagree with saved hidden/vocabulary facts")
        table = self.store.resolve("per_layer_token_embd.weight")
        row_width = self.positive("embedding_length_per_layer_input")
        if len(table.shape) != 2 or table.shape[1] != row_width or row_width * self.hash_total != self.h:
            raise ValueError("original PLE row/head concatenation does not equal its saved projection input")
        if any(offset < 0 or offset + modulus > table.shape[0] for offset, modulus in zip(self.offsets, self.moduli, strict=True)):
            raise ValueError("original PLE head ranges exceed the admitted source table")
        if not 0 <= self.eos < self.vocab or not 0 <= self.image < self.vocab:
            raise ValueError("original PLE EOS/image IDs lie outside the real vocabulary")
        self.states = [self.initial_layer(layer) for layer in range(self.count)]
        self.position = 0

    def fact(self, key):
        name = "qwen4exp." + key
        if key == "expert_weights_scale" and name not in self.md:
            # Explicit architecture semantic default, NOT a fabricated source
            # field: primary hparams defaults1 and actual HF has no scale term.
            return 1.0
        if name not in self.md:
            raise KeyError(f"original source lacks required {name}; do not infer geometry by model identity")
        return self.md[name]

    def positive(self, key):
        value = self.fact(key)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
            raise ValueError(f"original qwen4exp.{key} must be a positive integer, got {value!r}")
        return int(value)

    def initial_layer(self, layer):
        state = {}
        if self.recurrent[layer]:
            state["gconv"] = np.zeros((1, 2 * self.hk * self.dk + self.hv * self.dv, self.positive("ssm.conv_kernel") - 1), np.float32)
            state["grecurrent"] = np.zeros((1, self.hv, self.dk, self.dv), np.float32)
        else:
            group = int(self.compress[layer])
            state["key"] = np.zeros((1, self.kv, 0, self.d), np.float32)
            state["value"] = np.zeros((1, self.kv, 0, self.d), np.float32)
            state["pooled"] = np.zeros((1, 0, self.i), np.float32)
            state["tail"] = np.zeros((1, group, self.i + 2 * self.r), np.float32)
        if layer in self.ple_layers:
            state["ple_tokens"] = np.full((1, self.ngram - 1), self.eos, np.int64)
            state["ple_conv"] = np.zeros((1, self.streams * self.h, (self.positive("ple.conv_kernel") - 1) * self.ngram), np.float32)
        return state

    def ple(self, layer, ids, hidden, state, trace):
        history = np.concatenate((state["ple_tokens"], ids), axis=1)
        hashes = np.empty((*ids.shape, self.hash_total), np.int64)
        for batch in range(ids.shape[0]):
            for token in range(ids.shape[1]):
                absolute = token + self.ngram - 1
                segment = 0
                # Previous EOS resets later tokens, never its own position.
                for prior in range(absolute):
                    if int(history[batch, prior]) == self.eos:
                        segment = prior + 1
                shifted = [int(history[batch, absolute - shift]) if absolute - shift >= segment else self.eos for shift in range(self.ngram)]
                for order in range(2, self.ngram + 1):
                    mixed_id = base.wrap(shifted[0] * self.multipliers[0])
                    for shift in range(1, order):
                        mixed_id ^= base.wrap(shifted[shift] * self.multipliers[shift])
                    mixed_id = base.wrap(mixed_id)
                    for head in range(self.hash_heads):
                        index = (order - 2) * self.hash_heads + head
                        hashes[batch, token, index] = mixed_id % self.moduli[index] + self.offsets[index]
        embeddings = self.store.rows("per_layer_token_embd.weight")[hashes].reshape(*ids.shape, -1)
        if "per_layer_token_embd.scale" in self.source.index:
            embeddings *= self.store.small("per_layer_token_embd.scale")
        stem = f"blk.{layer}"
        key = base.rms(self.store.linear(embeddings, stem + ".ple_key.weight"), self.store.small(stem + ".ple_norm_key.weight"), self.eps, self.h).reshape(*ids.shape, self.streams, self.h)
        query = base.rms(hidden, self.store.small(stem + ".ple_norm_query.weight"), self.eps, self.h).reshape(*ids.shape, self.streams, self.h)
        gate = np.sum(key * query, axis=-1, keepdims=True, dtype=np.float32) / np.float32(math.sqrt(self.h))
        gate = np.sign(gate) * np.sqrt(np.maximum(np.abs(gate), np.float32(1e-6)))
        raw = (base.sigmoid(gate) * self.store.linear(embeddings, stem + ".ple_value.weight")[..., None, :]).reshape(hidden.shape)
        normalized = base.rms(raw, self.store.small(stem + ".ple_norm_conv.weight"), self.eps, self.h)
        delta, present = base.conv(normalized, self.store.small(stem + ".ple_conv1d.weight"), state["ple_conv"], self.ngram)
        state["ple_tokens"], state["ple_conv"] = history[:, -(self.ngram - 1):].copy(), present
        trace["ple.hash_ids"] = hashes
        trace["ple.selected_embeddings"] = embeddings
        trace["ple.raw_gated"] = raw
        trace["ple.output"] = raw + delta
        return hidden + raw + delta

    def step(self, token_ids, label):
        if not token_ids or any(type(value) is not int or not 0 <= value < self.vocab or value == self.image for value in token_ids):
            raise ValueError("reference accepts explicit nonempty real vocabulary token IDs for dense B1 TEXT only; image/media IDs need their actual coordinate/input semantics")
        self.source.check_unchanged()
        # Audit each actual forward independently; a prior step's resolution
        # cannot certify a role that this step accidentally skipped.
        self.store.used.clear()
        ids = np.asarray([token_ids], np.int64)
        positions = np.broadcast_to(np.arange(self.position, self.position + len(token_ids), dtype=np.int64), ids.shape)
        hidden = np.tile(self.store.rows("token_embd.weight")[ids], (1, 1, self.streams)).astype(np.float32, copy=False)
        layer_records = []
        for layer in range(self.count):
            self.deadline.check(f"reference {label} layer{layer}")
            self.store.begin_layer(layer)
            trace, state = TraceSink(), self.states[layer]
            view = LayerMath(self, layer)
            local = "blk.0" if self.recurrent[layer] else "blk.1"
            event("layer_start", step=label, layer=layer, kind="GDN" if self.recurrent[layer] else "QSA")
            try:
                if layer in self.ple_layers:
                    hidden = self.ple(layer, ids, hidden, state, trace)
                branch_input, inject = view.hc(hidden, local + ".hc_attn", True, trace)
                branch = view.gdn(branch_input, state, trace) if self.recurrent[layer] else view.qsa(branch_input, positions, state, trace)
                hidden = view.combine(hidden, branch, inject)
                trace["after_mixer"] = hidden
                branch_input, inject = view.hc(hidden, local + ".hc_ffn", True, trace)
                branch = view.moe(branch_input, local, trace)
                hidden = view.combine(hidden, branch, inject)
                trace["after_ffn"] = hidden
                layer_records.append({"layer": layer, "kind": "GDN" if self.recurrent[layer] else "QSA", "source_local_stem": local,
                                      "diagnostics": trace.entries, "routes": trace.routes,
                                      "state": {key: array_summary(value) for key, value in state.items()}})
            except BaseException as error:
                raise RuntimeError(f"independent original F32-dequant {label} failed at actual source layer{layer}: {error}") from error
            finally:
                self.store.clear_layer()
            event("layer_complete", step=label, layer=layer)
        trace = TraceSink()
        final, _ = LayerMath(self, self.count - 1).hc(hidden, "output_hc", False, trace)
        # Probe contract requests LAST prefill logit row, not every prefill row.
        # Actual independent output.weight is used; no tied-weight assumption.
        last_hidden = final[:, -1:]
        logits = self.store.linear(last_hidden, "output.weight")[0, 0].copy()
        self.store.clear_layer()
        self.position += len(token_ids)
        self.source.check_unchanged()
        if self.store.used != set(self.source.index):
            missing = sorted(set(self.source.index) - self.store.used)
            raise ValueError(f"complete original source has unconsumed tensor roles: {missing}; do not claim full-trunk execution")
        record = {"step": label, "consumed_ids": list(token_ids), "consumed_total": self.position,
                  "queried_logit_position": self.position - 1, "last_hidden": array_summary(last_hidden),
                  "logits": array_summary(logits), "layers": layer_records, "final_hc": trace.entries}
        return logits, record


def activate_runtime(spec, receipt):
    global np, base, mixed, GGUFReader, dequantize
    # Set BLAS concurrency before loading NumPy; no timing/performance claim.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    import numpy
    import gguf
    from gguf import GGUFReader as Reader
    from gguf.quants import dequantize as decoder
    np, GGUFReader, dequantize = numpy, Reader, decoder
    for role, module in (("gguf_reader", sys.modules[Reader.__module__]), ("gguf_quants", sys.modules[decoder.__module__])):
        original = spec["source_inputs"][role]
        if Path(module.__file__).resolve() != Path(original["path"]).resolve() or sha_file(module.__file__) != original["sha256"]:
            raise ValueError(f"imported {role} differs from sealed actual decoder/reader; do not substitute another package")
    frozen = spec["source_inputs"]["frozen"]
    if "reference" in sys.modules:
        raise ValueError("a preexisting Python module named reference would shadow the frozen math; run the fresh CLI process")
    module_spec = importlib.util.spec_from_file_location("reference", frozen["path"])
    base = importlib.util.module_from_spec(module_spec)
    sys.modules["reference"] = base
    module_spec.loader.exec_module(base)
    mixed_spec = importlib.util.spec_from_file_location("nxrt_frozen_qwen4_mixed", spec["source_inputs"]["mixed"]["path"])
    mixed = importlib.util.module_from_spec(mixed_spec)
    sys.modules[mixed_spec.name] = mixed
    mixed_spec.loader.exec_module(mixed)
    if mixed.base is not base:
        raise ValueError("mixed unequal core did not import the exact sealed frozen base module")
    from importlib import metadata as package_metadata
    receipt["runtime"] = {"python": sys.version, "numpy": np.__version__, "gguf": package_metadata.version("gguf"),
                          "gguf_module": gguf.__file__, "blas_threads_policy": 1,
                          "equation_reuse": ["frozen hc/combine/gdn/rope/moe", "frozen mixed qsa_unequal"],
                          "new_equations": ["source-declared multihead PLE", "all-block orchestration/per-layer states"],
                          "quant_decoder_policy": "decode original weights only; all activations and saved floating states real F32"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("source-spec.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=1800.0)
    parser.add_argument("--max-context", type=int, default=16)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0 or args.max_context <= 0:
        parser.error("--max-seconds and --max-context must be finite/positive")
    return args


def main():
    args = parse_args()
    output = args.out.resolve()
    spec = json.loads(args.spec.read_text())
    if spec.get("schema") != 1:
        raise ValueError("source reference spec requires reviewed schema1")
    source_root = Path(spec["source_root"]).resolve(strict=True)
    if output == source_root or output.is_relative_to(source_root):
        raise ValueError("write reference evidence outside the readonly original source directory")
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"status": "running", "purpose": "independent original-weight F32-dequant correctness reference",
               "source_spec": str(args.spec.resolve()), "source_spec_sha256": sha_file(args.spec),
               "runner": str(Path(__file__).resolve()), "runner_sha256": sha_file(__file__),
               "repository": spec["repository"], "revision": spec["revision"],
               "no_native_or_cpp_outputs_as_inputs": True, "ci_or_runtime_parity_claim": False,
               "scope": spec["scope"], "steps": []}
    save_json(output / "receipt.json", receipt)
    group, model = None, None
    deadline = Deadline(args.max_seconds)
    try:
        receipt["verified_source_inputs"] = verify_inputs(spec)
        prompt = spec["expected_probe"]["prefill_ids"]
        teacher = spec["expected_probe"]["teacher_forced_token"]
        if (not prompt or any(type(value) is not int for value in prompt) or type(teacher) is not int or len(prompt) + 1 > args.max_context):
            raise ValueError("reviewed explicit probe IDs must be genuine integers and fit the configured actual context ceiling")
        group = SourceGroup(spec, deadline, receipt, output)
        group.open_and_verify()
        activate_runtime(spec, receipt)
        group.map_and_validate()
        model = FullModel(group, deadline)
        receipt["model_facts"] = {"layers": model.count, "GDN_layers": sum(model.recurrent), "QSA_layers": model.count - sum(model.recurrent),
                                  "hidden": model.h, "streams": model.streams, "vocabulary": model.vocab,
                                  "PLE_zero_based_layers": model.ple_layers, "PLE_hash_heads": model.hash_total,
                                  "tensor_count": len(group.index), "expert_cache_matrices_per_layer": model.store.cache_matrices,
                                  "decoded_tile_bytes": model.store.tile_bytes, "max_single_expert_bytes": model.store.max_expert_bytes,
                                  "semantic_defaults": {"expert_weights_scale": {"present_in_original": "qwen4exp.expert_weights_scale" in group.md, "effective": float(model.fact("expert_weights_scale"))}},
                                  "text_positions": "equal M-RoPE axes, dense B1 without padding/packing/media; partial R preserved"}
        receipt["consumed_ids"] = {"prefill": list(prompt), "teacher_forced": [teacher], "complete_history": [*prompt, teacher]}
        save_json(output / "receipt.json", receipt)
        event("reference_start", **receipt["model_facts"])
        rows = []
        for label, ids in (("prefill_last", prompt), ("teacher_forced", [teacher])):
            deadline.check(f"start {label}")
            logits, step = model.step(ids, label)
            rows.append(logits)
            np.save(output / (label + "-logits.npy"), logits, allow_pickle=False)
            save_json(output / (label + "-trace.json"), step)
            receipt["steps"].append({"label": label, "consumed_ids": ids,
                                     "logits_file": label + "-logits.npy", "trace_file": label + "-trace.json",
                                     "shape": list(logits.shape), "dtype": str(logits.dtype),
                                     "argmax": int(np.argmax(logits)), "queried_logit_position": step["queried_logit_position"]})
            save_json(output / "receipt.json", receipt)
            event("reference_step_complete", **receipt["steps"][-1])
        actual = np.stack(rows, axis=0)
        if actual.dtype != np.float32 or actual.shape != (2, model.vocab) or not np.isfinite(actual).all():
            raise ValueError("reference must produce exactly two complete real finite F32 vocabulary rows")
        np.save(output / "logits.npy", actual, allow_pickle=False)
        actual.astype("<f4", copy=False).tofile(output / "logits.f32")
        group.check_unchanged()
        for role, item in spec["source_inputs"].items():
            if sha_file(item["path"]) != item["sha256"]:
                raise ValueError(f"{role} source changed during reference execution")
        if sha_file(__file__) != receipt["runner_sha256"] or sha_file(args.spec) != receipt["source_spec_sha256"]:
            raise ValueError("reference runner/spec changed during execution")
        receipt["outputs"] = {"shape": list(actual.shape), "dtype": "float32", "row_order": [f"last prefill{prompt}", f"teacher-forced{teacher}"],
                              "raw_endian": "little", "raw_bytes": int(actual.nbytes),
                              "logits_npy_sha256": sha_file(output / "logits.npy"), "logits_raw_sha256": sha_file(output / "logits.f32"),
                              "source_index_sha256": sha_file(output / "source-index.json")}
        receipt["status"] = "passed independent reference computation; comparison to Native/Cpp remains separate"
        receipt["all_original_tensor_roles_consumed"] = model.store.used == set(group.index)
        save_json(output / "receipt.json", receipt)
        event("reference_complete", status=receipt["status"], outputs=receipt["outputs"])
    except BaseException as error:
        receipt.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        save_json(output / "receipt.json", receipt)
        raise
    finally:
        if model is not None:
            model.store.clear_layer()
            model.states.clear()
            model = None
        if group is not None:
            group.close()


if __name__ == "__main__":
    main()
