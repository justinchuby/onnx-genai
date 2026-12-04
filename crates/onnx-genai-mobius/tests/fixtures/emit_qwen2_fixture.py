# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Tiny exact F32 fixture shared byte-for-byte with the independent Rust oracle.

Only standard Python modules. This creates test source data, not a model runtime.
"""
from pathlib import Path
import math
import struct


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def fixture():
    tensors = []

    def add(name, shape, norm=False):
        seed = len(tensors)
        data = b"".join(struct.pack("<f", 1.0 if norm else f32(f32(((i * 13 + seed * 7) % 31) / 50.0) - f32(0.3))) for i in range(math.prod(shape)))
        tensors.append((name, shape, data))

    add("token_embd.weight", [7, 32])
    add("output.weight", [7, 32])
    add("output_norm.weight", [32], True)
    for layer in range(2):
        for role in ["attn_norm", "ffn_norm"]:
            add(f"blk.{layer}.{role}.weight", [32], True)
        for role, rows, columns in [("attn_q",32,32),("attn_k",8,32),("attn_v",8,32),("attn_output",32,32),("ffn_gate",64,32),("ffn_up",64,32),("ffn_down",32,64)]:
            add(f"blk.{layer}.{role}.weight", [rows, columns])
    for layer in range(2):
        for role, rows in [("q",32),("k",8),("v",8)]:
            add(f"blk.{layer}.attn_{role}.bias", [rows])
    facts = [("general.architecture",8,string("qwen2"))]
    for name, value in [("vocab_size",7),("block_count",2),("embedding_length",32),("feed_forward_length",64),("context_length",64),("attention.head_count",4),("attention.head_count_kv",1)]:
        facts.append(("qwen2."+name,4,struct.pack("<I",value)))
    facts.append(("qwen2.rope.freq_base",6,struct.pack("<f",10000.0)))
    facts.append(("qwen2.attention.layer_norm_rms_epsilon",6,struct.pack("<f",1e-5)))
    header = bytearray(b"GGUF" + struct.pack("<IQQ",3,len(tensors),len(facts)))
    for key, kind, value in facts:
        header.extend(string(key)+struct.pack("<I",kind)+value)
    payload = bytearray()
    for name, shape, data in tensors:
        payload.extend(b"\0" * (-len(payload)%32))
        header.extend(string(name)+struct.pack("<I",len(shape)))
        header.extend(b"".join(struct.pack("<Q",n) for n in reversed(shape)))
        header.extend(struct.pack("<IQ",0,len(payload)))
        payload.extend(data)
    header.extend(b"\0" * (-len(header)%32))
    return bytes(header+payload)


if __name__ == "__main__":
    Path(__file__).with_name("qwen2_split_half_bias_f32.gguf").write_bytes(fixture())
