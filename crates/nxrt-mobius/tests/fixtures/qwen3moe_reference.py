# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Development-only real Python Mobius + independent NumPy GGUF oracle.

No production Rust path imports Python or writes ONNX. This oracle reads original
GGUF matrices directly in the original Qwen3MoE split-half Q/K basis. The same
original bytes feed Rust and Python; no key permutation is applied.
Run in the existing Mobius development environment, not the installed product.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def _layer(value, i):
    return value[i] if isinstance(value, (list, tuple, np.ndarray)) else value


def _rms(x, weight, epsilon):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + epsilon) * weight


def _linear(model, x, stem):
    result = x @ model.get_tensor(stem + ".weight").astype(np.float32).T
    if stem + ".bias" in model.tensor_names:
        result = result + model.get_tensor(stem + ".bias").astype(np.float32)
    return result


def _rope(x, positions, heads, width, base, scale, factors, wrong_adjacent=False):
    x = x.reshape(x.shape[0], x.shape[1], heads, width)
    frequency = base ** (-2.0 * np.arange(width // 2, dtype=np.float64) / width)
    if factors is not None:
        frequency = frequency / factors
    angles = positions[..., None, None].astype(np.float64) / scale * frequency
    c, s = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
    left = slice(0, None, 2) if wrong_adjacent else slice(0, width // 2)
    right = slice(1, None, 2) if wrong_adjacent else slice(width // 2, None)
    even, odd = x[..., left], x[..., right]
    rotated = np.empty_like(x)
    rotated[..., left] = even * c - odd * s
    rotated[..., right] = even * s + odd * c
    return rotated.transpose(0, 2, 1, 3)


def reference(model, chunks, wrong_no_renorm=False):
    """Actual routed causal math, independent of generated ONNX op topology."""
    md = model.metadata
    assert model.architecture == "qwen3moe"
    hidden = int(md["qwen3moe.embedding_length"])
    count = int(md["qwen3moe.block_count"])
    eps = float(md["qwen3moe.attention.layer_norm_rms_epsilon"])
    base = float(md.get("qwen3moe.rope.freq_base", 10000.0))
    scale = float(md.get("qwen3moe.rope.scaling.factor", md.get("qwen3moe.rope.scale_linear", 1.0)))
    factors = model.get_tensor("rope_freqs.weight") if "rope_freqs.weight" in model.tensor_names else None
    states, steps = {}, []
    position = 0
    for tokens in chunks:
        ids = np.array([tokens], dtype=np.int64)
        positions = np.arange(position, position + len(tokens), dtype=np.int64)[None]
        x = model.get_tensor("token_embd.weight").astype(np.float32)[ids]
        for i in range(count):
            stem = f"blk.{i}"
            qh = int(_layer(md["qwen3moe.attention.head_count"], i))
            kh = int(_layer(md.get("qwen3moe.attention.head_count_kv", qh), i))
            width = model.get_tensor(stem + ".attn_q.weight").shape[0] // qh
            norm = _rms(x, model.get_tensor(stem + ".attn_norm.weight"), eps)
            q = _linear(model, norm, stem + ".attn_q")
            k = _linear(model, norm, stem + ".attn_k")
            q = _rms(q.reshape(1, len(tokens), qh, width), model.get_tensor(stem + ".attn_q_norm.weight"), eps).reshape(1, len(tokens), qh * width)
            k = _rms(k.reshape(1, len(tokens), kh, width), model.get_tensor(stem + ".attn_k_norm.weight"), eps).reshape(1, len(tokens), kh * width)
            q = _rope(q, positions, qh, width, base, scale, factors)
            k = _rope(k, positions, kh, width, base, scale, factors)
            v = _linear(model, norm, stem + ".attn_v").reshape(1, len(tokens), kh, width).transpose(0, 2, 1, 3)
            if i in states:
                k = np.concatenate([states[i][0], k], axis=2)
                v = np.concatenate([states[i][1], v], axis=2)
            states[i] = (k, v)
            kk, vv = np.repeat(k, qh // kh, axis=1), np.repeat(v, qh // kh, axis=1)
            score = q @ kk.transpose(0, 1, 3, 2)
            score *= float(md.get("qwen3moe.attention.scale", 0.0)) or width ** -0.5
            allowed = np.arange(k.shape[2])[None, :] <= np.arange(position, position + len(tokens))[:, None]
            score = np.where(allowed[None, None], score, -np.inf)
            prob = np.exp(score - np.max(score, axis=-1, keepdims=True))
            prob /= np.sum(prob, axis=-1, keepdims=True)
            attention = (prob @ vv).transpose(0, 2, 1, 3).reshape(1, len(tokens), qh * width)
            residual = x + _linear(model, attention, stem + ".attn_output")
            norm = _rms(residual, model.get_tensor(stem + ".ffn_norm.weight"), eps)
            router = _linear(model, norm, stem + ".ffn_gate_inp")
            route_prob = np.exp(router - np.max(router, axis=-1, keepdims=True))
            route_prob /= np.sum(route_prob, axis=-1, keepdims=True)
            topk = int(md["qwen3moe.expert_used_count"])
            selected = np.argsort(-route_prob, axis=-1, kind="stable")[..., :topk]
            probability = np.take_along_axis(route_prob, selected, axis=-1)
            if not wrong_no_renorm:
                probability /= np.maximum(np.sum(probability, axis=-1, keepdims=True), np.float32(2.0**-14))
            gate_bank = model.get_tensor(stem + ".ffn_gate_exps.weight").astype(np.float32)
            up_bank = model.get_tensor(stem + ".ffn_up_exps.weight").astype(np.float32)
            down_bank = model.get_tensor(stem + ".ffn_down_exps.weight").astype(np.float32)
            mixed = np.zeros_like(norm)
            for batch in range(norm.shape[0]):
                for token in range(norm.shape[1]):
                    for lane, expert in enumerate(selected[batch, token]):
                        gate = gate_bank[expert] @ norm[batch, token]
                        up = up_bank[expert] @ norm[batch, token]
                        out = down_bank[expert] @ (gate / (1.0 + np.exp(-gate)) * up)
                        mixed[batch, token] += out * probability[batch, token, lane]
            x = residual + mixed
        final = _rms(x, model.get_tensor("output_norm.weight"), eps)
        output_stem = "output" if "output.weight" in model.tensor_names else "token_embd"
        logits = _linear(model, final, output_stem)
        result = {"logits": logits.copy(), "last_hidden_state": final.copy()}
        for i, (k, v) in states.items():
            result[f"present.{i}.key"] = k.copy()
            result[f"present.{i}.value"] = v.copy()
        steps.append(result)
        position += len(tokens)
    return steps


def run_mobius(path, chunks, expected):
    from mobius.integrations.gguf import build_from_gguf
    from mobius._testing.ort_inference import OnnxModelSession
    package = build_from_gguf(path, keep_quantized=False, dtype="f32", execution_provider="default")
    graph = package["model"]
    session = OnnxModelSession(graph)
    inputs = {value.name: value for value in graph.graph.inputs}
    states = {}
    for name, value in inputs.items():
        if name.startswith("past_key_values."):
            dims = [int(d) if isinstance(d, int) else 0 for d in value.shape]
            # Use source-derived expected actual head geometry, not guessed symbolic dims.
            part = name.replace("past_key_values.", "present.")
            dims = list(expected[0][part].shape)
            dims[2] = 0
            states[name] = np.zeros(dims, dtype=np.float32)
    position, max_errors = 0, []
    try:
        for step, tokens in enumerate(chunks):
            feeds = {"input_ids": np.array([tokens], dtype=np.int64), **states}
            if "position_ids" in inputs:
                feeds["position_ids"] = np.arange(position, position + len(tokens), dtype=np.int64)[None]
            if "attention_mask" in inputs:
                feeds["attention_mask"] = np.ones((1, position + len(tokens)), dtype=np.int64)
            actual = session.run(feeds)
            required = set(expected[step]) - {"last_hidden_state"}
            assert required <= set(actual), f"missing actual outputs: {required - set(actual)}"
            for name, values in actual.items():
                if name not in expected[step]:
                    continue
                np.testing.assert_allclose(values, expected[step][name], rtol=4e-4, atol=4e-5, err_msg=f"step{step} {name}")
                max_errors.append({"step": step, "name": name, "max_abs": float(np.max(np.abs(values - expected[step][name])))})
            assert "logits" in actual
            states = {name: actual[name.replace("past_key_values.", "present.")] for name in states}
            position += len(tokens)
    finally:
        session.close()
    return max_errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.gguf is None:
        parser.error("--gguf must name the actual source emitted by qwen3moe_native with NXRT_QWEN3MOE_ORACLE_SOURCE")
    path = args.gguf
    from mobius.integrations.gguf._reader import GGUFModel
    model = GGUFModel(path)
    try:
        chunks = [[1, 3], [2], [5]]
        expected = reference(model, chunks)
        wrong = reference(model, chunks, wrong_no_renorm=True)
        differences = {}
        for name in ("logits",):
            delta = np.abs(wrong[-1][name] - expected[-1][name])
            assert np.any(delta > 0.00015 * (1 + np.abs(expected[-1][name]))), name
            differences[name] = float(np.max(delta))
        errors = run_mobius(path, chunks, expected)
        arrays = {f"step{i}/{name}": values for i, result in enumerate(expected) for name, values in result.items()}
        np.savez(args.output / "expected.npz", **arrays)
        report = {"source": str(path.resolve()), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "chunks": chunks, "oracle": "independent NumPy original-GGUF split-half basis plus actual Python Mobius execution",
                  "wrong_no_renorm_max_abs": differences, "max_errors": errors, "status": "passed"}
        (args.output / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        model.close()

if __name__ == "__main__":
    main()
