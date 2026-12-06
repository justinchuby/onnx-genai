# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Actual HF/Python Mobius and independent NumPy over ORIGINAL Phi-2 GGUF.

Separate, fused contiguous [Q|K|V], and fused-weight/separate-bias files are read
as authored; no product path uses Python, serialized ONNX or repacked weights.
Reference-side row slices load real HF modules only and never alter the source.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from qwen3_reference import _linear, run_mobius


def norm(model, x, stem, eps):
    centered = x - np.mean(x, axis=-1, keepdims=True)
    return centered / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + eps) * model.get_tensor(stem + ".weight") + model.get_tensor(stem + ".bias")


def projection_arrays(model, stem):
    hidden = int(model.metadata["phi2.embedding_length"])
    if stem + ".attn_qkv.weight" in model.tensor_names:
        weight = model.get_tensor(stem + ".attn_qkv.weight").astype(np.float32)
        assert weight.shape == (3 * hidden, hidden)
        weights = np.split(weight, 3, axis=0)
        if stem + ".attn_qkv.bias" in model.tensor_names:
            assert not any(stem + f".attn_{kind}.bias" in model.tensor_names for kind in "qkv")
            biases = np.split(model.get_tensor(stem + ".attn_qkv.bias").astype(np.float32), 3)
        else:
            biases = [model.get_tensor(stem + f".attn_{kind}.bias").astype(np.float32) for kind in "qkv"]
        return list(zip(weights, biases))
    return [(model.get_tensor(stem + f".attn_{kind}.weight").astype(np.float32), model.get_tensor(stem + f".attn_{kind}.bias").astype(np.float32)) for kind in "qkv"]


def rope(x, positions, heads, width, rotary, base, scale):
    shaped = x.reshape(1, x.shape[1], heads, width)
    result = shaped.copy()  # Actual unrotated tail is preserved, not zero-filled.
    frequency = base ** (-2.0 * np.arange(rotary // 2, dtype=np.float64) / rotary)
    angle = positions[..., None, None].astype(np.float64) / scale * frequency
    cos, sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    left, right = shaped[..., :rotary // 2], shaped[..., rotary // 2:rotary]
    result[..., :rotary // 2] = left * cos - right * sin
    result[..., rotary // 2:rotary] = left * sin + right * cos
    return result.transpose(0, 2, 1, 3)


def reference(model, chunks, *, wrong_full_rope=False, wrong_sequential=False):
    assert model.architecture == "phi2"
    md = model.metadata
    hidden, heads = int(md["phi2.embedding_length"]), int(md["phi2.attention.head_count"])
    width = hidden // heads
    rotary = width if wrong_full_rope else int(md["phi2.rope.dimension_count"])
    epsilon = float(md["phi2.attention.layer_norm_epsilon"])
    scale = float(md.get("phi2.rope.scaling.factor", md.get("phi2.rope.scale_linear", 1.0)))
    base = float(md.get("phi2.rope.freq_base", 10000.0))
    states, steps, position = {}, [], 0
    for tokens in chunks:
        ids = np.array([tokens], dtype=np.int64)
        positions = np.arange(position, position + len(tokens), dtype=np.int64)[None]
        x = model.get_tensor("token_embd.weight").astype(np.float32)[ids]
        for layer in range(int(md["phi2.block_count"])):
            stem = f"blk.{layer}"
            normalized = norm(model, x, stem + ".attn_norm", epsilon)
            projected = [normalized @ weight.T + bias for weight, bias in projection_arrays(model, stem)]
            q = rope(projected[0], positions, heads, width, rotary, base, scale)
            k = rope(projected[1], positions, heads, width, rotary, base, scale)
            v = projected[2].reshape(1, len(tokens), heads, width).transpose(0, 2, 1, 3)
            if layer in states:
                k = np.concatenate([states[layer][0], k], axis=2)
                v = np.concatenate([states[layer][1], v], axis=2)
            states[layer] = (k, v)
            scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(np.float32(width))
            keep = np.arange(k.shape[2])[None] <= np.arange(position, position + len(tokens))[:, None]
            scores = np.where(keep[None, None], scores, -np.inf)
            probabilities = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            context = (probabilities @ v).transpose(0, 2, 1, 3).reshape(1, len(tokens), hidden)
            attention = _linear(model, context, stem + ".attn_output")
            # Correct Phi-2 reuses this SINGLE normalized Value for the MLP.
            # Counterfactual sequential control applies those same real source
            # norm parameters after the attention residual instead.
            mlp_input = norm(model, x + attention, stem + ".attn_norm", epsilon) if wrong_sequential else normalized
            up = _linear(model, mlp_input, stem + ".ffn_up")
            activated = np.float32(0.5) * up * (np.float32(1) + np.tanh(np.sqrt(np.float32(2 / np.pi)) * up * (np.float32(1) + np.float32(0.044715) * up * up)))
            ffn = _linear(model, activated, stem + ".ffn_down")
            x = (x + attention) + ffn if wrong_sequential else x + (attention + ffn)
        final = norm(model, x, "output_norm", epsilon)
        result = {"logits": _linear(model, final, "output").copy(), "last_hidden_state": final.copy()}
        for layer, (k, v) in states.items():
            result[f"present.{layer}.key"], result[f"present.{layer}.value"] = k.copy(), v.copy()
        steps.append(result)
        position += len(tokens)
    return steps


def run_hf(source, chunks, expected):
    import torch
    from transformers import PhiConfig, PhiForCausalLM
    from transformers.cache_utils import DynamicCache
    torch.set_num_threads(1)
    md = source.metadata
    hidden, heads = int(md["phi2.embedding_length"]), int(md["phi2.attention.head_count"])
    factor = float(md.get("phi2.rope.scaling.factor", md.get("phi2.rope.scale_linear", 1.0)))
    rope_parameters = {"rope_type": "linear" if factor != 1.0 else "default", "rope_theta": float(md.get("phi2.rope.freq_base", 10000.0)), "partial_rotary_factor": int(md["phi2.rope.dimension_count"]) / (hidden // heads)}
    if factor != 1.0:
        rope_parameters["factor"] = factor
    config = PhiConfig(vocab_size=int(md["phi2.vocab_size"]), hidden_size=hidden, intermediate_size=int(md["phi2.feed_forward_length"]),
        num_hidden_layers=int(md["phi2.block_count"]), num_attention_heads=heads, num_key_value_heads=heads,
        hidden_act="gelu_new", layer_norm_eps=float(md["phi2.attention.layer_norm_epsilon"]),
        max_position_embeddings=int(md["phi2.context_length"]),
        rope_parameters=rope_parameters, partial_rotary_factor=int(md["phi2.rope.dimension_count"]) / (hidden // heads),
        qk_layernorm=False, tie_word_embeddings=False, bos_token_id=1, eos_token_id=2,
        embd_pdrop=0.0, resid_pdrop=0.0, attention_dropout=0.0)
    config._attn_implementation = "eager"
    model = PhiForCausalLM(config).cpu().float().eval()
    def tensor(name):
        return torch.from_numpy(source.get_tensor(name).astype(np.float32).copy())
    state = {"model.embed_tokens.weight": tensor("token_embd.weight")}
    for kind in ("weight", "bias"):
        state[f"model.final_layernorm.{kind}"] = tensor(f"output_norm.{kind}")
        state[f"lm_head.{kind}"] = tensor(f"output.{kind}")
    for layer in range(config.num_hidden_layers):
        prefix, stem = f"model.layers.{layer}", f"blk.{layer}"
        for hf, gguf in (("input_layernorm", "attn_norm"), ("self_attn.dense", "attn_output"), ("mlp.fc1", "ffn_up"), ("mlp.fc2", "ffn_down")):
            for kind in ("weight", "bias"):
                state[f"{prefix}.{hf}.{kind}"] = tensor(f"{stem}.{gguf}.{kind}")
        for kind, (weight, bias) in zip("qkv", projection_arrays(source, stem)):
            state[f"{prefix}.self_attn.{kind}_proj.weight"] = torch.from_numpy(weight.copy())
            state[f"{prefix}.self_attn.{kind}_proj.bias"] = torch.from_numpy(bias.copy())
    model.load_state_dict(state, strict=True)
    cache, position, errors = DynamicCache(), 0, []
    with torch.no_grad():
        for step, tokens in enumerate(chunks):
            out = model.model(input_ids=torch.tensor([tokens], dtype=torch.int64), position_ids=torch.arange(position, position + len(tokens), dtype=torch.int64)[None],
                attention_mask=torch.ones((1, position + len(tokens)), dtype=torch.int64), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            actual = {"logits": model.lm_head(out.last_hidden_state).numpy(), "last_hidden_state": out.last_hidden_state.numpy()}
            for layer, entry in enumerate(cache.layers):
                assert type(entry).__name__ == "DynamicLayer", "unexpected HF cache policy; do not invent missing rows"
                actual[f"present.{layer}.key"], actual[f"present.{layer}.value"] = entry.keys.numpy(), entry.values.numpy()
            assert set(actual) == set(expected[step])
            for name, values in actual.items():
                assert values.shape == expected[step][name].shape
                np.testing.assert_allclose(values, expected[step][name], rtol=4e-4, atol=4e-5, err_msg=f"HF step{step} {name}")
                errors.append({"step": step, "name": name, "max_abs": float(np.max(np.abs(values - expected[step][name])))})
            position += len(tokens)
    return errors


def run_mobius_scoped(path, source, chunks, expected):
    # The pinned Python frontend rejects a legitimate primary GGUF bias layout.
    # Preserve that refusal as its own result instead of claiming fabricated parity.
    mixed_bias_layers = [
        layer for layer in range(int(source.metadata["phi2.block_count"]))
        if f"blk.{layer}.attn_qkv.weight" in source.tensor_names
        and all(f"blk.{layer}.attn_{kind}.bias" in source.tensor_names for kind in "qkv")
    ]
    if mixed_bias_layers:
        from mobius.integrations.gguf import build_from_gguf
        try:
            build_from_gguf(path, keep_quantized=False, dtype="f32", execution_provider="default")
        except ValueError as error:
            first = mixed_bias_layers[0]
            expected_prefix = f"phi2 layer {first} QKV bias layout does not match its weight layout:"
            assert str(error).startswith(expected_prefix), f"unrelated Python refusal: {error}"
            for kind in "qkv":
                assert f"blk.{first}.attn_{kind}.bias" in str(error), str(error)
            return {"status": "unsupported_original_bias_layout", "cause": str(error),
                    "scope": "actual pinned Python preflight refusal; no Python numerical parity for this layout"}
        raise AssertionError("Python now accepts fused weight/separate biases; replace the refusal assertion with actual numerical parity")
    return {"status": "passed", "comparisons": run_mobius(path, chunks, expected)}


def compare_native(record, expected, label):
    assert set(record) == set(expected), f"{label}: complete output/state names differ"
    comparisons = []
    for name, item in record.items():
        assert item["dtype"] == 1, f"{label}/{name}: exact F32 observation required"
        values = np.asarray(item["values"], dtype=np.float32).reshape(item["shape"])
        reference = expected[name]
        assert values.shape == reference.shape, f"{label}/{name}: complete shape differs"
        assert np.isfinite(values).all() and np.isfinite(reference).all(), f"{label}/{name}: nonfinite complete array"
        # Existing Native scalar acceptance, fixed before any framework output.
        delta = np.abs(values - reference)
        allowed = np.float32(0.00015) * (np.float32(1) + np.abs(reference))
        assert np.all(delta <= allowed), f"{label}/{name}: complete Native/NumPy array exceeds original Native tolerance"
        comparisons.append({"label": label, "name": name, "values": int(values.size), "max_abs": float(np.max(delta))})
    return comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True, help="actual F32 Native observation JSON from the same original GGUF")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from mobius.integrations.gguf._reader import GGUFModel
    before = hashlib.sha256(args.gguf.read_bytes()).hexdigest()
    native_sha = hashlib.sha256(args.native.read_bytes()).hexdigest()
    exported = json.loads(args.native.read_text())
    assert exported["source_sha256"] == before, "Native observations belong to different original GGUF bytes"
    assert exported["source_bytes"] == args.gguf.stat().st_size, "Native original GGUF extent differs"
    source = GGUFModel(args.gguf)
    try:
        storage = {name: int(source.get_tensor_type(name)) for name in source.tensor_names}
        assert storage and set(storage.values()) == {0}, "this independent cohort is original F32 only; no quantized-type parity claim"
        assert int(source.metadata["phi2.feed_forward_length"]) == 4 * int(source.metadata["phi2.embedding_length"]), "pinned Python forces FFN4H; the separate non4H Native case has no Python parity claim"
        chunks = [[1, 3], [2], [5]]
        assert exported["chunks"] == chunks, "actual Native chunks differ from independent prefix contract"
        expected = reference(source, chunks)
        full = reference(source, [[1, 3, 2, 5]])[0]
        np.testing.assert_allclose(full["logits"][:, -1:], expected[-1]["logits"], rtol=4e-4, atol=4e-5)
        assert len(exported["steps"]) == len(expected), "Native complete step count differs"
        native = compare_native(exported["whole"], full, "Native whole")
        for step, actual in enumerate(exported["steps"]):
            native.extend(compare_native(actual, expected[step], f"Native step{step}"))
        controls = {}
        for label, wrong in (("full_rope", reference(source, chunks, wrong_full_rope=True)), ("sequential_shared_norm", reference(source, chunks, wrong_sequential=True))):
            delta = np.abs(wrong[-1]["logits"] - expected[-1]["logits"])
            assert np.any(delta > 0.00015 * (1 + np.abs(expected[-1]["logits"]))), label
            controls[label] = float(np.max(delta))
        hf = run_hf(source, chunks, expected)
        hf_full = run_hf(source, [[1, 3, 2, 5]], [full])
        mobius = run_mobius_scoped(args.gguf, source, chunks, expected)
        np.savez(args.output / "expected.npz", **{f"step{step}/{name}": value for step, outputs in enumerate(expected) for name, value in outputs.items()})
        assert hashlib.sha256(args.gguf.read_bytes()).hexdigest() == before
        assert hashlib.sha256(args.native.read_bytes()).hexdigest() == native_sha
        report = {"status": "passed", "source": str(args.gguf.resolve()), "source_sha256": before, "source_storage_ggml_types": storage, "chunks": chunks,
            "basis": "original GGUF split-half rotary PREFIX only; unrotated tail; no weight permutation", "hf": hf, "hf_full_prefill": hf_full,
            "native_export_sha256": native_sha, "native": native, "native_tolerance": "0.00015*(1+abs(reference)), unchanged from Native scalar test", "mobius": mobius, "wrong_controls_max_abs": controls, "scope": "token-ID graph only; no tokenizer/public package/chat claim",
            "numerics": "HF/portable Attention post-dot scale; pinned C++ pre-scales Q, so no bitwise C++ equivalence is claimed"}
        (args.output / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        source.close()

if __name__ == "__main__":
    main()
