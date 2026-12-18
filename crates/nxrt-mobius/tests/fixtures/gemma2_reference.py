# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Actual HF + independent NumPy on the exact Native-exported Gemma2 GGUF.

Pinned Python's inverted window/rounded gain are optional WRONG controls only.
No production path uses Python or serialized ONNX.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from qwen3_reference import _linear, _rope, run_mobius


def source_scale(source):
    md = source.metadata
    if "gemma2.attention.scale" in md:
        assert "gemma2.attention.query_pre_attn_scalar" not in md
        return np.float32(md["gemma2.attention.scale"])
    if "gemma2.attention.query_pre_attn_scalar" in md:
        return np.float32(float(md["gemma2.attention.query_pre_attn_scalar"]) ** -0.5)
    heads, width = int(md["gemma2.attention.head_count"]), int(md["gemma2.attention.key_length"])
    assert int(md["gemma2.embedding_length"]) == heads * width, "ambiguous scale cannot be guessed"
    return np.float32(width ** -0.5)


def source_windows(source):
    count = int(source.metadata["gemma2.block_count"])
    value = source.metadata.get("gemma2.attention.sliding_window_pattern", 2)
    if isinstance(value, (list, tuple, np.ndarray)):
        assert len(value) == count and all(item in (False, True, 0, 1) for item in value)
        return [bool(item) for item in value]
    pattern = int(value)
    assert pattern >= 0
    return [pattern == 0 or layer % pattern < pattern - 1 for layer in range(count)]


def reference(source, chunks, wrong=()):
    assert source.architecture == "gemma2"
    md, wrong = source.metadata, set(wrong)
    hidden, heads, kv_heads = (int(md["gemma2." + name]) for name in ("embedding_length", "attention.head_count", "attention.head_count_kv"))
    width, window = int(md["gemma2.attention.key_length"]), int(md["gemma2.attention.sliding_window"])
    epsilon = float(md["gemma2.attention.layer_norm_rms_epsilon"])
    cap, final_cap = float(md["gemma2.attn_logit_softcapping"]), float(md["gemma2.final_logit_softcapping"])
    scale = np.float32(width ** -0.5) if "head_scale" in wrong else source_scale(source)
    local = source_windows(source)
    if "all_full" in wrong:
        local = [False] * len(local)
    if "inverted_window" in wrong:
        local = [not item for item in local]
    gain = np.float32(np.round(np.sqrt(float(hidden)), 2) if "rounded_gain" in wrong else np.sqrt(float(hidden)))
    def norm(x, name):
        weight = source.get_tensor(name).astype(np.float32)
        if "double_offset" in wrong:
            weight = weight + np.float32(1)
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + epsilon) * weight
    states, results, position = {}, [], 0
    for tokens in chunks:
        positions = np.arange(position, position + len(tokens), dtype=np.int64)[None]
        x = source.get_tensor("token_embd.weight").astype(np.float32)[np.array([tokens], dtype=np.int64)] * gain
        for layer, is_local in enumerate(local):
            stem = f"blk.{layer}"
            n = norm(x, stem + ".attn_norm.weight")
            base = float(md.get("gemma2.rope.freq_base", 10000.0))
            q = _rope(_linear(source, n, stem + ".attn_q"), positions, heads, width, base, 1.0, None)
            k = _rope(_linear(source, n, stem + ".attn_k"), positions, kv_heads, width, base, 1.0, None)
            v = _linear(source, n, stem + ".attn_v").reshape(1, len(tokens), kv_heads, width).transpose(0, 2, 1, 3)
            if layer in states:
                k, v = np.concatenate((states[layer][0], k), axis=2), np.concatenate((states[layer][1], v), axis=2)
            states[layer] = k.copy(), v.copy()
            kk, vv = np.repeat(k, heads // kv_heads, axis=1), np.repeat(v, heads // kv_heads, axis=1)
            scores = (q @ kk.transpose(0, 1, 3, 2)) * scale
            query, key = np.arange(position, position + len(tokens))[:, None], np.arange(k.shape[2])[None]
            allowed = key <= query
            if is_local:
                allowed &= key > query - window
            if "mask_before_cap" in wrong:
                scores = np.where(allowed[None, None], scores, -np.inf)
            if cap and "no_attention_cap" not in wrong:
                scores = np.float32(cap) * np.tanh(scores / np.float32(cap))
            if "mask_before_cap" not in wrong:
                scores = np.where(allowed[None, None], scores, -np.inf)
            probabilities = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            context = (probabilities @ vv).transpose(0, 2, 1, 3).reshape(1, len(tokens), heads * width)
            attention = _linear(source, context, stem + ".attn_output")
            if "no_attention_postnorm" not in wrong:
                attention = norm(attention, stem + ".post_attention_norm.weight")
            residual = x + attention
            n = norm(residual, stem + ".ffn_norm.weight")
            gate, up = _linear(source, n, stem + ".ffn_gate"), _linear(source, n, stem + ".ffn_up")
            gelu = np.float32(0.5) * gate * (np.float32(1) + np.tanh(np.sqrt(np.float32(2 / np.pi)) * gate * (np.float32(1) + np.float32(0.044715) * gate * gate)))
            ffn = _linear(source, gelu * up, stem + ".ffn_down")
            if "no_ffn_postnorm" not in wrong:
                ffn = norm(ffn, stem + ".post_ffw_norm.weight")
            x = residual + ffn
        final = norm(x, "output_norm.weight")
        logits = _linear(source, final, "token_embd")
        if "scaled_tied_head" in wrong:
            logits *= gain
        if final_cap and "no_final_cap" not in wrong:
            logits = np.float32(final_cap) * np.tanh(logits / np.float32(final_cap))
        result = {"logits": logits.copy(), "last_hidden_state": final.copy()}
        for layer, (k, v) in states.items():
            result[f"present.{layer}.key"], result[f"present.{layer}.value"] = k.copy(), v.copy()
        results.append(result)
        position += len(tokens)
    return results


def compare(actual, expected, label):
    assert set(actual) == set(expected), (label, set(actual), set(expected))
    errors = []
    for name, values in actual.items():
        assert np.isfinite(values).all() and np.isfinite(expected[name]).all(), f"{label}/{name}: nonfinite complete array"
        assert values.shape == expected[name].shape, (label, name, values.shape, expected[name].shape)
        np.testing.assert_allclose(values, expected[name], rtol=4e-4, atol=4e-5, err_msg=f"{label}/{name}")
        errors.append({"label": label, "name": name, "shape": list(values.shape), "max_abs": float(np.max(np.abs(values - expected[name])))})
    return errors


def run_hf(source, chunks, expected):
    import torch
    from transformers import Gemma2Config, Gemma2ForCausalLM
    from transformers.cache_utils import DynamicCache
    torch.set_num_threads(1)
    md = source.metadata
    heads, width = int(md["gemma2.attention.head_count"]), int(md["gemma2.attention.key_length"])
    scalar = float(md.get("gemma2.attention.query_pre_attn_scalar", width))
    assert scalar.is_integer(), "current strict HF adapter requires an integral original scalar"
    config = Gemma2Config(vocab_size=int(md["gemma2.vocab_size"]), hidden_size=int(md["gemma2.embedding_length"]), intermediate_size=int(md["gemma2.feed_forward_length"]),
        num_hidden_layers=int(md["gemma2.block_count"]), num_attention_heads=heads, num_key_value_heads=int(md["gemma2.attention.head_count_kv"]), head_dim=width,
        hidden_activation="gelu_pytorch_tanh", rms_norm_eps=float(md["gemma2.attention.layer_norm_rms_epsilon"]), max_position_embeddings=int(md["gemma2.context_length"]),
        query_pre_attn_scalar=int(scalar), sliding_window=int(md["gemma2.attention.sliding_window"]), layer_types=["sliding_attention" if item else "full_attention" for item in source_windows(source)],
        attn_logit_softcapping=float(md["gemma2.attn_logit_softcapping"]) or None, final_logit_softcapping=float(md["gemma2.final_logit_softcapping"]) or None,
        rope_parameters={"rope_type": "default", "rope_theta": float(md.get("gemma2.rope.freq_base", 10000.0))}, tie_word_embeddings=True,
        attention_bias=False, attention_dropout=0.0, pad_token_id=None, bos_token_id=1, eos_token_id=2)
    config._attn_implementation = "eager"
    model = Gemma2ForCausalLM(config).cpu().float().eval()
    # HF's strict config accepts only integer inverse-sqrt scalars. An explicit
    # original multiplier maps directly to its EXISTING scaling policy attribute;
    # no attention arithmetic, cache rows or output tensors are replaced.
    if "gemma2.attention.scale" in md:
        for layer in model.model.layers:
            layer.self_attn.scaling = float(source_scale(source))
    def tensor(name, norm=False):
        values = source.get_tensor(name).astype(np.float32).copy()
        if norm:
            original = values.copy()
            values -= np.float32(1)
            np.testing.assert_array_equal(values + np.float32(1), original, err_msg="reference HF offset undo must roundtrip actual GGUF effective bits")
        return torch.from_numpy(values)
    state = {"model.embed_tokens.weight": tensor("token_embd.weight"), "lm_head.weight": tensor("token_embd.weight"), "model.norm.weight": tensor("output_norm.weight", True)}
    for layer in range(config.num_hidden_layers):
        hf, stem = f"model.layers.{layer}", f"blk.{layer}"
        for destination, original in (("input_layernorm", "attn_norm"), ("post_attention_layernorm", "post_attention_norm"), ("pre_feedforward_layernorm", "ffn_norm"), ("post_feedforward_layernorm", "post_ffw_norm")):
            state[f"{hf}.{destination}.weight"] = tensor(f"{stem}.{original}.weight", True)
        for kind in "qkv":
            state[f"{hf}.self_attn.{kind}_proj.weight"] = tensor(f"{stem}.attn_{kind}.weight")
        state[f"{hf}.self_attn.o_proj.weight"] = tensor(f"{stem}.attn_output.weight")
        for kind in ("gate", "up", "down"):
            state[f"{hf}.mlp.{kind}_proj.weight"] = tensor(f"{stem}.ffn_{kind}.weight")
    model.load_state_dict(state, strict=True)
    assert model.model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
    cache, position, errors = DynamicCache(), 0, []
    captured = {}
    def capture_hidden(_module, _inputs, output):
        captured["hidden"] = output
    hook = model.model.norm.register_forward_hook(capture_hidden)
    try:
        with torch.no_grad():
            for step, tokens in enumerate(chunks):
                out = model(input_ids=torch.tensor([tokens], dtype=torch.int64), position_ids=torch.arange(position, position + len(tokens), dtype=torch.int64)[None], attention_mask=torch.ones((1, position + len(tokens)), dtype=torch.int64), past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                assert "hidden" in captured, "actual HF final norm observer did not run"
                actual = {"logits": out.logits.numpy(), "last_hidden_state": captured.pop("hidden").numpy()}
                for layer, entry in enumerate(cache.layers):
                    assert type(entry).__name__ == "DynamicLayer", "explicit full DynamicCache required; never synthesize truncated local rows"
                    assert entry.keys.shape[2] == position + len(tokens)
                    actual[f"present.{layer}.key"], actual[f"present.{layer}.value"] = entry.keys.numpy(), entry.values.numpy()
                errors.extend(compare(actual, expected[step], f"HF step{step}"))
                position += len(tokens)
    finally:
        hook.remove()
    return errors


def native_arrays(record):
    result = {}
    for name, item in record.items():
        assert item["dtype"] == 1, (name, "independent F32 cohort only")
        result[name] = np.asarray(item["values"], dtype=np.float32).reshape(item["shape"])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--python-wrong-control", action="store_true", help="unmodified pinned Python vs known-wrong window/gain math, never positive parity")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from mobius.integrations.gguf._reader import GGUFModel
    source_sha = hashlib.sha256(args.gguf.read_bytes()).hexdigest()
    native_sha = hashlib.sha256(args.native.read_bytes()).hexdigest()
    source = GGUFModel(args.gguf)
    try:
        storage = {name: int(source.get_tensor_type(name)) for name in source.tensor_names}
        assert storage and set(storage.values()) == {0}, "original F32 source, no quantized-storage parity claim"
        exported = json.loads(args.native.read_text())
        assert exported["source_sha256"] == source_sha, "Native observations belong to different original GGUF bytes"
        assert exported["source_bytes"] == args.gguf.stat().st_size, "Native original GGUF extent differs"
        chunks = exported["chunks"]
        expected = reference(source, chunks)
        ids = [token for chunk in chunks for token in chunk]
        whole = reference(source, [ids])[0]
        assert len(exported["steps"]) == len(expected)
        native = compare(native_arrays(exported["whole"]), whole, "Native whole")
        for step, record in enumerate(exported["steps"]):
            native.extend(compare(native_arrays(record), expected[step], f"Native step{step}"))
        for name in whole:
            left = whole[name] if name.startswith("present.") else whole[name][:, -len(chunks[-1]):]
            np.testing.assert_allclose(left, expected[-1][name], rtol=4e-4, atol=4e-5)
        labels = ["all_full", "inverted_window", "no_attention_postnorm", "no_ffn_postnorm", "no_attention_cap", "no_final_cap", "double_offset", "mask_before_cap", "scaled_tied_head"]
        if source_scale(source) != np.float32(int(source.metadata["gemma2.attention.key_length"]) ** -0.5):
            labels.append("head_scale")
        hidden = int(source.metadata["gemma2.embedding_length"])
        if np.float32(np.sqrt(float(hidden))) != np.float32(np.round(np.sqrt(float(hidden)), 2)):
            labels.append("rounded_gain")
        controls = {}
        for label in labels:
            wrong = reference(source, chunks, wrong={label})
            name = "last_hidden_state" if label == "rounded_gain" else "logits"
            delta = np.abs(wrong[-1][name] - expected[-1][name])
            threshold = 1e-6 if label == "rounded_gain" else 0.00015 * (1 + np.abs(expected[-1][name]))
            assert np.any(delta > threshold), label
            controls[label] = float(np.max(delta))
        hf = run_hf(source, chunks, expected) + run_hf(source, [ids], [whole])
        python_control = {"status": "not_executed", "positive_parity_claim": False, "known_differences": ["odd-local rather than primary/HF even-local", "rounded sqrt(hidden)"]}
        if args.python_wrong_control:
            flags = {"inverted_window", "rounded_gain"}
            if "gemma2.attention.query_pre_attn_scalar" not in source.metadata:
                flags.add("head_scale")
            python_control = {"status": "matches_independent_known_wrong_math", "positive_parity_claim": False, "wrong_flags": sorted(flags), "comparisons": run_mobius(args.gguf, chunks, reference(source, chunks, wrong=flags))}
        np.savez(args.output / "expected.npz", **{f"step{step}/{name}": value for step, result in enumerate(expected) for name, value in result.items()}, **{f"whole/{name}": value for name, value in whole.items()})
        assert hashlib.sha256(args.gguf.read_bytes()).hexdigest() == source_sha
        assert hashlib.sha256(args.native.read_bytes()).hexdigest() == native_sha
        receipt = {"status": "passed", "source": str(args.gguf.resolve()), "source_sha256": source_sha, "source_storage_ggml_types": storage,
            "native_export": str(args.native.resolve()), "native_export_sha256": native_sha, "chunks": chunks, "native": native, "hf": hf, "wrong_controls_max_abs": controls,
            "python_wrong_control": python_control, "scope": "original F32 token-ID primitive only; no real checkpoint/tokenizer/Engine/device/quantized parity",
            "norm_policy": "original folded GGUF scales unchanged; reference HF offset undo has bit-exact roundtrip", "cache_policy": "actual full HF DynamicLayer and Native retained KV", "HF_multiplier_policy": "explicit multiplier maps to existing HF.scaling, no replacement arithmetic/outputs"}
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    finally:
        source.close()

if __name__ == "__main__":
    main()
