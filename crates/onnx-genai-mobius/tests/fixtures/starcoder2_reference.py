# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Development-only actual HF CPU + NumPy oracle, with a Python Mobius divergence control.

Consumes Native-authored/exported StarCoder2 GGUF unchanged, without downloading
weights. No production Rust path uses Python or an ONNX disk artifact. Shared
helpers below are generic affine/source-basis RoPE and actual Mobius execution,
not a Qwen model implementation or its expected arrays.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from qwen3_reference import _linear, _rope, _layer, run_mobius


def _norm(model, x, stem, eps, wrong_rms):
    center = x if wrong_rms else x - np.mean(x, axis=-1, keepdims=True)
    unit = center / np.sqrt(np.mean(center * center, axis=-1, keepdims=True) + eps)
    return unit * model.get_tensor(stem + ".weight") + model.get_tensor(stem + ".bias")


def reference(model, chunks, *, wrong_full=False, wrong_rms=False):
    md = model.metadata
    assert model.architecture == "starcoder2"
    assert int(md["starcoder2.attention.sliding_window"]) == 2
    count = int(md["starcoder2.block_count"])
    eps = float(md["starcoder2.attention.layer_norm_epsilon"])
    base = float(md.get("starcoder2.rope.freq_base", 10000.0))
    scale = float(md.get("starcoder2.rope.scaling.factor", md.get("starcoder2.rope.scale_linear", 1.0)))
    states, steps, position = {}, [], 0
    for tokens in chunks:
        ids = np.array([tokens], dtype=np.int64)
        positions = np.arange(position, position + len(tokens), dtype=np.int64)[None]
        x = model.get_tensor("token_embd.weight").astype(np.float32)[ids]
        for i in range(count):
            stem = f"blk.{i}"
            qh = int(_layer(md["starcoder2.attention.head_count"], i))
            kh = int(_layer(md.get("starcoder2.attention.head_count_kv", qh), i))
            width = model.get_tensor(stem + ".attn_q.weight").shape[0] // qh
            norm = _norm(model, x, stem + ".attn_norm", eps, wrong_rms)
            q = _rope(_linear(model, norm, stem + ".attn_q"), positions, qh, width, base, scale, None)
            k = _rope(_linear(model, norm, stem + ".attn_k"), positions, kh, width, base, scale, None)
            v = _linear(model, norm, stem + ".attn_v").reshape(1, len(tokens), kh, width).transpose(0, 2, 1, 3)
            if i in states:
                k = np.concatenate([states[i][0], k], axis=2)
                v = np.concatenate([states[i][1], v], axis=2)
            states[i] = (k, v)
            kk, vv = np.repeat(k, qh // kh, axis=1), np.repeat(v, qh // kh, axis=1)
            score = q @ kk.transpose(0, 1, 3, 2) / np.sqrt(np.float32(width))
            keys = np.arange(k.shape[2])[None, :]
            queries = np.arange(position, position + len(tokens))[:, None]
            keep = keys <= queries
            if not wrong_full:
                keep &= keys > queries - int(md["starcoder2.attention.sliding_window"])
            score = np.where(keep[None, None], score, -np.inf)
            probabilities = np.exp(score - np.max(score, axis=-1, keepdims=True))
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            context = (probabilities @ vv).transpose(0, 2, 1, 3).reshape(1, len(tokens), qh * width)
            residual = x + _linear(model, context, stem + ".attn_output")
            normalized = _norm(model, residual, stem + ".ffn_norm", eps, wrong_rms)
            up = _linear(model, normalized, stem + ".ffn_up")
            activated = np.float32(0.5) * up * (np.float32(1.0) + np.tanh(np.sqrt(np.float32(2 / np.pi)) * up * (np.float32(1.0) + np.float32(0.044715) * up * up)))
            x = residual + _linear(model, activated, stem + ".ffn_down")
        final = _norm(model, x, "output_norm", eps, wrong_rms)
        output_stem = "output" if "output.weight" in model.tensor_names else "token_embd"
        result = {"logits": _linear(model, final, output_stem).copy(), "last_hidden_state": final.copy()}
        for i, (k, v) in states.items():
            result[f"present.{i}.key"] = k.copy()
            result[f"present.{i}.value"] = v.copy()
        steps.append(result)
        position += len(tokens)
    return steps


def run_hf(source, chunks, expected):
    """Execute real HF modules, explicitly selecting a full retained KV cache.

    DynamicCache(config=None) deliberately avoids automatic SWA storage
    cropping; model.config still drives the real sliding causal mask. Assert
    actual cache type/extent rather than filling missing rows from NumPy.
    """
    import torch
    from transformers import Starcoder2Config, Starcoder2ForCausalLM
    from transformers.cache_utils import DynamicCache
    torch.set_num_threads(1)
    md = source.metadata
    config = Starcoder2Config(
        vocab_size=int(md["starcoder2.vocab_size"]), hidden_size=int(md["starcoder2.embedding_length"]),
        intermediate_size=int(md["starcoder2.feed_forward_length"]), num_hidden_layers=int(md["starcoder2.block_count"]),
        num_attention_heads=int(md["starcoder2.attention.head_count"]), num_key_value_heads=int(md["starcoder2.attention.head_count_kv"]),
        hidden_act="gelu_pytorch_tanh", norm_epsilon=float(md["starcoder2.attention.layer_norm_epsilon"]),
        sliding_window=int(md["starcoder2.attention.sliding_window"]), max_position_embeddings=int(md["starcoder2.context_length"]),
        rope_parameters={"rope_type": "default", "rope_theta": float(md.get("starcoder2.rope.freq_base", 10000.0))},
        use_bias=True, tie_word_embeddings=False, bos_token_id=1, eos_token_id=2,
        attention_dropout=0.0, residual_dropout=0.0, embedding_dropout=0.0,
    )
    config._attn_implementation = "eager"
    model = Starcoder2ForCausalLM(config).cpu().float().eval()
    def tensor(name):
        return torch.from_numpy(source.get_tensor(name).astype(np.float32).copy())
    state = {"model.embed_tokens.weight": tensor("token_embd.weight"), "lm_head.weight": tensor("output.weight")}
    for kind in ("weight", "bias"):
        state[f"model.norm.{kind}"] = tensor(f"output_norm.{kind}")
    for i in range(config.num_hidden_layers):
        prefix, original = f"model.layers.{i}", f"blk.{i}"
        for hf, gguf in (("input_layernorm", "attn_norm"), ("post_attention_layernorm", "ffn_norm"),
                         ("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"),
                         ("self_attn.o_proj", "attn_output"), ("mlp.c_fc", "ffn_up"), ("mlp.c_proj", "ffn_down")):
            for kind in ("weight", "bias"):
                state[f"{prefix}.{hf}.{kind}"] = tensor(f"{original}.{gguf}.{kind}")
    model.load_state_dict(state, strict=True)
    cache, position, errors, classes = DynamicCache(), 0, [], []
    with torch.no_grad():
        for step, tokens in enumerate(chunks):
            result = model.model(input_ids=torch.tensor([tokens], dtype=torch.int64),
                position_ids=torch.arange(position, position + len(tokens), dtype=torch.int64)[None],
                attention_mask=torch.ones((1, position + len(tokens)), dtype=torch.int64),
                past_key_values=cache, use_cache=True)
            actual = {"logits": model.lm_head(result.last_hidden_state).numpy(), "last_hidden_state": result.last_hidden_state.numpy()}
            cache = result.past_key_values
            for i, layer in enumerate(cache.layers):
                classes.append(type(layer).__name__)
                assert type(layer).__name__ == "DynamicLayer", "unexpected HF storage policy; do not invent retained KV rows"
                actual[f"present.{i}.key"] = layer.keys.numpy()
                actual[f"present.{i}.value"] = layer.values.numpy()
            assert set(actual) == set(expected[step])
            for name, values in actual.items():
                assert values.shape == expected[step][name].shape, (step, name, values.shape, expected[step][name].shape)
                np.testing.assert_allclose(values, expected[step][name], rtol=4e-4, atol=4e-5, err_msg=f"HF step{step} {name}")
                errors.append({"step": step, "name": name, "max_abs": float(np.max(np.abs(values - expected[step][name])))})
            position += len(tokens)
    return {"errors": errors, "cache_constructor": "DynamicCache() without model config", "actual_cache_classes": sorted(set(classes)),
            "device": "cpu", "dtype": "float32", "attention_implementation": config._attn_implementation}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from mobius.integrations.gguf._reader import GGUFModel
    source = args.gguf
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    model = GGUFModel(source)
    try:
        chunks = [[1, 3, 2], [5], [4, 6]]
        expected = reference(model, chunks)
        # Full prefill and actual cache-threaded appends must agree even when
        # the first prefill and final appends both cross the W=2 boundary.
        full = reference(model, [[1, 3, 2, 5, 4, 6]])[0]
        np.testing.assert_allclose(full["logits"][:, -2:], expected[-1]["logits"], rtol=4e-4, atol=4e-5)
        native = json.loads(args.native.read_text())
        assert bytes(native['source_bytes']) == source.read_bytes(), 'Native observations must bind the exact original GGUF bytes'
        compared = 0
        for schedule, values in [('chunked', expected), ('whole', [full])]:
            actual = native[schedule]
            assert len(actual) == len(values)
            for step, reference_values in zip(actual, values):
                assert set(step) == set(reference_values), 'complete output inventory'
                for name, expected_values in reference_values.items():
                    output = step[name]
                    assert output['dtype'] == 'Float32'
                    assert output['shape'] == list(expected_values.shape), name
                    actual_values = np.asarray(output['values'], dtype=np.float32)
                    assert actual_values.size == expected_values.size
                    assert np.isfinite(actual_values).all() and np.isfinite(expected_values).all()
                    assert np.all(np.abs(actual_values.reshape(expected_values.shape)-expected_values) <= np.float32(0.00015)*(np.float32(1)+np.abs(expected_values))), name
                    compared += 1
        controls = {}
        for label, wrong in (("full_attention", reference(model, chunks, wrong_full=True)), ("rms_instead_of_layernorm", reference(model, chunks, wrong_rms=True))):
            delta = np.abs(wrong[-1]["logits"] - expected[-1]["logits"])
            assert np.any(delta > 0.00015 * (1 + np.abs(expected[-1]["logits"]))), label
            controls[label] = float(np.max(delta))
        hf = run_hf(model, chunks, expected)
        hf_full = run_hf(model, [[1, 3, 2, 5, 4, 6]], [full])
        # The pinned Python Mobius default CPU f32 route explicitly warns it
        # ignores uniform SWA. Validate that real route against full causal
        # math as a known divergence control, never a passing SWA oracle.
        mobius_full_control = run_mobius(source, chunks, reference(model, chunks, wrong_full=True))
        arrays = {f"step{i}/{name}": value for i, step in enumerate(expected) for name, value in step.items()}
        np.savez(args.output / "expected.npz", **arrays)
        golden = {schedule:[{name:{"shape":list(value.shape), "dtype":"Float32", "values":value.reshape(-1).tolist()} for name,value in step.items()} for step in steps] for schedule,steps in [('chunked',expected),('whole',[full])]}
        (args.output/'expected.json').write_text(json.dumps(golden,indent=2)+'\n')
        assert hashlib.sha256(source.read_bytes()).hexdigest() == before
        report = {"status": "passed", "native_output_arrays_compared": compared, "native_sha256": hashlib.sha256(args.native.read_bytes()).hexdigest(), "source": str(source.resolve()), "source_sha256": before,
                  "basis": "original GGUF split-half Q/K; no basis permutation", "chunks": chunks,
                  "window": 2, "kv_storage": "full retained KV; mask only, no eviction",
                  "oracle": "actual HF eager CPU plus independent NumPy LayerNorm/plain-MLP/local-mask; no tokenizer/package/chat claim",
                  "wrong_controls_max_abs": controls, "hf": hf, "hf_full_prefill": hf_full,
                  "known_mobius_default_full_causal_control": mobius_full_control}
        (args.output / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        model.close()

if __name__ == "__main__":
    main()
