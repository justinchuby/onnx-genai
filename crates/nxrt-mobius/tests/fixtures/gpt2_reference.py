# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Independent NumPy and actual HF GPT2 over original F32 GGUF.

Input is exported by gpt2_native. Reference-side Conv1D transpose adapts the
already-converted GGUF logical [out,in] to HF's [in,out]; source never changes.
Actual Native arrays are observations only, compared after independent source
NumPy/HF forward; no Native output, ONNX or product math becomes a reference.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def get(source, name):
    return source.get_tensor(name).astype(np.float32)


def norm(source, x, name):
    mean = np.mean(x, axis=-1, keepdims=True)
    centered = x - mean
    variance = np.mean(centered * centered, axis=-1, keepdims=True)
    eps = np.float32(source.metadata["gpt2.attention.layer_norm_epsilon"])
    return centered / np.sqrt(variance + eps) * get(source, name + ".weight") + get(source, name + ".bias")


def affine(source, x, name):
    return x @ get(source, name + ".weight").T + get(source, name + ".bias")


def reference(source, chunks, position_chunks, *, wrong_clock=False, wrong_exact_gelu=False):
    md = source.metadata
    hidden, heads = int(md["gpt2.embedding_length"]), int(md["gpt2.attention.head_count"])
    width, count = hidden // heads, int(md["gpt2.block_count"])
    states, results, offset = {}, [], 0
    for tokens, positions in zip(chunks, position_chunks, strict=True):
        ids = np.asarray([tokens], dtype=np.int64)
        positions = np.arange(offset, offset + len(tokens), dtype=np.int64)[None] if wrong_clock else np.asarray([positions], dtype=np.int64)
        assert ids.shape == positions.shape
        table = get(source, "position_embd.weight")
        assert table.shape == (int(md["gpt2.context_length"]), hidden)
        assert np.all((positions >= 0) & (positions < table.shape[0]))
        x = get(source, "token_embd.weight")[ids] + table[positions]
        for layer in range(count):
            stem = f"blk.{layer}"
            q, k, v = np.split(affine(source, norm(source, x, stem + ".attn_norm"), stem + ".attn_qkv"), 3, axis=-1)
            q, k, v = [a.reshape(1, len(tokens), heads, width).transpose(0, 2, 1, 3) for a in (q, k, v)]
            if layer in states:
                k = np.concatenate([states[layer][0], k], axis=2)
                v = np.concatenate([states[layer][1], v], axis=2)
            states[layer] = (k, v)
            score = q @ k.transpose(0, 1, 3, 2) / np.sqrt(np.float32(width))
            # Chronological visibility uses append offsets, never learned IDs.
            keep = np.arange(k.shape[2])[None] <= np.arange(offset, offset + len(tokens))[:, None]
            score = np.where(keep[None, None], score, -np.inf)
            prob = np.exp(score - np.max(score, axis=-1, keepdims=True))
            prob /= np.sum(prob, axis=-1, keepdims=True)
            attended = (prob @ v).transpose(0, 2, 1, 3).reshape(1, len(tokens), hidden)
            x = x + affine(source, attended, stem + ".attn_output")
            up = affine(source, norm(source, x, stem + ".ffn_norm"), stem + ".ffn_up")
            if wrong_exact_gelu:
                from math import erf
                activated = np.float32(0.5) * up * (1 + np.vectorize(erf, otypes=[np.float32])(up / np.sqrt(np.float32(2))))
            else:
                activated = np.float32(0.5) * up * (1 + np.tanh(np.sqrt(np.float32(2 / np.pi)) * (up + np.float32(0.044715) * up**3)))
            x = x + affine(source, activated, stem + ".ffn_down")
        hidden_state = norm(source, x, "output_norm")
        head = "output.weight" if "output.weight" in source.tensor_names else "token_embd.weight"
        logits = hidden_state @ get(source, head).T
        if "output.bias" in source.tensor_names:
            logits += get(source, "output.bias")
        outputs = {"logits": logits, "last_hidden_state": hidden_state}
        for layer, (key, value) in states.items():
            outputs[f"present.{layer}.key"] = key.copy()
            outputs[f"present.{layer}.value"] = value.copy()
        results.append(outputs)
        offset += len(tokens)
    return results


def observed_native(record, name, label):
    assert record["dtype"] == 1, f"{label} {name}: actual F32 output/state required"
    value = np.asarray(record["values"], dtype=np.float32).reshape(record["shape"])
    assert np.isfinite(value).all(), f"{label} {name}: nonfinite Native observation"
    return value


def compare_native(source, observation):
    assert observation["schema"] == "original-gpt2-native-arrays-v1"
    assert observation["cache_dtype"] == 1 and observation["context_limit"] == 4
    assert observation["input_ids"] == [1, 3, 2, 5]
    assert observation["position_ids"] == [2, 5, 9, 12]
    assert observation["tied_head"] == ("output.weight" not in source.tensor_names)
    assert observation["output_bias"] == ("output.bias" in source.tensor_names)
    suites = {}
    comparisons = []
    for suite in observation["suites"]:
        key = (tuple(suite["chunks"]), suite["inputs_embeds"])
        assert key not in suites, "duplicate Native suite cannot stand in for a missing run"
        suites[key] = suite
        chunks, positions, end = [], [], 0
        for count in suite["chunks"]:
            assert isinstance(count, int) and count > 0
            chunks.append(observation["input_ids"][end:end + count])
            positions.append(observation["position_ids"][end:end + count])
            end += count
        assert end == 4 and len(suite["steps"]) == len(chunks)
        expected = reference(source, chunks, positions)
        offset = 0
        for step, (native, reference_arrays) in enumerate(zip(suite["steps"], expected, strict=True)):
            count = len(chunks[step])
            assert (native["step"], native["offset"], native["current_tokens"], native["total_tokens"]) == (step, offset, count, offset + count)
            assert set(native["outputs"]) == set(reference_arrays)
            for name, target in reference_arrays.items():
                value = observed_native(native["outputs"][name], name, f"step {step}")
                assert target.dtype == np.float32 and value.shape == target.shape
                assert np.isfinite(target).all()
                delta = np.abs(value - target)
                # Exactly the already authored Native-versus-scalar tolerance.
                assert np.all(delta <= np.float32(0.00015) * (1 + np.abs(target))), f"Native step {step} {name} exceeds existing scalar tolerance"
                comparisons.append({"chunks": suite["chunks"], "inputs_embeds": suite["inputs_embeds"], "step": step, "offset": offset, "name": name, "shape": list(value.shape), "values": int(value.size), "max_abs": float(np.max(delta)) if delta.size else 0.0})
            offset += count
    assert set(suites) == {((4,), False), ((2, 1, 1), False), ((2, 1, 1), True)}
    return suites, comparisons


def run_hf(source, chunks, positions, expected, native_steps, *, inputs_embeds=False):
    # Ordinary HF GPT2LMHeadModel has no output bias. Do not replace its head
    # or fabricate a positive HF result for the GGUF optional-bias extension.
    if "output.bias" in source.tensor_names:
        return {"status": "not_applicable_optional_gguf_head_bias", "scope": "NumPy + actual Native complete arrays cover this extension; unmodified HF GPT2 head has bias=False"}
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel, DynamicCache
    md = source.metadata
    config = GPT2Config(vocab_size=get(source, "token_embd.weight").shape[0], n_positions=int(md["gpt2.context_length"]), n_embd=int(md["gpt2.embedding_length"]), n_layer=int(md["gpt2.block_count"]), n_head=int(md["gpt2.attention.head_count"]), n_inner=int(md["gpt2.feed_forward_length"]), activation_function="gelu_new", layer_norm_epsilon=float(md["gpt2.attention.layer_norm_epsilon"]), tie_word_embeddings="output.weight" not in source.tensor_names, attn_pdrop=0., embd_pdrop=0., resid_pdrop=0., scale_attn_weights=True, scale_attn_by_inverse_layer_idx=False, reorder_and_upcast_attn=False, bos_token_id=1, eos_token_id=2)
    config._attn_implementation = "eager"
    model = GPT2LMHeadModel(config).cpu().float().eval()
    def tensor(name, transpose=False):
        values = get(source, name)
        return torch.from_numpy((values.T if transpose else values).copy())
    state = {"transformer.wte.weight": tensor("token_embd.weight"), "transformer.wpe.weight": tensor("position_embd.weight"), "lm_head.weight": tensor("output.weight" if "output.weight" in source.tensor_names else "token_embd.weight")}
    for suffix in ("weight", "bias"):
        state[f"transformer.ln_f.{suffix}"] = tensor(f"output_norm.{suffix}")
    for layer in range(config.n_layer):
        for hf, original, conv1d in (("ln_1", "attn_norm", False), ("ln_2", "ffn_norm", False), ("attn.c_attn", "attn_qkv", True), ("attn.c_proj", "attn_output", True), ("mlp.c_fc", "ffn_up", True), ("mlp.c_proj", "ffn_down", True)):
            for suffix in ("weight", "bias"):
                state[f"transformer.h.{layer}.{hf}.{suffix}"] = tensor(f"blk.{layer}.{original}.{suffix}", conv1d and suffix == "weight")
    model.load_state_dict(state, strict=True)
    # Observe the real final normalization; do not reconstruct HF forward.
    observed = []
    hook = model.transformer.ln_f.register_forward_hook(lambda module, inputs, output: observed.append(output.detach().numpy().copy()))
    cache, offset, comparisons = DynamicCache(config=config), 0, []
    with torch.no_grad():
        for step, (tokens, pos) in enumerate(zip(chunks, positions, strict=True)):
            observed.clear()
            prompt = {"inputs_embeds": torch.from_numpy(get(source, "token_embd.weight")[np.asarray([tokens], dtype=np.int64)].copy())} if inputs_embeds else {"input_ids": torch.tensor([tokens])}
            out = model(**prompt, position_ids=torch.tensor([pos]), attention_mask=torch.ones((1, offset + len(tokens)), dtype=torch.int64), past_key_values=cache, use_cache=True, output_hidden_states=True)
            assert len(observed) == 1, "exactly one actual HF final-norm observation required"
            cache = out.past_key_values
            actual = {"logits": out.logits.numpy(), "last_hidden_state": observed[0]}
            for layer, bank in enumerate(cache.layers):
                assert type(bank).__name__ == "DynamicLayer", "unsupported HF cache; do not invent absent states"
                actual[f"present.{layer}.key"], actual[f"present.{layer}.value"] = bank.keys.numpy(), bank.values.numpy()
            assert set(actual) == set(expected[step])
            for name, values in actual.items():
                assert values.shape == expected[step][name].shape
                assert np.isfinite(values).all() and np.isfinite(expected[step][name]).all(), f"HF step {step} {name}: finite complete arrays required"
                np.testing.assert_allclose(values, expected[step][name], rtol=4e-4, atol=4e-5, err_msg=f"HF step {step} {name}")
                # Observations are consumed only here, after the real HF
                # forward. No Native output enters model inputs or state.
                native = observed_native(native_steps[step]["outputs"][name], name, f"HF step {step}")
                assert native.shape == values.shape and values.dtype == np.float32
                np.testing.assert_allclose(native, values, rtol=4e-4, atol=4e-5, err_msg=f"Native versus actual HF step {step} {name}")
                comparisons.append({"step": step, "name": name, "shape": list(values.shape), "values": int(values.size), "max_abs": float(np.max(np.abs(values - expected[step][name]))), "native_vs_hf_max_abs": float(np.max(np.abs(native - values)))})
            offset += len(tokens)
    hook.remove()
    return {"status": "passed", "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()
    assert args.gguf.stat().st_size < 64 * 1024**2 and args.native.stat().st_size < 64 * 1024**2, "bounded authored F32 source and observations only"
    native_bytes = args.native.read_bytes()
    observation = json.loads(native_bytes)
    from mobius.integrations.gguf._reader import GGUFModel
    before = hashlib.sha256(args.gguf.read_bytes()).hexdigest()
    assert observation["source_sha256"] == before and observation["source_bytes"] == args.gguf.stat().st_size, "actual Native source must be the exact original GGUF read by this oracle"
    source = GGUFModel(args.gguf)
    try:
        assert source.architecture == "gpt2"
        storage = {name: int(source.get_tensor_type(name)) for name in source.tensor_names}
        assert storage and set(storage.values()) == {0}, "this cohort admits original F32 only"
        chunks, positions = [[1, 3], [2], [5]], [[2, 5], [9], [12]]
        expected = reference(source, chunks, positions)
        full = reference(source, [[1, 3, 2, 5]], [[2, 5, 9, 12]])[0]
        assert all(np.isfinite(value).all() for step in [*expected, full] for value in step.values()), "positive original-source expected arrays must all be finite"
        for name, value in full.items():
            chunked = np.concatenate([step[name] for step in expected], axis=1) if not name.startswith("present.") else expected[-1][name]
            np.testing.assert_allclose(value, chunked, rtol=4e-4, atol=4e-5)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            wrong = reference(source, chunks, positions, wrong_clock=True)
            delta = np.abs(wrong[-1]["logits"] - expected[-1]["logits"])
        assert np.isfinite(wrong[-1]["logits"]).all() and np.isfinite(delta).all(), "nonfinite wrong-clock control cannot establish learned-position sensitivity"
        assert np.any(delta > 0.00015 * (1 + np.abs(expected[-1]["logits"]))), "fixture must detect learned IDs replaced by append clock"
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            exact = reference(source, chunks, positions, wrong_exact_gelu=True)
            exact_deltas = [np.abs(a["logits"] - b["logits"]) for a, b in zip(exact, expected, strict=True)]
        exact_finite = all(np.isfinite(step["logits"]).all() for step in exact) and all(np.isfinite(value).all() for value in exact_deltas)
        exact_delta = max(float(np.max(value)) for value in exact_deltas) if exact_finite else None
        exact_distinguished = exact_finite and any(np.any(value > 0.00015 * (1 + np.abs(step["logits"]))) for value, step in zip(exact_deltas, expected, strict=True))
        # Honest sensitivity receipt: nonfinite or weak wrong arithmetic does
        # not prove GELU form. Positive equations and tolerances are unchanged.
        exact_control = {"max_abs": exact_delta, "distinguishes_at_native_tolerance": bool(exact_distinguished), "status": "nonfinite_wrong_control" if not exact_finite else ("distinguished" if exact_distinguished else "fixture_does_not_distinguish_at_native_tolerance")}
        native_suites, native_comparisons = compare_native(source, observation)
        hf = run_hf(source, chunks, positions, expected, native_suites[((2, 1, 1), False)]["steps"])
        hf_full = run_hf(source, [[1, 3, 2, 5]], [[2, 5, 9, 12]], [full], native_suites[((4,), False)]["steps"])
        hf_embeds = run_hf(source, chunks, positions, expected, native_suites[((2, 1, 1), True)]["steps"], inputs_embeds=True)
        assert hashlib.sha256(args.gguf.read_bytes()).hexdigest() == before
        assert args.native.read_bytes() == native_bytes
        args.output.mkdir(parents=True, exist_ok=False)
        np.savez(args.output / "expected.npz", **{f"step{step}/{name}": value for step, outputs in enumerate(expected) for name, value in outputs.items()})
        report = {"status": "passed", "source": str(args.gguf.resolve()), "sha256": before, "storage": storage, "chunks": chunks, "position_ids": positions, "hf": hf, "hf_full_prefill": hf_full, "hf_inputs_embeds": hf_embeds, "actual_native": native_comparisons, "native_export_sha256": hashlib.sha256(native_bytes).hexdigest(), "native_export": str(args.native.resolve()), "wrong_clock_max_abs": float(np.max(delta)), "wrong_exact_gelu": exact_control, "evidence_paths": "actual Native versus original-source NumPy complete arrays for all four F32 tied/untied and head-bias cohorts; direct actual HF versus Native and NumPy complete arrays for the two no-head-bias cohorts, with unchanged unmodified-HF head-bias N/A", "scope": "original F32 learned-position GPT2; no Python Mobius parity claim, quantized parity claim or generated text/tokenizer claim"}
        (args.output / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    finally:
        source.close()

if __name__ == "__main__":
    main()
