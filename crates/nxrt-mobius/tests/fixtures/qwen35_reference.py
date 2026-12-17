# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Actual HF + independent NumPy over authored original tiny Qwen3.5 GGUF.

Native observation arrays and generated ONNX are never fed into the reference models. Original source arrays
are adapted only to load the primary HF modules; source bytes never change.
Dense and MoE share all mixer/residual math, while original fused expert banks
and merged/separate projection pairs retain their own physical source roles.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import os
import stat
import json
from pathlib import Path
import numpy as np
F = np.float32


def sigmoid(x):
    return F(1) / (F(1) + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


class Source:
    def __init__(self, reader):
        self.reader = reader
        self.prefix = reader.architecture
        assert self.prefix in ("qwen35", "qwen35moe")
        self.moe = self.prefix == "qwen35moe"
        self.h = int(self.fact("embedding_length"))
        self.hk = int(self.fact("ssm.group_count"))
        self.hv = int(self.fact("ssm.time_step_rank"))
        self.dk = int(self.fact("ssm.state_size"))
        self.dv = int(self.fact("ssm.inner_size")) // self.hv
        self.count = int(self.fact("block_count"))
        self.kernel = int(self.fact("ssm.conv_kernel"))
        self.eps = F(self.fact("attention.layer_norm_rms_epsilon"))
        self.schedule = list(self.fact("attention.recurrent_layers"))
        # This script is deliberately bounded authored-fixture evidence.
        assert (self.h, self.count, self.hk, self.hv, self.dk, self.dv) == (16, 5, 2, 6, 4, 4)
        assert self.kernel in (1, 3)
        assert self.schedule == [True, True, False, True, False]
        assert self.eps == F(1e-6)
        self.storage = {name: int(reader.get_tensor_type(name)) for name in reader.tensor_names}
        assert set(self.storage.values()) == {0}, "original F32 only; do not claim mixed-storage full-model parity from this driver"

    def fact(self, suffix):
        return self.reader.metadata[self.prefix + "." + suffix]

    def has(self, name):
        return name in self.reader.tensor_names

    def w(self, name):
        return self.reader.get_tensor(name).astype(np.float32)

    def linear(self, x, stem):
        return x @ self.w(stem + ".weight").T

    def norm(self, x, stem, *, extra_offset=False):
        gamma = self.w(stem + ".weight")
        if extra_offset:
            gamma = gamma + F(1)
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32) + self.eps) * gamma

    def pair(self, x, stem, merged, first, second, split):
        if self.has(stem + "." + merged + ".weight"):
            return np.split(self.linear(x, stem + "." + merged), [split], axis=-1)
        return self.linear(x, stem + "." + first), self.linear(x, stem + "." + second)

    def gdn(self, x, stem, state, *, wrong_gate=False, wrong_layout=False, wrong_l2=False):
        qkv, z = self.pair(x, stem, "attn_qkv_gate", "attn_qkv", "attn_gate", 2 * self.hk * self.dk + self.hv * self.dv)
        beta, alpha = self.pair(x, stem, "ssm_beta_alpha", "ssm_beta", "ssm_alpha", self.hv)
        raw = np.concatenate((state["conv"], qkv.transpose(0, 2, 1)), axis=-1)
        weight = self.w(stem + ".ssm_conv1d.weight")
        filtered = np.zeros_like(qkv)
        for t in range(x.shape[1]):
            for tap in range(self.kernel):
                filtered[:, t] += raw[:, :, t + tap] * weight[:, tap]
        filtered = silu(filtered)
        history = self.kernel - 1
        state["conv"] = (raw[:, :, -history:] if history else raw[:, :, :0]).copy()
        q, k, v = np.split(filtered, [self.hk * self.dk, 2 * self.hk * self.dk], axis=-1)
        repeat = self.hv // self.hk
        def grouped(a, width):
            a = a.reshape(*x.shape[:-1], repeat, self.hk, width)
            if not wrong_layout:
                a = a.swapaxes(-3, -2)
            return a.reshape(*x.shape[:-1], self.hv, width)
        v, z = grouped(v, self.dv), grouped(z, self.dv)
        log_decay = self.w(stem + ".ssm_a") * (np.maximum(alpha + self.w(stem + ".ssm_dt.bias"), F(0)) + np.log1p(np.exp(-np.abs(alpha + self.w(stem + ".ssm_dt.bias")))))
        beta, log_decay = grouped(sigmoid(beta), 1)[..., 0], grouped(log_decay, 1)[..., 0]
        q = np.repeat(q.reshape(*x.shape[:-1], self.hk, self.dk), repeat, axis=2)
        k = np.repeat(k.reshape(*x.shape[:-1], self.hk, self.dk), repeat, axis=2)
        l2_epsilon = F(1e-12 if wrong_l2 else 1e-6)
        q /= np.sqrt(np.sum(q * q, axis=-1, keepdims=True, dtype=np.float32) + l2_epsilon) * F(np.sqrt(self.dk))
        k /= np.sqrt(np.sum(k * k, axis=-1, keepdims=True, dtype=np.float32) + l2_epsilon)
        output = np.empty_like(v)
        recurrence = state["recurrent"].copy()
        for t in range(x.shape[1]):
            recurrence *= np.exp(log_decay[:, t])[..., None, None]
            residual = (v[:, t] - np.sum(recurrence * k[:, t, ..., None], axis=-2, dtype=np.float32)) * beta[:, t, ..., None]
            recurrence += k[:, t, ..., None] * residual[..., None, :]
            output[:, t] = np.sum(recurrence * q[:, t, ..., None], axis=-2, dtype=np.float32)
        state["recurrent"] = recurrence
        output = self.norm(output, stem + ".ssm_norm") * (sigmoid(z) if wrong_gate else silu(z))
        output = output.reshape(*x.shape[:-1], self.hk, repeat, self.dv).swapaxes(-3, -2).reshape(*x.shape[:-1], self.hv * self.dv)
        return self.linear(output, stem + ".ssm_out")

    def attention(self, x, pos, stem, state, *, wrong_full_rotary=False):
        heads, kv = int(self.fact("attention.head_count")), int(self.fact("attention.head_count_kv"))
        width = self.w(stem + ".attn_q_norm.weight").size
        q, gate = np.split(self.linear(x, stem + ".attn_q").reshape(*x.shape[:-1], heads, 2 * width), 2, axis=-1)
        q = self.norm(q, stem + ".attn_q_norm")
        k = self.norm(self.linear(x, stem + ".attn_k").reshape(*x.shape[:-1], kv, width), stem + ".attn_k_norm")
        v = self.linear(x, stem + ".attn_v").reshape(*x.shape[:-1], kv, width)
        rotary = width if wrong_full_rotary else int(self.fact("rope.dimension_count"))
        frequency = float(self.fact("rope.freq_base")) ** (-2 * np.arange(rotary // 2, dtype=np.float64) / rotary)
        angle = pos[..., None] * frequency
        c, s = np.cos(angle).astype(np.float32)[..., None, :], np.sin(angle).astype(np.float32)[..., None, :]
        def rope(a):
            left, right = a[..., :rotary // 2], a[..., rotary // 2:rotary]
            return np.concatenate((left * c - right * s, right * c + left * s, a[..., rotary:]), axis=-1)
        q, k = rope(q), rope(k)
        old = state["key"].shape[2]
        state["key"] = np.concatenate((state["key"], k.transpose(0, 2, 1, 3)), axis=2)
        state["value"] = np.concatenate((state["value"], v.transpose(0, 2, 1, 3)), axis=2)
        keys, values = (np.repeat(state[name], heads // kv, axis=1) for name in ("key", "value"))
        score = q.transpose(0, 2, 1, 3) @ keys.transpose(0, 1, 3, 2) / F(np.sqrt(width))
        visible = np.arange(keys.shape[2])[None] <= np.arange(old, old + x.shape[1])[:, None]
        score = np.where(visible[None, None], score, -np.inf)
        prob = np.exp(score - np.max(score, axis=-1, keepdims=True))
        prob /= np.sum(prob, axis=-1, keepdims=True, dtype=np.float32)
        context = (prob @ values).transpose(0, 2, 1, 3) * sigmoid(gate)
        return self.linear(context.reshape(*x.shape[:-1], heads * width), stem + ".attn_output")

    def ffn(self, x, stem):
        if not self.moe:
            return self.linear(silu(self.linear(x, stem + ".ffn_gate")) * self.linear(x, stem + ".ffn_up"), stem + ".ffn_down")
        logits = self.linear(x, stem + ".ffn_gate_inp")
        prob = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        prob /= np.sum(prob, axis=-1, keepdims=True, dtype=np.float32)
        ids = np.argsort(-prob, axis=-1, kind="stable")[..., :int(self.fact("expert_used_count"))]
        selected = np.take_along_axis(prob, ids, axis=-1)
        selected /= np.sum(selected, axis=-1, keepdims=True, dtype=np.float32)
        bank = self.w(stem + ".ffn_gate_up_exps.weight") if self.has(stem + ".ffn_gate_up_exps.weight") else np.concatenate((self.w(stem + ".ffn_gate_exps.weight"), self.w(stem + ".ffn_up_exps.weight")), axis=1)
        down, result = self.w(stem + ".ffn_down_exps.weight"), np.zeros_like(x)
        for b in range(x.shape[0]):
            for t in range(x.shape[1]):
                for lane, expert in enumerate(ids[b, t]):
                    gate, up = np.split(bank[expert] @ x[b, t], 2)
                    result[b, t] += (down[expert] @ (silu(gate) * up)) * selected[b, t, lane]
        shared = self.linear(silu(self.linear(x, stem + ".ffn_gate_shexp")) * self.linear(x, stem + ".ffn_up_shexp"), stem + ".ffn_down_shexp")
        return result + shared * sigmoid(x @ self.w(stem + ".ffn_gate_inp_shexp.weight"))[..., None]

    def run(self, chunks, positions, **wrong):
        states = [{"conv": np.zeros((1, 2 * self.hk * self.dk + self.hv * self.dv, self.kernel - 1), np.float32), "recurrent": np.zeros((1, self.hv, self.dk, self.dv), np.float32)} if delta else {"key": np.zeros((1, 1, 0, 4), np.float32), "value": np.zeros((1, 1, 0, 4), np.float32)} for delta in self.schedule]
        outputs = []
        for ids, pos in zip(chunks, positions, strict=True):
            x = self.w("token_embd.weight")[np.asarray([ids], dtype=np.int64)]
            pos = np.asarray([pos], dtype=np.int64)
            for layer, delta in enumerate(self.schedule):
                stem = f"blk.{layer}"
                old = x
                normalized = self.norm(x, stem + ".attn_norm", extra_offset=wrong.get("extra_offset", False))
                branch = self.gdn(normalized, stem, states[layer], wrong_gate=wrong.get("wrong_gate", False), wrong_layout=wrong.get("wrong_layout", False), wrong_l2=wrong.get("wrong_l2", False)) if delta else self.attention(normalized, pos, stem, states[layer], wrong_full_rotary=wrong.get("wrong_full_rotary", False))
                x = x + branch
                x = x + self.ffn(self.norm(old if wrong.get("old_ffn_norm", False) else x, stem + ".post_attention_norm"), stem)
            hidden = self.norm(x, "output_norm")
            result = {"last_hidden_state": hidden, "logits": self.linear(hidden, "output")}
            for layer, delta in enumerate(self.schedule):
                for name, value in states[layer].items():
                    port = f"present_state.{layer}.gdn_{'recurrent' if name == 'recurrent' else 'conv'}" if delta else f"present.{layer}.{name}"
                    result[port] = value.copy()
            outputs.append(result)
        return outputs


def hf_compare(source, chunks, positions, expected, native_steps, pins, embeds=False):
    import torch
    from transformers import DynamicCache
    if source.moe:
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig as Config
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM as Model
    else:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig as Config
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM as Model
    for label, kind in (("hf_moe_config" if source.moe else "hf_config", Config), ("hf_moe_model" if source.moe else "hf_model", Model)):
        assert hashlib.sha256(Path(inspect.getfile(kind)).read_bytes()).hexdigest() == pins[label]["sha256"], "actual HF source changed; re-audit before using a different oracle"
    config = Config(vocab_size=7, hidden_size=source.h, intermediate_size=20, num_hidden_layers=source.count, num_attention_heads=2, num_key_value_heads=1, head_dim=4, hidden_act="silu", rms_norm_eps=float(source.eps), linear_conv_kernel_dim=source.kernel, linear_key_head_dim=source.dk, linear_value_head_dim=source.dv, linear_num_key_heads=source.hk, linear_num_value_heads=source.hv, layer_types=["linear_attention" if value else "full_attention" for value in source.schedule], max_position_embeddings=19, tie_word_embeddings=False, attention_dropout=0., partial_rotary_factor=0.5, moe_intermediate_size=12, shared_expert_intermediate_size=10, num_experts=3, num_experts_per_tok=2, rope_parameters={"rope_type": "default", "rope_theta": float(source.fact("rope.freq_base")), "partial_rotary_factor": 0.5, "mrope_section": [1, 0, 0], "mrope_interleaved": True})
    config._attn_implementation = "eager"
    model = Model(config).cpu().float().eval()
    def tensor(a):
        return torch.from_numpy(np.asarray(a, dtype=np.float32).copy())
    def name(n):
        return tensor(source.w(n))
    def untile(a, width, axis=0):
        shape = a.shape
        reshape = shape[:axis] + (source.hv // source.hk, source.hk, width) + shape[axis + 1:]
        return a.reshape(reshape).swapaxes(axis, axis + 1).reshape(shape)
    state = {"model.embed_tokens.weight": name("token_embd.weight"), "model.norm.weight": tensor(source.w("output_norm.weight") - F(1)), "lm_head.weight": name("output.weight")}
    for layer, delta in enumerate(source.schedule):
        stem, prefix = f"blk.{layer}", f"model.layers.{layer}"
        state[prefix + ".input_layernorm.weight"] = tensor(source.w(stem + ".attn_norm.weight") - F(1))
        state[prefix + ".post_attention_layernorm.weight"] = tensor(source.w(stem + ".post_attention_norm.weight") - F(1))
        if delta:
            if source.has(stem + ".attn_qkv_gate.weight"):
                qkv, z = np.split(source.w(stem + ".attn_qkv_gate.weight"), [2 * source.hk * source.dk + source.hv * source.dv])
            else:
                qkv, z = source.w(stem + ".attn_qkv.weight"), source.w(stem + ".attn_gate.weight")
            if source.has(stem + ".ssm_beta_alpha.weight"):
                beta, alpha = np.split(source.w(stem + ".ssm_beta_alpha.weight"), 2)
            else:
                beta, alpha = source.w(stem + ".ssm_beta.weight"), source.w(stem + ".ssm_alpha.weight")
            q, k, v = np.split(qkv, [source.hk * source.dk, 2 * source.hk * source.dk])
            pre = prefix + ".linear_attn"
            state[pre + ".in_proj_qkv.weight"] = tensor(np.concatenate((q, k, untile(v, source.dv))))
            state[pre + ".in_proj_z.weight"] = tensor(untile(z, source.dv))
            state[pre + ".in_proj_b.weight"], state[pre + ".in_proj_a.weight"] = tensor(untile(beta, 1)), tensor(untile(alpha, 1))
            conv_q, conv_k, conv_v = np.split(source.w(stem + ".ssm_conv1d.weight"), [source.hk * source.dk, 2 * source.hk * source.dk])
            state[pre + ".conv1d.weight"] = tensor(np.concatenate((conv_q, conv_k, untile(conv_v, source.dv)))[:, None])
            state[pre + ".dt_bias"] = tensor(untile(source.w(stem + ".ssm_dt.bias"), 1))
            state[pre + ".A_log"] = tensor(np.log(-untile(source.w(stem + ".ssm_a"), 1)))
            state[pre + ".norm.weight"] = name(stem + ".ssm_norm.weight")
            state[pre + ".out_proj.weight"] = tensor(untile(source.w(stem + ".ssm_out.weight"), source.dv, axis=1))
        else:
            for hf, gguf in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
                state[prefix + f".self_attn.{hf}.weight"] = name(stem + f".{gguf}.weight")
            for hf, gguf in (("q_norm", "attn_q_norm"), ("k_norm", "attn_k_norm")):
                state[prefix + f".self_attn.{hf}.weight"] = tensor(source.w(stem + f".{gguf}.weight") - F(1))
        if source.moe:
            bank = source.w(stem + ".ffn_gate_up_exps.weight") if source.has(stem + ".ffn_gate_up_exps.weight") else np.concatenate((source.w(stem + ".ffn_gate_exps.weight"), source.w(stem + ".ffn_up_exps.weight")), axis=1)
            state[prefix + ".mlp.experts.gate_up_proj"] = tensor(bank)
            state[prefix + ".mlp.experts.down_proj"] = name(stem + ".ffn_down_exps.weight")
            state[prefix + ".mlp.gate.weight"] = name(stem + ".ffn_gate_inp.weight")
            state[prefix + ".mlp.shared_expert_gate.weight"] = tensor(source.w(stem + ".ffn_gate_inp_shexp.weight")[None])
            for hf, gguf in (("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"), ("down_proj", "ffn_down_shexp")):
                state[prefix + f".mlp.shared_expert.{hf}.weight"] = name(stem + f".{gguf}.weight")
        else:
            for hf, gguf in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")):
                state[prefix + f".mlp.{hf}.weight"] = name(stem + f".{gguf}.weight")
    model.load_state_dict(state, strict=True)
    observed = []
    hook = model.model.norm.register_forward_hook(lambda module, inputs, output: observed.append(output.detach().numpy().copy()))
    cache, offset, comparisons = DynamicCache(config=config), 0, []
    with torch.no_grad():
        for step, (ids, pos) in enumerate(zip(chunks, positions, strict=True)):
            observed.clear()
            raw = source.w("token_embd.weight")[np.asarray([ids], dtype=np.int64)]
            kwargs = {"inputs_embeds": tensor(raw)} if embeds else {"input_ids": torch.tensor([ids])}
            out = model(**kwargs, position_ids=torch.tensor([pos]), attention_mask=torch.ones((1, offset + len(ids)), dtype=torch.int64), past_key_values=cache, use_cache=True)
            assert len(observed) == 1
            cache = out.past_key_values
            actual = {"logits": out.logits.numpy(), "last_hidden_state": observed[0]}
            for layer, delta in enumerate(source.schedule):
                entry = cache.layers[layer]
                if delta:
                    assert type(entry).__name__ == "LinearAttentionLayer", "unrecognized primary cache; do not synthesize missing states"
                    conv, recurrent = entry.conv_states[0].numpy(), entry.recurrent_states[0].numpy()
                    assert conv.shape[-1] == source.kernel
                    # HF owns K raw rows for its fused update; Native contract
                    # owns the actual K-1 predecessor suffix, no fabricated row.
                    history = source.kernel - 1
                    suffix = conv[..., -history:] if history else conv[..., :0]
                    q, k, v = np.split(suffix, [source.hk * source.dk, 2 * source.hk * source.dk], axis=1)
                    # untile is an involution only if Hk == repeat. Explicitly
                    # invert grouped[K,repeat,D] -> saved tiled[repeat,K,D].
                    v = v.reshape(1, source.hk, source.hv // source.hk, source.dv, source.kernel - 1).swapaxes(1, 2).reshape(1, source.hv * source.dv, source.kernel - 1)
                    actual[f"present_state.{layer}.gdn_conv"] = np.concatenate((q, k, v), axis=1)
                    actual[f"present_state.{layer}.gdn_recurrent"] = recurrent
                else:
                    assert type(entry).__name__ == "DynamicLayer"
                    actual[f"present.{layer}.key"], actual[f"present.{layer}.value"] = entry.keys.numpy(), entry.values.numpy()
            assert set(actual) == set(expected[step])
            for name, value in actual.items():
                assert value.dtype == expected[step][name].dtype == np.float32, f"{name}: explicit F32 output/state required"
                assert value.shape == expected[step][name].shape
                np.testing.assert_allclose(value, expected[step][name], rtol=4e-4, atol=4e-5, err_msg=f"actual HF step{step} {name}")
                assert np.isfinite(value).all() and np.isfinite(expected[step][name]).all()
                item = native_steps[step][name]
                assert item["dtype"] == 1 and item["shape"] == list(value.shape)
                native = np.asarray(item["values"], np.float32).reshape(value.shape)
                assert np.isfinite(native).all()
                np.testing.assert_allclose(native, value, rtol=4e-4, atol=4e-5, err_msg=f"Native versus actual HF step{step} {name}")
                comparisons.append({"step": step, "name": name, "max_abs": float(np.max(np.abs(value - expected[step][name]))) if value.size else 0.0, "native_vs_hf_max_abs": float(np.max(np.abs(native-value))) if value.size else 0.0})
            offset += len(ids)
    hook.remove()
    return comparisons


def read_tiny(path):
    with path.open("rb") as handle:
        info = os.fstat(handle.fileno())
        assert stat.S_ISREG(info.st_mode) and 0 < info.st_size <= 64*1024**2, "authored stable tiny source/observation <=64MiB only"
        raw = handle.read(64*1024**2+1)
        assert len(raw) == info.st_size and len(raw) <= 64*1024**2
        return raw


def main():
    parser=argparse.ArgumentParser();parser.add_argument("output",type=Path);parser.add_argument("--gguf",type=Path,required=True);parser.add_argument("--native",type=Path,required=True);args=parser.parse_args()
    raw=read_tiny(args.gguf);native_raw=read_tiny(args.native);native=json.loads(native_raw)
    assert native["source_sha256"]==hashlib.sha256(raw).hexdigest() and native["source_bytes"]==len(raw)
    assert native["ids"]==[1,3,2,5,4,2] and native["positions"]==[0,2,4,6,8,10]
    from mobius.integrations.gguf._reader import GGUFModel
    pins=json.loads(Path(__file__).with_name("qwen35_sources.json").read_text())
    assert hashlib.sha256(Path(inspect.getfile(GGUFModel)).read_bytes()).hexdigest()==pins["gguf_reader"]["sha256"]
    reader=GGUFModel(args.gguf)
    try:
        source=Source(reader);records=[];framework=[]
        assert len(native["suites"])==5 and {(tuple(s["chunks"]),s["inputs_embeds"]) for s in native["suites"]}=={((6,),False),((5,1),False),((2,1,2,1),False),((1,1,1,1,1,1),False),((2,1,2,1),True)}
        for suite in native["suites"]:
            chunks=[];positions=[];offset=0
            for count in suite["chunks"]:
                chunks.append(native["ids"][offset:offset+count]);positions.append(native["positions"][offset:offset+count]);offset+=count
            assert offset==6
            expected=source.run(chunks,positions);assert len(expected)==len(suite["steps"])
            for step,(observed,target) in enumerate(zip(suite["steps"],expected,strict=True)):
                assert set(observed)==set(target)
                for name,e in target.items():
                    item=observed[name];assert item["dtype"]==1 and item["shape"]==list(e.shape)
                    a=np.asarray(item["values"],np.float32).reshape(e.shape)
                    assert np.isfinite(a).all() and np.isfinite(e).all()
                    delta=np.abs(a-e);assert np.all(delta<=F(.00015)*(F(1)+np.abs(e))), f"Native versus NumPy {step} {name}"
                    records.append({"chunks":suite["chunks"],"inputs_embeds":suite["inputs_embeds"],"step":step,"name":name,"values":int(e.size),"max_abs":float(np.max(delta)) if e.size else 0.})
            framework.append({"chunks":suite["chunks"],"inputs_embeds":suite["inputs_embeds"],"comparisons":hf_compare(source,chunks,positions,expected,suite["steps"],pins,embeds=suite["inputs_embeds"])})
        chunks,positions=[[1,3],[2],[5,4],[2]],[[0,2],[4],[6,8],[10]];expected=source.run(chunks,positions);controls={}
        for name in ("wrong_gate","wrong_layout","wrong_l2","wrong_full_rotary","extra_offset","old_ffn_norm"):
            with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
                wrong=source.run(chunks,positions,**{name:True});delta=np.abs(wrong[-1]["logits"]-expected[-1]["logits"])
            finite=all(np.isfinite(v).all() for step in wrong for v in step.values()) and np.isfinite(delta).all()
            distinguished=bool(np.any(delta>F(.00015)*(F(1)+np.abs(expected[-1]["logits"])))) if finite else False
            controls[name]={"max_abs":float(np.max(delta)) if finite else None,"distinguishes_at_native_tolerance":distinguished,"status":"nonfinite_wrong_control" if not finite else ("distinguished" if distinguished else "fixture_does_not_distinguish_at_native_tolerance")}
        assert read_tiny(args.gguf)==raw and read_tiny(args.native)==native_raw
        args.output.mkdir(parents=True,exist_ok=False)
        report={"status":"passed","sha256":hashlib.sha256(raw).hexdigest(),"source_bytes":len(raw),"native_sha256":hashlib.sha256(native_raw).hexdigest(),"storage":source.storage,"convolution_kernel":source.kernel,"convolution_history":source.kernel-1,"key_heads":source.hk,"value_heads":source.hv,"schedule":source.schedule,"native":records,"actual_hf_suites":framework,"wrong_controls":controls,"scope":"authored original F32 text source; complete Native versus NumPy and direct Native versus actual HF outputs/cache for all5suites; no fullcheckpoint or quantized claim"}
        (args.output/"receipt.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    finally:reader.close()

if __name__=="__main__":main()
