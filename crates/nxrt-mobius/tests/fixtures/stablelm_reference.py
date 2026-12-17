# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Original StableLM F32 GGUF: independent NumPy, actual HF, bound Native arrays.
No model conversion, tensor mutation or inference fallback belongs to production.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import os
import stat
from pathlib import Path
import numpy as np


def tensor(source, name):
    return source.get_tensor(name).astype(np.float32)


def linear(source, x, stem):
    y = x @ tensor(source, stem + ".weight").T
    return y + tensor(source, stem + ".bias") if stem + ".bias" in source.tensor_names else y


def norm(source, x, stem, epsilon):
    x = x - np.mean(x, axis=-1, keepdims=True)
    x = x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + epsilon)
    return x * tensor(source, stem + ".weight") + tensor(source, stem + ".bias")


def qkv(source, stem):
    md = source.metadata
    h = int(md["stablelm.embedding_length"])
    d = h // int(md["stablelm.attention.head_count"])
    kv = int(md["stablelm.attention.head_count_kv"]) * d
    if stem + ".attn_qkv.weight" in source.tensor_names:
        weights = np.split(tensor(source, stem + ".attn_qkv.weight"), [h, h + kv], axis=0)
        if stem + ".attn_qkv.bias" in source.tensor_names:
            biases = np.split(tensor(source, stem + ".attn_qkv.bias"), [h, h + kv])
        else:
            biases = [tensor(source, stem + f".attn_{v}.bias") if stem + f".attn_{v}.bias" in source.tensor_names else None for v in "qkv"]
    else:
        weights = [tensor(source, stem + f".attn_{v}.weight") for v in "qkv"]
        biases = [tensor(source, stem + f".attn_{v}.bias") if stem + f".attn_{v}.bias" in source.tensor_names else None for v in "qkv"]
    assert [v.shape for v in weights] == [(h, h), (kv, h), (kv, h)]
    return list(zip(weights, biases))


def rotate(x, positions, rotary, base, scale):
    y = x.copy()
    inv = base ** (-2 * np.arange(rotary//2, dtype=np.float64)/rotary)
    phase = positions[..., None, None].astype(np.float64)/scale * inv
    c, s = np.cos(phase).astype(np.float32), np.sin(phase).astype(np.float32)
    a, b = x[..., :rotary//2], x[..., rotary//2:rotary]
    y[..., :rotary//2], y[..., rotary//2:rotary] = a*c-b*s, a*s+b*c
    return y.transpose(0, 2, 1, 3)


def reference(source, chunks, *, full_rope=False, rms_qk=False, wrong_residual=False, shared_qk_scale=False):
    assert source.architecture == "stablelm"
    md = source.metadata
    hidden, heads = int(md["stablelm.embedding_length"]), int(md["stablelm.attention.head_count"])
    kh = int(md["stablelm.attention.head_count_kv"])
    d, epsilon = hidden//heads, float(md["stablelm.attention.layer_norm_epsilon"])
    rotary = d if full_rope else int(md["stablelm.rope.dimension_count"])
    base = float(md.get("stablelm.rope.freq_base", 10000.0))
    factor = float(md.get("stablelm.rope.scaling.factor", md.get("stablelm.rope.scale_linear", 1.0)))
    states, steps, offset = {}, [], 0
    for tokens in chunks:
        positions = np.arange(offset, offset+len(tokens), dtype=np.int64)[None]
        x = tensor(source, "token_embd.weight")[np.array([tokens], dtype=np.int64)]
        for l in range(int(md["stablelm.block_count"])):
            stem = f"blk.{l}"
            normalized = norm(source, x, stem + ".attn_norm", epsilon)
            projected = [normalized @ w.T + b if b is not None else normalized @ w.T for w, b in qkv(source, stem)]
            q, k = projected[0].reshape(1,len(tokens),heads,d), projected[1].reshape(1,len(tokens),kh,d)
            for values, kind in [(q, "q"), (k, "k")]:
                name = stem + f".attn_{kind}_norm.weight"
                if name in source.tensor_names:
                    centered = values if rms_qk else values - np.mean(values, axis=-1, keepdims=True)
                    scales = tensor(source, name)
                    if shared_qk_scale: scales = np.broadcast_to(scales[:1],scales.shape)
                    values[:] = centered / np.sqrt(np.mean(centered*centered,axis=-1,keepdims=True)+epsilon) * scales
            q, k = rotate(q,positions,rotary,base,factor), rotate(k,positions,rotary,base,factor)
            v = projected[2].reshape(1,len(tokens),kh,d).transpose(0,2,1,3)
            if l in states:
                k, v = np.concatenate([states[l][0],k],axis=2), np.concatenate([states[l][1],v],axis=2)
            states[l] = (k.copy(),v.copy())
            kr, vr = np.repeat(k,heads//kh,axis=1), np.repeat(v,heads//kh,axis=1)
            scores = (q @ kr.transpose(0,1,3,2))/np.sqrt(np.float32(d))
            valid = np.arange(k.shape[2])[None] <= np.arange(offset,offset+len(tokens))[:,None]
            scores = np.where(valid[None,None],scores,-np.inf)
            p = np.exp(scores-np.max(scores,axis=-1,keepdims=True));p /= p.sum(axis=-1,keepdims=True)
            context = (p @ vr).transpose(0,2,1,3).reshape(1,len(tokens),hidden)
            attn = linear(source,context,stem+".attn_output")
            sequential = stem+".ffn_norm.weight" in source.tensor_names
            if wrong_residual:
                # Alternate input using existing actual source norm parameters.
                mlp_input = normalized if sequential else norm(source,x+attn,stem+".attn_norm",epsilon)
            else:
                mlp_input = norm(source,x+attn,stem+".ffn_norm",epsilon) if sequential else normalized
            gate, up = linear(source,mlp_input,stem+".ffn_gate"), linear(source,mlp_input,stem+".ffn_up")
            ff = linear(source,gate/(1+np.exp(-gate))*up,stem+".ffn_down")
            x = (x+attn)+ff if sequential else x+(attn+ff)
        final = norm(source,x,"output_norm",epsilon)
        result = {"logits":linear(source,final,"output").copy(),"last_hidden_state":final.copy()}
        for l,(k,v) in states.items():result[f"present.{l}.key"],result[f"present.{l}.value"] = k.copy(),v.copy()
        steps.append(result);offset += len(tokens)
    return steps


def run_hf(source, chunks, expected, native_steps):
    import torch
    from transformers import StableLmConfig, StableLmForCausalLM
    from transformers.cache_utils import DynamicCache
    pins=json.loads(Path(__file__).with_name("stablelm_sources.json").read_text())
    for key,kind in [("hf_modeling",StableLmForCausalLM),("hf_config",StableLmConfig)]:
        actual=Path(inspect.getfile(kind));assert hashlib.sha256(actual.read_bytes()).hexdigest()==pins[key]["sha256"],f"HF primary source {key} differs from reviewed pin; re-audit before using a changed reference"
    torch.set_num_threads(1)
    md = source.metadata
    h, heads = int(md["stablelm.embedding_length"]), int(md["stablelm.attention.head_count"])
    kh = int(md["stablelm.attention.head_count_kv"])
    factor = float(md.get("stablelm.rope.scaling.factor",md.get("stablelm.rope.scale_linear",1.)))
    rope = {"rope_type":"linear" if factor!=1 else "default","rope_theta":float(md.get("stablelm.rope.freq_base",10000.)),"partial_rotary_factor":int(md["stablelm.rope.dimension_count"])/(h//heads)}
    if factor!=1:rope["factor"]=factor
    config = StableLmConfig(vocab_size=int(md["stablelm.vocab_size"]),hidden_size=h,intermediate_size=int(md["stablelm.feed_forward_length"]),num_hidden_layers=int(md["stablelm.block_count"]),num_attention_heads=heads,num_key_value_heads=kh,max_position_embeddings=int(md["stablelm.context_length"]),hidden_act="silu",layer_norm_eps=float(md["stablelm.attention.layer_norm_epsilon"]),use_parallel_residual=bool(md["stablelm.use_parallel_residual"]),qk_layernorm="blk.0.attn_q_norm.weight" in source.tensor_names,use_qkv_bias=all(b is not None for _,b in qkv(source,"blk.0")),rope_parameters=rope,tie_word_embeddings=False,hidden_dropout=0.,attention_dropout=0.)
    config._attn_implementation="eager"
    model=StableLmForCausalLM(config).cpu().float().eval()
    t=lambda name:torch.from_numpy(tensor(source,name).copy())
    state={"model.embed_tokens.weight":t("token_embd.weight"),"lm_head.weight":t("output.weight")}
    for suffix in ["weight","bias"]:state[f"model.norm.{suffix}"]=t(f"output_norm.{suffix}")
    for l in range(config.num_hidden_layers):
        stem,prefix=f"blk.{l}",f"model.layers.{l}"
        for hf,raw in [("input_layernorm","attn_norm")]+([] if config.use_parallel_residual else [("post_attention_layernorm","ffn_norm")]):
            for suffix in ["weight","bias"]:state[f"{prefix}.{hf}.{suffix}"]=t(f"{stem}.{raw}.{suffix}")
        for hf,raw in [("self_attn.o_proj","attn_output"),("mlp.gate_proj","ffn_gate"),("mlp.up_proj","ffn_up"),("mlp.down_proj","ffn_down")]:state[f"{prefix}.{hf}.weight"]=t(f"{stem}.{raw}.weight")
        for kind,(w,b) in zip("qkv",qkv(source,stem)):
            state[f"{prefix}.self_attn.{kind}_proj.weight"]=torch.from_numpy(w.copy())
            if config.use_qkv_bias:
                assert b is not None;state[f"{prefix}.self_attn.{kind}_proj.bias"]=torch.from_numpy(b.copy())
        if config.qk_layernorm:
            for kind,nh in [("q",heads),("k",kh)]:
                scales=tensor(source,f"{stem}.attn_{kind}_norm.weight");assert scales.shape==(nh,h//heads)
                for head in range(nh):state[f"{prefix}.self_attn.{kind}_layernorm.norms.{head}.weight"]=torch.from_numpy(scales[head].copy())
    model.load_state_dict(state,strict=True)
    cache,offset,records=DynamicCache(),0,[]
    with torch.no_grad():
        for step,ids in enumerate(chunks):
            out=model.model(input_ids=torch.tensor([ids],dtype=torch.int64),position_ids=torch.arange(offset,offset+len(ids))[None],attention_mask=torch.ones((1,offset+len(ids)),dtype=torch.int64),past_key_values=cache,use_cache=True)
            cache=out.past_key_values
            actual={"last_hidden_state":out.last_hidden_state.numpy(),"logits":model.lm_head(out.last_hidden_state).numpy()}
            for l,entry in enumerate(cache.layers):
                assert type(entry).__name__=="DynamicLayer";actual[f"present.{l}.key"],actual[f"present.{l}.value"]=entry.keys.numpy(),entry.values.numpy()
            assert set(actual)==set(expected[step])
            for name,a in actual.items():
                e=expected[step][name];assert a.shape==e.shape and a.dtype==np.float32 and np.isfinite(a).all()
                np.testing.assert_allclose(a,e,rtol=4e-4,atol=4e-5,err_msg=f"HF step{step} {name}")
                # Actual Native observations enter only this comparison AFTER
                # the independent HF forward, never its inputs or cache state.
                item=native_steps[step][name]
                assert item["dtype"]=="float32" and item["shape"]==list(a.shape)
                native=np.asarray(item["values"],dtype=np.float32).reshape(a.shape)
                assert np.isfinite(native).all()
                np.testing.assert_allclose(native,a,rtol=4e-4,atol=4e-5,err_msg=f"Native versus actual HF step{step} {name}")
                records.append({"step":step,"name":name,"max_abs":float(np.max(np.abs(a-e))),"native_vs_hf_max_abs":float(np.max(np.abs(native-a)))})
            offset+=len(ids)
    return records


def compare_native(record, expected):
    assert set(record)==set(expected)
    for name,e in expected.items():
        item=record[name];assert item["dtype"]=="float32" and item["shape"]==list(e.shape)
        a=np.asarray(item["values"],dtype=np.float32).reshape(e.shape)
        assert np.isfinite(a).all() and np.isfinite(e).all()
        assert np.all(np.abs(a-e)<=0.00015*(1+np.abs(e))),f"Native {name}"


def read_tiny(path):
    # One coarse authored-fixture bound, before mapping/parsing/model creation.
    limit=64*1024*1024
    with path.open("rb") as handle:
        info=os.fstat(handle.fileno())
        assert stat.S_ISREG(info.st_mode) and 0<info.st_size<=limit,f"{path}: expected a regular authored fixture/observation <=64MiB; do not run this tiny oracle on a full checkpoint"
        data=handle.read(limit+1)
        assert len(data)==info.st_size and len(data)<=limit,f"{path}: input grew or changed during bounded fixture read; retry with a stable source"
        return data


def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--gguf",type=Path,required=True);p.add_argument("--native",type=Path,required=True);p.add_argument("--mobius",action="store_true",help="only sequential/no-QK/separate profile has scoped Python graph parity")
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    from mobius.integrations.gguf._reader import GGUFModel
    raw=read_tiny(args.gguf);sha=hashlib.sha256(raw).hexdigest();native_raw=read_tiny(args.native);exported=json.loads(native_raw)
    assert exported["source_sha256"]==sha and exported["source_bytes"]==len(raw)
    chunks=[[1,3],[2],[5]];assert exported["chunks"]==chunks
    source=GGUFModel(args.gguf)
    try:
        assert {int(source.get_tensor_type(n)) for n in source.tensor_names}=={0},"authored original F32 only"
        expected=reference(source,chunks);whole=reference(source,[[1,3,2,5]])[0]
        assert len(exported["steps"])==len(expected)
        for a,e in zip(exported["steps"],expected):compare_native(a,e)
        compare_native(exported["whole"],whole)
        controls={}
        cases=[("full_rope",{"full_rope":True}),("residual_input",{"wrong_residual":True})]
        if "blk.0.attn_q_norm.weight" in source.tensor_names:cases.extend([("rms_not_layernorm",{"rms_qk":True}),("shared_not_head_specific_scale",{"shared_qk_scale":True})])
        for name,kwargs in cases:
            wrong=reference(source,chunks,**kwargs)
            assert all(np.isfinite(value).all() for step in wrong for value in step.values()),f"wrong control {name} became nonfinite; this is not finite numeric distinction"
            e=expected[-1]["logits"];delta=np.abs(wrong[-1]["logits"]-e)
            assert np.any(delta>0.00015*(1+np.abs(e))),name;controls[name]=float(np.max(delta))
        hf=run_hf(source,chunks,expected,exported["steps"]);hf_whole=run_hf(source,[[1,3,2,5]],[whole],[exported["whole"]])
        mobius={"status":"not_requested","scope":"parallel and head-specific LayerNorm are not established by Python generic StableLM registration"}
        if args.mobius:
            assert not bool(source.metadata["stablelm.use_parallel_residual"]) and "blk.0.attn_q_norm.weight" not in source.tensor_names and "blk.0.attn_qkv.weight" not in source.tensor_names,"no fabricated Python parity for unsupported topology"
            from qwen3_reference import run_mobius
            mobius=run_mobius(args.gguf,chunks,expected)
        assert hashlib.sha256(read_tiny(args.gguf)).hexdigest()==sha and hashlib.sha256(read_tiny(args.native)).hexdigest()==hashlib.sha256(native_raw).hexdigest()
        (args.output/"receipt.json").write_text(json.dumps({"status":"passed","source_sha256":sha,"source_bytes":len(raw),"native_sha256":hashlib.sha256(native_raw).hexdigest(),"chunks":chunks,"hf":hf,"hf_whole":hf_whole,"wrong_controls":controls,"mobius":mobius,"scope":"original F32 token-ID task; no checkpoint/tokenizer/quantization/media claim"},indent=2,allow_nan=False)+"\n")
    finally:source.close()

if __name__=="__main__":main()
