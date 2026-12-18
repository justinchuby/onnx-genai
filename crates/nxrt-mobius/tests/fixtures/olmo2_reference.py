# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Original OLMo2 F32 GGUF: independent NumPy, actual HF, bound Native arrays.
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
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + epsilon) * tensor(source, stem + ".weight")


def qkv(source, stem):
    md = source.metadata
    h = int(md["olmo2.embedding_length"])
    d = h // int(md["olmo2.attention.head_count"])
    kv = int(md["olmo2.attention.head_count_kv"]) * d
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


def reference(source, chunks, *, per_head_qk=False, pre_norm=False, omit_post=False):
    assert source.architecture == "olmo2"
    md=source.metadata
    h,heads=int(md["olmo2.embedding_length"]),int(md["olmo2.attention.head_count"])
    kh=int(md["olmo2.attention.head_count_kv"]);d=h//heads
    epsilon=float(md["olmo2.attention.layer_norm_rms_epsilon"])
    rotary=int(md.get("olmo2.rope.dimension_count",d));assert rotary==d
    base=float(md.get("olmo2.rope.freq_base",10000.))
    factor=float(md.get("olmo2.rope.scaling.factor",md.get("olmo2.rope.scale_linear",1.)))
    states,steps,offset={},[],0
    for tokens in chunks:
        positions=np.arange(offset,offset+len(tokens),dtype=np.int64)[None]
        x=tensor(source,"token_embd.weight")[np.asarray([tokens],dtype=np.int64)]
        for l in range(int(md["olmo2.block_count"])):
            stem=f"blk.{l}"
            projection_input=norm(source,x,stem+".post_attention_norm",epsilon) if pre_norm else x
            projections=[projection_input @ w.T + bias if bias is not None else projection_input @ w.T for w,bias in qkv(source,stem)]
            for j,kind,nh in [(0,"q",heads),(1,"k",kh)]:
                values=projections[j]
                scale=tensor(source,stem+f".attn_{kind}_norm.weight")
                assert scale.shape==(nh*d,)
                if per_head_qk:
                    shaped=values.reshape(1,len(tokens),nh,d)
                    values=(shaped/np.sqrt(np.mean(shaped*shaped,axis=-1,keepdims=True)+epsilon)).reshape(values.shape)*scale
                else:
                    values=values/np.sqrt(np.mean(values*values,axis=-1,keepdims=True)+epsilon)*scale
                projections[j]=values
            q=rotate(projections[0].reshape(1,len(tokens),heads,d),positions,rotary,base,factor)
            k=rotate(projections[1].reshape(1,len(tokens),kh,d),positions,rotary,base,factor)
            v=projections[2].reshape(1,len(tokens),kh,d).transpose(0,2,1,3)
            if l in states:k,v=np.concatenate([states[l][0],k],axis=2),np.concatenate([states[l][1],v],axis=2)
            states[l]=(k.copy(),v.copy())
            kr,vr=np.repeat(k,heads//kh,axis=1),np.repeat(v,heads//kh,axis=1)
            scores=(q @ kr.transpose(0,1,3,2))/np.sqrt(np.float32(d))
            keep=np.arange(k.shape[2])[None]<=np.arange(offset,offset+len(tokens))[:,None]
            scores=np.where(keep[None,None],scores,-np.inf)
            prob=np.exp(scores-np.max(scores,axis=-1,keepdims=True));prob/=prob.sum(axis=-1,keepdims=True)
            context=(prob @ vr).transpose(0,2,1,3).reshape(1,len(tokens),h)
            attn=linear(source,context,stem+".attn_output")
            if not pre_norm and not omit_post:attn=norm(source,attn,stem+".post_attention_norm",epsilon)
            residual=x+attn
            mlp_input=norm(source,residual,stem+".post_ffw_norm",epsilon) if pre_norm else residual
            gate,up=linear(source,mlp_input,stem+".ffn_gate"),linear(source,mlp_input,stem+".ffn_up")
            ff=linear(source,gate/(1+np.exp(-gate))*up,stem+".ffn_down")
            if not pre_norm and not omit_post:ff=norm(source,ff,stem+".post_ffw_norm",epsilon)
            x=residual+ff
        hidden=norm(source,x,"output_norm",epsilon)
        result={"logits":linear(source,hidden,"output").copy(),"last_hidden_state":hidden.copy()}
        for l,(k,v) in states.items():result[f"present.{l}.key"],result[f"present.{l}.value"]=k.copy(),v.copy()
        steps.append(result);offset+=len(tokens)
    return steps


def run_hf(source, chunks, expected, native_steps):
    import torch
    from transformers import Olmo2Config, Olmo2ForCausalLM
    from transformers.cache_utils import DynamicCache
    pins=json.loads(Path(__file__).with_name("olmo2_sources.json").read_text())
    for key,kind in [("hf_modeling",Olmo2ForCausalLM),("hf_config",Olmo2Config)]:
        actual=Path(inspect.getfile(kind));assert hashlib.sha256(actual.read_bytes()).hexdigest()==pins[key]["sha256"],f"HF source {key} differs; re-audit reference before changing its pin"
    torch.set_num_threads(1)
    md=source.metadata
    h,heads=int(md["olmo2.embedding_length"]),int(md["olmo2.attention.head_count"])
    kh=int(md["olmo2.attention.head_count_kv"])
    factor=float(md.get("olmo2.rope.scaling.factor",md.get("olmo2.rope.scale_linear",1.)))
    rope={"rope_type":"linear" if factor!=1 else "default","rope_theta":float(md.get("olmo2.rope.freq_base",10000.))}
    if factor!=1:rope["factor"]=factor
    config=Olmo2Config(vocab_size=int(md["olmo2.vocab_size"]),hidden_size=h,intermediate_size=int(md["olmo2.feed_forward_length"]),num_hidden_layers=int(md["olmo2.block_count"]),num_attention_heads=heads,num_key_value_heads=kh,max_position_embeddings=int(md["olmo2.context_length"]),hidden_act="silu",rms_norm_eps=float(md["olmo2.attention.layer_norm_rms_epsilon"]),attention_bias=False,rope_parameters=rope,tie_word_embeddings=False,attention_dropout=0.)
    config._attn_implementation="eager"
    model=Olmo2ForCausalLM(config).cpu().float().eval()
    t=lambda name:torch.from_numpy(tensor(source,name).copy())
    state={"model.embed_tokens.weight":t("token_embd.weight"),"model.norm.weight":t("output_norm.weight"),"lm_head.weight":t("output.weight")}
    for l in range(config.num_hidden_layers):
        stem,prefix=f"blk.{l}",f"model.layers.{l}"
        for hf,raw in [("self_attn.o_proj","attn_output"),("mlp.gate_proj","ffn_gate"),("mlp.up_proj","ffn_up"),("mlp.down_proj","ffn_down"),("self_attn.q_norm","attn_q_norm"),("self_attn.k_norm","attn_k_norm"),("post_attention_layernorm","post_attention_norm"),("post_feedforward_layernorm","post_ffw_norm")]:state[f"{prefix}.{hf}.weight"]=t(f"{stem}.{raw}.weight")
        for kind,(w,bias) in zip("qkv",qkv(source,stem)):
            assert bias is None,"this HF cohort uses original bias-free projections; do not invent an absent output bias for a custom source"
            state[f"{prefix}.self_attn.{kind}_proj.weight"]=torch.from_numpy(w.copy())
    model.load_state_dict(state,strict=True)
    cache,offset,records=DynamicCache(),0,[]
    with torch.no_grad():
        for step,ids in enumerate(chunks):
            out=model.model(input_ids=torch.tensor([ids],dtype=torch.int64),position_ids=torch.arange(offset,offset+len(ids))[None],attention_mask=torch.ones((1,offset+len(ids)),dtype=torch.int64),past_key_values=cache,use_cache=True)
            cache=out.past_key_values
            actual={"last_hidden_state":out.last_hidden_state.numpy(),"logits":model.lm_head(out.last_hidden_state).numpy()}
            for l,entry in enumerate(cache.layers):
                assert type(entry).__name__=="DynamicLayer";actual[f"present.{l}.key"],actual[f"present.{l}.value"]=entry.keys.numpy(),entry.values.numpy()
            assert set(actual)==set(expected[step])==set(native_steps[step])
            for name,a in actual.items():
                e=expected[step][name];assert a.shape==e.shape and a.dtype==np.float32 and np.isfinite(a).all()
                np.testing.assert_allclose(a,e,rtol=4e-4,atol=4e-5,err_msg=f"HF step{step} {name}")
                item=native_steps[step][name];assert item["dtype"]=="float32" and item["shape"]==list(a.shape)
                native=np.asarray(item["values"],dtype=np.float32).reshape(a.shape);assert np.isfinite(native).all()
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
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--gguf",type=Path,required=True);p.add_argument("--native",type=Path,required=True);p.add_argument("--mobius",action="store_true",help="optional separate-source Python Mobius post-norm/full-QK graph comparison")
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    raw=read_tiny(args.gguf);sha=hashlib.sha256(raw).hexdigest();native_raw=read_tiny(args.native);exported=json.loads(native_raw)
    assert exported["source_sha256"]==sha and exported["source_bytes"]==len(raw)
    chunks=[[1,3],[2],[5]];assert exported["chunks"]==chunks
    from mobius.integrations.gguf._reader import GGUFModel
    pins=json.loads(Path(__file__).with_name("olmo2_sources.json").read_text())
    reader_path=Path(inspect.getfile(GGUFModel));assert hashlib.sha256(reader_path.read_bytes()).hexdigest()==pins["python_reader"]["sha256"],"GGUF reader source differs from reviewed pin; re-audit before using changed tensor/metadata interpretation"
    source=GGUFModel(args.gguf)
    try:
        assert {int(source.get_tensor_type(n)) for n in source.tensor_names}=={0},"authored original F32 only"
        expected=reference(source,chunks);whole=reference(source,[[1,3,2,5]])[0]
        assert len(exported["steps"])==len(expected)
        for a,e in zip(exported["steps"],expected):compare_native(a,e)
        compare_native(exported["whole"],whole)
        controls={}
        for name,kwargs in [("per_head_not_full_qk",{"per_head_qk":True}),("pre_not_post_norm",{"pre_norm":True}),("missing_post_norm",{"omit_post":True})]:
            wrong=reference(source,chunks,**kwargs)
            assert all(np.isfinite(value).all() for step in wrong for value in step.values()),f"wrong control {name} is nonfinite"
            e=expected[-1]["logits"];delta=np.abs(wrong[-1]["logits"]-e)
            assert np.any(delta>0.00015*(1+np.abs(e))),name;controls[name]=float(np.max(delta))
        hf=run_hf(source,chunks,expected,exported["steps"]);hf_whole=run_hf(source,[[1,3,2,5]],[whole],[exported["whole"]])
        mobius={"status":"not_requested","scope":"optional original separate F32 Python graph cohort, no runtime package claim"}
        if args.mobius:
            assert "blk.0.attn_qkv.weight" not in source.tensor_names,"Python fused source role closure not established by this controlled separate cohort"
            from qwen3_reference import run_mobius
            mobius=run_mobius(args.gguf,chunks,expected)
        assert hashlib.sha256(read_tiny(args.gguf)).hexdigest()==sha and hashlib.sha256(read_tiny(args.native)).hexdigest()==hashlib.sha256(native_raw).hexdigest()
        (args.output/"receipt.json").write_text(json.dumps({"status":"passed","source_sha256":sha,"source_bytes":len(raw),"native_sha256":hashlib.sha256(native_raw).hexdigest(),"chunks":chunks,"hf":hf,"hf_whole":hf_whole,"wrong_controls":controls,"mobius":mobius,"scope":"original F32 token-ID task; no checkpoint/tokenizer/quantization/media claim"},indent=2,allow_nan=False)+"\n")
    finally:source.close()

if __name__=="__main__":main()
