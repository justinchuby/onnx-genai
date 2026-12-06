# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Independent original-source NumPy, actual HF and actual Native full arrays.

The pinned GGUF implementation uses tanh GELU. Actual HF explicitly uses
hidden_act='gelu_new'; neither default HF ERF nor Python Mobius ERF is claimed
as a positive oracle. Only this bounded original F32 MHA fixture is admitted.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import math
import os
import stat
from pathlib import Path
import numpy as np
F=np.float32
TOL=F(0.00015)
PRIMARY_PINS = {'configuration_gpt_neox.py': '80a753e67579a70dba18bff28d3fada783201e517030f2b692d3e57e5dcd75cb', 'modeling_gpt_neox.py': 'c8684ddf23ca40c8151459902f89b19b13372aeb766cc21afc8a5323ac55f538', '_reader.py': 'd588abb55a98a10ece8d60a7e8c67f8bab15ff7d060a986b9fefaf2e7a83ca83'}

def read_tiny(path):
    # One coarse bound on the actual opened regular-file descriptor.
    limit=64*1024**2
    with path.open("rb") as stream:
        before=os.fstat(stream.fileno())
        assert stat.S_ISREG(before.st_mode) and 0<before.st_size<=limit, f"{path}: expected bounded positive regular authored-tiny file"
        data=stream.read(limit+1)
        after=os.fstat(stream.fileno())
        assert len(data)==before.st_size and len(data)<=limit, f"{path}: file grew/truncated during bounded read"
        assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns), f"{path}: opened file changed during read"
        return data

def primary(cls):
    path=Path(inspect.getfile(cls))
    assert hashlib.sha256(path.read_bytes()).hexdigest()==PRIMARY_PINS[path.name],f"primary source changed: {path}; re-audit before numerical claims"
    return {"path":str(path.resolve()),"sha256":PRIMARY_PINS[path.name]}

def near(actual,expected,label):
    assert actual.shape==expected.shape,f"{label}: shape {actual.shape} != {expected.shape}"
    assert np.isfinite(actual).all() and np.isfinite(expected).all(),label
    delta=np.abs(actual-expected)
    assert np.all(delta<=TOL*(F(1)+np.abs(expected))),f"{label}: max_abs={np.max(delta) if delta.size else 0}"
    return {"name":label,"values":int(actual.size),"max_abs":float(np.max(delta)) if delta.size else 0.}

class Source:
    def __init__(self,reader):
        self.reader=reader
        assert reader.architecture=="gptneox"
        self.h=int(self.fact("embedding_length"));self.layers=int(self.fact("block_count"))
        self.heads=int(self.fact("attention.head_count"));self.kv=int(self.fact("attention.head_count_kv",self.heads));self.width=self.h//self.heads
        self.rotary=int(self.fact("rope.dimension_count",self.width));self.base=float(self.fact("rope.freq_base",10000.));self.eps=F(self.fact("attention.layer_norm_epsilon"))
        self.parallel=self.fact("use_parallel_residual");assert isinstance(self.parallel,bool)
        self.ff=int(self.fact("feed_forward_length"));self.context=int(self.fact("context_length"))
        assert (self.h,self.layers,self.heads,self.kv,self.ff,self.context)==(16,2,2,2,23,19),"bounded authored MHA fixture only; grouped-head and half-cache Native cases have separate scalar-only scope"
        assert self.rotary in (4,8) and self.base==10000. and self.eps==F(1e-5)
        self.storage={name:int(reader.get_tensor_type(name))for name in reader.tensor_names}
        assert set(self.storage.values())=={0},"original F32 only; no mixed-storage/full-checkpoint claim"
    def fact(self,suffix,default=None):
        return self.reader.metadata.get("gptneox."+suffix,default)
    def w(self,name):
        return self.reader.get_tensor(name).astype(np.float32)
    def affine(self,x,stem,ignore_bias=False):
        result=x@self.w(stem+".weight").T
        if not ignore_bias and stem+".bias" in self.storage:result=result+self.w(stem+".bias")
        return result
    def norm(self,x,stem,ignore_bias=False):
        centered=x-np.mean(x,axis=-1,keepdims=True,dtype=np.float32)
        result=centered/np.sqrt(np.mean(centered*centered,axis=-1,keepdims=True,dtype=np.float32)+self.eps)*self.w(stem+".weight")
        return result if ignore_bias else result+self.w(stem+".bias")
    def qkv(self,x,stem,wrong_interleaved=False,ignore_bias=False):
        weight,bias=self.w(stem+".attn_qkv.weight"),self.w(stem+".attn_qkv.bias")
        assert weight.shape==(3*self.h,self.h) and bias.shape==(3*self.h,)
        if wrong_interleaved:
            matrices=[weight.reshape(self.heads,3,self.width,self.h)[:,field].reshape(self.h,self.h)for field in range(3)]
            biases=[bias.reshape(self.heads,3,self.width)[:,field].reshape(self.h)for field in range(3)]
        else:
            matrices=np.split(weight,3,axis=0);biases=np.split(bias,3)
        return [x@w.T+(F(0)if ignore_bias else b)for w,b in zip(matrices,biases,strict=True)]
    def rope(self,x,positions,width):
        x=x.reshape(1,x.shape[1],self.heads,self.width)
        frequency=self.base**(-2*np.arange(width//2,dtype=np.float64)/width)
        angles=positions[...,None,None]*frequency
        c,s=np.cos(angles).astype(np.float32),np.sin(angles).astype(np.float32)
        a,b=x[...,:width//2],x[...,width//2:width]
        return np.concatenate((a*c-b*s,b*c+a*s,x[...,width:]),axis=-1)
    def run(self,chunks,positions,wrong=None):
        states=[{"key":np.zeros((1,self.heads,0,self.width),np.float32),"value":np.zeros((1,self.heads,0,self.width),np.float32)}for _ in range(self.layers)]
        output=[];past=0
        for ids,pos in zip(chunks,positions,strict=True):
            x=self.w("token_embd.weight")[np.asarray([ids],np.int64)]
            pos=np.asarray([pos],np.int64)
            if wrong=="cache_positions":pos=np.arange(past,past+len(ids),dtype=np.int64)[None]
            for layer in range(self.layers):
                stem=f"blk.{layer}";original=x;ignore=wrong=="missing_bias"
                normalized=self.norm(x,stem+".attn_norm",ignore)
                q,k,v=self.qkv(normalized,stem,wrong=="interleaved",ignore)
                rotary=self.width if wrong=="full_rope" else self.rotary
                q,k=self.rope(q,pos,rotary),self.rope(k,pos,rotary)
                states[layer]["key"]=np.concatenate((states[layer]["key"],k.transpose(0,2,1,3)),axis=2)
                states[layer]["value"]=np.concatenate((states[layer]["value"],v.reshape(1,len(ids),self.heads,self.width).transpose(0,2,1,3)),axis=2)
                score=q.transpose(0,2,1,3)@states[layer]["key"].transpose(0,1,3,2)/F(np.sqrt(self.width))
                visible=np.arange(past+len(ids))[None]<=np.arange(past,past+len(ids))[:,None]
                score=np.where(visible[None,None],score,-np.inf)
                probability=np.exp(score-np.max(score,axis=-1,keepdims=True));probability/=np.sum(probability,axis=-1,keepdims=True,dtype=np.float32)
                context=(probability@states[layer]["value"]).transpose(0,2,1,3).reshape(1,len(ids),self.h)
                attention=self.affine(context,stem+".attn_output",ignore)
                parallel=not self.parallel if wrong=="residual" else self.parallel
                mlp_input=normalized if wrong=="shared_norm" else self.norm(original if parallel else original+attention,stem+".ffn_norm",ignore)
                up=self.affine(mlp_input,stem+".ffn_up",ignore)
                if wrong=="erf":activated=F(.5)*up*(F(1)+np.asarray([math.erf(float(v)/math.sqrt(2))for v in up.ravel()],np.float32).reshape(up.shape))
                else:activated=F(.5)*up*(F(1)+np.tanh(F(math.sqrt(2/math.pi))*(up+F(.044715)*up*up*up)))
                ffn=self.affine(activated,stem+".ffn_down",ignore)
                x=original+(attention+ffn)if parallel else (original+attention)+ffn
            hidden=self.norm(x,"output_norm",wrong=="missing_bias")
            result={"logits":self.affine(hidden,"output",wrong=="missing_bias"),"last_hidden_state":hidden}
            for layer,state in enumerate(states):
                for name,value in state.items():result[f"present.{layer}.{name}"]=value.copy()
            output.append(result);past+=len(ids)
        return output

def hf_compare(source,chunks,positions,expected,native_steps,embeds):
    import torch
    from transformers import DynamicCache
    from transformers.models.gpt_neox.configuration_gpt_neox import GPTNeoXConfig
    from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXForCausalLM
    pins=[primary(GPTNeoXConfig),primary(GPTNeoXForCausalLM)]
    config=GPTNeoXConfig(vocab_size=7,hidden_size=source.h,intermediate_size=source.ff,num_hidden_layers=source.layers,num_attention_heads=source.heads,max_position_embeddings=source.context,layer_norm_eps=float(source.eps),hidden_act="gelu_new",use_parallel_residual=source.parallel,attention_bias=True,hidden_dropout=0.,attention_dropout=0.,tie_word_embeddings=False,rope_parameters={"rope_type":"default","rope_theta":source.base,"partial_rotary_factor":source.rotary/source.width})
    config._attn_implementation="eager";model=GPTNeoXForCausalLM(config).cpu().float().eval()
    tensor=lambda value:torch.from_numpy(np.asarray(value,np.float32).copy())
    state={"gpt_neox.embed_in.weight":tensor(source.w("token_embd.weight")),"lm_head.weight":tensor(source.w("output.weight")),"gpt_neox.final_layer_norm.weight":tensor(source.w("output_norm.weight")),"gpt_neox.final_layer_norm.bias":tensor(source.w("output_norm.bias"))}
    for layer in range(source.layers):
        stem,prefix=f"blk.{layer}",f"gpt_neox.layers.{layer}"
        for suffix in ("weight","bias"):
            for hf,gguf in (("input_layernorm","attn_norm"),("post_attention_layernorm","ffn_norm"),("attention.dense","attn_output"),("mlp.dense_h_to_4h","ffn_up"),("mlp.dense_4h_to_h","ffn_down")):
                state[f"{prefix}.{hf}.{suffix}"]=tensor(source.w(f"{stem}.{gguf}.{suffix}"))
            original=source.w(f"{stem}.attn_qkv.{suffix}")
            fields=np.split(original,3,axis=0)
            shape=(source.heads,source.width,source.h)if suffix=="weight"else(source.heads,source.width)
            # Reference-side adaptation only: reverse primary converter's row
            # grouping for real HF Linear, never modify/repack Native source.
            interleaved=np.stack([field.reshape(shape)for field in fields],axis=1).reshape(original.shape)
            state[f"{prefix}.attention.query_key_value.{suffix}"]=tensor(interleaved)
    model.load_state_dict(state,strict=True)
    hidden=[];hook=model.gpt_neox.final_layer_norm.register_forward_hook(lambda module,inputs,output:hidden.append(output.detach().numpy().copy()))
    cache=DynamicCache(config=config);seen=0;comparisons=[]
    with torch.no_grad():
        for step,(ids,pos)in enumerate(zip(chunks,positions,strict=True)):
            hidden.clear()
            kwargs={"inputs_embeds":tensor(source.w("token_embd.weight")[np.asarray([ids],np.int64)])}if embeds else{"input_ids":torch.tensor([ids])}
            result=model(**kwargs,position_ids=torch.tensor([pos]),attention_mask=torch.ones((1,seen+len(ids)),dtype=torch.int64),past_key_values=cache,use_cache=True)
            cache=result.past_key_values;assert len(hidden)==1
            actual={"logits":result.logits.numpy(),"last_hidden_state":hidden[0]}
            for layer in range(source.layers):
                entry=cache.layers[layer];assert type(entry).__name__=="DynamicLayer","unrecognized primary cache; do not fabricate missing arrays"
                actual[f"present.{layer}.key"],actual[f"present.{layer}.value"]=entry.keys.numpy(),entry.values.numpy()
            assert set(actual)==set(expected[step])
            for name,value in actual.items():
                assert value.dtype==np.float32
                comparisons.append(near(value,expected[step][name],f"HF step{step} {name}"))
                record=native_steps[step][name];assert record["dtype"]==1
                native=np.asarray(record["values"],np.float32).reshape(record["shape"])
                comparisons.append(near(native,value,f"Native versus actual HF step{step} {name}"))
            seen+=len(ids)
    hook.remove()
    return {"pins":pins,"hidden_act":"gelu_new","scope":"explicit tanh GELU matches pinned GGUF, not default HF/Mobius ERF","comparisons":comparisons}

def main():
    parser=argparse.ArgumentParser();parser.add_argument("output",type=Path);parser.add_argument("--gguf",type=Path,required=True);parser.add_argument("--native",type=Path,required=True);args=parser.parse_args()
    source_bytes=read_tiny(args.gguf);source_sha=hashlib.sha256(source_bytes).hexdigest();native_bytes=read_tiny(args.native);observation=json.loads(native_bytes)
    assert observation["source_sha256"]==source_sha and observation["source_bytes"]==len(source_bytes)
    assert observation["ids"]==[1,3,2,4] and observation["positions"]==[0,3,7,9] and observation["cache_dtype"]==1,"actual F32 MHA export only; half/GQA source cases are independently scoped scalar tests"
    from mobius.integrations.gguf._reader import GGUFModel
    reader_pin=primary(GGUFModel);reader=GGUFModel(args.gguf)
    try:
        source=Source(reader);comparisons=[];hf=[]
        suites=observation["suites"]
        assert len(suites)==5 and {(tuple(s["chunks"]),s["inputs_embeds"])for s in suites}=={((4,),False),((3,1),False),((1,2,1),False),((1,1,1,1),False),((2,1,1),True)}
        for suite in suites:
            chunks=[];positions=[];end=0
            for count in suite["chunks"]:
                chunks.append(observation["ids"][end:end+count]);positions.append(observation["positions"][end:end+count]);end+=count
            assert end==4 and len(suite["steps"])==len(chunks)
            expected=source.run(chunks,positions)
            for step,(observed,reference)in enumerate(zip(suite["steps"],expected,strict=True)):
                assert set(observed)==set(reference)
                for name,record in observed.items():
                    assert record["dtype"]==1
                    value=np.asarray(record["values"],np.float32).reshape(record["shape"])
                    comparisons.append(near(value,reference[name],f"Native step{step} {name}"))
            hf.append({"chunks":suite["chunks"],"inputs_embeds":suite["inputs_embeds"],"result":hf_compare(source,chunks,positions,expected,suite["steps"],suite["inputs_embeds"])})
        chunks,positions=[[1,3],[2],[4]],[[0,3],[7],[9]];expected=source.run(chunks,positions)
        controls={}
        for name in ("shared_norm","residual","interleaved","full_rope","cache_positions","missing_bias","erf"):
            if name=="full_rope" and source.rotary==source.width:
                controls[name]={"status":"not_applicable_full_rotary_source","max_abs":None,"distinguishes_at_native_tolerance":False};continue
            with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
                wrong_steps=source.run(chunks,positions,wrong=name);wrong=wrong_steps[-1]["logits"];delta=np.abs(wrong-expected[-1]["logits"])
            finite=bool(all(np.isfinite(value).all() for step in wrong_steps for value in step.values())and np.isfinite(delta).all());distinguished=finite and bool(np.any(delta>TOL*(F(1)+np.abs(expected[-1]["logits"]))))
            controls[name]={"status":"nonfinite_wrong_control"if not finite else("distinguished"if distinguished else"fixture_does_not_distinguish_at_native_tolerance"),"max_abs":float(np.max(delta))if finite else None,"distinguishes_at_native_tolerance":distinguished}
            if name!="erf":assert distinguished,f"required structural control {name} is weak; strengthen fixture, never relax tolerance"
        assert hashlib.sha256(read_tiny(args.gguf)).hexdigest()==source_sha and read_tiny(args.native)==native_bytes
        args.output.mkdir(parents=True,exist_ok=False)
        np.savez(args.output/"expected.npz",**{f"step{step}/{name}":value for step,arrays in enumerate(expected)for name,value in arrays.items()})
        report={"status":"passed","source_sha256":source_sha,"source_bytes":len(source_bytes),"storage":source.storage,"scope":"bounded authored original F32 MHA GGUF; actual Native and explicit HF gelu_new compared independently to original-source NumPy and directly to each other on complete arrays; no default HF/Mobius ERF, Japanese, mixed-storage or real-checkpoint parity claim","native":comparisons,"actual_hf":hf,"wrong_controls":controls,"reader_pin":reader_pin,"native_sha256":hashlib.sha256(native_bytes).hexdigest(),"tolerance":float(TOL)}
        (args.output/"receipt.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    finally:reader.close()
if __name__=="__main__":main()
