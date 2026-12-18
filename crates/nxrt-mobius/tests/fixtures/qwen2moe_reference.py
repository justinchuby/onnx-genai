# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Bounded original Qwen2MoE F32 GGUF: NumPy, actual HF and Native observations.
Native arrays are comparisons, never source math/weight inputs. No fake goldens.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import stat
import numpy as np
F=np.float32

def tiny(path):
    with path.open('rb') as stream:
        info=os.fstat(stream.fileno())
        assert stat.S_ISREG(info.st_mode) and 0<info.st_size<=64*1024**2, 'authored original tiny fixtures/observations only; no full checkpoint reader'
        data=stream.read(64*1024**2+1)
        assert len(data)==info.st_size and len(data)<=64*1024**2
        return data

def sigmoid(x):return F(1)/(F(1)+np.exp(-x))
def silu(x):return x*sigmoid(x)
class Source:
    def __init__(self,reader):
        self.reader=reader
        assert reader.architecture=='qwen2moe'
        self.h,self.layers,self.q,self.kv,self.d,self.e,self.top,self.i,self.s,self.v=(int(self.fact(name)) for name in ['embedding_length','block_count','attention.head_count','attention.head_count_kv','attention.key_length','expert_count','expert_used_count','expert_feed_forward_length','expert_shared_feed_forward_length','vocab_size'])
        assert (self.h,self.layers,self.q,self.kv,self.d,self.e,self.top,self.i,self.s,self.v)==(16,3,4,2,4,3,2,6,10,7), 'bounded authored cohort, not full-model validation'
        self.eps=F(self.fact('attention.layer_norm_rms_epsilon'))
        self.storage={name:int(reader.get_tensor_type(name)) for name in reader.tensor_names}
        assert set(self.storage.values())=={0}, 'original F32 cohort only'
    def fact(self,name):return self.reader.metadata['qwen2moe.'+name]
    def has(self,name):return name in self.reader.tensor_names
    def w(self,name):return self.reader.get_tensor(name).astype(np.float32)
    def linear(self,x,name):
        out=x@self.w(name+'.weight').T
        return out+self.w(name+'.bias') if self.has(name+'.bias') else out
    def norm(self,x,name):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True,dtype=np.float32)+self.eps)*self.w(name+'.weight')
    def projections(self,stem):
        if self.has(stem+'.attn_qkv.weight'):
            weights=np.split(self.w(stem+'.attn_qkv.weight'),[self.q*self.d,(self.q+self.kv)*self.d])
            if self.has(stem+'.attn_qkv.bias'):bias=np.split(self.w(stem+'.attn_qkv.bias'),[self.q*self.d,(self.q+self.kv)*self.d])
            else:bias=[self.w(stem+f'.attn_{kind}.bias') if self.has(stem+f'.attn_{kind}.bias') else None for kind in 'qkv']
            return list(zip(weights,bias,strict=True))
        return [(self.w(stem+f'.attn_{kind}.weight'),self.w(stem+f'.attn_{kind}.bias') if self.has(stem+f'.attn_{kind}.bias') else None) for kind in 'qkv']
    def run(self,chunks,positions,*,renormalize=False,ungated_shared=False,qk_norm=False):
        state=[{'key':np.zeros((1,self.kv,0,self.d),np.float32),'value':np.zeros((1,self.kv,0,self.d),np.float32)} for _ in range(self.layers)]
        outputs=[]
        for ids,pos in zip(chunks,positions,strict=True):
            x=self.w('token_embd.weight')[np.asarray([ids],np.int64)]
            pos=np.asarray([pos],np.float32)
            for layer in range(self.layers):
                stem=f'blk.{layer}';n=self.norm(x,stem+'.attn_norm')
                q,k,v=[n@w.T+(bias if bias is not None else F(0)) for w,bias in self.projections(stem)]
                q=q.reshape(1,len(ids),self.q,self.d);k=k.reshape(1,len(ids),self.kv,self.d);v=v.reshape(1,len(ids),self.kv,self.d)
                if qk_norm:
                    q=q/np.sqrt(np.mean(q*q,axis=-1,keepdims=True,dtype=np.float32)+self.eps)
                    k=k/np.sqrt(np.mean(k*k,axis=-1,keepdims=True,dtype=np.float32)+self.eps)
                frequency=F(float(self.fact('rope.freq_base')))**(-F(2)*np.arange(self.d//2,dtype=np.float32)/F(self.d))
                angle=pos[...,None]*frequency;cos=np.cos(angle)[...,None,:];sin=np.sin(angle)[...,None,:]
                def rope(value):
                    left,right=np.split(value,2,axis=-1)
                    return np.concatenate((left*cos-right*sin,right*cos+left*sin),axis=-1)
                q,k=rope(q),rope(k);old=state[layer]['key'].shape[2]
                state[layer]['key']=np.concatenate((state[layer]['key'],k.transpose(0,2,1,3)),axis=2)
                state[layer]['value']=np.concatenate((state[layer]['value'],v.transpose(0,2,1,3)),axis=2)
                keys,values=(np.repeat(state[layer][name],self.q//self.kv,axis=1) for name in ['key','value'])
                scores=q.transpose(0,2,1,3)@keys.transpose(0,1,3,2)/F(np.sqrt(self.d))
                visible=np.arange(keys.shape[2])[None]<=np.arange(old,old+len(ids))[:,None]
                scores=np.where(visible[None,None],scores,-np.inf)
                probs=np.exp(scores-np.max(scores,axis=-1,keepdims=True));probs/=np.sum(probs,axis=-1,keepdims=True,dtype=np.float32)
                attention=(probs@values).transpose(0,2,1,3).reshape(1,len(ids),self.q*self.d)
                x=x+self.linear(attention,stem+'.attn_output');n=self.norm(x,stem+'.ffn_norm')
                logits=self.linear(n,stem+'.ffn_gate_inp');probs=np.exp(logits-np.max(logits,axis=-1,keepdims=True));probs/=np.sum(probs,axis=-1,keepdims=True,dtype=np.float32)
                chosen=np.argsort(-probs,axis=-1,kind='stable')[...,:self.top];weights=np.take_along_axis(probs,chosen,axis=-1)
                if renormalize:weights=weights/np.sum(weights,axis=-1,keepdims=True,dtype=np.float32)
                bank=self.w(stem+'.ffn_gate_up_exps.weight') if self.has(stem+'.ffn_gate_up_exps.weight') else np.concatenate((self.w(stem+'.ffn_gate_exps.weight'),self.w(stem+'.ffn_up_exps.weight')),axis=1)
                down=self.w(stem+'.ffn_down_exps.weight');routed=np.zeros_like(n)
                for token in range(len(ids)):
                    for lane,expert in enumerate(chosen[0,token]):
                        gate,up=np.split(bank[expert]@n[0,token],2)
                        routed[0,token]+=(down[expert]@(silu(gate)*up))*weights[0,token,lane]
                shared=self.linear(silu(self.linear(n,stem+'.ffn_gate_shexp'))*self.linear(n,stem+'.ffn_up_shexp'),stem+'.ffn_down_shexp')
                gate=F(1) if ungated_shared else sigmoid(n@self.w(stem+'.ffn_gate_inp_shexp.weight'))[...,None]
                x=x+routed+shared*gate
            hidden=self.norm(x,'output_norm');result={'last_hidden_state':hidden,'logits':self.linear(hidden,'output')}
            for layer in range(self.layers):
                for kind in ['key','value']:result[f'present.{layer}.{kind}']=state[layer][kind].copy()
            outputs.append(result)
        return outputs

def hf(source,chunks,positions,expected,embeds,pins,native_steps):
    import torch
    from transformers import Qwen2MoeConfig,Qwen2MoeForCausalLM,DynamicCache
    for label,kind in [('hf_config',Qwen2MoeConfig),('hf_model',Qwen2MoeForCausalLM)]:
        path=Path(inspect.getfile(kind));assert hashlib.sha256(path.read_bytes()).hexdigest()==pins[label]['sha256'], 'primary source changed; re-audit before using a different oracle'
    torch.set_num_threads(1)
    config=Qwen2MoeConfig(vocab_size=source.v,hidden_size=source.h,intermediate_size=source.i*source.top,num_hidden_layers=source.layers,num_attention_heads=source.q,num_key_value_heads=source.kv,max_position_embeddings=19,rms_norm_eps=float(source.eps),hidden_act='silu',num_experts=source.e,num_experts_per_tok=source.top,moe_intermediate_size=source.i,shared_expert_intermediate_size=source.s,norm_topk_prob=False,decoder_sparse_step=1,mlp_only_layers=[],qkv_bias=all(b is not None for _,b in source.projections('blk.0')),tie_word_embeddings=False,use_sliding_window=False,attention_dropout=0.,experts_implementation='eager',rope_parameters={'rope_type':'default','rope_theta':float(source.fact('rope.freq_base'))})
    config._attn_implementation='eager';model=Qwen2MoeForCausalLM(config).cpu().float().eval()
    assert model.config._experts_implementation=='eager', 'actual HF reference must select its supported eager experts on CPU'
    t=lambda a:torch.from_numpy(np.asarray(a,np.float32).copy())
    state={'model.embed_tokens.weight':t(source.w('token_embd.weight')),'model.norm.weight':t(source.w('output_norm.weight')),'lm_head.weight':t(source.w('output.weight'))}
    for layer in range(source.layers):
        stem,prefix=f'blk.{layer}',f'model.layers.{layer}'
        for name,raw in [('input_layernorm','attn_norm'),('post_attention_layernorm','ffn_norm')]:state[prefix+f'.{name}.weight']=t(source.w(stem+f'.{raw}.weight'))
        for name,(w,bias) in zip('qkv',source.projections(stem),strict=True):
            state[prefix+f'.self_attn.{name}_proj.weight']=t(w)
            if config.qkv_bias:assert bias is not None;state[prefix+f'.self_attn.{name}_proj.bias']=t(bias)
        state[prefix+'.self_attn.o_proj.weight']=t(source.w(stem+'.attn_output.weight'))
        bank=source.w(stem+'.ffn_gate_up_exps.weight') if source.has(stem+'.ffn_gate_up_exps.weight') else np.concatenate((source.w(stem+'.ffn_gate_exps.weight'),source.w(stem+'.ffn_up_exps.weight')),axis=1)
        state[prefix+'.mlp.experts.gate_up_proj']=t(bank);state[prefix+'.mlp.experts.down_proj']=t(source.w(stem+'.ffn_down_exps.weight'));state[prefix+'.mlp.gate.weight']=t(source.w(stem+'.ffn_gate_inp.weight'))
        for name,raw in [('gate_proj','ffn_gate_shexp'),('up_proj','ffn_up_shexp'),('down_proj','ffn_down_shexp')]:state[prefix+f'.mlp.shared_expert.{name}.weight']=t(source.w(stem+f'.{raw}.weight'))
        state[prefix+'.mlp.shared_expert_gate.weight']=t(source.w(stem+'.ffn_gate_inp_shexp.weight')[None])
    model.load_state_dict(state,strict=True);cache=DynamicCache(config=config);offset=0;records=[]
    with torch.no_grad():
        for step,(ids,pos) in enumerate(zip(chunks,positions,strict=True)):
            kwargs={'inputs_embeds':t(source.w('token_embd.weight')[np.asarray([ids],np.int64)])} if embeds else {'input_ids':torch.tensor([ids],dtype=torch.int64)}
            out=model.model(**kwargs,position_ids=torch.tensor([pos],dtype=torch.int64),attention_mask=torch.ones((1,offset+len(ids)),dtype=torch.int64),past_key_values=cache,use_cache=True);cache=out.past_key_values
            actual={'last_hidden_state':out.last_hidden_state.numpy(),'logits':model.lm_head(out.last_hidden_state).numpy()}
            for layer,entry in enumerate(cache.layers):
                assert type(entry).__name__=='DynamicLayer'
                actual[f'present.{layer}.key'],actual[f'present.{layer}.value']=entry.keys.numpy(),entry.values.numpy()
            assert set(actual)==set(expected[step])
            for name,value in actual.items():
                target=expected[step][name];assert value.dtype==target.dtype==np.float32 and value.shape==target.shape and np.isfinite(value).all() and np.isfinite(target).all()
                np.testing.assert_allclose(value,target,rtol=4e-4,atol=4e-5,err_msg=f'actual HF step{step} {name}')
                item=native_steps[step][name]
                assert item['dtype']==1 and item['shape']==list(value.shape)
                native=np.asarray(item['values'],np.float32).reshape(value.shape)
                assert np.isfinite(native).all()
                np.testing.assert_allclose(native,value,rtol=4e-4,atol=4e-5,err_msg=f'Native versus actual HF step{step} {name}')
                records.append({'step':step,'name':name,'max_abs':float(np.max(np.abs(value-target))) if value.size else 0.,'native_vs_hf_max_abs':float(np.max(np.abs(native-value))) if value.size else 0.})
            offset+=len(ids)
    return records

def main():
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);parser.add_argument('--gguf',type=Path,required=True);parser.add_argument('--native',type=Path,required=True);args=parser.parse_args()
    raw=tiny(args.gguf);observed_raw=tiny(args.native);observed=json.loads(observed_raw)
    assert observed['source_sha256']==hashlib.sha256(raw).hexdigest() and observed['source_bytes']==len(raw)
    assert observed['ids']==[1,3,2,5,4,2] and observed['positions']==[0,2,4,6,8,10]
    pins=json.loads(Path(__file__).with_name('qwen2moe').joinpath('sources.json').read_text())
    from mobius.integrations.gguf._reader import GGUFModel
    assert hashlib.sha256(Path(inspect.getfile(GGUFModel)).read_bytes()).hexdigest()==pins['gguf_reader']['sha256']
    reader=GGUFModel(args.gguf)
    try:
        source=Source(reader);records=[];framework=[];expected_suites={((6,),False),((5,1),False),((2,1,2,1),False),((1,1,1,1,1,1),False),((2,1,2,1),True)}
        assert {(tuple(s['chunks']),s['inputs_embeds']) for s in observed['suites']}==expected_suites and len(observed['suites'])==5
        for suite in observed['suites']:
            chunks=[];positions=[];offset=0
            for count in suite['chunks']:chunks.append(observed['ids'][offset:offset+count]);positions.append(observed['positions'][offset:offset+count]);offset+=count
            assert offset==6;expected=source.run(chunks,positions);assert len(suite['steps'])==len(expected)
            for step,(actual,target) in enumerate(zip(suite['steps'],expected,strict=True)):
                assert set(actual)==set(target)
                for name,item in actual.items():
                    assert item['dtype']==1;value=np.asarray(item['values'],np.float32).reshape(item['shape']);reference=target[name]
                    assert value.shape==reference.shape and np.isfinite(value).all() and np.isfinite(reference).all()
                    delta=np.abs(value-reference);assert np.all(delta<=F(.00015)*(F(1)+np.abs(reference))),f'Native {name} step{step}'
                    records.append({'chunks':suite['chunks'],'inputs_embeds':suite['inputs_embeds'],'step':step,'name':name,'values':int(value.size),'max_abs':float(np.max(delta)) if value.size else 0.})
            framework.extend(hf(source,chunks,positions,expected,suite['inputs_embeds'],pins,suite['steps']))
        chunks=[[1,3],[2],[5,4],[2]];positions=[[0,2],[4],[6,8],[10]];correct=source.run(chunks,positions);controls={}
        for name in ['renormalize','ungated_shared','qk_norm']:
            wrong=source.run(chunks,positions,**{name:True});assert all(np.isfinite(array).all() for output in wrong for array in output.values()),'nonfinite wrong math cannot count as finite semantic differentiation'
            delta=np.abs(wrong[-1]['logits']-correct[-1]['logits']);assert np.any(delta>F(.00015)*(F(1)+np.abs(correct[-1]['logits']))),f'authored fixture does not distinguish {name}'
            controls[name]={'max_abs':float(np.max(delta)),'status':'finite-distinguished-at-existing-Native-tolerance'}
        assert hashlib.sha256(tiny(args.gguf)).digest()==hashlib.sha256(raw).digest() and tiny(args.native)==observed_raw
        args.output.mkdir(parents=True,exist_ok=False)
        report={'status':'passed','hf_experts_implementation':'eager','source_sha256':hashlib.sha256(raw).hexdigest(),'source_bytes':len(raw),'native_sha256':hashlib.sha256(observed_raw).hexdigest(),'storage':source.storage,'native':records,'actual_hf':framework,'wrong_controls':controls,'scope':'authored original F32 all-MoE text source; actual Native and actual HF compared independently against same-source NumPy complete arrays; no full checkpoint/quantized/tokenizer/media claim'}
        (args.output/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    finally:reader.close()
if __name__=='__main__':main()
