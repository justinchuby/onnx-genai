"""Independent original JAIS-2 GGUF NumPy arithmetic; no Native expected values.
Source-only until a producing Native gate supplies real observations. Actual HF is N/A.
"""
from __future__ import annotations
import argparse, hashlib, inspect, json, os, stat
from pathlib import Path
import numpy as np
F=np.float32
LIMIT=64*1024**2

def digest(raw):return hashlib.sha256(raw).hexdigest()
def tiny(path):
    with Path(path).open('rb') as stream:
        before=os.fstat(stream.fileno());assert stat.S_ISREG(before.st_mode) and 0<before.st_size<=LIMIT, ('tiny source/observations require regular positive bounded file',str(path),before.st_mode,before.st_size,LIMIT)
        raw=stream.read(LIMIT+1);after=os.fstat(stream.fileno())
        stamp=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        assert stamp(before)==stamp(after) and len(raw)==before.st_size and len(raw)<=LIMIT, ('tiny file changed or extent differs',str(path),stamp(before),stamp(after),len(raw),LIMIT)
        return raw

def source_bytes(reader,path):
    with reader.open_source_descriptor() as fd:
        before=os.fstat(fd);assert stat.S_ISREG(before.st_mode) and 0<before.st_size<=LIMIT, ('retained source requires regular positive bounded file',str(path),before.st_mode,before.st_size,LIMIT)
        raw=os.pread(fd,LIMIT+1,0);after=os.fstat(fd)
        stamp=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        matches=reader.source_matches_path()
        assert stamp(before)==stamp(after)==reader.source_identity and len(raw)==before.st_size and matches, ('retained source identity/extent/path differs',str(path),stamp(before),stamp(after),reader.source_identity,len(raw),matches)
        return raw

class Source:
    def __init__(self,reader):
        self.reader=reader;assert reader.architecture=='jais2'
        self.h=self.integer('embedding_length');self.q=self.integer('attention.head_count');self.kv=self.integer('attention.head_count_kv',self.q)
        self.d=self.integer('attention.key_length',self.h//self.q);self.i=self.integer('feed_forward_length');self.layers=self.integer('block_count')
        assert self.q%self.kv==0 and self.d%2==0 and self.integer('attention.value_length',self.h//self.q)==self.integer('rope.dimension_count',self.h//self.q)==self.d
        self.eps=self.number('attention.layer_norm_epsilon');self.base=self.number('rope.freq_base',10000)
        assert self.eps>0 and self.base>0 and reader.metadata.get('jais2.attention.causal',True) is True
        kind=reader.metadata.get('jais2.rope.scaling.type');assert kind in (None,'none','linear')
        assert not ('jais2.rope.scaling.factor' in reader.metadata and 'jais2.rope.scale_linear' in reader.metadata)
        self.scale=self.number('rope.scaling.factor',reader.metadata.get('jais2.rope.scale_linear',1))
        assert self.scale>0 and (kind!='none' or self.scale==F(1))
        self.fused=self.has('blk.0.attn_qkv.weight');self.bias=self.has('blk.0.attn_qkv.bias') or self.has('blk.0.attn_q.bias');self.tied=not self.has('output.weight')
        assert all(int(reader.get_tensor_type(name))==0 for name in reader.tensor_names),'authored original F32 source only'
        embedding=self.w('token_embd.weight');assert embedding.ndim==2 and embedding.shape[1]==self.h;self.v=embedding.shape[0]
        assert self.integer('vocab_size',self.v)==self.v
        expected={'token_embd.weight','output_norm.weight','output_norm.bias'}
        if not self.tied:expected.add('output.weight');assert self.w('output.weight').shape==embedding.shape
        assert self.w('output_norm.weight').shape==self.w('output_norm.bias').shape==(self.h,)
        for layer in range(self.layers):
            stem=f'blk.{layer}'
            for norm in ('attn_norm','ffn_norm'):
                for suffix in ('weight','bias'):
                    name=f'{stem}.{norm}.{suffix}';expected.add(name);assert self.w(name).shape==(self.h,)
            for role,shape in [('attn_output',(self.h,self.q*self.d)),('ffn_up',(self.i,self.h)),('ffn_down',(self.h,self.i))]:
                for suffix,extent in [('weight',shape),('bias',(shape[0],))]:
                    name=f'{stem}.{role}.{suffix}';expected.add(name);assert self.w(name).shape==extent
            projections=[('qkv',(self.q+2*self.kv)*self.d)] if self.fused else [('q',self.q*self.d),('k',self.kv*self.d),('v',self.kv*self.d)]
            for role,width in projections:
                name=f'{stem}.attn_{role}.weight';expected.add(name);assert self.w(name).shape==(width,self.h)
                if self.bias:
                    name=f'{stem}.attn_{role}.bias';expected.add(name);assert self.w(name).shape==(width,)
        assert set(reader.tensor_names)==expected, ('requires exact original plain FFN/affine LayerNorm/complete QKV inventory',{'extra':sorted(set(reader.tensor_names)-expected),'missing':sorted(expected-set(reader.tensor_names))})
    def has(self,name):return name in self.reader.tensor_names
    def w(self,name):
        value=self.reader.get_tensor(name).astype(np.float32);assert np.isfinite(value).all(),name;return value
    def integer(self,name,default=None):
        value=self.reader.metadata.get('jais2.'+name,default)
        assert isinstance(value,(int,np.integer)) and not isinstance(value,(bool,np.bool_)) and value>0,name
        return int(value)
    def number(self,name,default=None):
        value=self.reader.metadata.get('jais2.'+name,default)
        assert isinstance(value,(int,float,np.integer,np.floating)) and not isinstance(value,(bool,np.bool_)),name
        value=F(value);assert np.isfinite(value),name;return value
    def linear(self,x,stem):
        value=x@self.w(stem+'.weight').T
        return value+self.w(stem+'.bias') if self.has(stem+'.bias') else value
    def norm(self,x,stem,control):
        if control=='rms_not_layer':normalized=x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True,dtype=np.float32)+self.eps)
        else:
            centered=x-np.mean(x,axis=-1,keepdims=True,dtype=np.float32)
            normalized=centered/np.sqrt(np.mean(centered*centered,axis=-1,keepdims=True,dtype=np.float32)+self.eps)
        value=normalized*self.w(stem+'.weight')
        return value if control=='drop_norm_bias' else value+self.w(stem+'.bias')
    def run(self,chunks,positions,control=None):
        assert len(chunks)==len(positions) and sum(map(len,chunks))<=6
        state=[{kind:np.zeros((1,self.kv,0,self.d),np.float32) for kind in ('key','value')} for _ in range(self.layers)];outputs=[]
        for ids,pos in zip(chunks,positions,strict=True):
            assert len(ids)==len(pos)>0 and all(type(i) is int and 0<=i<self.v for i in ids) and all(type(p) is int and p>=0 for p in pos)
            x=self.w('token_embd.weight')[np.asarray([ids],np.int64)];phase=np.asarray([pos],np.float32)/self.scale
            for layer in range(self.layers):
                stem=f'blk.{layer}';n=self.norm(x,stem+'.attn_norm',control)
                if self.fused:q,k,v=np.split(self.linear(n,stem+'.attn_qkv'),[self.q*self.d,(self.q+self.kv)*self.d],axis=-1)
                else:q,k,v=[self.linear(n,stem+'.attn_'+kind) for kind in 'qkv']
                q=q.reshape(1,len(ids),self.q,self.d);k=k.reshape(1,len(ids),self.kv,self.d);v=v.reshape(1,len(ids),self.kv,self.d)
                freq=self.base**(-F(2)*np.arange(self.d//2,dtype=np.float32)/F(self.d));angle=phase[...,None]*freq;cos=np.cos(angle)[...,None,:];sin=np.sin(angle)[...,None,:]
                def rotate(value):
                    if control=='wrong_adjacent':
                        even,odd=value[...,0::2],value[...,1::2];result=np.empty_like(value);result[...,0::2]=even*cos-odd*sin;result[...,1::2]=odd*cos+even*sin;return result
                    left,right=np.split(value,2,axis=-1);return np.concatenate((left*cos-right*sin,right*cos+left*sin),axis=-1)
                q,k=rotate(q),rotate(k);past=state[layer]['key'].shape[2]
                state[layer]['key']=np.concatenate((state[layer]['key'],k.transpose(0,2,1,3)),axis=2);state[layer]['value']=np.concatenate((state[layer]['value'],v.transpose(0,2,1,3)),axis=2)
                keys,values=[np.repeat(state[layer][kind],self.q//self.kv,axis=1) for kind in ('key','value')]
                scores=q.transpose(0,2,1,3)@keys.transpose(0,1,3,2)/F(np.sqrt(self.d));visible=np.arange(keys.shape[2])[None,:]<=np.arange(past,past+len(ids))[:,None]
                scores=np.where(visible[None,None],scores,-np.inf);prob=np.exp(scores-np.max(scores,axis=-1,keepdims=True));prob/=np.sum(prob,axis=-1,keepdims=True,dtype=np.float32)
                x=x+self.linear((prob@values).transpose(0,2,1,3).reshape(1,len(ids),self.q*self.d),stem+'.attn_output')
                up=self.linear(self.norm(x,stem+'.ffn_norm',control),stem+'.ffn_up');relu=np.maximum(up,F(0))
                activated=relu if control=='relu_not_squared' else (up/(F(1)+np.exp(-up)) if control=='silu_not_relu_squared' else relu*relu)
                x=x+self.linear(activated,stem+'.ffn_down')
            hidden=self.norm(x,'output_norm',control);head=self.w('token_embd.weight' if self.tied else 'output.weight');result={'last_hidden_state':hidden,'logits':hidden@head.T}
            for layer in range(self.layers):
                for kind in ('key','value'):result[f'present.{layer}.{kind}']=state[layer][kind].copy()
            assert all(np.isfinite(a).all() for a in result.values());outputs.append(result)
        return outputs

def main():
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);ap.add_argument('--gguf',type=Path,required=True);ap.add_argument('--native',type=Path,required=True);ap.add_argument('--cohort',required=True);args=ap.parse_args()
    own=Path(__file__).resolve();helper_paths=[own,own.with_name('matrix.json'),own.with_name('sources.json')];helper_raw={p:tiny(p) for p in helper_paths};matrix=json.loads(helper_raw[own.with_name('matrix.json')]);pins=json.loads(helper_raw[own.with_name('sources.json')]);assert args.cohort in matrix['cohorts']
    primary_raw={Path(row['path']):tiny(Path(row['path'])) for row in pins.values()}
    assert all(digest(primary_raw[Path(row['path'])])==row['sha256'] for row in pins.values())
    raw,native_raw=tiny(args.gguf),tiny(args.native);obs=json.loads(native_raw);assert obs['source_sha256']==digest(raw) and obs['source_bytes']==len(raw)
    assert obs['ids']==[1,3,2,5,4,2] and obs['positions']==[0,2,4,6,8,10] and all(type(v) is int for v in obs['ids']+obs['positions']) and obs['HF_scope']==matrix['native_HF_scope']
    from mobius.integrations.gguf._reader import GGUFModel
    assert digest(tiny(Path(inspect.getfile(GGUFModel))))==pins['gguf_reader']['sha256']
    reader=GGUFModel(args.gguf)
    try:
        assert source_bytes(reader,args.gguf)==raw;source=Source(reader);case=matrix['cohorts'][args.cohort]
        assert (source.h,source.q,source.kv,source.d,source.i,source.layers,source.v)==tuple(case[k] for k in ['hidden','query_heads','kv_heads','head_width','intermediate','layers','vocab'])
        assert (source.fused,source.bias,source.tied,float(source.scale))==tuple(case[k] for k in ['fused_qkv','qkv_bias','tied_output','frequency_scale'])
        assert source.eps==F(1e-5) and source.base==F(10000) and source.integer('context_length')==19
        defaults=['attention.head_count_kv','attention.key_length','attention.value_length','rope.dimension_count','rope.freq_base']
        assert all(('jais2.'+name not in reader.metadata) if case['omit_optional_defaults'] else ('jais2.'+name in reader.metadata) for name in defaults)
        assert reader.metadata.get('jais2.rope.scaling.type')==('linear' if source.scale==F(2) else None)
        suffixes={'block_count','embedding_length','context_length','vocab_size','feed_forward_length','attention.head_count','attention.layer_norm_epsilon'}
        if not case['omit_optional_defaults']:suffixes.update(defaults)
        if source.scale==F(2):suffixes.update(['rope.scaling.type','rope.scaling.factor'])
        assert {key[6:] for key in reader.metadata if key.startswith('jais2.')}==suffixes, 'cohort metadata must match actual authored/default source facts'
        suites=[([6],False),([5,1],False),([2,1,2,1],False),([1,1,1,1,1,1],False),([2,1,2,1],True)]
        assert [(suite['chunks'],suite['inputs_embeds']) for suite in obs['suites']]==suites
        records=[]
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            for suite in obs['suites']:
                assert type(suite['inputs_embeds']) is bool;end=0;chunks=[];positions=[]
                for count in suite['chunks']:
                    assert type(count) is int and count>0;chunks.append(obs['ids'][end:end+count]);positions.append(obs['positions'][end:end+count]);end+=count
                assert end==6;expected=source.run(chunks,positions);assert len(expected)==len(suite['steps'])
                for step,(actual,target) in enumerate(zip(suite['steps'],expected,strict=True)):
                    assert set(actual)==set(target) and len(target)==6
                    for name,item in actual.items():
                        context=(args.cohort,suite['chunks'],suite['inputs_embeds'],step,name)
                        assert type(item['dtype']) is int and item['dtype']==1 and all(type(dim) is int and dim>=0 for dim in item['shape']), ('Native dtype/shape declaration invalid',context,item['dtype'],item['shape'])
                        value=np.asarray(item['values'],np.float32).reshape(item['shape']);reference=target[name]
                        assert value.shape==reference.shape and value.dtype==reference.dtype==np.float32 and np.isfinite(value).all() and np.isfinite(reference).all(), ('Native/reference shape/dtype/finite mismatch',context,value.shape,reference.shape,str(value.dtype),str(reference.dtype),bool(np.isfinite(value).all()),bool(np.isfinite(reference).all()))
                        delta=np.abs(value-reference);assert np.all(delta<=F(.00015)*(F(1)+np.abs(reference))),(args.cohort,suite['chunks'],suite['inputs_embeds'],step,name)
                        records.append({'chunks':suite['chunks'],'inputs_embeds':suite['inputs_embeds'],'step':step,'name':name,'values':int(value.size),'max_abs':float(np.max(delta)) if delta.size else 0.})
            chunks,positions=[[1,3],[2],[5,4],[2]],[[0,2],[4],[6,8],[10]];correct=source.run(chunks,positions);whole=source.run([obs['ids']],[obs['positions']])[0]
            for name in whole:
                value=np.concatenate([step[name] for step in correct],axis=1) if name in ('last_hidden_state','logits') else correct[-1][name]
                assert np.all(np.abs(value-whole[name])<=F(.00015)*(F(1)+np.abs(whole[name]))),('independent partition',name)
            controls={}
            for name in matrix['required_controls']:
                wrong=source.run(chunks,positions,control=name);assert all(np.isfinite(a).all() for output in wrong for a in output.values())
                delta=np.abs(wrong[-1]['logits']-correct[-1]['logits']);assert np.any(delta>F(.00015)*(F(1)+np.abs(correct[-1]['logits']))),'weak finite control; never relax tolerance: '+name
                controls[name]={'status':'finite-distinguished-at-fixed-Native-tolerance','max_abs':float(np.max(delta))}
        assert len(records)==102 and source_bytes(reader,args.gguf)==raw and tiny(args.gguf)==raw and tiny(args.native)==native_raw
        assert all(tiny(p)==b for p,b in helper_raw.items()) and all(tiny(p)==b for p,b in primary_raw.items())
        args.output.mkdir(parents=True,exist_ok=False)
        report={'status':'passed supplied Native observations versus independent original-source NumPy','cohort':args.cohort,'source_sha256':digest(raw),'source_bytes':len(raw),'native_sha256':digest(native_raw),'reader_source_identity':list(reader.source_identity),'native_array_count':len(records),'native':records,'wrong_controls':controls,'actual_hf_array_count':0,'direct_native_hf_array_count':0,'actual_hf':{'status':'not_applicable','array_count':0,'reason':matrix['HF_scope']},'geometry':{'hidden':source.h,'query_heads':source.q,'kv_heads':source.kv,'head_width':source.d,'intermediate':source.i,'layers':source.layers,'vocab':source.v,'frequency_scale':float(source.scale),'canonical_fused_qkv':source.fused,'qkv_bias':source.bias,'tied_output':source.tied},'helpers':{p.name:digest(b) for p,b in helper_raw.items()},'pins_sha256':digest(helper_raw[own.with_name('sources.json')]),'scope':'Authored original F32 JAIS-2 only; complete final hidden/logits/all-layer K/V, cached and InputsEmbeds. No coefficient permutation; actual HF custom-source compatibility unverified/N/A0. Producing gate supplies actual Native execution/binary/source provenance. No actual CPP, checkpoint/tokenizer, quantized-family, GPU or performance claim.'}
        (args.output/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    finally:reader.close()

if __name__=='__main__':main()
