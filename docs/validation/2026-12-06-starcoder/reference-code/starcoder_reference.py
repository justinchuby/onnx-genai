"""Independent original StarCoder GGUF NumPy arithmetic; no Native expected values.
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
        self.reader=reader;assert reader.architecture=='starcoder',('architecture',reader.architecture)
        self.h=self.integer('embedding_length');self.q=self.integer('attention.head_count');self.kv=self.integer('attention.head_count_kv',self.q)
        self.d=self.integer('attention.key_length',self.h//self.q);self.i=self.integer('feed_forward_length');self.layers=self.integer('block_count');self.context=self.integer('context_length')
        assert self.h%self.q==0 and self.q%self.kv==0 and self.d==self.h//self.q==self.integer('attention.value_length',self.h//self.q),('head geometry',self.h,self.q,self.kv,self.d)
        self.eps=self.number('attention.layer_norm_epsilon');assert self.eps>0 and reader.metadata.get('starcoder.attention.causal',True) is True,('causal/epsilon',self.eps,reader.metadata.get('starcoder.attention.causal'))
        self.tied=not self.has('output.weight')
        assert all(int(reader.get_tensor_type(name))==0 for name in reader.tensor_names),'authored original F32 source only'
        embedding=self.w('token_embd.weight');assert embedding.ndim==2 and embedding.shape[1]==self.h,('embedding shape',embedding.shape,self.h);self.v=embedding.shape[0]
        assert self.integer('vocab_size',self.v)==self.v
        expected={'token_embd.weight','position_embd.weight','output_norm.weight','output_norm.bias'}
        assert self.w('position_embd.weight').shape==(self.context,self.h),('position table geometry',self.w('position_embd.weight').shape,self.context,self.h)
        if not self.tied:expected.add('output.weight');assert self.w('output.weight').shape==embedding.shape,('complete output vocabulary',self.w('output.weight').shape,embedding.shape)
        assert self.w('output_norm.weight').shape==self.w('output_norm.bias').shape==(self.h,)
        for layer in range(self.layers):
            stem=f'blk.{layer}'
            for norm in ('attn_norm','ffn_norm'):
                for suffix in ('weight','bias'):
                    name=f'{stem}.{norm}.{suffix}';expected.add(name);assert self.w(name).shape==(self.h,),(name,self.w(name).shape,self.h)
            for role,shape in [('attn_qkv',(self.h+2*self.kv*self.d,self.h)),('attn_output',(self.h,self.h)),('ffn_up',(self.i,self.h)),('ffn_down',(self.h,self.i))]:
                for suffix,extent in [('weight',shape),('bias',(shape[0],))]:
                    name=f'{stem}.{role}.{suffix}';expected.add(name);assert self.w(name).shape==extent,(name,self.w(name).shape,extent)
        actual=set(reader.tensor_names);assert actual==expected,('exact original learned-position fused affine inventory',{'extra':sorted(actual-expected),'missing':sorted(expected-actual)})
    def has(self,name):return name in self.reader.tensor_names
    def w(self,name):
        value=self.reader.get_tensor(name).astype(np.float32);assert np.isfinite(value).all(),('nonfinite original tensor',name);return value
    def integer(self,name,default=None):
        value=self.reader.metadata.get('starcoder.'+name,default);assert isinstance(value,(int,np.integer)) and not isinstance(value,(bool,np.bool_)) and value>0,('positive metadata',name,value);return int(value)
    def number(self,name,default=None):
        value=self.reader.metadata.get('starcoder.'+name,default);assert isinstance(value,(int,float,np.integer,np.floating)) and not isinstance(value,(bool,np.bool_)),('numeric metadata',name,value);result=F(value);assert np.isfinite(result),(name,value,result);return result
    def linear(self,x,stem,control):
        value=x@self.w(stem+'.weight').T
        return value if control=='drop_bias' else value+self.w(stem+'.bias')
    def norm(self,x,stem,control):
        if control=='rms_not_layer':normalized=x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True,dtype=np.float32)+self.eps)
        else:
            centered=x-np.mean(x,axis=-1,keepdims=True,dtype=np.float32);normalized=centered/np.sqrt(np.mean(centered*centered,axis=-1,keepdims=True,dtype=np.float32)+self.eps)
        value=normalized*self.w(stem+'.weight');return value if control=='drop_bias' else value+self.w(stem+'.bias')
    def run(self,chunks,positions,control=None):
        assert len(chunks)==len(positions) and sum(map(len,chunks))<=6
        state=[{kind:np.zeros((1,self.kv,0,self.d),np.float32) for kind in ('key','value')} for _ in range(self.layers)];outputs=[]
        for ids,pos in zip(chunks,positions,strict=True):
            assert len(ids)==len(pos)>0 and all(type(i) is int and 0<=i<self.v for i in ids) and all(type(i) is int and 0<=i<self.context for i in pos),('source token/position inputs',ids,pos,self.v,self.context)
            past=state[0]['key'].shape[2];lookup=list(range(past,past+len(ids))) if control=='wrong_position_clock' else pos
            x=self.w('token_embd.weight')[np.asarray([ids],np.int64)]
            if control!='missing_position':x=x+self.w('position_embd.weight')[np.asarray([lookup],np.int64)]
            for layer in range(self.layers):
                stem=f'blk.{layer}';n=self.norm(x,stem+'.attn_norm',control)
                q,k,v=np.split(self.linear(n,stem+'.attn_qkv',control),[self.h,self.h+self.kv*self.d],axis=-1)
                q=q.reshape(1,len(ids),self.q,self.d);k=k.reshape(1,len(ids),self.kv,self.d);v=v.reshape(1,len(ids),self.kv,self.d)
                past=state[layer]['key'].shape[2]
                state[layer]['key']=np.concatenate((state[layer]['key'],k.transpose(0,2,1,3)),axis=2);state[layer]['value']=np.concatenate((state[layer]['value'],v.transpose(0,2,1,3)),axis=2)
                keys,values=[np.repeat(state[layer][kind],self.q//self.kv,axis=1) for kind in ('key','value')]
                scores=q.transpose(0,2,1,3)@keys.transpose(0,1,3,2)/F(np.sqrt(self.d));visible=np.arange(keys.shape[2])[None,:]<=np.arange(past,past+len(ids))[:,None]
                scores=np.where(visible[None,None],scores,-np.inf);prob=np.exp(scores-np.max(scores,axis=-1,keepdims=True));prob/=np.sum(prob,axis=-1,keepdims=True,dtype=np.float32)
                x=x+self.linear((prob@values).transpose(0,2,1,3).reshape(1,len(ids),self.h),stem+'.attn_output',control)
                up=self.linear(self.norm(x,stem+'.ffn_norm',control),stem+'.ffn_up',control)
                activated=up/(F(1)+np.exp(-up)) if control=='silu_not_gelu' else F(.5)*up*(F(1)+np.tanh(F(np.sqrt(F(2)/F(np.pi)))*(up+F(.044715)*up*up*up)))
                x=x+self.linear(activated,stem+'.ffn_down',control)
            hidden=self.norm(x,'output_norm',control);head=self.w('token_embd.weight' if self.tied else 'output.weight');result={'last_hidden_state':hidden,'logits':hidden@head.T}
            for layer in range(self.layers):
                for kind in ('key','value'):result[f'present.{layer}.{kind}']=state[layer][kind].copy()
            assert all(np.isfinite(a).all() for a in result.values()),('nonfinite arithmetic',control,ids,pos);outputs.append(result)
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
        assert source.tied==case['tied_output'] and source.eps==F(1e-5) and source.context==19
        suffixes={'block_count','embedding_length','context_length','feed_forward_length','attention.head_count','attention.head_count_kv','attention.layer_norm_epsilon'}
        if case['explicit_metadata']:suffixes.update(['attention.key_length','attention.value_length','vocab_size','attention.causal'])
        assert {key[10:] for key in reader.metadata if key.startswith('starcoder.')}==suffixes,('authored metadata inventory',args.cohort)
        assert all(('starcoder.'+name in reader.metadata)==case['explicit_metadata'] for name in ['attention.key_length','attention.value_length','vocab_size','attention.causal'])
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
        report={'status':'passed supplied Native observations versus independent original-source NumPy','cohort':args.cohort,'source_sha256':digest(raw),'source_bytes':len(raw),'native_sha256':digest(native_raw),'reader_source_identity':list(reader.source_identity),'native_array_count':len(records),'native':records,'wrong_controls':controls,'actual_hf_array_count':0,'direct_native_hf_array_count':0,'actual_hf':{'status':'not_applicable','array_count':0,'reason':matrix['HF_scope']},'geometry':{'hidden':source.h,'query_heads':source.q,'kv_heads':source.kv,'head_width':source.d,'intermediate':source.i,'layers':source.layers,'vocab':source.v,'learned_position_rows':source.context,'canonical_fused_qkv':True,'qkv_bias':True,'tied_output':source.tied},'helpers':{p.name:digest(b) for p,b in helper_raw.items()},'pins_sha256':digest(helper_raw[own.with_name('sources.json')]),'scope':'Authored original F32 StarCoder only; complete final hidden/logits/all-layer K/V, cached and InputsEmbeds. No RoPE or coefficient permutation; learned table indices are explicit and cache causality is chronological; actual HF custom-source compatibility unverified/N/A0. Producing gate supplies actual Native execution/binary/source provenance. No actual CPP, checkpoint/tokenizer, quantized-family, GPU or performance claim.'}
        (args.output/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    finally:reader.close()

if __name__=='__main__':main()
