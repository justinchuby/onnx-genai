"""Independent original DECI GGUF NumPy arithmetic; no Native expected values.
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
        self.reader=reader;assert reader.architecture=='deci'
        self.h=self.integer('embedding_length');self.layers=self.integer('block_count');self.v=self.integer('vocab_size')
        self.q=self.schedule('attention.head_count');self.kv=self.schedule('attention.head_count_kv',self.q);self.ff=self.schedule('feed_forward_length')
        assert self.q[0]>0,'primary global rotary/key geometry requires actual positive first query head count'
        self.d=self.integer('attention.key_length',self.h//self.q[0]);assert self.d%2==0 and self.integer('attention.value_length',self.h//self.q[0])==self.integer('rope.dimension_count',self.d)==self.d
        self.eps=self.number('attention.layer_norm_rms_epsilon');self.base=self.number('rope.freq_base',10000);assert self.eps>0 and self.base>0
        kind=reader.metadata.get('deci.rope.scaling.type');assert kind in (None,'none','linear');assert not ('deci.rope.scaling.factor' in reader.metadata and 'deci.rope.scale_linear' in reader.metadata)
        self.factor=self.number('rope.scaling.factor',reader.metadata.get('deci.rope.scale_linear',1));assert self.factor>0 and (kind!='none' or self.factor==F(1))
        raw=self.number('attention.scale',0);self.attention=F(1)/F(np.sqrt(self.d)) if raw==F(0) else raw
        assert reader.metadata.get('deci.attention.causal',True) is True
        self.cache_ordinals=[i for i in range(self.layers) if self.q[i]>0 and self.kv[i]>0];assert self.cache_ordinals
        self.fused=self.has(f'blk.{self.cache_ordinals[0]}.attn_qkv.weight');self.bias=self.has(f'blk.{self.cache_ordinals[0]}.attn_qkv.bias') or self.has(f'blk.{self.cache_ordinals[0]}.attn_q.bias');self.tied=not self.has('output.weight')
        expected={'token_embd.weight','output_norm.weight'}
        assert self.w('token_embd.weight').shape==(self.v,self.h) and self.w('output_norm.weight').shape==(self.h,)
        if not self.tied:expected.add('output.weight');assert self.w('output.weight').shape==(self.v,self.h)
        for i in range(self.layers):
            q,kv,ff=self.q[i],self.kv[i],self.ff[i];stem=f'blk.{i}';assert (q==0 and kv==0) or (q>0 and (kv==0 or q%kv==0)),('invalid stage heads',i,q,kv,ff)
            roles=[]
            if q>0:
                roles += [('attn_norm.weight',(self.h,)),('attn_output.weight',(self.h,q*self.d if kv>0 else self.h))]
                if kv>0:
                    projections=[('qkv',(q+2*kv)*self.d)] if self.fused else [('q',q*self.d),('k',kv*self.d),('v',kv*self.d)]
                    for role,n in projections:
                        roles.append((f'attn_{role}.weight',(n,self.h)))
                        if self.bias:roles.append((f'attn_{role}.bias',(n,)))
                    if self.bias:roles.append(('attn_output.bias',(self.h,)))
            if ff>0:
                roles.append(('ffn_norm.weight',(self.h,)))
                for role,shape in [('gate',(ff,self.h)),('up',(ff,self.h)),('down',(self.h,ff))]:
                    roles.append((f'ffn_{role}.weight',shape))
                    if self.bias:roles.append((f'ffn_{role}.bias',(shape[0],)))
            for role,shape in roles:
                name=f'{stem}.{role}';expected.add(name);assert self.w(name).shape==shape,('original tensor shape',name,self.w(name).shape,shape)
        actual=set(reader.tensor_names);assert actual==expected,('closed source inventory',{'extra':sorted(actual-expected),'missing':sorted(expected-actual)})
        assert all(int(reader.get_tensor_type(n))==0 for n in actual),'authored F32 source only'
    def has(self,name):return name in self.reader.tensor_names
    def w(self,name):
        value=self.reader.get_tensor(name).astype(np.float32);assert np.isfinite(value).all(),('nonfinite original source',name);return value
    def integer(self,name,default=None):
        x=self.reader.metadata.get('deci.'+name,default);assert isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_)) and x>0,('positive scalar',name,x);return int(x)
    def schedule(self,name,default=None):
        value=self.reader.metadata.get('deci.'+name,default);values=value if isinstance(value,list) else [value]*self.layers
        assert len(values)==self.layers and all(isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_)) and x>=0 for x in values),('stage array',name,value,self.layers)
        return [int(x) for x in values]
    def number(self,name,default=None):
        x=self.reader.metadata.get('deci.'+name,default);assert isinstance(x,(int,float,np.integer,np.floating)) and not isinstance(x,(bool,np.bool_)),('numeric scalar',name,x);v=F(x);assert np.isfinite(v),(name,x,v);return v
    def norm(self,x,stem):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True,dtype=np.float32)+self.eps)*self.w(stem+'.weight')
    def linear(self,x,stem):
        y=x@self.w(stem+'.weight').T;return y+self.w(stem+'.bias') if self.has(stem+'.bias') else y
    def run(self,chunks,positions,control=None):
        assert len(chunks)==len(positions) and sum(map(len,chunks))<=6
        state={i:{kind:np.zeros((1,self.kv[i],0,self.d),np.float32) for kind in ('key','value')} for i in self.cache_ordinals};outputs=[]
        for ids,pos in zip(chunks,positions,strict=True):
            assert len(ids)==len(pos)>0 and all(type(i) is int and 0<=i<self.v for i in ids) and all(type(p) is int and p>=0 for p in pos)
            x=self.w('token_embd.weight')[np.asarray([ids],np.int64)]
            for layer in range(self.layers):
                stem=f'blk.{layer}';qheads,kvheads,ff=self.q[layer],self.kv[layer],self.ff[layer];original=x;branch=None
                if qheads>0:
                    n=self.norm(original,stem+'.attn_norm')
                    if kvheads==0:
                        # This exact original branch never applies the optional output bias.
                        branch=n@self.w(stem+'.attn_output.weight').T
                    else:
                        if self.fused:q,k,v=np.split(self.linear(n,stem+'.attn_qkv'),[qheads*self.d,(qheads+kvheads)*self.d],axis=-1)
                        else:q,k,v=[self.linear(n,stem+'.attn_'+kind) for kind in 'qkv']
                        q=q.reshape(1,len(ids),qheads,self.d);k=k.reshape(1,len(ids),kvheads,self.d);v=v.reshape(1,len(ids),kvheads,self.d)
                        freq=self.base**(-F(2)*np.arange(self.d//2,dtype=np.float32)/F(self.d));angle=np.asarray([pos],np.float32)[...,None]/self.factor*freq;cos=np.cos(angle)[...,None,:];sin=np.sin(angle)[...,None,:]
                        def rotate(value):
                            if control=='wrong_split_half':
                                left,right=np.split(value,2,axis=-1);return np.concatenate((left*cos-right*sin,right*cos+left*sin),axis=-1)
                            a,b=value[...,0::2],value[...,1::2];y=np.empty_like(value);y[...,0::2]=a*cos-b*sin;y[...,1::2]=a*sin+b*cos;return y
                        q,k=rotate(q),rotate(k);past=state[layer]['key'].shape[2]
                        state[layer]['key']=np.concatenate((state[layer]['key'],k.transpose(0,2,1,3)),axis=2);state[layer]['value']=np.concatenate((state[layer]['value'],v.transpose(0,2,1,3)),axis=2)
                        keys,values=[np.repeat(state[layer][kind],qheads//kvheads,axis=1) for kind in ('key','value')]
                        scores=q.transpose(0,2,1,3)@keys.transpose(0,1,3,2)*self.attention;visible=np.arange(keys.shape[2])[None,:]<=np.arange(past,past+len(ids))[:,None]
                        scores=np.where(visible[None,None],scores,-np.inf);prob=np.exp(scores-np.max(scores,axis=-1,keepdims=True));prob/=np.sum(prob,axis=-1,keepdims=True,dtype=np.float32)
                        branch=self.linear((prob@values).transpose(0,2,1,3).reshape(1,len(ids),qheads*self.d),stem+'.attn_output')
                        if ff==0 and control=='wrong_cache_only_values':
                            for kind in ('key','value'):state[layer][kind]=np.zeros_like(state[layer][kind])
                if ff==0:
                    x=original+branch if qheads>0 and kvheads>0 and control=='wrong_ff0_attention_residual' else original
                    continue
                residual=original if branch is None else original+branch;n=self.norm(residual,stem+'.ffn_norm');gate=self.linear(n,stem+'.ffn_gate');up=self.linear(n,stem+'.ffn_up');down=self.linear(gate/(F(1)+np.exp(-gate))*up,stem+'.ffn_down')
                x=down if qheads==0 and control=='wrong_missing_ffn_residual' else residual+down
            hidden=self.norm(x,'output_norm');head=self.w('token_embd.weight' if self.tied else 'output.weight');result={'last_hidden_state':hidden,'logits':hidden@head.T}
            for layer in self.cache_ordinals:
                for kind in ('key','value'):result[f'present.{layer}.{kind}']=state[layer][kind].copy()
            assert all(np.isfinite(v).all() for v in result.values());outputs.append(result)
        return outputs

def main():
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);ap.add_argument('--gguf',type=Path,required=True);ap.add_argument('--native',type=Path,required=True);ap.add_argument('--cohort',required=True);args=ap.parse_args()
    own=Path(__file__).resolve();paths=[own,own.with_name('matrix.json'),own.with_name('sources.json')];helpers={p:tiny(p) for p in paths};matrix=json.loads(helpers[own.with_name('matrix.json')]);pins=json.loads(helpers[own.with_name('sources.json')]);assert args.cohort in matrix['cohorts']
    primaries={Path(row['path']):tiny(Path(row['path'])) for row in pins.values()};assert all(digest(primaries[Path(row['path'])])==row['sha256'] for row in pins.values())
    raw,native_raw=tiny(args.gguf),tiny(args.native);obs=json.loads(native_raw);assert obs['source_sha256']==digest(raw) and obs['source_bytes']==len(raw)
    assert obs['ids']==matrix['ids'] and obs['positions']==matrix['positions'] and all(type(v) is int for v in obs['ids']+obs['positions']) and obs['HF_scope']==matrix['native_HF_scope']
    from mobius.integrations.gguf._reader import GGUFModel
    assert digest(tiny(Path(inspect.getfile(GGUFModel))))==pins['gguf_reader']['sha256'];reader=GGUFModel(args.gguf)
    try:
        assert source_bytes(reader,args.gguf)==raw;source=Source(reader);case=matrix['cohorts'][args.cohort]
        assert source.h==24 and source.d==6 and source.v==7 and source.integer('context_length')==19 and source.eps==F(1e-5) and source.base==F(10000)
        assert source.q==case['query_heads'] and source.kv==case['kv_heads'] and source.ff==case['feed_forward'] and source.layers==len(case['query_heads'])
        assert (source.fused,source.bias,source.tied,float(source.factor))==(case['fused_qkv'],case['qkv_bias'],case['tied'],float(case['frequency_scale']))
        assert source.cache_ordinals==case['cache_ordinals'] and case['arrays_per_step']==2+2*len(source.cache_ordinals) and case['planned_arrays']==17*case['arrays_per_step']
        suffixes={'block_count','embedding_length','context_length','vocab_size','feed_forward_length','attention.head_count','attention.head_count_kv','attention.key_length','attention.value_length','attention.layer_norm_rms_epsilon','rope.dimension_count','rope.freq_base'}
        if source.factor==F(2):suffixes.update(['rope.scaling.type','rope.scaling.factor'])
        assert {n[5:] for n in reader.metadata if n.startswith('deci.')}==suffixes,('authored source metadata differs',args.cohort)
        def require_cache_ids(ids):
            assert type(ids) is list and all(type(i) is int for i in ids) and ids==source.cache_ordinals,('original sparse cache ordinals',args.cohort,ids,source.cache_ordinals)
        require_cache_ids(obs['cache_ordinals'])
        compacted=list(range(len(source.cache_ordinals)))
        if compacted!=source.cache_ordinals:
            try:require_cache_ids(compacted)
            except AssertionError:structural={'status':'compacted-source-ordinals-rejected-by-observation-contract','expected':source.cache_ordinals,'counterfactual':compacted,'scope':'schema negative, not numerical/runtime proof'}
            else:raise AssertionError('compacted semantic IDs unexpectedly admitted')
        else:structural={'status':'not_applicable','reason':'actual original cache ordinals already contiguous; no invented numerical sensitivity'}
        assert obs['suites'] and [(x['chunks'],x['inputs_embeds']) for x in obs['suites']]==[(x['chunks'],x['inputs_embeds']) for x in matrix['suites']]
        records=[];output_names={'last_hidden_state','logits'}|{f'present.{i}.{kind}' for i in source.cache_ordinals for kind in ('key','value')}
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            for suite in obs['suites']:
                assert type(suite['inputs_embeds']) is bool;end=0;chunks=[];positions=[]
                for count in suite['chunks']:
                    assert type(count) is int and count>0;chunks.append(obs['ids'][end:end+count]);positions.append(obs['positions'][end:end+count]);end+=count
                assert end==6;expected=source.run(chunks,positions);assert len(expected)==len(suite['steps'])
                for step,(actual,target) in enumerate(zip(suite['steps'],expected,strict=True)):
                    assert set(actual)==set(target)==output_names,('complete sparse output inventory',args.cohort,suite['chunks'],step,set(actual),output_names)
                    for name,item in actual.items():
                        context=(args.cohort,suite['chunks'],suite['inputs_embeds'],step,name)
                        assert type(item['dtype']) is int and item['dtype']==1 and all(type(d) is int and d>=0 for d in item['shape']),('Nativedtype/shape',context,item['dtype'],item['shape'])
                        value=np.asarray(item['values'],np.float32).reshape(item['shape']);reference=target[name]
                        assert value.shape==reference.shape and value.dtype==reference.dtype==np.float32 and np.isfinite(value).all() and np.isfinite(reference).all(),('shape/dtype/finite',context,value.shape,reference.shape,str(value.dtype),str(reference.dtype))
                        delta=np.abs(value-reference);assert np.all(delta<=F(.00015)*(F(1)+np.abs(reference))),('Native/independentNP',context,float(np.max(delta)))
                        records.append({'chunks':suite['chunks'],'inputs_embeds':suite['inputs_embeds'],'step':step,'name':name,'values':int(value.size),'max_abs':float(np.max(delta)) if delta.size else 0.})
            chunks,positions=[[1,3],[2],[5,4],[2]],[[0,2],[4],[6,8],[10]];correct=source.run(chunks,positions);whole=source.run([obs['ids']],[obs['positions']])[0]
            for name in output_names:
                value=np.concatenate([step[name] for step in correct],axis=1) if name in ('last_hidden_state','logits') else correct[-1][name]
                assert np.all(np.abs(value-whole[name])<=F(.00015)*(F(1)+np.abs(whole[name]))),('independent partition',args.cohort,name)
            controls={}
            for control in matrix['controls'][args.cohort]:
                wrong=source.run(chunks,positions,control=control);assert all(np.isfinite(v).all() for out in wrong for v in out.values()),('nonfinite control',args.cohort,control)
                selected=[f'present.{i}.{kind}' for i in source.cache_ordinals if source.ff[i]==0 for kind in ('key','value')] if control=='wrong_cache_only_values' else ['logits']
                assert selected,('control has no declared observations',args.cohort,control)
                deltas={name:np.abs(wrong[-1][name]-correct[-1][name]) for name in selected}
                assert any(np.any(delta>F(.00015)*(F(1)+np.abs(correct[-1][name]))) for name,delta in deltas.items()),('weak finite control; never relax tolerance',args.cohort,control)
                controls[control]={'status':'finite-distinguished-at-fixed-Native-tolerance','observations':selected,'max_abs':max(float(np.max(d)) for d in deltas.values())}
        assert len(records)==case['planned_arrays'] and source_bytes(reader,args.gguf)==raw and tiny(args.gguf)==raw and tiny(args.native)==native_raw
        assert all(tiny(p)==b for p,b in helpers.items()) and all(tiny(p)==b for p,b in primaries.items())
        args.output.mkdir(parents=True,exist_ok=False)
        report={'status':'passed supplied Native observations versus independent original-source NumPy','cohort':args.cohort,'source_sha256':digest(raw),'source_bytes':len(raw),'native_sha256':digest(native_raw),'reader_source_identity':list(reader.source_identity),'cache_ordinals':source.cache_ordinals,'native_array_count':len(records),'native':records,'wrong_controls':controls,'structural_controls':{'compacted_cache_ordinals':structural},'actual_hf_array_count':0,'direct_native_hf_array_count':0,'actual_hf':{'status':'not_applicable','array_count':0,'reason':matrix['HF_scope']},'geometry':{'hidden':source.h,'head_width':source.d,'query_heads':source.q,'kv_heads':source.kv,'feed_forward':source.ff,'layers':source.layers,'vocab':source.v,'fused_qkv':source.fused,'bias':source.bias,'tied':source.tied,'frequency_scale':float(source.factor)},'helpers':{p.name:digest(b) for p,b in helpers.items()},'pins_sha256':digest(helpers[own.with_name('sources.json')]),'scope':'Authored original F32 DECI only; complete finalhidden/logits and all actual sparse K/V, cached and InputsEmbeds. Mathematical expected values read original GGUF, never Rustscalar/Native observations. Producinggate supplies actual execution/owners/typedcanonicalmetadata. HF/custom sparse compatibility N/A0; no pretrained checkpoint/tokenizer, quantized-family, GPU/performance or arbitrary factors claim.'}
        (args.output/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    finally:reader.close()

if __name__=='__main__':main()
