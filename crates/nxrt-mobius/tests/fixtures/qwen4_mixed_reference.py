"""Independent original-byte mixed-storage Qwen4 synthetic reference.

Shares frozen F32 equation helpers, not Rust model code or Native intermediates.
Reads/dequantizes actual Q4_K/Q8_0/IQ4_NL/BF16 source bytes through Python GGUF.
Two declared blocks only: GDN+PLE then QSA, dense-valid B1; no checkpoint claim.
"""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
sys.path.insert(0,str(Path(__file__).with_name('qwen4')))
import reference as base
F=base.F
sigmoid, silu, softplus, rms, softmax, wrap, conv = (base.sigmoid,base.silu,base.softplus,base.rms,base.softmax,base.wrap,base.conv)

class MixedModel(base.Model):
    def __init__(self,path):
        self.path=Path(path);self.reader=GGUFReader(str(path))
        self.md={k:v.contents() for k,v in self.reader.fields.items() if not k.startswith('GGUF.')}
        assert self.md['general.architecture']=='qwen4exp'
        self.w={t.name:dequantize(t.data,t.tensor_type).astype(np.float32) for t in self.reader.tensors}
        self.storage={t.name:int(t.tensor_type) for t in self.reader.tensors}
        assert set(self.storage.values())=={0,8,12,20,30},self.storage
        assert self.storage['per_layer_token_embd.weight']==20
        assert self.storage['blk.0.ffn_gate_exps.weight']==12
        self.h=int(self.fact('embedding_length'));self.streams=int(self.fact('hyper_connection.count'))
        self.eps=float(self.fact('attention.layer_norm_rms_epsilon'))
        assert (self.h,self.streams,int(self.fact('block_count')))==(256,4,2),'explicit authored mixed fixture geometry'
        self.source_sha=hashlib.sha256(self.path.read_bytes()).hexdigest()
    def weight(self,key):
        # Decode separate original expert banks, then concatenate only the
        # independent numeric reference values for the existing MLP equation.
        # No source tensor or physical payload is transformed/repacked.
        if key.endswith('.ffn_gate_up_exps'):
            stem=key.removesuffix('.ffn_gate_up_exps')
            return np.concatenate([self.w[stem+'.ffn_gate_exps.weight'],self.w[stem+'.ffn_up_exps.weight']],axis=1)
        return self.w[key+'.weight']
    def initial(self,B):
        hk=int(self.fact('ssm.group_count'));hv=int(self.fact('ssm.time_step_rank'))
        dk=int(self.fact('ssm.state_size'));dv=int(self.fact('ssm.inner_size'))//hv
        K=int(self.fact('attention.head_count_kv'));D=int(self.fact('attention.key_length'))
        I=int(self.fact('attention.indexer.key_length'));R=int(self.fact('rope.dimension_count'))
        G=int(self.fact('attention.compress_ratios')[1]);n=int(self.fact('ple.ngram_size'))
        ck=int(self.fact('ssm.conv_kernel'));pk=int(self.fact('ple.conv_kernel'))
        return {'gconv':np.zeros((B,2*hk*dk+hv*dv,ck-1),np.float32),
            'grecurrent':np.zeros((B,hv,dk,dv),np.float32),
            'ple_tokens':np.full((B,n-1),int(self.fact('ple.eos_token_id')),np.int64),
            'ple_conv':np.zeros((B,self.streams*self.h,(pk-1)*n),np.float32),
            'key':np.zeros((B,K,0,D),np.float32),'value':np.zeros((B,K,0,D),np.float32),
            'pooled':np.zeros((B,0,I),np.float32),'tail':np.zeros((B,G,I+2*R),np.float32)}
    def ple(self,ids,x,state,trace,wrong):
        n=int(self.fact('ple.ngram_size'));eos=int(self.fact('ple.eos_token_id'))
        old=state['ple_tokens'];history=np.concatenate([old,ids],axis=1)
        multipliers=list(map(int,self.fact('ple.layer_multipliers')));offsets=list(map(int,self.fact('ple.head_offsets')));moduli=list(map(int,self.fact('ple.head_vocab_sizes')))
        hashes=np.zeros((*ids.shape,n-1),np.int64)
        for b in range(ids.shape[0]):
            for j in range(ids.shape[1]):
                t=j+n-1;start=0
                # EOS resets subsequent positions, not its own position.
                for pos in range(t if wrong!='inclusive_eos' else t+1):
                    if history[b,pos]==eos:start=pos+1
                shifted=[int(history[b,t-k]) if t-k>=start else eos for k in range(n)]
                for order in range(2,n+1):
                    h=int(shifted[0])*multipliers[0]
                    if wrong!='no_wrap':h=wrap(h)
                    for k in range(1,order):
                        term=shifted[k]*multipliers[k]
                        h=h^(term if wrong=='no_wrap' else wrap(term))
                    if wrong!='no_wrap':h=wrap(h)
                    hashes[b,j,order-2]=h%moduli[order-2]+offsets[order-2]
        embedding=self.weight('per_layer_token_embd')[hashes].reshape(*ids.shape,-1)
        embedding*=self.w.get('per_layer_token_embd.scale',np.array([1],np.float32))
        stem='blk.0';key=rms(self.linear(embedding,stem+'.ple_key'),self.weight(stem+'.ple_norm_key'),self.eps,self.h).reshape(*ids.shape,self.streams,self.h)
        query=rms(x,self.weight(stem+'.ple_norm_query'),self.eps,self.h).reshape(*ids.shape,self.streams,self.h)
        gate=np.sum(key*query,axis=-1,keepdims=True,dtype=np.float32)/F(np.sqrt(self.h))
        gate=np.sign(gate)*np.sqrt(np.maximum(np.abs(gate),F(1e-6)))
        raw=(sigmoid(gate)*self.linear(embedding,stem+'.ple_value')[...,None,:]).reshape(x.shape)
        normalized=rms(raw,self.weight(stem+'.ple_norm_conv'),self.eps,self.h)
        delta,present=conv(normalized,self.weight(stem+'.ple_conv1d'),state['ple_conv'] if wrong!='dilation_one' else state['ple_conv'][:,:,-(self.weight('blk.0.ple_conv1d').shape[-1]-1):],n if wrong!='dilation_one' else 1)
        state['ple_tokens']=history[:,-(n-1):].copy();state['ple_conv']=present
        trace['ple.ids']=hashes;trace['ple.embedding']=embedding;trace['ple.raw_gated']=raw;trace['ple.output']=raw+delta
        return x+raw+delta
    def qsa(self,x,pos,state,trace,wrong):
        D=int(self.fact('attention.key_length'));I=int(self.fact('attention.indexer.key_length'));R=int(self.fact('rope.dimension_count'))
        # Preserve the already verified equal32 cohort's exact operation order.
        if D==I==R==32:return super().qsa(x,pos,state,trace,wrong)
        return self.qsa_unequal(x,pos,state,trace,wrong)
    def qsa_unequal(self,x,pos,state,trace,wrong):
        stem='blk.1';B,S,_=x.shape
        H=int(self.fact('attention.head_count'));K=int(self.fact('attention.head_count_kv'))
        D=int(self.fact('attention.key_length'));I=int(self.fact('attention.indexer.key_length'))
        R=int(self.fact('rope.dimension_count'));G=int(self.fact('attention.compress_ratios')[1])
        IH=int(self.fact('attention.indexer.head_count'));budget=int(self.fact('attention.indexer.top_k'))
        combined=self.linear(x,stem+'.attn_q').reshape(B,S,H,2*D);q,gate=np.split(combined,2,axis=-1)
        if wrong=='global_halves':q,gate=[a.reshape(B,S,H,D) for a in np.split(self.linear(x,stem+'.attn_q'),2,axis=-1)]
        q=rms(q,self.weight(stem+'.attn_q_norm'),self.eps)
        k=rms(self.linear(x,stem+'.attn_k').reshape(B,S,K,D),self.weight(stem+'.attn_k_norm'),self.eps)
        v=self.linear(x,stem+'.attn_v').reshape(B,S,K,D)
        q,c,s=self.rope(q,pos);k,_,_=self.rope(k,pos)
        if wrong=='full_attention_rope':
            def full_rotary(z):
                freq=float(self.fact('rope.freq_base'))**(-np.arange(D//2,dtype=np.float64)*2/D)
                angle=pos[...,None]*freq;fc=np.cos(angle).astype(np.float32);fs=np.sin(angle).astype(np.float32)
                left,right=np.split(z,2,axis=-1)
                return np.concatenate([left*fc[...,None,:]-right*fs[...,None,:],right*fc[...,None,:]+left*fs[...,None,:]],axis=-1)
            q=full_rotary(rms(combined[...,:D],self.weight(stem+'.attn_q_norm'),self.eps))
            k=full_rotary(rms(self.linear(x,stem+'.attn_k').reshape(B,S,K,D),self.weight(stem+'.attn_k_norm'),self.eps))
        old=state['key'].shape[2]
        state['key']=np.concatenate([state['key'],k.transpose(0,2,1,3)],axis=2)
        state['value']=np.concatenate([state['value'],v.transpose(0,2,1,3)],axis=2)
        iq=rms(self.linear(x,stem+'.indexer.q_proj').reshape(B,S,IH,I),self.weight(stem+'.indexer.q_norm'),self.eps)
        iq,_,_=self.rope(iq,pos)
        raw=self.linear(x,stem+'.indexer.k_proj');states=np.concatenate([raw,c,s],axis=-1)
        N=(S+G-1)//G;past=old//G;window=np.zeros((B,(N+1)*G,I+2*R),np.float32);window[:,:G]=state['tail']
        for t in range(S):window[:,old+t-past*G]+=states[:,t]
        pools=window.reshape(B,N+1,G,I+2*R);state['tail']=pools[:,(old+S)//G-past].copy();groups=pools[:,:N]
        mean=np.mean(groups[...,:I],axis=2,dtype=np.float32)
        normalized=rms(mean,self.weight(stem+'.indexer.k_norm'),self.eps)
        phase_index=-1 if wrong=='last_group_phase' else 0
        pc=groups[:,:,phase_index,I:I+R];ps=groups[:,:,phase_index,I+R:I+2*R]
        left=normalized[...,:R//2];right=normalized[...,R//2:R]
        rotating=np.concatenate([left*pc[...,:R//2]-right*ps[...,:R//2],right*pc[...,:R//2]+left*ps[...,:R//2]],axis=-1)
        poolkeys=np.concatenate([rotating,normalized[...,R:]],axis=-1)
        capacity=(old+S+G-1)//G;table=np.zeros((B,capacity,I),np.float32);table[:,:state['pooled'].shape[1]]=state['pooled']
        for j in range(N):
            if past+j<capacity:table[:,past+j]=poolkeys[:,j]
        state['pooled']=table
        dots=np.einsum('bshd,bpd->bshp',iq,table)
        scores=np.maximum(dots,0).sum(axis=2,dtype=np.float32)/F(np.sqrt(I))
        output=np.zeros((B,S,H,D),np.float32);ranks=np.full((B,S,budget+G-1),-1,np.int64);visibility=np.zeros((B,S,old+S),bool)
        for b in range(B):
            for t in range(S):
                count=old+t+1;complete=count//G
                ranked=sorted(range(complete),key=lambda j:(-float(scores[b,t,j]),j))[:budget//G]
                if wrong=='first_groups':ranked=list(range(min(complete,budget//G)))
                selected_ranks=[j*G+d for j in ranked for d in range(G)]
                selected_ranks += [-1]*(budget-len(selected_ranks))
                selected_ranks += [j if j<count else -1 for j in range(complete*G,complete*G+G-1)]
                ranks[b,t]=selected_ranks
                selected=sorted(set(j for j in selected_ranks if 0<=j<count));visibility[b,t,selected]=True
                for h in range(H):
                    kh=h//(H//K);keys=state['key'][b,kh,selected];values=state['value'][b,kh,selected]
                    scale=I**-0.5 if wrong=='attention_index_scale' else D**-0.5
                    if selected:output[b,t,h]=softmax((keys@q[b,t,h])*F(scale))@values
        trace['qsa.query_counts']=np.broadcast_to(np.arange(old+1,old+S+1,dtype=np.int64),(B,S)).copy()
        trace['qsa.physical_indices']=ranks.copy();trace['qsa.query']=q;trace['qsa.index_scores']=scores
        trace['qsa.selected_ranks']=ranks;trace['qsa.visibility']=visibility;trace['qsa.context']=output
        return self.linear((output*sigmoid(gate)).reshape(B,S,H*D),stem+'.attn_output')
    def run(self,tokens,chunks,wrong=None):
        steps=super().run(tokens,chunks,wrong)
        # This source has an actual independent output matrix; the old tiny
        # source ties its output to token_embd. Preserve both sources unchanged.
        for step in steps:step['outputs']['logits']=(step['outputs']['hidden']@self.weight('output').T).astype(np.float32)
        return steps

def compare_indexer_primitive(model,path,source_bytes,expected_out):
    actual=json.loads(path.read_text());assert actual['version']==1
    carriers=actual['source_gguf_bytes_sequence']
    assert all(type(v) is int and 0<=v<=255 for v in carriers)
    assert bytes(carriers)==source_bytes,'separate observable indexer binds the identical original source'
    I=int(model.fact('attention.indexer.key_length'));R=int(model.fact('rope.dimension_count'))
    D=int(model.fact('attention.key_length'));IH=int(model.fact('attention.indexer.head_count'))
    G=int(model.fact('attention.compress_ratios')[1])
    def array(name):
        v=actual['inputs'][name];assert v['dtype']=='F32'
        assert all(type(x) in (int,float) for x in v['values'])
        x=np.asarray(v['values'],np.float32).reshape(v['shape']);assert np.isfinite(x).all();return x
    x=array('hidden');cos=array('cos');sin=array('sin');B,S,H=x.shape
    assert (B,S,H)==(1,17,model.h) and cos.shape==sin.shape==(B,S,R)
    positions=np.broadcast_to(np.arange(S,dtype=np.int64),(B,S))
    freq=float(model.fact('rope.freq_base'))**(-np.arange(R//2,dtype=np.float64)*2/R)
    angle=positions[...,None]*freq
    expected_cos=np.concatenate([np.cos(angle).astype(np.float32)]*2,axis=-1)
    expected_sin=np.concatenate([np.sin(angle).astype(np.float32)]*2,axis=-1)
    assert np.all(base.close(cos,expected_cos)) and np.all(base.close(sin,expected_sin)), 'actual test phases must be declared partial rotary phases'
    def rotate(z,c,s):
        left=z[...,:R//2];right=z[...,R//2:R]
        return np.concatenate([left*c[...,:R//2]-right*s[...,:R//2],right*c[...,:R//2]+left*s[...,:R//2],z[...,R:]],axis=-1)
    stem='blk.1';q=rms(model.linear(x,stem+'.indexer.q_proj').reshape(B,S,IH,I),model.weight(stem+'.indexer.q_norm'),model.eps)
    q=rotate(q,cos[...,None,:],sin[...,None,:])
    raw=model.linear(x,stem+'.indexer.k_proj');states=np.concatenate([raw,cos,sin],axis=-1)
    padding=(-S)%G;groups=np.pad(states,((0,0),(0,padding),(0,0))).reshape(B,(S+G-1)//G,G,I+2*R)
    mean=np.mean(groups[...,:I],axis=2,dtype=np.float32)
    normalized=rms(mean,model.weight(stem+'.indexer.k_norm'),model.eps)
    pooled=rotate(normalized,groups[:,:,0,I:I+R],groups[:,:,0,I+R:I+2*R])
    tail=np.zeros((B,G,I+2*R),np.float32)
    if S%G:tail[:,:S%G]=states[:,-(S%G):]
    dots=np.einsum('bshd,bpd->bshp',q,pooled)
    scores=np.maximum(dots,0).sum(axis=2,dtype=np.float32)/F(np.sqrt(I))
    expected={'scores':scores,'pooled':pooled,'tail':tail}
    base.compare_outputs(actual['outputs'],expected,'separate observable indexer primitive')
    expected_out.write_text(json.dumps({k:base.encode(v) for k,v in expected.items()},indent=2,allow_nan=False)+'\n')
    wrong=scores*F(np.sqrt(I/D))
    assert np.any(~base.close(wrong,scores)),'indexer sqrt(I) denominator must be numerically distinguishable from sqrt(D) on actual observable scores'
    return {'native_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'compared_output_arrays':3,
        'wrong_attention_width_denominator_max_abs':float(np.max(np.abs(wrong-scores))),
        'scope':'separate Native indexer output scores/pooled/tail from explicit test inputs, not Task intermediate diagnostics'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gguf',type=Path,required=True)
    parser.add_argument('--native',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--profile',choices=['equal32','unequal'],default='equal32')
    parser.add_argument('--indexer-native',type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    report={'status':'running','driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'equation_helper_sha256':hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
        'decoder_source_sha256':hashlib.sha256(Path(sys.modules[dequantize.__module__].__file__).read_bytes()).hexdigest(),
        'native_sha256':hashlib.sha256(args.native.read_bytes()).hexdigest(),'native_compared':False}
    try:
        model=MixedModel(args.gguf);report['source_sha256']=model.source_sha
        if args.profile=='equal32':
            assert tuple(map(int,[model.fact('attention.key_length'),model.fact('attention.indexer.key_length'),model.fact('rope.dimension_count')]))==(32,32,32)
            tokens=[[0,1,3,2,4,5,6]];chunks=[2,1,2,2]
        else:
            assert tuple(map(int,[model.fact('attention.key_length'),model.fact('attention.indexer.key_length'),model.fact('rope.dimension_count')]))==(256,128,64)
            tokens=[[0,1,3,2,4,5,6,1,0,2,3,5,1,6,4,0,3]];chunks=[3,1,5,2,6]
        runs={'whole':model.run(tokens,[len(tokens[0])]),'chunked':model.run(tokens,chunks)}
        actual=json.loads(args.native.read_text())
        assert actual['version']==1 and actual['synthetic'] is True
        assert actual['tokens']==tokens
        source_bytes=actual['source_gguf_bytes_sequence']
        assert all(type(v) is int and 0<=v<=255 for v in source_bytes),'exact byte carriers'
        assert bytes(source_bytes)==args.gguf.read_bytes(),'Native exports bind exact original source'
        assert actual['source_gguf_bytes']==args.gguf.stat().st_size
        expected={};arrays={};compared=0
        for schedule,wanted in runs.items():
            supplied=actual[schedule]['steps'];assert len(supplied)==len(wanted)
            expected[schedule]=[]
            for i,(a,b) in enumerate(zip(supplied,wanted)):
                assert a['query_start']==b['query_start'] and a['query_length']==b['query_length']
                base.compare_outputs(a['outputs'],b['outputs'],f'{schedule}/{i}')
                compared+=len(b['outputs'])
                expected[schedule].append({'query_start':b['query_start'],'query_length':b['query_length'],
                    'outputs':{k:base.encode(v) for k,v in b['outputs'].items()}})
                for group in ('outputs','diagnostics'):
                    for k,v in b[group].items():arrays[f'{schedule}.{i}.{group}.{k}']=v
        assert compared==(50 if args.profile=='equal32' else 60)
        controls={}
        wrongs=['inclusive_eos','no_wrap','dilation_one','v_order','silu_gate','global_halves','no_renorm','no_shared_gate','no_shared']
        if args.profile=='unequal':wrongs+=['full_attention_rope','last_group_phase','attention_index_scale','first_groups']
        for wrong in wrongs:
            bad=model.run(tokens,[len(tokens[0])],wrong)[0];wanted=runs['whole'][0]
            final=[k for k in ('hidden','logits') if np.any(~base.close(bad['outputs'][k],wanted['outputs'][k]))]
            local=[k for k,b in wanted['diagnostics'].items() if k in bad['diagnostics'] and b.shape==bad['diagnostics'][k].shape and (not np.array_equal(b,bad['diagnostics'][k]) if b.dtype.kind in 'iub' else np.any(~base.close(bad['diagnostics'][k],b)))]
            assert final or local,('wrong control is not discriminating',wrong)
            controls[wrong]={'final_arrays_beyond_tolerance':final,'local_arrays_beyond_same_tolerance':local}
            if args.profile=='unequal':
                controls[wrong]['full_output_arrays_beyond_tolerance']=[k for k,v in wanted['outputs'].items() if bad['outputs'][k].shape != v.shape or (not np.array_equal(v,bad['outputs'][k]) if v.dtype.kind in 'iub' else np.any(~base.close(bad['outputs'][k],v)))]
        if args.profile=='unequal':
            trace=runs['whole'][0]['diagnostics'];G=int(model.fact('attention.compress_ratios')[1])
            ranked=trace['qsa.selected_ranks'][0]
            assert any(row[0]>=G for row in ranked[2*G-1:]),'ranking must select a later complete group, not always the earliest'
            assert controls['first_groups']['final_arrays_beyond_tolerance'],'first-group-only attention must change actual returned hidden/logits at the same tolerance'
            assert controls['attention_index_scale']['final_arrays_beyond_tolerance'],'wrong attention denominator must change actual returned hidden/logits'
            assert 'key' in controls['full_attention_rope']['full_output_arrays_beyond_tolerance'],'rotating the non-RoPE suffix must change actual full cached keys'
            assert 'pooled' in controls['last_group_phase']['full_output_arrays_beyond_tolerance'],'group last phase must change the actual returned pooled state'
            assert args.indexer_native is not None,'unequal profile requires separate observable Native indexer output'
            report['indexer_primitive']=compare_indexer_primitive(model,args.indexer_native,args.gguf.read_bytes(),args.out/'indexer-expected.json')
        assert hashlib.sha256(args.gguf.read_bytes()).hexdigest()==model.source_sha
        np.savez(args.out/'expected.npz',**arrays)
        (args.out/'expected.json').write_text(json.dumps(expected,indent=2,allow_nan=False)+'\n')
        report.update(status='passed independent mixed-source reference and actual Native comparison',
            native_compared=True,compared_output_arrays=compared,wrongcontrols=controls,storage=model.storage,profile=args.profile,
            native_intermediate_diagnostics_compared=False)
    except BaseException as exc:report.update(status='failed',error=repr(exc));raise
    finally:(args.out/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
