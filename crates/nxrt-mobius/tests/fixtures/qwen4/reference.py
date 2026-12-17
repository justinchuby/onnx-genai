"""Independent NumPy F32 hybrid reference over actual original GGUF bytes.
No generated graph, Rust implementation, Native outputs, Torch or ONNX are inputs.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from gguf import GGUFReader
F=np.float32

def sigmoid(x): return (F(1)/(F(1)+np.exp(-x))).astype(np.float32)
def silu(x): return (x*sigmoid(x)).astype(np.float32)
def softplus(x): return (np.maximum(x,F(0))+np.log1p(np.exp(-np.abs(x)))).astype(np.float32)
def rms(x,w,eps,group=None):
    original=x.shape
    if group is not None:x=x.reshape(*x.shape[:-1],-1,group)
    y=x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True,dtype=np.float32)+F(eps))
    return (y.reshape(original)*w.reshape(-1)).astype(np.float32)
def softmax(x):
    p=np.exp(x-np.max(x,axis=-1,keepdims=True));return p/np.sum(p,axis=-1,keepdims=True,dtype=np.float32)
def wrap(x):
    x=int(x)&((1<<64)-1);return x if x<1<<63 else x-(1<<64)

def conv(x,w,old,dilation):
    # x[B,S,C], original w[C,K], raw old[B,C,(K-1)*dilation].
    combined=np.concatenate([old,x.transpose(0,2,1)],axis=-1);K=w.shape[-1];history=old.shape[-1]
    y=np.zeros_like(x)
    for t in range(x.shape[1]):
        for k in range(K):y[:,t]+=combined[:,:,t+k*dilation]*w[:,k]
    return silu(y),combined[:,:,-history:].copy() if history else combined[:,:,:0].copy()

class Model:
    def __init__(self,path):
        self.path=Path(path);self.reader=GGUFReader(str(path))
        self.md={k:v.contents() for k,v in self.reader.fields.items() if not k.startswith('GGUF.')}
        assert self.md['general.architecture']=='qwen4exp'
        self.w={t.name:np.asarray(t.data,dtype=np.float32) for t in self.reader.tensors}
        assert all(int(t.tensor_type)==0 for t in self.reader.tensors),'first full reference requires actual F32 source; no invented quant codec'
        self.h=int(self.fact('embedding_length'));self.streams=int(self.fact('hyper_connection.count'))
        self.eps=float(self.fact('attention.layer_norm_rms_epsilon'))
        assert (self.h,self.streams,int(self.fact('block_count')))==(4,2,2),'this independent first-profile task oracle expects the actual frozen two-block H4 fixture'
        self.source_sha=hashlib.sha256(self.path.read_bytes()).hexdigest()
    def fact(self,k):return self.md['qwen4exp.'+k]
    def weight(self,k):return self.w[k+'.weight']
    def linear(self,x,k):return (x@self.weight(k).T).astype(np.float32)
    def hc(self,x,stem,write,trace):
        n=rms(x,self.weight(stem+'_norm'),self.eps,self.h)
        d=self.linear(n,stem+('_down_inject' if write else '_down'))
        rank=int(self.fact('hyper_connection.low_rank'))
        up=sigmoid(self.linear(silu(d[...,:rank]/F(self.streams)),stem+'_up')).reshape(*x.shape[:-1],self.streams,self.h)
        mixed=np.mean(up*n.reshape(*x.shape[:-1],self.streams,self.h),axis=-2,dtype=np.float32)
        trace[stem+'.normalized']=n;trace[stem+'.mixed']=mixed
        inject=F(2)*sigmoid(d[...,rank:]/F(self.streams)) if write else None
        if write:trace[stem+'.injection']=inject
        return mixed,inject
    def combine(self,old,branch,inject):return old+(branch[...,None,:]*inject[...,None]).reshape(old.shape)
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
        delta,present=conv(normalized,self.weight(stem+'.ple_conv1d'),state['ple_conv'] if wrong!='dilation_one' else state['ple_conv'][:,:,-1:],n if wrong!='dilation_one' else 1)
        state['ple_tokens']=history[:,-(n-1):].copy();state['ple_conv']=present
        trace['ple.ids']=hashes;trace['ple.embedding']=embedding;trace['ple.raw_gated']=raw;trace['ple.output']=raw+delta
        return x+raw+delta
    def gdn(self,x,state,trace,wrong):
        stem='blk.0';hk=int(self.fact('ssm.group_count'));hv=int(self.fact('ssm.time_step_rank'));dk=int(self.fact('ssm.state_size'));dv=int(self.fact('ssm.inner_size'))//hv;repeat=hv//hk
        combined=self.linear(x,stem+'.attn_qkv_gate');qkv,z=np.split(combined,[2*hk*dk+hv*dv],axis=-1)
        filtered,state['gconv']=conv(qkv,self.weight(stem+'.ssm_conv1d'),state['gconv'],1)
        q,k,v=np.split(filtered,[hk*dk,2*hk*dk],axis=-1)
        beta,alpha=np.split(self.linear(x,stem+'.ssm_beta_alpha'),2,axis=-1)
        decay=self.w[stem+'.ssm_a']*softplus(alpha+self.w[stem+'.ssm_dt.bias']);beta=sigmoid(beta)
        # Saved projection heads are [repeat,key], recurrence is [key,repeat].
        def grouped(a,width):
            a=a.reshape(*x.shape[:-1],repeat,hk,width)
            if wrong!='v_order':a=a.swapaxes(-3,-2)
            return a.reshape(*x.shape[:-1],hv,width)
        v=grouped(v,dv);z=grouped(z,dv);beta=grouped(beta,1)[...,0];decay=grouped(decay,1)[...,0]
        q=q.reshape(*x.shape[:-1],hk,dk);k=k.reshape(*x.shape[:-1],hk,dk)
        q=np.repeat(q,repeat,axis=2);k=np.repeat(k,repeat,axis=2)
        q=q/np.sqrt(np.sum(q*q,axis=-1,keepdims=True,dtype=np.float32)+F(1e-6))/F(np.sqrt(dk));k=k/np.sqrt(np.sum(k*k,axis=-1,keepdims=True,dtype=np.float32)+F(1e-6))
        out=np.zeros_like(v);recurrent=state['grecurrent'].copy();trajectory=[]
        for t in range(x.shape[1]):
            recurrent*=np.exp(decay[:,t])[...,None,None]
            residual=(v[:,t]-np.sum(recurrent*k[:,t,...,None],axis=-2,dtype=np.float32))*beta[:,t,...,None]
            recurrent+=k[:,t,...,None]*residual[...,None,:]
            out[:,t]=np.sum(recurrent*q[:,t,...,None],axis=-2,dtype=np.float32);trajectory.append(recurrent.copy())
        state['grecurrent']=recurrent
        weighted=rms(out,self.weight(stem+'.ssm_norm'),self.eps)
        gated=weighted*(silu(z) if wrong=='silu_gate' else sigmoid(z))
        # Output columns also use saved tiled order.
        tiled=gated.reshape(*x.shape[:-1],hk,repeat,dv).swapaxes(-3,-2).reshape(*x.shape[:-1],hv*dv)
        trace['gdn.trajectory']=np.stack(trajectory,axis=1);trace['gdn.core']=out;trace['gdn.weighted']=weighted
        return self.linear(tiled,stem+'.ssm_out')
    def rope(self,x,pos):
        width=int(self.fact('rope.dimension_count'));freq=float(self.fact('rope.freq_base'))**(-np.arange(width//2,dtype=np.float64)*2/width)
        angle=pos[...,None]*freq;c=np.cos(angle).astype(np.float32);s=np.sin(angle).astype(np.float32)
        a=x[...,:width//2];b=x[...,width//2:width]
        y=np.concatenate([a*c[...,None,:]-b*s[...,None,:],b*c[...,None,:]+a*s[...,None,:],x[...,width:]],axis=-1)
        return y,np.concatenate([c,c],axis=-1),np.concatenate([s,s],axis=-1)
    def qsa(self,x,pos,state,trace,wrong):
        stem='blk.1';B,S,_=x.shape;H=int(self.fact('attention.head_count'));K=int(self.fact('attention.head_count_kv'));D=int(self.fact('attention.key_length'));G=int(self.fact('attention.compress_ratios')[1]);budget=int(self.fact('attention.indexer.top_k'))
        combined=self.linear(x,stem+'.attn_q').reshape(B,S,H,2*D);q,gate=np.split(combined,2,axis=-1)
        if wrong=='global_halves':q,gate=[a.reshape(B,S,H,D) for a in np.split(self.linear(x,stem+'.attn_q'),2,axis=-1)]
        q=rms(q,self.weight(stem+'.attn_q_norm'),self.eps)
        k=rms(self.linear(x,stem+'.attn_k').reshape(B,S,K,D),self.weight(stem+'.attn_k_norm'),self.eps)
        v=self.linear(x,stem+'.attn_v').reshape(B,S,K,D)
        q,c,s=self.rope(q,pos);k,_,_=self.rope(k,pos)
        old=state['key'].shape[2];state['key']=np.concatenate([state['key'],k.transpose(0,2,1,3)],axis=2);state['value']=np.concatenate([state['value'],v.transpose(0,2,1,3)],axis=2)
        iq=rms(self.linear(x,stem+'.indexer.q_proj').reshape(B,S,-1,D),self.weight(stem+'.indexer.q_norm'),self.eps);iq,_,_=self.rope(iq,pos)
        raw=self.linear(x,stem+'.indexer.k_proj');states=np.concatenate([raw,c,s],axis=-1)
        N=(S+G-1)//G;past=old//G;window=np.zeros((B,(N+1)*G,states.shape[-1]),np.float32);window[:,:G]=state['tail']
        for t in range(S):window[:,old+t-past*G]+=states[:,t]
        pools=window.reshape(B,N+1,G,-1);state['tail']=pools[:,(old+S)//G-past].copy();groups=pools[:,:N]
        mean=np.mean(groups[...,:D],axis=2,dtype=np.float32)
        poolkeys=rms(mean,self.weight(stem+'.indexer.k_norm'),self.eps)
        # Retain the group's FIRST position cosine/sine, not its last/average.
        pc=groups[:,:,0,D:2*D];ps=groups[:,:,0,2*D:3*D]
        left,right=np.split(poolkeys,2,axis=-1)
        poolkeys=np.concatenate([left*pc[...,:D//2]-right*ps[...,:D//2],right*pc[...,:D//2]+left*ps[...,:D//2]],axis=-1)
        capacity=(old+S+G-1)//G;table=np.zeros((B,capacity,D),np.float32);table[:,:state['pooled'].shape[1]]=state['pooled']
        for j in range(N):
            if past+j<capacity:table[:,past+j]=poolkeys[:,j]
        state['pooled']=table
        dots=np.einsum('bshd,bpd->bshp',iq,table);scores=np.maximum(dots,0).sum(axis=2,dtype=np.float32)/F(np.sqrt(D))
        output=np.zeros((B,S,H,D),np.float32);ranks=np.full((B,S,budget+G-1),-1,np.int64);visibility=np.zeros((B,S,old+S),bool)
        for b in range(B):
            for t in range(S):
                count=old+t+1;complete=count//G
                ranked=sorted(range(complete),key=lambda j:(-float(scores[b,t,j]),j))[:budget//G]
                ids=[j*G+d for j in ranked for d in range(G)];ids += [-1]*(budget-len(ids));ids += [j if j<count else -1 for j in range(complete*G,complete*G+G-1)]
                ranks[b,t]=ids
                selected=sorted(set(j for j in ids if 0<=j<count));visibility[b,t,selected]=True
                for h in range(H):
                    kh=h//(H//K);keys=state['key'][b,kh,selected];values=state['value'][b,kh,selected]
                    if selected:output[b,t,h]=softmax((keys@q[b,t,h])*F(D**-0.5))@values
        trace['qsa.query_counts']=np.broadcast_to(np.arange(old+1,old+S+1,dtype=np.int64),(B,S)).copy();trace['qsa.physical_indices']=ranks.copy();trace['qsa.query']=q;trace['qsa.index_scores']=scores;trace['qsa.selected_ranks']=ranks;trace['qsa.visibility']=visibility;trace['qsa.context']=output
        return self.linear((output*sigmoid(gate)).reshape(B,S,H*D),stem+'.attn_output')
    def moe(self,x,stem,trace,wrong):
        logits=self.linear(x,stem+'.ffn_gate_inp');prob=softmax(logits);top=int(self.fact('expert_used_count'))
        ids=np.argsort(-prob,axis=-1,kind='stable')[...,:top];selected=np.take_along_axis(prob,ids,axis=-1)
        if wrong!='no_renorm':selected/=np.maximum(selected.sum(axis=-1,keepdims=True,dtype=np.float32),F(2**-14))
        bank=self.weight(stem+'.ffn_gate_up_exps');down=self.weight(stem+'.ffn_down_exps');I=bank.shape[1]//2;routed=np.zeros_like(x)
        for b in range(x.shape[0]):
            for t in range(x.shape[1]):
                for lane,e in enumerate(ids[b,t]):
                    g,u=np.split(bank[e]@x[b,t],[I]);routed[b,t]+=((silu(g)*u)@down[e].T)*selected[b,t,lane]
        routed*=F(self.fact('expert_weights_scale'))
        shared=self.linear(silu(self.linear(x,stem+'.ffn_gate_shexp'))*self.linear(x,stem+'.ffn_up_shexp'),stem+'.ffn_down_shexp')
        shared_gate=sigmoid(x@self.weight(stem+'.ffn_gate_inp_shexp'))[...,None]
        if wrong=='no_shared_gate':shared_gate=np.ones_like(shared_gate)
        if wrong=='no_shared':shared=np.zeros_like(shared)
        trace[stem+'.router']=logits;trace[stem+'.selected_ids']=ids;trace[stem+'.selected_weights']=selected;trace[stem+'.shared_gate']=shared_gate;trace[stem+'.ffn_output']=routed+shared*shared_gate
        return routed+shared*shared_gate
    def initial(self,B):
        hk=int(self.fact('ssm.group_count'));hv=int(self.fact('ssm.time_step_rank'));D=int(self.fact('ssm.state_size'));G=int(self.fact('attention.compress_ratios')[1]);H=self.h
        return {'gconv':np.zeros((B,2*hk*D+hv*D,1),np.float32),'grecurrent':np.zeros((B,hv,D,D),np.float32),'ple_tokens':np.full((B,2),int(self.fact('ple.eos_token_id')),np.int64),'ple_conv':np.zeros((B,self.streams*H,3),np.float32),'key':np.zeros((B,1,0,D),np.float32),'value':np.zeros((B,1,0,D),np.float32),'pooled':np.zeros((B,0,D),np.float32),'tail':np.zeros((B,G,3*D),np.float32)}
    def run(self,tokens,chunks,wrong=None):
        tokens=np.asarray(tokens,dtype=np.int64);state=self.initial(tokens.shape[0]);steps=[];start=0
        assert sum(chunks)==tokens.shape[1]
        for S in chunks:
            ids=tokens[:,start:start+S];pos=np.broadcast_to(np.arange(start,start+S,dtype=np.int64),ids.shape);trace={}
            x=np.tile(self.weight('token_embd')[ids],(1,1,self.streams)).astype(np.float32)
            x=self.ple(ids,x,state,trace,wrong)
            trace['layer.0.after_ple']=x.copy()
            for layer in range(2):
                stem=f'blk.{layer}';mixed,inject=self.hc(x,stem+'.hc_attn',True,trace)
                branch=self.gdn(mixed,state,trace,wrong) if layer==0 else self.qsa(mixed,pos,state,trace,wrong)
                x=self.combine(x,branch,inject);trace[f'layer.{layer}.after_mixer']=x.copy()
                mixed,inject=self.hc(x,stem+'.hc_ffn',True,trace);branch=self.moe(mixed,stem,trace,wrong);x=self.combine(x,branch,inject);trace[f'layer.{layer}.after_ffn']=x.copy()
            hidden,_=self.hc(x,'output_hc',False,trace);logits=hidden@self.weight('token_embd').T
            outputs={'hidden':hidden,'logits':logits,**{k:v.copy() for k,v in state.items()}}
            steps.append({'query_start':start,'query_length':S,'outputs':outputs,'diagnostics':trace});start+=S
        return steps

def packed_boundary_control():
    # Literal physical facts: padding prefix occupies four encoded ranks;
    # two real tokens are followed by an aligned reserved gap and a new segment.
    counts=np.array([-4,-3,-2,-1,0,1,2,5,6,7],np.int64)
    starts=np.maximum.accumulate(np.where(np.diff(counts)>1,counts[1:]-1,0))
    query=8;count=int(counts[query+1]);start=int(starts[query]);G=2
    candidates=[g for g in range(count//G) if g>=start//G]
    ranks=[g*G+d for g in candidates for d in range(G)]
    ranks += list(range((count//G)*G,count))
    physical=np.searchsorted(counts,np.array(ranks),side='right')-1+counts[0]
    # The new segment consists precisely of physical tokens 2,3,4.
    assert physical.tolist()==[2,3,4],physical
    wrong=[g*G+d for g in range(count//G) for d in range(G)]
    wrong=np.searchsorted(counts,np.array(wrong),side='right')-1+counts[0]
    assert any(p<2 for p in wrong if p>=0)
    return {'counts':counts.tolist(),'query_count':count,'sequence_start':start,'selected_ranks':ranks,'physical':physical.tolist(),'wrong_ignore_segment_physical':wrong.tolist(),'scope':'independent packed boundary/rank mathematics; not full Native packed-model execution'}

def dtype_label(x):return 'I64' if x.dtype.kind in 'iu' else 'Bool' if x.dtype.kind=='b' else 'F32'
def encode(x):return {'dtype':dtype_label(x),'shape':list(x.shape),'values':x.reshape(-1).tolist()}
def compare_outputs(actual,wanted,context):
    if set(actual)!=set(wanted):
        raise ValueError(f'{context}: output keys differ; missing={sorted(set(wanted)-set(actual))}, extra={sorted(set(actual)-set(wanted))}')
    for key,b in wanted.items():
        entry=actual[key];label=dtype_label(b)
        if entry.get('dtype')!=label:
            raise ValueError(f'{context}/{key}: actual dtype label {entry.get("dtype")!r} differs from expected {label}')
        # Check declared carriers before NumPy conversion can truncate/reinterpret.
        values=entry['values']
        if label=='I64' and any(type(v) is not int or not -(1<<63)<=v<(1<<63) for v in values):
            raise ValueError(f'{context}/{key}: I64 values require actual signed 64-bit integer carriers')
        if label=='F32' and any(type(v) not in (int,float) for v in values):
            raise ValueError(f'{context}/{key}: F32 values require actual numeric carriers')
        if label=='Bool' and any(type(v) is not bool for v in values):
            raise ValueError(f'{context}/{key}: Bool values require actual boolean carriers')
        if entry['shape']!=list(b.shape):
            raise ValueError(f'{context}/{key}: actual shape {entry["shape"]} differs from expected {list(b.shape)}')
        v=np.asarray(values,dtype=b.dtype).reshape(entry['shape'])
        assert v.shape==b.shape,(context,key,'shape')
        equal=np.array_equal(v,b) if b.dtype.kind in 'iub' else np.all(close(v,b))
        if not equal:
            error=int(np.count_nonzero(v!=b)) if b.dtype.kind=='b' else float(np.max(np.abs(v-b),initial=0))
            raise AssertionError((context,key,error))

def close(a,b):return np.abs(a-b)<=F(2e-4)*(F(1)+np.abs(b))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gguf',type=Path,required=True);parser.add_argument('--native',type=Path);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);report={'status':'running','source_sha256':hashlib.sha256(args.gguf.read_bytes()).hexdigest(),'oracle_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'native_compared':False}
    try:
        model=Model(args.gguf);tokens=[[0,1,3,2,4,5,6]];runs={'whole':model.run(tokens,[7]),'chunked':model.run(tokens,[2,1,2,2])};arrays={};expected={}
        for name,steps in runs.items():
            expected[name]=[]
            for i,step in enumerate(steps):
                expected[name].append({**{k:v for k,v in step.items() if k not in ('outputs','diagnostics')},'outputs':{k:encode(v) for k,v in step['outputs'].items()}})
                for group in ('outputs','diagnostics'):
                    for k,v in step[group].items():arrays[f'{name}.{i}.{group}.{k}']=v
        np.savez(args.out/'expected.npz',**arrays);(args.out/'expected.json').write_text(json.dumps(expected,indent=2,allow_nan=False)+'\n')
        if args.native:
            actual=json.loads(args.native.read_text());assert actual['source_gguf_sha256']==model.source_sha,'actual source differs'
            assert actual['tokens']==tokens,'Native token inputs differ from independent reference'
            # Actual protocol contains per-run objects; accept only explicit step arrays.
            for name,wanted in runs.items():
                supplied=actual[name];supplied=supplied['steps'] if isinstance(supplied,dict) else supplied
                assert len(supplied)==len(wanted)
                for i,(a,w) in enumerate(zip(supplied,wanted)):
                    assert a['query_start']==w['query_start'] and a['query_length']==w['query_length']
                    compare_outputs(a['outputs'],w['outputs'],f'{name}/{i}')
            report['native_compared']=True
            report['compared_output_arrays']=sum(len(step['outputs']) for steps in runs.values() for step in steps)
            report['native_intermediate_diagnostics_compared']=False
        controls={}
        for wrong in ['inclusive_eos','no_wrap','dilation_one','v_order','silu_gate','global_halves','no_renorm','no_shared_gate','no_shared']:
            bad=model.run(tokens,[7],wrong)[0];wanted=runs['whole'][0]
            keys=['hidden','logits']
            distinguished=[key for key in keys if np.any(~close(bad['outputs'][key],wanted['outputs'][key]))]
            # Actual local semantic arrays also use identical tolerance.
            local=[key for key,b in wanted['diagnostics'].items() if key in bad['diagnostics'] and b.shape==bad['diagnostics'][key].shape and (not np.array_equal(b,bad['diagnostics'][key]) if b.dtype.kind in 'iub' else np.any(~close(bad['diagnostics'][key],b)))]
            controls[wrong]={'final_arrays_beyond_tolerance':distinguished,'local_arrays_beyond_same_tolerance':local};assert distinguished or local,('wrongcontrol not discriminating',wrong)
        report['packed_boundary_control']=packed_boundary_control()
        report.update(status='passed independent reference generation'+(' and actual Native comparison' if args.native else '; Native pending'),wrongcontrols=controls,array_count=len(arrays))
    except BaseException as exc:
        report.update(status='failed',error=repr(exc));raise
    finally:(args.out/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
