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
    def run(self,tokens,chunks,wrong=None):
        steps=super().run(tokens,chunks,wrong)
        # This source has an actual independent output matrix; the old tiny
        # source ties its output to token_embd. Preserve both sources unchanged.
        for step in steps:step['outputs']['logits']=(step['outputs']['hidden']@self.weight('output').T).astype(np.float32)
        return steps

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gguf',type=Path,required=True)
    parser.add_argument('--native',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    report={'status':'running','driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'equation_helper_sha256':hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
        'decoder_source_sha256':hashlib.sha256(Path(sys.modules[dequantize.__module__].__file__).read_bytes()).hexdigest(),
        'native_sha256':hashlib.sha256(args.native.read_bytes()).hexdigest(),'native_compared':False}
    try:
        model=MixedModel(args.gguf);report['source_sha256']=model.source_sha
        tokens=[[0,1,3,2,4,5,6]];runs={'whole':model.run(tokens,[7]),'chunked':model.run(tokens,[2,1,2,2])}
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
        assert compared==50
        controls={}
        for wrong in ['inclusive_eos','no_wrap','dilation_one','v_order','silu_gate','global_halves','no_renorm','no_shared_gate','no_shared']:
            bad=model.run(tokens,[7],wrong)[0];wanted=runs['whole'][0]
            final=[k for k in ('hidden','logits') if np.any(~base.close(bad['outputs'][k],wanted['outputs'][k]))]
            local=[k for k,b in wanted['diagnostics'].items() if k in bad['diagnostics'] and b.shape==bad['diagnostics'][k].shape and (not np.array_equal(b,bad['diagnostics'][k]) if b.dtype.kind in 'iub' else np.any(~base.close(bad['diagnostics'][k],b)))]
            assert final or local,('wrong control is not discriminating',wrong)
            controls[wrong]={'final_arrays_beyond_tolerance':final,'local_arrays_beyond_same_tolerance':local}
        assert hashlib.sha256(args.gguf.read_bytes()).hexdigest()==model.source_sha
        np.savez(args.out/'expected.npz',**arrays)
        (args.out/'expected.json').write_text(json.dumps(expected,indent=2,allow_nan=False)+'\n')
        report.update(status='passed independent mixed-source reference and actual Native comparison',
            native_compared=True,compared_output_arrays=compared,wrongcontrols=controls,storage=model.storage,
            native_intermediate_diagnostics_compared=False)
    except BaseException as exc:report.update(status='failed',error=repr(exc));raise
    finally:(args.out/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
