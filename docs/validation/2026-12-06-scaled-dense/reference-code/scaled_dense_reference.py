"""Independent original-GGUF scaled dense NumPy observations; HF explicitly N/A.
Authored tiny source scope only. No Native output participates in reference math.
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
F = np.float32


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def tiny(path):
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        assert stat.S_ISREG(before.st_mode) and 0 < before.st_size <= 64 * 1024**2, 'authored tiny files only'
        raw = stream.read(64 * 1024**2 + 1)
        after = os.fstat(stream.fileno())
        stamp = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        assert stamp(before) == stamp(after) and len(raw) == before.st_size <= 64 * 1024**2
        return raw


def source_bytes(reader):
    with reader.open_source_descriptor() as descriptor:
        before = os.fstat(descriptor)
        assert stat.S_ISREG(before.st_mode) and 0 < before.st_size <= 64 * 1024**2
        raw = os.pread(descriptor, 64 * 1024**2 + 1, 0)
        after = os.fstat(descriptor)
        stamp = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        assert stamp(before) == stamp(after) == reader.source_identity and len(raw) == before.st_size
        assert reader.source_matches_path()
        return raw


class Source:
    def __init__(self, reader):
        self.reader = reader
        self.arch = reader.architecture
        assert self.arch in ('granite', 'minicpm')
        self.h = self.integer('embedding_length')
        self.q = self.integer('attention.head_count')
        self.kv = self.integer('attention.head_count_kv', self.q)
        self.d = self.integer('attention.key_length', self.h // self.q)
        assert self.q % self.kv == 0 and self.d % 2 == 0
        assert self.integer('attention.value_length', self.h // self.q) == self.integer('rope.dimension_count', self.d) == self.d
        self.u, self.i = self.q * self.d, self.integer('feed_forward_length')
        self.layers = self.integer('block_count')
        assert self.layers == 2 and self.integer('context_length') == 19
        self.eps = self.number('attention.layer_norm_rms_epsilon', positive=True)
        self.base = self.number('rope.freq_base', 10000, positive=True)
        kind = reader.metadata.get(self.arch + '.rope.scaling.type')
        assert kind in (None, 'none', 'linear')
        assert not (self.arch + '.rope.scale_linear' in reader.metadata and self.arch + '.rope.scaling.factor' in reader.metadata)
        self.scale = self.number('rope.scaling.factor', reader.metadata.get(self.arch + '.rope.scale_linear', 1), positive=True)
        assert kind != 'none' or self.scale == F(1)
        default_e, default_r, default_div = (F(0), F(0), None) if self.arch == 'granite' else (F(12), F(1.4)/np.sqrt(F(self.layers)), F(256)/F(self.h))
        raw_e, raw_r = self.number('embedding_scale', default_e), self.number('residual_scale', default_r)
        self.e = F(1) if raw_e == F(0) else raw_e
        self.r = F(1) if raw_r == F(0) else raw_r
        self.div = self.number('logit_scale', default_div)
        assert self.div != F(0)
        self.g = F(1)/self.div
        assert np.isfinite(self.g)
        raw_attention = self.number('attention.scale', 0) if self.arch == 'granite' else F(0)
        self.attention = F(1)/np.sqrt(F(self.d)) if raw_attention == F(0) else raw_attention
        assert {int(reader.get_tensor_type(name)) for name in reader.tensor_names} == {0}, 'authored F32 sources only'
        embedding = self.w('token_embd.weight')
        assert embedding.ndim == 2 and embedding.shape[1] == self.h
        self.v = embedding.shape[0]
        assert self.v == 7 and self.integer('vocab_size') == self.v
        self.tied = not self.has('output.weight')
        self.output = 'token_embd' if self.tied else 'output'
        assert self.w(self.output + '.weight').shape == embedding.shape
        self.fused = self.has('blk.0.attn_qkv.weight')
        self.bias = any(name.endswith('.bias') for name in reader.tensor_names)
        expected = {'token_embd.weight', 'output_norm.weight'} | (set() if self.tied else {'output.weight'})
        assert self.w('output_norm.weight').shape == (self.h,)
        for layer in range(self.layers):
            stem = f'blk.{layer}'
            assert self.has(stem + '.attn_qkv.weight') == self.fused
            affine = [('attn_output', self.h, self.u), ('ffn_gate', self.i, self.h), ('ffn_up', self.i, self.h), ('ffn_down', self.h, self.i)]
            for role in ('attn_norm', 'ffn_norm'):
                expected.add(f'{stem}.{role}.weight')
                assert self.w(f'{stem}.{role}.weight').shape == (self.h,)
            for role, rows, cols in affine:
                expected.add(f'{stem}.{role}.weight')
                assert self.w(f'{stem}.{role}.weight').shape == (rows, cols)
                if self.bias:
                    expected.add(f'{stem}.{role}.bias')
                    assert self.w(f'{stem}.{role}.bias').shape == (rows,)
            if self.fused:
                expected.add(stem + '.attn_qkv.weight')
                assert self.w(stem + '.attn_qkv.weight').shape == (self.u + 2*self.kv*self.d, self.h)
            else:
                for role, width in [('q', self.u), ('k', self.kv*self.d), ('v', self.kv*self.d)]:
                    expected.add(f'{stem}.attn_{role}.weight')
                    assert self.w(f'{stem}.attn_{role}.weight').shape == (width, self.h)
            if self.bias:
                for role, width in [('q', self.u), ('k', self.kv*self.d), ('v', self.kv*self.d)]:
                    expected.add(f'{stem}.attn_{role}.bias')
                    assert self.w(f'{stem}.attn_{role}.bias').shape == (width,)
        assert set(reader.tensor_names) == expected, 'complete original coefficient inventory, no unused synthetic parameters'

    def integer(self, name, default=None):
        value = self.reader.metadata.get(self.arch + '.' + name, default)
        assert isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) and value > 0, name
        return int(value)

    def number(self, name, default=None, positive=False):
        value = self.reader.metadata.get(self.arch + '.' + name, default)
        assert isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value), name
        value = F(value)
        assert np.isfinite(value) and (not positive or value > F(0)), name
        return value

    def has(self, name):
        return name in self.reader.tensor_names

    def w(self, name):
        value = self.reader.get_tensor(name).astype(np.float32)
        assert np.isfinite(value).all(), name
        return value

    def linear(self, value, stem):
        output = value @ self.w(stem + '.weight').T
        return output + self.w(stem + '.bias') if self.has(stem + '.bias') else output

    def projections(self, stem):
        weights = np.split(self.w(stem + '.attn_qkv.weight'), [self.u, self.u+self.kv*self.d], axis=0) if self.fused else [self.w(f'{stem}.attn_{role}.weight') for role in 'qkv']
        biases = [self.w(f'{stem}.attn_{role}.bias') if self.has(f'{stem}.attn_{role}.bias') else None for role in 'qkv']
        return list(zip(weights, biases, strict=True))

    def norm(self, value, stem):
        return value / np.sqrt(np.mean(value*value, axis=-1, keepdims=True, dtype=np.float32) + self.eps) * self.w(stem + '.weight')

    def run(self, chunks, positions, control=None):
        assert len(chunks) == len(positions) and sum(map(len, chunks)) <= 6
        state = [{'key': np.zeros((1,self.kv,0,self.d),np.float32), 'value': np.zeros((1,self.kv,0,self.d),np.float32)} for _ in range(self.layers)]
        e = F(1) if control == 'missing_embedding_gain' else self.e
        r = F(1) if control == 'missing_residual_gain' else self.r
        g = self.div if control == 'divisor_not_reciprocal' else self.g
        outputs = []
        for ids, pos in zip(chunks, positions, strict=True):
            assert len(ids) == len(pos) > 0 and all(type(i) is int and 0 <= i < self.v for i in ids) and all(type(p) is int and p >= 0 for p in pos)
            x = self.w('token_embd.weight')[np.asarray([ids],np.int64)] * e
            phase = np.asarray([pos],np.float32) / self.scale
            for layer in range(self.layers):
                stem = f'blk.{layer}'
                n = self.norm(x, stem+'.attn_norm')
                q,k,v = [(n@weight.T+bias if bias is not None else n@weight.T) for weight,bias in self.projections(stem)]
                q,k,v = q.reshape(1,len(ids),self.q,self.d),k.reshape(1,len(ids),self.kv,self.d),v.reshape(1,len(ids),self.kv,self.d)
                frequency = self.base ** (-F(2)*np.arange(self.d//2,dtype=np.float32)/F(self.d))
                angle = phase[...,None]*frequency
                cos,sin = np.cos(angle)[...,None,:],np.sin(angle)[...,None,:]
                def rotate(value):
                    even,odd=value[...,0::2],value[...,1::2]
                    output=np.empty_like(value)
                    output[...,0::2],output[...,1::2]=even*cos-odd*sin,odd*cos+even*sin
                    return output
                q,k=rotate(q),rotate(k)
                past=state[layer]['key'].shape[2]
                state[layer]['key']=np.concatenate((state[layer]['key'],k.transpose(0,2,1,3)),axis=2)
                state[layer]['value']=np.concatenate((state[layer]['value'],v.transpose(0,2,1,3)),axis=2)
                keys,values=[np.repeat(state[layer][kind],self.q//self.kv,axis=1) for kind in ('key','value')]
                scores=(q.transpose(0,2,1,3)@keys.transpose(0,1,3,2))*self.attention
                visible=np.arange(keys.shape[2])[None,:] <= np.arange(past,past+len(ids))[:,None]
                scores=np.where(visible[None,None],scores,-np.inf)
                probability=np.exp(scores-np.max(scores,axis=-1,keepdims=True))
                probability/=np.sum(probability,axis=-1,keepdims=True,dtype=np.float32)
                branch=self.linear((probability@values).transpose(0,2,1,3).reshape(1,len(ids),self.u),stem+'.attn_output')
                x = r*x+branch if control == 'scale_skip_not_branch' else x+r*branch
                n=self.norm(x,stem+'.ffn_norm')
                gate=self.linear(n,stem+'.ffn_gate')
                up=self.linear(n,stem+'.ffn_up')
                branch=self.linear((gate/(F(1)+np.exp(-gate)))*up,stem+'.ffn_down')
                x = r*x+branch if control == 'scale_skip_not_branch' else x+r*branch
            hidden=self.norm(x,'output_norm')
            logits=self.linear(hidden,self.output)*g
            if control == 'scaled_tied_head_coefficients':
                assert self.tied
                logits*=self.e
            result={'last_hidden_state':hidden,'logits':logits}
            for layer in range(self.layers):
                for kind in ('key','value'):
                    result[f'present.{layer}.{kind}']=state[layer][kind].copy()
            assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in result.values())
            outputs.append(result)
        return outputs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--gguf',type=Path,required=True)
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--cohort',required=True)
    args=parser.parse_args()
    own=Path(__file__).resolve()
    helpers={p:tiny(p) for p in [own,own.with_name('matrix.json'),own.with_name('sources.json')]}
    matrix=json.loads(helpers[own.with_name('matrix.json')]);pins=json.loads(helpers[own.with_name('sources.json')])
    assert args.cohort in matrix['cohorts'] and matrix['status']=='frozen exact Rust fixture schema'
    primaries={name:tiny(Path(pin['path'])) for name,pin in pins.items()}
    assert all(digest(primaries[name])==pin['sha256'] for name,pin in pins.items())
    raw,native_raw=tiny(args.gguf),tiny(args.native)
    observed=json.loads(native_raw)
    assert observed['source_sha256']==digest(raw) and observed['source_bytes']==len(raw)
    assert observed['ids']==[1,3,2,5,4,2] and observed['positions']==[0,2,4,6,8,10]
    assert all(type(v) is int for v in observed['ids']+observed['positions'])
    from mobius.integrations.gguf._reader import GGUFModel
    assert digest(tiny(Path(inspect.getfile(GGUFModel))))==pins['gguf_reader']['sha256']
    reader=GGUFModel(args.gguf)
    try:
        assert source_bytes(reader)==raw
        source=Source(reader);cohort=matrix['cohorts'][args.cohort]
        assert observed['profile']==source.arch==cohort['architecture']
        assert (source.h,source.q,source.kv,source.d,source.i)==tuple(cohort[k] for k in ['hidden','query_heads','kv_heads','head_width','intermediate'])
        assert (source.fused,source.bias,source.tied)==tuple(cohort[k] for k in ['fused_qkv','affine_bias','tied_output'])
        assert source.scale==F(1) and source.eps==F(.00001) and source.base==F(10000)
        expected_suffixes={'block_count','embedding_length','context_length','vocab_size','feed_forward_length','attention.head_count','attention.head_count_kv','attention.key_length','attention.value_length','rope.dimension_count','attention.layer_norm_rms_epsilon','rope.freq_base'} | set(cohort['scalar_facts'])
        actual_suffixes={name[len(source.arch)+1:] for name in reader.metadata if name.startswith(source.arch+'.')}
        assert actual_suffixes==expected_suffixes
        for field,expected in cohort['scalar_facts'].items():
            assert source.number(field)==F(expected),field
        assert observed['HF_scope']==matrix['native_HF_scope']
        assert {key:F(value) for key,value in observed['effective_gains'].items()}=={'embedding':source.e,'residual':source.r,'logits':source.g}
        expected_suites=[([6],False),([5,1],False),([2,1,2,1],False),([1,1,1,1,1,1],False),([2,1,2,1],True)]
        assert [(suite['chunks'],suite['inputs_embeds']) for suite in observed['suites']]==expected_suites
        records=[]
        for suite in observed['suites']:
            offset=0;chunks=[];positions=[]
            for count in suite['chunks']:
                assert type(count) is int and count>0
                chunks.append(observed['ids'][offset:offset+count]);positions.append(observed['positions'][offset:offset+count]);offset+=count
            assert offset==6
            expected=source.run(chunks,positions)
            assert len(suite['steps'])==len(expected)
            for step,(actual,reference) in enumerate(zip(suite['steps'],expected,strict=True)):
                assert set(actual)==set(reference) and len(reference)==6
                for name,item in actual.items():
                    assert type(item['dtype']) is int and item['dtype']==1 and all(type(dim) is int and dim>=0 for dim in item['shape'])
                    value=np.asarray(item['values'],np.float32).reshape(item['shape']);target=reference[name]
                    assert value.shape==target.shape and value.dtype==target.dtype==np.float32 and np.isfinite(value).all() and np.isfinite(target).all()
                    delta=np.abs(value-target)
                    assert np.all(delta<=F(.00015)*(F(1)+np.abs(target))),(args.cohort,suite['chunks'],step,name)
                    records.append({'chunks':suite['chunks'],'inputs_embeds':suite['inputs_embeds'],'step':step,'name':name,'values':int(value.size),'max_abs':float(np.max(delta)) if delta.size else 0.})
        chunks,positions=[[1,3],[2],[5,4],[2]],[[0,2],[4],[6,8],[10]]
        correct=source.run(chunks,positions)
        whole=source.run([observed['ids']],[observed['positions']])[0]
        for name in whole:
            restored=np.concatenate([step[name] for step in correct],axis=1) if name in ('logits','last_hidden_state') else correct[-1][name]
            delta=np.abs(restored-whole[name]);assert np.all(delta<=F(.00015)*(F(1)+np.abs(whole[name]))),('partition invariance',name)
        controls={}
        for name in cohort['required_controls']:
            wrong=source.run(chunks,positions,control=name)
            assert all(np.isfinite(array).all() for step in wrong for array in step.values())
            delta=np.abs(wrong[-1]['logits']-correct[-1]['logits'])
            assert np.any(delta>F(.00015)*(F(1)+np.abs(correct[-1]['logits']))),'weak finite control; never relax tolerance: '+name
            controls[name]={'status':'finite-distinguished-at-fixed-Native-tolerance','max_abs':float(np.max(delta))}
        assert len(records)==102
        assert source_bytes(reader)==raw and tiny(args.gguf)==raw and tiny(args.native)==native_raw
        assert all(tiny(path)==before for path,before in helpers.items())
        assert all(tiny(Path(pins[name]['path']))==before for name,before in primaries.items())
        args.output.mkdir(parents=True,exist_ok=False)
        report={'status':'passed supplied Native observations versus independent original-source NumPy','cohort':args.cohort,'source_sha256':digest(raw),'source_bytes':len(raw),'native_sha256':digest(native_raw),'reader_source_identity':list(reader.source_identity),'native_array_count':len(records),'native':records,'actual_hf_array_count':0,'direct_native_hf_array_count':0,'actual_hf':{'status':'not_applicable','array_count':0,'reason':matrix['HF_scope']},'wrong_controls':controls,'geometry':{'architecture':source.arch,'hidden':source.h,'query_heads':source.q,'kv_heads':source.kv,'head_width':source.d,'intermediate':source.i,'layers':source.layers,'vocab':source.v,'fused_qkv':source.fused,'affine_bias':source.bias,'tied_output':source.tied},'effective_gains':{'embedding':float(source.e),'residual':float(source.r),'logits':float(source.g),'attention':float(source.attention)},'helpers':{path.name:digest(before) for path,before in helpers.items()},'pins_sha256':digest(helpers[own.with_name('sources.json')]),'scope':'Authored two-layer F32 original Granite/MiniCPM only. Complete final hidden/logits/all-layer KV, cached and InputsEmbeds observations. Numeric source join is checked; actual Native build/execution provenance belongs to its producer gate. No actual HF/full-checkpoint/GPU/performance claim.'}
        (args.output/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    finally:
        reader.close()


if __name__=='__main__':
    main()
