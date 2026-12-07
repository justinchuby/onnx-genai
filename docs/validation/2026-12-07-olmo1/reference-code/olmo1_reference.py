"""Independent original OLMo1 GGUF NumPy arithmetic; no Native expected values.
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

from olmo1_reference_core import Source

def main():
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);ap.add_argument('--gguf',type=Path,required=True);ap.add_argument('--native',type=Path,required=True);ap.add_argument('--cohort',required=True);args=ap.parse_args()
    own=Path(__file__).resolve();helper_paths=[own,own.with_name('olmo1_reference_core.py'),own.with_name('matrix.json'),own.with_name('sources.json')];helper_raw={p:tiny(p) for p in helper_paths};matrix=json.loads(helper_raw[own.with_name('matrix.json')]);pins=json.loads(helper_raw[own.with_name('sources.json')]);assert args.cohort in matrix['cohorts']
    assert Path(inspect.getfile(Source)).resolve()==own.with_name('olmo1_reference_core.py') and digest(tiny(Path(inspect.getfile(Source))))==digest(helper_raw[own.with_name('olmo1_reference_core.py')])
    primary_raw={Path(row['path']):tiny(Path(row['path'])) for row in pins.values()}
    assert all(digest(primary_raw[Path(row['path'])])==row['sha256'] for row in pins.values())
    raw,native_raw=tiny(args.gguf),tiny(args.native);obs=json.loads(native_raw);assert obs['source_sha256']==digest(raw) and obs['source_bytes']==len(raw)
    assert obs['ids']==[1,3,2,5,4,2] and obs['positions']==[0,2,4,6,8,10] and all(type(v) is int for v in obs['ids']+obs['positions']) and obs['HF_scope']==matrix['native_HF_scope']
    from mobius.integrations.gguf._reader import GGUFModel
    assert digest(tiny(Path(inspect.getfile(GGUFModel))))==pins['gguf_reader']['sha256']
    reader=GGUFModel(args.gguf)
    try:
        assert source_bytes(reader,args.gguf)==raw;source=Source(reader);case=matrix['cohorts'][args.cohort]
        assert (source.h,source.q,source.kv,source.d,source.i,source.layers,source.v)==tuple(case[k] for k in ['hidden','query_heads','kv_heads','head_width','ffn_width','layers','vocab']),('actual original geometry',args.cohort)
        assert (source.fused,source.bias,source.tied,float(source.factor))==(case['fused_qkv'],case['qkv_bias'],case['tied'],float(case['factor'])),('actual source roles/scaling',args.cohort)
        clip_fact=None if source.clip_fact is None else float(source.clip_fact)
        selected_clip=None if source.clip is None else float(source.clip)
        assert (clip_fact,selected_clip)==(case['clip_fact'],case['selected_clip']),('source Float32 clamp selection',args.cohort,clip_fact,selected_clip)
        assert source.eps==F(1e-5) and source.base==F(10000) and source.context==19
        suffixes={'block_count','embedding_length','context_length','feed_forward_length','attention.head_count','attention.layer_norm_epsilon'}
        optional=['attention.head_count_kv','attention.key_length','attention.value_length','rope.dimension_count','rope.freq_base','vocab_size']
        if not case['metadata_defaults_omitted']:suffixes.update(optional)
        if case['clip_fact'] is not None:suffixes.add('attention.clamp_kqv')
        if source.factor==F(2):suffixes.update(['rope.scaling.type','rope.scaling.factor'])
        assert {key[5:] for key in reader.metadata if key.startswith('olmo.')}==suffixes,('authored metadata inventory',args.cohort)
        assert all(('olmo.'+name not in reader.metadata)==case['metadata_defaults_omitted'] for name in optional)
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
            for name in matrix['required_controls'][args.cohort]:
                wrong=source.run(chunks,positions,control=name);assert all(np.isfinite(a).all() for output in wrong for a in output.values())
                delta=np.abs(wrong[-1]['logits']-correct[-1]['logits']);assert np.any(delta>F(.00015)*(F(1)+np.abs(correct[-1]['logits']))),'weak finite control; never relax tolerance: '+name
                controls[name]={'status':'finite-distinguished-at-fixed-Native-tolerance','max_abs':float(np.max(delta))}
        assert len(records)==102 and source_bytes(reader,args.gguf)==raw and tiny(args.gguf)==raw and tiny(args.native)==native_raw
        assert all(tiny(p)==b for p,b in helper_raw.items()) and all(tiny(p)==b for p,b in primary_raw.items())
        args.output.mkdir(parents=True,exist_ok=False)
        report={'status':'passed supplied Native observations versus independent original-source NumPy','cohort':args.cohort,'source_sha256':digest(raw),'source_bytes':len(raw),'native_sha256':digest(native_raw),'reader_source_identity':list(reader.source_identity),'native_array_count':len(records),'native':records,'wrong_controls':controls,'actual_hf_array_count':0,'direct_native_hf_array_count':0,'actual_hf':{'status':'not_applicable','array_count':0,'reason':matrix['HF_scope']},'geometry':{'hidden':source.h,'query_heads':source.q,'kv_heads':source.kv,'head_width':source.d,'intermediate':source.i,'layers':source.layers,'vocab':source.v,'source_context':source.context,'frequency_scale':float(source.factor),'clip_fact':clip_fact,'selected_clip':selected_clip,'canonical_fused_qkv':source.fused,'qkv_bias':source.bias,'tied_output':source.tied},'helpers':{p.name:digest(b) for p,b in helper_raw.items()},'pins_sha256':digest(helper_raw[own.with_name('sources.json')]),'scope':'Authored original F32 OLMo1 only; complete final hidden/logits/all-layer K/V, cached and InputsEmbeds. No synthetic norm coefficients or second Q/K permutation; clip follows complete QKV affine before adjacent RoPE; physical cache chronology; actual HF custom-source compatibility unverified/N/A0. Producing gate supplies actual Native execution/binary/source provenance. No actual CPP, checkpoint/tokenizer, quantized-family, GPU or performance claim.'}
        (args.output/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    finally:reader.close()

if __name__=='__main__':main()
