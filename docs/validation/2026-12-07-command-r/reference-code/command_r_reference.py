"""Independent original command-r GGUF NumPy arithmetic; no Native expected values.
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

from command_r_reference_core import Source

def main():
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);ap.add_argument('--gguf',type=Path,required=True);ap.add_argument('--native',type=Path,required=True);ap.add_argument('--cohort',required=True);args=ap.parse_args()
    own=Path(__file__).resolve();helper_paths=[own,own.with_name('command_r_reference_core.py'),own.with_name('matrix.json'),own.with_name('sources.json')];helper_raw={p:tiny(p) for p in helper_paths};matrix=json.loads(helper_raw[own.with_name('matrix.json')]);pins=json.loads(helper_raw[own.with_name('sources.json')]);assert args.cohort in matrix['cohorts'];assert len(matrix['producer_contract_sha256'])==64 and all(c in '0123456789abcdef' for c in matrix['producer_contract_sha256']), 'Freeze exact source contract before observations are produced'
    assert Path(inspect.getfile(Source)).resolve()==own.with_name('command_r_reference_core.py') and digest(tiny(Path(inspect.getfile(Source))))==digest(helper_raw[own.with_name('command_r_reference_core.py')])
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
        assert (source.fused,source.bias,True,float(source.factor))==(case['fused_qkv'],case['qkv_bias'],True,float(case['factor'])),('actual source roles/scaling',args.cohort)
        assert (source.r,source.qk_norm,float(source.scale_fact),float(source.gain))==(case['rotary_width'],case['qk_norm_pair'],float(case['source_logit_scale']),float(case['effective_logits_gain'])),('actual source norm/rotary/gain facts',args.cohort,source.r,source.qk_norm,float(source.scale_fact),float(source.gain))
        assert source.eps==F(1e-5) and source.base==F(10000) and source.context==19
        assert reader.metadata.get('command-r.rope.scaling.type')==case['rope_scaling_type'], ('actual explicit rotary scaling kind',args.cohort,reader.metadata.get('command-r.rope.scaling.type'),case['rope_scaling_type'])
        assert {key[10:] for key in reader.metadata if key.startswith('command-r.')}==set(case['metadata_suffixes']),('authored metadata inventory',args.cohort,sorted(key for key in reader.metadata if key.startswith('command-r.')))
        assert obs['cache_source_ordinals']==list(range(source.layers)), ('actual cache source ordinals',args.cohort,obs['cache_source_ordinals'],source.layers)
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
                    assert set(actual)==set(target) and len(target)==2+2*source.layers
                    for name,item in actual.items():
                        context=(args.cohort,suite['chunks'],suite['inputs_embeds'],step,name)
                        assert type(item['dtype']) is int and item['dtype']==1 and all(type(dim) is int and dim>=0 for dim in item['shape']), ('Native dtype/shape declaration invalid',context,item['dtype'],item['shape'])
                        try:value=np.asarray(item['values'],np.float32).reshape(item['shape'])
                        except (ValueError,TypeError,OverflowError) as error:
                            raise AssertionError(('malformed Native array payload',context,item['shape'],len(item['values']),str(error))) from error
                        reference=target[name]
                        assert value.shape==reference.shape and value.dtype==reference.dtype==np.float32 and np.isfinite(value).all() and np.isfinite(reference).all(), ('Native/reference shape/dtype/finite mismatch',context,value.shape,reference.shape,str(value.dtype),str(reference.dtype),bool(np.isfinite(value).all()),bool(np.isfinite(reference).all()))
                        delta=np.abs(value-reference);allowed=F(.00015)*(F(1)+np.abs(reference))
                        if not np.all(delta<=allowed):
                            index=int(np.argmax((delta-allowed).reshape(-1)))
                            raise AssertionError(('Native/reference fixed-tolerance mismatch',context,'max_abs',float(np.max(delta)),'failing_flat_index',index,'actual',float(value.reshape(-1)[index]),'reference',float(reference.reshape(-1)[index]),'allowed_at_index',float(allowed.reshape(-1)[index]),'atol',.00015,'rtol',.00015))
                        records.append({'chunks':suite['chunks'],'inputs_embeds':suite['inputs_embeds'],'step':step,'name':name,'values':int(value.size),'max_abs':float(np.max(delta)) if delta.size else 0.})
            chunks,positions=[[1,3],[2],[5,4],[2]],[[0,2],[4],[6,8],[10]];correct=source.run(chunks,positions);whole=source.run([obs['ids']],[obs['positions']])[0]
            for name in whole:
                value=np.concatenate([step[name] for step in correct],axis=1) if name in ('last_hidden_state','logits') else correct[-1][name]
                assert np.all(np.abs(value-whole[name])<=F(.00015)*(F(1)+np.abs(whole[name]))),('independent partition',name)
            controls={}
            for name in matrix['required_controls'][args.cohort]:
                wrong=source.run(chunks,positions,control=name);assert all(np.isfinite(a).all() for output in wrong for a in output.values())
                selected=[f'present.{layer}.key' for layer in range(source.layers)] if name in matrix['key_cache_controls'] else ['logits']
                deltas=[np.abs(wrong[-1][key]-correct[-1][key]) for key in selected]
                distinguished=any(np.any(delta>F(.00015)*(F(1)+np.abs(correct[-1][key]))) for key,delta in zip(selected,deltas,strict=True))
                assert distinguished,('weak finite control; never relax tolerance',args.cohort,name,selected)
                if name in ('zero_scale_not_identity','ignore_logit_scale'):
                    assert all(np.array_equal(a[key],b[key]) for a,b in zip(wrong,correct,strict=True) for key in a if key!='logits'),('logit gain altered hidden/cache',args.cohort,name)
                controls[name]={'status':'finite-distinguished-at-fixed-Native-tolerance','max_abs':max(float(np.max(delta)) for delta in deltas),'compared_outputs':selected}
        assert len(records)==17*(2+2*source.layers)==case['planned_arrays'] and source_bytes(reader,args.gguf)==raw and tiny(args.gguf)==raw and tiny(args.native)==native_raw
        assert all(tiny(p)==b for p,b in helper_raw.items()) and all(tiny(p)==b for p,b in primary_raw.items())
        args.output.mkdir(parents=True,exist_ok=False)
        report={'status':'passed supplied Native observations versus independent original-source NumPy','cohort':args.cohort,'source_sha256':digest(raw),'source_bytes':len(raw),'native_sha256':digest(native_raw),'reader_source_identity':list(reader.source_identity),'native_array_count':len(records),'native':records,'wrong_controls':controls,'actual_hf_array_count':0,'direct_native_hf_array_count':0,'actual_hf':{'status':'not_applicable','array_count':0,'reason':matrix['HF_scope']},'geometry':{'hidden':source.h,'query_heads':source.q,'kv_heads':source.kv,'head_width':source.d,'intermediate':source.i,'layers':source.layers,'vocab':source.v,'source_context':source.context,'frequency_scale':float(source.factor),'rotary_width':source.r,'qk_norm_pair':source.qk_norm,'source_logit_scale':float(source.scale_fact),'effective_logits_gain':float(source.gain),'canonical_fused_qkv':source.fused,'qkv_bias':source.bias,'tied_output':True,'cache_source_ordinals':list(range(source.layers))},'helpers':{p.name:digest(b) for p,b in helper_raw.items()},'pins_sha256':digest(helper_raw[own.with_name('sources.json')]),'scope':'Authored original F32 command-r only; complete final hidden/logits/all-layer K/V, cached and InputsEmbeds. Original scale-only centered norms and per-head gamma; shared parallel SwiGLU; original tied table and logit-only gain; partial/full adjacent RoPE once; physical cache chronology; actual HF custom-source compatibility unverified/N/A0. Producing gate supplies actual Native execution/binary/source provenance. No actual CPP, checkpoint/tokenizer, quantized-family, GPU or performance claim.'}
        (args.output/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    finally:reader.close()

if __name__=='__main__':main()
