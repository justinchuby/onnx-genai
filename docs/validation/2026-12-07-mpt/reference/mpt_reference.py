"""Original-GGUF MPT independent reference; optional Native observations, exact I32 history."""
from pathlib import Path
import argparse,inspect,json
import numpy as np
from mpt_reference_core import Source
from mpt_reference_io import tiny,digest,source_bytes
F=np.float32

def compare(value,reference,context):
    assert value.shape==reference.shape,(context,value.shape,reference.shape)
    assert value.dtype==reference.dtype,(context,value.dtype,reference.dtype)
    assert np.isfinite(value).all() and np.isfinite(reference).all(),context
    if reference.dtype==np.int32:
        assert np.array_equal(value,reference),('exact original position history differs',context,value.tolist(),reference.tolist())
        return {'comparison':'exact Int32','values':int(value.size),'max_abs':0.0}
    assert reference.dtype==np.float32,reference.dtype
    delta=np.abs(value-reference);allowed=F(.00015)*(F(1)+np.abs(reference))
    assert np.all(delta<=allowed),('fixed F32 tolerance exceeded',context,float(np.max(delta)),int(np.count_nonzero(delta>allowed)))
    return {'comparison':'fixed Float32 tolerance','values':int(value.size),'max_abs':float(np.max(delta)) if delta.size else 0.0}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);ap.add_argument('--gguf',required=True,type=Path);ap.add_argument('--cohort',required=True);ap.add_argument('--native',type=Path);a=ap.parse_args()
    own=Path(__file__).resolve();files=[own,own.with_name('mpt_reference_core.py'),own.with_name('mpt_reference_io.py'),own.with_name('sources.json'),own.with_name('matrix.json')]
    assert Path(inspect.getfile(Source)).resolve()==own.with_name('mpt_reference_core.py'), 'Use the exact adjacent original-source reference core'
    helper_raw={p:tiny(p) for p in files};matrix=json.loads(helper_raw[own.with_name('matrix.json')]);pins=json.loads(helper_raw[own.with_name('sources.json')]);assert a.cohort in matrix['cohorts'];case=matrix['cohorts'][a.cohort]
    assert matrix['status']=='sealed independent originalMPT reference protocol', 'Freeze authored source contract and applicable finite controls before source/Native observations'
    assert len(matrix['producer_contract_sha256'])==64 and all(c in '0123456789abcdef' for c in matrix['producer_contract_sha256'])
    assert matrix['required_controls'].get(a.cohort), 'Each source needs explicitly selected meaningful controls before execution'
    assert pins['producer_contract']['sha256']==matrix['producer_contract_sha256'], 'Use the exact frozen authored source protocol'
    pinned={Path(r['path']):tiny(r['path']) for r in pins.values()}
    for r in pins.values(): assert digest(pinned[Path(r['path'])])==r['sha256']
    from mobius.integrations.gguf._reader import GGUFModel
    assert digest(tiny(inspect.getfile(GGUFModel)))==pins['gguf_reader']['sha256']
    raw=tiny(a.gguf);obs_raw=tiny(a.native) if a.native else None;obs=json.loads(obs_raw) if obs_raw else None
    if a.native is not None:
        assert isinstance(obs,dict) and obs, ('Native observations must be a nonempty object; never downgrade supplied malformed observations to source-only mode',str(a.native),type(obs).__name__)
    reader=GGUFModel(a.gguf)
    try:
        assert source_bytes(reader,a.gguf)==raw;source=Source(reader)
        for key,value in [('hidden',source.h),('query_heads',source.q),('kv_heads',source.kv),('head_width',source.d),('intermediate',source.i),('layers',source.layers),('vocab',source.v),('context',source.context),('learned_positions',source.learned),('tied',source.tied),('source_max_alibi_bias',float(source.max_bias)),('effective_clamp',float(source.clip))]: assert case[key]==value,(key,case[key],value)
        assert reader.metadata.get('mpt.attention.clamp_kqv')==case['source_clamp'],('raw optional clamp fact',a.cohort,reader.metadata.get('mpt.attention.clamp_kqv'),case['source_clamp'])
        assert source.eps==F(case['epsilon']),('actual source epsilon',a.cohort,float(source.eps),case['epsilon'])
        actual_facts={k[4:] for k in reader.metadata if k.startswith('mpt.')}
        assert actual_facts==set(case['metadata_suffixes']),('actual authored metadata inventory',a.cohort,sorted(actual_facts),case['metadata_suffixes'])
        assert source.has('output_norm.bias')==case['norm_bias'],('original final norm bias',a.cohort)
        for layer in range(source.layers):
            stem=f'blk.{layer}'
            assert source.has(stem+'.attn_qkv.bias')==case['qkv_bias'],('original QKV bias',a.cohort,layer)
            for role in ('attn_output','ffn_up','ffn_down'):
                assert source.has(stem+'.'+role+'.bias')==case['other_projection_bias'],('original projection bias',a.cohort,layer,role)
            for role in ('attn_norm','ffn_norm'):
                assert source.has(stem+'.'+role+'.bias')==case['norm_bias'],('original normalization bias',a.cohort,layer,role)
        if obs:
            assert obs['source_sha256']==digest(raw) and obs['source_bytes']==len(raw)
            assert obs['ids']==matrix['ids'] and obs['positions']==matrix['positions'] and all(type(x)is int for x in obs['ids']+obs['positions'])
            assert obs['HF_scope']==matrix['native_HF_scope']
            assert all(type(x['inputs_embeds'])is bool and all(type(n)is int and n>0 for n in x['chunks']) for x in obs['suites'])
            assert [{'chunks':s['chunks'],'inputs_embeds':s['inputs_embeds']} for s in obs['suites']]==matrix['suites']
            assert obs['cache_source_ordinals']==list(range(source.layers))
        self_records=[];native_records=[];controls={}
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            full=source.run([matrix['ids']],[matrix['positions']])[0]
            for suite_index,suite in enumerate(matrix['suites']):
                ids=[];positions=[];end=0
                for n in suite['chunks']:
                    ids.append(matrix['ids'][end:end+n]);positions.append(matrix['positions'][end:end+n]);end+=n
                assert end==len(matrix['ids']);expected=source.run(ids,positions);end=0
                if obs: assert len(obs['suites'][suite_index]['steps'])==len(expected)
                for step,(n,result) in enumerate(zip(suite['chunks'],expected,strict=True)):
                    end+=n;start=end-n;prefix=source.run([matrix['ids'][:end]],[matrix['positions'][:end]])[0]
                    assert set(result)==set(matrix['outputs'])
                    for name,reference in result.items():
                        context=(a.cohort,suite['chunks'],suite['inputs_embeds'],step,name)
                        for origin,target in [('whole_prefix',prefix[name]),('whole_sequence',full[name])]:
                            if name in ('logits','last_hidden_state'): target=target[:,start:end]
                            elif name=='present_position_history': target=target[:,:end]
                            else: target=target[:,:,:end]
                            self_records.append({'suite':suite_index,'step':step,'name':name,'reference':origin,**compare(reference,target,context+(origin,))})
                        if obs:
                            item=obs['suites'][suite_index]['steps'][step][name]
                            dtype=np.int32 if name=='present_position_history' else np.float32
                            context=context+(str(a.native),)
                            assert type(item['dtype']) is int and item['dtype']==(6 if dtype==np.int32 else 1),('Native dtype',context,item['dtype'])
                            assert isinstance(item['shape'],list) and all(type(d)is int and d>=0 for d in item['shape']),('Native shape',context,item['shape'])
                            payload=item['values']
                            assert isinstance(payload,list),('Native payload must be a flat list',context,type(payload).__name__)
                            if dtype==np.int32:
                                assert all(type(x)is int and -(1<<31)<=x<(1<<31) for x in payload),('Native history requires exact in-range Int32 values',context)
                            else:
                                assert all(type(x) in (int,float) for x in payload),('Native Float32 values must be flat numeric values, excluding booleans/strings',context)
                            try:
                                actual=np.asarray(payload,dtype=dtype).reshape(item['shape'])
                            except (ValueError,TypeError,OverflowError,FloatingPointError) as error:
                                raise AssertionError(('malformed Native array',context,'shape',item['shape'],'value_count',len(payload),'error',str(error))) from error
                            native_records.append({'suite':suite_index,'step':step,'name':name,**compare(actual,reference,context)})
                    if obs: assert set(obs['suites'][suite_index]['steps'][step])==set(result)
            chunks=[matrix['ids'][:2],matrix['ids'][2:3],matrix['ids'][3:5],matrix['ids'][5:]]
            positions=[matrix['positions'][:2],matrix['positions'][2:3],matrix['positions'][3:5],matrix['positions'][5:]]
            correct=source.run(chunks,positions)
            for name in matrix.get('required_controls',{}).get(a.cohort,[]):
                wrong=source.run(chunks,positions,control=name);selected=['logits']
                deltas=[np.abs(wrong[-1][k]-correct[-1][k]) for k in selected]
                assert any(np.any(d>F(.00015)*(F(1)+np.abs(correct[-1][k]))) for k,d in zip(selected,deltas,strict=True)),('weak control; no tolerance relaxation',a.cohort,name)
                controls[name]={'status':'finite-distinguished-at-fixed-tolerance','compared_outputs':selected,'max_abs':max(float(d.max()) for d in deltas)}
        assert len(self_records)==2*case['planned_arrays'] and (not obs or len(native_records)==case['planned_arrays'])
        assert source_bytes(reader,a.gguf)==raw
        for p,b in helper_raw.items(): assert tiny(p)==b
        for p,b in pinned.items(): assert tiny(p)==b
        if a.native: assert tiny(a.native)==obs_raw
        assert tiny(a.gguf)==raw and not a.output.exists();a.output.mkdir()
        assert sum(x['comparison']=='fixed Float32 tolerance' for x in native_records)==(case['planned_float_arrays'] if obs else 0)
        assert sum(x['comparison']=='exact Int32' for x in native_records)==(case['planned_exact_I32_history_arrays'] if obs else 0)
        report={'producer_contract_sha256':matrix['producer_contract_sha256'],'native_float_array_count':case['planned_float_arrays'] if obs else 0,'native_exact_history_array_count':case['planned_exact_I32_history_arrays'] if obs else 0,'status':'passed independent original-GGUF MPT Native comparisons and source selfchecks' if obs else 'passed source-only independent MPT selfchecks; no Native acceptance','cohort':a.cohort,'source_sha256':digest(raw),'source_bytes':len(raw),'native_sha256':digest(obs_raw) if obs else None,'helpers':{p.name:digest(b) for p,b in helper_raw.items()},'source_self_comparisons':self_records,'native':native_records,'native_array_count':len(native_records),'wrong_controls':controls,'actual_HF_arrays':0,'fixed_float_tolerance':{'atol':.00015,'rtol':.00015},'position_history_comparison':'exact Int32 shape/values','scope':matrix['scope']}
        (a.output/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    finally: reader.close()

if __name__=='__main__': main()
