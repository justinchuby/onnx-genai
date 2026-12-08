"""Verify frozen A/B provenance and predeclared controls before attribution."""
from pathlib import Path
import gzip, hashlib, json, statistics, tarfile
ROOT=Path(__file__).resolve().parent
median=statistics.median
RAW={}
if (ROOT/'raw-data.tar.gz').exists():
    with tarfile.open(ROOT/'raw-data.tar.gz') as archive:
        RAW={m.name:archive.extractfile(m).read() for m in archive if m.isfile()}
    manifest=json.loads((ROOT/'raw-manifest.json').read_text())
    assert set(RAW)==set(manifest)
    for name,data in RAW.items():
        assert len(data)==manifest[name]['bytes'] and hashlib.sha256(data).hexdigest()==manifest[name]['sha256']
def load(name):
    path=ROOT/name
    data=path.read_bytes() if path.exists() else RAW[name]
    return json.loads(gzip.decompress(data) if name.endswith('.gz') else data)
r=load('receipt.json')
assert len(r['runs'])==80 and all(x['returncode']==0 for x in r['runs'])
assert hashlib.sha256((ROOT/'PROTOCOL.md').read_bytes()).hexdigest()==r['protocol_sha256']
assert hashlib.sha256((ROOT/'runner.py').read_bytes()).hexdigest()==r['runner_sha256']
base=json.loads((ROOT.parents[1]/'validation/complete-expert-calibration-20261208/receipt.json').read_text())
candidate=load('candidate-build.json')
assert base['compiler_artifact']['fresh'] is False and candidate['artifact']['fresh'] is False
assert base['binary_sha256']==r['binary_sha256']['baseline']
assert candidate['binary_sha256']==r['binary_sha256']['candidate']
assert base['binary_sha256']!=candidate['binary_sha256']
assert base['benchmark_source_sha256']==candidate['benchmark_source_sha256']
assert base['plugin_sha256']==r['plugin_sha256']
records={}; models={}; banks=None; qualification={}
for item in r['runs']:
    label=item['label']; value=load(label+'.json')
    assert value['status']=='passed' and value['eligible_experts']==[0,1,2]
    assert value['rows']==item['rows'] and value['hidden']==value['intermediate']==512
    assert value['placement']==('cached' if item['cached'] else 'estimated_costs')
    assert value['arm']==item['arm'] and value['eligible_rows']==2*item['rows']
    assert value['variant_changes']=='X only; router fixed within each runtime route'
    assert value['route_populations'][0]==value['route_populations'][1]
    assert len(value['setup'])==1
    setup=value['setup'][0]
    models.setdefault(item['rows'],setup['serialized_model_sha256'])
    assert models[item['rows']]==setup['serialized_model_sha256']
    if banks is None:banks=setup['bank_manifest']
    assert setup['bank_manifest']==banks and len(banks)==6
    if item['qualification']:
        assert not value['samples'] and not value['transition_samples']
        q=value['qualification_runs']; assert len(q)==23
        fragments=[]
        for run in q:
            decisions=run['group_decisions']; assert len(decisions)==3
            assert {d['expert'] for d in decisions}=={0,1,2}
            assert all(d['target']==(item['arm']=='mlx') for d in decisions)
            fragments.append(sum(n for key,n in run['fragment_histogram'].items() if 'target=true' in key))
        native=load(label+'.native.trace.json')
        events=native.get('traceEvents',[]) if isinstance(native,dict) else native
        calls=sum(e.get('name')=='mlx.compute_path' for e in events)
        assert calls==sum(fragments)
        expected=0 if item['arm']=='cpu' else (5 if item['build']=='baseline' and item['rows']==64 else 3)
        assert set(fragments)=={expected}
        qualification[label]={'runs':len(q),'target_fragments_per_run':expected,'native_compute_calls':calls}
        continue
    samples=value['samples']; assert len(samples)==60 and not value['qualification_runs']
    for index in range(20):
        triple=samples[index*3:index*3+3]
        assert [x['variant'] for x in triple]==[0,1,0]
        assert all(x['phase']=='warm_aba' and x['iteration']==index for x in triple)
    metrics={}
    for clock in ['wall_ns','process_cpu_ns']:
        values=[int(x[clock]) for x in samples]; assert min(values)>0
        first,last=median(values[::3]),median(values[2::3])
        metrics[clock]={'median':median(values),'range':[min(values),max(values)],'repeat_ratio':max(first,last)/min(first,last),'repeat_delta':abs(first-last)}
    snapshots={x['phase']:x['resources'] for x in value['resource_snapshots']}
    first=snapshots['first_current_session_run']; last=snapshots['after_warm_samples']
    assert first['issuer_calls']==last['issuer_calls']==3
    assert first['workspace_allocations']==last['workspace_allocations']
    assert len(first['workspace_allocations'])==1
    host=load(label+'.host.json.gz')
    records[label]={'build':item['build'],'rows':item['rows'],'arm':item['arm'],'cached':item['cached'],'metrics':metrics,
                    'workspace_physical_bytes':first['workspace_allocations'][0]['physical_bytes'],'workspace_issuer_calls':first['issuer_calls'],'warmup_wall_ns':sum(int(x['wall_ns']) for x in value['transition_samples'] if x['phase']=='postprime_warmup_aba'),
                    'gpu_before':host['before']['agx_device_utilization_pct'],
                    'foreign':any(p['known_build_or_inference'] for side in ['before','after'] for p in host[side]['processes'])}
assert len(records)==64
positions=['baseline','candidate','candidate','baseline','candidate','baseline','baseline','candidate']
def pair(rows,arm,cached,clock):
    differences=[]; relatives=[]
    suffix='cached' if cached else 'cost'
    for first in range(0,8,2):
        ids=[first,first+1]
        b=next(i for i in ids if positions[i]=='baseline');c=next(i for i in ids if positions[i]=='candidate')
        x=records[f'p{b}-baseline-r{rows}-{arm}-{suffix}']['metrics'][clock]['median']
        y=records[f'p{c}-candidate-r{rows}-{arm}-{suffix}']['metrics'][clock]['median']
        differences.append(x-y); relatives.append(abs(x-y)/x)
    return differences,relatives
summaries={}; shared_control=True
for cached in [False,True]:
    for clock in ['wall_ns','process_cpu_ns']:
        _,relative=pair(8,'mlx',cached,clock)
        shared_control &= max(relative)<=.10
for rows in [8,64]:
    selected=[v for v in records.values() if v['rows']==rows]
    control=[]
    for build in ['baseline','candidate']:
        for cached in [False,True]:
            for clock in ['wall_ns','process_cpu_ns']:
                values=[v['metrics'][clock]['median'] for v in selected if v['build']==build and v['arm']=='cpu' and v['cached']==cached]
                assert len(values)==4
                control.append((max(values)-min(values))/median(values))
    gates={'cpu_spread':max(control)<=.10,'repeat':all(v['metrics'][clock]['repeat_ratio']<=1.05 for v in selected for clock in ['wall_ns','process_cpu_ns']),
           'warmup':all(v['warmup_wall_ns']>=200_000_000 for v in selected),'foreign':not any(v['foreign'] for v in selected),
           'gpu_before':all(isinstance(v['gpu_before'],(int,float)) and v['gpu_before']<=5 for v in selected),'unchanged_8row_gpu_control':shared_control}
    gates['eight_row_control_gates'] = True if rows == 8 else all(summaries['8']['gates'].values())
    arms={}; contrasts={}
    for arm in ['cpu','mlx']:
        for cached in [False,True]:
            for clock in ['wall_ns','process_cpu_ns']:
                for build in ['baseline','candidate']:
                    values=[v['metrics'][clock]['median'] for v in selected if v['build']==build and v['arm']==arm and v['cached']==cached]
                    arms[f'{build}-{arm}-cached={cached}-{clock}']={'median':median(values),'range':[min(values),max(values)]}
    for cached in [False,True]:
        for clock in ['wall_ns','process_cpu_ns']:
            difference,_=pair(rows,'mlx',cached,clock)
            spreads=[arms[f'{build}-mlx-cached={cached}-{clock}']['range'][1]-arms[f'{build}-mlx-cached={cached}-{clock}']['range'][0] for build in ['baseline','candidate']]
            noise=max(v['metrics'][clock]['repeat_delta'] for v in selected if v['arm']=='mlx' and v['cached']==cached)
            same_sign=all(d>0 for d in difference) or all(d<0 for d in difference)
            attributable=all(gates.values()) and same_sign and abs(median(difference))>max(*spreads,noise)
            contrasts[f'cached={cached}-{clock}']={'paired_baseline_minus_candidate':difference,'median':median(difference),'own_spread':spreads,'repeat_noise':noise,'verdict':'attributable_for_fixture' if attributable else ('unqualified' if not all(gates.values()) else 'unresolved')}
    summaries[str(rows)]={'gates':gates,'cpu_spread_max':max(control),'arms':arms,'contrasts':contrasts}
result={'qualification':qualification,'processes':records,'summary':summaries,'scope':'same-harness two-build synchronous fixture comparison; no model/residency/overlap/CUDA claim'}
(ROOT/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
for rows,data in summaries.items():
    print('rows',rows,'gates',data['gates'],'verdicts',{key:v['verdict'] for key,v in data['contrasts'].items()})
