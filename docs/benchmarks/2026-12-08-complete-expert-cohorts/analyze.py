"""Apply the predeclared gates; retain unqualified cases instead of selecting runs."""
from pathlib import Path
import gzip
import hashlib
import json
import statistics
import tarfile

ROOT = Path(__file__).resolve().parent

RAW = {}
if (ROOT / 'raw-data.tar.gz').exists():
    with tarfile.open(ROOT / 'raw-data.tar.gz', 'r:gz') as archive:
        RAW = {member.name: archive.extractfile(member).read() for member in archive if member.isfile()}
    manifest = json.loads((ROOT / 'raw-manifest.json').read_text())
    assert set(RAW) == set(manifest)
    for name, payload in RAW.items():
        assert len(payload) == manifest[name]['bytes']
        assert hashlib.sha256(payload).hexdigest() == manifest[name]['sha256']


def load(name):
    path = ROOT / name
    payload = path.read_bytes() if path.exists() else RAW[name]
    if name.endswith('.gz'):
        payload = gzip.decompress(payload)
    return json.loads(payload)

median = statistics.median
receipt = json.loads((ROOT / 'receipt.json').read_text())
assert hashlib.sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest() == receipt['protocol_sha256']
assert hashlib.sha256((ROOT / 'runner.py').read_bytes()).hexdigest() == receipt['runner_sha256']
parent = json.loads((ROOT.parents[1] / 'validation/complete-expert-calibration-20261208/receipt.json').read_text())
assert parent['binary_sha256'] == receipt['binary_sha256']
assert parent['plugin_sha256'] == receipt['plugin_sha256']
assert parent['compiler_artifact']['fresh'] is False
assert len(receipt['runs']) == 72
assert all(run['returncode'] == 0 for run in receipt['runs'])
records = {}
models = {}
banks = None
for run in receipt['runs']:
    label = run['label']
    value = load(label + '.json')
    assert value['status'] == 'passed'
    assert value['placement'] == ('cached' if run['cached'] else 'estimated_costs')
    assert value['rows'] == run['rows'] and value['hidden'] == value['intermediate'] == 512
    assert value['arm'] == run['arm']
    assert value['eligible_experts'] == [0,1,2]
    assert value['eligible_rows'] == 2 * run['rows']
    assert value['variant_changes'] == 'X only; router fixed within each runtime route'
    assert value['route_populations'][0] == value['route_populations'][1]
    assert len(value['setup']) == 1
    setup = value['setup'][0]
    models.setdefault(run['rows'], setup['serialized_model_sha256'])
    assert models[run['rows']] == setup['serialized_model_sha256']
    if banks is None:
        banks = setup['bank_manifest']
    assert setup['bank_manifest'] == banks
    assert len(banks) == 6
    if run['cached']:
        assert value['declared_cache_bytes'] == 8 * 1024 * 1024
        assert value['effective_cache_bytes'] == (8 * 1024 * 1024 if run['arm'] == 'mlx' else 1)

    host = load(label + '.host.json.gz')
    if run['qualification']:
        assert not value['samples'] and not value['transition_samples']
        assert len(value['qualification_runs']) == 32
        for qualified in value['qualification_runs']:
            decisions = qualified['group_decisions']
            assert len(decisions) == 3
            for decision in decisions:
                assert decision['policy'] == ('cached_miss_share' if run['cached'] else 'estimated_costs')
                assert decision['target'] == (run['arm'] == 'mlx')
        assert load(label + '.trace.json')
        assert load(label + '.native.trace.json')
        continue
    assert len(value['samples']) == 60 and not value['qualification_runs']
    assert all(sample['phase'] == 'warm_aba' for sample in value['samples'])
    samples = value['samples']
    for index in range(20):
        triple = samples[index*3:index*3+3]
        assert [s['variant'] for s in triple] == [0, 1, 0]
        assert all(s['iteration'] == index for s in triple)
    metrics = {}
    for clock in ['wall_ns', 'process_cpu_ns']:
        values = [int(sample[clock]) for sample in samples]
        assert all(v > 0 for v in values)
        first, last = median(values[::3]), median(values[2::3])
        metrics[clock] = {'median': median(values), 'sample_range': [min(values), max(values)],
                          'repeat_first': first, 'repeat_last': last,
                          'repeat_ratio': max(first,last)/min(first,last),
                          'repeat_delta': abs(first-last)}
    before, after = host['before'], host['after']
    gauges = [before['agx_device_utilization_pct'], after['agx_device_utilization_pct']]
    records[label] = {'rows': run['rows'], 'arm': run['arm'], 'cached': run['cached'],
                      'metrics': metrics, 'agx_before_after': gauges,
                      'foreign_build_or_inference': any(p['known_build_or_inference'] for s in [before,after] for p in s['processes'])}
assert len(records) == 64
summary = {}
for rows in [8,64]:
    group = {label: record for label,record in records.items() if record['rows'] == rows}
    assert len(group) == 32
    control = {}
    for clock in ['wall_ns','process_cpu_ns']:
        for cached in [False,True]:
            values = [r['metrics'][clock]['median'] for r in group.values() if r['arm']=='cpu' and r['cached']==cached]
            assert len(values) == 8
            control[f'{clock}-cached={cached}'] = {'range': [min(values),max(values)],
                'median': median(values), 'spread_ratio': (max(values)-min(values))/median(values)}
    gates = {'cpu_control_spread': all(v['spread_ratio'] <= .10 for v in control.values()),
             'repetition_agreement': all(r['metrics'][clock]['repeat_ratio'] <= 1.05 for r in group.values() for clock in ['wall_ns','process_cpu_ns']),
             'no_observed_foreign_build_or_inference': not any(r['foreign_build_or_inference'] for r in group.values()),
             'reported_gpu_before': all(isinstance(r['agx_before_after'][0],(int,float)) and r['agx_before_after'][0] <= 5 for r in group.values())}
    contrasts = {}
    arms = {}
    for clock in ['wall_ns','process_cpu_ns']:
        for arm in ['cpu','mlx']:
            for cached in [False,True]:
                values=[r['metrics'][clock]['median'] for r in group.values() if r['arm']==arm and r['cached']==cached]
                arms[f'{arm}-cached={cached}-{clock}']={'median':median(values),'range':[min(values),max(values)]}
        differences=[]
        for position in range(8):
            cost=group[f'p{position}-r{rows}-mlx-cost']['metrics'][clock]['median']
            cached=group[f'p{position}-r{rows}-mlx-cached']['metrics'][clock]['median']
            differences.append(cost-cached)
        spreads=[max(r['metrics'][clock]['median'] for r in group.values() if r['arm']=='mlx' and r['cached']==c)-min(r['metrics'][clock]['median'] for r in group.values() if r['arm']=='mlx' and r['cached']==c) for c in [False,True]]
        repeat=max(r['metrics'][clock]['repeat_delta'] for r in group.values() if r['arm']=='mlx')
        consistent=all(d>0 for d in differences) or all(d<0 for d in differences)
        attributable=all(gates.values()) and consistent and abs(median(differences))>max(*spreads,repeat)
        contrasts[clock]={'paired_cost_minus_cached':differences,'median':median(differences),
                           'own_arm_spread':spreads,'repeat_noise':repeat,
                           'interpretation':'attributable_for_fixture' if attributable else ('unqualified' if not all(gates.values()) else 'unresolved')}
    summary[str(rows)]={'gates':gates,'controls':control,'arms':arms,'contrasts':contrasts}
result={'scope':'shared-host synchronous fixture diagnostic; no full-model, GPU-kernel-time, residency or policy conclusion','processes':records,'summary':summary}
(ROOT/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
for rows,data in summary.items():
    print('rows',rows,'gates',data['gates'],'interpretation',{clock:v['interpretation'] for clock,v in data['contrasts'].items()})
