"""Inspect real compiled partitions and compare every short-run vocabulary value."""
import argparse
import array
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('cohort', type=Path)
args = parser.parse_args()
root = args.cohort
plans = {phase: json.loads((root / phase / 'checkpoint.plan.json').read_text()) for phase in ['plan', 'cpu', 'plugin']}
for field in ['operators', 'plugin_partitions', 'planned_prompt_ids', 'context_ceiling']:
    assert plans['plan'][field] == plans['plugin'][field], field
plan = plans['plugin']
source_ops = collections.Counter(node['domain'] + '::' + node['op'] for part in plan['plugin_partitions'] for node in part['nodes'])
assert source_ops['::GroupedMatMul'] == 120
assert len(plan['plugin_partitions']) == 3
rows = {}
for phase in ['cpu', 'plugin']:
    rows[phase] = [json.loads(line) for line in (root / phase / 'stdout.jsonl').read_text().splitlines() if line.startswith('{') and json.loads(line).get('phase') in ['prefill', 'decode']]
    assert [(row['run'], row['step']) for row in rows[phase]] == [(0, 0), (0, 1), (1, 0), (1, 1)]
comparisons = []
for cpu, plugin in zip(rows['cpu'], rows['plugin']):
    for field in ['run', 'step', 'past', 'input_tokens', 'vocab', 'greedy', 'warmup', 'phase']:
        assert cpu[field] == plugin[field], (field, cpu[field], plugin[field])
    vectors = []
    hashes = []
    for phase, row in [('cpu', cpu), ('plugin', plugin)]:
        raw = (root / phase / Path(row['logits']).name).read_bytes()
        values = array.array('f')
        values.frombytes(raw)
        if sys.byteorder != 'little':
            values.byteswap()
        assert len(values) == row['vocab'] == 248320
        assert all(math.isfinite(value) for value in values)
        assert any(abs(value) > 1e-3 for value in values)
        assert max(range(len(values)), key=lambda index: (values[index], index)) == row['greedy']
        vectors.append(values)
        hashes.append(hashlib.sha256(raw).hexdigest())
    a, b = vectors
    error = max(abs(x-y) for x, y in zip(a, b))
    bad = sum(abs(x-y) > 0.0002 * (1 + abs(x)) for x, y in zip(a, b))
    assert bad == 0, (cpu['run'], cpu['step'], error, bad)
    comparisons.append({'run': cpu['run'], 'step': cpu['step'], 'past': cpu['past'], 'width': len(a), 'greedy': cpu['greedy'], 'max_abs_error': error, 'outside_tolerance': bad, 'cpu_sha256': hashes[0], 'plugin_sha256': hashes[1]})
trace = json.loads((root / 'plugin' / 'mlx.trace.json').read_text())
trace = trace['traceEvents'] if isinstance(trace, dict) else trace
regions = [event['args'] for event in trace if event['name'].startswith('mlx.region[')]
assert regions and all(region['decline'] == '' for region in regions)
imports = [event['args'] for event in trace if event['name'] == 'mlx.immutable_import']
unique_imports = {(row['source_identity'], row['view_offset'], row['bytes'], row['dtype'], tuple(row['shape'])) for row in imports}
assert len(unique_imports) == len(imports)
summaries = [event['args'] for event in trace if event['name'] == 'mlx.session_summary']
assert len(summaries) == 1
session = summaries[0]
assert session['claimed_nodes'] == 11664 and session['total_nodes'] == 11668
memory = {}
for phase in ['plan', 'cpu', 'plugin']:
    receipt = json.loads((root / phase / 'receipt.json').read_text())
    assert receipt['returncode'] == 0 and receipt['status'].startswith('completed')
    assert receipt['lock_inode'] == 366497966
    assert receipt['physical_memory_bytes'] == 32 << 30
    samples = receipt['samples']
    memory[phase] = {
        'minimum_free_percent': min(row['free_percent'] for row in samples),
        'pressure_level_samples': dict(collections.Counter(row['pressure_level'] for row in samples)),
        'maximum_observed_phys_footprint_bytes': max((row['process_usage'] or {}).get('ri_phys_footprint', 0) for row in samples),
        'maximum_observed_rss_bytes': max((row['process_usage'] or {}).get('ri_resident_size', 0) for row in samples),
    }
result = {
    'scope': 'current upstream MLX short teacher-forced full-model correctness and structural capture, not throughput or bounded residency',
    'comparisons': comparisons,
    'operators_outside_plugin': {key: value for key, value in plan['operators'].items() if not key.endswith('::NativePluginFused')},
    'claimed_source_ops': dict(source_ops),
    'partitions': [len(part['nodes']) for part in plan['plugin_partitions']],
    'region_cache_events': dict(collections.Counter(region['cache'] for region in regions)),
    'packed_region_events': sum(region.get('packed_nodes', 0) > 0 for region in regions),
    'packed_region_hit_events': sum(region.get('packed_nodes', 0) > 0 and region['cache'] == 'HIT' for region in regions),
    'packed_member_occurrences': sum(region.get('packed_nodes', 0) for region in regions),
    'successful_import_events': len(imports),
    'exact_unique_import_views': len(unique_imports),
    'reported_import_view_bytes': sum(row['bytes'] for row in imports),
    'session_summary': session,
    'memory_observations': memory,
}
assert result['packed_region_hit_events'] > 0
print(json.dumps(result, indent=2))
