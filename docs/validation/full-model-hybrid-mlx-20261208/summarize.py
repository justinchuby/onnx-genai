"""Recompute complete numerical and actual target-capture evidence."""
import array
import collections
import hashlib
import json
import math
from pathlib import Path
import sys


def summarize(root):
    receipts = {phase: json.loads((root / phase / 'receipt.json').read_text()) for phase in ['cpu', 'hybrid']}
    for receipt in receipts.values():
        assert receipt['returncode'] == 0 and receipt['status'].startswith('completed')
        assert len(receipt['verified_model_members']) == 3
        assert receipt['lock_inode'] == 366497966
        assert receipt['physical_memory_bytes'] == 32 << 30
        assert receipt['samples'] and all(s['pressure_level'] in [1, 2] and s['free_percent'] >= 8 for s in receipt['samples'])
        assert receipt['argv'][-5:] == [str(48 << 30), '32', '100', '200', '300']
    assert receipts['cpu']['verified_model_members'] == receipts['hybrid']['verified_model_members']
    assert receipts['cpu']['probe_sha256'] == receipts['hybrid']['probe_sha256']
    command = receipts['hybrid']['argv']
    start = command.index('--hybrid-experts')
    assert command[start+2:start+10] == ['mlx', 'metal', str(8 << 20), '0.5', '8', str(1536 << 20), str(128 << 20), str(512 << 20)]
    assert '--hybrid-graph' not in command
    assert ['--plugin-option', 'ep.mlx.cache_limit_bytes', '536870912'] == command[command.index('--plugin-option'):command.index('--plugin-option')+3]
    records = {phase: [json.loads(line) for line in (root / phase / 'stdout.jsonl').read_text().splitlines()] for phase in receipts}
    comparisons = []
    for phase in receipts:
        assert records[phase][0]['phase'] == 'load'
        assert len(records[phase]) == 5
        assert records[phase][0]['prompt_ids'] == [100, 200, 300]
        assert [records[phase][0][key] for key in ['warmups', 'runs', 'decode_steps']] == [1, 1, 1]
        for run in range(2):
            for step in range(2):
                row = next(r for r in records[phase] if r.get('run') == run and r.get('step') == step)
                assert row['warmup'] == (run == 0)
                assert row['past'] == 3 + step and row['input_tokens'] == (3 if step == 0 else 1)
    for run in range(2):
        for step in range(2):
            blobs = [(root / phase / f'checkpoint.run{run}.step{step}.f32').read_bytes() for phase in receipts]
            values = []
            for blob in blobs:
                vector = array.array('f')
                vector.frombytes(blob)
                assert vector.itemsize == 4
                if sys.byteorder != 'little':
                    vector.byteswap()
                assert vector and all(math.isfinite(x) for x in vector)
                values.append(vector)
            cpu, hybrid = values
            assert len(cpu) == len(hybrid)
            assert len(cpu) == next(r['vocab'] for r in records['cpu'] if r.get('run') == run and r.get('step') == step)
            outside = sum(abs(a-b) > 0.0002 * (1+abs(a)) for a, b in zip(cpu, hybrid))
            greedy = [max(range(len(v)), key=v.__getitem__) for v in values]
            assert outside == 0 and greedy[0] == greedy[1]
            comparisons.append({'run': run, 'step': step, 'width': len(cpu), 'max_abs_error': max(abs(a-b) for a, b in zip(cpu, hybrid)), 'outside_tolerance': outside, 'greedy': greedy[0], 'cpu_sha256': hashlib.sha256(blobs[0]).hexdigest(), 'hybrid_sha256': hashlib.sha256(blobs[1]).hexdigest()})
    plans = {phase: json.loads((root / phase / 'checkpoint.plan.json').read_text()) for phase in receipts}
    assert plans['cpu']['operators'] == plans['hybrid']['operators']
    assert all(plan['provider'] == 'native' for plan in plans.values())
    assert not plans['hybrid']['plugin_partitions']
    assert plans['hybrid']['operators']['pkg.nxrt._private::PackedGroupedMatMul'] == 120
    trace = json.loads((root / 'hybrid/mlx.trace.json').read_text())
    events = trace if isinstance(trace, list) else trace['traceEvents']
    computes = [e for e in events if e.get('name') == 'mlx.subgraph' and e.get('ph') == 'X']
    regions = [e['args'] for e in events if e.get('name') == 'mlx.region[general]']
    assert computes and len(computes) == len(regions)
    assert all(e['nodes'] == 3 and e['packed_nodes'] == 1 and not e['decline'] for e in regions)
    cache = dict(collections.Counter(e['cache'] for e in regions))
    assert cache.get('HIT', 0) > 0 and cache.get('MISS', 0) > 0
    imports = [e['args'] for e in events if e.get('name') == 'mlx.immutable_import']
    assert imports and all(e['bytes'] == 589824 and e['shape'] == [589824] for e in imports)
    return {'comparisons': comparisons, 'original_source_operators': plans['hybrid']['operators'], 'target_compute_calls': len(computes), 'internal_region_nodes': 3, 'packed_nodes_per_region': 1, 'capture_cache': cache, 'immutable_imports': len(imports), 'unique_import_keys': len({(e['source_identity'], e['view_offset'], e['bytes'], e['dtype'], tuple(e['shape'])) for e in imports}), 'cumulative_import_view_bytes': sum(e['bytes'] for e in imports), 'memory_observations': {phase: {'min_free_percent': min(s['free_percent'] for s in receipt['samples']), 'sampled_pressure_levels': dict(collections.Counter(str(s['pressure_level']) for s in receipt['samples'])), 'elapsed_s': receipt['elapsed_s']} for phase, receipt in receipts.items()}, 'qualification': 'complete-logit correctness and actual target capture; no measured CPU-expert route count, throughput gain or physical residency ceiling'}


if __name__ == '__main__':
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
