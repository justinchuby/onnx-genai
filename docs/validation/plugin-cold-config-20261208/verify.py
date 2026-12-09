"""Verify frozen cold configuration tests and complete configured-model outputs."""
import array
import collections
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tarfile

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'manifest.json').read_text())
for name, digest in manifest['sha256'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name

def read(name):
    return gzip.decompress((root / (name + '.gz')).read_bytes()).decode()

for name, expected in [('api-tests.log', '242 passed; 0 failed'), ('session-tests.log', '661 passed; 0 failed'), ('engine-ngram.log', '7 passed; 0 failed'), ('engine-batching.log', '15 passed; 0 failed'), ('engine-kv.log', '24 passed; 0 failed')]:
    assert expected in read(name), name
names = {'valid': 'mlx_plugin_receives_cold_session_options', 'invalid': 'mlx_plugin_rejects_invalid_cold_configuration', 'default': 'mlx_whole_packed_moe_reuses_fixed_encoded_banks'}
for arm, name in names.items():
    log = read('gpu-' + arm + '.log')
    assert f'test executor::native_graph_tests::{name} ... ok' in log
    assert '1 passed; 0 failed; 0 ignored' in log
    trace = json.loads(read('gpu-' + arm + '.trace.json'))
    regions = [e['args'] for e in trace if e['name'].startswith('mlx.region[')]
    if arm == 'default':
        assert [e['cache'] for e in regions] == ['MISS', 'HIT', 'HIT']
        assert all(e['nodes'] == 30 and e['packed_nodes'] == 2 for e in regions)
    else:
        assert not regions
with tarfile.open(fileobj=io.BytesIO((root / 'configured-model.tar.gz').read_bytes()), mode='r:gz') as archive:
    def archived(name):
        return archive.extractfile('plugin/' + name).read()
    receipt = json.loads(archived('receipt.json'))
    assert receipt['returncode'] == 0 and receipt['status'].startswith('completed')
    assert receipt['probe_sha256'] == manifest['probe_sha256']
    assert receipt['plugin_sha256'] == manifest['plugin_sha256']
    argv = receipt['argv']
    offset = argv.index('--plugin-option')
    assert argv[offset + 1:offset + 3] == ['ep.mlx.cache_limit_bytes', '536870912']
    assert 'invalid' in receipt['precedence_probe']
    rows = [json.loads(line) for line in archived('stdout.jsonl').decode().splitlines() if line.startswith('{')]
    rows = [row for row in rows if row.get('phase') in ['prefill', 'decode']]
    assert [(r['run'], r['step']) for r in rows] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    plan = json.loads(archived('checkpoint.plan.json'))
    assert len(plan['plugin_partitions']) == 3
    assert sum(n['op'] == 'GroupedMatMul' for p in plan['plugin_partitions'] for n in p['nodes']) == 120
    trace = json.loads(archived('mlx.trace.json'))
    trace = trace['traceEvents'] if isinstance(trace, dict) else trace
    regions = [e['args'] for e in trace if e['name'].startswith('mlx.region[')]
    assert sum(r.get('packed_nodes', 0) > 0 and r['cache'] == 'HIT' for r in regions) == 446
pairs = json.loads((root / 'model-comparison.json').read_text())
reference = root.parent / 'current-mlx-full-model-20261208'
old = json.loads((reference / 'summary.json').read_text())['comparisons']
for row, pair in zip(rows, pairs):
    assert (row['run'], row['step'], row['greedy'], row['vocab']) == (pair['run'], pair['step'], pair['greedy'], pair['width'])
    previous = next(p for p in old if (p['run'], p['step']) == (pair['run'], pair['step']))
    assert pair['cpu_sha256'] == previous['cpu_sha256']
    assert pair['plugin_sha256'] == previous['plugin_sha256']
    vectors = []
    for key in ['cpu_sha256', 'plugin_sha256']:
        digest = pair[key]
        blob = gzip.decompress((reference / 'logits' / (digest + '.f32.gz')).read_bytes())
        assert hashlib.sha256(blob).hexdigest() == digest
        values = array.array('f'); values.frombytes(blob)
        if sys.byteorder != 'little':
            values.byteswap()
        assert len(values) == 248320 and all(math.isfinite(v) for v in values)
        vectors.append(values)
    cpu, plugin = vectors
    assert max(abs(a-b) for a, b in zip(cpu, plugin)) == pair['max_abs_error']
    assert all(abs(a-b) <= 0.0002*(1+abs(a)) for a, b in zip(cpu, plugin))
    assert max(range(len(plugin)), key=lambda i: (plugin[i], i)) == pair['greedy']
print('verified cold controls, diagnostics/recovery, default capture and all four configured model rows')
