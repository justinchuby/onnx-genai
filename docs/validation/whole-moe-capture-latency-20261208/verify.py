"""Verify the archived cohort and recompute its preregistered interpretation."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'manifest.json').read_text())
for name, expected in manifest['sha256'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
results_bytes = gzip.decompress((root / 'results.json.gz').read_bytes())
data = json.loads(results_bytes)
assert data['host_sha256'] == manifest['host_sha256']
build = json.loads((root / 'host-build.json').read_text())
assert build['fresh'] is False and build['profile']['test']
assert build['target']['name'] == 'onnx_runtime_session'
assert build['target']['src_path'].endswith('/crates/onnx-runtime-session/src/lib.rs')
with tarfile.open(fileobj=io.BytesIO((root / 'cohort.tar.gz').read_bytes()), mode='r:gz') as archive:
    members = archive.getmembers()
    assert len(members) == 73 and all(member.isfile() for member in members)
    assert archive.extractfile('results.json').read() == results_bytes
    for row in data['rows']:
        index = row['index']
        name = f"executor::native_graph_tests::mlx_whole_packed_moe_{row['workload']}_bank_latency_sample"
        log = archive.extractfile(f'{index:02d}.log').read().decode()
        assert f'test {name} ... ok' in log
        assert '1 passed; 0 failed; 0 ignored' in log
        samples = [json.loads(line.removeprefix('NXRT_WHOLE_MOE_LATENCY ')) for line in log.splitlines() if line.startswith('NXRT_WHOLE_MOE_LATENCY ')]
        assert len(samples) == 1
        assert samples[0]['samples_ns'] == row['samples_ns']
        assert samples[0]['warmups_ns'] == row['warmups_ns']
        assert archive.extractfile(f'{index:02d}.processes.txt').read()
with tempfile.TemporaryDirectory() as temp:
    results = Path(temp) / 'results.json'
    results.write_bytes(results_bytes)
    summary = json.loads(subprocess.check_output([sys.executable, str(root / 'analyze.py'), str(results)], text=True))
assert summary == json.loads((root / 'summary.json').read_text())
assert not summary['fixed']['improvement_qualified']
assert not summary['mutable']['improvement_qualified']
print('verified 36 processes, 2880 correct calls, build identity and unqualified latency conclusion')
