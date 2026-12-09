"""Reconstruct and recheck archived full-model numerical/capture evidence."""
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'manifest.json').read_text())
for name, expected in manifest['sha256'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
build = json.loads((root / 'probe-build.json').read_text())
assert build['fresh'] is False and build['target']['name'] == 'native_checkpoint_probe'
assert build['target']['src_path'].endswith('/crates/onnx-genai-engine/examples/native_checkpoint_probe.rs')
assert (root / 'probe-sha256.txt').read_text().strip() == manifest['probe_sha256']
with tempfile.TemporaryDirectory() as temp:
    cohort = Path(temp)
    with tarfile.open(fileobj=io.BytesIO((root / 'cohort.tar.gz').read_bytes()), mode='r:gz') as archive:
        for member in archive.getmembers():
            relative = PurePosixPath(member.name)
            assert member.isfile() and not relative.is_absolute() and '..' not in relative.parts
            path = cohort / str(relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.extractfile(member).read())
    index = json.loads((root / 'logits-index.json').read_text())
    assert len(index) == 8
    for row in index:
        relative = PurePosixPath(row['path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        blob = gzip.decompress((root / 'logits' / (row['sha256'] + '.f32.gz')).read_bytes())
        assert hashlib.sha256(blob).hexdigest() == row['sha256']
        (cohort / str(relative)).write_bytes(blob)
    for phase in ['plan', 'cpu', 'plugin']:
        receipt = json.loads((cohort / phase / 'receipt.json').read_text())
        assert receipt['probe_sha256'] == manifest['probe_sha256']
        assert receipt['plugin_sha256'] == manifest['plugin_sha256']
    computed = json.loads(subprocess.check_output([sys.executable, str(root / 'summarize.py'), str(cohort)], text=True))
assert computed == json.loads((root / 'summary.json').read_text())
for row in json.loads((root / 'historical-cpu-check.json').read_text()):
    pair = next(pair for pair in computed['comparisons'] if (pair['run'], pair['step']) == (row['run'], row['step']))
    assert row['historical_sha256'] == row['current_sha256'] == pair['cpu_sha256']
    assert row['outside_tolerance'] == 0 and row['max_abs_error'] == 0
print('verified current full-model partitions, complete logits, historical CPU binding and actual packed cache hits')
