"""Verify archived complete logits, same-binary receipts and target trace."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'manifest.json').read_text())
for name, expected in manifest['sha256'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
build = json.loads((root / 'probe-build.json').read_text())
assert build['target']['name'] == 'native_checkpoint_probe' and build['fresh'] is False
spec = importlib.util.spec_from_file_location('hybrid_summary', root / 'summarize.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
with tempfile.TemporaryDirectory() as temp:
    cohort = Path(temp)
    with tarfile.open(root / 'cohort.tar.gz', 'r:gz') as archive:
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            assert member.isfile() and not path.is_absolute() and '..' not in path.parts
            output = cohort / str(path)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(archive.extractfile(member).read())
    index = json.loads((root / 'logits-index.json').read_text())
    assert len(index) == 8
    for row in index:
        relative = PurePosixPath(row['path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        blob = gzip.decompress((root / row['blob']).read_bytes())
        assert (root / row['blob']).resolve().parent in [(root / 'logits').resolve(), (root.parent / 'current-mlx-full-model-20261208/logits').resolve()]
        assert hashlib.sha256(blob).hexdigest() == row['sha256']
        (cohort / str(relative)).write_bytes(blob)
    for phase in ['cpu', 'hybrid']:
        receipt = json.loads((cohort / phase / 'receipt.json').read_text())
        assert receipt['probe_sha256'] == manifest['probe_sha256']
        assert receipt['plugin_sha256'] == manifest['plugin_sha256']
        assert receipt['verified_model_members'] == manifest['model_members']
        assert receipt['model_repository'] == manifest['model_repository'] and receipt['model_revision'] == manifest['model_revision']
    computed = module.summarize(cohort)
    assert computed == json.loads((root / 'summary.json').read_text())
print('verified four complete CPU/hybrid pairs, original model hashes, actual packed target calls and capture reuse')
