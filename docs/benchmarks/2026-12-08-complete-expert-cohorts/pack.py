"""Losslessly archive every original observation; never select by measurement."""
from pathlib import Path
import gzip
import hashlib
import io
import json
import tarfile

root = Path(__file__).resolve().parent
output = root / 'raw-data.tar.gz'
assert not output.exists()
paths = sorted(p for p in root.iterdir() if p.is_file() and p.name.startswith(('p0-', 'p1-', 'p2-', 'p3-', 'p4-', 'p5-', 'p6-', 'p7-', 'q-')))
assert len(paths) == 304
manifest = {}
with output.open('wb') as destination:
    with gzip.GzipFile(fileobj=destination, mode='wb', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w') as archive:
            for path in paths:
                payload = path.read_bytes()
                manifest[path.name] = {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
                info = tarfile.TarInfo(path.name)
                info.size = len(payload)
                info.mode = 0o644
                archive.addfile(info, io.BytesIO(payload))
with tarfile.open(output, 'r:gz') as archive:
    members = [m for m in archive if m.isfile()]
    assert {m.name for m in members} == set(manifest)
    for member in members:
        payload = archive.extractfile(member).read()
        assert hashlib.sha256(payload).hexdigest() == manifest[member.name]['sha256']
(root / 'raw-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
for path in paths:
    path.unlink()
print('Archived all 304 original files with verified byte hashes')
