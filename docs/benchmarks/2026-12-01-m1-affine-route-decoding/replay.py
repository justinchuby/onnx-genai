#!/usr/bin/env python3
"""Replay the unchanged frozen analyzer against verified archived file bytes.

Original absolute paths are a virtual read namespace, not writable destinations.
The analyzer's only output is redirected to a temporary file and compared with
its committed result. This runs no benchmark and requires no original binary.
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tarfile
import tempfile

if sys.flags.optimize:
    raise RuntimeError("Run replay without PYTHONOPTIMIZE so integrity assertions are enforced")

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / "evidence.tar.gz.manifest.json").read_text())
archive = ROOT / "evidence.tar.gz"
assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest["archive_sha256"]
expected = json.loads((ROOT / "analysis.json").read_text())
with tempfile.TemporaryDirectory(prefix="nxrt-affine-replay-") as temporary:
    temporary = Path(temporary)
    paths = {}
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        assert len(members) == len(manifest["members"])
        for member in members:
            relative = Path(member.name)
            assert member.isfile() and not relative.is_absolute() and ".." not in relative.parts
            data = tar.extractfile(member).read()
            assert len(data) == manifest["members"][member.name]["size"]
            assert hashlib.sha256(data).hexdigest() == manifest["members"][member.name]["sha256"]
            target = temporary / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            if member.name.startswith("files/"):
                paths["/" + member.name.removeprefix("files/")] = target
    read_bytes, read_text, write_text = Path.read_bytes, Path.read_text, Path.write_text
    argv = sys.argv
    result = temporary / "replayed-analysis.json"
    def mapped(path):
        return paths.get(str(path), path)
    def output(path, *args, **kwargs):
        assert str(path) == "/tmp/nxrt-affine-reuse-study/analysis.json", path
        return write_text(result, *args, **kwargs)
    try:
        Path.read_bytes = lambda path, *a, **k: read_bytes(mapped(path), *a, **k)
        Path.read_text = lambda path, *a, **k: read_text(mapped(path), *a, **k)
        Path.write_text = output
        sys.argv = [str(paths["/tmp/nxrt-affine-reuse-analyze.py"]), "/tmp/nxrt-affine-reuse-study"]
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        Path.read_bytes, Path.read_text, Path.write_text = read_bytes, read_text, write_text
        sys.argv = argv
    assert json.loads(result.read_text()) == expected
print("Replayed all 192 formal processes and 16 cells; exact analysis matched.")
