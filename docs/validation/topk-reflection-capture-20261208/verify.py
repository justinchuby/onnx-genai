"""Check structural capture qualification; do not infer a performance ratio."""
import gzip
import hashlib
import json
import tarfile
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
for name, expected in manifest["sha256"].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
read = lambda name: gzip.decompress((root / (name + ".gz")).read_bytes()).decode()
receipt = json.loads(read("receipt.json"))
assert receipt["ir_source_sha256"] == manifest["ir_source_sha256"]
with tarfile.open(root / "mlx-source-snapshot.tar.gz") as archive:
    baseline = archive.extractfile("rust/src/ops/packed/fusion.rs").read()
assert hashlib.sha256(baseline).hexdigest() == receipt["arms"]["baseline"]["fusion_source_sha256"]
assert receipt["arms"]["candidate"]["fusion_source_sha256"] == manifest["mlx_candidate_source_sha256"]
with tempfile.TemporaryDirectory(prefix="nxrt-topk-source-check-") as temporary:
    with tarfile.open(root / "mlx-source-snapshot.tar.gz") as archive:
        archive.extractall(temporary, filter="data")
    for name in ["mlx-api-port.patch", "mlx-consumer.patch"]:
        subprocess.run(["git", "apply", "-"], input=read(name).encode(), cwd=temporary, check=True)
    restored = Path(temporary) / "rust/src/ops/packed/fusion.rs"
    assert hashlib.sha256(restored.read_bytes()).hexdigest() == manifest["mlx_candidate_source_sha256"]
for arm, regions_count in [("baseline", 6), ("candidate", 4)]:
    build = [json.loads(line) for line in read(arm + ".build.jsonl").splitlines()]
    leaf = [event for event in build if event.get("reason") == "compiler-artifact"
            and event["target"]["name"] == "onnxruntime_mlx_ep"]
    assert len(leaf) == 1 and not leaf[0]["fresh"]
    assert receipt["arms"][arm]["fresh"] is False
    for storage, suffix in [("fixed", "reuses_fixed_encoded_banks"), ("mutable", "matches_unfused_reference")]:
        stem = arm + "-" + storage
        assert receipt["arms"][arm]["tests"][storage] == 0
        log = read(stem + ".log")
        assert "running 1 test" in log and f"mlx_whole_packed_moe_{suffix} ... ok" in log
        assert "1 passed; 0 failed; 0 ignored" in log
        trace = json.loads(read(stem + ".trace.json"))
        claims = [event["args"] for event in trace if event.get("name") == "mlx.getcapability"]
        assert len(claims) == 1
        assert claims[0]["claimed"] == claims[0]["total"] == 30
        assert claims[0]["unclaimed"] == 0 and claims[0]["fused_subgraphs"] == 1
        summaries = [event["args"] for event in trace if event.get("name") == "mlx.session_summary"]
        assert len(summaries) == 1
        assert summaries[0]["path_eager"] == 3 and summaries[0]["path_general"] == 0
        regions = [event["args"] for event in trace if event.get("name") == "mlx.region[general]"]
        assert Counter(event["cache"] for event in regions) == {"MISS": regions_count, "HIT": 2 * regions_count}
        packed = [event for event in regions if event["packed_nodes"]]
        if arm == "baseline":
            assert not packed
        else:
            assert all(event["packed_nodes"] == 1 and not event["decline"] for event in packed)
            assert Counter(event["cache"] for event in packed) == {"MISS": 2, "HIT": 4}
            assert len({event["region_id"] for event in packed}) == 2
        print(f"PASS {stem}: numerical oracle; complete claim; {regions_count} regions; {len(packed)} packed capture events")
assert "8 passed; 0 failed; 0 ignored" in read("core-tests.log")
assert "6 passed; 0 failed; 0 ignored" in read("mlx-route-tests.log")
assert "Finished" in read("core-clippy.log") and "error:" not in read("core-clippy.log")
print("PASS: shared proof guards, GPU regressions and strict IR Clippy")
