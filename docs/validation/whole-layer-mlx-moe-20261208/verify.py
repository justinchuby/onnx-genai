"""Verify the recorded whole-layer qualification without rerunning a GPU."""
import gzip
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
for name, expected in manifest["sha256"].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
log = gzip.decompress((root / "test.log.gz").read_bytes()).decode()
assert "running 1 test" in log
assert "mlx_whole_packed_moe_matches_unfused_reference ... ok" in log
assert "1 passed; 0 failed; 0 ignored" in log
trace = json.loads(gzip.decompress((root / "trace.json.gz").read_bytes()))
claims = [event["args"] for event in trace if event.get("name") == "mlx.getcapability"]
assert len(claims) == 1
assert claims[0]["claimed"] == claims[0]["total"] == 30
assert claims[0]["unclaimed"] == 0
assert claims[0]["fused_subgraphs"] == 1
summaries = [event["args"] for event in trace if event.get("name") == "mlx.session_summary"]
assert len(summaries) == 1
summary = summaries[0]
assert summary["path_eager"] == 3
assert summary["path_general"] == summary["path_decode"] == summary["path_prefill"] == 0
regions = [event["args"] for event in trace if event.get("name") == "mlx.region[general]"]
assert len(regions) == 18
assert sum(region["cache"] == "MISS" for region in regions) == 6
assert sum(region["cache"] == "HIT" for region in regions) == 12
assert all(region["packed_nodes"] == 0 for region in regions)
print("PASS: one MLX partition; three outer eager runs; six internal regions, twelve warm hits")
