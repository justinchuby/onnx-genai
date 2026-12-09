"""Check archived GPU results without requiring Apple hardware."""
import gzip
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
for name, expected in manifest["sha256"].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name

def read(name):
    return gzip.decompress((root / (name + ".gz")).read_bytes()).decode()

for arm in ["fixed", "mutable", "dynamic"]:
    assert "1 passed; 0 failed; 0 ignored" in read(arm + ".log")
    trace = json.loads(read(arm + ".trace.json"))
    claims = [e["args"] for e in trace if e["name"] == "mlx.getcapability"]
    assert len(claims) == 1 and claims[0]["fused_subgraphs"] == 1
    assert claims[0]["unclaimed"] == 0
    assert claims[0]["claimed"] == (31 if arm == "dynamic" else 30)
    events = [e for e in trace if e["name"].startswith("mlx.region[")]
    expected = ["MISS", "HIT", "NA", "RETRACE", "NA", "HIT"] if arm == "dynamic" else ["MISS", "HIT", "HIT"]
    assert [e["args"]["cache"] for e in events] == expected
    assert len({e["args"]["region_id"] for e in events}) == 1
    assert all(e["args"]["nodes"] == 30 for e in events)
    for event in events:
        if event["name"] == "mlx.region[general]":
            assert event["args"]["packed_nodes"] == 2
            assert event["args"]["decline"] == ""
    if arm == "dynamic":
        assert "trace cause: MLX: data-dependent runtime shape" in events[2]["args"]["decline"]
        assert events[4]["args"]["decline"] == "this shape requires eager Host data"
print("verified hashes and all three GPU tests, including typed deferral and recovery")
