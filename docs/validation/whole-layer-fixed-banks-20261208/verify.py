"""Check the recorded paired correctness qualification, not performance."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
for name, expected in manifest["sha256"].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
for arm, suffix, wraps, managed in [
    ("fixed", "reuses_fixed_encoded_banks", 6, 0),
    ("mutable", "matches_unfused_reference", 12, 62208),
]:
    log = gzip.decompress((root / f"{arm}.log.gz").read_bytes()).decode()
    assert "running 1 test" in log
    assert f"mlx_whole_packed_moe_{suffix} ... ok" in log
    assert "1 passed; 0 failed; 0 ignored" in log
    trace = json.loads(gzip.decompress((root / f"{arm}.trace.json.gz").read_bytes()))
    claims = [event["args"] for event in trace if event.get("name") == "mlx.getcapability"]
    assert len(claims) == 1
    assert claims[0]["claimed"] == claims[0]["total"] == 30
    assert claims[0]["unclaimed"] == 0 and claims[0]["fused_subgraphs"] == 1
    summaries = [event["args"] for event in trace if event.get("name") == "mlx.session_summary"]
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["path_eager"] == 3
    assert summary["path_general"] == summary["path_decode"] == summary["path_prefill"] == 0
    assert summary["managed_wrap_bytes"] == managed
    assert summary["full_copyout_bytes"] == 2304
    inputs = [event["args"] for event in trace if event.get("name") == "mlx.input_wrap"]
    assert len(inputs) == wraps and all(event["mode"] == "scoped" for event in inputs)
    regions = [event["args"] for event in trace if event.get("name") == "mlx.region[general]"]
    assert Counter(event["cache"] for event in regions) == {"MISS": 6, "HIT": 12}
    assert all(event["packed_nodes"] == 0 for event in regions)
    print(f"PASS {arm}: whole partition, three correct runs, {wraps} scoped input wraps, twelve regional hits")
