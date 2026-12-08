"""Verify retained qualification evidence, without interpreting timing."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
receipt = json.loads((root / "receipt.json").read_text())
assert receipt["compiler_artifact"]["fresh"] is False
assert hashlib.sha256((root / "expert_cost_calibration.rs").read_bytes()).hexdigest() == receipt["benchmark_source_sha256"]
runs = groups = 0
for row in receipt["runs"]:
    assert row["returncode"] == 0
    label = row["label"]
    value = json.loads((root / (label + ".json")).read_text())
    assert value["status"] == "passed"
    assert value["samples"] == [] and value["transition_samples"] == []
    cached = "cached" in label
    mlx = label.endswith("-mlx")
    assert value["placement"] == ("cached" if cached else "estimated_costs")
    if cached:
        assert value["declared_cache_bytes"] == 1048576
        assert value["effective_cache_bytes"] == (1048576 if mlx else 1)
    q = value["qualification_runs"]
    assert len(q) == (24 if label.startswith("funded-window") else 10)
    for run in q:
        decisions = run["group_decisions"]
        assert len(decisions) == 3
        assert run["resources_after_run"]["issuer_calls"] == 3
        for decision in decisions:
            assert decision["policy"] == ("cached_miss_share" if cached else "estimated_costs")
            assert decision["target"] == (mlx and decision["expert"] == 1)
        runs += 1
        groups += len(decisions)
    assert json.loads((root / (label + ".trace.json")).read_text())
    assert json.loads((root / (label + ".native.trace.json")).read_text())
assert runs == 88 and groups == 264
print("Verified six processes, 88 runs, 264 groups; qualification only")
