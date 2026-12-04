# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Export a successful bounded llama_reference run's full arrays to JSON.

This script only reads previously executed oracle data; it does not load a model.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("execution", type=Path)
    parser.add_argument("golden", type=Path)
    args = parser.parse_args()
    actual = json.loads((args.execution / "receipt.json").read_text())
    assert actual["status"] == "passed"
    source = args.execution / "llama-f32.gguf"
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert source.stat().st_size <= 128 * 1024
    assert sha(source) == actual["source_sha256"]
    archive = args.execution / "expected.npz"
    rows = {}
    with np.load(archive, allow_pickle=False) as arrays:
        assert len(arrays.files) == 18
        for key in sorted(arrays.files):
            values = arrays[key]
            assert values.dtype == np.float32 and values.size <= 4096
            assert np.isfinite(values).all()
            step, name = key.split("/", 1)
            rows.setdefault(step, {})[name] = {
                "shape": list(values.shape),
                "values": [float(v) for v in values.reshape(-1)],
            }
    golden = {
        "format": 1,
        "source_sha256": sha(source),
        "python_oracle_sha256": sha(Path(__file__).with_name("python_llama_reference.py")),
        "python_mobius_revision": "a311ab3f00462ad49c1f57228b145c5851fe369e",
        "expected_npz_sha256": sha(archive),
        "basis": "original GGUF interleaved Q/K; Python split-half key cache explicitly canonicalized by oracle",
        "chunks": actual["chunks"],
        "steps": [rows[f"step{i}"] for i in range(3)],
        "python_actual_validation": actual["max_errors"],
    }
    data = (json.dumps(golden, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    assert len(data) <= 256 * 1024
    args.golden.write_bytes(data)


if __name__ == "__main__":
    main()
