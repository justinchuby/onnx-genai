"""Compare complete same-prefix Native probe rows with an independent F32 reference.

This checks numerical rows and histories; source/model/build provenance is separate.
"""
from __future__ import annotations
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import sys


def read_bounded(path, maximum):
    path = Path(path)
    with path.open("rb") as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError(f"{path}: input exceeds bounded diagnostic extent {maximum} bytes")
    return data, hashlib.sha256(data).hexdigest()


def read_f32(path, count):
    path = Path(path)
    if count < 1 or count * 4 > 64 * 1024**2:
        raise ValueError(f"{path}: complete row admission requires 1..64MiB of F32 values")
    data, digest = read_bounded(path, count * 4)
    if len(data) != count * 4:
        raise ValueError(f"{path}: expected exactly {count} little-endian F32 values ({count * 4} bytes), got {len(data)} bytes")
    values = array("f")
    if values.itemsize != 4:
        raise ValueError("this Python array('f') does not implement 32-bit floats")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{path}: nonfinite checkpoint logits cannot establish numerical agreement")
    return values, digest


def compare_row(reference, candidate, atol, rtol):
    if len(reference) != len(candidate) or not reference:
        raise ValueError("complete nonempty reference and candidate rows must have equal lengths")
    if not all(math.isfinite(x) for values in (reference, candidate) for x in values):
        raise ValueError("nonfinite logits cannot establish numerical agreement")
    largest = 0.0
    maximum_scaled = 0.0
    sum_squared = 0.0
    failed = 0
    first_failed = None
    for i, (expected, actual) in enumerate(zip(reference, candidate, strict=True)):
        error = abs(actual - expected)
        allowed = atol + rtol * abs(expected)
        largest = max(largest, error)
        maximum_scaled = max(maximum_scaled, error / allowed)
        sum_squared += error * error
        if error > allowed:
            failed += 1
            if first_failed is None:
                first_failed = {"index": i, "reference": expected, "candidate": actual, "absolute_error": error, "allowed": allowed}
    return {"values": len(reference), "maximum_absolute_error": largest, "maximum_error_over_allowed": maximum_scaled, "rms_error": math.sqrt(sum_squared / len(reference)), "failed_values": failed, "first_failed": first_failed, "reference_argmax": max(range(len(reference)), key=reference.__getitem__), "candidate_argmax": max(range(len(candidate)), key=candidate.__getitem__)}


def native_receipt(path):
    data, digest = read_bounded(path, 64 * 1024**2)
    records = []
    for line in data.decode("utf-8").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get("scope") == "native_cpu_actual_checkpoint_forward":
            records.append(value)
    if len(records) != 1:
        raise ValueError(f"{path}: require exactly one completed actual Native probe receipt; found {len(records)}")
    return records[0], digest


def run(reference_dir, native_prefix, native_stdout, atol, rtol):
    reference_dir, native_prefix = Path(reference_dir), Path(native_prefix)
    receipt_bytes, receipt_digest = read_bounded(reference_dir / "receipt.json", 2 * 1024**2)
    declaration = json.loads(receipt_bytes)
    native, stdout_digest = native_receipt(native_stdout)
    rows, width = declaration["outputs"]["shape"]
    if type(rows) is not int or type(width) is not int or rows != 2 or rows != len(declaration["steps"]) or rows != len(native["consumed_ids"]) or width < 1:
        raise ValueError("reference declaration and actual Native receipt disagree about the complete row count")
    histories = [step["consumed_ids"] for step in declaration["steps"]]
    if any(not isinstance(ids, list) or not ids or any(type(token) is not int or not 0 <= token <= 0xffffffff for token in ids) for ids in histories):
        raise ValueError("reference histories must contain actual nonempty uint32 token-ID arrays")
    if not histories[0] or histories[1] != [histories[0][-1]] or native["prompt_ids"] != histories[0] or native["teacher_forced_id"] != histories[0][-1] or not native["provider"].startswith("native"):
        raise ValueError("require the two-step Native prompt/explicit teacher-forcing contract")
    lengths = []
    total = 0
    for ids in histories:
        total += len(ids)
        lengths.append(total)
    queried_positions = [length - 1 for length in lengths]
    if native["consumed_ids"] != histories or native["context_lengths"] != lengths or native["queried_logit_positions"] != queried_positions or [step["queried_logit_position"] for step in declaration["steps"]] != queried_positions:
        raise ValueError("reference and Native consumed histories/cache lengths/queried positions differ; comparing different histories is invalid")
    if native["dtype"] != "little_endian_f32" or declaration["outputs"]["dtype"] != "float32" or declaration["outputs"]["raw_endian"] != "little" or native["logits_widths"] != [width] * rows:
        raise ValueError("reference and Native complete F32 vocabulary row declarations disagree")
    raw = reference_dir / "logits.f32"
    expected, reference_digest = read_f32(raw, rows * width)
    if reference_digest != declaration["outputs"]["logits_raw_sha256"]:
        raise ValueError(f"{raw}: bytes differ from the independent reference receipt")
    results = []
    for row in range(rows):
        path = Path(f"{native_prefix}.step{row}.f32")
        candidate, candidate_digest = read_f32(path, width)
        result = compare_row(expected[row * width:(row + 1) * width], candidate, atol, rtol)
        if result["reference_argmax"] != declaration["steps"][row]["argmax"] or result["candidate_argmax"] != native["greedy_ids"][row]:
            raise ValueError("declared greedy IDs disagree with complete row bytes")
        result.update(row=row, native_file=str(path), native_sha256=candidate_digest)
        results.append(result)
    return {"status": "passed complete same-history F32 row comparison" if all(row["failed_values"] == 0 for row in results) else "failed complete F32 row comparison", "scope": "Numerical/history checks only; model/source/build identity must be established separately", "atol": atol, "rtol": rtol, "reference_receipt_sha256": receipt_digest, "reference_raw_sha256": reference_digest, "native_stdout_sha256": stdout_digest, "consumed_ids": histories, "context_lengths": lengths, "rows": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--native-prefix", type=Path, required=True)
    parser.add_argument("--native-stdout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=2e-4)
    parser.add_argument("--rtol", type=float, default=2e-4)
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0 for value in (args.atol, args.rtol)):
        parser.error("--atol and --rtol must be finite positive values")
    result = run(args.reference_dir, args.native_prefix, args.native_stdout, args.atol, args.rtol)
    with args.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(result, allow_nan=False))
    return 0 if result["status"].startswith("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
