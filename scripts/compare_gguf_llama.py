"""Run the same single-file GGUF and token IDs on Native CPU and llama.cpp."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from compare_checkpoint_logits import read_bounded, read_f32, run as compare_logits


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def graph_check(path, context, prompt):
    raw, digest = read_bounded(path, 64 * 1024**2)
    plan = json.loads(raw)
    if (
        plan["scope"] != "actual_compiled_native_graph_before_forward"
        or plan["placement"] != "Cpu"
        or not plan["provider"].startswith("native")
        or plan["context_ceiling"] != context
        or plan["planned_prompt_ids"] != prompt
    ):
        raise ValueError(f"{path}: expected an actual Native CPU compiled graph for the requested context and IDs")
    full, packed = {}, {}
    for name, count in plan["operators"].items():
        if type(count) is not int or count <= 0:
            raise ValueError(f"{path}: expected positive node count for {name}, got {count!r}")
        op = name.rsplit("::", 1)[-1]
        if op == "DequantizePacked":
            full[name] = count
        elif op in {"BlockQuantizedMatMul", "PackedGroupedMatMul", "DequantizePackedGather"}:
            packed[name] = count
    return {
        "plan_sha256": digest,
        "full_dequantize_packed_nodes": full,
        "recognized_packed_consumer_nodes": packed,
    }


def require_packed(graph, path):
    if graph["full_dequantize_packed_nodes"] or not graph["recognized_packed_consumer_nodes"]:
        raise ValueError(
            f"{path}: --require-packed-plan needs at least one recognized packed consumer and "
            f"zero full DequantizePacked nodes; observed {graph}. "
            "Inspect the compiled plan before attempting forward."
        )


def execute(command, log, env):
    errors = log.with_suffix(".stderr")
    with log.open("x") as stdout, errors.open("x") as stderr:
        status = subprocess.run(command, stdout=stdout, stderr=stderr, env=env, check=False)
    if status.returncode:
        raise ValueError(f"{command[0]} exited {status.returncode}; inspect {errors} and {log}")


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(args):
    model, native, llama, out = (
        path.resolve() for path in (args.model, args.native_probe, args.llama_probe, args.out)
    )
    if re.search(r"-[0-9]{5}-of-[0-9]{5}\.gguf$", model.name, re.IGNORECASE):
        raise ValueError(f"{model}: this harness requires one GGUF file, not a split checkpoint")
    with model.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError(f"{model}: expected the original GGUF file, not a directory or conversion")
    model_identity = identity(model)
    model_digest = sha256(model)
    exe_digests = {str(native): sha256(native), str(llama): sha256(llama)}
    out.mkdir()
    reference = out / "llama"
    reference.mkdir()
    prefix = out / "native"
    native_run = [str(native), str(model), str(prefix), str(args.host_bytes), str(args.context)]
    llama_run = [
        str(llama), str(model), str(reference / "logits.f32"), str(args.context), str(args.threads)
    ]
    token_args = list(map(str, args.tokens))
    native_run.extend(token_args)
    llama_run.extend(token_args)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ONNX_GENAI_", "NXRT_"))}
    thread_env = {
        "ONNX_GENAI_CPU_DECODE_THREADS": str(args.threads),
        "RAYON_NUM_THREADS": str(args.threads),
    }
    env.update(thread_env)
    plan = None
    if args.require_packed_plan:
        plan_prefix = out / "preflight"
        plan = [str(native), "--plan-only", str(model), str(plan_prefix), *native_run[3:]]
    histories = [args.tokens, [args.tokens[-1]]]
    write_json(out / "inputs.json", {
        "model": str(model),
        "model_bytes": model_identity[2],
        "model_sha256": model_digest,
        "binary_sha256": exe_digests,
        "platform": platform.platform(),
        "commands": {"native_preflight": plan, "native": native_run, "llama": llama_run},
        "thread_env": thread_env,
        "placement": "CPU",
        "kv_dtype": "float32",
        "context": args.context,
        "host_bytes": args.host_bytes,
        "atol": args.atol,
        "rtol": args.rtol,
        "consumed_ids": histories,
        "require_packed_plan": args.require_packed_plan,
    })
    if plan:
        execute(plan, out / "preflight.stdout", env)
        plan_path = plan_prefix.with_suffix(".plan.json")
        require_packed(graph_check(plan_path, args.context, args.tokens), plan_path)
    execute(native_run, out / "native.stdout", env)
    plan_path = prefix.with_suffix(".plan.json")
    graph = graph_check(plan_path, args.context, args.tokens)
    if plan:
        require_packed(graph, plan_path)
    execute(llama_run, reference / "probe.stdout", env)
    raw, _ = read_bounded(reference / "probe.stdout", 65536)
    llama_result = json.loads(raw)
    positions = [len(args.tokens) - 1, len(args.tokens)]
    if (
        llama_result["consumed_ids"] != histories
        or llama_result["positions"] != positions
        or llama_result["context_capacity"] < args.context
    ):
        raise ValueError(
            f"llama.cpp reported unexpected IDs, sequence memory position or capacity: {llama_result}"
        )
    width = llama_result["width"]
    _, digest = read_f32(reference / "logits.f32", 2 * width)
    write_json(reference / "receipt.json", {
        "outputs": {"shape": [2, width], "dtype": "float32", "raw_endian": "little",
                    "logits_raw_sha256": digest},
        "steps": [
            {"consumed_ids": ids, "queried_logit_position": pos, "argmax": best}
            for ids, pos, best in zip(
                llama_result["consumed_ids"], llama_result["positions"], llama_result["argmax"],
                strict=True,
            )
        ],
    })
    if identity(model) != model_identity:
        raise ValueError(f"{model}: checkpoint metadata changed during the run; rerun with immutable input")
    result = compare_logits(reference, prefix, out / "native.stdout", args.atol, args.rtol)
    result["llama_context_capacity"] = llama_result["context_capacity"]
    result["native_compiled_graph"] = graph
    for row, phase in zip(result["rows"], ("prefill", "cached_decode"), strict=True):
        row["phase"] = phase
    write_json(out / "comparison.json", result)
    print(json.dumps(result, allow_nan=False))
    return 0 if result["status"].startswith("passed") else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--native-probe", type=Path, required=True)
    parser.add_argument("--llama-probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="fresh result directory")
    parser.add_argument("--host-bytes", type=int, required=True, help="Native backing allowance, not RSS")
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--atol", type=float, required=True)
    parser.add_argument("--rtol", type=float, required=True)
    parser.add_argument("--require-packed-plan", action="store_true")
    parser.add_argument("tokens", type=int, nargs="+", help="explicit GGUF token IDs; last ID is reused for decode")
    args = parser.parse_args()
    if not (0 < args.host_bytes <= 2**64 - 1 and 0 < args.threads < 2**31):
        parser.error("--host-bytes and --threads must be positive and fit uint64 and int32 respectively")
    if not len(args.tokens) < args.context < 2**31:
        parser.error("--context must fit int32 and leave at least one position after the prompt")
    if any(not 0 <= token < 2**31 for token in args.tokens):
        parser.error("token IDs must be nonnegative int32 values")
    if not all(math.isfinite(x) and x > 0 for x in (args.atol, args.rtol)):
        parser.error("--atol and --rtol must be finite positive values")
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"GGUF conformance: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
