"""Compare matched GGUF prefill and cached decode on Native and llama.cpp."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import sys

from compare_checkpoint_logits import compare_row, read_bounded, read_f32
from compare_gguf_llama import execute, identity, sha256, write_json

SHARD = re.compile(r"(.*)-([0-9]{5})-of-([0-9]{5})(\.gguf)", re.IGNORECASE)
THREAD_KEY = "ONNX_GENAI_CPU_DECODE_THREADS"


def model_shards(model):
    # Preserve the lexical path for split files in symlink-based model caches.
    model = Path(os.path.abspath(model))
    match = SHARD.fullmatch(model.name)
    if match:
        prefix, part, total, suffix = match.groups()
        if part != "00001" or int(total) < 2:
            raise ValueError(f"{model}: pass the first shard of a complete split GGUF")
        paths = [
            model.with_name(f"{prefix}-{index:05d}-of-{total}{suffix}")
            for index in range(1, int(total) + 1)
        ]
    else:
        paths = [model]
    seen = set()
    for path in paths:
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError(f"{path}: expected an original GGUF file or shard")
        key = identity(path)[:2]
        if key in seen:
            raise ValueError(f"{path}: another GGUF shard refers to the same file")
        seen.add(key)
    return paths


def validate(args):
    if args.pairs < 2 or args.pairs % 2:
        raise ValueError("--pairs must be positive and even, alternating process order")
    maximum = 2**31 - 1
    if not all(0 < value <= maximum for value in (args.warmups, args.runs, args.decode_steps, args.threads)):
        raise ValueError("warmups, runs, decode steps and threads must be positive int32 values")
    if args.warmups + args.runs > maximum:
        raise ValueError("warmups plus runs must fit in int32")
    if not 0 <= args.gpu_layers <= maximum or not 0 < args.host_bytes < 2**64:
        raise ValueError("--gpu-layers must be nonnegative int32 and --host-bytes positive uint64")
    if not args.tokens or any(not 0 <= token <= maximum for token in args.tokens):
        raise ValueError("prompt IDs must be nonempty and contain only nonnegative int32 values")
    if not len(args.tokens) + args.decode_steps <= args.context <= maximum:
        raise ValueError("--context must fit the prompt and all decode steps")
    if not (math.isfinite(args.atol) and args.atol > 0 and math.isfinite(args.rtol) and args.rtol >= 0):
        raise ValueError("require finite --atol > 0 and --rtol >= 0")
    if any(flag in {"--benchmark", "--plan-only", "--kv-storage"} for flag in args.native_arg):
        raise ValueError("benchmark mode and cache precision are set by the driver, rather than --native-arg")
    if args.gpu_layers and not {"--plugin", "--hybrid-experts"}.intersection(args.native_arg):
        raise ValueError("GPU comparisons require explicit Native placement via --plugin or --hybrid-experts")


def native_overrides(entries):
    result = {}
    for entry in entries:
        name, sep, value = entry.partition("=")
        if not sep or not re.fullmatch(r"(NXRT|ONNX_GENAI)_[A-Z0-9_]+", name):
            raise ValueError("--native-env expects NXRT_* or ONNX_GENAI_* NAME=VALUE")
        if name == THREAD_KEY or name in result:
            raise ValueError(f"--native-env: duplicate or driver-controlled variable {name}")
        result[name] = value
    return result


def probe_commands(args, model, native, llama, pair_dir):
    mode = ["--benchmark", *map(str, (args.warmups, args.runs, args.decode_steps))]
    tokens = list(map(str, args.tokens))
    gpu = ["--gpu-layers", str(args.gpu_layers)] if args.gpu_layers else []
    storage = ["--kv-storage", args.kv_storage] if args.kv_storage else []
    return {
        "native": [str(native), *mode, *storage, *args.native_arg, str(model), str(pair_dir / "native"),
                   str(args.host_bytes), str(args.context), *tokens],
        "llama": [str(llama), *mode, *storage, *gpu, str(model), str(pair_dir / "llama"),
                  str(args.context), str(args.threads), *tokens],
    }


def positive_seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def read_probe(path, kind, args):
    raw, digest = read_bounded(path, 64 * 1024**2)
    records = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    expected = (args.warmups + args.runs) * (args.decode_steps + 1)
    if len(records) != expected + 1 or not all(isinstance(record, dict) for record in records):
        raise ValueError(f"{path}: require one header and {expected} step records")
    header, *steps = records
    if kind == "native":
        if (
            header.get("phase") != "load"
            or header.get("prompt_ids") != args.tokens
            or (header.get("warmups"), header.get("runs"), header.get("decode_steps"))
            != (args.warmups, args.runs, args.decode_steps)
            or not str(header.get("provider", "")).startswith("native")
        ):
            raise ValueError(f"{path}: unexpected Native execution header for this request")
        width = steps[0].get("vocab")
    else:
        capacity = header.get("context_capacity")
        if (
            header.get("scope") != "llama_cpp_checkpoint_benchmark"
            or header.get("prompt_ids") != args.tokens
            or header.get("teacher_forced_id") != args.tokens[-1]
            or header.get("gpu_layers_requested") != args.gpu_layers
            or header.get("threads") != args.threads
            or type(capacity) is not int
            or capacity < args.context
        ):
            raise ValueError(f"{path}: unexpected llama.cpp execution header for this request")
        width = header.get("width")
    if type(width) is not int or width <= 0:
        raise ValueError(f"{path}: missing positive vocabulary width")
    for index, row in enumerate(steps):
        run, step = divmod(index, args.decode_steps + 1)
        greedy = row.get("greedy")
        if (
            any(type(row.get(key)) is not int for key in ("run", "step", "past", "input_tokens", "vocab"))
            or (row.get("run"), row.get("step")) != (run, step)
            or row.get("warmup") is not (run < args.warmups)
            or row.get("phase") != ("decode" if step else "prefill")
            or row.get("past") != len(args.tokens) + step
            or row.get("input_tokens") != (1 if step else len(args.tokens))
            or row.get("vocab") != width
            or type(greedy) is not int
            or not 0 <= greedy < width
            or not positive_seconds(row.get("wall_s"))
        ):
            raise ValueError(f"{path}: invalid timing, cache position, or logits metadata at run {run} step {step}")
        rss = row.get("peak_rss_bytes")
        if rss is not None and (type(rss) is not int or rss <= 0):
            raise ValueError(f"{path}: invalid peak RSS at run {run} step {step}")
    return header, steps, digest


def rates(steps, args):
    timed = steps[args.warmups * (args.decode_steps + 1):]
    samples = {"prefill_prompt_tok_s": [], "cached_decode_tok_s": []}
    for start in range(0, len(timed), args.decode_steps + 1):
        prefill, *decode = timed[start:start + args.decode_steps + 1]
        samples["prefill_prompt_tok_s"].append(prefill["input_tokens"] / prefill["wall_s"])
        samples["cached_decode_tok_s"].append(args.decode_steps / sum(row["wall_s"] for row in decode))
    return samples


def compare_pair(pair_dir, rows, args):
    results = []
    offset = args.warmups * (args.decode_steps + 1)
    for step in range(args.decode_steps + 1):
        native, llama = (rows[kind][offset + step] for kind in ("native", "llama"))
        native_path = pair_dir / f"native.run{args.warmups}.step{step}.f32"
        llama_path = pair_dir / f"llama.run{args.warmups}.step{step}.f32"
        candidate, native_sha = read_f32(native_path, native["vocab"])
        reference, llama_sha = read_f32(llama_path, llama["vocab"])
        result = compare_row(reference, candidate, args.atol, args.rtol)
        # Native and llama.cpp can choose different indices on an exact tie.
        for path, values, receipt, argmax in (
            (native_path, candidate, native, result["candidate_argmax"]),
            (llama_path, reference, llama, result["reference_argmax"]),
        ):
            if values[receipt["greedy"]] != values[argmax]:
                raise ValueError(f"{path}: reported greedy ID is not a maximum of the complete logits")
        result.update(
            phase=native["phase"], run=args.warmups, step=step,
            native_sha256=native_sha, llama_sha256=llama_sha,
            native_greedy=native["greedy"], llama_greedy=llama["greedy"],
            greedy_agrees=native["greedy"] == llama["greedy"],
        )
        results.append(result)
    return results


def run(args):
    validate(args)
    shards = model_shards(args.model)
    native, llama = args.native_probe.resolve(), args.llama_probe.resolve()
    native_env = native_overrides(args.native_env)
    extra = [Path(arg).resolve() for flag, arg in zip(args.native_arg, args.native_arg[1:])
             if flag in {"--plugin", "--hybrid-experts"}]
    if backend := native_env.get("NXRT_ML_DRIFT_BACKEND_LIBRARY"):
        extra.append(Path(backend).resolve())
    out = args.out.resolve()
    out.mkdir()

    # Pin every known file for the measurement, checking metadata again after
    # both process orders complete.
    files = {path: identity(path) for path in [*shards, native, llama, *extra]}
    artifacts = {str(path): {"bytes": info[2], "sha256": sha256(path)} for path, info in files.items()}
    env = {key: value for key, value in os.environ.items() if not key.startswith(("ONNX_GENAI_", "NXRT_"))}
    threads = {THREAD_KEY: str(args.threads), "RAYON_NUM_THREADS": str(args.threads)}
    env.update(threads)

    pairs = []
    for index in range(args.pairs):
        pair_dir = out / f"pair{index}"
        order = ["llama", "native"] if index % 2 else ["native", "llama"]
        pairs.append({
            "directory": str(pair_dir), "order": order,
            "commands": probe_commands(args, shards[0], native, llama, pair_dir),
        })
    write_json(out / "inputs.json", {
        "model_shards": [str(path) for path in shards], "artifacts": artifacts,
        "platform": platform.platform(), "machine": platform.machine(), "cwd": os.getcwd(),
        "warmups": args.warmups, "runs": args.runs, "decode_steps": args.decode_steps,
        "host_bytes": args.host_bytes, "context": args.context, "threads": args.threads,
        "kv_storage": args.kv_storage,
        "llama_gpu_layers_requested": args.gpu_layers, "thread_env": threads, "native_env": native_env,
        "prompt_ids": args.tokens, "teacher_forced_id": args.tokens[-1],
        "atol": args.atol, "rtol": args.rtol, "pairs": pairs,
    })

    reports = []
    all_rates = {"native": {}, "llama": {}}
    for pair in pairs:
        pair_dir = Path(pair["directory"])
        pair_dir.mkdir()
        processes, steps = {}, {}
        for kind in pair["order"]:
            log = pair_dir / f"{kind}.stdout"
            execute(pair["commands"][kind], log, {**env, **native_env} if kind == "native" else env)
            header, steps[kind], digest = read_probe(log, kind, args)
            if kind == "llama" and args.kv_storage and header.get("kv_storage") != args.kv_storage:
                raise ValueError(f"{log}: llama.cpp KV storage disagrees with the benchmark request")
            samples = rates(steps[kind], args)
            for metric, values in samples.items():
                all_rates[kind].setdefault(metric, []).extend(values)
            processes[kind] = {
                "header": header, "stdout_sha256": digest, "per_run_tok_s": samples,
                "median_tok_s": {key: statistics.median(values) for key, values in samples.items()},
                "peak_rss_bytes": max((row["peak_rss_bytes"] for row in steps[kind]
                                       if row.get("peak_rss_bytes") is not None), default=None),
            }
            if kind == "native":
                plan = pair_dir / "native.plan.json"
                plan_raw, plan_digest = read_bounded(plan, 64 * 1024**2)
                declaration = json.loads(plan_raw)
                if (
                    declaration.get("scope") != "actual_compiled_native_graph_before_forward"
                    or declaration.get("placement") != header.get("placement")
                    or declaration.get("provider") != header.get("provider")
                    or declaration.get("planned_prompt_ids") != args.tokens
                    or declaration.get("planned_teacher_forced_id") != args.tokens[-1]
                    or declaration.get("context_ceiling") != args.context
                    or declaration.get("benchmark") != [args.warmups, args.runs, args.decode_steps]
                    or (args.kv_storage and declaration.get("gguf_kv_storage") != args.kv_storage)
                ):
                    raise ValueError(f"{plan}: compiled Native plan disagrees with the benchmark request")
                if args.gpu_layers and "--plugin" in args.native_arg and not declaration.get("plugin_partitions"):
                    raise ValueError(f"{plan}: Native GPU comparison requires a compiled plugin partition")
                processes[kind]["plan_sha256"] = plan_digest
        metrics = processes["native"]["median_tok_s"]
        ratios = {key: value / processes["llama"]["median_tok_s"][key] for key, value in metrics.items()}
        reports.append({
            "directory": str(pair_dir), "order": pair["order"], "processes": processes,
            "native_over_llama_tok_s": ratios, "complete_logits": compare_pair(pair_dir, steps, args),
        })

    for path, before in files.items():
        if identity(path) != before:
            raise ValueError(f"{path}: input changed during measurement; rerun with immutable inputs")

    passed = all(not row["failed_values"] for pair in reports for row in pair["complete_logits"])
    result = {
        "status": "passed" if passed else "failed complete F32 logits tolerance",
        "timing_scope": "Synchronous forwards through Host logits; excludes model load, reset, sampling, and file I/O.",
        "memory_scope": "Process-lifetime peak RSS only; includes warmups and excludes GPU memory accounting.",
        "logits_scope": "Complete F32 vocabulary at every step of the first timed run in each process pair.",
        "median_tok_s": {
            kind: {metric: statistics.median(values) for metric, values in by_metric.items()}
            for kind, by_metric in all_rates.items()
        },
        "median_paired_native_over_llama_tok_s": {
            metric: statistics.median(pair["native_over_llama_tok_s"][metric] for pair in reports)
            for metric in all_rates["native"]
        },
        "pairs": reports,
    }
    write_json(out / "comparison.json", result)
    return result


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "native-probe", "llama-probe", "out"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--host-bytes", type=int, required=True, help="Native backing allowance")
    cli.add_argument("--context", type=int, default=64)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--gpu-layers", type=int, required=True, help="llama.cpp GPU layers; use 0 for CPU")
    cli.add_argument("--kv-storage", choices=("float32", "float16"),
                     help="require this GGUF K/V storage in both probes")
    cli.add_argument("--atol", type=float, required=True)
    cli.add_argument("--rtol", type=float, required=True)
    cli.add_argument("--pairs", type=int, default=2)
    cli.add_argument("--warmups", type=int, default=1)
    cli.add_argument("--runs", type=int, default=3)
    cli.add_argument("--decode-steps", type=int, default=12)
    cli.add_argument("--native-arg", action="append", default=[], metavar="ARG",
                     help="one argument to Native placement options, using --native-arg=ARG")
    cli.add_argument("--native-env", action="append", default=[], metavar="NAME=VALUE",
                     help="record and set one Native NXRT_* or ONNX_GENAI_* override")
    cli.add_argument("tokens", nargs="+", type=int, help="explicit token IDs; the last ID is repeated during decode")
    return cli


def main():
    try:
        result = run(parser().parse_args())
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        print(f"GGUF benchmark: {error}", file=sys.stderr)
        return 1
    print(json.dumps({key: value for key, value in result.items() if key != "pairs"}, allow_nan=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
