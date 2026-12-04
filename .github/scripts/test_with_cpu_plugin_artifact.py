#!/usr/bin/env python3
"""Prepare a test scope and print its actual CPU-plugin cdylib path."""

import json
import os
from pathlib import Path
import subprocess
import sys


def select_plugin_artifact(events, manifest, returncode):
    """Accept Cargo's actual current-manifest library output, never target scans."""
    if returncode != 0:
        raise ValueError(f"same-scope cargo test --no-run failed (exit {returncode}); fix the build before running tests")
    finished = [event for event in events if event.get("reason") == "build-finished"]
    if len(finished) != 1 or finished[0].get("success") is not True:
        raise ValueError("Cargo did not report exactly one successful build-finished; fix the artifact-producing command")
    candidates = set()
    for event in events:
        if event.get("reason") != "compiler-artifact":
            continue
        target = event.get("target", {})
        if Path(event.get("manifest_path", "")).resolve() != manifest.resolve():
            continue
        if target.get("name") != "onnx_runtime_ep_cpu_plugin" or "cdylib" not in target.get("crate_types", []):
            continue
        if not ({"lib", "cdylib"} & set(target.get("kind", []))):
            continue
        for filename in event.get("filenames", []):
            path = Path(filename)
            if path.suffix in {".so", ".dylib", ".dll"}:
                candidates.add(path.resolve())
    if len(candidates) != 1:
        raise ValueError(f"expected one current CPU-plugin cdylib from this test scope, found {len(candidates)}; ensure the scope includes onnx-runtime-ep-cpu-plugin and Cargo emits its library artifact")
    path = candidates.pop()
    if not path.is_file():
        raise ValueError(f"Cargo's CPU-plugin artifact is missing: {path}; preserve the completed build outputs before testing")
    return path


def run(args):
    if not args or any(arg.startswith("--message-format") or arg == "--no-run" or arg == "--" for arg in args):
        raise ValueError("pass the original cargo test arguments, without --no-run, --message-format, or test-binary arguments")
    root = Path(__file__).resolve().parents[2]
    manifest = root / "crates/onnx-runtime-ep-cpu-plugin/Cargo.toml"
    command = [os.environ.get("CARGO", "cargo"), "test", *args]
    # Inherit the identical cwd, environment (including RUSTFLAGS), package set,
    # features, target and profile for both commands. No standalone lib build.
    events = []
    with subprocess.Popen(command + ["--no-run", "--message-format=json"], cwd=root, stdout=subprocess.PIPE, text=True) as child:
        for line in child.stdout:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                print(line, end="", file=sys.stderr, flush=True)
                continue
            if event.get("reason") in {"compiler-artifact", "build-finished"}:
                events.append(event)
            if event.get("reason") == "compiler-message":
                rendered = event.get("message", {}).get("rendered")
                if rendered:
                    print(rendered, end="", file=sys.stderr, flush=True)
        returncode = child.wait()
    path = select_plugin_artifact(events, manifest, returncode)
    return path


if __name__ == "__main__":
    try:
        print(run(sys.argv[1:]), flush=True)
    except (ValueError, OSError) as error:
        print(f"CPU-plugin test artifact preparation failed: {error}", file=sys.stderr)
        sys.exit(1)
