#!/usr/bin/env python3
"""Use completed Cargo compiler events for Drift's cross-build consumers."""
import argparse
import json
from pathlib import Path
import shutil
import sys


def completed_artifacts(events):
    finished = [e for e in events if e.get("reason") == "build-finished"]
    if len(finished) != 1 or finished[0].get("success") is not True:
        raise ValueError("expected one successful Cargo build-finished event; fix the build before consuming artifacts")
    return [e for e in events if e.get("reason") == "compiler-artifact"]


def rustc_arguments(events, target_directory, names):
    """Exact target rlibs plus all current dependency search directories."""
    target_directory = Path(target_directory).resolve()
    selected = {name: set() for name in names}
    directories = set()
    for event in completed_artifacts(events):
        name = event.get("target", {}).get("name")
        for filename in event.get("filenames", []):
            path = Path(filename).resolve()
            directories.add(path.parent)
            if name in selected and path.suffix == ".rlib" and path.is_relative_to(target_directory):
                selected[name].add(path)
    arguments = []
    for name, paths in selected.items():
        if len(paths) != 1:
            raise ValueError(f"expected one target rlib for {name!r} under {target_directory}, got {sorted(map(str, paths))}; build the same target/package scope and preserve its outputs")
        path = next(iter(paths))
        if not path.is_file():
            raise ValueError(f"Cargo rlib is missing: {path}; preserve the completed build outputs")
        arguments.extend(["--extern", f"{name}={path}"])
    for directory in sorted(directories):
        arguments.extend(["-L", f"dependency={directory}"])
    return arguments


def test_executable(events, name):
    paths = {
        Path(e["executable"]).resolve()
        for e in completed_artifacts(events)
        if e.get("target", {}).get("name") == name
        and e.get("target", {}).get("kind") == ["test"]
        and e.get("executable")
    }
    if len(paths) != 1:
        raise ValueError(f"expected one Cargo test executable for {name!r}, got {sorted(map(str, paths))}; select the intended --test target")
    path = next(iter(paths))
    if not path.is_file():
        raise ValueError(f"Cargo test executable is missing: {path}; preserve the completed build outputs")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    rustc = commands.add_parser("rustc-args")
    rustc.add_argument("events", type=Path)
    rustc.add_argument("target_directory", type=Path)
    rustc.add_argument("names", nargs="+")
    copy = commands.add_parser("copy-test")
    copy.add_argument("events", type=Path)
    copy.add_argument("name")
    copy.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        events = [json.loads(line) for line in args.events.read_text().splitlines() if line.strip()]
        if args.command == "rustc-args":
            arguments = rustc_arguments(events, args.target_directory, args.names)
            sys.stdout.buffer.write(b"".join(argument.encode() + b"\0" for argument in arguments))
        else:
            shutil.copy2(test_executable(events, args.name), args.destination)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Drift Cargo artifact selection failed: {error}\n")


if __name__ == "__main__":
    main()
