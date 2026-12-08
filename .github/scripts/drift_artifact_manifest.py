#!/usr/bin/env python3
"""Record provenance and SHA-256 checksums for a Drift artifact bundle."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tomllib


ROOT = Path(__file__).resolve().parents[2]
MANIFEST_FILES = {"BUILD-METADATA.txt", "SHA256SUMS"}


def write_manifest(directory: Path, version: str, nxrt: str, drift: str, rustc: str) -> None:
    if not directory.is_dir():
        raise ValueError(f"Artifact directory does not exist: {directory}")
    files = []
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Artifact must not be a symlink: {path}")
        relative = path.relative_to(directory).as_posix()
        if path.is_file() and relative not in MANIFEST_FILES:
            if "\n" in relative or "\r" in relative:
                raise ValueError(f"Artifact filename contains a newline: {path}")
            files.append(path)
    if not files:
        raise ValueError(f"Artifact directory contains no files: {directory}")
    metadata = directory / "BUILD-METADATA.txt"
    metadata.write_text(
        f"nxrt_version={version}\nnxrt_commit={nxrt}\n"
        f"ml_drift_commit={drift}\nrustc={rustc}\n",
        encoding="utf-8",
        newline="\n",
    )
    files.append(metadata)
    files.sort(key=lambda path: path.relative_to(directory).as_posix())
    with (directory / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as sums:
        for path in files:
            digest = hashlib.sha256()
            with path.open("rb") as artifact:
                for block in iter(lambda: artifact.read(1024 * 1024), b""):
                    digest.update(block)
            sums.write(f"{digest.hexdigest()}  {path.relative_to(directory).as_posix()}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("drift_revision")
    args = parser.parse_args()
    with (ROOT / "Cargo.toml").open("rb") as manifest:
        version = tomllib.load(manifest)["workspace"]["package"]["version"]
    nxrt = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    rustc = subprocess.check_output(["rustc", "--version"], text=True).strip()
    write_manifest(args.directory, version, nxrt, args.drift_revision, rustc)


if __name__ == "__main__":
    main()
