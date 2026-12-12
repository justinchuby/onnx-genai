"""Build the CUDA EP plugin next to the nxrt extension for wheel packaging."""

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
PLUGIN_DIR = Path("nxrt_plugins")
BINARIES = {
    "linux": "libonnx_runtime_ep_cuda_plugin.so",
    "win32": "onnx_runtime_ep_cuda_plugin.dll",
}


def stage(binary: str) -> None:
    root = PROJECT.parents[1]
    target = root / "target"
    subprocess.run(
        [
            "cargo", "build", "--locked", "--release", "--target-dir", str(target),
            "-p", "onnx-runtime-ep-cuda-plugin", "--features", "cuda",
        ],
        cwd=root,
        check=True,
    )
    destination = PROJECT / PLUGIN_DIR
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target / "release" / binary, destination / binary)


def verify(wheelhouse: Path, binary: str) -> None:
    wheels = sorted(wheelhouse.glob("nxrt-*.whl"))
    if not wheels:
        raise SystemExit(f"No nxrt wheels in {wheelhouse}; build the CUDA wheels first.")
    expected = (PLUGIN_DIR / binary).as_posix()
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            matches = [entry for entry in archive.infolist() if entry.filename == expected]
            if len(matches) != 1 or not matches[0].file_size:
                raise SystemExit(
                    f"{wheel} must contain one nonempty {expected}; "
                    "run the CUDA plugin staging hook before building the wheel."
                )
        print(f"{wheel.name}: contains {expected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, metavar="WHEELHOUSE")
    args = parser.parse_args()
    if sys.platform not in BINARIES:
        parser.error("CUDA wheel staging and verification require Linux or Windows.")
    binary = BINARIES[sys.platform]
    if args.verify is None:
        stage(binary)
    else:
        verify(args.verify, binary)
