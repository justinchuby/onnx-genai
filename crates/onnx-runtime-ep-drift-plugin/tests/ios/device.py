#!/usr/bin/env python3
"""Stage, sign and launch a Drift qualification executable on a physical iOS device."""

import argparse
import hashlib
import json
import plistlib
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess


MODEL_SHA256 = "7a3eafc5fb6caed38b8a7176186791cd4424f2bdff6be2edbb485572d38d2f2b"
PROMPT = "1,42,314,209,15,7,91,12,813,23,45,99,107,32,77,93,41,122,583,41,21,7,11,44,18,23,91,437,16,71,202,51"
PLUGIN = "@executable_path/Frameworks/NxrtDriftPlugin.framework/NxrtDriftPlugin"
BACKEND = "@executable_path/Frameworks/NxrtDriftMetal.framework/NxrtDriftMetal"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_device_binary(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing iOS artifact {path}; unpack a complete drift-ios-arm64 artifact")
    archs = subprocess.run(
        ["xcrun", "lipo", "-archs", str(path)], check=True, capture_output=True, text=True
    ).stdout.split()
    build = subprocess.run(
        ["xcrun", "vtool", "-show-build", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    if archs != ["arm64"] or not any(line.strip() == "platform IOS" for line in build.splitlines()):
        raise ValueError(f"{path} must be an arm64 physical-iOS binary, not a simulator build")


def write_plist(path, fields):
    with path.open("xb") as stream:
        plistlib.dump(fields, stream, sort_keys=True)


def stage_framework(output, source, name, identifier):
    framework = output / "Frameworks" / f"{name}.framework"
    framework.mkdir(parents=True, exist_ok=False)
    binary = framework / name
    shutil.copy2(source, binary)
    subprocess.run(
        ["xcrun", "install_name_tool", "-id", f"@rpath/{name}.framework/{name}", str(binary)],
        check=True,
    )
    write_plist(
        framework / "Info.plist",
        {
            "CFBundleExecutable": name,
            "CFBundleIdentifier": identifier,
            "CFBundleName": name,
            "CFBundlePackageType": "FMWK",
            "CFBundleShortVersionString": "1.0",
            "CFBundleVersion": "1",
            "MinimumOSVersion": "17.0",
        },
    )
    return binary


def stage(args):
    if args.output.suffix != ".app":
        raise ValueError("--output must name a new .app directory")
    if not args.bundle_id or any(
        not part or any(not (c.isascii() and (c.isalnum() or c == "-")) for c in part)
        for part in args.bundle_id.split(".")
    ):
        raise ValueError("--bundle-id must use nonempty alphanumeric/hyphen components")
    executable = "strict_session" if args.kind == "session" else "ml_drift_decoder"
    binary = args.artifact_dir / executable
    plugin = args.artifact_dir / "libonnx_runtime_ep_drift_plugin.dylib"
    backend = args.artifact_dir / "libnxrt_drift_metal.dylib"
    for path in (binary, plugin, backend):
        verify_device_binary(path)
    if args.kind == "decoder":
        if args.model is None or not args.model.is_file():
            raise ValueError("--model must name the pinned FP32 SmolLM2 model for the decoder")
        if digest(args.model) != MODEL_SHA256:
            raise ValueError(f"{args.model} does not match the pinned FP32 SmolLM2 SHA-256")
    elif args.model is not None:
        raise ValueError("--model is only used for the decoder app")

    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(binary, args.output / executable)
    if args.model is not None:
        shutil.copy2(args.model, args.output / "model-inferred.onnx")
    staged_plugin = stage_framework(
        args.output, plugin, "NxrtDriftPlugin", args.bundle_id + ".plugin"
    )
    staged_backend = stage_framework(
        args.output, backend, "NxrtDriftMetal", args.bundle_id + ".metal"
    )
    write_plist(
        args.output / "Info.plist",
        {
            "CFBundleExecutable": executable,
            "CFBundleIdentifier": args.bundle_id,
            "CFBundleName": "NXRT Drift Qualification",
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": "1.0",
            "CFBundleVersion": "1",
            "CFBundleSupportedPlatforms": ["iPhoneOS"],
            "LSRequiresIPhoneOS": True,
            "MinimumOSVersion": "17.0",
            "UIDeviceFamily": [1, 2],
        },
    )
    provenance = {
        "kind": args.kind,
        "source_sha256": {path.name: digest(path) for path in (binary, plugin, backend)},
        "staged_sha256_before_signing": {
            executable: digest(args.output / executable),
            "plugin": digest(staged_plugin),
            "backend": digest(staged_backend),
        },
        "model_sha256": digest(args.model) if args.model is not None else None,
        "status": "physical-device signing and execution unverified",
    }
    (args.output / "nxrt-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for name in ("NxrtDriftPlugin", "NxrtDriftMetal"):
        subprocess.run(
            ["codesign", "--force", "--sign", "-", "--timestamp=none",
             str(args.output / "Frameworks" / f"{name}.framework")],
            check=True,
        )
    subprocess.run(["codesign", "--force", "--sign", "-", "--timestamp=none", str(args.output)], check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(args.output)], check=True)
    print(f"Staged {args.output}; install with a device provisioning profile and signing identity.")


def install(args):
    for path in (args.profile, args.entitlements, args.app / "Info.plist"):
        if not path.is_file():
            raise FileNotFoundError(f"Missing signing or application file {path}")
    with (args.app / "Info.plist").open("rb") as stream:
        bundle_id = plistlib.load(stream)["CFBundleIdentifier"]
    shutil.copy2(args.profile, args.app / "embedded.mobileprovision")
    for name in ("NxrtDriftPlugin", "NxrtDriftMetal"):
        subprocess.run(
            ["codesign", "--force", "--sign", args.identity, "--timestamp=none",
             str(args.app / "Frameworks" / f"{name}.framework")],
            check=True,
        )
    subprocess.run(
        ["codesign", "--force", "--sign", args.identity, "--entitlements",
         str(args.entitlements), "--timestamp=none", str(args.app)],
        check=True,
    )
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(args.app)], check=True)
    subprocess.run(
        ["xcrun", "devicectl", "device", "install", "app", "--device", args.device, str(args.app)],
        check=True,
    )
    print("Use the installed absolute .app path from the following output for the run phase.")
    subprocess.run(
        ["xcrun", "devicectl", "device", "info", "apps", "--device", args.device,
         "--bundle-id", bundle_id, "--include-container-paths", "--json-output", "-"],
        check=True,
    )


def run(args):
    remote = PurePosixPath(args.remote_bundle)
    if not remote.is_absolute() or remote.suffix != ".app" or ".." in remote.parts:
        raise ValueError("--remote-bundle must be the installed absolute .app path on the device")
    if args.repeats < 1 or args.timeout < 1:
        raise ValueError("--repeats and --timeout must be positive")
    env = {"NXRT_ML_DRIFT_BACKEND_LIBRARY": BACKEND}
    if args.kind == "session":
        env.update({"NXRT_ML_DRIFT_TEST_PLUGIN": PLUGIN, "NXRT_ML_DRIFT_TEST_DEVICE": "metal"})
        app_args = ["strict_session", "--exact", "--ignored", "--nocapture"]
    else:
        env.update({
            "NXRT_DECODER_REQUIRE_FULL_EP": "1",
            "NXRT_DRIFT_DECODE_STEPS": "2",
            "NXRT_DRIFT_SHARED_KV": "1",
        })
        app_args = ["model-inferred.onnx", PLUGIN, PROMPT, str(args.repeats), "metal"]
    command = [
        "xcrun", "devicectl", "device", "process", "launch", "--device", args.device,
        "--console", "--terminate-existing", "--timeout", str(args.timeout),
        "--working-directory", str(remote), "--environment-variables", json.dumps(env),
        args.bundle_id, "--", *app_args,
    ]
    with args.log.open("x") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    text = args.log.read_text(errors="replace")
    if completed.returncode:
        raise RuntimeError(f"Device launch exited {completed.returncode}; inspect {args.log}")
    if args.kind == "session":
        if "test result: ok. 1 passed; 0 failed;" not in text:
            raise RuntimeError(f"Strict Session test did not run and pass exactly once; inspect {args.log}")
    else:
        for phase in ("prefill", "decode_1", "decode_2"):
            if not re.search(
                rf"^{phase}: .*ep_partitions=1 observed_partition_calls=1 host_nodes=0 "
                r".*max_absolute_error=[\d.]+ next_token=\d+$",
                text, re.MULTILINE,
            ):
                raise RuntimeError(f"Missing strict {phase} placement/parity; inspect {args.log}")
    print(f"Strict iOS {args.kind} completed; device output: {args.log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    staging = phases.add_parser("stage")
    staging.add_argument("--kind", choices=("session", "decoder"), required=True)
    staging.add_argument("--artifact-dir", type=Path, required=True)
    staging.add_argument("--output", type=Path, required=True)
    staging.add_argument("--bundle-id", required=True)
    staging.add_argument("--model", type=Path)
    signing = phases.add_parser("install")
    for name in ("app", "profile", "entitlements"):
        signing.add_argument(f"--{name}", type=Path, required=True)
    signing.add_argument("--identity", required=True)
    signing.add_argument("--device", required=True)
    launching = phases.add_parser("run")
    launching.add_argument("--kind", choices=("session", "decoder"), required=True)
    launching.add_argument("--log", type=Path, required=True)
    for name in ("bundle-id", "device", "remote-bundle"):
        launching.add_argument(f"--{name}", required=True)
    launching.add_argument("--repeats", type=int, default=20)
    launching.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    {"stage": stage, "install": install, "run": run}[args.phase](args)


if __name__ == "__main__":
    main()
