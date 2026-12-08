import hashlib
import json
import plistlib
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import device


class DeviceHostTests(unittest.TestCase):
    def test_simulator_binary_is_not_accepted_for_device_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / "binary"
            binary.write_bytes(b"fixture")
            replies = [
                subprocess.CompletedProcess([], 0, stdout="arm64\n"),
                subprocess.CompletedProcess([], 0, stdout="    platform IOSSIMULATOR\n"),
            ]
            with mock.patch.object(device.subprocess, "run", side_effect=replies):
                with self.assertRaisesRegex(ValueError, "physical-iOS binary"):
                    device.verify_device_binary(binary)

    def test_stage_decoder_embeds_fixture_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            for name in (
                "ml_drift_decoder",
                "libonnx_runtime_ep_drift_plugin.dylib",
                "libnxrt_drift_metal.dylib",
            ):
                (artifacts / name).write_bytes(name.encode())
            model = root / "model.onnx"
            model.write_bytes(b"fixture")
            model_sha = hashlib.sha256(b"fixture").hexdigest()
            app = root / "decoder.app"
            args = SimpleNamespace(
                kind="decoder", artifact_dir=artifacts, output=app,
                bundle_id="org.example.decoder", model=model,
            )
            with mock.patch.object(device, "MODEL_SHA256", model_sha), \
                    mock.patch.object(device, "verify_device_binary") as verify, \
                    mock.patch.object(device.subprocess, "run") as execute:
                device.stage(args)
            self.assertEqual(verify.call_count, 3)
            self.assertEqual((app / "model-inferred.onnx").read_bytes(), b"fixture")
            with (app / "Info.plist").open("rb") as stream:
                self.assertEqual(plistlib.load(stream)["CFBundleExecutable"], "ml_drift_decoder")
            provenance = json.loads((app / "nxrt-provenance.json").read_text())
            self.assertEqual(provenance["model_sha256"], model_sha)
            self.assertIn("physical-device signing and execution unverified", provenance["status"])
            self.assertEqual(sum(call.args[0][0] == "codesign" for call in execute.call_args_list), 4)

    def test_invalid_model_is_rejected_before_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model.onnx"
            model.write_bytes(b"wrong model")
            args = SimpleNamespace(
                kind="decoder", artifact_dir=root, output=root / "decoder.app",
                bundle_id="org.example.decoder", model=model,
            )
            with mock.patch.object(device, "verify_device_binary"):
                with self.assertRaisesRegex(ValueError, "pinned FP32 SmolLM2"):
                    device.stage(args)
            self.assertFalse(args.output.exists())

    def test_install_and_launch_remain_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            app = root / "session.app"
            (app / "Frameworks").mkdir(parents=True)
            with (app / "Info.plist").open("wb") as stream:
                plistlib.dump({"CFBundleIdentifier": "org.example.session"}, stream)
            profile = root / "profile"
            entitlements = root / "entitlements"
            profile.write_text("profile")
            entitlements.write_text("entitlements")
            commands = []

            def execute(command, **kwargs):
                commands.append(command)
                return subprocess.CompletedProcess(command, 0)

            args = SimpleNamespace(
                app=app, profile=profile, entitlements=entitlements,
                identity="test identity", device="device-id",
            )
            with mock.patch.object(device.subprocess, "run", side_effect=execute):
                device.install(args)
            self.assertTrue(any("install" in command for command in commands))
            self.assertTrue(any("--include-container-paths" in command for command in commands))
            self.assertFalse(any("launch" in command for command in commands))

            commands.clear()

            def launch(command, **kwargs):
                commands.append(command)
                kwargs["stdout"].write("test result: ok. 1 passed; 0 failed; 0 ignored;\n")
                return subprocess.CompletedProcess(command, 0)

            args = SimpleNamespace(
                kind="session", device="device-id", bundle_id="org.example.session",
                remote_bundle="/private/app/session.app", log=root / "session.log",
                repeats=1, timeout=60,
            )
            with mock.patch.object(device.subprocess, "run", side_effect=launch):
                device.run(args)
            self.assertEqual(len(commands), 1)
            self.assertIn("--working-directory", commands[0])
            self.assertIn("/private/app/session.app", commands[0])
            self.assertIn("--exact", commands[0])
            environment = json.loads(commands[0][commands[0].index("--environment-variables") + 1])
            self.assertEqual(environment["NXRT_ML_DRIFT_TEST_PLUGIN"], device.PLUGIN)

    def test_decoder_requires_all_three_strict_phases(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = SimpleNamespace(
                kind="decoder", device="device-id", bundle_id="org.example.decoder",
                remote_bundle="/private/app/decoder.app", log=Path(temporary) / "decoder.log",
                repeats=20, timeout=60,
            )

            def launch(command, **kwargs):
                for phase in ("prefill", "decode_1", "decode_2"):
                    kwargs["stdout"].write(
                        f"{phase}: ep_partitions=1 observed_partition_calls=1 host_nodes=0 "
                        "max_absolute_error=0.00001 next_token=42\n"
                    )
                return subprocess.CompletedProcess(command, 0)

            with mock.patch.object(device.subprocess, "run", side_effect=launch):
                device.run(args)
            args.log = Path(temporary) / "incomplete.log"

            def incomplete(command, **kwargs):
                kwargs["stdout"].write(
                    "prefill: ep_partitions=1 observed_partition_calls=1 host_nodes=0 "
                    "max_absolute_error=0.0 next_token=42\n"
                )
                return subprocess.CompletedProcess(command, 0)

            with mock.patch.object(device.subprocess, "run", side_effect=incomplete):
                with self.assertRaisesRegex(RuntimeError, "decode_1"):
                    device.run(args)

            args.remote_bundle = "relative/decoder.app"
            with self.assertRaisesRegex(ValueError, "installed absolute"):
                device.run(args)


if __name__ == "__main__":
    unittest.main()
