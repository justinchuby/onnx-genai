"""Synthetic Cargo output controls; no Cargo build or dynamic-library load."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_with_cpu_plugin_artifact as helper


class ArtifactSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "Cargo.toml"
        self.manifest.write_text("[package]\nname='current'\n")
        self.dll = self.root / "deps/libonnx_runtime_ep_cpu_plugin.so"
        self.dll.parent.mkdir()
        self.dll.write_bytes(b"synthetic cargo artifact, not a loadable DLL")
        self.artifact = {"reason": "compiler-artifact", "manifest_path": str(self.manifest), "target": {"name": "onnx_runtime_ep_cpu_plugin", "kind": ["lib"], "crate_types": ["lib", "cdylib"]}, "filenames": [str(self.dll), str(self.dll.with_suffix(".rlib"))], "features": ["dispatch_probe"]}
        self.finished = {"reason": "build-finished", "success": True}

    def select(self, events=None, code=0):
        return helper.select_plugin_artifact(events if events is not None else [self.artifact, self.finished], self.manifest, code)

    def test_actual_library_output_is_selected_even_when_fresh(self):
        self.artifact["fresh"] = True  # Cargo, not file age, proves validity.
        self.assertEqual(self.select(), self.dll.resolve())

    def test_failed_build_never_uses_existing_library(self):
        with self.assertRaisesRegex(ValueError, "exit 101"):
            self.select(code=101)
        with self.assertRaisesRegex(ValueError, "successful build-finished"):
            self.select([self.artifact, {"reason": "build-finished", "success": False}])

    def test_missing_or_duplicate_finish_is_rejected(self):
        for events in [[self.artifact], [self.artifact, self.finished, self.finished]]:
            with self.subTest(events=events), self.assertRaisesRegex(ValueError, "build-finished"):
                self.select(events)

    def test_wrong_manifest_and_non_library_do_not_authorize_stale_file(self):
        for field, value in [("manifest_path", str(self.root / "old/Cargo.toml")), ("target", {"name": "onnx_runtime_ep_cpu_plugin", "kind": ["test"], "crate_types": ["cdylib"]})]:
            artifact = copy.deepcopy(self.artifact)
            artifact[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "found 0"):
                self.select([artifact, self.finished])

    def test_rlib_only_does_not_authorize_top_level_stale_cdylib(self):
        self.artifact["filenames"] = [str(self.dll.with_suffix(".rlib"))]
        with self.assertRaisesRegex(ValueError, "found 0"):
            self.select()

    def test_ambiguous_artifacts_rejected_not_first_match(self):
        other = copy.deepcopy(self.artifact)
        other["filenames"] = [str(self.root / "other/libonnx_runtime_ep_cpu_plugin.so")]
        with self.assertRaisesRegex(ValueError, "found 2"):
            self.select([self.artifact, other, self.finished])

    def test_missing_file_rejected(self):
        self.dll.unlink()
        with self.assertRaisesRegex(ValueError, "artifact is missing"):
            self.select()

    def test_original_scope_and_environment_are_forwarded(self):
        import io
        import json
        from types import SimpleNamespace
        child = SimpleNamespace(stdout=io.StringIO("\n".join(map(json.dumps, [self.artifact, self.finished]))), wait=lambda: 0)
        context = unittest.mock.MagicMock()
        context.__enter__.return_value = child
        with patch.object(helper.subprocess, "Popen", return_value=context) as build, patch.object(helper, "select_plugin_artifact", return_value=self.dll), patch.dict(helper.os.environ, {"RUSTFLAGS": "--cfg actual_scope"}):
            args = ["--locked", "-p", "onnx-runtime-ep-cpu-plugin", "--all-features", "--release"]
            self.assertEqual(helper.run(args), self.dll)
        self.assertEqual(build.call_args.args[0], [helper.os.environ.get("CARGO", "cargo"), "test", *args, "--no-run", "--message-format=json"])
        # No explicit env replaces inheritance: caller's exact RUSTFLAGS and
        # Cargo scope apply; the workflow retains the original cargo test line.
        self.assertNotIn("env", build.call_args.kwargs)



if __name__ == "__main__":
    unittest.main()
