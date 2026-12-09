import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import drift_cargo_artifacts as artifacts


class CargoArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cargo artifacts ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.target = self.root / "wasm-target/release"
        self.finished = {"reason": "build-finished", "success": True}

    def file(self, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"artifact")
        return path

    def event(self, name, path, kind="lib", executable=None):
        return {"reason": "compiler-artifact", "target": {"name": name, "kind": [kind]},
                "filenames": [str(path)], "executable": str(executable) if executable else None}

    def test_current_graph_directories_include_transitive_and_host_outputs(self):
        for layout in ["deps", "build/crate/hash/out"]:
            with self.subTest(layout=layout):
                direct = self.file(f"wasm-target/release/{layout}/libdirect.rlib")
                transitive = self.file("wasm-target/release/build/transitive/hash/out/libtransitive.rlib")
                host = self.file("release/build/proc_macro/hash/out/libmacro.so")
                host_direct = self.file("release/deps/libdirect.rlib")
                self.file("wasm-target/release/deps/libdirect-stale.rlib")
                events = [self.event("direct", direct), self.event("transitive", transitive),
                          self.event("macro", host), self.event("direct", host_direct), self.finished]
                args = artifacts.rustc_arguments(events, self.target, ["direct"])
                self.assertEqual(args[:2], ["--extern", f"direct={direct}"])
                for path in [direct, transitive, host, host_direct]:
                    self.assertIn(f"dependency={path.parent}", args)
                self.assertNotIn("direct-stale", " ".join(args))

    def test_missing_ambiguous_and_deleted_rlibs_fail(self):
        first = self.file("wasm-target/release/build/a/out/libdirect.rlib")
        second = self.file("wasm-target/release/build/b/out/libdirect.rlib")
        for events in [[self.finished], [self.event("direct", first), self.event("direct", second), self.finished]]:
            with self.assertRaisesRegex(ValueError, "expected one target rlib.*direct"):
                artifacts.rustc_arguments(events, self.target, ["direct"])
        first.unlink()
        with self.assertRaisesRegex(ValueError, "rlib is missing"):
            artifacts.rustc_arguments([self.event("direct", first), self.finished], self.target, ["direct"])

    def test_incomplete_failed_or_multiple_finished_builds_fail(self):
        for events in [[], [{"reason": "build-finished", "success": False}], [self.finished, self.finished]]:
            with self.assertRaisesRegex(ValueError, "successful Cargo build-finished"):
                artifacts.rustc_arguments(events, self.target, ["direct"])
            with self.assertRaises(ValueError):
                artifacts.test_executable(events, "strict_session")

    def test_test_executable_uses_event_and_preserves_permissions(self):
        binary = self.file("android/release/build/package/hash/out/strict_session-hash")
        binary.chmod(0o755)
        events = [self.event("strict_session", binary, "test", binary), self.finished]
        source = self.root / "events.jsonl"
        source.write_text("\n".join(map(json.dumps, events)))
        destination = self.root / "strict_session"
        result = subprocess.run([sys.executable, artifacts.__file__, "copy-test", str(source),
                                 "strict_session", str(destination)], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(destination.read_bytes(), binary.read_bytes())
        self.assertTrue(os.access(destination, os.X_OK))

    def test_executable_refuses_wrong_kind_missing_and_ambiguous_outputs(self):
        first = self.file("android/release/build/a/out/strict_session")
        second = self.file("android/release/build/b/out/strict_session")
        for events in [[self.event("strict_session", first, "bin", first), self.finished],
                       [self.event("strict_session", first, "test", first),
                        self.event("strict_session", second, "test", second), self.finished]]:
            with self.assertRaisesRegex(ValueError, "expected one Cargo test executable"):
                artifacts.test_executable(events, "strict_session")
        first.unlink()
        with self.assertRaisesRegex(ValueError, "test executable is missing"):
            artifacts.test_executable([self.event("strict_session", first, "test", first), self.finished], "strict_session")

    def test_cli_arguments_are_nul_delimited_and_failure_publishes_nothing(self):
        library = self.file("wasm-target/release/build/with spaces\nand newline/out/libdirect.rlib")
        source = self.root / "events.jsonl"
        source.write_text("\n".join(map(json.dumps, [self.event("direct", library), self.finished])))
        command = [sys.executable, artifacts.__file__, "rustc-args", str(source), str(self.target)]
        result = subprocess.run(command + ["direct"], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(b"\0")[:2], [b"--extern", f"direct={library}".encode()])
        result = subprocess.run(command + ["direct", "missing"], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"missing", result.stderr)


if __name__ == "__main__":
    unittest.main()
