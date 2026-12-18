"""Positive and adversarial provenance controls, never model-output substitutes."""
import copy
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock

import check_maintained_upstream_lints as entry
from maintained_lint import (
    Comparison, PACKAGES, ProvenanceError, diagnostic_signature, digest,
    extract_original, line_map, toml_text, workspace_context, compiled_dependency_closure, source_inventory, validate_minijinja_pair,
)


def warning(file="crates/nxrt-fancy-regex/src/lib.rs", line=2):
    return {"level": "warning", "message": "actual inherited diagnostic", "code": {"code": "clippy::example"},
            "spans": [{"file_name": file, "line_start": line, "line_end": line,
                       "column_start": 1, "column_end": 4, "byte_start": 4, "byte_end": 7,
                       "is_primary": True, "label": "Err variant is 128 bytes", "text": [],
                       "suggested_replacement": None, "suggestion_applicability": None}], "children": []}


class EvidenceLocationContract(unittest.TestCase):
    def test_default_evidence_does_not_precreate_cargo_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "workspace"
            root.mkdir()
            runner = Path(folder) / "runner"
            with mock.patch.object(entry, "ROOT", root), mock.patch.dict(os.environ, {"RUNNER_TEMP": str(runner)}):
                output = entry.evidence_directory(None)
                output.mkdir(parents=True)
                self.assertTrue(output.is_relative_to(runner.resolve()))
                self.assertFalse((root / "target").exists())
                self.assertFalse(entry.evidence_directory(None).exists())

    def test_explicit_evidence_path_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            requested = Path(folder) / "selected-proof"
            self.assertEqual(entry.evidence_directory(requested), requested.resolve())
            self.assertFalse(requested.exists())


class FailureSummaryContract(unittest.TestCase):
    def summary(self, text, limit=12_000):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "failure.log"
            log.write_text(text)
            return entry.failure_summary(log, limit)

    def test_cargo_rendered_error_keeps_code_and_source_location(self):
        rendered = "error[E0004]: non-exhaustive patterns\n --> crates/capi/src/lib.rs:42:7\n"
        text = json.dumps({"reason": "compiler-message", "message": {
            "level": "error", "rendered": rendered}})
        summary = self.summary(text)
        self.assertIn(rendered.rstrip(), summary)
        self.assertNotIn('"compiler-message"', summary)

    def test_non_json_command_failure_keeps_actual_tail(self):
        summary = self.summary("Compiling helper\nerror: linker failed with exit code 1\nld: missing symbol device_binding\n")
        self.assertIn("linker failed with exit code 1", summary)
        self.assertIn("missing symbol device_binding", summary)

    def test_both_json_and_text_failure_excerpts_are_bounded(self):
        rendered = "error[E0004]: missing match\n --> src/lib.rs:42:7\n" + "x" * 10_000
        for text in [rendered, json.dumps({"reason": "compiler-message", "message": {
                "level": "error", "rendered": rendered}})]:
            with self.subTest(json=text.startswith("{")):
                summary = self.summary(text, 512)
                self.assertLessEqual(len(summary), 512)
                self.assertIn("excerpt truncated", summary)



class ComparisonRefusalSummaryContract(unittest.TestCase):
    @staticmethod
    def rejected(reason="no remaining byte-original diagnostic occurrence", unit="actual unit"):
        return {"package_id": "path+file:///workspace/crates/maintained#example@1.0.0",
                "unit": unit, "reason": reason, "message": warning()}

    @classmethod
    def comparison(cls, **overrides):
        return {"status": "failed", "rejected": [cls.rejected()],
                "dependency_mismatch": {}, "inherited": [], **overrides}

    def test_new_warning_exposes_reason_lint_location_and_package_without_mutation(self):
        comparison = self.comparison()
        before = copy.deepcopy(comparison)
        text = entry.comparison_failure_summary(comparison, Path("/evidence/differential.json"))
        for value in ["1 rejected diagnostics", "no remaining byte-original", "clippy::example",
                      "actual inherited diagnostic", "src/lib.rs:2:1", "example@1.0.0",
                      "unit_sha256=", "/evidence/differential.json"]:
            self.assertIn(value, text)
        self.assertEqual(comparison, before)

    def test_unbound_nonmaintained_diagnostic_preserves_strict_refusal(self):
        row = self.rejected("non-maintained diagnostic; original literal -D warnings still applies", None)
        text = entry.comparison_failure_summary(self.comparison(rejected=[row]), Path("diff.json"))
        self.assertIn("unit_sha256=unbound", text)
        self.assertIn("literal -D warnings still applies", text)

    def test_dependency_only_failure_shows_actual_original_and_current_context(self):
        comparison = self.comparison(rejected=[], dependency_mismatch={
            "registry+https://index#dependency@1.0": {"original": ["default"], "current": ["changed-feature"]}})
        text = entry.comparison_failure_summary(comparison, Path("diff.json"))
        for value in ["0 rejected diagnostics", "1 dependency-context mismatches", "dependency@1.0",
                      "original=", "default", "current=", "changed-feature"]:
            self.assertIn(value, text)

    def test_large_refusal_is_bounded_and_source_newlines_are_quoted(self):
        row = self.rejected("unproved\n::error::not a workflow command " + "x" * 30_000)
        row["message"]["message"] = "y" * 30_000
        comparison = self.comparison(rejected=[row] * 100)
        for limit in [64, 512, 12_000]:
            text = entry.comparison_failure_summary(comparison, Path("diff.json"), limit)
            self.assertLessEqual(len(text), limit)
            self.assertIn("truncated", text)
            self.assertNotIn("\n::error::", text)
        self.assertIn("100 rejected diagnostics", entry.comparison_failure_summary(comparison, Path("diff.json")))

    def test_actual_refusal_gate_prints_detail_and_retains_complete_differential(self):
        comparison = self.comparison()
        with tempfile.TemporaryDirectory() as folder:
            differential = Path(folder) / "differential.json"
            data = json.dumps(comparison, indent=2).encode()
            differential.write_bytes(data)
            console = io.StringIO()
            with mock.patch.object(entry.sys, "stderr", console):
                with self.assertRaisesRegex(ProvenanceError, "new/unproved lint diagnostics"):
                    entry.require_comparison_passed(comparison, differential)
            self.assertIn("clippy::example", console.getvalue())
            self.assertIn("no remaining byte-original", console.getvalue())
            self.assertEqual(differential.read_bytes(), data)

    def test_pass_is_silent_and_does_not_become_a_refusal(self):
        console = io.StringIO()
        with mock.patch.object(entry.sys, "stderr", console):
            entry.require_comparison_passed(self.comparison(status="passed", rejected=[]), Path("diff.json"))
        self.assertEqual(console.getvalue(), "")


class DiagnosticContract(unittest.TestCase):
    def signature(self, message, source="fn a() {}\nold\n"):
        return diagnostic_signature(message, lambda _: (PACKAGES[1], "src/lib.rs"),
                                    lambda *_: line_map(source, source), lambda *_: ("real parsed declaration",))

    def test_exact_original_diagnostic_is_positive(self):
        message = warning()
        self.assertEqual(self.signature(message), self.signature(copy.deepcopy(message)))

    def test_larger_error_label_and_child_message_are_not_inherited(self):
        original = warning()
        changed = copy.deepcopy(original)
        changed["spans"][0]["label"] = "Err variant is 256 bytes"
        self.assertNotEqual(self.signature(original), self.signature(changed))
        original["children"] = [{"level": "note", "message": "128-byte variant", "spans": []}]
        changed = copy.deepcopy(original)
        changed["children"][0]["message"] = "256-byte variant"
        self.assertNotEqual(self.signature(original), self.signature(changed))

    def test_suggestion_and_highlight_changes_are_not_inherited(self):
        original = warning()
        for field, value in [("suggested_replacement", "different_new_expression"),
                             ("suggestion_applicability", "MachineApplicable"),
                             ("text", [{"text": "new source", "highlight_start": 1, "highlight_end": 4}])]:
            changed = copy.deepcopy(original)
            changed["spans"][0][field] = value
            self.assertNotEqual(self.signature(original), self.signature(changed))

    def test_new_secondary_and_macro_definition_sites_fail(self):
        original = warning()
        changed = copy.deepcopy(original)
        secondary = copy.deepcopy(original["spans"][0])
        secondary["line_start"] = secondary["line_end"] = 99
        changed["children"] = [{"message": "new definition", "level": "note", "spans": [secondary]}]
        with self.assertRaises(ProvenanceError):
            self.signature(changed)
        changed = copy.deepcopy(original)
        changed["spans"][0]["expansion"] = {"macro_decl_name": "m!", "span": original["spans"][0], "def_site_span": secondary}
        with self.assertRaises(ProvenanceError):
            self.signature(changed)

    def test_same_text_in_new_rust_owner_is_not_original(self):
        original = warning()
        a = diagnostic_signature(original, lambda _: (PACKAGES[1], "src/lib.rs"),
                                 lambda *_: {2: 2}, lambda *_: ("impl A", "method old"))
        b = diagnostic_signature(original, lambda _: (PACKAGES[1], "src/lib.rs"),
                                 lambda *_: {2: 2}, lambda *_: ("impl B", "method new"))
        self.assertNotEqual(a, b)

    def test_modified_primary_and_compiler_errors_never_pass(self):
        message = warning()
        with self.assertRaises(ProvenanceError):
            diagnostic_signature(message, lambda _: (PACKAGES[1], "src/lib.rs"),
                                 lambda *_: {1: 1}, lambda *_: ())
        message["level"] = "error"
        with self.assertRaises(ProvenanceError):
            self.signature(message)

    def test_line_mapping_does_not_normalize_literal_bytes_or_crlf(self):
        self.assertEqual(line_map("old\n", "// insertion\nold\n"), {2: 1})
        self.assertEqual(line_map("old\r\n", "old\n"), {})
        self.assertEqual(line_map('let x = "a";\n', 'let x = "b";\n'), {})


class CargoRouting(unittest.TestCase):
    def test_other_primaries_keep_literal_deny_and_full_entry_has_no_skip(self):
        command = ["cargo", "clippy", "-p", PACKAGES[0], "-p", "nxrt-engine", "--", "-D", "warnings"]
        result, routed = entry.strict_remaining(command)
        self.assertEqual(routed, [PACKAGES[0]])
        self.assertIn("nxrt-engine", result)
        self.assertNotIn(PACKAGES[0], result)
        self.assertEqual(result[-3:], ["--", "-D", "warnings"])
        self.assertIn("--no-deps", result)
        with self.assertRaises(ProvenanceError):
            entry.cargo_parts(["cargo", "clippy", "--no-deps", "--", "-D", "warnings"])

    def test_only_maintained_primary_is_routed_not_an_empty_strict_pass(self):
        result, routed = entry.strict_remaining(["cargo", "clippy", "-p", PACKAGES[1], "--", "-Dwarnings"])
        self.assertIsNone(result)
        self.assertEqual(routed, [PACKAGES[1]])

    def test_workspace_still_routes_real_other_primaries_with_explicit_fork(self):
        command = ["cargo", "clippy", "--workspace", "-p", PACKAGES[0], "--", "-D", "warnings"]
        result, routed = entry.strict_remaining(command)
        self.assertIsNotNone(result)
        self.assertEqual(routed, [PACKAGES[0]])
        self.assertIn("--workspace", result)
        self.assertIn("--no-deps", result)
        self.assertNotIn("-p", result)
        self.assertEqual(result[-3:], ["--", "-D", "warnings"])
        excluded = [result[index + 1] for index, value in enumerate(result) if value == "--exclude"]
        self.assertCountEqual(excluded, PACKAGES)
        self.assertEqual(command, ["cargo", "clippy", "--workspace", "-p", PACKAGES[0], "--", "-D", "warnings"])

    def test_serial_capture_is_explicit_and_parallel_or_implicit_jobs_are_refused(self):
        for selection in (["-j", "1"], ["--jobs", "1"], ["-j1"], ["--jobs=1"]):
            entry.require_serial_collection(["cargo", "clippy", *selection])
        for selection in ([], ["-j", "2"], ["-j1", "-j2"]):
            with self.assertRaises(ProvenanceError):
                entry.require_serial_collection(["cargo", "clippy", *selection])

    def test_raw_collection_removes_deny_only_and_strict_env_stays_unchanged(self):
        env = {"RUSTFLAGS": "-C debuginfo=0 -D warnings --cfg legitimate", "CARGO_ENCODED_RUSTFLAGS": "--cfg\x1flegitimate\x1f-Dwarnings"}
        raw = entry.raw_environment(env)
        self.assertIn("-D warnings", env["RUSTFLAGS"])
        self.assertNotIn("-D warnings", raw["RUSTFLAGS"])
        self.assertIn("--cfg legitimate", raw["RUSTFLAGS"])
        self.assertEqual(raw["CARGO_ENCODED_RUSTFLAGS"], "--cfg\x1flegitimate")
        self.assertNotIn("allow", json.dumps(raw))
        self.assertNotIn("cap-lints", json.dumps(raw))

    def test_native_default_deny_is_collected_without_allow_or_strict_mutation(self):
        strict = ["cargo", "clippy", "-p", "nxrt-engine", "--", "-D", "warnings"]
        original = strict.copy()
        raw = entry.collection_command(strict)
        self.assertEqual(strict, original)
        self.assertEqual(raw[-3:], ["--", "-W", "clippy::reversed_empty_ranges"])
        self.assertEqual(raw[:-3], strict[:-3])
        self.assertNotIn("allow", json.dumps(raw))
        self.assertNotIn("cap-lints", json.dumps(raw))
        remaining, _ = entry.strict_remaining(strict)
        self.assertEqual(remaining[-3:], ["--", "-D", "warnings"])
        self.assertEqual(entry.COLLECTION_DEFAULT_DENY_LINTS, ("clippy::reversed_empty_ranges",))

    def test_caps_and_missing_deny_are_refused(self):
        for command in [["cargo", "clippy"], ["cargo", "clippy", "--", "--cap-lints=allow", "-Dwarnings"]]:
            with self.assertRaises(ProvenanceError):
                entry.cargo_parts(command)


class SourceArchive(unittest.TestCase):
    def archive(self, members):
        output = io.BytesIO()
        with tarfile.open(fileobj=output, mode="w:gz") as archive:
            for name, value, kind in members:
                info = tarfile.TarInfo(name)
                if kind == "symlink":
                    info.type = tarfile.SYMTYPE
                    info.linkname = "elsewhere"
                    archive.addfile(info)
                else:
                    info.size = len(value)
                    archive.addfile(info, io.BytesIO(value))
        return output.getvalue()

    def test_real_original_hash_is_required_before_extract(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            blob = self.archive([("p/Cargo.toml", b'[package]\nname="p"\nversion="0.0.0"\n', "file"), ("p/src/lib.rs", b"pub fn old() {}\n", "file")])
            source = root / "source.crate"
            source.write_bytes(blob)
            result = extract_original(source, digest(blob), root / "out")
            self.assertEqual(result["src/lib.rs"], digest(b"pub fn old() {}\n"))
            with self.assertRaises(ProvenanceError):
                extract_original(source, "0" * 64, root / "wrong")

    def test_traversal_and_nonregular_members_are_refused(self):
        for name, kind in [("p/../escape", "file"), ("p/src/lib.rs", "symlink")]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                blob = self.archive([(name, b"bad", kind)])
                source = root / "source.crate"
                source.write_bytes(blob)
                with self.assertRaises(ProvenanceError):
                    extract_original(source, digest(blob), root / "out")

    def test_manifest_roundtrip_keeps_versions_features_targets_and_workspace(self):
        value = {"package": {"name": "real", "version": {"workspace": True}},
                 "dependencies": {"renamed": {"package": "original", "version": "=1.2.3", "features": ["real"], "default-features": False}},
                 "test": [{"name": "real", "path": "tests/real.rs", "harness": False}]}
        import tomllib
        self.assertEqual(tomllib.loads(toml_text(value)), value)


class WorkspaceProof(unittest.TestCase):
    def test_target_or_build_dependency_role_change_is_not_equal(self):
        metadata = {"packages": [{"name": "actual", "version": "0.0.0", "targets": [{"name": "actual", "kind": ["lib"], "src_path": "/current/src/lib.rs"}], "dependencies": [{"name": "dep", "kind": None}], "features": {}, "edition": "2024", "rust_version": "1.98", "links": None}]}
        copied = copy.deepcopy(metadata)
        copied["packages"][0]["targets"][0]["src_path"] = "/original/src/lib.rs"
        self.assertEqual(workspace_context(metadata, Path("/current")), workspace_context(copied, Path("/original")))
        copied["packages"][0]["dependencies"][0]["kind"] = "build"
        self.assertNotEqual(workspace_context(metadata, Path("/current")), workspace_context(copied, Path("/original")))
        copied = copy.deepcopy(metadata)
        copied["packages"][0]["targets"][0]["kind"] = ["proc-macro"]
        self.assertNotEqual(workspace_context(metadata, Path("/current")), workspace_context(copied, Path("/current")))

    def test_no_observed_compiler_units_refuses_an_empty_proof(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "Cargo.lock").write_text('version = 4\npackage = []\n')
            log = root / "none.jsonl"
            log.write_text("")
            with self.assertRaises(ProvenanceError):
                compiled_dependency_closure(root, log)

class CompleteSourceInventory(unittest.TestCase):
    def git(self, root, *arguments):
        return subprocess.check_output(["git", "-C", str(root), *arguments], stderr=subprocess.STDOUT, text=True).strip()

    def initialize(self, root):
        self.git(root, "init", "-q")
        (root / "lib.rs").write_text("pub fn original() {}\n")

    def test_new_ignored_auto_test_and_executable_change_are_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            (root / ".gitignore").write_text("tests/*.rs\ntarget/\n")
            initial = source_inventory(root)
            (root / "tests").mkdir()
            (root / "tests/new.rs").write_text("#[test] fn new() {}\n")
            self.assertNotEqual(initial, source_inventory(root))
            (root / "tests/new.rs").unlink()
            self.assertEqual(initial, source_inventory(root))
            (root / "lib.rs").chmod(0o755)
            self.assertNotEqual(initial, source_inventory(root))

    def test_tracked_nested_target_and_cache_named_inputs_are_not_build_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            inputs = ["tests/workflow/target/model.onnx.textproto", "target/tracked.rs", "nested/.cache/input.rs"]
            for name in inputs:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("original")
                self.git(root, "add", "-f", name)
            (root / "target/generated.rs").write_text("untracked build output")
            initial = source_inventory(root)
            self.assertTrue(set(inputs) <= set(initial))
            self.assertNotIn("target/generated.rs", initial)
            (root / inputs[0]).write_text("changed graph")
            self.assertNotEqual(initial, source_inventory(root))
            (root / "target/generated.rs").write_text("changed build output")
            changed = source_inventory(root)
            (root / "target/generated.rs").unlink()
            self.assertEqual(changed, source_inventory(root))

    def test_retargeted_file_link_changes_even_for_identical_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            (root / "other.rs").write_bytes((root / "lib.rs").read_bytes())
            (root / "alias.rs").symlink_to("lib.rs")
            initial = source_inventory(root)
            (root / "alias.rs").unlink()
            (root / "alias.rs").symlink_to("other.rs")
            self.assertNotEqual(initial, source_inventory(root))

    def test_ignored_directory_referent_is_refused_not_assumed_in_inventory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            (root / "target/generated").mkdir(parents=True)
            (root / "target/generated/hidden.rs").write_text("pub fn hidden() {}")
            (root / "source-link").symlink_to("target/generated", target_is_directory=True)
            with self.assertRaises(ProvenanceError):
                source_inventory(root)

    def test_gitlink_pins_head_and_rejects_dirty_nested_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.initialize(root)
            nested = root / "nested"
            nested.mkdir()
            self.initialize(nested)
            self.git(nested, "add", "lib.rs")
            self.git(nested, "-c", "user.name=Lint fixture", "-c", "user.email=lint@example.invalid", "commit", "-qm", "source fixture")
            oid = self.git(nested, "rev-parse", "HEAD")
            self.git(root, "update-index", "--add", "--cacheinfo", "160000," + oid + ",nested")
            first = source_inventory(root)
            self.assertEqual(first["nested"]["oid"], oid)
            self.assertEqual(first["nested"]["state"], "clean")
            (nested / "lib.rs").write_text("pub fn modified() {}")
            with self.assertRaises(ProvenanceError):
                source_inventory(root)

class CompilerUnitFixture:
    """Compiler-provenance fixture only; never an inference/model-output substitute."""
    def __init__(self, root):
        self.root = root
        self.relative = Path("crates") / PACKAGES[1] / "src/lib.rs"
        self.source = root / self.relative
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b"fn a() {}\nold\n")
        self.directory = root / "trace"
        self.directory.mkdir()
        self.log = root / "cargo.jsonl"
        self.package = {"name": PACKAGES[1], "version": "0.1.0", "id": "path+" + self.source.parent.parent.as_uri() + "#0.1.0",
                        "manifest_path": str(self.source.parent.parent / "Cargo.toml"), "targets": []}
        self.metadata = {"packages": [self.package]}

    def write(self, registry_features=("actual",), message=None, *, test=False, own_features=("own",), kind="lib", harness=None):
        for path in self.directory.iterdir():
            path.unlink()
        target = {"kind": [kind], "name": "fancy_regex", "crate_types": ["lib"], "edition": "2021", "src_path": str(self.source)}
        self.package["targets"] = [target]
        output = self.root / "target/debug/deps" / ("libfancy_regex" + ("_test" if test else "") + ".rmeta")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"compiler fixture metadata only")
        artifact = {"reason": "compiler-artifact", "package_id": self.package["id"], "manifest_path": self.package["manifest_path"],
                    "features": list(own_features), "target": target, "profile": {"test": test}, "filenames": [str(output)]}
        registry = {"reason": "compiler-artifact", "package_id": "registry+https://example.invalid#index@1.0.0", "features": list(registry_features),
                    "target": {"kind": ["lib"], "name": "index", "crate_types": ["lib"], "edition": "2021"}, "profile": {"test": False}}
        message = warning() if message is None else message
        rows = [registry, artifact, {"reason": "compiler-message", "package_id": self.package["id"], "target": target, "message": message}]
        self.log.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        argv = ["rustc", "--crate-name", "fancy_regex", str(self.source), "--edition", "2021", "--emit=metadata", "--out-dir", str(output.parent)]
        for feature in own_features:
            argv += ["--cfg", "feature=" + json.dumps(feature)]
        if test if harness is None else harness:
            argv.append("--test")
        stderr = self.directory / "unit-1.stderr"
        stderr.write_text(json.dumps({"$message_type": "artifact", "artifact": str(output), "emit": "metadata"}) + "\n" + json.dumps({"$message_type": "diagnostic", **message}) + "\n")
        unit = {"schema": 1, "argv": argv, "cwd": str(self.root), "environment": {"CARGO_PKG_NAME": self.package["name"],
                "CARGO_PKG_VERSION": self.package["version"], "CARGO_MANIFEST_DIR": str(self.source.parent.parent)},
                "stderr": str(stderr), "success": True, "exit_code": 0}
        (self.directory / "unit-1.json").write_text(json.dumps(unit))


class WholeComparison(unittest.TestCase):
    def compare(self, a, b, sources=None):
        if sources is None:
            sources = {package: {"original_files": {}} for package in PACKAGES}
            sources[PACKAGES[1]]["original_files"] = {"src/lib.rs": digest(b.source.read_bytes())}
        comparison = Comparison(a.root, b.root, sources, a.root / "unused-identical-source-parser")
        return comparison.compare(a.log, b.log, current_units=a.directory, original_units=b.directory,
                                  current_metadata=a.metadata, original_metadata=b.metadata)

    def test_exact_positive_then_registry_feature_and_new_code_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            top = Path(folder)
            a, b = CompilerUnitFixture(top / "current"), CompilerUnitFixture(top / "original")
            a.write(); b.write()
            self.assertEqual(self.compare(a, b)["status"], "passed")
            empty = {package: {"original_files": {}} for package in PACKAGES}
            self.assertEqual(self.compare(a, b, empty)["status"], "failed")
            sources = {package: {"original_files": {}} for package in PACKAGES}
            sources[PACKAGES[1]]["original_files"] = {"src/lib.rs": digest(b.source.read_bytes())}
            instance = Comparison(a.root, b.root, sources, top / "unused-parser")
            sources[PACKAGES[1]]["original_files"].clear()
            self.assertEqual(instance.compare(a.log, b.log, current_units=a.directory, original_units=b.directory,
                current_metadata=a.metadata, original_metadata=b.metadata)["status"], "passed", "origin authority cannot be mutated by the source catalog caller")
            with a.log.open("a") as stream:
                stream.write(json.dumps({"reason": "compiler-artifact", "package_id": "registry+https://example.invalid#extra@1.0.0", "features": [],
                    "target": {"kind": ["lib"], "name": "extra", "crate_types": ["lib"], "edition": "2021"}, "profile": {"test": False}}) + "\n")
            self.assertEqual(self.compare(a, b)["status"], "failed")
            a.write(registry_features=("actual", "extra-feature"))
            self.assertEqual(self.compare(a, b)["status"], "failed")
            a.write(message=warning(line=99))
            self.assertEqual(self.compare(a, b)["status"], "failed")

    @staticmethod
    def duplicate_actual_unit_diagnostic(fixture):
        rows = [json.loads(line) for line in fixture.log.read_text().splitlines()]
        with fixture.log.open("a") as stream:
            stream.write(json.dumps(rows[-1]) + "\n")
        stderr = fixture.directory / "unit-1.stderr"
        rows = [json.loads(line) for line in stderr.read_text().splitlines()]
        with stderr.open("a") as stream:
            stream.write(json.dumps(rows[-1]) + "\n")

    def test_same_unit_extra_identical_diagnostic_cannot_borrow_original_occurrence(self):
        with tempfile.TemporaryDirectory() as folder:
            a = CompilerUnitFixture(Path(folder) / "current")
            b = CompilerUnitFixture(Path(folder) / "original")
            a.write()
            b.write()
            self.duplicate_actual_unit_diagnostic(a)
            result = self.compare(a, b)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(len(result["inherited"]), 1)
            self.assertEqual(len(result["rejected"]), 1)
            self.assertEqual(result["original_diagnostic_occurrences"], 1)
            self.assertIn("no remaining byte-original diagnostic occurrence", result["rejected"][0]["reason"])
            self.assertTrue(result["current_unit_proof"]["cargo_diagnostic_multiplicities_exact"])

    def test_same_unit_original_duplicates_fund_only_their_actual_multiplicity(self):
        with tempfile.TemporaryDirectory() as folder:
            a = CompilerUnitFixture(Path(folder) / "current")
            b = CompilerUnitFixture(Path(folder) / "original")
            a.write()
            b.write()
            self.duplicate_actual_unit_diagnostic(a)
            self.duplicate_actual_unit_diagnostic(b)
            result = self.compare(a, b)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(len(result["inherited"]), 2)
            self.assertEqual(result["original_signatures"], 1)
            self.assertEqual(result["original_diagnostic_occurrences"], 2)
            self.duplicate_actual_unit_diagnostic(a)
            result = self.compare(a, b)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(len(result["inherited"]), 2)
            self.assertEqual(len(result["rejected"]), 1)

    def test_same_span_library_and_library_test_cannot_borrow_each_others_warning(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = CompilerUnitFixture(Path(folder) / "current"), CompilerUnitFixture(Path(folder) / "original")
            a.write(test=True); b.write(test=False)
            result = self.compare(a, b)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(len(result["inherited"]), 0)
            self.assertIn("exact actual package/target/profile.test/features", result["rejected"][0]["reason"])

    def test_same_span_feature_unit_is_not_a_maximum_feature_union(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = CompilerUnitFixture(Path(folder) / "current"), CompilerUnitFixture(Path(folder) / "original")
            a.write(own_features=("new-feature",)); b.write()
            self.assertEqual(self.compare(a, b)["status"], "failed")

    def test_missing_capture_cached_warning_and_tampered_target_are_not_zero_coverage(self):
        from maintained_lint_units import bind_compiler_units
        with tempfile.TemporaryDirectory() as folder:
            a = CompilerUnitFixture(Path(folder) / "current")
            a.write()
            (a.directory / "unit-1.json").unlink()
            with self.assertRaises(ProvenanceError):
                bind_compiler_units(a.directory, a.log, a.root, a.metadata)
            a.write()
            file = a.directory / "unit-1.json"
            unit = json.loads(file.read_text()); unit["argv"][unit["argv"].index("--crate-name") + 1] = "wrong_target"
            file.write_text(json.dumps(unit))
            with self.assertRaises(ProvenanceError):
                bind_compiler_units(a.directory, a.log, a.root, a.metadata)
            a.write()
            (a.directory / "unit-1.stderr").write_text(json.dumps({"$message_type": "diagnostic", **warning()}) + "\n")
            with self.assertRaises(ProvenanceError):
                bind_compiler_units(a.directory, a.log, a.root, a.metadata)

    def test_cargo_actual_profile_is_bound_by_emitted_artifact_not_harness_guess(self):
        from maintained_lint_units import bind_compiler_units
        with tempfile.TemporaryDirectory() as folder:
            a = CompilerUnitFixture(Path(folder) / "current")
            a.write(test=True, kind="bench", harness=False)
            bound, proof = bind_compiler_units(a.directory, a.log, a.root, a.metadata)
            context = json.loads(bound[0]["unit"])
            self.assertTrue(context["profile"]["test"])
            self.assertFalse(context["compiler_test_harness"])
            self.assertTrue(proof["cargo_diagnostic_multiplicities_exact"])

    def test_cargo_staged_build_script_requires_same_directory_complete_link_bytes(self):
        from maintained_lint_units import emitted_artifact_matches
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            emitted = root / "build_script_build-hash"
            staged = root / "build-script-build"
            emitted.write_bytes(b"complete compiler executable")
            staged.write_bytes(emitted.read_bytes())
            row = {"target": {"kind": ["custom-build"]}, "filenames": [str(staged)]}
            self.assertTrue(emitted_artifact_matches(row, {emitted}, {emitted}, root))
            self.assertFalse(emitted_artifact_matches(row, {emitted}, set(), root))
            row["target"]["kind"] = ["lib"]
            self.assertFalse(emitted_artifact_matches(row, {emitted}, {emitted}, root))
            row["target"]["kind"] = ["custom-build"]
            staged.write_bytes(b"different compiler executable")
            self.assertFalse(emitted_artifact_matches(row, {emitted}, {emitted}, root))
            elsewhere = root / "other"
            elsewhere.mkdir()
            copied = elsewhere / staged.name
            copied.write_bytes(emitted.read_bytes())
            row["filenames"] = [str(copied)]
            self.assertFalse(emitted_artifact_matches(row, {emitted}, {emitted}, root))

    def test_compiler_warning_summary_requires_exact_source_count_and_shape(self):
        from maintained_lint_units import source_diagnostics
        source = {"$message_type": "diagnostic", **warning()}
        summary = {"$message_type": "diagnostic", "message": "1 warning emitted",
                   "code": None, "level": "warning", "spans": [], "children": []}
        self.assertEqual(source_diagnostics([source, summary]), [source])
        with self.assertRaises(ProvenanceError):
            source_diagnostics([summary])
        with self.assertRaises(ProvenanceError):
            source_diagnostics([source, summary, summary])
        real = {**summary, "code": {"code": "clippy::real", "explanation": None}}
        self.assertEqual(source_diagnostics([real]), [real])
        with_span = {**summary, "spans": source["spans"]}
        self.assertEqual(source_diagnostics([with_span]), [with_span])

    def test_unit_binding_is_independent_of_cargo_message_order(self):
        from maintained_lint_units import bind_compiler_units
        with tempfile.TemporaryDirectory() as folder:
            a = CompilerUnitFixture(Path(folder) / "current")
            a.write(test=False)
            normal_rows = [json.loads(line) for line in a.log.read_text().splitlines()]
            normal_unit = json.loads((a.directory / "unit-1.json").read_text())
            normal_stderr = (a.directory / "unit-1.stderr").read_bytes()
            a.write(test=True)
            test_rows = [json.loads(line) for line in a.log.read_text().splitlines()]
            normal_unit["stderr"] = str(a.directory / "unit-2.stderr")
            (a.directory / "unit-2.stderr").write_bytes(normal_stderr)
            (a.directory / "unit-2.json").write_text(json.dumps(normal_unit))
            rows = [test_rows[-1], normal_rows[-1], normal_rows[1], test_rows[1], normal_rows[0]]
            a.log.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            bound, proof = bind_compiler_units(a.directory, a.log, a.root, a.metadata)
            self.assertEqual({json.loads(row["unit"])["profile"]["test"] for row in bound}, {False, True})
            self.assertEqual(proof["units_bound"], 2)
            self.assertEqual(proof["diagnostics_bound"], 2)

    def test_actual_extern_feature_binding_cannot_use_the_other_units_registry_union(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = CompilerUnitFixture(Path(folder) / "current"), CompilerUnitFixture(Path(folder) / "original")
            for fixture, selected in ((a, "a"), (b, "b")):
                fixture.write()
                rows = [json.loads(line) for line in fixture.log.read_text().splitlines()]
                for feature in ("a", "b"):
                    output = fixture.root / ("index_" + feature + ".rmeta")
                    output.write_bytes(b"compiler dependency fixture only")
                    row = copy.deepcopy(rows[0]); row["features"] = [feature]; row["filenames"] = [str(output)]
                    rows.append(row)
                unit_file = fixture.directory / "unit-1.json"
                unit = json.loads(unit_file.read_text()); unit["argv"] += ["--extern", "index=" + str(fixture.root / ("index_" + selected + ".rmeta"))]
                unit_file.write_text(json.dumps(unit))
                fixture.log.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            result = self.compare(a, b)
            self.assertEqual(result["dependency_mismatch"], {})
            self.assertEqual(result["status"], "failed", "the global feature union must not lend a different extern binding to a diagnostic")

    def test_unit_binding_decodes_utf8_diagnostics_under_non_utf8_default_locale(self):
        from maintained_lint_units import bind_compiler_units
        with tempfile.TemporaryDirectory() as folder:
            a = CompilerUnitFixture(Path(folder) / "current")
            message = warning()
            span_text = "/// matches ☃ and\u2028line-sep"
            message["spans"][0]["text"] = [{"text": span_text, "highlight_start": 1, "highlight_end": len(span_text)}]
            a.write(message=message)
            # Emit raw UTF-8 JSON (like rustc/clippy-driver) with literal U+2028 and non-UTF-8 plain-text chatter.
            rows = [json.loads(line) for line in a.log.read_text(encoding="utf-8").splitlines()]
            a.log.write_bytes(b"plain chatter \xff\n" + ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n").encode("utf-8"))
            stderr_path = a.directory / "unit-1.stderr"
            stderr_rows = [json.loads(line) for line in stderr_path.read_text(encoding="utf-8").splitlines()]
            stderr_path.write_bytes(b"compiler chatter \xfe\xff\n" + ("\n".join(json.dumps(row, ensure_ascii=False) for row in stderr_rows) + "\n").encode("utf-8"))
            unit_path = a.directory / "unit-1.json"
            unit = json.loads(unit_path.read_text(encoding="utf-8"))
            unit["environment"]["RUSTFLAGS"] = "--cfg=snowman_☃"
            unit_path.write_bytes(json.dumps(unit, ensure_ascii=False).encode("utf-8"))
            real_read_text = Path.read_text

            def windows_cp1252_default(self_path, encoding=None, errors=None, *args, **kwargs):
                return real_read_text(self_path, encoding=encoding or "cp1252", errors=errors, *args, **kwargs)

            with mock.patch.object(Path, "read_text", windows_cp1252_default):
                bound, proof = bind_compiler_units(a.directory, a.log, a.root, a.metadata)
            self.assertTrue(proof["cargo_diagnostic_multiplicities_exact"])
            self.assertEqual(bound[0]["message"]["spans"][0]["text"][0]["text"], span_text)
            self.assertEqual(json.loads(bound[0]["unit"])["compiler_control_environment"]["RUSTFLAGS"], "--cfg=snowman_☃")

    def test_corrupted_utf8_in_structured_record_fails_closed(self):
        from maintained_lint_units import bind_compiler_units
        with tempfile.TemporaryDirectory() as folder:
            a = CompilerUnitFixture(Path(folder) / "current")
            a.write()
            a.log.write_bytes(a.log.read_bytes() + b'{"reason":"compiler-message","bad":"\xff"}\n')
            with self.assertRaisesRegex(ProvenanceError, r"invalid UTF-8 in structured log record.*cargo\.jsonl:4"):
                bind_compiler_units(a.directory, a.log, a.root, a.metadata)

    def test_strict_json_lines_rejects_truncated_metadata_record(self):
        from maintained_lint import json_lines
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "metadata.log"
            log.write_bytes(b'{"packages":[],"workspace_members":[]}\n{"packages":[\n')
            with self.assertRaisesRegex(ProvenanceError, r"malformed JSON in structured log record.*metadata\.log:2"):
                list(json_lines(log, strict_json=True))

    def test_line_map_matches_rustc_lf_numbering_with_u2028(self):
        original = "// comment with \u2028 separator\nold\n"
        current = "// inserted\n// comment with \u2028 separator\nold\n"
        self.assertEqual(line_map(original, current), {2: 1, 3: 2})

    def test_multiplicity_mismatch_reports_actionable_counts(self):
        from maintained_lint_units import bind_compiler_units
        with tempfile.TemporaryDirectory() as folder:
            a = CompilerUnitFixture(Path(folder) / "current")
            a.write()
            stderr_path = a.directory / "unit-1.stderr"
            rows = [json.loads(line) for line in stderr_path.read_text(encoding="utf-8").splitlines()]
            stderr_path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
            with self.assertRaises(ProvenanceError) as ctx:
                bind_compiler_units(a.directory, a.log, a.root, a.metadata)
            self.assertIn("cargo=1", str(ctx.exception))
            self.assertIn("captured=0", str(ctx.exception))
            self.assertIn("cargo_only=1", str(ctx.exception))
            self.assertIn("captured_only=0", str(ctx.exception))

    def test_transformed_source_authority_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(ProvenanceError):
                Comparison(root, root, {PACKAGES[0]: {"original_files": {}, "derived_files": {}}}, root / "unused")





class MiniJinjaTypedPairPolicy(unittest.TestCase):
    def graph(self, root):
        version="0.1.0-dev.6"
        def entry(name): return {"name":name,"version":version,"source":None,"manifest_path":str(root/"crates"/name/"Cargo.toml"),"dependencies":[]}
        core=entry("nxrt-minijinja");contrib=entry("nxrt-minijinja-contrib");ort=entry("nxrt-ort");owner=entry("nxrt-model-io")
        def edge(target,alias,kind=None): return {"name":target["name"],"rename":alias,"kind":kind,"path":str(Path(target["manifest_path"]).parent),"source":None,"req":"="+version}
        contrib["dependencies"]=[edge(core,"minijinja"),edge(core,"minijinja","dev")]
        owner["dependencies"]=[edge(core,"minijinja"),edge(contrib,"minijinja-contrib")]
        ort["dependencies"]=[edge(owner,"nxrt-model-io")]
        return {"packages":[core,contrib,ort,owner]}
    def test_exact_current_and_original_pair_share_each_own_canonical_type(self):
        for root in (Path('/current'),Path('/original')):
            validate_minijinja_pair(self.graph(root),root)
        self.assertEqual(PACKAGES[-2:],("nxrt-minijinja","nxrt-minijinja-contrib"))
    def test_model_io_owns_templates_without_requiring_the_optional_ort_adapter(self):
        root = Path('/current')
        graph = self.graph(root)
        graph['packages'] = [p for p in graph['packages'] if p['name'] != 'nxrt-ort']
        validate_minijinja_pair(graph, root)

    def test_foreign_dev_source_registry_alias_or_second_implementation_refuses(self):
        root=Path('/current')
        for change in ('dev-source','dev-path','dev-version','dev-name','ort-path','owner-path','owner-version','owner-name','owner-source','owner-manifest','missing-owner','direct-ort','second','hidden-alias','missing-pair'):
            with self.subTest(change=change):
                graph=self.graph(root);core,contrib,ort,owner=graph['packages']
                if change=='dev-source':contrib['dependencies'][1]['source']='registry+https://example.invalid'
                elif change=='dev-path':contrib['dependencies'][1]['path']='/other/core'
                elif change=='dev-version':contrib['dependencies'][1]['req']='^3.1'
                elif change=='dev-name':contrib['dependencies'][1]['name']='minijinja'
                elif change=='ort-path':ort['dependencies'][0]['path']='/other/core'
                elif change=='owner-path':owner['dependencies'][0]['path']='/other/core'
                elif change=='owner-version':owner['dependencies'][1]['req']='^3.1'
                elif change=='owner-name':owner['dependencies'][0]['name']='other-core'
                elif change=='owner-source':ort['dependencies'][0]['source']='registry+https://example.invalid'
                elif change=='owner-manifest':owner['manifest_path']='/other/owner/Cargo.toml'
                elif change=='missing-owner':graph['packages'].remove(owner)
                elif change=='direct-ort':ort['dependencies'].append(copy.deepcopy(owner['dependencies'][0]))
                elif change=='second':graph['packages'].append(copy.deepcopy(core))
                elif change=='hidden-alias':ort['dependencies'].append({'name':'minijinja','rename':'sneaky','kind':None,'source':'registry+https://example.invalid'})
                else:graph['packages'].remove(core)
                with self.assertRaises(ProvenanceError):validate_minijinja_pair(graph,root)
    def test_only_explicit_packages_have_source_authority_and_new_code_is_not_inherited(self):
        with self.assertRaisesRegex(ProvenanceError,'unlisted'):
            Comparison(Path('/current'),Path('/original'),{'seventh-fork':{'original_files':{}}},Path('/unused'))
        with self.assertRaisesRegex(ProvenanceError,'new or modified'):
            diagnostic_signature(warning(),lambda _:('nxrt-minijinja','src/value/object.rs'),lambda *_:{},lambda *_:())
    def test_new_pair_routing_keeps_literal_deny_for_every_other_primary(self):
        command = [
            "cargo", "clippy", "-p", "nxrt-minijinja", "-p", "nxrt-minijinja-contrib",
            "-p", "nxrt-ort", "-p", "nxrt-toktrie-hf-tokenizers", "--", "-Dwarnings",
        ]
        strict, routed = entry.strict_remaining(command)
        self.assertEqual(routed, ["nxrt-minijinja", "nxrt-minijinja-contrib"])
        self.assertIn("nxrt-ort", strict)
        self.assertIn("nxrt-toktrie-hf-tokenizers", strict)
        self.assertEqual(strict[-1], "-Dwarnings")


if __name__ == "__main__":
    unittest.main()
