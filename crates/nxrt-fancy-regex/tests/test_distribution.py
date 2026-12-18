"""Lightweight source/distribution simulations; these are not Cargo artifacts."""
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile
from unittest import mock
import contextlib
import io
import json
import hashlib
import tomllib
SPEC=importlib.util.spec_from_file_location("matcher_distribution",Path(__file__).parents[1]/"verify_distribution.py")
VERIFY=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(VERIFY)
ROOT=Path(__file__).parents[1]
class DistributionTests(unittest.TestCase):
    def test_pinned_source_archive_and_maintained_ledger(self):
        self.assertIn("src/budget.rs",VERIFY.verify_source(ROOT))
    def test_corrupt_archive_is_rejected_before_source_inspection(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/"crate";shutil.copytree(ROOT,source,ignore=shutil.ignore_patterns("__pycache__"))
            (source/"Cargo.toml").write_text((source/"Cargo.toml").read_text().replace("version.workspace = true",'version = "0.1.0-dev.6"'))
            with (source/"upstream/fancy-regex-0.17.0.crate").open("ab") as target:target.write(b"corrupt")
            with self.assertRaisesRegex(ValueError,"archive hash"):VERIFY.verify_source(source)
    def test_changed_source_cannot_reuse_old_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/"crate";shutil.copytree(ROOT,source,ignore=shutil.ignore_patterns("__pycache__"))
            (source/"Cargo.toml").write_text((source/"Cargo.toml").read_text().replace("version.workspace = true",'version = "0.1.0-dev.6"'))
            with (source/"src/budget.rs").open("a") as target:target.write("\n// changed\n")
            with self.assertRaisesRegex(ValueError,"maintained matcher source hashes"):VERIFY.verify_source(source)
    def test_registry_and_sdist_normalization_preserves_semantics(self):
        original=(ROOT/"Cargo.toml").read_bytes()
        normalized=original.replace(b"version.workspace = true",b'version = "0.1.0-dev.6"')
        VERIFY.validate_manifest(original,normalized,"0.1.0-dev.6")
        VERIFY.validate_manifest(original,original,"0.1.0-dev.6")
    def test_real_registry_shape_removes_only_authored_private_path(self):
        original=(ROOT/"Cargo.toml").read_bytes()
        normalized=original.replace(b"version.workspace = true",b'version = "0.1.0-dev.6"').replace(b'path = "../nxrt-regex-automata"\n',b"")
        self.assertNotEqual(normalized,original)
        VERIFY.validate_manifest(original,normalized,"0.1.0-dev.6")
        # Maturin's local dependency path is kept as authored, not discarded.
        VERIFY.validate_manifest(original,original,"0.1.0-dev.6")

    def test_registry_path_removal_cannot_redirect_version_features_or_source(self):
        original=(ROOT/"Cargo.toml").read_bytes()
        normalized=original.replace(b"version.workspace = true",b'version = "0.1.0-dev.6"').replace(b'path = "../nxrt-regex-automata"\n',b"")
        matcher_version = tomllib.loads(original.decode())["dependencies"]["regex-automata"]["version"]
        matcher_version_pin = f'version = "{matcher_version}"'.encode()
        for old,new in [(b'package = "nxrt-regex-automata"',b'package = "regex-automata"'),(matcher_version_pin,b'version = "=0.0.0"'),(b'"hybrid"',b'"changed-hybrid"'),(b'default-features = false',b'default-features = true')]:
            with self.subTest(old=old):
                changed=normalized.replace(old,new,1)
                self.assertNotEqual(changed,normalized)
                with self.assertRaisesRegex(ValueError,"dependencies"):
                    VERIFY.validate_manifest(original,changed,"0.1.0-dev.6")
        changed=normalized.replace(b'[dependencies.regex-automata]',b'[dependencies.regex-automata]\nregistry = "redirected"')
        with self.assertRaisesRegex(ValueError,"dependencies"):
            VERIFY.validate_manifest(original,changed,"0.1.0-dev.6")

    def test_normalization_never_weakens_ordinary_dependency_or_local_path_checks(self):
        original=(ROOT/"Cargo.toml").read_bytes()
        changed=original.replace(b'path = "../nxrt-regex-automata"',b'path = "../wrong-source"')
        with self.assertRaisesRegex(ValueError,"dependencies"):
            VERIFY.validate_manifest(original,changed,"0.1.0-dev.6")
        changed=original.replace(b'version = "0.8"',b'version = "0.7"')
        with self.assertRaisesRegex(ValueError,"dependencies"):
            VERIFY.validate_manifest(original,changed,"0.1.0-dev.6")
        changed=original.replace(b'rust-version = "1.85"',b'rust-version = "1.80"')
        with self.assertRaisesRegex(ValueError,"rust-version"):
            VERIFY.validate_manifest(original,changed,"0.1.0-dev.6")

    def test_registry_tampered_dependency_is_rejected(self):
        original=(ROOT/"Cargo.toml").read_bytes()
        with self.assertRaisesRegex(ValueError,"dependencies"):
            VERIFY.validate_manifest(original,original.replace(b'version = "=0.8.11"',b'version = "=0.8.10"'),"0.1.0-dev.6")
    def test_tampered_matcher_features_are_rejected(self):
        original=(ROOT/"Cargo.toml").read_bytes()
        with self.assertRaisesRegex(ValueError,"features"):
            VERIFY.validate_manifest(original,original.replace(b'"variable-lookbehinds"',b'"removed-lookbehinds"'),"0.1.0-dev.6")
    def test_simulated_wheel_retains_source_and_rejects_missing_license(self):
        expected=VERIFY.verify_source(ROOT)
        with tempfile.TemporaryDirectory() as directory:
            wheel=Path(directory)/"simulated.whl"
            prefix="onnx_genai/_third_party/nxrt-fancy-regex-0.1.0-dev.6/"
            with zipfile.ZipFile(wheel,"w") as archive:
                for name,data in expected.items():archive.writestr(prefix+name,data)
            VERIFY.verify_artifact(ROOT,wheel)
            with zipfile.ZipFile(wheel,"w") as archive:
                for name,data in expected.items():
                    if name!="LICENSE":archive.writestr(prefix+name,data)
            with self.assertRaisesRegex(ValueError,"LICENSE"):VERIFY.verify_artifact(ROOT,wheel)
    def test_embedded_unicode_table_and_all_licenses_are_bound_to_original_archive(self):
        source=VERIFY.verify_source(ROOT)
        self.assertIn("src/unicode_case_folding_simple.rs",source)
        self.assertIn("upstream/regex-syntax-0.8.11-LICENSE-MIT",source)
        self.assertIn("upstream/regex-syntax-0.8.11-LICENSE-APACHE",source)
    def test_corrupt_embedded_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/"crate";shutil.copytree(ROOT,source,ignore=shutil.ignore_patterns("__pycache__"))
            (source/"Cargo.toml").write_text((source/"Cargo.toml").read_text().replace("version.workspace = true",'version = "0.1.0-dev.6"'))
            with (source/"upstream/regex-syntax-0.8.11.crate").open("ab") as target:target.write(b"corrupt")
            with self.assertRaisesRegex(ValueError,"embedded.*archive hash"):VERIFY.verify_source(source)
    def test_refreshing_maintained_hash_cannot_hide_changed_embedded_unicode_data(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/"crate";shutil.copytree(ROOT,source,ignore=shutil.ignore_patterns("__pycache__"))
            (source/"Cargo.toml").write_text((source/"Cargo.toml").read_text().replace("version.workspace = true",'version = "0.1.0-dev.6"'))
            table=source/"src/unicode_case_folding_simple.rs"
            table.write_text(table.read_text().replace("('A', &['a'])","('A', &['b'])",1))
            provenance=json.loads((source/"UPSTREAM.json").read_text())
            provenance["maintained_files"]["src/unicode_case_folding_simple.rs"]=hashlib.sha256(table.read_bytes()).hexdigest()
            (source/"UPSTREAM.json").write_text(json.dumps(provenance))
            with self.assertRaisesRegex(ValueError,"embedded source/license hash"):VERIFY.verify_source(source)
    def test_empty_publish_directory_cannot_report_artifact_success(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch("sys.argv", ["verify_distribution.py", "--source-root", str(ROOT), "--directory", directory]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    VERIFY.main()
            self.assertEqual(raised.exception.code, 2)
if __name__=="__main__":unittest.main()
