import hashlib
from pathlib import Path
import tempfile
import unittest

from drift_artifact_manifest import write_manifest


class DriftArtifactManifestTest(unittest.TestCase):
    def test_records_provenance_and_each_file_checksum(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "plugin.dylib").write_bytes(b"plugin")
            (root / "nested").mkdir()
            (root / "nested" / "backend.dylib").write_bytes(b"backend")

            write_manifest(root, "1.2.3", "nxrt-commit", "drift-commit", "rustc-version")
            metadata = (root / "BUILD-METADATA.txt").read_text()
            self.assertEqual(
                metadata,
                "nxrt_version=1.2.3\nnxrt_commit=nxrt-commit\n"
                "ml_drift_commit=drift-commit\nrustc=rustc-version\n",
            )
            expected = {
                "BUILD-METADATA.txt": hashlib.sha256(metadata.encode()).hexdigest(),
                "nested/backend.dylib": hashlib.sha256(b"backend").hexdigest(),
                "plugin.dylib": hashlib.sha256(b"plugin").hexdigest(),
            }
            sums = (root / "SHA256SUMS").read_text()
            self.assertEqual(
                sums,
                "".join(f"{digest}  {name}\n" for name, digest in sorted(expected.items())),
            )
            write_manifest(root, "1.2.3", "nxrt-commit", "drift-commit", "rustc-version")
            self.assertEqual((root / "SHA256SUMS").read_text(), sums)

    def test_empty_bundle_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "contains no files"):
                write_manifest(Path(temp), "1", "nxrt", "drift", "rustc")


if __name__ == "__main__":
    unittest.main()
