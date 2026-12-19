"""Offline synthetic controls for fixture admission; no network or Cargo."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error

import prepare_tokenizer_test_fixtures as fixtures


class Response(io.BytesIO):
    def __init__(self, data, length=None):
        super().__init__(data)
        self.headers = {} if length is None else {"Content-Length": str(length)}


class FixturePreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache"
        self.output = self.root / "data"
        self.payload = b"real test bytes\n"
        self.entry = {"name": "small.txt", "bytes": len(self.payload),
                      "sha256": hashlib.sha256(self.payload).hexdigest()}
        self.opener = mock.Mock()
        self.opener.open.side_effect = lambda *args, **kwargs: Response(self.payload)

    def test_download_immutable_public_url_and_reverify_cache_without_network(self):
        fixtures.prepare([self.entry], self.cache, self.output, self.opener)
        self.assertEqual((self.output / "small.txt").read_bytes(), self.payload)
        self.opener.open.assert_called_once_with(
            f"https://huggingface.co/datasets/{fixtures.DATASET}/resolve/{fixtures.REVISION}/small.txt",
            timeout=45)
        (self.output / "small.txt").unlink()
        self.opener.open.side_effect = AssertionError("cache hit must not request network")
        fixtures.prepare([self.entry], self.cache, self.output, self.opener)
        self.assertEqual((self.output / "small.txt").read_bytes(), self.payload)

    def test_llama_vocabulary_uses_pinned_public_source(self):
        self.entry["name"] = "ggml-vocab-qwen35.gguf"
        fixtures.prepare([self.entry], self.cache, self.output, self.opener)
        self.opener.open.assert_called_once_with(
            f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{fixtures.LLAMA_REVISION}/models/ggml-vocab-qwen35.gguf",
            timeout=45)

    def test_corrupt_cached_hash_preserved_and_refused(self):
        self.cache.mkdir()
        bad = b"x" * len(self.payload)
        (self.cache / "small.txt").write_bytes(bad)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fixtures.prepare([self.entry], self.cache, self.output, self.opener)
        self.assertEqual((self.cache / "small.txt").read_bytes(), bad)
        self.opener.open.assert_not_called()

    def test_short_or_oversized_response_never_published(self):
        for payload in (self.payload[:-1], self.payload + b"extra"):
            with self.subTest(payload=payload):
                self.opener.open.side_effect = lambda *args, **kwargs: Response(payload)
                with self.assertRaisesRegex(RuntimeError, "URL.*destination.*expected"):
                    fixtures.prepare([self.entry], self.cache, self.output, self.opener)
                self.assertEqual(list(self.cache.iterdir()), [])
                self.assertFalse((self.output / "small.txt").exists())

    def test_wrong_content_length_refused_before_body_read(self):
        response = Response(self.payload, len(self.payload) + 1)
        response.read = mock.Mock(side_effect=AssertionError("must not read"))
        self.opener.open.side_effect = None
        self.opener.open.return_value = response
        with self.assertRaisesRegex(RuntimeError, "response size.*expected.*actual Content-Length"):
            fixtures.prepare([self.entry], self.cache, self.output, self.opener)
        response.read.assert_not_called()

    def test_unknown_existing_output_not_overwritten(self):
        self.output.mkdir()
        (self.output / "small.txt").write_bytes(b"unknown")
        with self.assertRaises(ValueError):
            fixtures.prepare([self.entry], self.cache, self.output, self.opener)
        self.assertEqual((self.output / "small.txt").read_bytes(), b"unknown")

    def test_failed_access_has_no_auth_retry_or_fallback(self):
        for code in (401, 403):
            with self.subTest(code=code):
                self.opener.reset_mock()
                self.opener.open.side_effect = urllib.error.HTTPError("https://huggingface.co/", code, "denied", {}, None)
                with self.assertRaisesRegex(RuntimeError, f"{code}.*no auth or fallback"):
                    fixtures.prepare([self.entry], self.cache, self.output, self.opener)
                self.assertEqual(self.opener.open.call_count, 1)
                self.assertEqual(list(self.cache.iterdir()), [])

    def test_network_error_explains_source_destination_and_recovery(self):
        for error in (urllib.error.URLError("offline"), TimeoutError("timed out")):
            with self.subTest(error=error):
                self.opener.open.side_effect = error
                with self.assertRaisesRegex(RuntimeError, "https://huggingface.co/.*destination.*Check network"):
                    fixtures.prepare([self.entry], self.cache, self.output, self.opener)
                self.assertEqual(list(self.cache.iterdir()), [])

    def test_atomic_publish_does_not_overwrite_racing_unknown_file(self):
        temp = self.root / "temporary"
        temp.write_bytes(self.payload)
        destination = self.root / "existing"
        destination.write_bytes(b"unknown")
        with self.assertRaises(ValueError):
            fixtures.publish(temp, destination, self.entry)
        self.assertEqual(destination.read_bytes(), b"unknown")

    def test_symlink_cache_entry_refused(self):
        self.cache.mkdir()
        target = self.root / "target"
        target.write_bytes(self.payload)
        try:
            (self.cache / "small.txt").symlink_to(target)
        except OSError as error:
            self.skipTest(f"symlink unavailable: {error}")
        with self.assertRaises(ValueError):
            fixtures.prepare([self.entry], self.cache, self.output, self.opener)
        self.opener.open.assert_not_called()

    def test_manifest_rejects_path_duplicate_unpinned_source_and_bad_digest(self):
        original = json.loads(fixtures.MANIFEST.read_text())
        fixtures.load_manifest()
        mutations = [lambda d: d.update(revision="main"),
                     lambda d: d.update(dataset="other/repo"),
                     lambda d: d.update(llama_cpp_revision="master"),
                     lambda d: d["files"][0].update(name="../escape"),
                     lambda d: d["files"][0].update(sha256="0" * 40),
                     lambda d: d["files"].append(d["files"][0]),
                     lambda d: d["files"][0].update(bytes=fixtures.MAX_FILE_BYTES + 1)]
        for mutation in mutations:
            data = copy.deepcopy(original)
            mutation(data)
            path = self.root / "manifest.json"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                fixtures.load_manifest(path)

    def test_redirect_cannot_downgrade_https(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            fixtures.HttpsRedirect().redirect_request(None, None, 302, "", {}, "http://example.com/")

    def test_default_output_uses_verified_cache_without_a_second_copy(self):
        fixtures.prepare([self.entry], self.cache, self.cache, self.opener)
        self.assertEqual((self.cache / "small.txt").read_bytes(), self.payload)
        self.opener.reset_mock()
        fixtures.prepare([self.entry], self.cache, self.cache, self.opener)
        self.opener.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
