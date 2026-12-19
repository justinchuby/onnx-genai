"""Prepare the finite upstream test fixtures before running offline Cargo tests.

No fixture bytes are distributed with this repository. Root-level upstream test
assets retain their original-source licenses; public access is not a new license.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("tokenizer_test_fixtures.json")
DATASET = "hf-internal-testing/tokenizers-test-data"
REVISION = "80c7e5d33dc79f23b8afbda6211a0b878280fc26"
LLAMA_REVISION = "1e64a02f0e2f3d590e7a29b3e91c9b63a63e9ce4"
LLAMA_NAMES = frozenset(
    f"ggml-vocab-{model}.gguf{suffix}"
    for model in ("gpt-2", "llama-spm", "bert-bge", "qwen35")
    for suffix in ("", ".inp", ".out")
)
NAMES = LLAMA_NAMES | frozenset(("albert-base-v1-tokenizer.json", "llama-3-tokenizer.json",
                   "roberta.json", "tokenizer-wiki.json", "bert-wiki.json"))
TOTAL_BYTES = 21_926_445
OUTPUT = ROOT / ".cache/tokenizer-test-fixtures"
MAX_FILE_BYTES = 9_085_658


def load_manifest(path=MANIFEST):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("dataset") != DATASET or data.get("revision") != REVISION:
        raise ValueError("fixture manifest must identify the reviewed immutable public test dataset")
    if data.get("llama_cpp_revision") != LLAMA_REVISION:
        raise ValueError("fixture manifest must identify the reviewed immutable llama.cpp revision")
    files = data.get("files", [])
    names = [entry.get("name") for entry in files]
    if len(files) != len(NAMES) or set(names) != NAMES:
        raise ValueError("fixture manifest must contain exactly the reviewed flat filenames")
    for entry in files:
        size = entry.get("bytes")
        if type(size) is not int or not 0 < size <= MAX_FILE_BYTES:
            raise ValueError("invalid fixture byte bound")
        if not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")):
            raise ValueError("fixture must have an actual asset SHA-256")
    if sum(entry["bytes"] for entry in files) != TOTAL_BYTES:
        raise ValueError("fixture manifest total differs from reviewed finite inventory")
    return files


def verify(path, entry):
    recovery = "Preserved existing file; inspect it, move the corrupt file aside, then rerun fixture setup."
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"fixture type mismatch at {path}; expected regular file. {recovery}")
    actual = path.stat().st_size
    if actual != entry["bytes"]:
        raise ValueError(f"fixture size mismatch at {path}; expected {entry['bytes']}, actual {actual}. {recovery}")
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"fixture SHA-256 mismatch at {path}; expected {entry['sha256']}, actual {digest}. {recovery}")


def directory(path):
    # Reject symlinked cache/output directories rather than writing elsewhere.
    if path.is_symlink():
        raise ValueError(f"fixture directory must not be a symlink: {path}")
    path.mkdir(parents=True, exist_ok=True)


def publish(temp, destination, entry):
    verify(temp, entry)
    # Atomic, no overwrite even if another preparer creates the file meanwhile.
    try:
        os.link(temp, destination)
    except FileExistsError:
        verify(destination, entry)


class HttpsRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise ValueError("fixture download cannot redirect outside HTTPS")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(destination, entry, opener):
    name = entry["name"]
    if name in LLAMA_NAMES:
        url = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{LLAMA_REVISION}/models/{name}"
    else:
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
    fd, name = tempfile.mkstemp(prefix=".fixture-", dir=destination.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as target:
            try:
                response = opener.open(url, timeout=45)
            except urllib.error.HTTPError as error:
                raise RuntimeError(f"public fixture request failed ({error.code}); no auth or fallback; URL {url}; destination {destination}. Check public access/network and rerun fixture setup.") from error
            with response:
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != entry["bytes"]:
                    raise ValueError(f"fixture response size mismatch; expected {entry['bytes']}, actual Content-Length {length}")
                count = 0
                while True:
                    chunk = response.read(min(65536, entry["bytes"] - count + 1))
                    if not chunk:
                        break
                    count += len(chunk)
                    if count > entry["bytes"]:
                        raise ValueError(f"oversized fixture response; expected {entry['bytes']}, received at least {count}")
                    target.write(chunk)
        publish(temp, destination, entry)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Fixture download failed; URL {url}; destination {destination}: {error} "
                           "Unpublished temporary bytes are removed; existing destination is preserved. "
                           "Check network/integrity, inspect and move any corrupt cache file aside, then rerun setup.") from error
    finally:
        temp.unlink(missing_ok=True)


def prepare(files, cache, output, opener=None):
    directory(cache)
    if output != cache:
        directory(output)
    opener = opener or urllib.request.build_opener(HttpsRedirect())
    for entry in files:
        cached = cache / entry["name"]
        if cached.exists() or cached.is_symlink():
            verify(cached, entry)  # Cache hits are never trusted by filename/key.
        else:
            download(cached, entry, opener)
        if output == cache:
            continue
        destination = output / entry["name"]
        if destination.exists() or destination.is_symlink():
            verify(destination, entry)
            continue
        fd, name = tempfile.mkstemp(prefix=".fixture-", dir=output)
        temp = Path(name)
        try:
            with os.fdopen(fd, "wb") as target, cached.open("rb") as source:
                shutil.copyfileobj(source, target, 65536)
            publish(temp, destination, entry)
        finally:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        files = load_manifest()
        prepare(files, args.cache_dir, OUTPUT)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Tokenizer fixture setup failed: {error}\n")
    print(f"Verified {len(files)} upstream tokenizer fixtures ({TOTAL_BYTES} bytes); Cargo tests need no fixture network")


if __name__ == "__main__":
    main()
