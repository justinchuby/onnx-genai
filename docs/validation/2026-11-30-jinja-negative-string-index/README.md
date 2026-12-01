# Jinja negative string indexing: b12867 regression

llama.cpp b12867 ([PR #33370](https://github.com/ggml-org/llama.cpp/pull/33370), commit `0f72a8695adfe759481a4e2f46b440e71fd255f2`) fixes end-relative string lookup, bounds handling and computed-string lookup. The official b12866-to-b12867 API comparison contains only `common/jinja/runtime.cpp` and `tests/test-jinja.cpp`. This task did not execute the upstream C++ harness.

Our pinned MiniJinja 2.21.0 already handles end-relative String/SmallStr lookups using Unicode code-point length and checked subtraction. Production code and dependencies are unchanged. The new regressions exercise the actual `ChatTemplate::render` and `render_with_kwargs` paths rather than a separate MiniJinja environment or a copied index implementation.

Three regression functions cover twenty explicit input/output cases: short literals and long runtime strings, Unicode code points and combining marks, empty and out-of-bounds strings, signed 64-bit extrema, runtime concatenation and loops, and a trailing-newline guard. The guard preserves an existing newline, appends one when absent, and preserves empty input. These cases also passed independently in actual CPython/Jinja2 3.1.6, with interpreter/package/source hashes and all twenty results preserved.

The full `chat_template` integration target positively discovered eleven tests and executed eleven passes with zero failures or ignores, including the existing Qwen/DeepSeek rendering fixtures. Affected ORT all-target strict Clippy (`--no-deps`, `-D warnings`, `-D unfulfilled_lint_expectations`), formatting and canonical audit all completed naturally with exit zero. This is renderer-level evidence, not ONNX inference, GPU, browser, model-quality or universal Jinja/Unicode parity. The overall pinned official frontend revision remains unchanged; this is a targeted b12867 delta.

The runtime snapshot records base main `de83eed31a4d999569cfb35e792392a23aa203f1` plus the uncommitted test/conformance patch, with every typed repository input captured. The final validation-directory files are a later metadata-only addition. Code outside this directory must match the actual runtime snapshot. All 601 prior canonical entries remain unchanged; three entries produce 604 total with the same 55 method/path identities and nine acceptance categories.

Builds used Rust 1.98.0, macOS arm64, the recorded immutable ORT support library, debug-zero/nonincremental dev/test profiles, offline locked dependencies and the existing shared host lock. The existing Regex Cargo target was reused after double process/open-file closure checks; its original marker bytes and previous standalone CLI were retained. No target was created or cloned. SDK/test executable bytes are execution-time external witnesses, not embedded binaries.

`archive-manifest.json` binds `validation-materials.tar.gz`. Members include actual command logs, positive discovery, terminal outcomes, full typed source inventory, runner/profile/helper bytes, the production test source and independent Python oracle results. Original absolute paths describe execution provenance rather than portable path requirements. To check archived bytes without executing tests:

```python
from pathlib import Path
import hashlib, json, tarfile
p = Path("docs/validation/2026-11-30-jinja-negative-string-index")
m = json.loads((p / "archive-manifest.json").read_text())
a = p / m["archive"]
assert len(a.read_bytes()) == m["bytes"]
assert hashlib.sha256(a.read_bytes()).hexdigest() == m["sha256"]
with tarfile.open(a, "r:gz") as t:
    assert set(t.getnames()) == set(m["members"])
    for name, row in m["members"].items():
        data = t.extractfile(name).read()
        assert len(data) == row["bytes"]
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
print("Preserved evidence bytes verified; tests were not rerun")
```
