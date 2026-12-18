#!/usr/bin/env python3
"""Check documented environment variables and the runtime reader registry.

# Why this exists

A user who sets a documented environment variable that nothing parses gets **no
error and no effect**. That is indistinguishable from the variable working and
having no visible consequence, so the mistake survives indefinitely.

This is the same shape as the failure recorded in `docs/memory/MEMORY_ARCHITECTURE.md`
under "How this area fails" -- not wrong code, but code (or in this case
configuration) that is documented, plausible, and unreachable. `device_policy` /
`gpu_layers:N` was documented for months with no parser anywhere in the
workspace (#678), and `ONNX_GENAI_WEIGHT_PREFETCH` sat in a block of active
environment aliases with zero code references.

# The rule

Every `ONNX_GENAI_*` or `NXRT_*` name appearing in `docs/` must either

* appear somewhere in `crates/**/*.rs`, or
* appear in a repository script (`scripts/**/*.{py,sh,ps1}`), or
* be listed in `KNOWN_UNIMPLEMENTED` below, with a reason.

Scripts count because a documented knob a repository runner reads is
implemented, and the failure this gate exists to catch — a name a user can set
with no error and no effect — is the same whether the reader is a crate or a
runner. The allowlist is unaffected: no `KNOWN_UNIMPLEMENTED` entry appears in
`scripts/`, so widening the search cannot turn an honest caveat into a false
"implemented".

Adding a variable to the allowlist is deliberate and reviewable. Forgetting to
wire one up is not silent.

# Filename-reference exclusion

A match immediately followed by a documentation file extension (`.md`, `.rst`,
`.toml`) is a **filename**, not an environment variable — e.g. `NXRT_ABI.md` is
a cross-reference to `docs/architecture/NXRT_ABI.md`, not an undeclared knob. A genuine env
var is never written with a file extension suffix, so this exclusion cannot mask
a real gap. Without this rule, any doc named with the `NXRT_*` or
`ONNX_GENAI_*` prefix would trip the gate the moment another doc links to it —
a false-positive class, not a one-off.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from verify_env_var_registry import verify_registry

# Names the docs mention specifically to say they are *not* implemented. Each
# entry must stay accompanied by that statement in the prose; the point of
# listing them here is that dropping the caveat and leaving the name is exactly
# the mistake this script exists to catch, so the two must be changed together.
KNOWN_UNIMPLEMENTED: dict[str, str] = {
    "NXRT_RESOURCE_INCLUDE_DIR": "external MLX plugin build's resource SDK include path; "
    "topk-reflection-capture reproduction explicitly says this workspace does not consume it",
    "NXRT_EP_CPU_RESEARCH_MLAS": "removed MLAS research-wheel opt-in; retained only in "
    "dated CPU migration history, explicitly documented as removed and not implemented",
    "NXRT_SQNBIT_DECODE_MIN": "removed MLAS SQNBit route threshold; original parameters "
    "remain in dated decode/migration measurements with removal caveats",
    "ONNX_GENAI_CPU_MM_MLAS_QNBIT": "removed MLAS QNBit comparison switch; "
    "MEMORY_ARCHITECTURE retains its historical memory experiment with an explicit caveat",
    "ONNX_GENAI_MLAS_THREADPOOL_THREADS": "removed MLAS threadpool override; historical "
    "benchmark records retain the exact setting with removal caveats; current examples omit it",
    "ONNX_GENAI_WEIGHT_FOLD": "throwaway bandwidth-probe flag in "
    "lowbit-quant-feasibility.md, which states in both §5 and the appendix "
    "that the probe code was reverted and is not shipped",
    "ONNX_GENAI_GEMV_KSPLIT": "NO-GO experiment knob documented in "
    "dense-decode-megakernel-feasibility.md §9.2; the higher-way split-K path "
    "regressed (K8 −4%, DRAM did not rise) and was reverted, not shipped",
    "ONNX_GENAI_GEMV_CPASYNC": "NO-GO experiment knob documented in "
    "dense-decode-megakernel-feasibility.md §9.2; the cp.async double-buffered "
    "weight-load path regressed (−13%, 4 B/lane granularity) and was reverted, "
    "not shipped",
    "ONNX_GENAI_GEMV_FOLDSCALE": "retracted experiment knob documented in "
    "dense-decode-megakernel-feasibility.md; the fold-scale GEMV it selected was "
    "deleted by #1527 after the +2.7% failed to reproduce (re-measured as a 2.9% "
    "cost), and the document says so where it is named",
    "NXRT_AUTO_INSTALL_CUDA": "referenced in prose about a proposed installer step",
    "NXRT_SQNBIT_PREFILL_MIN": "referenced in prose about a proposed tuning knob",
    "ONNX_GENAI_BASE_URL": "client-side variable read by external tooling, not by this workspace",
    "ONNX_GENAI_SD_PACKAGE": "referenced in prose about a proposed packaging layout",
    "ONNX_GENAI_DECODE_GEMV_PROBE_ROWS": "throwaway ceiling-probe flag in "
    "2026-08-18-multirow-gemv-ceiling-probe.md, whose method section states the "
    "probe was reverted after measuring and is not shipped",
    "ONNX_GENAI_CPU_DECODE_STEAL_TILES_PER_WORKER": "removed CPU decode work-stealing "
    "A/B knob (#3442); retained only in dated 2026-08 benchmark reports",
    "ONNX_GENAI_HOST_COPY_PARALLEL_MIN_BYTES": "removed host-copy parallel threshold "
    "A/B knob (#3443); retained only in dated 2026-08-15-cpu-ep-vs-ort-attention-moe.md",
    "ONNX_GENAI_DEVICE_KV": "removed legacy alias for ONNX_GENAI_WEBGPU_DEVICE_KV; "
    "retained only in dated 2026-07 benchmark logs and runbook history",
    "ONNX_GENAI_LEGACY_ALLOCATOR": "removed allocator opt-out; retained only "
    "as a historical measurement setting, not a supported runtime variable",
}

# Uppercase only: the lowercase `onnx_genai_*` names in the docs are Prometheus
# metric identifiers, which are a different surface with a different contract.
# The negative lookahead excludes filename references (see docstring above).
ENV_PATTERN = re.compile(r"\b(?:ONNX_GENAI|NXRT)_[A-Z0-9_]+\b(?!\.(?:md|rst|toml)\b)")


def collect(root: Path, pattern: str) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in root.rglob(pattern):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for name in ENV_PATTERN.findall(text):
            found.setdefault(name, set()).add(str(path))
    return found


def collect_patch_additions(root: Path) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in root.rglob("*.patch"):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            if not line.startswith("+") or line.startswith("+++"):
                continue
            for name in ENV_PATTERN.findall(line):
                found.setdefault(name, set()).add(str(path))
    return found


def verify_documentation(repo: Path) -> int:
    documented = collect(repo / "docs", "*.md")
    in_code = collect(repo / "crates", "*.rs")
    for pattern in ("*.mm", "*.cc", "*.c", "*.h"):
        for name, where in collect(repo / "crates", pattern).items():
            in_code.setdefault(name, set()).update(where)
    for name, where in collect_patch_additions(repo / "crates").items():
        in_code.setdefault(name, set()).update(where)
    for pattern in ("*.py", "*.sh", "*.ps1"):
        for name, where in collect(repo / "scripts", pattern).items():
            in_code.setdefault(name, set()).update(where)

    missing = {
        name: sorted(where)
        for name, where in documented.items()
        if name not in in_code and name not in KNOWN_UNIMPLEMENTED
    }

    # An allowlisted name that has since been implemented
    # should leave the allowlist, or the list rots into a permanent excuse.
    stale = sorted(name for name in KNOWN_UNIMPLEMENTED if name in in_code)

    if not missing and not stale:
        print(
            f"env var honesty: {len(documented)} documented, "
            f"{len(KNOWN_UNIMPLEMENTED)} known-unimplemented, all accounted for"
        )
        return 0

    print("Documented environment variable honesty check failed:", file=sys.stderr)
    for name, where in sorted(missing.items()):
        files = ", ".join(Path(p).name for p in where)
        print(
            f"  - {name}: documented in {files} but no crate reads it. "
            f"Wire it up, or add it to KNOWN_UNIMPLEMENTED with a reason and say "
            f"so in the prose.",
            file=sys.stderr,
        )
    for name in stale:
        print(
            f"  - {name}: listed as unimplemented but a crate now reads it. "
            f"Remove it from KNOWN_UNIMPLEMENTED and drop the caveat from the docs.",
            file=sys.stderr,
        )
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", help="Git base revision for freezing legacy registry entries")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    return verify_documentation(repo) | verify_registry(repo, args.base)


if __name__ == "__main__":
    raise SystemExit(main())
