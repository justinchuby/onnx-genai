#!/usr/bin/env python3
"""Programmatic CI guard for decode hot-path UMA & shared-buffer lifecycle invariants.

Prevents silent multi-hundred-MiB UMA pool misses, Apple Paravirtual Metal
page-fault stalls, and fixed-KV aliasing regressions from re-entering the tree.
See `.github/skills/hotpath-buffer-lifecycle/SKILL.md`.

Usage:
  python3 .github/scripts/verify_hotpath_invariants.py --self-test
  python3 .github/scripts/verify_hotpath_invariants.py --source-scan
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _strip_rust_comments_and_strings(text: str) -> str:
    """Replace Rust comments, string literals, raw strings, and char literals
    with spaces while preserving exact newline positions so line numbers match
    the original source file."""
    out: list[str] = []
    n = len(text)
    i = 0

    def emit_spaces(start: int, end: int) -> None:
        for ch in text[start:end]:
            out.append("\n" if ch == "\n" else " ")

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        # Line comment: // ... \n
        if ch == "/" and nxt == "/":
            start = i
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            emit_spaces(start, i)
            continue

        # Nested block comment: /* ... */
        if ch == "/" and nxt == "*":
            start = i
            i += 2
            depth = 1
            while i < n and depth > 0:
                if i + 1 < n and text[i] == "/" and text[i + 1] == "*":
                    depth += 1
                    i += 2
                elif i + 1 < n and text[i] == "*" and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            emit_spaces(start, i)
            continue

        # Raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#
        raw_prefix = 0
        if ch == "r":
            raw_prefix = 1
        elif ch in ("b", "c") and nxt == "r":
            raw_prefix = 2
        if raw_prefix:
            prev_is_ident = i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_")
            if not prev_is_ident:
                j = i + raw_prefix
                hashes = 0
                while j < n and text[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and text[j] == '"':
                    start = i
                    j += 1
                    closing = '"' + ("#" * hashes)
                    end = text.find(closing, j)
                    i = (end + len(closing)) if end >= 0 else n
                    emit_spaces(start, i)
                    continue

        # Byte/C string literal prefix: b"...", c"..."
        if ch in ("b", "c") and nxt == '"':
            prev_is_ident = i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_")
            if not prev_is_ident:
                start = i
                i += 2
                while i < n:
                    if text[i] == "\\":
                        i += 2
                    elif text[i] == '"':
                        i += 1
                        break
                    else:
                        i += 1
                emit_spaces(start, i)
                continue

        # Regular string literal: "..."
        if ch == '"':
            start = i
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            emit_spaces(start, i)
            continue

        # Char literal (avoid eating lifetimes like `'a` or `'static`):
        if ch == "'":
            if i + 1 < n and text[i + 1] == "\\":
                # Escaped char literal: '\'', '\n', '\x7f', '\u{1234}'
                j = i + 2
                if j < n:
                    j += 1
                while j < n and text[j] not in ("'", "\n"):
                    j += 1
                if j < n and text[j] == "'":
                    emit_spaces(i, j + 1)
                    i = j + 1
                    continue
            elif i + 2 < n and text[i + 1] != "\n" and text[i + 2] == "'":
                emit_spaces(i, i + 3)
                i += 3
                continue

        out.append(ch)
        i += 1

    return "".join(out)


def _extract_balanced(text: str, start: int, open_ch: str, close_ch: str) -> tuple[int, int] | None:
    open_pos = text.find(open_ch, start)
    if open_pos < 0:
        return None
    depth = 0
    for pos in range(open_pos, len(text)):
        ch = text[pos]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return (open_pos, pos + 1)
    return None


def _extract_fn_body(stripped_text: str, fn_marker: str) -> str | None:
    idx = stripped_text.find(fn_marker)
    if idx < 0:
        return None
    span = _extract_balanced(stripped_text, idx, "{", "}")
    if span is None:
        return None
    return stripped_text[idx : span[1]]


def _enclosing_brace_span(stripped_text: str, pos: int) -> tuple[int, int]:
    """Return `(start, end)` of the innermost `{ ... }` block containing `pos`."""
    depth = 0
    open_pos = 0
    for i in range(pos, -1, -1):
        ch = stripped_text[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            if depth == 0:
                open_pos = i
                break
            depth -= 1
    else:
        return (0, len(stripped_text))

    span = _extract_balanced(stripped_text, open_pos, "{", "}")
    return span if span is not None else (open_pos, len(stripped_text))


def check_transient_pool_release(cpu_rs_text: str, path_label: str) -> list[str]:
    """Rule 1: Every `run_with_shared_state` must verify transient leases are
    released (and propagate `?`) before `Buffer::acquire`, and callers must
    invoke executable `self.release_step_transient_buffers();` before
    `Self::run_with_shared_state(`."""
    errors: list[str] = []
    code = _strip_rust_comments_and_strings(cpu_rs_text)

    fn_body = _extract_fn_body(code, "fn run_with_shared_state(")
    if fn_body is None:
        errors.append(f"{path_label}: missing `fn run_with_shared_state(`")
    else:
        guard_m = re.search(
            r"verify_transient_buffers_released\s*\([^)]*\)\s*\?", fn_body
        )
        acq_m = re.search(r"Buffer::acquire\s*\(", fn_body)
        if guard_m is None:
            errors.append(
                f"{path_label}: `run_with_shared_state` must call "
                "`shared_state_pool::verify_transient_buffers_released(pool)?` "
                "(propagating its Result) before acquiring pooled buffers"
            )
        elif acq_m is not None and guard_m.start() > acq_m.start():
            errors.append(
                f"{path_label}: `verify_transient_buffers_released` must execute "
                "BEFORE `Buffer::acquire` inside `run_with_shared_state`"
            )

    # Check every executable call site of `Self::run_with_shared_state(` scoped
    # to its enclosing `fn` body before the call site.
    fn_starts = [
        m.start()
        for m in re.finditer(
            r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+\w+", code
        )
    ]
    for m in re.finditer(r"Self::run_with_shared_state\s*\(", code):
        enclosing_start = 0
        for fs in fn_starts:
            if fs < m.start():
                enclosing_start = fs
            else:
                break
        preceding = code[enclosing_start : m.start()]
        if not re.search(r"self\s*\.\s*release_step_transient_buffers\s*\(\s*\)\s*;", preceding):
            line = cpu_rs_text[: m.start()].count("\n") + 1
            errors.append(
                f"{path_label}:{line}: call to `Self::run_with_shared_state(` "
                "is not preceded by executable `self.release_step_transient_buffers();` "
                "in its enclosing function; retained StepTransient tensors cause "
                "silent UMA pool misses"
            )

    return errors


def check_prefault_pooled_uma(
    rs_text: str, path_label: str, *, allow_post_acquire_seed: bool = False
) -> list[str]:
    """Rule 2: `shared_state_pool::Buffer::acquire` allocations must pre-fault
    newly allocated UMA pages via executable `write_bytes(` inside the closure
    (or `write_seed(` before `adopt_plugin_output` on the seed path)."""
    errors: list[str] = []
    code = _strip_rust_comments_and_strings(rs_text)
    for m in re.finditer(r"shared_state_pool::Buffer::acquire\s*\(", code):
        call_span = _extract_balanced(code, m.start(), "(", ")")
        call_text = code[call_span[0] : call_span[1]] if call_span else ""
        has_prefault = bool(re.search(r"\bwrite_bytes\s*\(", call_text))
        if not has_prefault and allow_post_acquire_seed and call_span is not None:
            blk_start, blk_end = _enclosing_brace_span(code, m.start())
            after_call = code[call_span[1] : blk_end]
            adopt_pos = after_call.find("adopt_plugin_output")
            init_region = after_call[:adopt_pos] if adopt_pos >= 0 else after_call
            has_prefault = bool(
                re.search(r"\b(write_seed|write_bytes)\s*\(", init_region)
            )
        if not has_prefault:
            line = rs_text[: m.start()].count("\n") + 1
            errors.append(
                f"{path_label}:{line}: `shared_state_pool::Buffer::acquire` "
                "must pre-fault new UMA allocations (`write_bytes` or `write_seed`) "
                "to avoid Apple Paravirtual Metal per-submit page-fault stalls"
            )
    return errors


def check_fixed_kv_aliasing_explicit(mobius_text: str, path_label: str) -> list[str]:
    """Rule 3: Any fixed-capacity `FullAttention` KV group in `onnx-genai-mobius`
    must explicitly set `StateAliasing::Permitted` or `StateAliasing::Required`
    on that group (in any assignment order), or carry a `// aliasing-forbidden:`
    comment justification."""
    errors: list[str] = []
    code = _strip_rust_comments_and_strings(mobius_text)

    for m in re.finditer(
        r"(?:(\w+)\s*\.\s*kind\s*=\s*|kind\s*:\s*)StateKind::FullAttention\b", code
    ):
        var_name = m.group(1)
        blk_start, blk_end = _enclosing_brace_span(code, m.start())
        blk_code = code[blk_start:blk_end]
        blk_raw = mobius_text[blk_start:blk_end]

        is_fixed = (
            "PortMode::Fixed" in blk_code
            or "fixed_kv" in blk_raw
            or "fixed_key" in blk_raw
        )
        if not is_fixed:
            continue

        if var_name:
            has_aliasing = bool(
                re.search(
                    rf"\b{re.escape(var_name)}\s*\.\s*aliasing\s*=\s*StateAliasing::(Permitted|Required)\b",
                    blk_code,
                )
            )
        else:
            has_aliasing = bool(
                re.search(
                    r"\baliasing\s*:\s*StateAliasing::(Permitted|Required)\b",
                    blk_code,
                )
            )

        has_comment_exemption = bool(
            re.search(r"//[^\n]*aliasing-forbidden:", blk_raw)
        )
        if not has_aliasing and not has_comment_exemption:
            line = mobius_text[: m.start()].count("\n") + 1
            errors.append(
                f"{path_label}:{line}: fixed-capacity `StateKind::FullAttention` "
                "KV group omits explicit `StateAliasing::Permitted` / `Required` "
                "(default `Forbidden` silently breaks `in_place_kv` and forces "
                "full-KV copies every step; set `.aliasing = StateAliasing::Permitted` "
                "or add a `// aliasing-forbidden: <reason>` comment)"
            )
    return errors


def check_no_swallowed_state_snapshot(spec_text: str, path_label: str) -> list[str]:
    """Rule 4: Speculative runners must never silently swallow
    `snapshot_recurrent_state()` failures with `if let Ok(...)`."""
    errors: list[str] = []
    code = _strip_rust_comments_and_strings(spec_text)
    pattern = re.compile(
        r"\bif\s+let\s+Ok\s*\([^)]*\)\s*=\s*[^;{]*\bsnapshot_recurrent_state\s*\(",
        re.MULTILINE,
    )
    for m in pattern.finditer(code):
        line = spec_text[: m.start()].count("\n") + 1
        errors.append(
            f"{path_label}:{line}: silently swallowing `snapshot_recurrent_state()` "
            "via `if let Ok(...)` risks corrupting recurrent/sparse state on rollback; "
            "propagate with `?` and `.context(...)`"
        )
    return errors


def run_source_scan(root: Path = REPO_ROOT) -> list[str]:
    errors: list[str] = []

    cpu_rs = root / "crates/onnx-genai-engine/src/native_decode/cpu.rs"
    if not cpu_rs.is_file():
        return [f"missing expected hot-path file: {cpu_rs}"]
    cpu_text = cpu_rs.read_text(encoding="utf-8")
    errors.extend(check_transient_pool_release(cpu_text, str(cpu_rs.relative_to(root))))
    errors.extend(check_prefault_pooled_uma(cpu_text, str(cpu_rs.relative_to(root))))

    state_bindings_rs = root / "crates/onnx-genai-engine/src/native_decode/state_bindings.rs"
    if not state_bindings_rs.is_file():
        return [f"missing expected hot-path file: {state_bindings_rs}"]
    sb_text = state_bindings_rs.read_text(encoding="utf-8")
    errors.extend(
        check_prefault_pooled_uma(
            sb_text,
            str(state_bindings_rs.relative_to(root)),
            allow_post_acquire_seed=True,
        )
    )

    mobius_models = root / "crates/onnx-genai-mobius/src/models"
    if mobius_models.is_dir():
        for rs in sorted(mobius_models.rglob("*.rs")):
            text = rs.read_text(encoding="utf-8")
            errors.extend(check_fixed_kv_aliasing_explicit(text, str(rs.relative_to(root))))

    spec_files: list[Path] = []
    spec_root = root / "crates/onnx-genai-engine/src/native_speculative.rs"
    if spec_root.is_file():
        spec_files.append(spec_root)
    spec_dir = root / "crates/onnx-genai-engine/src/native_speculative"
    if spec_dir.is_dir():
        spec_files.extend(sorted(spec_dir.rglob("*.rs")))
    if not spec_files:
        return ["missing expected speculative sources under crates/onnx-genai-engine/src/"]
    for rs in spec_files:
        text = rs.read_text(encoding="utf-8")
        errors.extend(check_no_swallowed_state_snapshot(text, str(rs.relative_to(root))))

    return errors


def run_self_test() -> int:
    arms = 0

    # 1. Missing release_step_transient_buffers before run_with_shared_state MUST fail.
    bad_caller = """
    fn run_with_shared_state(pool: Option<&Pool>) {
        verify_transient_buffers_released(pool)?;
        let _ = shared_state_pool::Buffer::acquire(pool, 0, "x", SlotLifetime::StepTransient, 8, || {
            unsafe { std::ptr::write_bytes(p, 0, 8); }
            Ok(a)
        });
    }
    fn decode() {
        let _ = Self::run_with_shared_state(pool);
    }
    """
    errs = check_transient_pool_release(bad_caller, "bad_caller.rs")
    assert any("release_step_transient_buffers" in e for e in errs), f"expected caller catch, got {errs}"
    arms += 1

    # 2. Commented-out release & guard MUST fail (comments cannot satisfy checks).
    commented_bypass = """
    fn run_with_shared_state(pool: Option<&Pool>) {
        // verify_transient_buffers_released(pool)?;
        let _ = shared_state_pool::Buffer::acquire(pool, 0, "x", SlotLifetime::StepTransient, 8, || {
            // std::ptr::write_bytes(p, 0, 8);
            Ok(a)
        });
    }
    fn decode() {
        // self.release_step_transient_buffers();
        let _ = Self::run_with_shared_state(pool);
    }
    """
    errs = check_transient_pool_release(commented_bypass, "commented_bypass.rs")
    assert any("verify_transient_buffers_released" in e for e in errs), f"expected guard catch, got {errs}"
    assert any("release_step_transient_buffers" in e for e in errs), f"expected caller catch, got {errs}"
    errs_pf = check_prefault_pooled_uma(commented_bypass, "commented_bypass.rs")
    assert any("pre-fault" in e for e in errs_pf), f"expected prefault catch on commented write_bytes, got {errs_pf}"
    arms += 1

    # 3. Brace inside string literal before intact guard MUST NOT break fn extraction.
    brace_in_string = """
    fn run_with_shared_state(pool: Option<&Pool>) {
        let _msg = "closing brace } inside string";
        verify_transient_buffers_released(pool)?;
        let _ = shared_state_pool::Buffer::acquire(pool, 0, "x", SlotLifetime::StepTransient, 8, || {
            unsafe { std::ptr::write_bytes(p, 0, 8); }
            Ok(a)
        });
    }
    fn decode() {
        self.release_step_transient_buffers();
        let _ = Self::run_with_shared_state(pool);
    }
    """
    assert check_transient_pool_release(brace_in_string, "brace_in_string.rs") == []
    assert check_prefault_pooled_uma(brace_in_string, "brace_in_string.rs") == []
    arms += 1

    # 4. Guard without `?` propagation or placed AFTER acquire MUST fail.
    bad_order = """
    fn run_with_shared_state(pool: Option<&Pool>) {
        let _ = shared_state_pool::Buffer::acquire(pool, 0, "x", SlotLifetime::StepTransient, 8, || Ok(a));
        verify_transient_buffers_released(pool)?;
    }
    """
    errs = check_transient_pool_release(bad_order, "bad_order.rs")
    assert any("BEFORE" in e for e in errs), f"expected order catch, got {errs}"
    bad_unpropagated = """
    fn run_with_shared_state(pool: Option<&Pool>) {
        let _ = verify_transient_buffers_released(pool);
        let _ = shared_state_pool::Buffer::acquire(pool, 0, "x", SlotLifetime::StepTransient, 8, || Ok(a));
    }
    """
    errs = check_transient_pool_release(bad_unpropagated, "bad_unpropagated.rs")
    assert any("verify_transient_buffers_released" in e for e in errs), f"expected ? propagation catch, got {errs}"
    arms += 1

    # 5. Seed path missing write_seed before adopt_plugin_output MUST fail; intact MUST pass.
    bad_seed = """
    fn seed() {
        let buffer = shared_state_pool::Buffer::acquire(None, 0, name, SlotLifetime::PersistentState, bytes, || Ok(a))?;
        unsafe { host.adopt_plugin_output(dtype, shape, buffer, ()) }?;
    }
    """
    errs = check_prefault_pooled_uma(bad_seed, "bad_seed.rs", allow_post_acquire_seed=True)
    assert any("pre-fault" in e for e in errs), f"expected seed prefault catch, got {errs}"
    good_seed = bad_seed.replace(
        "unsafe { host.adopt_plugin_output",
        "binding.write_seed(dst)?;\n        unsafe { host.adopt_plugin_output",
    )
    assert check_prefault_pooled_uma(good_seed, "good_seed.rs", allow_post_acquire_seed=True) == []
    arms += 1

    # 6. Fixed KV FullAttention missing or commented-out StateAliasing::Permitted MUST fail;
    #    assignment BEFORE or AFTER kind assignment MUST pass.
    bad_kv = """
    fn build() {
        let (k, _) = port(&mut g, 0, "fixed_key", &[], dt, PortMode::Fixed(0))?;
        let mut cache = group("mtp.0.fixed_kv".into(), vec![k], false);
        // cache.aliasing = StateAliasing::Permitted;
        cache.kind = StateKind::FullAttention;
        groups.push(cache);
    }
    """
    errs = check_fixed_kv_aliasing_explicit(bad_kv, "bad_kv.rs")
    assert any("StateAliasing::Permitted" in e for e in errs), f"expected aliasing catch, got {errs}"
    good_kv_before = """
    fn build() {
        let (k, _) = port(&mut g, 0, "fixed_key", &[], dt, PortMode::Fixed(0))?;
        let mut cache = group("mtp.0.fixed_kv".into(), vec![k], false);
        cache.aliasing = StateAliasing::Permitted;
        cache.kind = StateKind::FullAttention;
        groups.push(cache);
    }
    """
    assert check_fixed_kv_aliasing_explicit(good_kv_before, "good_kv_before.rs") == []
    good_kv_after = """
    fn build() {
        let (k, _) = port(&mut g, 0, "fixed_key", &[], dt, PortMode::Fixed(0))?;
        let mut cache = group("mtp.0.fixed_kv".into(), vec![k], false);
        cache.kind = StateKind::FullAttention;
        cache.aliasing = StateAliasing::Permitted;
        groups.push(cache);
    }
    """
    assert check_fixed_kv_aliasing_explicit(good_kv_after, "good_kv_after.rs") == []
    arms += 1

    # 7. Swallowed snapshot_recurrent_state MUST fail (including in native_speculative.rs).
    bad_snap = """
    if let Ok(snap) = self.session.snapshot_recurrent_state() {
        self.snap = Some(snap);
    }
    """
    errs = check_no_swallowed_state_snapshot(bad_snap, "native_speculative.rs")
    assert any("snapshot_recurrent_state" in e for e in errs), f"expected snapshot catch, got {errs}"
    good_snap = "let snap = self.session.snapshot_recurrent_state()?;"
    assert check_no_swallowed_state_snapshot(good_snap, "native_speculative.rs") == []
    arms += 1

    return arms


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run mutation self-tests")
    parser.add_argument("--source-scan", action="store_true", help="Scan repository sources")
    args = parser.parse_args()

    if not args.self_test and not args.source_scan:
        args.self_test = True
        args.source_scan = True

    if args.self_test:
        arms = run_self_test()
        print(f"verify_hotpath_invariants: self-test OK (all {arms} mutation arms caught)")

    if args.source_scan:
        errors = run_source_scan()
        if errors:
            print("verify_hotpath_invariants: FAILED:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        print("verify_hotpath_invariants: source-scan OK")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
