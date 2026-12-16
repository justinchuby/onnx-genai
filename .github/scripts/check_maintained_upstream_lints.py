#!/usr/bin/env python3
"""Run existing strict Clippy plus exact-source gates for six explicit maintained forks."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib

from maintained_lint import (
    Comparison, PACKAGES, ProvenanceError, stage_originals, digest, json_lines,
    records, require, workspace_context, source_inventory, validate_minijinja_pair,
)

ROOT = Path(__file__).resolve().parents[2]


def failure_summary(log: Path, limit: int = 12_000) -> str:
    """Surface bounded compiler errors; preserve the complete log as evidence."""
    errors = []
    size = 0
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except (ValueError, TypeError):
                continue
            if not isinstance(row, dict) or row.get("reason") != "compiler-message":
                continue
            message = row.get("message", {})
            if not isinstance(message, dict) or message.get("level") != "error":
                continue
            rendered = message.get("rendered")
            if not isinstance(rendered, str) or not rendered:
                code = message.get("code") or {}
                code = code.get("code", "") if isinstance(code, dict) else ""
                spans = message.get("spans") or []
                primary = next((span for span in spans if span.get("is_primary")), {})
                location = ":".join(str(primary.get(key, "?")) for key in ("file_name", "line_start", "column_start"))
                rendered = f"error[{code}]: {message.get('message', '')}\n --> {location}"
            errors.append(rendered.rstrip())
            size += len(rendered)
            if size >= limit:
                break
    if errors:
        text = "Compiler errors:\n" + "\n".join(errors)
    else:
        with log.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - limit))
            text = "Command log tail:\n" + stream.read().decode("utf-8", errors="replace").strip()
    marker = "\n[diagnostic excerpt truncated; complete log retained]"
    return text if len(text) <= limit else text[:limit - len(marker)] + marker



def comparison_failure_summary(comparison, differential: Path, limit: int = 12_000) -> str:
    """Bound console detail only; the complete differential remains authoritative."""
    rejected = comparison["rejected"]
    mismatches = comparison["dependency_mismatch"]
    lines = [f"Maintained-source comparison refused: {len(rejected)} rejected diagnostics; "
             f"{len(mismatches)} dependency-context mismatches.",
             f"Complete differential retained: {differential}",
             "Console excerpts: first 10 rejected diagnostics and first 5 dependency mismatches."]

    def preview(value, width=1_000):
        # JSON quoting keeps source/diagnostic newlines from becoming CI commands.
        return json.dumps(str(value)[:width], ensure_ascii=False)

    for package in sorted(mismatches)[:5]:
        context = mismatches[package]
        lines.append(f"Dependency {preview(package)}: original={preview(context['original'])}; "
                     f"current={preview(context['current'])}")
    for index, row in enumerate(rejected[:10], 1):
        message = row["message"]
        code = message.get("code") or {}
        primary = [span for span in message.get("spans", []) if span.get("is_primary")][:3]
        locations = [f"{span.get('file_name', '?')}:{span.get('line_start', '?')}:"
                     f"{span.get('column_start', '?')}" for span in primary]
        unit = row.get("unit")
        unit_id = digest(unit.encode()) if isinstance(unit, str) else "unbound"
        lines.extend([f"Rejected #{index}: package={preview(row['package_id'])}; unit_sha256={unit_id}",
                      f"  reason={preview(row['reason'])}",
                      f"  {message.get('level', '?')}[{code.get('code', '')}]: {preview(message.get('message', ''))}",
                      f"  primary_source={preview(locations)}"])
    text = "\n".join(lines)
    marker = "\n[refusal excerpt truncated; inspect the complete differential for every occurrence/context]"
    return text if len(text) <= limit else text[:max(0, limit - len(marker))] + marker[:limit]


def require_comparison_passed(comparison, differential: Path):
    if comparison["status"] != "passed":
        print(comparison_failure_summary(comparison, differential), file=sys.stderr, flush=True)
    require(comparison["status"] == "passed",
            f"new/unproved lint diagnostics or dependency context; inspect {differential}")


def strip_denied_warnings(arguments):
    result = []
    index = 0
    while index < len(arguments):
        value = arguments[index]
        if value in ("-Dwarnings", "--deny=warnings"):
            index += 1
            continue
        if value in ("-D", "--deny") and index + 1 < len(arguments) and arguments[index + 1] == "warnings":
            index += 2
            continue
        result.append(value)
        index += 1
    return result


# Collection only: preserve the complete diagnostic for this native deny-by-default
# lint instead of aborting before comparison. No allow/cap and no blanket downgrade.
# Both current and original commands use exactly the same switch; strict commands
# retain the caller's original -D warnings unchanged.
COLLECTION_DEFAULT_DENY_LINTS = ("clippy::reversed_empty_ranges",)


def collection_command(command):
    raw = strip_denied_warnings(command)
    if "--" not in raw:
        raw.append("--")
    for lint in COLLECTION_DEFAULT_DENY_LINTS:
        raw.extend(["-W", lint])
    return raw


def require_serial_collection(command):
    from maintained_lint_units import values
    jobs = values(command, "-j") + values(command, "--jobs")
    jobs += [value[2:] for value in command if value.startswith("-j") and value not in ("-j", "--jobs")]
    require(jobs and set(jobs) == {"1"}, "use explicit -j 1 / --jobs 1 for reproducible compiler-unit capture; no output-order attribution is used")


def touch_maintained_targets(metadata, root):
    touched = []
    for package in metadata["packages"]:
        if package["name"] not in PACKAGES:
            continue
        for target in package["targets"]:
            path = Path(target["src_path"]).resolve()
            require(path.is_relative_to(root) and path.is_file(), f"maintained target source escapes its workspace: {path}")
            previous = path.stat().st_mtime_ns
            os.utime(path, None)
            touched.append({"path": str(path), "previous_mtime_ns": previous, "capture_mtime_ns": path.stat().st_mtime_ns})
    return touched


def raw_environment(original):
    env = original.copy()
    if "RUSTFLAGS" in env:
        # Remove only the deny-warnings switch for collection, never replace it
        # with a cap/allow. Every non-maintained warning still fails the gate.
        env["RUSTFLAGS"] = re.sub(r"(?<!\S)(?:-D\s+warnings|-Dwarnings|--deny(?:=|\s+)warnings)(?!\S)", "", env["RUSTFLAGS"])
    if "CARGO_ENCODED_RUSTFLAGS" in env:
        env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(strip_denied_warnings(env["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")))
    return env


def strict_remaining(command):
    """Keep the original literal -D warnings; only fork primaries are routed."""
    result = []
    removed = []
    index = 0
    explicit = False
    remaining = False
    while index < len(command):
        value = command[index]
        if value in ("-p", "--package") and index + 1 < len(command):
            package = command[index + 1]
            explicit = True
            if package.split("@", 1)[0] in PACKAGES:
                removed.append(package)
            else:
                result.extend([value, package])
                remaining = True
            index += 2
            continue
        if value.startswith("--package="):
            package = value.split("=", 1)[1]
            explicit = True
            if package.split("@", 1)[0] in PACKAGES:
                removed.append(package)
            else:
                result.append(value)
                remaining = True
            index += 1
            continue
        result.append(value)
        index += 1
    if explicit and not remaining and "--workspace" not in command:
        return None, removed
    separator = result.index("--") if "--" in result else len(result)
    if "--no-deps" not in result[:separator]:
        result.insert(separator, "--no-deps")
    if "--workspace" in result:
        for package in PACKAGES:
            result[separator:separator] = ["--exclude", package]
    return result, removed


def cargo_parts(command):
    require(command and Path(command[0]).name in ("cargo", "cargo.exe"), "provide an actual cargo clippy command after --")
    require("--no-deps" not in command, "entry must observe full dependency diagnostics; --no-deps is added only after the exact-source gate")
    require("--workspace" in command or "-p" in command or "--package" in command or any(value.startswith("--package=") for value in command), "select --workspace or explicit -p/--package; implicit default-members cannot prove correct maintained-primary routing")
    require("clippy" in command, "maintained-source lint entry requires the clippy subcommand")
    offset = command.index("clippy")
    require(not any("cap-lints" in value for value in command), "global cap-lints is not a maintained-source proof")
    require(strip_denied_warnings(command) != command, "retain the existing explicit -D warnings in the CI command")
    prefix = command[:offset]
    normalized = []
    index = 0
    while index < len(prefix):
        value = prefix[index]
        normalized.append(value)
        if value == "--config" and index + 1 < len(prefix):
            setting = prefix[index + 1]
            if "=" not in setting:
                setting = str((ROOT / setting).resolve())
            normalized.append(setting)
            index += 1
        index += 1
    return normalized


def inherited_options(command):
    result = []
    for index, value in enumerate(command):
        if value in ("--target", "--profile", "--jobs", "-j"):
            require(index + 1 < len(command), f"missing value for {value}")
            result.extend([value, command[index + 1]])
        elif value in ("--release", "--offline", "--frozen"):
            result.append(value)
        elif any(value.startswith(flag + "=") for flag in ("--target", "--profile", "--jobs")):
            result.append(value)
    return result


def evidence_directory(requested: Path | None) -> Path:
    if requested is not None:
        return requested.resolve()
    # Cargo only tags a target directory it creates itself. Evidence must not
    # pre-create target/ or a later guarded cargo clean will refuse the cohort.
    scratch = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir())
    return (scratch / "nxrt-maintained-lint" / (str(time.time_ns()) + "-" + str(os.getpid()))).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    prefix = cargo_parts(command)
    require_serial_collection(command)
    channel = tomllib.loads((ROOT / "rust-toolchain.toml").read_text(encoding="utf-8"))["toolchain"]["channel"]
    original_env = os.environ.copy()
    original_env.setdefault("RUSTUP_TOOLCHAIN", channel)
    requested = next((value for value in prefix[1:] if value.startswith("+")), None)
    compiler_probe = ["rustc"] + ([requested] if requested else []) + ["-vV"]
    pinned = subprocess.check_output(["rustc", "+" + channel, "-vV"], cwd=ROOT, env=original_env, text=True, encoding="utf-8")
    require(subprocess.check_output(compiler_probe, cwd=ROOT, env=original_env, text=True, encoding="utf-8") == pinned, "caller compiler differs from the repository pin; do not silently switch another workspace check to a different toolchain")
    suppression = " ".join([*command, original_env.get("RUSTFLAGS", ""), original_env.get("CARGO_ENCODED_RUSTFLAGS", "").replace("\x1f", " ")])
    require(not re.search(r"--cap-lints|(?<!\S)(?:-A|--allow)(?:=|\s|warnings|clippy::)", suppression), "global lint cap/allow cannot prove new-code lint coverage")
    require(not original_env.get("CLIPPY_ARGS"), "preconfigured CLIPPY_ARGS obscures actual full-graph coverage; pass the explicit strict command")
    for key in ("RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"):
        require(not original_env.get(key), f"unset {key} before this compiler-provenance gate; unrecorded compiler overrides are unsupported")
    collection_env = raw_environment(original_env)
    output = evidence_directory(args.output)
    require(not output.exists(), f"lint evidence directory already exists: {output}; use a fresh directory, never reuse a stale pass")
    output.mkdir(parents=True)
    print(f"Maintained-source lint evidence: {output}", flush=True)
    receipt_path = output / "receipt.json"
    receipt = {"status": "running", "scope": "exact maintained-source differential plus unchanged non-maintained -D warnings; not unconditional strict pass", "command": command, "steps": []}
    if output.is_relative_to(ROOT):
        require(output.is_relative_to(ROOT / "target"), "lint output inside the source tree must live under ignored target/; otherwise it would change the captured source inventory")
        require(subprocess.run(["git", "check-ignore", "--quiet", "--no-index", str(output.relative_to(ROOT) / "receipt.json")], cwd=ROOT).returncode == 0, "lint output is not actually ignored; use external or ignored target output")
    source = source_inventory(ROOT, output)
    toolchain = subprocess.check_output(compiler_probe, cwd=ROOT, env=original_env, text=True, encoding="utf-8")
    snapshot = {"source_files": source, "toolchain": toolchain, "channel": channel,
                "command": command, "scope": receipt["scope"]}
    (output / "snapshot.json").write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    receipt["snapshot_sha256"] = digest((output / "snapshot.json").read_bytes())
    def save():
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    def guard():
        current_source = source_inventory(ROOT, output)
        require(current_source == source, "complete lint source inventory changed (added/removed/name/type/hash/mode/link); keep the failed receipt and refreeze")
        require(subprocess.check_output(compiler_probe, cwd=ROOT, env=original_env, text=True, encoding="utf-8") == toolchain, "actual repository toolchain changed during lint execution")
    def run(name, argv, cwd=ROOT, env=collection_env):
        guard()
        log = output / (name + ".log")
        print("maintained-source lint: " + name, flush=True)
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.run(argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        guard()
        receipt["steps"].append({"name": name, "command": argv, "cwd": str(cwd), "returncode": process.returncode,
                                 "log": str(log), "log_sha256": digest(log.read_bytes())})
        save()
        if process.returncode != 0:
            require(False, f"actual lint step {name} failed {process.returncode}; inspect {log}\n{failure_summary(log)}")
        return log
    save()
    try:
        raw = collection_command(command)
        receipt["collection_default_deny_as_warning"] = list(COLLECTION_DEFAULT_DENY_LINTS)
        offset = raw.index("--") if "--" in raw else len(raw)
        require(not any(value.startswith("--message-format") for value in raw), "entry owns Cargo JSON diagnostics; remove a conflicting message-format option")
        raw.insert(offset, "--message-format=json")
        host = next(line.split(": ", 1)[1] for line in toolchain.splitlines() if line.startswith("host: "))
        helper_env = original_env.copy()
        helper_env.pop("RUSTFLAGS", None)
        helper_env.pop("CARGO_ENCODED_RUSTFLAGS", None)
        helper_target = output / "host-tools"
        utility_names = ["maintained_source_context", "maintained_lint_rustc"]
        base_flags = ["--locked", "-p", "xtask", "--target", host, "--target-dir", str(helper_target)] + (["--offline"] if "--offline" in command else [])
        utility_flags = base_flags + sum((["--bin", name] for name in utility_names), [])
        run("build-real-host-provenance-tools", prefix + ["build", *utility_flags], env=helper_env)
        run("strict-host-provenance-tools", prefix + ["clippy", *utility_flags, "--no-deps", "--", "-D", "warnings"], env=helper_env)
        expected_tests = {
            "maintained_source_context": ["tests::formatter_equivalence_requests_are_rejected_including_outer_macro_inputs", "tests::doc_and_method_ownership_uses_real_rust_items_not_preceding_text"],
            "maintained_lint_rustc": ["tests::compiler_stderr_is_byte_exact_including_split_utf8_and_non_utf8", "tests::only_package_attribution_environment_is_recorded_not_credentials"],
        }
        for utility, expected in expected_tests.items():
            test_command = prefix + ["test", *base_flags, "--bin", utility]
            discovery = run(utility + "-discovery", test_command + ["--", "--list"], env=helper_env)
            require(set(re.findall(r"^(.*): test$", discovery.read_text(encoding="utf-8"), re.M)) == set(expected), "host provenance positive discovery changed or selected zero tests")
            for index, selector in enumerate(expected):
                log = run(utility + "-exact-" + str(index), test_command + ["--", selector, "--exact", "--test-threads=1"], env=helper_env)
                require("test result: ok. 1 passed; 0 failed; 0 ignored;" in log.read_text(encoding="utf-8"), "host provenance control did not execute exactly once")
        extension = ".exe" if os.name == "nt" else ""
        helper = helper_target / host / "debug" / ("maintained_source_context" + extension)
        wrapper = helper_target / host / "debug" / ("maintained_lint_rustc" + extension)
        receipt["host_tool_sha256"] = {str(path): digest(path.read_bytes()) for path in (helper, wrapper)}
        metadata_log = run("current-exact-workspace-targets", prefix + ["metadata", "--locked", "--no-deps", "--format-version=1"] + (["--offline"] if "--offline" in command else []))
        metadata_rows = [row for row in json_lines(metadata_log, strict_json=True) if "packages" in row and "workspace_members" in row]
        require(len(metadata_rows) == 1, "Cargo workspace metadata is absent or ambiguous")
        metadata = metadata_rows[0]
        validate_minijinja_pair(metadata, ROOT)
        current_units = output / "current-units"
        current_units.mkdir()
        collection_env.update(RUSTC_WRAPPER=str(wrapper), NXRT_MAINTAINED_LINT_TRACE_DIR=str(current_units))
        # Source bytes/modes remain frozen. Explicit target-source mtime
        # invalidation makes Cargo invoke the actual captured compiler instead
        # of returning anonymous cached warnings. Missing capture still fails.
        receipt["current_target_mtime_invalidation"] = touch_maintained_targets(metadata, ROOT)
        guard()
        current_log = run("current-full-context", raw)
        observed = {}
        for row in records(current_log, "compiler-artifact"):
            for package in PACKAGES:
                if Path(row["manifest_path"]).resolve() == ROOT / "crates" / package / "Cargo.toml":
                    item = observed.setdefault(package, {"features": set(), "all_targets": False})
                    item["features"].add(tuple(sorted(row["features"])))
                    if "custom-build" not in row["target"]["kind"] and (row["profile"]["test"] or any(kind not in ("lib", "rlib") for kind in row["target"]["kind"])):
                        item["all_targets"] = True
        if not observed:
            run("strict-original-no-maintained-dependency", command, env=original_env)
            receipt.update(status="passed", maintained_packages=[], differential="not applicable")
            save()
            return 0
        baseline = output / "original"
        sources, closure = stage_originals(ROOT, baseline, current_log, metadata)
        (output / "original-source-proof.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
        baseline_env = collection_env.copy()
        baseline_env["RUSTUP_TOOLCHAIN"] = channel
        baseline_env["CARGO_TARGET_DIR"] = str(output / "original-target")
        original_units = output / "original-units"
        original_units.mkdir()
        baseline_env["NXRT_MAINTAINED_LINT_TRACE_DIR"] = str(original_units)
        require(subprocess.check_output(["rustc", "-vV"], cwd=baseline, env=baseline_env, text=True, encoding="utf-8") == toolchain, "baseline compiler is not the actual pinned repository compiler")
        # Same entire declared Cargo workspace/targets/features, not a guessed
        # max-feature union. Other source is scaffolding only: every real
        # non-maintained warning was retained above and still fails below.
        baseline_raw = list(raw)
        before = baseline_raw.index("--") if "--" in baseline_raw else len(baseline_raw)
        cleaned = []
        index = 0
        while index < len(baseline_raw):
            value = baseline_raw[index]
            if index < before and value in ("--manifest-path", "--target-dir"):
                require(index + 1 < len(baseline_raw), f"missing value for {value}")
                replacement = baseline / Path(baseline_raw[index + 1]).resolve().relative_to(ROOT) if value == "--manifest-path" else output / "original-target"
                cleaned.extend([value, str(replacement)])
                index += 2
                continue
            if index < before and value.startswith("--manifest-path="):
                cleaned.append("--manifest-path=" + str(baseline / Path(value.split("=", 1)[1]).resolve().relative_to(ROOT)))
            elif index < before and value.startswith("--target-dir="):
                cleaned.append("--target-dir=" + str(output / "original-target"))
            else:
                cleaned.append(value)
            index += 1
        baseline_metadata_log = run("original-exact-workspace-targets", prefix + ["metadata", "--locked", "--no-deps", "--format-version=1"] + (["--offline"] if "--offline" in command else []), cwd=baseline, env=baseline_env)
        rows = [row for row in json_lines(baseline_metadata_log, strict_json=True) if "packages" in row and "workspace_members" in row]
        require(len(rows) == 1, "baseline workspace target graph is absent or ambiguous")
        validate_minijinja_pair(rows[0], baseline)
        require(workspace_context(metadata, ROOT) == workspace_context(rows[0], baseline), "baseline manifest/dependency/target graph is not exactly the actual current workspace; keep this failure instead of assuming host/target feature roles")
        receipt["same_complete_workspace_graph"] = True
        baseline_log = run("original-same-workspace-context", cleaned, cwd=baseline, env=baseline_env)
        require((baseline / "Cargo.lock").read_bytes() == (ROOT / "Cargo.lock").read_bytes(), "baseline dependency lock changed; complete dependency identities/checksums are not the actual graph")
        baseline_features = {}
        for row in records(baseline_log, "compiler-artifact"):
            for package in observed:
                if Path(row["manifest_path"]).resolve() == baseline / "crates" / package / "Cargo.toml":
                    baseline_features.setdefault(package, set()).add(tuple(sorted(row["features"])))
        require(baseline_features == {package: info["features"] for package, info in observed.items()}, "baseline maintained-package feature context differs from actual current compiler units")
        comparison = Comparison(ROOT, baseline, sources, helper).compare(
            current_log, baseline_log, current_units=current_units, original_units=original_units,
            current_metadata=metadata, original_metadata=rows[0])
        (output / "differential.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
        receipt["differential_sha256"] = digest((output / "differential.json").read_bytes())
        require_comparison_passed(comparison, output / "differential.json")
        strict, routed = strict_remaining(command)
        if strict:
            run("strict-non-maintained-primaries", strict, env=original_env)
        receipt.update(status="passed", maintained_packages=sorted(observed), routed_primaries=routed,
                       inherited_warnings=len(comparison["inherited"]), strict_non_maintained=bool(strict), finished=time.time())
        guard()
        save()
        print(f"Maintained-source differential passed ({len(comparison['inherited'])} exact original warnings); other workspace warnings remain errors. This is not unconditional strict Clippy.")
        return 0
    except BaseException as error:
        receipt.update(status="failed", error=str(error), finished=time.time())
        save()
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        print(f"Maintained-source lint failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ProvenanceError as error:
        print(f"Maintained-source lint refused: {error}", file=sys.stderr)
        raise SystemExit(1)
