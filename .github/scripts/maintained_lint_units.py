"""Bind every inherited diagnostic to its actual compiler process and Cargo unit.

Compiler stderr is captured before Cargo aggregation. Cargo's complete structured
messages must have exactly the same multiplicities; no output-order inference or
anonymous cached warning is accepted.
"""
from __future__ import annotations

from collections import Counter
import json
import re
from pathlib import Path

from maintained_lint import PACKAGES, ProvenanceError, digest, json_lines, records, require


def values(arguments, flag):
    result = []
    index = 0
    while index < len(arguments):
        value = arguments[index]
        if value == flag:
            require(index + 1 < len(arguments), f"compiler flag {flag} has no value")
            result.append(arguments[index + 1])
            index += 2
            continue
        if value.startswith(flag + "="):
            result.append(value[len(flag) + 1:])
        index += 1
    return result


def single(arguments, flag, *, optional=False):
    found = values(arguments, flag)
    require(len(found) == (0 if optional and not found else 1), f"compiler {flag} is absent/ambiguous: {found}")
    return found[0] if found else None


def normalized(value, root):
    if isinstance(value, dict):
        return {key: normalized(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [normalized(item, root) for item in value]
    if isinstance(value, str):
        try:
            path = Path(value)
            if path.is_absolute():
                path = path.resolve()
            if path.is_absolute() and path.is_relative_to(root):
                return "<workspace>/" + path.relative_to(root).as_posix()
        except (ValueError, OSError):
            pass
    return value


def structured(message):
    # Rendered ANSI/source-layout output is archived separately. All actual
    # diagnostic fields, children, spans, labels and expansions remain intact.
    return {key: value for key, value in message.items() if key not in {"$message_type", "rendered"}}


def source_diagnostics(compiler_records):
    diagnostics = [row for row in compiler_records
                   if row.get("$message_type") == "diagnostic"
                   and row.get("level") in {"warning", "error"}]
    result = []
    summaries = []
    for row in diagnostics:
        match = re.fullmatch(r"(\d+) warnings? emitted", row.get("message", ""))
        if (match and row.get("code") is None and row.get("level") == "warning"
                and row.get("spans") == [] and row.get("children") == []):
            summaries.append((row, int(match.group(1))))
        else:
            result.append(row)
    require(len(summaries) <= 1, "compiler emitted ambiguous warning summaries")
    for row, count in summaries:
        require(count == sum(item.get("level") == "warning" for item in result),
                "compiler warning summary disagrees with captured source diagnostics")
    return result


def frozen(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def lint_arguments(argv):
    levels = {"-A": "allow", "-W": "warn", "-D": "deny", "-F": "forbid",
              "--allow": "allow", "--warn": "warn", "--deny": "deny",
              "--forbid": "forbid", "--force-warn": "force-warn", "--cap-lints": "cap-lints"}
    result = []
    index = 0
    while index < len(argv):
        value = argv[index]
        if value in levels:
            require(index + 1 < len(argv), f"actual compiler lint flag {value} is incomplete")
            result.append([levels[value], argv[index + 1]])
            index += 2
            continue
        for prefix, name in levels.items():
            if value.startswith(prefix + "="):
                result.append([name, value[len(prefix) + 1:]])
                break
            if len(prefix) == 2 and value.startswith(prefix) and len(value) > 2:
                result.append([name, value[2:]])
                break
        index += 1
    return result


def unit_key(package, target, profile, features, argv, root, externs, compiler_env):
    require(isinstance(profile.get("test"), bool), "Cargo artifact lacks actual profile.test")
    # Preserve actual compiler cfg/codegen context, not a maximum-feature union.
    require(single(argv, "--edition", optional=True) in (None, target["edition"]), "compiler edition differs from actual Cargo target")
    cfg = sorted(values(argv, "--cfg"))
    codegen = []
    for index, value in enumerate(argv):
        if value == "-C":
            require(index + 1 < len(argv), "compiler -C has no argument")
            option = argv[index + 1]
        elif value.startswith("-C") and len(value) > 2:
            option = value[2:]
        else:
            continue
        if option.split("=", 1)[0] not in {"metadata", "extra-filename", "incremental"}:
            codegen.append(option)
    return frozen({"package": [package["name"], package["version"]],
                   "target": normalized(target, root), "profile": profile,
                   "features": sorted(features), "compiler_cfg": cfg,
                   "compiler_target": single(argv, "--target", optional=True),
                   "compiler_chain": argv[:next((i for i, value in enumerate(argv) if value.startswith("-")), len(argv))],
                   "compiler_crate_types": values(argv, "--crate-type"),
                   "compiler_test_harness": "--test" in argv,
                   "compiler_codegen": codegen,
                   "compiler_lint_arguments": lint_arguments(argv),
                   "compiler_check_cfg": sorted(values(argv, "--check-cfg")),
                   "compiler_externs": externs,
                   "compiler_control_environment": normalized(compiler_env, root)})


def emitted_artifact_matches(row, emitted, linked, root):
    emitted = {path.resolve() for path in emitted}
    linked = {path.resolve() for path in linked}
    outputs = {(root / name).resolve() for name in row["filenames"]}
    if outputs & emitted:
        return True
    # Cargo stages a build-script executable under a distinct filename. Bind
    # that copy only in the actual compiler output directory and only when its
    # complete bytes match an actual emitted link artifact. Ordinary targets
    # always require exact compiler-emitted filenames.
    if row["target"]["kind"] != ["custom-build"]:
        return False
    for output in outputs:
        for original in linked:
            if (output.parent == original.parent and output.is_file()
                    and original.is_file() and not output.is_symlink()
                    and not original.is_symlink()
                    and output.stat().st_size == original.stat().st_size
                    and digest(output.read_bytes()) == digest(original.read_bytes())):
                return True
    return False


def bind_compiler_units(trace_directory, cargo_log, root, metadata):
    root = root.resolve()
    trace_directory = trace_directory.resolve()
    packages = {Path(p["manifest_path"]).resolve().parent: p for p in metadata["packages"]}
    artifacts = list(records(cargo_log, "compiler-artifact"))
    bound = []
    captured_messages = Counter()
    captured_artifacts = set()
    trace_files = {}
    compiler_outputs = {}
    for path in sorted(trace_directory.glob("unit-*.json")):
        require(not path.is_symlink(), f"compiler unit is a symlink: {path}")
        unit = json.loads(path.read_text(encoding="utf-8"))
        require(set(unit) == {"schema", "argv", "cwd", "environment", "stderr", "success", "exit_code"}
                and unit["schema"] == 1, f"unsupported compiler unit record: {path}")
        env = unit["environment"]
        require(set(env) <= {"CARGO_PKG_NAME", "CARGO_PKG_VERSION", "CARGO_MANIFEST_DIR", "CARGO_PRIMARY_PACKAGE", "CLIPPY_ARGS", "CLIPPY_CONF_DIR", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS"},
                "compiler unit captured an undeclared environment field")
        if env.get("CARGO_PKG_NAME") not in PACKAGES:
            continue
        argv = unit["argv"]
        # Cargo's rustc capability probes have no crate/source compilation.
        if not values(argv, "--emit"):
            continue
        require(unit["success"] and unit["exit_code"] == 0, f"actual maintained compiler failed: {path}")
        require("CARGO_MANIFEST_DIR" in env, f"enabled compiler provenance lacks package authority: {path}")
        manifest = Path(env["CARGO_MANIFEST_DIR"]).resolve()
        require(manifest in packages, f"compiler package is outside the actual workspace metadata: {manifest}")
        package = packages[manifest]
        require(package["name"] == env["CARGO_PKG_NAME"] and package["version"] == env.get("CARGO_PKG_VERSION"),
                f"compiler package authority mismatch: {path}")
        cwd = Path(unit["cwd"]).resolve()
        crate_name = single(argv, "--crate-name")
        sources = {str((cwd / arg).resolve()) for arg in argv if not arg.startswith("-")}
        targets = [t for t in package["targets"] if str(Path(t["src_path"]).resolve()) in sources
                   and t["name"].replace("-", "_") == crate_name]
        require(len(targets) == 1, f"actual compiler source/target authority is absent or ambiguous: {path}")
        target = targets[0]
        features = []
        for cfg in values(argv, "--cfg"):
            if cfg.startswith("feature="):
                try:
                    features.append(json.loads(cfg[len("feature="):]))
                except json.JSONDecodeError as error:
                    raise ProvenanceError(f"unrecognized actual compiler feature cfg {cfg!r}") from error
        stderr = Path(unit["stderr"])
        require(stderr.resolve().parent == trace_directory and not stderr.is_symlink() and stderr.is_file(),
                f"compiler stderr escapes its trace authority: {stderr}")
        compiler_records = list(json_lines(stderr))
        emitted = {(cwd / row["artifact"]).resolve() for row in compiler_records
                   if row.get("$message_type") == "artifact" and isinstance(row.get("artifact"), str)}
        linked = {(cwd / row["artifact"]).resolve() for row in compiler_records
                  if row.get("$message_type") == "artifact" and row.get("emit") == "link"
                  and isinstance(row.get("artifact"), str)}
        require(emitted, f"actual compiler emitted no artifact identities; do not infer a unit from output order or harness conventions: {path}")
        candidates = [row for row in artifacts if row["package_id"] == package["id"]
                      and row["target"] == target and sorted(row["features"]) == sorted(features)
                      and emitted_artifact_matches(row, emitted, linked, root)]
        require(candidates, f"actual compiler artifacts have no Cargo package/target/profile/features binding: {path}")
        for artifact in candidates:
            for filename in artifact["filenames"]:
                output = (root / filename).resolve()
                require(output.is_file(), f"actual compiler output is missing: {output}")
                compiler_outputs[str(output)] = digest(output.read_bytes())
        externs = []
        for binding in values(argv, "--extern"):
            if "=" not in binding:
                externs.append({"binding": binding, "kind": "compiler-sysroot"})
                continue
            alias, filename = binding.split("=", 1)
            filename = str((cwd / filename).resolve())
            dependencies = [artifact for artifact in artifacts
                            if filename in {str((root / f).resolve()) for f in artifact.get("filenames", [])}]
            require(dependencies, f"actual --extern {alias} has no Cargo artifact authority: {filename}")
            options = {frozen({"package": normalized(artifact["package_id"].replace(root.as_uri(), "<workspace>"), root),
                               "target": normalized(artifact["target"], root),
                               "profile": artifact["profile"], "features": sorted(artifact["features"])})
                       for artifact in dependencies}
            require(len(options) == 1, f"actual --extern binding is ambiguous: {binding}")
            externs.append({"binding": alias, "actual_dependency_unit": json.loads(next(iter(options)))})
        contexts = {unit_key(package, target, row["profile"], features, argv, root,
                             sorted(externs, key=frozen), {key: env[key] for key in ("CLIPPY_ARGS", "CLIPPY_CONF_DIR", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS") if key in env}) for row in candidates}
        require(len(contexts) == 1, f"actual compiler profile attribution is ambiguous: {path}")
        context = next(iter(contexts))
        captured_artifacts.update(frozen({"package_id": row["package_id"], "target": row["target"],
                                         "profile": row["profile"], "features": row["features"],
                                         "filenames": row["filenames"]}) for row in candidates)
        trace_files[str(path)] = digest(path.read_bytes())
        trace_files[str(stderr)] = digest(stderr.read_bytes())
        for message in source_diagnostics(compiler_records):
            payload = structured(message)
            coverage = frozen({"package_id": package["id"], "target": target, "message": payload})
            captured_messages[coverage] += 1
            bound.append({"unit": context, "message": payload, "package_id": package["id"]})
    cargo_messages = Counter()
    for row in records(cargo_log, "compiler-message"):
        if row["package_id"] not in {p["id"] for p in packages.values() if p["name"] in PACKAGES}:
            continue
        if row["message"].get("level") in {"warning", "error"}:
            cargo_messages[frozen({"package_id": row["package_id"], "target": row["target"],
                                   "message": structured(row["message"])})] += 1
    require(
        cargo_messages == captured_messages,
        "maintained Cargo diagnostic multiplicities differ from actual compiler units; "
        "cached/unattributed diagnostics cannot be inherited "
        f"(cargo={sum(cargo_messages.values())}, captured={sum(captured_messages.values())}, "
        f"cargo_only={sum((cargo_messages - captured_messages).values())}, "
        f"captured_only={sum((captured_messages - cargo_messages).values())})",
    )
    required_artifacts = {frozen({"package_id": row["package_id"], "target": row["target"],
                                  "profile": row["profile"], "features": row["features"],
                                  "filenames": row["filenames"]}) for row in artifacts
                          if row["package_id"] in {p["id"] for p in packages.values() if p["name"] in PACKAGES}
                          and "custom-build" not in row["target"]["kind"]}
    require(required_artifacts <= captured_artifacts,
            "a maintained Cargo unit has no actual compiler capture; use a fresh target or invalidate its source mtime, never guess a cached unit identity")
    return bound, {"units_bound": len(captured_artifacts), "diagnostics_bound": len(bound),
                   "trace_files_sha256": trace_files,
                   "compiler_outputs_sha256": compiler_outputs,
                   "cargo_diagnostic_multiplicities_exact": True,
                   "all_maintained_artifacts_captured": True}
