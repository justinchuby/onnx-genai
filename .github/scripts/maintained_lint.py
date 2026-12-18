"""Exact maintained-upstream lint provenance; no diagnostic-name allowlist."""
from __future__ import annotations

from collections import Counter
import difflib
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tomllib
from types import MappingProxyType

# Only forks whose original sources compile against the current dependency graph
# can inherit diagnostics. The toktrie adapter now uses nxrt-model-io and goes
# through strict Clippy like other workspace code.
PACKAGES = (
    "nxrt-regex-automata", "nxrt-fancy-regex",
    "nxrt-minijinja", "nxrt-minijinja-contrib",
)


def validate_minijinja_pair(metadata, root):
    """The two explicit forks must share one actual Value/State implementation.

    Used on both current and original metadata, before either collection builds.
    No registered-name, feature-union or dependency-source fallback is accepted.
    """
    names = ("nxrt-minijinja", "nxrt-minijinja-contrib")
    groups = {name: [p for p in metadata["packages"] if p["name"] == name] for name in names}
    if not any(groups.values()):
        return
    require(all(len(groups[name]) == 1 for name in names), "maintained MiniJinja requires exactly one canonical core and contrib package")
    core, contrib = (groups[name][0] for name in names)
    for package in (core, contrib):
        require(not package.get("source") and Path(package["manifest_path"]).resolve() == (root / "crates" / package["name"] / "Cargo.toml").resolve(),
                "maintained MiniJinja metadata uses a foreign manifest/source instead of its exact workspace package")
    require(core["version"] == contrib["version"], "maintained MiniJinja core/contrib release versions differ")
    require(not any(p["name"] in ("minijinja", "minijinja-contrib") for p in metadata["packages"]),
            "original registry MiniJinja would introduce a second Value/State implementation; use the maintained typed dependency pair")
    require(not any(d["name"] in ("minijinja", "minijinja-contrib") for p in metadata["packages"] for d in p.get("dependencies",[])),
            "workspace dependency still selects an original MiniJinja type instance under another alias")
    edges = [d for d in contrib["dependencies"] if (d.get("rename") or d["name"]) == "minijinja"]
    require({d.get("kind") for d in edges} == {None, "dev"} and len(edges) == 2,
            "contrib must bind both normal and dev minijinja edges to the same maintained core")
    for edge in edges:
        require(edge["name"] == names[0] and not edge.get("source")
                and Path(edge.get("path", "")).resolve() == Path(core["manifest_path"]).parent.resolve()
                and edge["req"] == "=" + core["version"],
                "contrib normal/dev minijinja edge differs from the canonical versioned Value/State source")
    owners = [p for p in metadata["packages"] if p["name"] == "nxrt-model-io"]
    adapters = [p for p in metadata["packages"] if p["name"] == "nxrt-ort"]
    if owners or adapters:
        require(len(owners) == 1, "maintained templates require exactly one canonical ModelIO owner")
        owner = owners[0]
        require(not owner.get("source") and Path(owner["manifest_path"]).resolve()
                == (root / "crates" / "nxrt-model-io" / "Cargo.toml").resolve(),
                "ModelIO template owner must use its exact workspace manifest/source")
        for alias, target in zip(("minijinja", "minijinja-contrib"), (core, contrib)):
            deps = [d for d in owner["dependencies"] if (d.get("rename") or d["name"]) == alias and d.get("kind") is None]
            require(len(deps) == 1 and deps[0]["name"] == target["name"] and not deps[0].get("source")
                    and Path(deps[0].get("path", "")).resolve() == Path(target["manifest_path"]).parent.resolve()
                    and deps[0]["req"] == "=" + target["version"],
                    "ModelIO must resolve the same exact versioned maintained MiniJinja core/contrib aliases")
        require(len(adapters) <= 1, "maintained templates require at most one canonical ORT adapter")
        for adapter in adapters:
            deps = [d for d in adapter["dependencies"] if d["name"] == owner["name"] and d.get("kind") is None]
            require(len(deps) == 1 and not deps[0].get("source")
                    and Path(deps[0].get("path", "")).resolve() == Path(owner["manifest_path"]).parent.resolve()
                    and deps[0]["req"] == "=" + owner["version"],
                    "ORT must consume the exact versioned workspace ModelIO template owner")
            require(not any(d["name"] in names for d in adapter["dependencies"]),
                    "ORT must consume maintained templates through ModelIO, not duplicate direct template dependencies")



class ProvenanceError(RuntimeError):
    """A missing proof is a failure, never an inherited warning."""


def require(condition, message):
    if not condition:
        raise ProvenanceError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_lines(path, *, strict_json=False):
    """Frame JSONL on ASCII LF bytes and decode structured records strictly as UTF-8."""
    for line_number, raw in enumerate(Path(path).read_bytes().split(b"\n"), 1):
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        if not raw.startswith(b"{"):
            continue
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ProvenanceError(
                f"invalid UTF-8 in structured log record at {path}:{line_number}: {error}"
            ) from error
        try:
            value = json.loads(decoded)
        except json.JSONDecodeError as error:
            if strict_json:
                raise ProvenanceError(
                    f"malformed JSON in structured log record at {path}:{line_number}: {error}"
                ) from error
            continue
        if isinstance(value, dict):
            yield value


def records(path, reason):
    for value in json_lines(path):
        if value.get("reason") == reason:
            yield value


def registry_closure(path):
    result = {}
    for row in records(path, "compiler-artifact"):
        identity = row["package_id"]
        if not identity.startswith("registry+"):
            continue
        require("target" in row and "profile" in row, f"incomplete actual Cargo unit context for {identity}")
        target = row["target"]
        context = (tuple(sorted(row["features"])), tuple(target["kind"]), target["name"],
                   tuple(target["crate_types"]), target["edition"], json.dumps(row["profile"], sort_keys=True))
        result.setdefault(identity, set()).add(context)
    return result


def safe_name(name):
    path = PurePosixPath(name)
    require(not path.is_absolute() and ".." not in path.parts and "\\" not in name,
            f"unsafe original source member {name!r}; restore a regular relative source archive")
    return path


def extract_original(archive, expected, destination):
    data = archive.read_bytes()
    require(digest(data) == expected, f"original archive SHA differs: {archive}; restore its pinned bytes")
    members = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as source:
        for entry in source:
            parts = safe_name(entry.name).parts
            if entry.isdir():
                continue
            require(entry.isfile() and len(parts) > 1, f"nonregular source member {entry.name!r}")
            name = str(PurePosixPath(*parts[1:]))
            require(name not in members, f"duplicate original source member {name!r}")
            total += entry.size
            require(total <= 512 * 1024 * 1024, "original source extraction exceeds 512 MiB; review its declared archive")
            value = source.extractfile(entry).read()
            require(len(value) == entry.size, f"truncated original source {entry.name}")
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
            members[name] = digest(value)
    require("Cargo.toml" in members, f"{archive} has no original Cargo manifest")
    return members


def rust_context(helper, *, files=()):
    command = [str(helper)]
    request = {"context_files": [str(p) for p in files]}
    process = subprocess.run(command, input=json.dumps(request), text=True, encoding="utf-8",
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    require(process.returncode == 0,
            f"real Rust source parser failed; keep this failure and update the parser, not a guessed context: {process.stderr}")
    return json.loads(process.stdout)


def _split_lf_lines(text):
    if not text:
        return []
    parts = text.split("\n")
    lines = [part + "\n" for part in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def line_map(original, current):
    old = _split_lf_lines(original)
    new = _split_lf_lines(current)
    result = {}
    for block in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_matching_blocks():
        for offset in range(block.size):
            result[block.b + offset + 1] = block.a + offset + 1
    return result


def owner(scopes, span):
    start = (span["line_start"], span["column_start"] - 1)
    end = (span["line_end"], span["column_end"] - 1)
    candidates = [scope for scope in scopes
                  if (scope["start_line"], scope["start_column"]) <= start
                  and end <= (scope["end_line"], scope["end_column"])]
    return tuple(max(candidates, key=lambda s: len(s["identity"]))["identity"]) if candidates else ()


def span_signature(span, locate, mapping, contexts):
    origin = locate(span["file_name"])
    if origin is None:
        position = ("external", span["file_name"], span["line_start"], span["line_end"],
                    span["column_start"], span["column_end"])
        ownership = ()
    else:
        package, name = origin
        translated = mapping(package, name)
        require(translated is not None, f"new source file {package}/{name}")
        lines = [translated.get(line) for line in range(span["line_start"], span["line_end"] + 1)]
        require(all(line is not None for line in lines)
                and lines == list(range(lines[0], lines[0] + len(lines))),
                f"new or modified source span {package}/{name}:{span['line_start']}")
        position = (package, name, tuple(lines), span["column_start"], span["column_end"])
        ownership = contexts(package, name, span)
    # Absolute byte offsets necessarily shift with inserted lines. Source bytes,
    # mapped line/columns, full highlights and real owning declarations bind the
    # normalized position instead. Never drop labels, suggestions or expansions.
    return (position, ownership, span.get("is_primary", False), span.get("label"),
            span.get("suggested_replacement"), span.get("suggestion_applicability"),
            tuple((row.get("text"), row.get("highlight_start"), row.get("highlight_end"))
                  for row in span.get("text", [])))


def diagnostic_signature(message, locate, mapping, contexts):
    require(message.get("level") != "error", "compiler/error diagnostics are never inherited")
    require(message.get("level") == "warning", "only warnings can be compared as inherited")
    sites = []
    original_site = False

    def visit(item):
        nonlocal original_site
        spans = []
        for span in item.get("spans", []):
            if locate(span["file_name"]) is not None:
                original_site = True
            normalized = span_signature(span, locate, mapping, contexts)
            expansion = span.get("expansion")
            nested = None
            if expansion:
                nested = (expansion.get("macro_decl_name"),
                          visit({"spans": [expansion["span"]]}) if expansion.get("span") else None,
                          visit({"spans": [expansion["def_site_span"]]}) if expansion.get("def_site_span") else None)
            spans.append((normalized, nested))
        value = (item.get("level"), item.get("message"), json.dumps(item.get("code"), sort_keys=True),
                 tuple(spans), tuple(visit(child) for child in item.get("children", [])))
        sites.append(value)
        return value
    result = visit(message)
    require(original_site, "diagnostic has no verified original source site")
    return result


class Comparison:
    def __init__(self, current, original, sources, helper):
        require(set(sources) <= set(PACKAGES), "source authority includes an unlisted maintained package; only the explicit maintained identities may inherit original diagnostics")
        self.current = current.resolve()
        for package, info in sources.items():
            require(set(info) <= {"archive", "archive_sha256", "original_files"}, f"{package}: transformed/unknown source authority fields are forbidden")
        self.original = original.resolve()
        self._origins = MappingProxyType({package: frozenset(info["original_files"]) for package, info in sources.items()})
        self._original_hashes = MappingProxyType({package: MappingProxyType(dict(info["original_files"])) for package, info in sources.items()})
        for package in self._origins:
            require(self._origins[package] == self._original_hashes[package].keys(), f"incomplete immutable original source ledger for {package}")
        self.helper = helper
        self.maps = {}
        self.scopes = {}

    def locate(self, baseline):
        root = self.original if baseline else self.current

        def locate(name):
            path = Path(name)
            if not path.is_absolute():
                path = root / path
            # Resolve lexical /tmp aliases; source symlinks are verified separately.
            path = path.resolve()
            for package in PACKAGES:
                try:
                    relative = path.relative_to(root / "crates" / package)
                    return package, relative.as_posix()
                except ValueError:
                    pass
            try:
                path.relative_to(root)
            except ValueError:
                return None
            raise ProvenanceError(f"non-maintained workspace diagnostic at {name}; existing -D warnings still applies")
        return locate

    def mapping(self, package, name, baseline):
        key = (package, name, baseline)
        if key not in self.maps:
            old = self.original / "crates" / package / name
            new = old if baseline else self.current / "crates" / package / name
            if name not in self._origins[package] or not old.is_file() or not new.is_file():
                self.maps[key] = None
            else:
                self.maps[key] = line_map(old.read_bytes().decode("utf-8"), new.read_bytes().decode("utf-8"))
        return self.maps[key]

    def context(self, package, name, span, baseline):
        old = self.original / "crates" / package / name
        new = self.current / "crates" / package / name
        # Entire unchanged source has no newly copied declaration to disambiguate.
        require(old.is_file() and new.is_file(), f"source context has no current/original counterpart: {package}/{name}")
        if old.read_bytes() == new.read_bytes() or not name.endswith(".rs"):
            return ()
        for path in (old, new):
            if path not in self.scopes:
                result = rust_context(self.helper, files=[path])
                self.scopes[path] = result["contexts"][str(path)]
        return owner(self.scopes[old if baseline else new], span)

    def compare(self, current_log, baseline_log, *, current_units, original_units,
                current_metadata, original_metadata):
        from maintained_lint_units import bind_compiler_units
        for package, files in self._original_hashes.items():
            for name, expected in files.items():
                path = self.original / "crates" / package / name
                require(path.is_file() and digest(path.read_bytes()) == expected,
                        f"SHA-pinned original source changed: {package}/{name}")
        current_registry = registry_closure(current_log)
        original_registry = registry_closure(baseline_log)
        mismatches = {key: {"original": sorted(original_registry.get(key, set())), "current": sorted(current_registry.get(key, set()))}
                      for key in original_registry.keys() | current_registry.keys()
                      if original_registry.get(key, set()) != current_registry.get(key, set())}
        current_bound, current_proof = bind_compiler_units(current_units, current_log, self.current, current_metadata)
        original_bound, original_proof = bind_compiler_units(original_units, baseline_log, self.original, original_metadata)
        originals = Counter()
        for row in original_bound:
            try:
                originals[(row["unit"], diagnostic_signature(row["message"], self.locate(True),
                    lambda p, n: self.mapping(p, n, True), lambda p, n, s: self.context(p, n, s, True)))] += 1
            except ProvenanceError:
                pass  # Baseline-only/scaffold sites cannot exempt actual current code.
        original_occurrences = sum(originals.values())
        inherited = []
        rejected = []
        private_ids = {p["id"] for p in current_metadata["packages"] if p["name"] in PACKAGES}
        nonmaintained = [row for row in records(current_log, "compiler-message")
                         if row["package_id"] not in private_ids]
        for row in [*current_bound, *nonmaintained]:
            message = row["message"]
            if message.get("level") not in ("warning", "error"):
                continue
            result = {"package_id": row["package_id"], "message": message, "unit": row.get("unit")}
            try:
                require(row.get("unit") is not None, "non-maintained diagnostic; original literal -D warnings still applies")
                signature = diagnostic_signature(message, self.locate(False),
                    lambda p, n: self.mapping(p, n, False), lambda p, n, s: self.context(p, n, s, False))
                require(not mismatches, "original dependency identity/feature context is not exactly the actual current graph")
                require(originals.get((row["unit"], signature), 0) > 0,
                        "no remaining byte-original diagnostic occurrence in this exact actual package/target/profile.test/features/dependency unit; remove the new or duplicated warning")
                originals[(row["unit"], signature)] -= 1
                inherited.append(result)
            except ProvenanceError as error:
                result["reason"] = str(error)
                rejected.append(result)
        return {"dependency_mismatch": mismatches, "inherited": inherited, "rejected": rejected,
                "original_signatures": len(originals), "original_diagnostic_occurrences": original_occurrences, "current_unit_proof": current_proof,
                "original_unit_proof": original_proof,
                "status": "passed" if not mismatches and not rejected else "failed"}


def toml_text(value):
    """Emit the full manifest data model, without a dependency-specific rewrite."""
    def scalar(item):
        if isinstance(item, str):
            return json.dumps(item, ensure_ascii=False)
        if isinstance(item, bool):
            return "true" if item else "false"
        if isinstance(item, (int, float)):
            return str(item)
        if isinstance(item, list) and not any(isinstance(v, dict) for v in item):
            return "[" + ", ".join(scalar(v) for v in item) + "]"
        raise ProvenanceError(f"unsupported manifest scalar {type(item).__name__}; extend the typed serializer")
    lines = []
    def table(values, path, array=False):
        if path:
            lines.append(("[[" if array else "[") + ".".join(json.dumps(p) for p in path) + ("]]" if array else "]"))
        for key, item in values.items():
            if not isinstance(item, dict) and not (isinstance(item, list) and any(isinstance(v, dict) for v in item)):
                lines.append(json.dumps(key) + " = " + scalar(item))
        lines.append("")
        for key, item in values.items():
            if isinstance(item, dict):
                table(item, path + [key])
            elif isinstance(item, list) and any(isinstance(v, dict) for v in item):
                require(all(isinstance(v, dict) for v in item), f"mixed manifest table array at {path + [key]}")
                for child in item:
                    table(child, path + [key], True)
    table(value, [])
    result = "\n".join(lines)
    require(tomllib.loads(result) == value, "manifest serializer failed a lossless TOML round trip")
    return result


def version_from_manifest(path):
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    value = data["package"]["version"]
    if isinstance(value, dict):
        require(value == {"workspace": True}, f"unsupported inherited package version at {path}")
        for parent in path.parents:
            manifest = parent / "Cargo.toml"
            if manifest.is_file():
                candidate = tomllib.loads(manifest.read_text(encoding="utf-8"))
                if "package" in candidate.get("workspace", {}):
                    return data["package"]["name"], candidate["workspace"]["package"]["version"]
        raise ProvenanceError(f"no workspace package version for {path}")
    return data["package"]["name"], value


def compiled_dependency_closure(root, current_log):
    """Traverse actual locked edges, filtered by genuinely observed compiler units."""
    lock = tomllib.loads((root / "Cargo.lock").read_text(encoding="utf-8"))
    packages = {(p["name"], p["version"], p.get("source")): p for p in lock["package"]}
    observed = {}
    for row in records(current_log, "compiler-artifact"):
        name, version = version_from_manifest(Path(row["manifest_path"]))
        identity = row["package_id"]
        if identity.startswith("registry+"):
            source = identity.rsplit("#", 1)[0]
        elif identity.startswith("path+"):
            source = None
        else:
            raise ProvenanceError(f"unproved compiled source identity {identity}; add explicit source provenance rather than guessing")
        key = (name, version, source)
        require(key in packages, f"compiled package {key} is absent from the actual lock")
        observed.setdefault(key, {"package_id": identity, "features": set()})["features"].add(tuple(sorted(row["features"])))
    def dependency(text):
        fields = text.split()
        name = fields[0]
        version = fields[1] if len(fields) > 1 else None
        source = " ".join(fields[2:])[1:-1] if len(fields) > 2 else None
        options = [key for key in packages if key[0] == name and (version is None or key[1] == version)
                   and (source is None or key[2] == source)]
        require(len(options) == 1, f"ambiguous locked dependency {text!r}; refuse an unproved dependency graph")
        return options[0]
    queue = [key for key in observed if key[0] in PACKAGES]
    require(queue, "actual Clippy command observed none of the maintained packages; refuse an empty provenance claim")
    visited = set()
    while queue:
        key = queue.pop()
        if key in visited:
            continue
        visited.add(key)
        require(key[2] is not None or key[0] in PACKAGES,
                f"maintained closure contains uncatalogued local dependency {key}; add its exact source contract")
        for text in packages[key].get("dependencies", []):
            child = dependency(text)
            if child in observed:
                queue.append(child)
    return {key: observed[key] | {"checksum": packages[key].get("checksum")}
            for key in visited if key[2] is not None}


def stage_originals(root, baseline, current_log, metadata):
    """Compile only SHA-pinned original bytes; never transform compiler input."""
    workspace = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]
    sources = {}
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root).split(b"\0")
    paths = {os.fsdecode(name) for name in tracked if name}
    for package in PACKAGES:
        paths.update(p.relative_to(root).as_posix() for p in (root / "crates" / package).rglob("*") if p.is_file() and p.name == "Cargo.toml")
    empty = "//! Cargo feature-context scaffold only; never used to prove model execution.\n"
    scaffold_entry = empty + "/// Activate the declared Cargo target without implementing runtime behavior.\npub fn main() {}\n"
    for name in sorted(paths):
        source_path = root / name
        if source_path.name in {"Cargo.toml", ".clippy.toml", "clippy.toml"} and source_path.is_file():
            target = baseline / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source_path.read_bytes())
        elif name.endswith(".rs") and source_path.is_file():
            target = baseline / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(scaffold_entry, encoding="utf-8")
    # Preserve all real target discovery, including unusual source extensions.
    for package in metadata["packages"]:
        for target_info in package["targets"]:
            source_path = Path(target_info["src_path"])
            require(source_path.is_relative_to(root), f"workspace target is outside the mirrored manifest graph: {source_path}")
            target = baseline / source_path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(empty if "proc-macro" in target_info["kind"] else scaffold_entry, encoding="utf-8")
    # Non-member path packages can also be proc-macro providers. Their exact
    # manifests, not package names, decide the target kind.
    for manifest_path in baseline.rglob("Cargo.toml"):
        data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        if data.get("lib", {}).get("proc-macro"):
            target = manifest_path.parent / data["lib"].get("path", "src/lib.rs")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(empty, encoding="utf-8")
    if (root / ".cargo/config.toml").is_file():
        (baseline / ".cargo").mkdir(exist_ok=True)
        (baseline / ".cargo/config.toml").write_bytes((root / ".cargo/config.toml").read_bytes())
    for package in PACKAGES:
        current = root / "crates" / package
        meta = json.loads((current / "UPSTREAM.json").read_bytes())
        destination = baseline / "crates" / package
        destination.mkdir(parents=True, exist_ok=True)
        original_files = extract_original(current / meta["archive"], meta.get("sha256", meta.get("archive_sha256")), destination)
        for name, expected in meta["source_files"].items():
            require(original_files.get(name) == expected, f"original source ledger differs for {package}/{name}")
        # The provider's published archive intentionally omits VCS test assets.
        supplemental = current / "UPSTREAM_VCS_TESTS.json"
        if supplemental.is_file():
            detail = json.loads(supplemental.read_bytes())
            data = (current / detail["archive"]).read_bytes()
            require(digest(data) == detail["archive_sha256"], f"VCS test archive SHA differs for {package}")
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
                for name, expected in detail["copied_missing_test_assets"].items():
                    safe_name(name)
                    member = "regex-" + detail["commit"] + "/" + (name if name.startswith("testdata/") else "regex-automata/" + name)
                    entry = archive.getmember(member)
                    require(entry.isfile(), f"VCS test member is not regular: {member}")
                    value = archive.extractfile(entry).read()
                    require(digest(value) == expected, f"VCS test source SHA differs for {name}")
                    # Root-level VCS assets retain their original sibling
                    # location as well as the maintained package's copied one.
                    # Original integration include_bytes! paths are not patched.
                    repository_path = member.split("/", 1)[1]
                    if repository_path == name:
                        repository_target = destination.parent / name
                        repository_target.parent.mkdir(parents=True, exist_ok=True)
                        if repository_target.exists():
                            require(digest(repository_target.read_bytes()) == expected,
                                    f"conflicting original VCS root asset: {name}")
                        else:
                            repository_target.write_bytes(value)
                    target = destination / name
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(value)
                        original_files[name] = expected
        manifest = tomllib.loads((current / "Cargo.toml").read_text(encoding="utf-8"))
        # Preserve actual private package name/version/MSRV/lib/feature identity,
        # rather than compiling the old Cargo environment under a renamed type.
        # Original archives can contain extra auto-discovered examples absent
        # from this maintained copy. Declare the real current target set
        # explicitly; keep every new target as a feature-only scaffold, never
        # as an original-source diagnostic exemption.
        actual = next(p for p in metadata["packages"] if p["name"] == package)
        for key in ("autolib", "autobins", "autotests", "autobenches", "autoexamples"):
            manifest["package"][key] = False
        for key in ("lib", "bin", "test", "bench", "example"):
            manifest.pop(key, None)
        kinds = {"bin": "bin", "test": "test", "bench": "bench", "example": "example"}
        for info in actual["targets"]:
            if "custom-build" in info["kind"]:
                continue
            kind = next((kinds[k] for k in info["kind"] if k in kinds), "lib")
            declaration = {"name": info["name"], "path": str(Path(info["src_path"]).relative_to(current)),
                           "edition": info["edition"], "test": info["test"], "doctest": info["doctest"], "doc": info["doc"]}
            if info.get("required-features"):
                declaration["required-features"] = info["required-features"]
            if kind == "lib":
                declaration["crate-type"] = info["crate_types"]
                declaration.update(tomllib.loads((current / "Cargo.toml").read_text(encoding="utf-8")).get("lib", {}))
                manifest["lib"] = declaration
            else:
                # Preserve explicit harness/bench settings from the actual
                # manifest instead of guessing them from a target name.
                for original_target in tomllib.loads((current / "Cargo.toml").read_text(encoding="utf-8")).get(kind, []):
                    if original_target.get("name") == info["name"]:
                        declaration.update(original_target)
                manifest.setdefault(kind, []).append(declaration)
        for row in records(current_log, "build-script-executed"):
            if package in row["package_id"]:
                require(not any(row.get(key) for key in ("cfgs", "env", "linked_libs", "linked_paths")),
                        f"{package} build script changes compiler inputs; implement exact replay before accepting it")
        # Keep the original graph's build target and dependency roles. Its real
        # packaging script emits no compiler inputs, as proved just above.
        (destination / "build.rs").write_text(scaffold_entry, encoding="utf-8")
        original_files.pop("Cargo.toml", None)
        original_files.pop("Cargo.lock", None)
        original_files.pop("build.rs", None)
        for name, expected in original_files.items():
            require(digest((destination / name).read_bytes()) == expected,
                    f"original compiler input differs from its pinned archive: {package}/{name}")
        # Only the manifest/build-role context is restored to the actual current
        # graph. Every catalogued Rust/data byte above stays original.
        (destination / "Cargo.toml").write_text(toml_text(manifest), encoding="utf-8")
        sources[package] = {"archive": str(current / meta["archive"]),
                            "archive_sha256": meta.get("sha256", meta.get("archive_sha256")),
                            "original_files": original_files}
    closure = compiled_dependency_closure(root, current_log)
    # Every other manifest/feature/target stays in the graph. Empty source is
    # used only outside the original catalog, so missing new APIs cannot stop
    # the baseline and no scaffold diagnostic can ever exempt real code.
    # Keeping the whole graph preserves Cargo's host/target feature roles;
    # a max-feature union would not prove the proc-macro/build context.
    (baseline / "Cargo.lock").write_bytes((root / "Cargo.lock").read_bytes())
    (baseline / "rust-toolchain.toml").write_bytes((root / "rust-toolchain.toml").read_bytes())
    return sources, closure


def workspace_context(metadata, root):
    """Canonical actual manifest/target graph; source bodies are not a graph input."""
    def normalize(value):
        if isinstance(value, str) and value.startswith(str(root) + os.sep):
            return "<workspace>/" + Path(value).relative_to(root).as_posix()
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        return value
    result = {}
    for package in metadata["packages"]:
        key = (package["name"], package["version"])
        require(key not in result, f"duplicate workspace package identity {key}")
        targets = [normalize(target) for target in package["targets"]]
        dependencies = [normalize(dep) for dep in package["dependencies"]]
        result[key] = {"targets": sorted(targets, key=lambda item: (item["name"], item["kind"])),
                       "dependencies": sorted(dependencies, key=lambda item: json.dumps(item, sort_keys=True)),
                       "features": package["features"], "edition": package["edition"],
                       "rust_version": package["rust_version"], "links": package["links"]}
    return result


def source_inventory(root, output=None):
    """Complete repository inputs; generated/dependency cache roots are explicit."""
    root = root.resolve()
    excluded = {".git", "__pycache__", "node_modules", ".venv", "venv", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache"}
    entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=root).split(b"\0")
    gitlinks = {}
    names = set()
    for entry in entries:
        if not entry:
            continue
        header, encoded = entry.split(b"\t", 1)
        mode, oid, stage = header.decode().split()
        require(stage == "0", "source index has unresolved merge stages; resolve them before freezing lint")
        name = os.fsdecode(encoded)
        names.add(name)
        if mode == "160000":
            gitlinks[name] = oid
    tracked = names.copy()
    for directory, children, files in os.walk(root, topdown=True, followlinks=False):
        parent = Path(directory)
        kept = []
        for child in children:
            path = parent / child
            relative = path.relative_to(root).as_posix()
            if child in excluded or relative == "target" or relative in gitlinks or (output is not None and path.is_relative_to(output)):
                continue
            if path.is_symlink():
                names.add(relative)
            else:
                kept.append(child)
        children[:] = kept
        for file in files:
            path = parent / file
            if file != ".DS_Store" and path.suffix != ".pyc" and not (output is not None and path.is_relative_to(output)):
                names.add(path.relative_to(root).as_posix())
    result = {}
    for name in sorted(names):
        relative = Path(name)
        # Git-tracked inputs are authoritative even inside cache-named paths.
        # Only the workspace-root target is an implicit build cache; a nested
        # target directory may contain actual model/workflow source inputs.
        if name not in tracked and (any(part in excluded for part in relative.parts) or relative.parts[0] == "target" or relative.suffix == ".pyc" or relative.name == ".DS_Store"):
            continue
        path = root / relative
        if name not in tracked and output is not None and path.is_relative_to(output):
            continue
        if name in gitlinks:
            oid = gitlinks[name]
            if not (path / ".git").exists():
                require(not path.exists() or (path.is_dir() and not path.is_symlink() and not any(path.iterdir())), f"uninitialized gitlink contains unbound source: {name}; initialize it and require a clean checkout before freezing")
                result[name] = {"type": "gitlink", "oid": oid, "state": "uninitialized"}
            else:
                head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True, encoding="utf-8").strip()
                dirty = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=all"], text=True, encoding="utf-8")
                require(head == oid and not dirty.strip(), f"dirty or different submodule source at {name}; restore pinned commit {oid} and clean nested source before freezing")
                result[name] = {"type": "gitlink", "oid": oid, "head": head, "state": "clean"}
            continue
        info = path.lstat()
        executable = bool(info.st_mode & 0o111)
        if path.is_symlink():
            require(path.is_file(), f"source directory/dangling symlink cannot prove complete referent coverage: {name}; use a concrete source directory or explicit captured root")
            result[name] = {"type": "symlink", "target": os.readlink(path), "referent_sha256": digest(path.read_bytes()), "executable": executable}
        elif path.is_file():
            result[name] = {"type": "file", "sha256": digest(path.read_bytes()), "executable": executable}
        else:
            raise ProvenanceError(f"unsupported source file type at {name}; a proof cannot read a socket/FIFO/device")
    require(result, "source inventory selected no files; refuse an empty source proof")
    return result
