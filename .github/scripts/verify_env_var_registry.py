"""Inventory first-party runtime env reads without building the workspace.

Use literal keys (or literal-valued Rust constants) at read sites. This is a
source check, not macro expansion or arbitrary data-flow analysis. Extend the
reader patterns and tests if introducing a new wrapper or read syntax.
"""

from __future__ import annotations

import ast
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys


REGISTRY = ".github/scripts/env_var_registry.json"
NAME = r"(?:ONNX_GENAI|NXRT)_[A-Z0-9_]+"
KEY = rf'(?:"{NAME}"|(?:\w+::)*[A-Z_][A-Z_0-9]*)'
RUST_VAR = r"\b(?:std::)?env::var(?:_os)?"
EXPERIMENT_VAR = r"\bbench_tuning::var(?:_os)?"
RUST_READERS = (
    ("runtime", re.compile(rf"{RUST_VAR}\s*\(\s*&?\s*({KEY})\s*[,)]")),
    ("experiment", re.compile(rf"{EXPERIMENT_VAR}\s*\(\s*({KEY})\s*[,)]")),
    # clap::Arg::env has one argument; process::Command::env writes and has two.
    ("runtime", re.compile(rf"\.env\s*\(\s*(?:(?:\w+\.then_some|Some)\(\s*)?"
                           rf'("{NAME}")\s*\)?\s*,?\s*\)')),
)
LOOKUP_READERS = {
    "nxrt-engine": re.compile(rf"\bparse_env_bytes\(\s*({KEY})\s*\)"),
    "nxrt-ep-cuda": re.compile(rf"\b(?:env_usize|parse_numeric_env)\(\s*({KEY})\s*[,)]"),
    "nxrt-runtime-config": re.compile(
        rf"\b(?:env_(?:bool|opt_bool|i64|path|utf8_path|string)\(\s*&lookup\s*,"
        rf"|\blookup\()\s*({KEY})\s*[,)]"
    ),
    "nxrt-ort-sys": re.compile(rf"\bnon_empty_path\(\s*({KEY})\s*,\s*&mut lookup\b"),
}
CLAP_ATTRIBUTE = re.compile(r"#\[\s*(?:clap::)?(?:arg|clap)\b[^\]]*\]", re.DOTALL)
CLAP_ENV = re.compile(rf"\benv\s*=\s*({KEY})")
CONST = re.compile(rf"\bconst\s+(\w+)\s*:\s*&\s*(?:'static\s+)?str\s*=\s*\"({NAME})\"\s*;")
RUST_LIST_READ = re.compile(
    rf'\[(?P<keys>\s*"{NAME}"(?:\s*,\s*"{NAME}")*\s*,?\s*)\]'
    rf'\s*\.(?:iter|into_iter)\(\)\s*\.any\(\s*\|(?P<key>\w+)\|\s*{{?\s*'
    rf'{RUST_VAR}\s*\(\s*(?P=key)\s*\)'
)
NATIVE_READER = re.compile(rf'\b(?:getenv|secure_getenv|_wgetenv|GetEnvironmentVariable[AW]?)'
                           rf'\s*\(\s*L?"({NAME})"\s*[,)]')
NATIVE_EXTENSIONS = {".c", ".cc", ".cpp", ".cxx", ".cu", ".h", ".hpp", ".m", ".mm", ".patch"}
NON_PRODUCT_CRATES = {"nxrt-bench", "nxrt-ort-testkit"}

# Keep environment keys and test-only feature names visible to the reader
# patterns. Retain all line numbers for diagnostics.
TEST_FEATURE = r"(?:gpu-tests|[\w-]+-test-probe)"
LEXICAL = re.compile(
    r'//[^\n]*|/\*|(?:br|r)(?P<hash>#{0,255})".*?"(?P=hash)'
    r'|R"(?P<delim>[^()\\\s"]{0,16})\(.*?\)(?P=delim)"'
    r'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\\n])\'',
    re.DOTALL,
)
COMMENT_BOUNDARY = re.compile(r"/\*|\*/")
TEST_ATTRIBUTE = re.compile(
    rf'#\[\s*(?:test\s*\]|cfg\(\s*(?:test\s*\)|all\(\s*test\b|'
    rf'(?:any\(\s*test\s*,\s*)?feature\s*=\s*"{TEST_FEATURE}"\s*\))[^\]]*\])'
)
MODULE_DECLARATION = re.compile(r"\s*mod\s+(\w+)\s*;")
DELIMITER = re.compile(r"[()\[\]{};,]")

Read = tuple[str, str, str]  # (name, owner, scope)


def blank(text: str) -> str:
    return re.sub(r"[^\n]", " ", text)


def visible_code(text: str) -> str:
    parts = []
    end = 0
    while token := LEXICAL.search(text, end):
        parts.append(text[end:token.start()])
        end = token.end()
        value = token[0]
        if value == "/*":
            depth = 1
            for boundary in COMMENT_BOUNDARY.finditer(text, end):
                depth += 1 if boundary[0] == "/*" else -1
                if depth == 0:
                    end = boundary.end()
                    break
            else:
                end = len(text)
            parts.append(blank(text[token.start():end]))
            continue
        if value.startswith(("r", "br", "R", '"')):
            first, last = value.find('"'), value.rfind('"')
            key = value[first + 1:last]
            if not (re.fullmatch(NAME, key) or re.fullmatch(TEST_FEATURE, key)):
                key = blank(key)
            # Keep the quotes: masking a value entirely would misread
            # Command::env("NXRT_KEY", "value") as a one-argument Clap read.
            parts.append(" " * first + f'"{key}"' + " " * (len(value) - last - 1))
            continue
        parts.append(blank(value))
    parts.append(text[end:])
    return "".join(parts)


def strip_test_items(text: str) -> str:
    pieces = []
    end = 0
    for attribute in TEST_ATTRIBUTE.finditer(text):
        if attribute.start() < end:
            continue
        pieces.append(text[end:attribute.start()])
        depth = 0
        for token in DELIMITER.finditer(text, attribute.end()):
            if token[0] in "([{":
                depth += 1
            elif token[0] in ")]}":
                depth -= 1
            if depth == 0 and token[0] in "};,":
                end = token.end()
                break
        else:
            end = len(text)
        pieces.append(blank(text[attribute.start():end]))
    pieces.append(text[end:])
    return "".join(pieces)


def source_owner(path: Path) -> str | None:
    parts = path.parts
    if len(parts) < 4:
        return None
    root, owner, folder = parts[:3]
    if owner in NON_PRODUCT_CRATES or owner.endswith("-conformance"):
        return None
    if (
        any(part in {"tests", "benches", "examples"} or part.endswith("_tests")
            for part in parts[3:-1])
        or path.stem in {"tests", "test_support", "conformance"}
        or path.stem.endswith("_tests")
        or path.stem.startswith("test_")
    ):
        return None
    if root == "crates" and (
        (folder == "src" and path.suffix == ".rs")
        or (folder in {"src", "native"} and path.suffix in NATIVE_EXTENSIONS)
        or (folder == "python" and path.suffix == ".py")
    ):
        return owner
    if root == "python" and folder == "src" and path.suffix == ".py":
        return owner
    return None


def rust_keys(code: str, owner: str):
    for scope, pattern in RUST_READERS:
        if scope == "experiment" and owner != "nxrt-ep-cuda":
            scope = "runtime"
        for match in pattern.finditer(code):
            yield match[1], scope, match.start(1)
    if reader := LOOKUP_READERS.get(owner):
        for match in reader.finditer(code):
            yield match[1], "runtime", match.start(1)
    for array in RUST_LIST_READ.finditer(code):
        for key in re.finditer(rf'"{NAME}"', array["keys"]):
            yield key[0], "runtime", array.start("keys") + key.start()
    for attribute in CLAP_ATTRIBUTE.finditer(code):
        if match := CLAP_ENV.search(attribute[0]):
            yield match[1], "runtime", attribute.start() + match.start(1)
    for imports in re.finditer(r"\buse\s+std::env::(\{[^}]*\}|[^;{}]+)\s*;", code):
        for match in re.finditer(r"\b(var(?:_os)?)(?:\s+as\s+(\w+))?(?=\s*[,}]|\s*$)", imports[1]):
            alias = match[2] or match[1]
            for call in re.finditer(rf"(?<![\w:.]){alias}\s*\(\s*({KEY})\s*[,)]", code):
                yield call[1], "runtime", call.start(1)


def native_keys(text: str, patch: bool):
    added = set()
    if patch:
        lines = []
        for number, line in enumerate(text.splitlines(keepends=True), 1):
            if line.startswith("+") and not line.startswith("+++ "):
                added.add(number)
                lines.append(line[1:])
            elif line.startswith(" "):
                lines.append(line[1:])
            else:
                lines.append(blank(line))
        text = "".join(lines)
    code = visible_code(text)
    for match in NATIVE_READER.finditer(code):
        first = code.count("\n", 0, match.start()) + 1
        last = first + match[0].count("\n")
        if not patch or any(line in added for line in range(first, last + 1)):
            yield match[1], last


def python_keys(text: str, path: Path):
    tree = ast.parse(text, filename=str(path))
    os_modules = {"os"}
    environ_names = set()
    getenv_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            os_modules.update(alias.asname or "os" for alias in node.names if alias.name == "os")
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            environ_names.update(alias.asname or alias.name for alias in node.names if alias.name == "environ")
            getenv_names.update(alias.asname or alias.name for alias in node.names if alias.name == "getenv")

    def os_attribute(node: ast.AST, name: str) -> bool:
        return (isinstance(node, ast.Attribute) and node.attr == name
                and isinstance(node.value, ast.Name) and node.value.id in os_modules)

    def environ(node: ast.AST) -> bool:
        return os_attribute(node, "environ") or isinstance(node, ast.Name) and node.id in environ_names

    for node in ast.walk(tree):
        key = None
        if isinstance(node, ast.Call) and node.args:
            func = node.func
            if (os_attribute(func, "getenv")
                or isinstance(func, ast.Name) and func.id in getenv_names
                or isinstance(func, ast.Attribute) and environ(func.value)
                and func.attr in {"get", "setdefault", "pop"}):
                key = node.args[0]
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and environ(node.value):
            key = node.slice
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            if isinstance(node.ops[0], (ast.In, ast.NotIn)) and environ(node.comparators[0]):
                key = node.left
        if isinstance(key, ast.Constant) and isinstance(key.value, str) and re.fullmatch(NAME, key.value):
            yield key.value, key.lineno


def collect_reads(sources: dict[Path, str]) -> dict[Read, set[str]]:
    found: dict[Read, set[str]] = defaultdict(set)
    rust: dict[Path, tuple[str, str]] = {}
    test_modules: set[Path] = set()
    crate_constants: dict[tuple[str, str], set[str]] = defaultdict(set)
    local_constants: dict[tuple[Path, str], list[tuple[int, str]]] = defaultdict(list)

    for path, text in sources.items():
        owner = source_owner(path)
        if owner is None:
            continue
        if path.suffix == ".rs":
            potentially_reads = re.search(r"ONNX_GENAI_|NXRT_|\benv::|\bbench_tuning::", text)
            if not potentially_reads and not ("mod " in text and TEST_ATTRIBUTE.search(text)):
                continue
            code = visible_code(text)
            for attribute in TEST_ATTRIBUTE.finditer(code):
                if match := MODULE_DECLARATION.match(code, attribute.end()):
                    directory = path.parent if path.stem in {"lib", "mod", "main"} else path.with_suffix("")
                    test_modules.add(directory / match[1])
            if potentially_reads:
                rust[path] = owner, strip_test_items(code)
        elif re.search(NAME, text):
            keys = python_keys(text, path) if path.suffix == ".py" else native_keys(
                text, patch=path.suffix == ".patch"
            )
            for name, line in keys:
                found[name, owner, "runtime"].add(f"{path.as_posix()}:{line}")

    rust = {path: source for path, source in rust.items()
            if path.with_suffix("") not in test_modules
            and not any(parent in test_modules for parent in path.parents)}
    for path, (owner, code) in rust.items():
        for match in CONST.finditer(code):
            crate_constants[owner, match[1]].add(match[2])
            local_constants[path, match[1]].append((match.start(), match[2]))

    for path, (owner, code) in rust.items():
        for key, scope, position in rust_keys(code, owner):
            if key.startswith('"'):
                names = {key[1:-1]}
            else:
                parts = key.split("::")
                symbol = parts[-1]
                local = local_constants.get((path, symbol), [])
                if len(parts) == 1 and local:
                    # The local form also covers same-named function-local
                    # constants, e.g. two numeric env settings called NAME.
                    names = {next((name for offset, name in reversed(local) if offset < position), local[0][1])}
                else:
                    crate = parts[0].replace("_", "-")
                    if not crate.startswith(("nxrt-", "onnx-")):
                        crate = owner
                    names = crate_constants.get((crate, symbol), set())
                    if not names and crate != owner:
                        # A peer crate can re-export the declaration.
                        matches = {name for (_, ident), values in crate_constants.items()
                                   if ident == symbol for name in values}
                        if len(matches) == 1:
                            names = matches
            for name in names:
                line = code.count("\n", 0, position) + 1
                found[name, owner, scope].add(f"{path.as_posix()}:{line}")
    return found


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args])


def repository_sources(repo: Path) -> dict[Path, str]:
    sources = {}
    files = git(repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
                "crates", "python")
    for file in files.decode("utf-8").split("\0"):
        path = Path(file)
        if source_owner(path) is None:
            continue
        try:
            sources[path] = (repo / path).read_text(encoding="utf-8")
        except FileNotFoundError:
            # A tracked file deleted in the worktree must not keep an entry live.
            continue
    return sources


def manifest_keys(data: dict) -> tuple[set[Read], set[Read]]:
    def key(name: str, owner: str, scope: str) -> Read:
        if not re.fullmatch(NAME, name) or not re.fullmatch(r"[a-z0-9-]+", owner):
            raise ValueError(f"{name!r} in {owner!r}: use a prefixed env name and owning package")
        if scope not in {"runtime", "experiment"}:
            raise ValueError(f"{name} in {owner}: scope must be 'runtime' or 'experiment'")
        return name, owner, scope

    legacy: set[Read] = set()
    registered: set[Read] = set()
    for owner, names in data["legacy"].items():
        for name in names:
            entry = key(name, owner, "runtime")
            if entry in legacy:
                raise ValueError(f"{name} in {owner}: duplicate legacy entry")
            legacy.add(entry)
    for row in data["registered"]:
        entry = key(row["name"], row["owner"], row["scope"])
        if entry in legacy or entry in registered:
            raise ValueError(f"{entry[0]} in {entry[1]}: duplicate registration; keep only one entry")
        fields = ["purpose", "default"]
        if entry[2] == "experiment":
            fields.append("retirement")
        for field in fields:
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{entry[0]} in {entry[1]}: registration requires a nonempty {field!r}")
        registered.add(entry)
    return legacy, registered


def registry_errors(
    reads: dict[Read, set[str]], legacy: set[Read], registered: set[Read],
    base_legacy: set[Read] | None = None,
) -> list[str]:
    expected = legacy | registered
    errors = []
    for name, owner, scope in sorted(reads.keys() - expected):
        evidence = ", ".join(sorted(reads[name, owner, scope]))
        errors.append(f"{name} ({owner}, {scope}) read at {evidence} is not registered. "
                      "Prefer existing config or add a 'registered' entry with purpose and default"
                      + (" and retirement criteria." if scope == "experiment" else "."))
    for name, owner, scope in sorted(expected - reads.keys()):
        errors.append(f"{name} ({owner}, {scope}) has no matching reader. "
                      "Remove its registry entry or correct the owner/scope.")
    if base_legacy is not None:
        for name, owner, _ in sorted(legacy - base_legacy):
            errors.append(f"{name} ({owner}) is a new legacy entry. Use 'registered' instead; "
                          "the legacy inventory can only shrink.")
    return errors


def verify_registry(repo: Path, base: str | None) -> int:
    try:
        legacy, registered = manifest_keys(json.loads((repo / REGISTRY).read_text(encoding="utf-8")))
        base_legacy = None
        if base and git(repo, "ls-tree", "--name-only", base, "--", REGISTRY):
            base_legacy, _ = manifest_keys(json.loads(git(repo, "show", f"{base}:{REGISTRY}")))
        reads = collect_reads(repository_sources(repo))
        errors = registry_errors(reads, legacy, registered, base_legacy)
    except (OSError, ValueError, KeyError, TypeError, SyntaxError, subprocess.CalledProcessError) as error:
        print(f"Cannot verify {REGISTRY}: {error}. Check the registry, reader source and git base.", file=sys.stderr)
        return 1
    if errors:
        print(f"Environment variable registry check failed ({REGISTRY}):", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print(f"env var registry: {len(legacy)} legacy and {len(registered)} registered owning-package reads")
    return 0
