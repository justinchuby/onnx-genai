"""Verify maintained Fancy Regex archive provenance and corresponding sources.

Python3.11+. This is source/artifact integrity, not a matcher runtime test.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
import tomllib
PACKAGE = "onnx-genai-fancy-regex"
FIXED = ("Cargo.toml", "build.rs", "LICENSE", "NOTICE.md", "UPSTREAM.json", "CHANGES.md", "RESOURCE_BOUNDARY.md", "README.md", "verify_distribution.py")
def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
def source_context(root: Path) -> tuple[Path, str]:
    if (root/"crates"/PACKAGE).is_dir():
        version=tomllib.loads((root/"Cargo.toml").read_text())["workspace"]["package"]["version"]
        return root/"crates"/PACKAGE,version
    manifest=tomllib.loads((root/"Cargo.toml").read_text())
    if manifest["package"]["name"]!=PACKAGE:
        raise ValueError(f"{root} is not the maintained matcher source; select its matching checkout")
    version=manifest["package"]["version"]
    if isinstance(version,dict):
        for parent in root.parents:
            if (parent/"Cargo.toml").is_file():
                outer=tomllib.loads((parent/"Cargo.toml").read_text())
                if "workspace" in outer:
                    return root,outer["workspace"]["package"]["version"]
        raise ValueError("inherited matcher version has no workspace; pass the matching workspace source root")
    return root,version

def safe(name: str) -> None:
    p=PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name:
        raise ValueError(f"unsafe source member {name!r}; package regular relative source files")
def verify_embedded_sources(crate: Path, provenance: dict) -> None:
    origins=provenance.get("embedded_sources",[])
    if len(origins)!=1 or (origins[0].get("name"),origins[0].get("version"))!=("regex-syntax","0.8.11"):
        raise ValueError("embedded Unicode source provenance is missing or changed; retain the pinned regex-syntax origin")
    origin=origins[0]
    def regular(name: str) -> bytes:
        safe(name);path=crate/name
        if path.is_symlink() or not path.resolve().is_relative_to(crate.resolve()):
            raise ValueError("embedded source must be a regular file inside its maintained crate")
        return path.read_bytes()
    archive=regular(origin["archive"])
    if sha(archive)!=origin["sha256"]:
        raise ValueError("embedded regex-syntax archive hash differs; restore its pinned original archive")
    if set(origin["licenses"])!={"LICENSE-MIT","LICENSE-APACHE","src/unicode_tables/LICENSE-UNICODE"} or set(origin["files"])!={"src/unicode_tables/case_folding_simple.rs"}:
        raise ValueError("embedded Unicode source/license mapping differs; retain complete original attribution")
    with tarfile.open(fileobj=io.BytesIO(archive),mode="r:gz") as handle:
        members={}
        for member in handle.getmembers():
            safe(member.name)
            if member.isfile():
                if member.name in members:raise ValueError("duplicate embedded provenance member")
                members[member.name]=member
            elif not member.isdir():raise ValueError("embedded provenance contains nonregular members")
        for original,entry in {**origin["files"],**origin["licenses"]}.items():
            safe(original);key=f"regex-syntax-0.8.11/{original}"
            if key not in members:raise ValueError(f"embedded original source/license is missing: {original}")
            data=handle.extractfile(members[key]).read()
            if sha(data)!=entry["sha256"] or regular(entry["path"])!=data:
                raise ValueError(f"embedded source/license hash differs for {original}; restore the exact pinned source")

def verify_source(root: Path) -> dict[str,bytes]:
    crate,_=source_context(root)
    provenance=json.loads((crate/"UPSTREAM.json").read_bytes())
    verify_embedded_sources(crate,provenance)
    archive=provenance["archive"];safe(archive)
    original=(crate/archive).read_bytes()
    if sha(original)!=provenance["sha256"]:
        raise ValueError("original fancy-regex archive hash differs; restore the pinned registry archive")
    with tarfile.open(fileobj=io.BytesIO(original),mode="r:gz") as handle:
        members={}
        for member in handle.getmembers():
            safe(member.name)
            if member.isfile():members[member.name]=member
            elif not member.isdir():raise ValueError("original crate contains nonregular provenance members")
        for name,digest in provenance["source_files"].items():
            safe(name);key=f"fancy-regex-0.17.0/{name}"
            if key not in members or sha(handle.extractfile(members[key]).read())!=digest:
                raise ValueError(f"original source hash differs for {name}; repair archive/provenance")
    result={name:(crate/name).read_bytes() for name in FIXED}
    for directory in ("src","tests","upstream"):
        for p in sorted((crate/directory).rglob("*")):
            if p.is_symlink():raise ValueError(f"matcher source {p} is a symlink; restore regular source")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc":result[p.relative_to(crate).as_posix()]=p.read_bytes()
    source={name:sha(data) for name,data in result.items() if name.startswith(("src/","tests/"))}
    if source!=provenance["maintained_files"]:
        raise ValueError("maintained matcher source hashes differ; review changes and refresh the explicit provenance ledger")
    if result["LICENSE"]!=_original_license(original):
        raise ValueError("original MIT license differs; retain its exact permission and copyright notice")
    return result

def _original_license(data: bytes) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(data),mode="r:gz") as handle:
        return handle.extractfile("fancy-regex-0.17.0/LICENSE").read()
def _dependency(value):
    result={"version":value} if isinstance(value,str) else dict(value)
    result.setdefault("default-features",True)
    result.setdefault("optional",False)
    result["features"]=sorted(set(result.get("features",[])))
    return result

def validate_manifest(expected: bytes, actual: bytes, version: str) -> None:
    before=tomllib.loads(expected.decode());after=tomllib.loads(actual.decode())
    for field in ("name","edition","license","rust-version"):
        if after["package"].get(field)!=before["package"].get(field):
            raise ValueError(f"packaged matcher {field} differs; rebuild from the frozen manifest")
    actual_version=after["package"]["version"]
    if actual_version!=before["package"]["version"] and actual_version!=version:
        raise ValueError("packaged matcher version differs from the workspace release")
    for field,default in (("build","build.rs"),("readme","README.md"),("license-file",None)):
        if after["package"].get(field,default)!=before["package"].get(field,default):
            raise ValueError(f"packaged matcher {field} changed its source/notice boundary")
    for field,default in (("path","src/lib.rs"),("crate-type",["lib"]),("proc-macro",False)):
        if after.get("lib",{}).get(field,default)!=before.get("lib",{}).get(field,default):
            raise ValueError(f"packaged matcher library {field} changed its source/ABI")
    if after.get("features")!=before.get("features"):
        raise ValueError("packaged matcher features differ; preserve accepted matcher syntax/capabilities")
    if after.get("lib",{}).get("name")!=before["lib"]["name"]:
        raise ValueError("packaged matcher library name differs")
    for table in ("dependencies","dev-dependencies","build-dependencies"):
        a={k:_dependency(v) for k,v in before.get(table,{}).items()}
        b={k:_dependency(v) for k,v in after.get(table,{}).items()}
        if a.keys()!=b.keys():raise ValueError(f"packaged matcher {table} changed its dependency set")
        for name,old in a.items():
            new=b[name]
            if "path" in old and "path" not in new:
                # Cargo registry normalization removes only the authored local
                # path. Exact package/version/features/source remain required.
                old=dict(old);old.pop("path")
            if old!=new:raise ValueError(f"packaged matcher {table} {name!r} changed version/features/source")

def artifact_members(path: Path) -> dict[str,bytes]:
    result={}
    if path.suffix==".whl":
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                safe(member.filename)
                if member.is_dir():continue
                if member.filename in result:raise ValueError("duplicate wheel source member")
                # Index only covered source, never read model/compiled-library blobs.
                if f"{PACKAGE}-" in member.filename:result[member.filename]=archive.read(member)
    else:
        with tarfile.open(path,mode="r:gz") as archive:
            for member in archive.getmembers():
                safe(member.name)
                if member.isdir():continue
                if not member.isfile():raise ValueError("source artifact contains nonregular members")
                if member.name in result:raise ValueError("duplicate source archive member")
                result[member.name]=archive.extractfile(member).read()
    return result

def verify_artifact(root: Path, artifact: Path) -> None:
    expected=verify_source(root);_,version=source_context(root);members=artifact_members(artifact)
    candidates=[name[:-len("UPSTREAM.json")] for name in members if name.endswith("/UPSTREAM.json") and PACKAGE in name]
    if not candidates:raise ValueError(f"{artifact.name} omits maintained matcher source/notices; include this dependency's OUT_DIR source staging")
    for prefix in candidates:
        for name,data in expected.items():
            packed=members.get(prefix+name)
            if packed is None:raise ValueError(f"{artifact.name} omits matcher source {name}")
            if name=="Cargo.toml":validate_manifest(data,packed,version)
            elif packed!=data:raise ValueError(f"{artifact.name} changed matcher source {name}; rebuild from the frozen source")
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--check-source",action="store_true")
    parser.add_argument("--directory",type=Path)
    parser.add_argument("artifacts",nargs="*",type=Path)
    args=parser.parse_args()
    verify_source(args.source_root)
    artifacts=list(args.artifacts)
    if args.directory is not None:
        artifacts += sorted(args.directory.glob("*.whl")) + sorted(args.directory.glob("*.tar.gz"))
        if not artifacts:
            parser.error("no distribution archives selected from --directory; provide populated actual artifacts")
    for artifact in artifacts:verify_artifact(args.source_root,artifact)
    print(f"maintained matcher source integrity checked; {len(artifacts)} actual distribution archives inspected; runtime tests not performed")
if __name__=="__main__":main()
