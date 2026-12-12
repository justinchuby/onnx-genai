"""Verify complete maintained corresponding source; simulations are not runtime evidence."""
from __future__ import annotations
import argparse,hashlib,io,json,tarfile,tomllib,zipfile
from pathlib import Path,PurePosixPath
PACKAGE = "onnx-genai-tokenizers"
ORIGINAL = "tokenizers"
VERSION = "0.23.2"
ARCHIVE_SHA = "7afbf6e88718afcc138bad01d6ccc3051dbbc3b2ce9793d8b8a3aeb610969cfc"
ORIGINAL_DIRECTORIES=("src","tests","testdata","benches","examples","data","resources","upstream")
# Root data/ is downloaded/generated test input, not maintained source. The
# immutable original archive is still inspected with its complete directory set.
DIRECTORIES=tuple(name for name in ORIGINAL_DIRECTORIES if name!="data")
FIXED=("Cargo.toml","build.rs","UPSTREAM.json","CHANGES.md","NOTICE.md","README.md","RESOURCE_BOUNDARY.md","verify_distribution.py")
def sha(data):return hashlib.sha256(data).hexdigest()
def safe(name):
 p=PurePosixPath(name)
 if p.is_absolute()or".."in p.parts or"\\"in name:raise ValueError("unsafe corresponding-source member: "+name)
def read(root,name):
 safe(name);p=root/name
 if p.is_symlink()or not p.is_file()or not p.resolve().is_relative_to(root.resolve()):raise ValueError("source is not a regular file inside its crate: "+name)
 return p.read_bytes()
def context(root):
 if(root/"crates"/PACKAGE).is_dir():return root/"crates"/PACKAGE,tomllib.loads((root/"Cargo.toml").read_text())["workspace"]["package"]["version"]
 manifest=tomllib.loads((root/"Cargo.toml").read_text());assert manifest["package"]["name"]==PACKAGE
 version=manifest["package"]["version"]
 if isinstance(version,str):return root,version
 for parent in root.parents:
  p=parent/"Cargo.toml"
  if p.is_file():
   outer=tomllib.loads(p.read_text())
   if"workspace"in outer:return root,outer["workspace"]["package"]["version"]
 raise ValueError("inherited dependency version requires its matching workspace source root")
def tar_members(data):
 result={};total=0
 with tarfile.open(fileobj=io.BytesIO(data),mode="r:gz")as archive:
  for m in archive.getmembers():
   safe(m.name)
   if m.isdir():continue
   if not m.isfile()or m.name in result:raise ValueError("nonregular or duplicate original source member")
   total+=m.size
   if m.size>64*1024*1024 or total>256*1024*1024:raise ValueError("source archive exceeds bounded verification capacity; review and explicitly update source limits")
   result[m.name]=archive.extractfile(m).read()
 return result
def verify_source(root):
 crate,_=context(root);meta=json.loads(read(crate,"UPSTREAM.json"))
 if(meta["name"],meta["version"],meta["sha256"])!=(ORIGINAL,VERSION,ARCHIVE_SHA):raise ValueError("pinned original source identity/hash differs")
 data=read(crate,meta["archive"])
 if sha(data)!=ARCHIVE_SHA:raise ValueError("original source archive hash differs")
 members=tar_members(data);prefix=ORIGINAL+"-"+VERSION+"/"
 origin={name[len(prefix):]:sha(data)for name,data in members.items()if name.startswith(prefix)and name[len(prefix):].startswith(tuple(x+"/"for x in ORIGINAL_DIRECTORIES if x!="upstream"))}
 if origin!=meta["source_files"]:raise ValueError("complete original source ledger differs")
 expected={name:read(crate,name)for name in FIXED}
 for name,digest in meta["license_files"].items():
  if prefix+name not in members or sha(members[prefix+name])!=digest or read(crate,name)!=members[prefix+name]:raise ValueError("original license bytes differ: "+name)
  expected[name]=read(crate,name)
 vcs=None
 if(crate/"UPSTREAM_VCS_TESTS.json").is_file():
  expected["UPSTREAM_VCS_TESTS.json"]=read(crate,"UPSTREAM_VCS_TESTS.json");v=json.loads(expected["UPSTREAM_VCS_TESTS.json"])
  if v["commit"]!="40e98238fff903f3e1ec95bbdb487185dd60504a"or v["archive_sha256"]!="315c91884ac058b154e1dfa2daf885b2abc2d48fdab02f1eccd9a9cb79c71c81":raise ValueError("fixed upstream VCS test origin changed")
  archived=read(crate,v["archive"])
  if sha(archived)!=v["archive_sha256"]:raise ValueError("VCS source archive hash differs")
  vcs=tar_members(archived);vprefix="regex-"+v["commit"]+"/"
  for name,digest in v["copied_missing_test_assets"].items():
   source=vprefix+(name if name.startswith("testdata/")else"regex-automata/"+name)
   if source not in vcs or sha(vcs[source])!=digest:raise ValueError("original VCS test asset hash differs: "+name)
   if not name.endswith(".rs")and read(crate,name)!=vcs[source]:raise ValueError("immutable VCS test data changed: "+name)
 for name,entry in meta.get("additional_licenses",{}).items():
  if vcs is None:raise ValueError("additional license has no proven VCS archive")
  source=vprefix+entry["member"]
  if source not in vcs or sha(vcs[source])!=entry["sha256"]or read(crate,name)!=vcs[source]:raise ValueError("additional original license differs: "+name)
  expected[name]=read(crate,name)
 for directory in DIRECTORIES:
  if not(crate/directory).exists():continue
  for p in sorted((crate/directory).rglob("*")):
   if"__pycache__"in p.parts or p.suffix==".pyc":continue
   if p.is_symlink():raise ValueError("corresponding source contains a symlink")
   if p.is_file():
    name=p.relative_to(crate).as_posix();expected[name]=read(crate,name)
 maintained={name:sha(data)for name,data in expected.items()if name.startswith(tuple(x+"/"for x in DIRECTORIES if x!="upstream"))}
 if maintained!=meta["maintained_files"]:raise ValueError("maintained source ledger differs; review edits and refresh it explicitly")
 return expected
def reject_generated_data(names):
 for name in names:
  safe(name)
  if PurePosixPath(name).parts and PurePosixPath(name).parts[0]=="data":raise ValueError("distribution includes generated tokenizer data: "+name)
def verify_package_list(root,listing):
 expected=verify_source(root);names={line.strip()for line in listing.splitlines()if line.strip()}
 reject_generated_data(names)
 for name in expected:
  if name not in names:raise ValueError("package list omits required source: "+name)
 return len(names)
def dependency(value):
 result={"version":value}if isinstance(value,str)else dict(value)
 result.setdefault("default-features",True);result.setdefault("optional",False)
 result["features"]=sorted(set(result.get("features",[])))
 return result
def validate_manifest(expected,actual,version):
 before=tomllib.loads(expected.decode());after=tomllib.loads(actual.decode())
 for key in("name","edition","license","license-file","rust-version"):
  if before["package"].get(key)!=after["package"].get(key):raise ValueError("packaged dependency metadata changed: "+key)
 if after["package"]["version"]not in(before["package"]["version"],version):raise ValueError("packaged dependency version changed")
 for key,default in(("build","build.rs"),("readme","README.md")):
  if before["package"].get(key,default)!=after["package"].get(key,default):raise ValueError("packaged dependency build boundary changed")
 for key,default in(("name",None),("path","src/lib.rs"),("crate-type",["lib"]),("proc-macro",False)):
  if before.get("lib",{}).get(key,default)!=after.get("lib",{}).get(key,default):raise ValueError("packaged dependency library boundary changed")
 if before.get("features",{})!=after.get("features",{}):raise ValueError("packaged dependency features changed")
 for table in("dependencies","dev-dependencies","build-dependencies"):
  left={k:dependency(v)for k,v in before.get(table,{}).items()};right={k:dependency(v)for k,v in after.get(table,{}).items()}
  if left.keys()!=right.keys():raise ValueError("packaged dependency set changed")
  for name,old in left.items():
   new=right[name]
   if"path"in old and"path"not in new:
    # Cargo registry normalization removes only the local path. Package,
    # version, feature and registry/git semantics remain exact.
    old=dict(old);old.pop("path")
   if old!=new:raise ValueError("packaged dependency version/features/source changed: "+name)
 for kind in ("test","bench","example","bin"):
  if before["package"].get({"test":"autotests","bench":"autobenches","example":"autoexamples","bin":"autobins"}[kind]) is False:
   order=lambda entries:sorted(entries,key=lambda entry:(entry.get("name",""),entry.get("path","")))
   if order(before.get(kind,[]))!=order(after.get(kind,[])):raise ValueError("packaged declared target source changed: "+kind)
 if before.get("target",{})!=after.get("target",{}):raise ValueError("packaged target-specific dependency/feature boundary changed")
def artifact_members(path):
 result={}
 if path.suffix==".whl":
  with zipfile.ZipFile(path)as archive:
   for m in archive.infolist():
    safe(m.filename)
    if m.is_dir()or PACKAGE+"-"not in m.filename:continue
    if m.file_size>64*1024*1024 or m.filename in result:raise ValueError("oversized/duplicate corresponding wheel member")
    result[m.filename]=archive.read(m)
 else:result=tar_members(path.read_bytes())
 return result
def verify_artifact(root,artifact):
 expected=verify_source(root);_,version=context(root);members=artifact_members(artifact)
 prefixes=[name[:-len("UPSTREAM.json")]for name in members if name.endswith("/UPSTREAM.json")and PACKAGE in name]
 if not prefixes:raise ValueError("artifact omits complete maintained dependency corresponding source")
 for prefix in prefixes:
  reject_generated_data(name[len(prefix):]for name in members if name.startswith(prefix))
  for name,data in expected.items():
   if prefix+name not in members:raise ValueError("artifact omits corresponding source/license: "+name)
   actual=members[prefix+name]
   if name=="Cargo.toml":validate_manifest(data,actual,version)
   elif data!=actual:raise ValueError("artifact corresponding source differs: "+name)
 return len(prefixes)
def main():
 parser=argparse.ArgumentParser();parser.add_argument("--source-root",type=Path,required=True);parser.add_argument("--artifact",type=Path);parser.add_argument("--directory",type=Path);parser.add_argument("--package-list",type=Path);args=parser.parse_args()
 verify_source(args.source_root)
 if args.package_list:verify_package_list(args.source_root,args.package_list.read_text())
 artifacts=[args.artifact]if args.artifact else sorted(p for p in args.directory.iterdir()if p.suffix==".whl"or p.name.endswith((".tar.gz",".crate")))if args.directory else []
 if(args.artifact or args.directory)and not artifacts:raise ValueError("no real artifacts selected; build them before artifact verification")
 for artifact in artifacts:verify_artifact(args.source_root,artifact)
 print(json.dumps({"package":PACKAGE,"source_verified":True,"real_artifacts_verified":len(artifacts)}))
if __name__=="__main__":main()
