"""Verify exact maintained template source/license in crate, sdist and wheel."""
from __future__ import annotations
import argparse
import hashlib
import fnmatch
import io
import json
import stat
from pathlib import Path,PurePosixPath
import tarfile
import tomllib
import zipfile
PACKAGE = "onnx-genai-minijinja-contrib"
ORIGINAL = "minijinja-contrib"
ARCHIVE_SHA = "64b62a39daf92d02b89f7888ab57f08d15d22dab862e5c95353253f91e9344f0"
def sha(data): return hashlib.sha256(data).hexdigest()
def safe(name):
    value=PurePosixPath(name)
    if value.is_absolute() or '..' in value.parts or '\\' in name: raise ValueError(f'unsafe source member {name!r}')
def read(root,name):
    safe(name); path=root/name
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()): raise ValueError(f'nonregular/outside template source {name}')
    return path.read_bytes()
def context(root):
    if (root/'crates'/PACKAGE).is_dir(): return root/'crates'/PACKAGE,tomllib.loads((root/'Cargo.toml').read_text())['workspace']['package']['version']
    data=tomllib.loads((root/'Cargo.toml').read_text());version=data['package']['version']
    if data['package']['name']!=PACKAGE: raise ValueError('source root selects a different maintained package')
    if isinstance(version,str): return root,version
    for parent in root.parents:
        if (parent/'Cargo.toml').is_file():
            workspace=tomllib.loads((parent/'Cargo.toml').read_text()).get('workspace')
            if workspace: return root,workspace['package']['version']
    raise ValueError('inherited version needs its matching workspace source root')
def tar_members(data):
    result={};total=0
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as archive:
        for member in archive:
            safe(member.name)
            if member.isdir(): continue
            if not member.isfile() or member.name in result: raise ValueError('duplicate/nonregular original source member')
            total+=member.size
            if member.size>64*1024*1024 or total>256*1024*1024: raise ValueError('source archive exceeds explicit verification bound')
            result[member.name]=archive.extractfile(member).read()
    return result
def verify_source(root):
    base,_=context(root);meta=json.loads(read(base,'UPSTREAM.json'))
    if (meta['crate'],meta['version'],meta['sha256'])!=(ORIGINAL,'3.1.0',ARCHIVE_SHA): raise ValueError('original template identity/hash differs')
    archive=read(base,meta['archive'])
    if sha(archive)!=ARCHIVE_SHA: raise ValueError('original template archive SHA differs')
    original=tar_members(archive);prefix=ORIGINAL+'-3.1.0/'
    if any(not name.startswith(prefix) for name in original): raise ValueError('original archive package directory differs')
    if {name[len(prefix):]:sha(data) for name,data in original.items()}!=meta['upstream_file_sha256']: raise ValueError('original member ledger differs')
    if meta['source_files']!={name:hash for name,hash in meta['upstream_file_sha256'].items() if name.endswith('.rs')}: raise ValueError('original Rust input ledger differs')
    changes=set();expected={}
    for name,hash in meta['upstream_file_sha256'].items():
        target=meta['upstream_file_locations'].get(name,name);data=read(base,target);expected[target]=data
        if sha(data)!=hash:
            if name in meta['upstream_file_locations']: raise ValueError('preserved original metadata changed')
            changes.add(name)
    if changes!=set(meta['modified_files']): raise ValueError('source patch footprint differs')
    if {name:sha(read(base,name)) for name in changes}!=meta['patched_file_sha256']: raise ValueError('maintained source differs from reviewed patch')
    if read(base,'LICENSE')!=original[prefix+'LICENSE']: raise ValueError('Apache license bytes changed')
    for name,hash in meta['maintained_file_sha256'].items():
        data=read(base,name)
        if sha(data)!=hash: raise ValueError(f'maintained packaging source changed: {name}')
        expected[name]=data
    expected['UPSTREAM.json']=read(base,'UPSTREAM.json');expected[meta['archive']]=archive
    actual={p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    if actual-set(expected)-{'Cargo.toml.orig','Cargo.lock','.cargo_vcs_info.json','.cargo-checksum.json'}: raise ValueError('uncatalogued maintained package file')
    validate_package_selection(expected['Cargo.toml'], expected)
    return expected
def validate_package_selection(manifest, expected):
    data=tomllib.loads(manifest.decode())
    patterns=data['package'].get('include', [])
    for name in expected:
        if not any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
            raise ValueError('Cargo package include omits required source: '+name)
    for target in data.get('test', []):
        name=target.get('path', 'tests/'+target['name']+'.rs')
        if name not in expected: raise ValueError('declared test target lacks preserved source: '+name)
def verify_package_list(root, listing):
    expected=verify_source(root)
    members=listing.splitlines()
    if len(members)!=len(set(members)): raise ValueError('duplicate Cargo package list member')
    for name in members: safe(name)
    missing=sorted(set(expected)-set(members))
    if missing: raise ValueError('Cargo package list omits required source: '+', '.join(missing))
def dependency(value):
    result={'version':value} if isinstance(value,str) else dict(value)
    result.setdefault('default-features',True);result.setdefault('optional',False);result['features']=sorted(result.get('features',[]));return result
def validate_manifest(expected,actual,version):
    before=tomllib.loads(expected.decode());after=tomllib.loads(actual.decode())
    for key in ('name','edition','license','rust-version','build','readme'):
        if before['package'].get(key)!=after['package'].get(key): raise ValueError('packaged template identity/build/license differs: '+key)
    if after['package']['version'] not in (before['package']['version'],version): raise ValueError('packaged template version differs')
    if before.get('features')!=after.get('features'): raise ValueError('packaged template features differ')
    for key,default in [('name',None),('path','src/lib.rs'),('crate-type',['lib']),('proc-macro',False),('test',True),('doctest',True),('doc',True),('bench',True)]:
        if before.get('lib',{}).get(key,default)!=after.get('lib',{}).get(key,default): raise ValueError('packaged template library boundary differs: '+key)
    for section in ('dependencies','dev-dependencies','build-dependencies'):
        left={k:dependency(v) for k,v in before.get(section,{}).items()};right={k:dependency(v) for k,v in after.get(section,{}).items()}
        if left.keys()!=right.keys(): raise ValueError('packaged dependency set differs')
        for alias,old in left.items():
            new=right[alias]
            if 'path' in old and 'path' not in new: old=dict(old);old.pop('path')
            if old!=new: raise ValueError('packaged versioned dependency edge differs: '+alias)
def selects_package(name):
    return any(part==PACKAGE or (part.startswith(PACKAGE+'-') and part[len(PACKAGE)+1:][:1].isdigit()) for part in PurePosixPath(name).parts)
def artifact_members(path):
    if path.suffix!='.whl': return tar_members(path.read_bytes())
    result={};seen=set()
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            safe(member.filename)
            mode=stat.S_IFMT(member.external_attr>>16)
            if mode not in (0,stat.S_IFREG,stat.S_IFDIR): raise ValueError('nonregular wheel source member')
            if member.filename in seen: raise ValueError('duplicate wheel member')
            seen.add(member.filename)
            if not member.is_dir() and selects_package(member.filename): result[member.filename]=archive.read(member)
    return result
def verify_artifact(root,artifact):
    expected=verify_source(root);_,version=context(root);members=artifact_members(artifact)
    prefixes=[name[:-len('UPSTREAM.json')] for name in members if name.endswith('/UPSTREAM.json') and selects_package(name)]
    if not prefixes: raise ValueError('distribution omits maintained template source/notices; include its actual dependency OUT_DIR')
    for prefix in prefixes:
        for name,data in expected.items():
            packed=members.get(prefix+name)
            if packed is None: raise ValueError('distribution omits template source: '+name)
            if name=='Cargo.toml': validate_manifest(data,packed,version)
            elif packed!=data: raise ValueError('distribution changed template source: '+name)
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-root',type=Path,default=Path(__file__).resolve().parent);parser.add_argument('--directory',type=Path);parser.add_argument('--check-source',action='store_true');parser.add_argument('--package-list',type=Path);parser.add_argument('artifacts',nargs='*',type=Path);args=parser.parse_args()
    verify_source(args.source_root);artifacts=list(args.artifacts)
    if args.package_list: verify_package_list(args.source_root,args.package_list.read_text())
    if args.directory:
        discovered=sorted(args.directory.glob('*.whl'))+sorted(args.directory.glob('*.tar.gz'))
        if not discovered: parser.error('artifact directory has no actual wheels/sdists')
        artifacts+=discovered
    for artifact in artifacts: verify_artifact(args.source_root,artifact)
    print(json.dumps({'package':PACKAGE,'source_verified':True,'real_artifacts_verified':len(artifacts),'runtime_test':False}))
if __name__=='__main__': main()
