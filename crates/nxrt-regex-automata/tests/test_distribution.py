"""Synthetic distribution integrity checks; never real crate/wheel/runtime acceptance."""
import importlib.util,json,re,shutil,tempfile,tomllib,unittest,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('source_'+ROOT.name.replace('-','_'),ROOT/'verify_distribution.py')
VERIFY=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(VERIFY)
def normalized(data):
 version=VERIFY.context(ROOT)[1];section='';result=[]
 for line in data.decode().splitlines():
  if line.startswith('['):section=line
  if section=='[package]'and line.strip()=='version.workspace = true':line='version = '+json.dumps(version)
  if re.match(r'\[(?:dev-|build-)?dependencies\.',section)and line.startswith('path = '):continue
  result.append(line)
 return ('\n'.join(result)+'\n').encode()
class DistributionTests(unittest.TestCase):
 def test_complete_source_and_original_licenses(self):
  source=VERIFY.verify_source(ROOT);meta=json.loads(source['UPSTREAM.json']);self.assertTrue(meta['license_files']);self.assertTrue(any(name.startswith('src/')for name in source))
 def test_registry_and_workspace_manifest_normalization(self):
  data=(ROOT/'Cargo.toml').read_bytes();VERIFY.validate_manifest(data,normalized(data),VERIFY.context(ROOT)[1]);VERIFY.validate_manifest(data,data,VERIFY.context(ROOT)[1])
 def test_dependency_version_and_feature_tampering_are_rejected(self):
  data=(ROOT/'Cargo.toml').read_bytes();text=data.decode();changed,count=re.subn(r'(\[(?:dev-|build-)?dependencies\.[^\]]+\][\s\S]*?\nversion\s*=\s*)"[^"]+"',r'\1"=999.0.0"',text,count=1);self.assertEqual(count,1)
  with self.assertRaisesRegex(ValueError,'dependency'):VERIFY.validate_manifest(data,changed.encode(),VERIFY.context(ROOT)[1])
  changed=text.replace('[features]','[features]\ninjected_feature = []',1)if'[features]'in text else text+'\n[features]\ninjected_feature = []\n'
  with self.assertRaisesRegex(ValueError,'features'):VERIFY.validate_manifest(data,changed.encode(),VERIFY.context(ROOT)[1])
 def test_altered_local_dependency_source_is_not_registry_normalization(self):
  data=(ROOT/'Cargo.toml').read_bytes();text=data.decode();manifest=tomllib.loads(text)
  local=[(table,name)for table in ('dependencies','dev-dependencies','build-dependencies')for name,value in manifest.get(table,{}).items()if isinstance(value,dict)and'path'in value]
  if not local:self.skipTest('this package declares only registry dependencies, so no local path normalization applies')
  table,name=local[0];section='';changed=[];mutated=False
  for line in text.splitlines():
   if line.startswith('['):section=line
   if section=='['+table+'.'+name+']'and line.startswith('path = '):line='path = "../unrelated-source"';mutated=True
   changed.append(line)
  self.assertTrue(mutated)
  with self.assertRaisesRegex(ValueError,'source'):VERIFY.validate_manifest(data,('\n'.join(changed)+'\n').encode(),VERIFY.context(ROOT)[1])
 def test_declared_test_or_library_target_cannot_change_source_path(self):
  data=(ROOT/'Cargo.toml').read_bytes();text=data.decode();header='[[test]]'if'[[test]]'in text else'[lib]';section='';changed=[];mutated=False
  for line in text.splitlines():
   if line.startswith('['):section=line
   if not mutated and section==header and line.startswith('path = '):line='path = "src/unrelated-target.rs"';mutated=True
   changed.append(line)
  self.assertTrue(mutated)
  with self.assertRaisesRegex(ValueError,'boundary|source'):VERIFY.validate_manifest(data,('\n'.join(changed)+'\n').encode(),VERIFY.context(ROOT)[1])
 def test_simulated_wheel_requires_every_corresponding_source_and_license(self):
  source=VERIFY.verify_source(ROOT);prefix=VERIFY.PACKAGE+'-'+VERIFY.context(ROOT)[1]+'/'
  with tempfile.TemporaryDirectory()as directory:
   artifact=Path(directory)/'simulated.whl'
   def write(omitted=None):
    with zipfile.ZipFile(artifact,'w')as target:
     for name,data in source.items():
      if name!=omitted:target.writestr(prefix+name,normalized(data)if name=='Cargo.toml'else data)
   write();self.assertEqual(VERIFY.verify_artifact(ROOT,artifact),1)
   missing=next(iter(json.loads(source['UPSTREAM.json'])['license_files']));write(missing)
   with self.assertRaisesRegex(ValueError,'omits'):VERIFY.verify_artifact(ROOT,artifact)
 def test_corrupt_original_archive_is_rejected_before_source_use(self):
  with tempfile.TemporaryDirectory()as directory:
   clone=Path(directory)/'crate';shutil.copytree(ROOT,clone,ignore=shutil.ignore_patterns('__pycache__'));manifest=clone/'Cargo.toml';manifest.write_bytes(normalized(manifest.read_bytes()));meta=json.loads((clone/'UPSTREAM.json').read_text());archive=clone/meta['archive'];data=bytearray(archive.read_bytes());data[-1]^=1;archive.write_bytes(data)
   with self.assertRaisesRegex(ValueError,'archive hash'):VERIFY.verify_source(clone)
 def test_pinned_upstream_format_configuration_tampering_is_rejected(self):
  source=VERIFY.verify_source(ROOT);self.assertIn('rustfmt.toml',source)
  with tempfile.TemporaryDirectory()as directory:
   clone=Path(directory)/'crate';shutil.copytree(ROOT,clone,ignore=shutil.ignore_patterns('__pycache__'));manifest=clone/'Cargo.toml';manifest.write_bytes(normalized(manifest.read_bytes()));(clone/'rustfmt.toml').write_text('max_width = 100\n')
   with self.assertRaisesRegex(ValueError,'formatting configuration'):VERIFY.verify_source(clone)
if __name__=='__main__':unittest.main()
