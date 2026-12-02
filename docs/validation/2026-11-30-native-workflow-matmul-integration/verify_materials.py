from pathlib import Path
from collections import Counter
import json,hashlib,tarfile,sys,argparse,subprocess
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parent;root=folder.parents[2];ap=argparse.ArgumentParser();ap.add_argument('--check-source',action='store_true');ap.add_argument('--check-executables',action='store_true');args=ap.parse_args();digest=lambda b:hashlib.sha256(b).hexdigest();index=json.loads((folder/'archive-index.json').read_text());members={}
def read_parts(base,parts):
 result={}
 for p in parts:
  data=(base/p['path']).read_bytes();assert len(data)==p['bytes']and digest(data)==p['sha256']
  with tarfile.open(base/p['path'],'r:gz')as t:
   actual=t.getmembers();assert [x.name for x in actual]==[x['name']for x in p['members']]
   for item,expected in zip(actual,p['members']):
    assert item.isfile()and '/'not in item.name and item.name not in result;data=t.extractfile(item).read();assert len(data)==expected['bytes']and digest(data)==expected['sha256'];result[item.name]=data
 return result
members=read_parts(folder,index['parts']);r=json.loads(members[index['receipt']]);assert digest(members[index['receipt']])==index['receipt_sha256']and r['status']=='verified-joint-source-validation'and r['returncode']==0 and r['not_a_single_execution_receipt'];s=json.loads(members[index['snapshot']]);assert digest(members[index['snapshot']])==index['snapshot_sha256']
for path,h in s['helpers'].items():assert digest(members[f'nxrt-workflow-squeeze-matmul-helper-{h}{Path(path).suffix}'])==h
for step in r['steps']:assert step['returncode']==0 and digest(members[Path(step['log']).name])==step['log_sha256']and step['actual_cwd']
parser_path=next(p for p in s['helpers']if Path(p).name=='nxrt-lora-nested-sequential-outcomes.py');parserbytes=members[f'nxrt-workflow-squeeze-matmul-helper-{s["helpers"][parser_path]}.py'];ns={'__name__':'preserved_parser'};exec(compile(parserbytes,'preserved_parser','exec'),ns);steps={p['name']:p for p in r['steps']};totals={'passed':0,'ignored':0}
for name,result in r['suite_results'].items():
 step=steps[r['suite_origins'][name]+'-'+name+'-execution'];passed,ignored,failed=ns['outcomes'](members[Path(step['log']).name].decode());assert Counter(passed+ignored+failed)==Counter(r['positive_discovery'][name]);assert Counter(passed)==Counter(result['passed'])and Counter(ignored)==Counter(result['ignored'])and not failed;assert step['actual_cwd']==str(Path(next(p for p in s['helpers']if p.endswith('maintained_lint.py'))).parents[2]/'crates'/('onnx-runtime-ep-cpu'if name.startswith('cpu-')else'onnx-runtime-session'if name.startswith('session-')or name=='native-squeeze'else'onnx-genai-ort'if name.startswith('tokenizer-')else'onnx-genai-server'if name=='sse-wire'else'onnx-genai-engine'));totals['passed']+=len(passed);totals['ignored']+=len(ignored)
for origin,execution in r['executions'].items():
 raw=members[Path(execution['path']).name];assert digest(raw)==execution['sha256'];actual=json.loads(raw);assert actual['status']==execution['actual_overall_status'];snapshot_bytes=members[Path(execution['snapshot']).name];assert digest(snapshot_bytes)==execution['snapshot_sha256'];bound=json.loads(snapshot_bytes);assert bound['source_inventory']==s['source_inventory']
 for original,h in bound['helpers'].items():
  candidate=f'nxrt-workflow-squeeze-matmul-helper-{h}{Path(original).suffix}';raw=members[candidate]if candidate in members else members[Path(original).name];assert digest(raw)==h
assert r['executions']['r8b']['actual_overall_status']=='failed'and r['executions']['r8c']['actual_overall_status']=='passed'
for name,artifacts in r['actual_cargo_artifact_profiles'].items():assert artifacts and all(a['profile']['debuginfo']==0 for a in artifacts)
cpu_ignored=r['allowed_ignored_discovery']['cpu-library'];ignored_step=steps['r8b-cpu-library-ignored-discovery'];listed=[line[:-6]for line in members[Path(ignored_step['log']).name].decode().splitlines()if line.endswith(': test')];assert Counter(listed)==Counter(cpu_ignored['names'])==Counter(r['suite_results']['cpu-library']['ignored'])and len(listed)==26
old=root/index['historical']['index'];assert digest(old.read_bytes())==index['historical']['sha256'];prior=read_parts(old.parent,json.loads(old.read_text())['parts']);projection=json.loads(members['nxrt-workflow-squeeze-matmul-input-projection.json']);assert digest(prior['nxrt-workflow-squeeze-tokenizer-r7-source.json'])==projection['prior_r7_snapshot_sha256'];assert all(v['all_equal_r6']for v in projection['unaffected_local_closures'].values())and projection['cargo_manifests_lock_all_unchanged_r6']and all(v['exact_equal']for v in projection['four_maintained_fork_source_unchanged_r6'].values())
correction=(old.parent/'executable-preservation-correction.json').read_bytes();assert correction==members['nxrt-workflow-squeeze-matmul-prior-executable-retention-correction.json'];assert len(json.loads(correction)['deviation']['known_missing_original_executable_bytes'])==4
subprocess.run([sys.executable,str(old.parent/'verify_materials.py')],check=True,stdout=subprocess.DEVNULL)
clarification=json.loads((folder/'execution-origin-clarification.json').read_text());assert clarification['actual_cohort_execution_origin']==r['suite_origins']and clarification['actual_overall_status']=={'r8b':'failed','r8c':'passed'};assert digest(members['nxrt-workflow-squeeze-matmul-final12-executable-manifest.json'])==clarification['original_preservation_manifest_sha256']
external_members=0
if args.check_executables:
 for manifest_name in ['nxrt-workflow-squeeze-matmul-prior14-executable-manifest.json','nxrt-workflow-squeeze-matmul-original-red-executable-manifest.json','nxrt-workflow-squeeze-matmul-final12-executable-manifest.json','nxrt-workflow-squeeze-matmul-interim11-executable-manifest.json']:
  manifest=json.loads(members[manifest_name]);archive_path=Path(manifest['archive']);h=hashlib.sha256()
  with archive_path.open('rb')as stream:
   while chunk:=stream.read(1024*1024):h.update(chunk)
  assert h.hexdigest()==manifest['archive_sha256']and archive_path.stat().st_size==manifest['archive_bytes']
  with tarfile.open(archive_path,'r:gz')as archive:
   actual=archive.getmembers();assert [i.name for i in actual]==manifest['verified_members']
   for item,row in zip(actual,manifest['files']):
    assert item.isfile()and item.size==row['facts']['bytes'];h=hashlib.sha256();stream=archive.extractfile(item)
    while chunk:=stream.read(1024*1024):h.update(chunk)
    assert h.hexdigest()==row['facts']['sha256'];external_members+=1
 assert external_members==38
if args.check_source:
 sys.path.insert(0,str(root/'.github/scripts'));from maintained_lint import source_inventory
 current=source_inventory(root);prefix=folder.relative_to(root).as_posix()+'/';assert {p:v for p,v in current.items()if not p.startswith(prefix)}==s['source_inventory']
print(json.dumps({'status':'verified','fresh_steps':len(r['steps']),'fresh_cohorts':len(r['suite_results']),'fresh_runtime':totals,'fresh_primary_strict':6,'projected_prior_cohorts':projection['reused_r6_cohorts'],'typed_source_inputs':len(s['source_inventory']),'source_checked':args.check_source,'external_executable_members_checked':external_members,'new_parts':len(index['parts']),'new_members':len(members),'prior_r7_members':len(prior),'prior_r6_members':208,'prior_older_members':221},indent=2))
