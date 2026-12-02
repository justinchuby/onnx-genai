from pathlib import Path
from collections import Counter
import json,hashlib,tarfile,sys,argparse,subprocess
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parent;root=folder.parents[2];ap=argparse.ArgumentParser();ap.add_argument('--check-source',action='store_true');args=ap.parse_args();digest=lambda b:hashlib.sha256(b).hexdigest();index=json.loads((folder/'archive-index.json').read_text());members={}
def read_parts(base,parts):
 result={}
 for p in parts:
  data=(base/p['path']).read_bytes();assert len(data)==p['bytes']and digest(data)==p['sha256']
  with tarfile.open(base/p['path'],'r:gz')as t:
   actual=t.getmembers();assert [x.name for x in actual]==[x['name']for x in p['members']]
   for item,expected in zip(actual,p['members']):
    assert item.isfile()and '/'not in item.name and item.name not in result;data=t.extractfile(item).read();assert len(data)==expected['bytes']and digest(data)==expected['sha256'];result[item.name]=data
 return result
members=read_parts(folder,index['parts']);r=json.loads(members[index['receipt']]);assert digest(members[index['receipt']])==index['receipt_sha256']and r['status']=='passed'and r['returncode']==0;s=json.loads(members[index['snapshot']]);assert digest(members[index['snapshot']])==index['snapshot_sha256']
for path,h in s['helpers'].items():assert digest(members[f'nxrt-workflow-squeeze-tokenizer-helper-{h}{Path(path).suffix}'])==h
for step in r['steps']:assert step['returncode']==0 and digest(members[Path(step['log']).name])==step['log_sha256']and step['actual_cwd']
parser_path=next(p for p in s['helpers']if Path(p).name=='nxrt-lora-nested-sequential-outcomes.py');parserbytes=members[f'nxrt-workflow-squeeze-tokenizer-helper-{s["helpers"][parser_path]}.py'];ns={'__name__':'preserved_parser'};exec(compile(parserbytes,'preserved_parser','exec'),ns);steps={p['name']:p for p in r['steps']};totals={'passed':0,'ignored':0}
for name,result in r['suite_results'].items():
 step=steps[name+'-execution'];passed,ignored,failed=ns['outcomes'](members[Path(step['log']).name].decode());assert Counter(passed+ignored+failed)==Counter(r['positive_discovery'][name]);assert Counter(passed)==Counter(result['passed'])and Counter(ignored)==Counter(result['ignored'])and not failed;assert step['actual_cwd']==str(Path(next(p for p in s['helpers']if p.endswith('maintained_lint.py'))).parents[2]/'crates'/('onnx-genai-ort'if name.startswith('tokenizer-')else'onnx-genai-server'if name=='sse-wire'else'onnx-genai-engine'));totals['passed']+=len(passed);totals['ignored']+=len(ignored)
for name,artifacts in r['actual_cargo_artifact_profiles'].items():assert artifacts and all(a['profile']['debuginfo']==0 for a in artifacts)
old=root/index['historical']['index'];assert digest(old.read_bytes())==index['historical']['sha256'];prior=read_parts(old.parent,json.loads(old.read_text())['parts']);projection=json.loads(members['nxrt-workflow-squeeze-tokenizer-input-projection.json']);assert digest(prior['nxrt-squeeze-symbolic-final-r6-receipt.json'])==projection['prior_r6_receipt_sha256'];assert digest(prior['nxrt-squeeze-symbolic-final-r6-source.json'])==projection['prior_r6_snapshot_sha256'];assert all(v['all_equal_r6']for v in projection['unaffected_local_closures'].values())
subprocess.run([sys.executable,str(old.parent/'verify_materials.py')],check=True,stdout=subprocess.DEVNULL)
if args.check_source:
 sys.path.insert(0,str(root/'.github/scripts'));from maintained_lint import source_inventory
 current=source_inventory(root);prefix=folder.relative_to(root).as_posix()+'/';assert {p:v for p,v in current.items()if not p.startswith(prefix)}==s['source_inventory']
print(json.dumps({'status':'verified','fresh_steps':len(r['steps']),'fresh_cohorts':len(r['suite_results']),'fresh_runtime':totals,'fresh_primary_strict':4,'projected_prior_cohorts':projection['reused_r6_cohorts'],'typed_source_inputs':len(s['source_inventory']),'source_checked':args.check_source,'new_parts':len(index['parts']),'new_members':len(members),'prior_new_members':len(prior),'prior_older_members':221},indent=2))
