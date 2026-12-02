#!/usr/bin/env python3
"""Verify preserved bytes, exact test outcomes and optional executed-source equivalence."""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,sys,tarfile
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parent;root=folder.parents[2];parser=argparse.ArgumentParser();parser.add_argument('--check-source',action='store_true');args=parser.parse_args();index=json.loads((folder/'archive-index.json').read_text());digest=lambda data:hashlib.sha256(data).hexdigest();members={}
def read_parts(base,parts):
 result={}
 for part in parts:
  path=base/part['path'];data=path.read_bytes();assert len(data)==part['bytes']and digest(data)==part['sha256']
  with tarfile.open(path,'r:gz')as archive:
   actual=archive.getmembers();assert [p.name for p in actual]==[p['name']for p in part['members']]
   for item,expected in zip(actual,part['members']):
    assert item.isfile()and '/'not in item.name and item.name not in result
    data=archive.extractfile(item).read();assert len(data)==expected['bytes']and digest(data)==expected['sha256'];result[item.name]=data
 return result
members=read_parts(folder,index['parts']);receipt=json.loads(members[index['receipt']]);assert digest(members[index['receipt']])==index['receipt_sha256']and receipt['status']=='passed'and receipt['returncode']==0
snapshot=members[index['snapshot']];assert digest(snapshot)==index['snapshot_sha256'];record=json.loads(snapshot)
for original,h in record['helpers'].items():
 name=f'nxrt-squeeze-symbolic-preserved-helper-{h}{Path(original).suffix}';assert name in members and digest(members[name])==h,(original,h)
for step in receipt['steps']:
 assert step['returncode']==0 and digest(members[Path(step['log']).name])==step['log_sha256']
parser_name='nxrt-lora-nested-sequential-outcomes.py';parser_path=next(p for p in record['helpers']if Path(p).name==parser_name);assert digest(members[parser_name])==record['helpers'][parser_path];namespace={'__name__':'preserved_parser'};exec(compile(members[parser_name],parser_name,'exec'),namespace);steps={step['name']:step for step in receipt['steps']};totals={'passed':0,'ignored':0}
for name,result in receipt['suite_results'].items():
 passed,ignored,failed=namespace['outcomes'](members[Path(steps[name+'-execution']['log']).name].decode());assert Counter(passed+ignored+failed)==Counter(receipt['positive_discovery'][name]);assert Counter(passed)==Counter(result['passed'])and Counter(ignored)==Counter(result['ignored'])and not failed;assert set(result['mandatory'])<=set(passed);totals['passed']+=len(passed);totals['ignored']+=len(ignored)
# Verify the unchanged older materials as historical bytes, never as current source.
old=index['historical_materials'];old_index_path=root/old['index'];assert digest(old_index_path.read_bytes())==old['index_sha256'];old_index=json.loads(old_index_path.read_text());old_members=read_parts(old_index_path.parent,old_index['parts']);assert len(old_members)==221
# Bind every recorded reused-gate text/log/proof to already preserved bytes.
projection_name=next(n for n in members if n.endswith('maintained-input-projection-final.json'))
projection=json.loads(members[projection_name])
for package,gate in projection['gates'].items():
 prefix=f'nxrt-workflow-portable-files-reused-gate-{package}-'
 assert digest(old_members[prefix+'receipt.json'])==gate['receipt_sha256']
 assert digest(old_members[prefix+'snapshot.json'])==gate['snapshot_sha256']
 for log in gate['all_step_logs_current_sha_match']:assert digest(old_members[prefix+Path(log['path']).name])==log['sha256']
 if 'preservation_index_sha256'in gate:assert digest(old_members[prefix+'comparison-output-preservation.json'])==gate['preservation_index_sha256']
if args.check_source:
 sys.path.insert(0,str(root/'.github/scripts'));from maintained_lint import source_inventory
 current=source_inventory(root);prefix=folder.relative_to(root).as_posix()+'/';current={p:v for p,v in current.items()if not p.startswith(prefix)};expected=record['source_inventory'];assert current==expected,{'missing':sorted(set(expected)-set(current)),'extra':sorted(set(current)-set(expected)),'changed':[p for p in set(current)&set(expected)if current[p]!=expected[p]]}
print(json.dumps({'status':'verified','new_parts':len(index['parts']),'new_members':len(members),'unchanged_old_members':len(old_members),'current_successful_steps':len(receipt['steps']),'current_cohorts':len(receipt['suite_results']),'current_runtime_outcomes':totals,'executed_typed_source_inputs':len(record['source_inventory']),'execution_source_checked':args.check_source},indent=2))
