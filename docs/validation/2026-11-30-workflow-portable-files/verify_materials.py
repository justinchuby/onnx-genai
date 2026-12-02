#!/usr/bin/env python3
"""Verify archived bytes and optionally the exact execution-source projection; no tests run."""
from pathlib import Path
import argparse,hashlib,json,tarfile,sys
from collections import Counter
sys.dont_write_bytecode = True
folder=Path(__file__).resolve().parent;parser=argparse.ArgumentParser();parser.add_argument('--check-source',action='store_true');args=parser.parse_args();index=json.loads((folder/'archive-index.json').read_text());sha=lambda data:hashlib.sha256(data).hexdigest();members={}
for part in index['parts']:
 path=folder/part['path'];data=path.read_bytes();assert len(data)==part['bytes'] and sha(data)==part['sha256']
 with tarfile.open(path,'r:gz') as archive:
  actual=archive.getmembers();expected=part['members'];assert [m.name for m in actual]==[m['name'] for m in expected]
  for member,entry in zip(actual,expected):
   assert member.isfile() and '/' not in member.name and member.name not in members
   data=archive.extractfile(member).read();assert len(data)==entry['bytes'] and sha(data)==entry['sha256'];members[member.name]=data
receipt=json.loads(members[index['execution_receipt']]);assert sha(members[index['execution_receipt']])==index['execution_receipt_sha256'] and receipt['status']=='passed'
snapshot_name=Path(index['execution_snapshot']).name;snapshot=members[snapshot_name];assert sha(snapshot)==index['execution_snapshot_sha256'];record=json.loads(snapshot)
for step in receipt['steps']:
 name=Path(step['log']).name;assert step['returncode']==0 and sha(members[name])==step['log_sha256']
# Use the exact snapshot-bound fail-closed parser preserved by the runner.
parser_name='nxrt-lora-nested-sequential-outcomes.py'
parser_path=next(p for p in record['helpers'] if Path(p).name==parser_name)
assert sha(members[parser_name])==record['helpers'][parser_path]
namespace={'__name__':'preserved_outcome_parser'}
exec(compile(members[parser_name],parser_name,'exec'),namespace)
steps={step['name']:step for step in receipt['steps']}
for name,result in receipt['suite_results'].items():
 log=members[Path(steps[name+'-execution']['log']).name].decode()
 passed,ignored,failed=namespace['outcomes'](log)
 assert Counter(passed+ignored+failed)==Counter(receipt['positive_discovery'][name])
 assert not failed and len(passed)==result['passed'] and Counter(ignored)==Counter(result['ignored'])
 assert set(result['mandatory'])<=set(passed)
if args.check_source:
 root=folder.parents[2];sys.path.insert(0,str(root/'.github/scripts'));from maintained_lint import source_inventory
 actual=source_inventory(root);prefix=folder.relative_to(root).as_posix()+'/'
 actual={p:facts for p,facts in actual.items() if not p.startswith(prefix)}
 expected=record['source_inventory'];assert actual==expected,{'missing':sorted(set(expected)-set(actual)),'extra':sorted(set(actual)-set(expected)),'changed':[p for p in set(actual)&set(expected) if actual[p]!=expected[p]]}
print(json.dumps({'status':'verified','parts':len(index['parts']),'members':len(members),'steps':len(receipt['steps']),'execution_source_checked':args.check_source,'runtime_suites':receipt.get('suite_results')},indent=2))
