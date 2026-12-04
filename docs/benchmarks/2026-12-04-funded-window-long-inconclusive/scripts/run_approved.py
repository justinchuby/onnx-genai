"""Exactly three approved cohorts, no retries or interim sign inspection."""
import hashlib,json,subprocess
from pathlib import Path
CONFIG=Path('/tmp/nxrt-funded-window-long-timing-config-APPROVED-20261204-r1.json');READY=Path('/tmp/nxrt-funded-window-long-timing-config-READY-20261204-r1.json');RUNNER=Path('/tmp/nxrt-funded-window-long-timing-20261204-r1.py');AGG=Path('/tmp/nxrt-funded-window-long-aggregate-20261204-r1.py');OUT=Path('/tmp/nxrt-funded-window-long-execution-20261204-r1.json')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(CONFIG)=='227219927f5fc0e8f619e2365f9c9c3081b64088f65f8b80ff08dc9ce58b75a2'
c=json.loads(CONFIG.read_text());r=json.loads(READY.read_text());assert c['draft_approved_for_execution'] is True and r['draft_approved_for_execution'] is False;c0=c.copy();c0['draft_approved_for_execution']=False;assert c0==r
for ref in c['additional_prerequisite_pins']:
 assert sha(ref['path'])==ref['sha256'],ref['path']
assert not OUT.exists();manifest=Path('/tmp/nxrt-funded-window-long-timing-manifest-20261204-r1.json');analysis=Path('/tmp/nxrt-funded-window-long-timing-analysis-20261204-r1.json');assert not manifest.exists() and not analysis.exists()
receipt={'status':'starting','scope':'exact approved three-cohort execution; no interim sign inspection','config':{'path':str(CONFIG),'sha256':sha(CONFIG)},'steps':[]}
def save():OUT.write_text(json.dumps(receipt,indent=2)+'\n')
save()
try:
 for cohort in [1,2,3]:
  output=Path(f'/tmp/nxrt-funded-window-long-timing-cohort{cohort}-20261204-r1');assert not output.exists()
  command=['python3','/tmp/nxrt-serial-runner.py','python3',str(RUNNER),'--config',str(CONFIG),'--cohort',str(cohort),'--output',str(output)]
  step={'cohort':cohort,'command':command,'status':'starting'};receipt['steps'].append(step);save()
  child=subprocess.Popen(command);step.update(pid=child.pid,status='running');save();print(json.dumps({'cohort':cohort,'serial_pid':child.pid,'status':'started'}),flush=True)
  code=child.wait();step['exit_code']=code
  assert code==0,'guard or structural failure: preserve and stop without retry'
  result=json.loads((output/'receipt.json').read_text());assert result['status']=='passed' and result['cleanup_exit_code']==0 and result['source_unchanged'] and len(result['steps'])==10 and all(s['terminal'] and s['exit_code']==0 for s in result['steps'])
  step.update(status='passed',receipt={'path':str(output/'receipt.json'),'sha256':sha(output/'receipt.json')});save();print(json.dumps({'cohort':cohort,'status':'terminal_passed_cleanup0'}),flush=True)
 command=['python3',str(AGG),'--config',str(CONFIG)]
 for cohort in [1,2,3]:command+=['--cohort',f'/tmp/nxrt-funded-window-long-timing-cohort{cohort}-20261204-r1/receipt.json']
 command+=['--output',str(manifest),'--analysis-output',str(analysis)]
 receipt['aggregation_command']=command;save();subprocess.run(command,check=True)
 receipt.update(status='passed_all_three_and_aggregated',manifest={'path':str(manifest),'sha256':sha(manifest)},analysis={'path':str(analysis),'sha256':sha(analysis)});save();print(json.dumps({'status':'all_three_terminal_and_aggregated','manifest':str(manifest),'analysis':str(analysis)}),flush=True)
except BaseException as error:receipt.update(status='failed_stopped_no_retry',error=repr(error));save();raise
