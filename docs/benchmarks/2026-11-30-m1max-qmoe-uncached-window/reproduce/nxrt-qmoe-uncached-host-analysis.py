from pathlib import Path
import json,sys
root=Path(sys.argv[1]);receipt=json.loads((root/'receipt.json').read_text());assert receipt['completed'] and receipt['comparison_valid']
def seconds(value):
 fields=value.split(':');return sum(float(v)*60**i for i,v in enumerate(reversed(fields)))
def parse(path):
 rows={}
 for line in path.read_text().splitlines()[1:]:
  parts=line.split('\t')
  assert len(parts)==4,(path,line)
  pid,ppid,cpu,name=parts;rows[int(pid)]={'ppid':int(ppid),'cpu':seconds(cpu),'name':name}
 return rows
report={'scope':'descriptive boundary-only CPU deltas; no post-hoc exclusions or changes to timing qualification','runner_pid':81057,'runs':[]}
for run in receipt['runs']:
 before=parse(root/(run['stem']+'-before.txt'));after=parse(root/(run['stem']+'-after.txt'));combined=before|after
 own={81057};changed=True
 while changed:
  found={pid for pid,row in combined.items() if row['ppid'] in own};changed=not found.issubset(own);own|=found
 deltas=[]
 for pid in before.keys() & after.keys():
  if pid in own:continue
  delta=after[pid]['cpu']-before[pid]['cpu'];assert delta>=0,(pid,delta)
  if delta>0:
   name=after[pid]['name'];known=any(x in name.lower() for x in ['cargo','rustc','clang','cmake','ninja','llama','probe-bin','onnx'])
   deltas.append({'pid':pid,'name':name,'cpu_seconds':round(delta,3),'known_build_model':known})
 report['runs'].append({'cohort':run['cohort'],'index':run['index'],'experts':run['experts'],'known_build_model_cpu_seconds':round(sum(v['cpu_seconds'] for v in deltas if v['known_build_model']),3),'other_observed_cpu_seconds':round(sum(v['cpu_seconds'] for v in deltas if not v['known_build_model']),3),'positive_deltas':deltas,'own_pids_excluded':sorted(own),'transient_process_visibility':'processes absent at either boundary are not counted'})
report['known_build_model_cpu_seconds']=round(sum(r['known_build_model_cpu_seconds'] for r in report['runs']),3)
report['known_build_model_positive_windows']=sum(r['known_build_model_cpu_seconds']>0 for r in report['runs'])
report['other_observed_cpu_seconds']=round(sum(r['other_observed_cpu_seconds'] for r in report['runs']),3)
(root/'host-analysis.json').write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k!='runs'})
