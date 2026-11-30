import json,statistics,sys,math
from pathlib import Path
root=Path(sys.argv[1]);r=json.loads((root/'receipt.json').read_text())
if r.get('kind') not in ['null','comparison']:raise SystemExit('select the null/ or comparison/ cohort directory; the study root is an aggregate manifest')
if not r.get('comparison_valid'):raise SystemExit('invalid comparison: provenance, lifecycle or formal-run guards incomplete; do not interpret timings')
def median(x):return statistics.median(x)
result={'comparison_valid':True,'intervals':[]}
for experts in [1,4]:
 for column in ['cpu','wall']:
  processes=[]
  for run in r['runs']:
   if run['experts']!=experts:continue
   records=[]
   for line in (root/(run['stem']+'.tsv')).read_text().splitlines():
    if line.startswith('sample\t'):
     _,case,k,n,sample,calls,wall,cpu=line.split('\t');assert all(math.isfinite(float(v)) and float(v)>0 for v in [wall,cpu]);records.append(dict(case=case,sample=int(sample),wall=float(wall),cpu=float(cpu)))
   targets={i:[v[column] for v in records if v['sample']==i and v['case']=='qmoe_inline_run_and_output_drop'] for i in range(5)}
   scalars={i:[v[column] for v in records if v['sample']==i and v['case']=='qmoe_scalar_control'] for i in range(5)}
   assert all(len(v)==2 for v in [*targets.values(),*scalars.values()])
   efficiencies=[v['cpu']/v['wall'] for v in records if v['case']=='qmoe_inline_run_and_output_drop']
   assert len(efficiencies)==10
   before=median([v[0] for v in scalars.values()]);after=median([v[1] for v in scalars.values()])
   repeat=[median([v[j] for v in targets.values()]) for j in range(2)]
   processes.append({'index':run['index'],'arm':run['arm'],'efficiency_range':[min(efficiencies),max(efficiencies)],'efficiency_qualified':all(0.9<=v<=1.1 for v in efficiencies),'target':median([sum(v)/2 for v in targets.values()]),'scalar':median([x for v in scalars.values() for x in v]),'scalar_ratio':max(before,after)/min(before,after),'repeat_ratio':max(repeat)/min(repeat),'repeat_spread':median([abs(v[1]-v[0]) for v in targets.values()])})
  assert len(processes)==8;processes.sort(key=lambda p:p['index'])
  qualified=all(p['scalar_ratio']<=1.1 and p['repeat_ratio']<=1.05 and p['efficiency_qualified'] for p in processes) and max(p['scalar'] for p in processes)/min(p['scalar'] for p in processes)<=1.1
  contrasts=[]
  for i in range(0,8,2):
   pair=processes[i:i+2];assert {p['arm'] for p in pair}=={'baseline','candidate'}
   contrasts.append(next(p['target'] for p in pair if p['arm']=='candidate')-next(p['target'] for p in pair if p['arm']=='baseline'))
  effect=median(contrasts);spread=max(p['repeat_spread'] for p in processes)
  resolved=qualified and (all(v<0 for v in contrasts) or all(v>0 for v in contrasts)) and abs(effect)>spread
  arms={arm:[p['target'] for p in processes if p['arm']==arm] for arm in ['baseline','candidate']}
  result['intervals'].append({'experts':experts,'clock':column,'controls_qualified':qualified,'result':('reduction' if effect<0 else 'increase') if resolved else ('unresolved' if qualified else 'unqualified'),'baseline_median_ns':median(arms['baseline']),'candidate_median_ns':median(arms['candidate']),'candidate_minus_baseline_ns':effect,'same_arm_repeat_spread_ns':spread,'paired_contrast_range_ns':[min(contrasts),max(contrasts)],'arm_ranges_ns':{a:[min(v),max(v)] for a,v in arms.items()},'processes':processes})
(root/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
for row in result['intervals']:print({k:v for k,v in row.items() if k!='processes'})
