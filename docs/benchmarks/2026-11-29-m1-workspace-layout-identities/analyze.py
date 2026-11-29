import json,statistics,collections,math,os,sys
from pathlib import Path
root=Path(sys.argv[1]);receipt=json.loads((root/'receipt.json').read_text());assert receipt.get('completed') and len(receipt['runs'])==16
if receipt.get('comparison_valid') is not True:
 print('INVALID COMPARISON: '+receipt.get('invalidation', {}).get('reason', 'Benchmark identity and completed-cohort validity were not established.')+' Rebuild both benchmark executables and run a new cohort before reporting implementation effects.', file=sys.stderr)
 raise SystemExit(2)
median=statistics.median
families=collections.defaultdict(dict);activity=[];total_rows=0

def ticks(value):
 days=0
 if '-' in value:d,value=value.split('-',1);days=int(d)
 return days*86400+sum(float(v)*60**i for i,v in enumerate(reversed(value.split(':'))))
def snapshot(path):
 result={}
 for line in path.read_text().splitlines()[1:]:
  p=line.split(None,3)
  if len(p)==4:result[int(p[0])]=(int(p[1]),ticks(p[2]),os.path.basename(p[3]))
 return result
for run in receipt['runs']:
 assert run['exit_code']==0
 groups=collections.defaultdict(lambda:collections.defaultdict(list))
 for line in (root/(run['stem']+'.tsv')).read_text().splitlines():
  p=line.split('\t')
  if p[0]=='issuer':
   values=dict(v.split('=') for v in p[1:]);assert all(int(values[k])==0 for k in ['workspace','other','releases'])
  if p[0]!='sample':continue
  total_rows+=1;label,k,n,sample,calls,wall,cpu=p[1:];k,n,sample,calls=map(int,[k,n,sample,calls]);cpu,wall=map(float,[cpu,wall]);assert calls>0 and all(math.isfinite(v) and v>0 for v in [cpu,wall])
  family='layout' if run['mode']=='layout' else 'session' if label.startswith('session_') else 'dense_cached' if label.startswith('dense_cached_') else 'strided_declined'
  groups[(run['mode'],family,k,n)][(label,sample)].append((cpu,wall))
 for key,data in groups.items():
  modes=collections.defaultdict(list)
  for (label,sample),values in data.items():modes[label].extend(values)
  control=next(label for label in modes if label.endswith('_scalar_control'))
  before=[data[(control,s)][0][0] for s in range(5)];after=[data[(control,s)][1][0] for s in range(5)]
  ratio=lambda a,b:max(median(a),median(b))/min(median(a),median(b))
  repeats={}
  for label in modes:
   if label==control:continue
   lengths={len(data[(label,s)]) for s in range(5)};assert len(lengths)==1
   if lengths=={2}:repeats[label]=ratio([data[(label,s)][0][0] for s in range(5)],[data[(label,s)][1][0] for s in range(5)])
   else:assert lengths=={1}
  families[key][run['index']]={'arm':run['arm'],'rotation':run['rotation'],'scalar_before_after_ratio':ratio(before,after),'repetition_ratios':repeats,'stats':{label:{'cpu_ns':median(v[0] for v in values),'wall_ns':median(v[1] for v in values)} for label,values in modes.items()},'scalar_label':control}
 a=snapshot(root/(run['stem']+'-before.txt'));b=snapshot(root/(run['stem']+'-after.txt'));foreign=[];total=0
 for pid in a.keys()&b.keys():
  if a[pid][2]!=b[pid][2]:continue
  delta=max(0,b[pid][1]-a[pid][1]);total+=delta;name=a[pid][2]
  if delta and name.startswith(('cargo','rustc','clippy','clang','cc1','llama','profile_native','workspace_loan','probe-bin')):foreign.append({'pid':pid,'kind':name,'cpu_seconds':delta})
 activity.append({'stem':run['stem'],'index':run['index'],'mode':run['mode'],'observed_other_process_cpu_seconds':total,'foreign_known_build_or_model':foreign})
assert total_rows==1560,total_rows
results=[]
for key,processes in families.items():
 assert set(processes)==set(range(8))
 control=processes[0]['scalar_label'];scalar=[p['stats'][control]['cpu_ns'] for p in processes.values()]
 scalar_ratio=max(scalar)/min(scalar)
 host_ok=not any(a['foreign_known_build_or_model'] for a in activity if a['mode']==key[0])
 controls=scalar_ratio<=1.1 and all(p['scalar_before_after_ratio']<=1.1 and all(v<=1.05 for v in p['repetition_ratios'].values()) for p in processes.values()) and host_ok
 for label in processes[0]['stats']:
  if label==control:continue
  arms={}
  for arm in ['baseline','candidate']:
   values=[p['stats'][label] for p in processes.values() if p['arm']==arm];assert len(values)==4
   arms[arm]={'cpu_ns':median(v['cpu_ns'] for v in values),'cpu_range':[min(v['cpu_ns'] for v in values),max(v['cpu_ns'] for v in values)],'wall_ns':median(v['wall_ns'] for v in values),'wall_range':[min(v['wall_ns'] for v in values),max(v['wall_ns'] for v in values)]}
  contrasts=[]
  for start in [0,2,4,6]:
   pair=[processes[start],processes[start+1]];assert pair[0]['rotation']==pair[1]['rotation']
   byarm={p['arm']:p['stats'][label]['cpu_ns'] for p in pair};contrasts.append(byarm['candidate']-byarm['baseline'])
  delta=median(contrasts);spread=max(v['cpu_range'][1]-v['cpu_range'][0] for v in arms.values());sign=all(v>0 for v in contrasts) or all(v<0 for v in contrasts)
  results.append({'mode':key[0],'family':key[1],'k':key[2],'n':key[3],'interval':label,'controls_qualified':controls,'scalar_process_median_ratio':scalar_ratio,'arms':arms,'paired_candidate_minus_baseline_ns':delta,'paired_contrasts_ns':contrasts,'own_arm_spread_ns':spread,'attributable':controls and sign and abs(delta)>spread,'processes':processes})
result={'sample_rows':total_rows,'intervals':results,'host_activity':activity}
(root/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
for r in results:
 print(r['mode'],r['interval'],r['k'],r['n'],'baseline',round(r['arms']['baseline']['cpu_ns'],2),'candidate',round(r['arms']['candidate']['cpu_ns'],2),'paired_delta',round(r['paired_candidate_minus_baseline_ns'],2),'spread',round(r['own_arm_spread_ns'],2),'controls',r['controls_qualified'],'attributable',r['attributable'])
