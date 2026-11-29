import json,sys,collections,statistics,math,os
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else '/tmp/nxrt-workspace-loan-probe')
r=json.loads((root/'receipt.json').read_text());assert r.get('completed') and len(r['runs'])==8
median=statistics.median
cases=collections.defaultdict(lambda:collections.defaultdict(list))
activity=[]
def ticks(value):
 days=0
 if '-' in value:
  d,value=value.split('-',1);days=int(d)
 parts=value.split(':');return days*86400+sum(float(v)*60**i for i,v in enumerate(reversed(parts)))
def snapshot(path):
 out={}
 for line in path.read_text().splitlines()[1:]:
  fields=line.split(None,3)
  if len(fields)==4:
   pid,ppid,elapsed,comm=fields
   out[int(pid)]=(int(ppid),ticks(elapsed),os.path.basename(comm))
 return out
for run in r['runs']:
 index=run['index'];rows=(root/f'{index}.tsv').read_text().splitlines();assert run['exit_code']==0
 groups=collections.defaultdict(lambda:collections.defaultdict(list))
 for line in rows:
  p=line.split('\t')
  if p[0]=='sample':
   label,k,n,sample,calls,wall,cpu=p[1:];k,n,sample,calls=map(int,[k,n,sample,calls]);wall,cpu=map(float,[wall,cpu]);assert calls>0 and math.isfinite(cpu) and cpu>0
   for suffix in ['_scalar_control','_preborrow_compute','_loan_compute','_loan_only']:
    if label.endswith(suffix):case=label[:-len(suffix)];mode=suffix[1:];break
   else:case='session';mode=label
   groups[(case,k,n)][(mode,sample)].append((cpu,wall))
  elif p[0]=='issuer':
   metrics=dict(field.split('=') for field in p[1:]);assert all(int(metrics[k])==0 for k in ['workspace','other','releases'])
 for key,g in groups.items():
  bymode=collections.defaultdict(list)
  for (mode,sample),values in g.items():
   bymode[mode].extend(values)
  scalar=g
  if key[0]=='session':control='scalar_control'
  else:control='scalar_control'
  for mode,values in bymode.items():cases[key][mode].append({'process':index,'cpu':median(v[0] for v in values),'wall':median(v[1] for v in values)})
  before=[];after=[];aa0=[];aa1=[]
  for sample in range(5):
   v=g[(control,sample)];assert len(v)==2
   before.append(v[0][0]);after.append(v[1][0])
   if key[0]!='session':
    a=g[('preborrow_compute',sample)];assert len(a)==2
    aa0.append(a[0][0]);aa1.append(a[1][0]);assert len(g[('loan_compute',sample)])==2
  ratio=lambda a,b:max(median(a),median(b))/min(median(a),median(b))
  cases[key]['controls'].append({'process':index,'scalar_before_after_ratio':ratio(before,after),'preborrow_repetition_ratio':ratio(aa0,aa1) if aa0 else None})
 a=snapshot(root/f'{index}-host-before.txt');b=snapshot(root/f'{index}-host-after.txt')
 peers=[];total=0
 for pid in a.keys() & b.keys():
  if a[pid][2]!=b[pid][2]:continue
  delta=max(0,b[pid][1]-a[pid][1]);total+=delta
  name=a[pid][2]
  if delta and name.startswith(('cargo','rustc','clippy','clang','cc1','llama','profile_native')):peers.append({'pid':pid,'kind':name,'cpu_seconds':delta})
 activity.append({'process':index,'observed_process_cpu_delta':total,'foreign_build_or_model_activity':peers})
results=[]
for (case,k,n),data in cases.items():
 control='scalar_control' if case=='session' else 'scalar_control'
 scalar=[v['cpu'] for v in data[control]];scalar_range=max(scalar)/min(scalar)
 controls=data['controls'];qualified=scalar_range<=1.1 and all(v['scalar_before_after_ratio']<=1.1 and (v['preborrow_repetition_ratio'] is None or v['preborrow_repetition_ratio']<=1.05) for v in controls) and not any(v['foreign_build_or_model_activity'] for v in activity)
 stats={mode:{'cpu_ns':median(v['cpu'] for v in values),'cpu_range':[min(v['cpu'] for v in values),max(v['cpu'] for v in values)],'wall_ns':median(v['wall'] for v in values),'processes':values} for mode,values in data.items() if mode!='controls'}
 row={'case':case,'k':k,'n':n,'controls_qualified':qualified,'scalar_process_median_ratio':scalar_range,'controls':controls,'stats':stats}
 if case!='session':
  a=stats['preborrow_compute'];b=stats['loan_compute'];delta=b['cpu_ns']-a['cpu_ns'];spread=max(a['cpu_range'][1]-a['cpu_range'][0],b['cpu_range'][1]-b['cpu_range'][0]);row.update(delta_ns=delta,own_arm_spread_ns=spread,attributable=qualified and abs(delta)>spread)
 results.append(row)
(root/'analysis.json').write_text(json.dumps({'cases':results,'host_activity':activity},indent=2)+'\n')
for row in results:
 s=row['stats'];print(row['case'],row['k'],row['n'],'controls',row['controls_qualified'])
 for mode,v in s.items():
  if 'scalar' not in mode:print(' ',mode,round(v['cpu_ns'],2),[round(x,2) for x in v['cpu_range']],'wall',round(v['wall_ns'],2))
 if 'delta_ns' in row:print(' delta',round(row['delta_ns'],2),'spread',round(row['own_arm_spread_ns'],2),'attributable',row['attributable'])
