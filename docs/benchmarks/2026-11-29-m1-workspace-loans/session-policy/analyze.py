import json,sys,collections,statistics,math,os
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else '/tmp/nxrt-session-lane-policy-probe')
r=json.loads((root/'receipt.json').read_text());assert r.get('completed') and len(r['runs'])==8
median=statistics.median
results=collections.defaultdict(list)
for run in r['runs']:
 index=run['index'];groups=collections.defaultdict(lambda:collections.defaultdict(list));assert run['exit_code']==0
 for line in (root/f'{index}.tsv').read_text().splitlines():
  p=line.split('\t')
  if p[0]=='sample':
   label,k,n,sample,calls,wall,cpu=p[1:];cpu,wall=float(cpu),float(wall)
   assert math.isfinite(cpu) and cpu>0 and int(calls)>0
   groups[(int(k),int(n))][(label,int(sample))].append((cpu,wall))
  elif p[0]=='issuer':assert all(int(x.split('=')[1])==0 for x in p[1:])
 for key,g in groups.items():
  pinned='session_pinned_run_and_output_drop';returned='session_returned_run_and_output_drop';scalar='session_scalar_control'
  contrast=[];aa=[];bb=[];av=[];bv=[];aw=[];bw=[];before=[];after=[]
  for sample in range(5):
   a=g[(pinned,sample)];b=g[(returned,sample)];c=g[(scalar,sample)];assert len(a)==len(b)==len(c)==2
   contrast.append(statistics.mean(v[0] for v in b)-statistics.mean(v[0] for v in a))
   aa.append(abs(a[0][0]-a[1][0]));bb.append(abs(b[0][0]-b[1][0]))
   av.extend(v[0] for v in a);bv.extend(v[0] for v in b);aw.extend(v[1] for v in a);bw.extend(v[1] for v in b)
   before.append(c[0][0]);after.append(c[1][0])
  ratio=lambda a,b:max(median(a),median(b))/min(median(a),median(b))
  repeat_ratio=lambda name:ratio([g[(name,i)][0][0] for i in range(5)],[g[(name,i)][1][0] for i in range(5)])
  results[key].append({'process':index,'paired_cpu_delta_ns':median(contrast),'pinned_cpu_ns':median(av),'returned_cpu_ns':median(bv),'pinned_wall_ns':median(aw),'returned_wall_ns':median(bw),'pinned_repeat_abs_ns':median(aa),'returned_repeat_abs_ns':median(bb),'pinned_repeat_ratio':repeat_ratio(pinned),'returned_repeat_ratio':repeat_ratio(returned),'scalar_before_after_ratio':ratio(before,after),'scalar_cpu_ns':median(before+after)})
# Keep boundary snapshots useful without exporting unrelated application names.
def ticks(value):
 days=0
 if '-' in value:d,value=value.split('-',1);days=int(d)
 return days*86400+sum(float(v)*60**i for i,v in enumerate(reversed(value.split(':'))))
def snapshot(path):
 data={}
 for line in path.read_text().splitlines()[1:]:
  p=line.split(None,3)
  if len(p)==4:data[int(p[0])]=(ticks(p[2]),os.path.basename(p[3]))
 return data
activity=[]
for run in r['runs']:
 index=run['index'];a=snapshot(root/f'{index}-host-before.txt');b=snapshot(root/f'{index}-host-after.txt');peers=[]
 for pid in a.keys()&b.keys():
  delta=b[pid][0]-a[pid][0];name=a[pid][1]
  if delta>0 and name==b[pid][1] and name.startswith(('cargo','rustc','clippy','clang','cc1','llama','profile_native')):peers.append({'pid':pid,'kind':name,'cpu_seconds':delta})
 activity.append({'process':index,'foreign_build_or_model_activity':peers})
out=[]
for (k,n),rows in results.items():
 delta=[v['paired_cpu_delta_ns'] for v in rows];scalar=[v['scalar_cpu_ns'] for v in rows]
 gates=max(scalar)/min(scalar)<=1.1 and all(v['scalar_before_after_ratio']<=1.1 and v['pinned_repeat_ratio']<=1.05 and v['returned_repeat_ratio']<=1.05 for v in rows) and not any(v['foreign_build_or_model_activity'] for v in activity)
 noise=max(max(v['pinned_repeat_abs_ns'],v['returned_repeat_abs_ns']) for v in rows)
 qualified=gates and (min(delta)>0 or max(delta)<0) and abs(median(delta))>noise
 row={'pinned_cpu_ns':median(v['pinned_cpu_ns'] for v in rows),'returned_cpu_ns':median(v['returned_cpu_ns'] for v in rows),'pinned_cpu_range':[min(v['pinned_cpu_ns'] for v in rows),max(v['pinned_cpu_ns'] for v in rows)],'returned_cpu_range':[min(v['returned_cpu_ns'] for v in rows),max(v['returned_cpu_ns'] for v in rows)],'k':k,'n':n,'controls_qualified':gates,'attributable':qualified,'paired_cpu_delta_ns':median(delta),'paired_cpu_range':[min(delta),max(delta)],'repeat_noise_ns':noise,'processes':rows};out.append(row)
 print(row|{'processes':'stored in analysis.json'})
(root/'analysis.json').write_text(json.dumps({'cases':out,'host_activity':activity},indent=2)+'\n')
