import json,statistics,sys
from pathlib import Path
median=statistics.median

def cell(rows):
 def values(arm,dose):return [r['cpu_seconds'] for r in rows if r['arm']==arm and r['dose']==dose]
 def cpu(sample,arm,dose='normal'):return next(r['cpu_seconds'] for r in rows if r['sample']==sample and r['arm']==arm and r['dose']==dose)
 contrasts=[];null=[];ratios=[]
 for sample in range(3):
  base=[cpu(sample,a) for a in [0,3]];candidate=[cpu(sample,a) for a in [1,2]]
  contrasts.append(sum(candidate)/2-sum(base)/2)
  for repeat in [base,candidate]:null.append(repeat[0]-repeat[1]);ratios.append(max(repeat)/min(repeat))
 setup=max(median(values(a,'setup')) for a in range(4));normal=min(median(values(a,'normal')) for a in range(4));scaling={}
 for name,arms in [('baseline',[0,3]),('candidate',[1,2])]:
  vals=lambda dose:[v for a in arms for v in values(a,dose)]
  zero=median(vals('setup'));den=median(vals('normal'))-zero
  scaling[name]=(median(vals('double'))-zero)/den if den>0 else None
 physical=all(r['exit_code']==0 and 0<r['cpu_seconds']<=10*r['wall_seconds']+.02 for r in rows)
 qualified=physical and max(ratios)<=1.05 and setup<=.25*normal and all(v is not None and 1.7<=v<=2.3 for v in scaling.values())
 effect=median(contrasts);spread=max(abs(v) for v in null)
 resolved=qualified and (all(v<0 for v in contrasts) or all(v>0 for v in contrasts)) and abs(effect)>spread
 result=dict(qualified=qualified,result=('reduction' if effect<0 else 'increase') if resolved else ('unresolved' if qualified else 'unqualified'),paired_candidate_minus_parent_seconds=effect,paired_contrasts_seconds=contrasts,same_build_repeat_contrasts_seconds=null,same_build_repeat_ratios=ratios,largest_repeat_difference_seconds=spread,setup_fraction=setup/normal,dose_scaling=scaling,physical_bound=physical)
 for name,arms in [('baseline',[0,3]),('candidate',[1,2])]:
  times=[v for a in arms for v in values(a,'normal')];result[name+'_normal_cpu_seconds']={'median':median(times),'range':[min(times),max(times)]};rss=[r['peak_rss_bytes'] for r in rows if r['arm'] in arms];result[name+'_peak_rss_bytes']=[min(rss),max(rss)]
 return result

if __name__=='__main__':
 root=Path(sys.argv[1]);r=json.loads((root/'receipt.json').read_text())
 if not r.get('comparison_valid'):raise SystemExit('incomplete/invalid comparison; do not interpret')
 assert len(r['runs'])==576
 actual={(x['sample'],x['endpoint'],x['case'],x['dose'],x['arm']) for x in r['runs']};expected={(s,e,c,d,a) for s in range(3) for e in ['grouped','routed'] for c in range(8) for d in ['setup','normal','double'] for a in range(4)};assert actual==expected
 out=[]
 for endpoint in ['grouped','routed']:
  for case in range(8):out.append(dict(endpoint=endpoint,case=case,**cell([x for x in r['runs'] if x['endpoint']==endpoint and x['case']==case])))
 (root/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
 for row in out:print({k:v for k,v in row.items() if not k.endswith('_peak_rss_bytes')})
