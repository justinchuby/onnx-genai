import json,statistics,sys
from pathlib import Path
median=statistics.median

def cell(rows):
 def values(arm,dose):return [r['cpu_seconds'] for r in rows if r['arm']==arm and r['dose']==dose]
 by=lambda sample,arm:next(r['cpu_seconds'] for r in rows if r['sample']==sample and r['arm']==arm and r['dose']=='normal')
 null=[by(s,0)-by(s,2) for s in range(3)];contrasts=[by(s,1)-by(s,0) for s in range(3)]
 aa=[max(by(s,0),by(s,2))/min(by(s,0),by(s,2)) for s in range(3)]
 setup=max(median(values(a,'setup')) for a in range(3));normal=min(median(values(a,'normal')) for a in range(3))
 scaling={}
 for arm in [0,1]:
  zero=median(values(arm,'setup'));den=median(values(arm,'normal'))-zero
  scaling[str(arm)]=(median(values(arm,'double'))-zero)/den if den>0 else None
 physical=all(r['cpu_seconds']<=10*r['wall_seconds']+0.02 and r['exit_code']==0 for r in rows)
 qualified=physical and max(aa)<=1.05 and setup<=0.25*normal and all(v is not None and 1.7<=v<=2.3 for v in scaling.values())
 effect=median(contrasts);resolved=qualified and (all(v<0 for v in contrasts) or all(v>0 for v in contrasts)) and abs(effect)>max(abs(v) for v in null)
 return {'qualified':qualified,'result':('reduction' if effect<0 else 'increase') if resolved else ('unresolved' if qualified else 'unqualified'),'native_cpu_median_seconds':median(values(0,'normal')),'candidate_cpu_median_seconds':median(values(1,'normal')),'paired_candidate_minus_native_seconds':effect,'paired_contrasts_seconds':contrasts,'native_null_contrasts_seconds':null,'native_null_ratios':aa,'setup_fraction':setup/normal,'dose_scaling':scaling,'physical_bound':physical,'normal_ranges_seconds':{str(a):[min(values(a,'normal')),max(values(a,'normal'))] for a in range(3)},'peak_rss_bytes':{str(a):[min(r['peak_rss_bytes'] for r in rows if r['arm']==a),max(r['peak_rss_bytes'] for r in rows if r['arm']==a)] for a in range(3)}}

if __name__=='__main__':
 root=Path(sys.argv[1]);r=json.loads((root/'receipt.json').read_text())
 if not r.get('comparison_valid'):raise SystemExit('incomplete/invalid comparison; do not interpret')
 assert len(r['runs'])==324
 actual={(x['sample'],x['case'],x['domain'],x['dose'],x['arm']) for x in r['runs']}
 expected={(s,c,d,dose,a) for s in range(3) for c in range(6) for d in range(2) for dose in ['setup','normal','double'] for a in range(3)};assert actual==expected
 result=[]
 for case in range(6):
  for domain in range(2):
   rows=[x for x in r['runs'] if x['case']==case and x['domain']==domain]
   result.append(dict(case=case,domain=domain,**cell(rows)))
 (root/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
 for row in result:print({k:v for k,v in row.items() if k not in ['peak_rss_bytes','normal_ranges_seconds']})
