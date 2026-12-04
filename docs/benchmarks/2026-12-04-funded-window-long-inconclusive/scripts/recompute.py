#!/usr/bin/env python3
"""Portable raw arithmetic audit, NOT executable/SDK/runtime provenance replay."""
import collections,hashlib,json,statistics,tarfile
from fractions import Fraction
from pathlib import Path
D=Path(__file__).resolve().parent.parent

def require(ok,message):
 if not ok:raise ValueError(message)
def main():
 index=json.loads((D/'evidence-index.json').read_text());data={}
 for archive_record in index['archives']:
  archive=D/archive_record['path'];require(hashlib.sha256(archive.read_bytes()).hexdigest()==archive_record['sha256'],'archive SHA mismatch')
  with tarfile.open(archive,'r:gz') as tar:
   entries=tar.getmembers();members={m.name:m for m in entries};require(len(members)==len(entries) and all(m.isfile() and m.size<=64<<20 for m in entries),'duplicate/nonregular/oversized evidence member');require(sum(m.size for m in entries)<=32<<20,'per-archive evidence expansion exceeds32MiB')
   expected={r['member']:r for r in index['original_files'].values() if r['archive']==archive_record['path']}|{n:r for n,r in index['derived_files'].items() if r['archive']==archive_record['path']};require(set(members)==set(expected),'archive inventory differs from index')
   for name,row in expected.items():
    b=tar.extractfile(members[name]).read();require(len(b)==row['bytes'] and hashlib.sha256(b).hexdigest()==row['sha256'],'member SHA/size mismatch: '+name);data[name]=b
 def original(path):return json.loads(data[index['original_files'][path]['member']])
 m=original('/tmp/nxrt-funded-window-long-timing-manifest-20261204-r1.json');saved=original('/tmp/nxrt-funded-window-long-timing-analysis-20261204-r1.json');require(m['status']=='passed' and len(m['cohorts'])==3 and len(m['qualifications'])==8,'incomplete experiment')
 aa=[];fresh=[];regressions=[];points=[];processes=[]
 for i,cohort in enumerate(m['cohorts']):
  require(cohort['status']=='passed' and cohort['cohort_id']==i+1 and len(cohort['steps'])==10,'incomplete cohort')
  primary=['baseline','candidate','candidate','baseline'] if i%2==0 else ['candidate','baseline','baseline','candidate'];pair=['baseline','candidate'] if i%2==0 else ['candidate','baseline'];order=[('sparse_retained',x) for x in primary]+[(c,x) for c in ['fresh','dense_retained','cpu_retained'] for x in pair];grouped=collections.defaultdict(list)
  for ordinal,(step,expected) in enumerate(zip(cohort['steps'],order)):
   require((step['cell'],step['implementation'])==expected and step['ordinal']==ordinal and step['terminal'] and step['exit_code']==0,'changed order or failed child')
   r=original(step['result']['path']);require(r['execution_role']=='measurement' and len(r['samples'])==300 and r['iterations']==100 and r['warmup_rounds']==100,'changed timing role/count')
   summary={}
   for n,sample in enumerate(r['samples']):require(sample['phase']=='warm_aba' and sample['iteration']==n//3 and sample['variant']==[0,1,0][n%3],'nonprimary sample mixed into timing')
   for variant in [0,1]:
    samples=[s for s in r['samples'] if s['variant']==variant]
    summary[str(variant)]={metric:statistics.median(int(s[metric]) for s in samples) for metric in ['wall_ns','process_cpu_ns']}
   row={'cohort':i+1,'cell':step['cell'],'implementation':step['implementation'],'run_id':step['run_id'],'medians':summary};processes.append(row);grouped[expected].append(row)
  point={}
  for cell in ['sparse_retained','fresh','dense_retained','cpu_retained']:
   point[cell]={}
   for variant in ['0','1']:
    vectors={arm:[row['medians'][variant]['wall_ns'] for row in grouped[(cell,arm)]] for arm in ['baseline','candidate']};ratio=Fraction(statistics.median(vectors['candidate']))/Fraction(statistics.median(vectors['baseline']));point[cell][variant]=1-ratio
    if cell=='sparse_retained':
     for arm in vectors:
      a,b=vectors[arm];aa.append(abs(Fraction(a)-Fraction(b))/Fraction(max(a,b)))
    elif cell=='fresh':fresh.append(abs(ratio-1))
    elif ratio>Fraction(105,100):regressions.append({'cohort':i+1,'cell':cell,'variant':variant,'regression':float(ratio-1)})
  points.append(point)
 gains=[statistics.median(p['sparse_retained'][v] for v in ['0','1']) for p in points];effect=statistics.median(gains);drift=max(aa);freshmax=max(fresh);directional=all(p['sparse_retained'][v]>0 for p in points for v in ['0','1']);confounding=[]
 if drift>Fraction(5,100):confounding.append('AA/BB drift exceeds predeclared 5%')
 if freshmax>Fraction(5,100):confounding.append('Fresh movement exceeds predeclared 5%')
 if effect>0 and freshmax>=effect/2:confounding.append('Fresh movement is at least half the primary effect')
 measured=not confounding and directional and effect>max(Fraction(2,100),2*drift)
 result={'scope':'portable raw sample/control arithmetic only; does not revalidate omitted binaries, SDK, original host or numerical execution','measurement_children':len(processes),'qualification_children':len(m['qualifications']),'primary_cohort_gains':[float(v) for v in gains],'median_primary_gain':float(effect),'max_AA_BB_relative_drift':float(drift),'twice_AA_BB':float(2*drift),'max_Fresh_relative_movement':float(freshmax),'all_variants_improved':directional,'confounding':confounding,'measured_scoped_effect':'inconclusive' if confounding else 'measured_improvement' if measured else 'not_established','default_acceptance':bool(measured and not regressions),'default_rejection_reasons':regressions,'process_medians':processes}
 for key in ['primary_cohort_gains','median_primary_gain','max_AA_BB_relative_drift','max_Fresh_relative_movement','all_variants_improved','confounding','measured_scoped_effect','default_acceptance']:
  require(result[key]==saved[key],'recomputed result differs from original analysis: '+key)
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
