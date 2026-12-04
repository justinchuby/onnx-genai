#!/usr/bin/env python3
"""Only complete three whole cohorts may become a passed comparison input."""
import argparse,hashlib,importlib.util,json
from pathlib import Path

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pin(p):return {'path':str(Path(p).absolute()),'sha256':sha(p)}
def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);a.add_argument('--cohort',type=Path,action='append',required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--analysis-output',type=Path,required=True);args=a.parse_args()
 assert len(args.cohort)==3 and not args.output.exists() and not args.analysis_output.exists()
 c=json.loads(args.config.read_text());ref=c['manifest_template'];assert sha(ref['path'])==ref['sha256'];m=json.loads(Path(ref['path']).read_text());assert m['status']=='prepared' and m['cohorts']==[]
 receipts=[]
 for i,p in enumerate(args.cohort):
  r=json.loads(p.read_text());assert r['status']=='passed' and r['cohort_id']==i+1 and r['cleanup_exit_code']==0 and r['source_unchanged'] is True
  assert r['lock_start']==r['lock_end'] and r['lock_start']['inode']==350964014 and len(r['steps'])==10 and all(s['terminal'] is True and s['exit_code']==0 for s in r['steps'])
  assert r['pins'][str(args.config)]==sha(args.config),'cohort used a different execution config'
  receipts.append(r)
 m.update(status='passed',cohorts=receipts,aggregation_evidence={'config':pin(args.config),'whole_cohorts':[pin(p) for p in args.cohort],'aggregator':pin(__file__)})
 # Write the complete raw manifest before analysis. A failed analyzer remains
 # visible, never rewritten into a favorable subset or retried automatically.
 with args.output.open('x') as f:json.dump(m,f,indent=2)
 ref=c['analyzer'];assert sha(ref['path'])==ref['sha256'];spec=importlib.util.spec_from_file_location('frozen_analyzer',ref['path']);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 try:result=mod.analyze(args.output)
 except Exception as e:result={'status':'invalid','error':repr(e)}
 with args.analysis_output.open('x') as f:json.dump(result,f,indent=2)
 raise SystemExit(0 if result['status']=='valid' else 1)
if __name__=='__main__':main()
