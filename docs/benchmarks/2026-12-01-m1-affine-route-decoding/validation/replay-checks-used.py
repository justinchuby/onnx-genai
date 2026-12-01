from pathlib import Path
import json,subprocess,tempfile,shutil,os,sys
if sys.flags.optimize:raise RuntimeError('integrity checks require Python assertions')
root=Path('/tmp/nxrt-control-flow-weight-sharing/docs/benchmarks/2026-12-01-m1-affine-route-decoding')
rows=[]
p=subprocess.run([sys.executable,str(root/'replay.py')],capture_output=True,text=True);assert p.returncode==0,p.stderr
rows.append({'case':'exact-after-production-restored','returncode':p.returncode,'stdout':p.stdout})
for case in ['changed-expected-analysis','changed-archive-sha']:
 with tempfile.TemporaryDirectory(prefix='nxrt-affine-replay-negative-')as temporary:
  d=Path(temporary)
  for name in ['replay.py','analysis.json','evidence.tar.gz.manifest.json']:shutil.copy2(root/name,d/name)
  os.link(root/'evidence.tar.gz',d/'evidence.tar.gz')
  if case=='changed-expected-analysis':
   target=d/'analysis.json';record=json.loads(target.read_text());record['rows']=191
  else:
   target=d/'evidence.tar.gz.manifest.json';record=json.loads(target.read_text());record['archive_sha256']='0'*64
  target.write_text(json.dumps(record))
  p=subprocess.run([sys.executable,str(d/'replay.py')],capture_output=True,text=True)
  assert p.returncode!=0 and 'AssertionError'in p.stderr,(case,p.stdout,p.stderr)
  expected='assert json.loads(result.read_text()) == expected'if case=='changed-expected-analysis'else'assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest["archive_sha256"]'
  assert expected in p.stderr,(case,p.stderr)
  rows.append({'case':case,'returncode':p.returncode,'expected_refusal':True,'stderr':p.stderr})
(root/'replay-checks.json').write_text(json.dumps({'python_optimize':sys.flags.optimize,'cases':rows},indent=2))
print('Replay passed after production restoration; both deliberate integrity corruptions were refused.')
