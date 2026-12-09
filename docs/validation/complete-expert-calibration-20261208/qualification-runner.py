from pathlib import Path
import hashlib,json,os,shutil,subprocess
root=Path('/tmp/nxrt-complete-experts-20261208');root.mkdir(exist_ok=False)
rows=[]
for line in Path('/tmp/nxrt-complete-eligibility-build-20261208.jsonl').read_text().splitlines():
 try:v=json.loads(line)
 except ValueError:continue
 if v.get('reason')=='compiler-artifact' and v['target']['name']=='expert_cost_calibration':rows.append(v)
assert len(rows)==1 and not rows[0]['fresh']
exe=root/'expert_cost_calibration';shutil.copy2(rows[0]['executable'],exe)
plugin=Path('/private/tmp/nxrt-qwen4-regional-mlx-target/release/libonnxruntime_mlx_ep.dylib')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
meta={'compiler_artifact':rows[0],'binary_sha256':sha(exe),'plugin_sha256':sha(plugin),'lock_inode':os.stat('/tmp/onnx-genai-hostlock-darwin.flock').st_ino,'runs':[]}
env=os.environ.copy()
for key in ['RAYON_NUM_THREADS','ONNX_GENAI_CPU_DECODE_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS']:env[key]='1'
env['ONNX_GENAI_ORT_LIB']='/tmp/nxrt-intentionally-missing-ort/libonnxruntime.dylib'
common=['--plugin',str(plugin),'--qualification-only','--iterations','2','--warmup','3']
cases=[]
for arm in ['cpu','mlx']:
 cases.append((f'default-{arm}',arm,[],[1],None))
for cached in [False,True]:
 for arm in ['cpu','mlx']:
  args=['--eligible-experts','0,1,2','--scenario','funded-window','--rows','64','--hidden','512','--intermediate','512']
  if cached:args+=['--cache-mib','8']
  cases.append((f'complete-{arm}-'+('cached' if cached else 'cost'),arm,args,[0,1,2],None))
cases += [('subset-mlx','mlx',['--eligible-experts','0,2','--scenario','funded-window','--cache-mib','8'],[0,2],None),('inactive-mlx','mlx',['--eligible-experts','2','--scenario','funded-window','--route','dense','--cache-mib','8'],[2],None),('rebind-mlx','mlx',['--eligible-experts','0,1,2','--scenario','funded-window','--rows','64','--prime-rows','128','--hidden','512','--intermediate','512','--cache-mib','8'],[0,1,2],None),('default-cached-mlx','mlx',['--cache-mib','8'],[1],None)]
for label,value,reason in [('empty','', 'nonnegative expert ID'),('duplicate','1,1','distinct'),('descending','2,0','ascending'),('invalid','x','nonnegative expert ID'),('out-of-range','3','exceeds source bank')]:
 cases.append(('reject-'+label,'cpu',['--eligible-experts',value],None,reason))
cases.append(('reject-incomplete-target','mlx',['--eligible-experts','0,1,2','--scenario','funded-window','--hidden','512','--intermediate','512','--cache-mib','1'],None,'complete-group target differs'))
for label,arm,args,eligible,reason in cases:
 assert sha(exe)==meta['binary_sha256']
 command=[str(exe),*common,'--arm',arm,*args,'--trace',str(root/(label+'.trace.json')),'--output',str(root/(label+'.json'))]
 local=env.copy();local['ONNXRUNTIME_EP_MLX_TRACE']=str(root/(label+'.native.trace.json'))
 with (root/(label+'.stdout')).open('w') as out,(root/(label+'.stderr')).open('w') as err:result=subprocess.run(command,env=local,stdout=out,stderr=err)
 meta['runs'].append({'label':label,'command':command,'returncode':result.returncode,'expected_rejection':reason,'eligible':eligible})
 (root/'receipt.json').write_text(json.dumps(meta,indent=2)+'\n')
 print(label,'exit',result.returncode,flush=True)
 if reason:
  assert result.returncode and reason in (root/(label+'.stderr')).read_text()
  assert not (root/(label+'.json')).exists()
 else:
  assert result.returncode==0,(root/(label+'.stderr')).read_text()
  v=json.loads((root/(label+'.json')).read_text())
  assert v['eligible_experts']==eligible and 'eligible_expert' not in v
  assert v['samples']==[] and v['transition_samples']==[] and v['qualification_runs']
  for run in v['qualification_runs']:
   selected=0
   for d in run['group_decisions']:
    assert d['target']==(arm=='mlx' and d['expert'] in eligible)
    if d['expert'] in eligible:selected+=d['rows']
   assert run['eligible_rows']==selected
  if label=='inactive-mlx':assert v['eligible_rows']==0
print('All 10 positive and 6 rejection cases passed',flush=True)
