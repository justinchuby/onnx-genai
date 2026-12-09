import hashlib,json,os,pathlib,shutil,subprocess
root=pathlib.Path('/tmp/nxrt-cached-calibration-20261208-v3')
root.mkdir(exist_ok=False)
rows=[]
for line in pathlib.Path('/tmp/nxrt-cached-calibration-build-20261208.jsonl').read_text().splitlines():
 try: row=json.loads(line)
 except ValueError: continue
 if row.get('reason')=='compiler-artifact' and row['target']['name']=='expert_cost_calibration': rows.append(row)
assert len(rows)==1 and rows[0]['fresh'] is False, rows
receipt=rows[0]
assert receipt['manifest_path'].endswith('/crates/onnx-runtime-session/Cargo.toml')
assert receipt['target']['src_path'].endswith('/benches/expert_cost_calibration.rs')
exe=root/'expert_cost_calibration'
shutil.copy2(receipt['executable'],exe)
plugin=pathlib.Path('/private/tmp/nxrt-qwen4-regional-mlx-target/release/libonnxruntime_mlx_ep.dylib')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
metadata={'compiler_artifact':receipt,'binary_sha256':sha(exe),'plugin_sha256':sha(plugin),'lock_inode':os.stat('/tmp/onnx-genai-hostlock-darwin.flock').st_ino,'runs':[]}
env=os.environ.copy()
for key in ['RAYON_NUM_THREADS','ONNX_GENAI_CPU_DECODE_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS']:env[key]='1'
env['ONNX_GENAI_ORT_LIB']='/tmp/nxrt-intentionally-missing-ort/libonnxruntime.dylib'
for scenario,cache,arm in [('standard',False,'cpu'),('standard',False,'mlx'),('standard',True,'cpu'),('standard',True,'mlx'),('funded-window',True,'cpu'),('funded-window',True,'mlx')]:
 label=f"{scenario}-{'cached' if cache else 'cost'}-{arm}"
 env['ONNXRUNTIME_EP_MLX_TRACE']=str(root/(label+'.native.trace.json'))
 command=[str(exe),'--arm',arm,'--rows','8','--hidden','48','--intermediate','48','--iterations','2','--warmup','3','--scenario',scenario,'--plugin',str(plugin),'--qualification-only','--trace',str(root/(label+'.trace.json')),'--output',str(root/(label+'.json'))]
 if cache:command+=['--cache-mib','1']
 if scenario=='funded-window':command+=['--prime-rows','16']
 assert sha(exe)==metadata['binary_sha256']
 with (root/(label+'.stdout')).open('w') as out,(root/(label+'.stderr')).open('w') as err:
  result=subprocess.run(command,env=env,stdout=out,stderr=err)
 metadata['runs'].append({'label':label,'command':command,'returncode':result.returncode})
 (root/'receipt.json').write_text(json.dumps(metadata,indent=2))
 print(label,'exit',result.returncode,flush=True)
 if result.returncode:raise SystemExit(result.returncode)
 value=json.loads((root/(label+'.json')).read_text())
 assert value['status']=='passed' and value['samples']==[] and value['transition_samples']==[]
 assert value['placement']==('cached' if cache else 'estimated_costs')
 assert value['qualification_runs']
print('all six independent qualifications passed',flush=True)
