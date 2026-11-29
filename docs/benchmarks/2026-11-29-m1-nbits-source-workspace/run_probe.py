import os,subprocess,json,shutil,hashlib
from pathlib import Path
sdk='/Users/justinc/Documents/GitHub/onnx-genai/target/debug/build/onnx-genai-ort-sys-14a8134a15d047e2/out/ort-prebuilt/lib'
os.environ.update(CARGO_TARGET_DIR='/tmp/nxrt-ci-triage-target',CARGO_PROFILE_RELEASE_DEBUG='0',CARGO_PROFILE_BENCH_DEBUG='0',CARGO_INCREMENTAL='0',CARGO_NET_OFFLINE='true',NXRT_ORT_LIB_DIR=sdk,ONNX_GENAI_ORT_LIB=sdk+'/libonnxruntime.1.32.0.dylib',RAYON_NUM_THREADS='1',ONNX_GENAI_CPU_DECODE_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',ONNX_GENAI_HOST_ALLOC_CACHE_FLOOR_BYTES='1048576',NXRT_NBITS_SOURCE_SAMPLES='5')
os.environ['PATH']='/opt/homebrew/Caskroom/miniconda/base/bin:'+os.environ['PATH']
for name in ['ONNX_GENAI_PROFILE_MM','ONNX_GENAI_PROFILE_OPS']:
 os.environ.pop(name,None)
fd=int(os.environ['NXRT_VALIDATION_LOCK_FD'])
report=Path('/tmp/nxrt-nbits-source-probe-v5');report.mkdir(exist_ok=True)
roots={'parent':Path('/tmp/nxrt-nbits-input-parent'),'head':Path('/tmp/nxrt-control-flow-weight-sharing')}
bench=Path('crates/onnx-runtime-ep-cpu/benches/nbits_input_workspace_ab.rs')
assert roots['parent'].joinpath(bench).read_bytes()==roots['head'].joinpath(bench).read_bytes()
receipt={'parent':'19fb20456e07a89eee5dbb727ce2354c5793bf47','harness_sha256':hashlib.sha256(roots['head'].joinpath(bench).read_bytes()).hexdigest(),'scope':'one thread, preallocated benchmark owner, live workspace refinement + compute; excludes executor governor loan; includes derived-weight admission/cache behavior','builds':[],'runs':[]}
source_paths=['src/kernels/matmul_nbits.rs','src/kernels/matmul_nbits/dense_inputs.rs','src/kernels/matmul_nbits/floating_workspace.rs','src/kernels/mod.rs','src/strided.rs','src/kernels/packed_bytes.rs','src/kernels/projection_input.rs','src/kernels/affine_bank.rs','src/kernels/grouped_matmul.rs','src/kernels/decoded_projection.rs']
receipt['candidate_source_sha256']={str(Path('crates/onnx-runtime-ep-cpu')/path):hashlib.sha256((roots['head']/'crates/onnx-runtime-ep-cpu'/path).read_bytes()).hexdigest() for path in source_paths}

receipt['candidate_source_sha256']['crates/onnx-runtime-ep-api/src/workspace.rs']=hashlib.sha256((roots['head']/'crates/onnx-runtime-ep-api/src/workspace.rs').read_bytes()).hexdigest()

receipt['candidate_source_sha256']['crates/onnx-runtime-ep-api/src/tensor.rs']=hashlib.sha256((roots['head']/'crates/onnx-runtime-ep-api/src/tensor.rs').read_bytes()).hexdigest()

for label,root in roots.items():
 # Shared Cargo package fingerprints can retain the previous worktree's dep
 # paths. Touch both owned roots' watched sources, without changing bytes,
 # so either dep-info origin must rebuild the CPU crate and harness.
 for watched_root in roots.values():
  for relative in [Path('crates/onnx-runtime-ep-cpu/src/lib.rs'),Path('crates/onnx-runtime-ep-api/src/lib.rs'),bench]:
   watched=watched_root/relative
   assert watched.is_file() and not watched.is_symlink()
   before=hashlib.sha256(watched.read_bytes()).digest()
   os.utime(watched,None)
   assert hashlib.sha256(watched.read_bytes()).digest()==before

 cmd=['cargo','build','-p','onnx-runtime-ep-cpu','--bench','nbits_input_workspace_ab','--release','--message-format=json']
 print(json.dumps({'stage':'build','arm':label}),flush=True)
 p=subprocess.run(cmd,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,pass_fds=(fd,))
 (report/f'{label}-build.jsonl').write_text(p.stdout);(report/f'{label}-build.stderr').write_text(p.stderr)
 receipt['builds'].append({'arm':label,'exit_code':p.returncode})
 if p.returncode:
  print(p.stderr[-4000:]+p.stdout[-12000:],flush=True);(report/'receipt.json').write_text(json.dumps(receipt,indent=2));raise SystemExit(p.returncode)
 artifacts=[];library=[]
 for line in p.stdout.splitlines():
  try: item=json.loads(line)
  except ValueError: continue
  if item.get('reason')=='compiler-artifact' and item.get('target',{}).get('name')=='onnx_runtime_ep_cpu':library.append(item)
  if item.get('reason')=='compiler-artifact' and item.get('target',{}).get('name')=='nbits_input_workspace_ab' and item.get('executable'):artifacts.append(item['executable'])
 assert len(library)==1 and library[0]['fresh'] is False, 'CPU library must actually rebuild in each worktree'
 assert len(artifacts)==1,artifacts
 target=report/f'{label}-bin';shutil.copy2(artifacts[0],target)
 receipt['builds'][-1]['binary_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
 (report/'receipt.json').write_text(json.dumps(receipt,indent=2))
assert receipt['builds'][0]['binary_sha256']!=receipt['builds'][1]['binary_sha256'], 'A/B binaries must be different'
receipt['valid_comparison']=True
expected=None
for index,arm in enumerate(['parent','head','head','parent','head','parent','parent','head']):
 print(json.dumps({'stage':'measure','index':index,'arm':arm}),flush=True)
 p=subprocess.run([str(report/f'{arm}-bin')],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,pass_fds=(fd,))
 (report/f'{index}-{arm}.tsv').write_text(p.stdout);(report/f'{index}-{arm}.stderr').write_text(p.stderr)
 receipt['runs'].append({'index':index,'arm':arm,'exit_code':p.returncode})
 (report/'receipt.json').write_text(json.dumps(receipt,indent=2))
 if p.returncode:print(p.stderr[-6000:]+p.stdout[-4000:],flush=True);raise SystemExit(p.returncode)
 results=[line for line in p.stdout.splitlines() if line.startswith('result\t')]
 assert len(results)==20, len(results)
 rows=[line.split('\t') for line in p.stdout.splitlines() if line.startswith('sample\tnbits_strided')]
 assert rows and all((int(row[4])>0) == (arm=='head') for row in rows), 'workspace capacities do not identify the intended version'
 assert len([line for line in p.stdout.splitlines() if line.startswith('sample\t')])==100
 if expected is None:expected=results
 else:assert results==expected,'output digests or cache footprints differ'
receipt['completed']=True
(report/'receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps({'stage':'complete','directory':str(report)}),flush=True)
