import os,json,hashlib,subprocess,shutil,sys
from pathlib import Path
fd=int(os.environ['NXRT_VALIDATION_LOCK_FD']);assert os.fstat(fd).st_ino==344052582
for key in list(os.environ):
 if (key.startswith(('ONNX_GENAI_','NXRT_')) and key != 'NXRT_VALIDATION_LOCK_FD') or key in ['RUSTFLAGS','RUSTDOCFLAGS','CARGO_ENCODED_RUSTFLAGS','CARGO_BUILD_TARGET']:os.environ.pop(key)
sdk=Path('/Users/justinc/Documents/GitHub/onnx-genai/target/debug/build/onnx-genai-ort-sys-14a8134a15d047e2/out/ort-prebuilt/lib')
os.environ.update(CARGO_TARGET_DIR='/tmp/nxrt-ci-triage-target',CARGO_PROFILE_RELEASE_DEBUG='0',CARGO_PROFILE_BENCH_DEBUG='0',CARGO_INCREMENTAL='0',CARGO_NET_OFFLINE='true',NXRT_ORT_LIB_DIR=str(sdk),ONNX_GENAI_ORT_LIB=str(sdk/'libonnxruntime.1.32.0.dylib'),RAYON_NUM_THREADS='1',ONNX_GENAI_CPU_DECODE_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',ONNX_GENAI_WEIGHT_OFFLOAD='1',ONNX_GENAI_WEIGHT_OFFLOAD_PREFETCH='0',ONNX_GENAI_WEIGHT_OFFLOAD_HOST_BYTES='0')
os.environ['PATH']='/opt/homebrew/Caskroom/miniconda/base/bin:'+os.environ['PATH']
roots={'baseline':Path('/tmp/nxrt-qmoe-owned-refill-parent'),'candidate':Path('/tmp/nxrt-control-flow-weight-sharing')}
refs={'baseline':'9a12f4bb11706cd64175f12adbd2d36232fb44da','candidate':'d634a96fe392776053fae683686267f08440c6bb'}
harness=['crates/onnx-runtime-session/benches/'+p for p in ['workspace_loan.rs','workspace_loan/qmoe_transient.rs','README.md']]
runtime='crates/onnx-runtime-ep-cpu/src/kernels/qmoe.rs'
fixtures=['crates/onnx-runtime-ep-cpu/tests/fixtures/qmoe_weight_offload/'+p for p in ['model.onnx.textproto','weights.bin','generate.py']]
report=Path('/tmp/nxrt-qmoe-owned-refill-study');report.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command(cmd,root):return subprocess.run(cmd,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,pass_fds=(fd,))
def checked(cmd,root):
 p=command(cmd,root);assert p.returncode==0,(cmd,p.stderr);return p.stdout
frozen={}
for arm,root in roots.items():
 assert checked(['git','rev-parse','HEAD'],root).strip()==refs[arm]
 changes=set(checked(['git','diff','--name-only'],root).splitlines());untracked=set(checked(['git','ls-files','--others','--exclude-standard'],root).splitlines())
 assert not changes and not untracked,(arm,changes,untracked)
 assert (root/runtime).read_bytes()==subprocess.check_output(['git','show',refs[arm]+':'+runtime],cwd=root)
 paths=[*harness,runtime,'Cargo.lock',*fixtures]
 if arm=='candidate':paths.append('crates/onnx-runtime-ep-cpu/tests/qmoe_transient_allocations.rs')
 frozen[arm]={'patch':checked(['git','diff','--binary'],root),'source_sha256':{p:sha(root/p) for p in paths}}
 for path in paths:
  dest=report/arm/'source'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/path,dest)
 (report/arm/'reconstruct.patch').write_text(frozen[arm]['patch'])
for path in [*harness,'Cargo.lock',*fixtures]:assert frozen['baseline']['source_sha256'][path]==frozen['candidate']['source_sha256'][path],path
assert set(checked(['git','diff','--name-only',refs['baseline'],refs['candidate']],roots['candidate']).splitlines())=={runtime,'docs/memory/MEMORY_CLEANUP_PLAN.md','crates/onnx-runtime-ep-cpu/tests/qmoe_transient_allocations.rs'}
configs=[__file__,'/tmp/nxrt-qmoe-owned-refill-protocol.txt','/tmp/nxrt-analyze-qmoe-window.py','/tmp/nxrt-serial-runner.py']
r={'refs':refs,'protocol':Path(configs[1]).read_text(),'configuration_sha256':{p:sha(Path(p)) for p in configs},'sources':frozen,'builds':{},'runs':[],'comparison_valid':False,'rustc':checked(['rustc','-Vv'],roots['candidate']),'host':checked(['uname','-a'],roots['candidate']),'sdk_sha256':sha(sdk/'libonnxruntime.1.32.0.dylib'),'environment':{key:os.environ[key] for key in ['CARGO_TARGET_DIR','CARGO_PROFILE_RELEASE_DEBUG','CARGO_PROFILE_BENCH_DEBUG','CARGO_INCREMENTAL','CARGO_NET_OFFLINE','NXRT_ORT_LIB_DIR','ONNX_GENAI_ORT_LIB','RAYON_NUM_THREADS','ONNX_GENAI_CPU_DECODE_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','ONNX_GENAI_WEIGHT_OFFLOAD','ONNX_GENAI_WEIGHT_OFFLOAD_PREFETCH','ONNX_GENAI_WEIGHT_OFFLOAD_HOST_BYTES']}}
def save():(report/'receipt.json').write_text(json.dumps(r,indent=2)+'\n')
def stable():
 assert all(sha(Path(p))==h for p,h in r['configuration_sha256'].items())
 for arm,root in roots.items():
  assert checked(['git','rev-parse','HEAD'],root).strip()==refs[arm]
  assert checked(['git','diff','--binary'],root)==frozen[arm]['patch']
  assert all(sha(root/p)==h for p,h in frozen[arm]['source_sha256'].items())
def snapshot():
 lines=checked(['/bin/ps','-axo','pid,ppid,time,comm'],roots['candidate']).splitlines();out=[lines[0]]
 for line in lines[1:]:
  parts=line.split(None,3)
  if len(parts)!=4:continue
  pid,ppid,cpu,name=parts
  known=any(s in name.lower() for s in ['cargo','rustc','/target/','/nxrt-','/onnx','llama','probe-bin'])
  out.append('\t'.join([pid,ppid,cpu,Path(name).name if known else '<other>']))
 return '\n'.join(out)+'\n'
packages=['onnx-runtime-ep-api','onnx-runtime-ep-cpu','onnx-runtime-session','onnx-runtime-memory-api','onnx-runtime-memory-governor','onnx-runtime-memory','onnx-runtime-ir','onnx-runtime-loader','onnx-runtime-optimizer','onnx-runtime-shape-inference','onnx-genai-runtime-config','onnx-runtime-tracer','onnx-runtime-hostmon','onnx-genai-ort-sys','onnx-runtime-virtual-memory','onnx-runtime-cuda-memory','onnx-runtime-quantization','onnx-runtime-ort-testkit']
save();oracles={};case_contracts={}
for arm,root in roots.items():
 stable();out=report/arm;invalidated=[]
 for package in packages:
  for directory in Path('/tmp/nxrt-ci-triage-target/release/.fingerprint').glob(package+'-*'):
   checksum=directory/('lib-'+package.replace('-','_'))
   if checksum.is_file():checksum.unlink();invalidated.append(str(checksum))
 for directory in Path('/tmp/nxrt-ci-triage-target/release/.fingerprint').glob('onnx-runtime-session-*'):
  checksum=directory/'test-bench-workspace_loan'
  if checksum.is_file():checksum.unlink();invalidated.append(str(checksum))
 cmd=['cargo','build','--locked','--offline','--release','-p','onnx-runtime-session','--bench','workspace_loan','--message-format=json']
 print({'stage':'build','arm':arm},flush=True);p=command(cmd,root);(out/'build.jsonl').write_text(p.stdout);(out/'build.stderr').write_text(p.stderr)
 r['builds'][arm]={'command':cmd,'exit_code':p.returncode,'invalidated_checksums':invalidated};save()
 if p.returncode:print(p.stderr[-6000:],flush=True);raise SystemExit(p.returncode)
 artifacts=[json.loads(line) for line in p.stdout.splitlines() if line.startswith('{')]
 for name in ['onnx_runtime_ep_api','onnx_runtime_ep_cpu','onnx_runtime_session','onnx_runtime_memory_governor']:
  matches=[a for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')==name];assert len(matches)==1 and matches[0]['fresh'] is False,(name,matches)
  crate=root/'crates'/name.replace('_','-');assert Path(matches[0]['manifest_path']).resolve()==(crate/'Cargo.toml').resolve();assert Path(matches[0]['target']['src_path']).resolve()==(crate/'src/lib.rs').resolve()
 bench=[a for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')=='workspace_loan' and a.get('executable')];assert len(bench)==1 and bench[0]['fresh'] is False
 assert Path(bench[0]['manifest_path']).resolve()==(root/'crates/onnx-runtime-session/Cargo.toml').resolve();assert Path(bench[0]['target']['src_path']).resolve()==(root/harness[0]).resolve()
 binary=out/'probe-bin';shutil.copy2(bench[0]['executable'],binary);r['builds'][arm]['binary_sha256']=sha(binary);save()
 if arm=='candidate':assert r['builds'][arm]['binary_sha256']!=r['builds']['baseline']['binary_sha256']
 for experts in [1,4]:
  p=command([str(binary),'--smoke',f'--qmoe-transient={experts}'],root);(out/f'smoke-e{experts}.tsv').write_text(p.stdout);(out/f'smoke-e{experts}.stderr').write_text(p.stderr)
  r['builds'][arm][f'smoke_e{experts}_exit_code']=p.returncode;save()
  if p.returncode:print(p.stderr[-5000:]+p.stdout[-3000:],flush=True);raise SystemExit(p.returncode)
  assert sum(line.startswith('sample\t') for line in p.stdout.splitlines())==4
  oracle=[line for line in p.stdout.splitlines() if line.startswith('oracle\t')];assert len(oracle)==1
  contract=[line.split('\t')[4:6] for line in p.stdout.splitlines() if line.startswith('case\t')];assert len(contract)==1
  if experts in oracles:assert oracles[experts]==oracle[0] and case_contracts[experts]==contract[0]
  oracles[experts]=oracle[0];case_contracts[experts]=contract[0]
 stable()
for index,(arm,rotation) in enumerate(zip(['baseline','candidate','candidate','baseline','candidate','baseline','baseline','candidate'],[0,0,1,1,0,0,1,1])):
 for experts in ([1,4] if rotation==0 else [4,1]):
  stable();binary=report/arm/'probe-bin';assert sha(binary)==r['builds'][arm]['binary_sha256']
  stem=f'{index}-{arm}-e{experts}';print({'stage':'measure','index':index,'arm':arm,'experts':experts},flush=True)
  (report/f'{stem}-before.txt').write_text(snapshot());p=command([str(binary),f'--qmoe-transient={experts}'],roots[arm]);(report/f'{stem}.tsv').write_text(p.stdout);(report/f'{stem}.stderr').write_text(p.stderr);(report/f'{stem}-after.txt').write_text(snapshot())
  r['runs'].append({'index':index,'arm':arm,'experts':experts,'stem':stem,'exit_code':p.returncode});save()
  if p.returncode:print(p.stderr[-5000:]+p.stdout[-3000:],flush=True);raise SystemExit(p.returncode)
  assert sum(line.startswith('sample\t') for line in p.stdout.splitlines())==20
  assert [line for line in p.stdout.splitlines() if line.startswith('oracle\t')]==[oracles[experts]]
  assert [line.split('\t')[4:6] for line in p.stdout.splitlines() if line.startswith('case\t')]==[case_contracts[experts]]
stable();assert sha(sdk/'libonnxruntime.1.32.0.dylib')==r['sdk_sha256'];assert len(r['runs'])==16;r.update(completed=True,comparison_valid=True);save();print({'stage':'complete','directory':str(report)},flush=True)
