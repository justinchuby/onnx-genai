import os,json,hashlib,subprocess,shutil,sys
from pathlib import Path
fd=int(os.environ['NXRT_VALIDATION_LOCK_FD']);assert os.fstat(fd).st_ino==344052582
for path,count in [('/tmp/nxrt-input-presence-validation.json',5)]:
 rows=json.loads(Path(path).read_text());assert len(rows)==count and all(r['exit_code']==0 for r in rows),path
sdk=Path('/Users/justinc/Documents/GitHub/onnx-genai/target/debug/build/onnx-genai-ort-sys-14a8134a15d047e2/out/ort-prebuilt/lib')
os.environ.update(CARGO_TARGET_DIR='/tmp/nxrt-ci-triage-target',CARGO_PROFILE_RELEASE_DEBUG='0',CARGO_PROFILE_BENCH_DEBUG='0',CARGO_INCREMENTAL='0',CARGO_NET_OFFLINE='true',NXRT_ORT_LIB_DIR=str(sdk),ONNX_GENAI_ORT_LIB=str(sdk/'libonnxruntime.1.32.0.dylib'),RAYON_NUM_THREADS='1',ONNX_GENAI_CPU_DECODE_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
os.environ['PATH']='/opt/homebrew/Caskroom/miniconda/base/bin:'+os.environ['PATH']
roots={'baseline':Path('/tmp/nxrt-input-presence-parent'),'candidate':Path('/tmp/nxrt-control-flow-weight-sharing')}
report=Path('/tmp/nxrt-input-presence-study');report.mkdir(exist_ok=False)
base='5ef40251779efd7569c02896821b5eee7d081759'
paths=['crates/onnx-runtime-session/'+p for p in ['src/executor/mod.rs','src/executor/state.rs','src/executor/build.rs','src/executor/bindings.rs','src/executor/run.rs','src/executor/initializer_defaults.rs','benches/workspace_loan.rs','benches/README.md','tests/linear_overlay_defaults.rs']] + ['Cargo.lock']
extra='crates/onnx-runtime-session/src/executor/input_presence.rs'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command(cmd,root):return subprocess.run(cmd,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,pass_fds=(fd,))
def checked(cmd,root):
 p=command(cmd,root);assert p.returncode==0,(cmd,p.stderr);return p.stdout
frozen={}
for arm,root in roots.items():
 assert checked(['git','rev-parse','HEAD'],root).strip()==base
 changes=set(checked(['git','diff','--name-only'],root).splitlines())
 if arm=='baseline':
  assert changes <= {'crates/onnx-runtime-session/benches/workspace_loan.rs','crates/onnx-runtime-session/benches/README.md'},'baseline may change only the common harness'
  for path in paths:
   if '/benches/' not in path:assert (root/path).read_bytes()==subprocess.check_output(['git','show',base+':'+path],cwd=root),('baseline production/source drift',path)
 untracked=set(checked(['git','ls-files','--others','--exclude-standard'],root).splitlines());assert changes<=set(paths) and untracked<=({extra} if arm=='candidate' else set()),(changes,untracked)
 frozen[arm]={'patch':checked(['git','diff','--binary'],root),'source_sha256':{p:sha(root/p) for p in paths+([extra] if arm=='candidate' else [])}}
for p in ['Cargo.lock','crates/onnx-runtime-session/benches/workspace_loan.rs','crates/onnx-runtime-session/benches/README.md']:assert frozen['baseline']['source_sha256'][p]==frozen['candidate']['source_sha256'][p],p
receipt={'base':base,'protocol':Path('/tmp/nxrt-input-presence-protocol.txt').read_text(),'sources':frozen,'builds':{},'runs':[],'comparison_valid':False,'rustc':checked(['rustc','-Vv'],roots['candidate']),'host':checked(['uname','-a'],roots['candidate']),'sdk_sha256':sha(sdk/'libonnxruntime.1.32.0.dylib')}
receipt['configuration_sha256']={p:sha(Path(p)) for p in [__file__,'/tmp/nxrt-input-presence-protocol.txt','/tmp/nxrt-analyze-input-presence.py','/tmp/nxrt-serial-runner.py']}
def save(): (report/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
def stable():
 assert all(sha(Path(p))==h for p,h in receipt['configuration_sha256'].items()),'measurement configuration changed'
 for arm,root in roots.items():
  assert checked(['git','rev-parse','HEAD'],root).strip()==base
  assert checked(['git','diff','--binary'],root)==frozen[arm]['patch'],arm
  assert all(sha(root/p)==h for p,h in frozen[arm]['source_sha256'].items()),arm
save()
packages=['onnx-runtime-ep-api','onnx-runtime-ep-cpu','onnx-runtime-session','onnx-runtime-memory-api','onnx-runtime-memory-governor','onnx-runtime-memory','onnx-runtime-ir','onnx-runtime-loader','onnx-runtime-optimizer','onnx-runtime-shape-inference','onnx-genai-runtime-config','onnx-runtime-tracer','onnx-runtime-hostmon','onnx-genai-ort-sys','onnx-runtime-virtual-memory','onnx-runtime-cuda-memory','onnx-runtime-quantization','onnx-runtime-ort-testkit']
for arm,root in roots.items():
 stable();out=report/arm;out.mkdir();(out/'reconstruct.patch').write_text(frozen[arm]['patch'])
 for path in frozen[arm]['source_sha256']:
  dest=out/'source'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/path,dest)
 invalidated=[]
 for package in packages:
  for directory in Path('/tmp/nxrt-ci-triage-target/release/.fingerprint').glob(package+'-*'):
   checksum=directory/('lib-'+package.replace('-','_'))
   if checksum.is_file():checksum.unlink();invalidated.append(str(checksum))
 for directory in Path('/tmp/nxrt-ci-triage-target/release/.fingerprint').glob('onnx-runtime-session-*'):
  checksum=directory/'test-bench-workspace_loan'
  if checksum.is_file():checksum.unlink();invalidated.append(str(checksum))
 cmd=['cargo','build','--locked','--offline','--release','-p','onnx-runtime-session','--bench','workspace_loan','--message-format=json']
 print({'stage':'build','arm':arm},flush=True);p=command(cmd,root)
 (out/'build.jsonl').write_text(p.stdout);(out/'build.stderr').write_text(p.stderr)
 receipt['builds'][arm]={'command':cmd,'exit_code':p.returncode,'invalidated_checksums':invalidated};save()
 if p.returncode:print(p.stderr[-8000:]+p.stdout[-4000:],flush=True);sys.exit(p.returncode)
 artifacts=[json.loads(line) for line in p.stdout.splitlines() if line.startswith('{')]
 for name in ['onnx_runtime_ep_api','onnx_runtime_ep_cpu','onnx_runtime_session','onnx_runtime_memory_governor']:
  matches=[a for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')==name];assert len(matches)==1 and not matches[0]['fresh'],(name,matches)
  crate=root/'crates'/name.replace('_','-');assert Path(matches[0]['manifest_path']).resolve()==(crate/'Cargo.toml').resolve(),(name,'manifest source mismatch')
  assert Path(matches[0]['target']['src_path']).resolve()==(crate/'src/lib.rs').resolve(),(name,'library source mismatch')
 bench=[a for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')=='workspace_loan' and a.get('executable')];assert len(bench)==1 and bench[0]['fresh'] is False,'benchmark itself must be rebuilt, not only its library'
 assert Path(bench[0]['target']['src_path']).resolve()==(root/'crates/onnx-runtime-session/benches/workspace_loan.rs').resolve()
 bins=[a['executable'] for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')=='workspace_loan' and a.get('executable')];assert len(bins)==1
 binary=out/'probe-bin';shutil.copy2(bins[0],binary);receipt['builds'][arm]['binary_sha256']=sha(binary);save()
 if arm=='candidate':assert receipt['builds']['candidate']['binary_sha256']!=receipt['builds']['baseline']['binary_sha256'],'input-presence implementation change must materialize in different executable bytes'
 for mode,args,count in [('default',[],27),('input',['--input-presence'],28)]:
  p=command([str(binary),'--smoke',*args],root);(out/f'smoke-{mode}.tsv').write_text(p.stdout);(out/f'smoke-{mode}.stderr').write_text(p.stderr)
  receipt['builds'][arm][f'smoke_{mode}_exit_code']=p.returncode;save()
  if p.returncode:print(p.stderr[-6000:]+p.stdout[-4000:],flush=True);sys.exit(p.returncode)
  assert sum(l.startswith('sample\t') for l in p.stdout.splitlines())==count
 stable()
for index,(arm,rotation) in enumerate(zip(['baseline','candidate','candidate','baseline','candidate','baseline','baseline','candidate'],[0,0,1,1,0,0,1,1])):
 for mode,args,count,issuers in [('default',[],135,85),('input',['--input-presence'],140,70)]:
  stable();binary=report/arm/'probe-bin';assert sha(binary)==receipt['builds'][arm]['binary_sha256']
  stem=f'{index}-{arm}-{mode}';print({'stage':'measure','arm':arm,'index':index,'mode':mode,'rotation':rotation},flush=True)
  (report/f'{stem}-before.txt').write_text(checked(['/bin/ps','-axo','pid,ppid,time,comm'],roots[arm]))
  p=command([str(binary),f'--rotation={rotation}',*args],roots[arm]);(report/f'{stem}.tsv').write_text(p.stdout);(report/f'{stem}.stderr').write_text(p.stderr)
  (report/f'{stem}-after.txt').write_text(checked(['/bin/ps','-axo','pid,ppid,time,comm'],roots[arm]))
  receipt['runs'].append({'index':index,'arm':arm,'rotation':rotation,'mode':mode,'stem':stem,'exit_code':p.returncode});save()
  if p.returncode:print(p.stderr[-6000:]+p.stdout[-4000:],flush=True);sys.exit(p.returncode)
  assert sum(l.startswith('sample\t') for l in p.stdout.splitlines())==count
  assert sum(l.startswith('issuer\t') for l in p.stdout.splitlines())==issuers
stable();receipt['completed']=True;receipt['comparison_valid']=True;save();print({'stage':'complete','directory':str(report)},flush=True)
