import os,sys,json,hashlib,subprocess,shutil
from pathlib import Path
validation=json.loads(Path('/tmp/nxrt-loan-policy-smoke.json').read_text())
assert len(validation)==3 and all(item['exit_code']==0 for item in validation), 'strict lint and release smoke must pass before formal measurement'
assert sum(line.startswith('sample\t') for line in validation[-1]['output'].splitlines())==12
assert sum(line.startswith('sample\t') for line in validation[1]['output'].splitlines())==27
root=Path('/tmp/nxrt-control-flow-weight-sharing')
report=Path('/tmp/nxrt-session-lane-policy-probe');report.mkdir(exist_ok=True)
fd=int(os.environ['NXRT_VALIDATION_LOCK_FD']);assert os.fstat(fd).st_ino==344052582
sdk='/Users/justinc/Documents/GitHub/onnx-genai/target/debug/build/onnx-genai-ort-sys-14a8134a15d047e2/out/ort-prebuilt/lib'
os.environ.update(CARGO_TARGET_DIR='/tmp/nxrt-ci-triage-target',CARGO_PROFILE_RELEASE_DEBUG='0',CARGO_PROFILE_BENCH_DEBUG='0',CARGO_INCREMENTAL='0',CARGO_NET_OFFLINE='true',NXRT_ORT_LIB_DIR=sdk,ONNX_GENAI_ORT_LIB=sdk+'/libonnxruntime.1.32.0.dylib',RAYON_NUM_THREADS='1',ONNX_GENAI_CPU_DECODE_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
os.environ['PATH']='/opt/homebrew/Caskroom/miniconda/base/bin:'+os.environ['PATH']
def command(cmd):return subprocess.run(cmd,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,pass_fds=(fd,))
def save(): (report/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
paths=['crates/onnx-runtime-session/benches/workspace_loan.rs','crates/onnx-runtime-session/benches/README.md','crates/onnx-runtime-session/Cargo.toml','crates/onnx-runtime-ep-cpu/benches/common/mod.rs','Cargo.lock']
allowed={'Cargo.lock','crates/onnx-runtime-session/Cargo.toml','scripts/ort_ab/test_gate_conformance.py','crates/onnx-runtime-session/benches/workspace_loan.rs','crates/onnx-runtime-session/benches/README.md'}
changed=set(command(['git','diff','--name-only']).stdout.splitlines()) | set(command(['git','ls-files','--others','--exclude-standard']).stdout.splitlines())
assert changed <= allowed, ('unrecorded source changes',sorted(changed-allowed))
receipt={'protocol':'session_lane_policy','base':command(['git','rev-parse','HEAD']).stdout.strip(),'scope':'same owned-input CPU Session alternates pinned and returned lane retention policies; both time run+output drop; no pressure, no device graph','source_sha256':{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths},'runs':[]}
(report/'reconstruct-tracked.patch').write_text(command(['git','diff','--binary']).stdout)
for path in ['crates/onnx-runtime-session/benches/workspace_loan.rs','crates/onnx-runtime-session/benches/README.md']:
 p=report/'source'/path;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/path,p)
# Invalidate only used workspace library checksums, under the cooperating lock.
packages=['onnx-runtime-ep-api','onnx-runtime-ep-cpu','onnx-runtime-session','onnx-runtime-memory-api','onnx-runtime-memory-governor','onnx-runtime-memory','onnx-runtime-ir','onnx-runtime-loader','onnx-runtime-optimizer','onnx-runtime-shape-inference','onnx-genai-runtime-config','onnx-runtime-tracer','onnx-runtime-hostmon','onnx-genai-ort-sys','onnx-runtime-virtual-memory','onnx-runtime-cuda-memory','onnx-runtime-quantization','onnx-runtime-ort-testkit']
invalidated=[]
for package in packages:
 for directory in Path('/tmp/nxrt-ci-triage-target/release/.fingerprint').glob(package+'-*'):
  checksum=directory/('lib-'+package.replace('-','_'))
  if checksum.is_file(): checksum.unlink();invalidated.append(str(checksum))
receipt['invalidated_checksums']=invalidated;save()
cmd=['cargo','build','--release','-p','onnx-runtime-session','--bench','workspace_loan','--message-format=json']
print({'stage':'build','command':cmd},flush=True)
p=command(cmd);(report/'build.jsonl').write_text(p.stdout);(report/'build.stderr').write_text(p.stderr)
receipt['build']={'command':cmd,'exit_code':p.returncode};save()
if p.returncode:print(p.stderr[-8000:]+p.stdout[-4000:],flush=True);sys.exit(p.returncode)
artifacts=[json.loads(line) for line in p.stdout.splitlines() if line.startswith('{')]
for name in ['onnx_runtime_ep_api','onnx_runtime_ep_cpu','onnx_runtime_session','onnx_runtime_memory_governor']:
 matches=[a for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')==name]
 assert len(matches)==1 and not matches[0]['fresh'],(name,matches)
executables=[a['executable'] for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')=='workspace_loan' and a.get('executable')]
assert len(executables)==1
binary=report/'probe-bin';shutil.copy2(executables[0],binary);receipt['binary_sha256']=hashlib.sha256(binary.read_bytes()).hexdigest();save()
p=command([str(binary),'--smoke','--session-policy']);(report/'smoke.tsv').write_text(p.stdout);(report/'smoke.stderr').write_text(p.stderr)
receipt['smoke_exit_code']=p.returncode;save()
if p.returncode:print(p.stderr[-6000:]+p.stdout[-4000:],flush=True);sys.exit(p.returncode)
assert sum(line.startswith('sample\t') for line in p.stdout.splitlines())==12
for index,rotation in enumerate([0,1,1,0,1,0,0,1]):
 print({'stage':'measure','process':index,'rotation':rotation},flush=True)
 before=command(['/bin/ps','-axo','pid,ppid,time,comm']);assert before.returncode==0,before.stderr
 (report/f'{index}-host-before.txt').write_text(before.stdout)
 p=command([str(binary),'--session-policy',f'--rotation={rotation}'])
 (report/f'{index}.tsv').write_text(p.stdout);(report/f'{index}.stderr').write_text(p.stderr)
 after=command(['/bin/ps','-axo','pid,ppid,time,comm']);assert after.returncode==0,after.stderr
 (report/f'{index}-host-after.txt').write_text(after.stdout)
 receipt['runs'].append({'index':index,'rotation':rotation,'exit_code':p.returncode});save()
 if p.returncode:print(p.stderr[-6000:]+p.stdout[-4000:],flush=True);sys.exit(p.returncode)
 assert sum(line.startswith('sample\t') for line in p.stdout.splitlines())==60
 assert sum(line.startswith('issuer\t') for line in p.stdout.splitlines())==40
for path,h in receipt['source_sha256'].items():assert hashlib.sha256((root/path).read_bytes()).hexdigest()==h,path
receipt['completed']=True;save();print({'stage':'complete','directory':str(report)},flush=True)
