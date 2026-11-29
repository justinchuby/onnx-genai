import os,subprocess,json
from pathlib import Path
sdk='/Users/justinc/Documents/GitHub/onnx-genai/target/debug/build/onnx-genai-ort-sys-14a8134a15d047e2/out/ort-prebuilt/lib'
os.environ.update(CARGO_TARGET_DIR='/tmp/nxrt-ci-triage-target',CARGO_PROFILE_DEV_DEBUG='0',CARGO_PROFILE_TEST_DEBUG='0',CARGO_INCREMENTAL='0',NXRT_ORT_LIB_DIR=sdk,ONNX_GENAI_ORT_LIB=sdk+'/libonnxruntime.1.32.0.dylib',NXRT_REQUIRE_ORT_TESTS='1')
os.environ['NXRT_CPU_PLUGIN_PATH']='/tmp/nxrt-ci-triage-target/debug/libonnx_runtime_ep_cpu_plugin.dylib'
os.environ['CARGO_NET_OFFLINE']='true'
os.environ['PATH']='/opt/homebrew/Caskroom/miniconda/base/bin:'+os.environ['PATH']
os.environ['NXRT_SHARED_MOCK_PLUGIN_PATH']='/tmp/nxrt-ci-triage-target/debug/libonnx_runtime_ep_shared_mock_plugin.dylib'
# Cargo may reuse a package fingerprint across worktrees sharing a target.
# Invalidate only the CPU crate's tiny fingerprint checksums, never binaries
# or dependency caches, so validation links the current library variants.
assert os.environ.get('NXRT_VALIDATION_LOCK_FD'), 'run through nxrt-serial-runner.py before invalidating CPU metadata'
assert os.fstat(int(os.environ['NXRT_VALIDATION_LOCK_FD'])).st_ino==344052582
invalidated=[]
for package,stem in [('onnx-runtime-ep-api','onnx_runtime_ep_api'),('onnx-runtime-ep-cpu','onnx_runtime_ep_cpu')]:
 for directory in Path('/tmp/nxrt-ci-triage-target/debug/.fingerprint').glob(package+'-*'):
  for name in ['lib-'+stem,'test-lib-'+stem]:
   checksum=directory/name
   if checksum.is_file():
    checksum.unlink();invalidated.append(str(checksum))
print({'invalidated_api_cpu_fingerprints':len(invalidated)},flush=True)
os.environ.update(RAYON_NUM_THREADS='1',ONNX_GENAI_CPU_DECODE_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CARGO_PROFILE_RELEASE_DEBUG='0',CARGO_PROFILE_BENCH_DEBUG='0')
commands=[
 ['python3','scripts/ort_ab/test_gate_conformance.py'],
 ['python3','.github/scripts/verify_documented_env_vars.py'],
 ['cargo','clippy','-q','-p','onnx-runtime-session','--bench','workspace_loan','--','-D','warnings'],
 ['cargo','bench','-q','-p','onnx-runtime-session','--bench','workspace_loan','--','--smoke'],
 ['cargo','bench','-q','-p','onnx-runtime-session','--bench','workspace_loan','--','--smoke','--session-policy'],
]
r=[]
for cmd in commands:
 print(cmd,flush=True)
 p=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,pass_fds=(int(os.environ['NXRT_VALIDATION_LOCK_FD']),))
 print(p.stdout if p.returncode else "\n".join(l for l in p.stdout.splitlines() if any(k in l for k in ["running ","test result:","status", "error:"])),flush=True);r.append({'command':cmd,'exit_code':p.returncode,'output':p.stdout});Path('/tmp/nxrt-loan-rebased-validation.json').write_text(json.dumps(r,indent=2))
 if p.returncode:raise SystemExit(p.returncode)
 if 'test' in cmd:
  import re
  selected=re.findall(r'test result: ok\. ([0-9]+) passed',p.stdout)
  assert selected and all(int(count)>0 for count in selected), 'every selected test binary must execute passing cases'
