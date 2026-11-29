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
commands=[
 ['cargo','test','-q','-p','onnx-runtime-ep-cpu','--lib','task_runtime::'],
 ['cargo','test','-q','-p','onnx-runtime-ep-cpu','--lib','scoped_scratch::'],
 ['cargo','test','-q','-p','onnx-runtime-ep-cpu','--lib','scratch_slots_cover_dispatch'],
 ['cargo','test','-q','-p','onnx-runtime-ep-cpu','--lib','matmul_nbits'],
 ['cargo','test','-q','-p','onnx-runtime-ep-cpu','--test','nbits_input_workspace'],
 ['cargo','test','-q','-p','onnx-runtime-session','--features','mlas','--lib','nbits_shape_variants_share_one_reference_pack'],
 ['cargo','clippy','-q','-p','onnx-runtime-ep-cpu','--all-targets','--','-D','warnings'],
]
r=[]
for cmd in commands:
 print(cmd,flush=True)
 p=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,pass_fds=(int(os.environ['NXRT_VALIDATION_LOCK_FD']),))
 print(p.stdout if p.returncode else "\n".join(l for l in p.stdout.splitlines() if any(k in l for k in ["running ","test result:","status", "error:"])),flush=True);r.append({'command':cmd,'exit_code':p.returncode,'output':p.stdout});Path('/tmp/nxrt-worker-scratch-focused.json').write_text(json.dumps(r,indent=2))
 if p.returncode:raise SystemExit(p.returncode)
 if 'test' in cmd:
  import re
  assert re.search(r'test result: ok\. [1-9][0-9]* passed',p.stdout), 'test filter selected no passing cases'
