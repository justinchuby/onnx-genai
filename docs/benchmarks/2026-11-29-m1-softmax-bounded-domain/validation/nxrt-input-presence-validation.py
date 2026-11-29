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

commands=[['cargo','fmt','--all','--','--check'],['cargo','clippy','--locked','--offline','-p','onnx-runtime-session','--all-targets','--','-D','warnings'],['cargo','test','--locked','--offline','-p','onnx-runtime-session','--lib','--','--test-threads=1'],['cargo','test','--locked','--offline','-p','onnx-runtime-session','--test','linear_overlay_defaults','--','--test-threads=1'],['cargo','test','--locked','--offline','-p','onnx-runtime-session','--test','control_flow','--','--test-threads=1']]
r=[]
for index,cmd in enumerate(commands):
 print(cmd,flush=True)
 log=Path(f'/tmp/nxrt-input-presence-{index}.log')
 with log.open('w') as stream:p=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,pass_fds=(int(os.environ['NXRT_VALIDATION_LOCK_FD']),))
 output=log.read_text();r.append({'command':cmd,'exit_code':p.returncode,'output':output});Path('/tmp/nxrt-input-presence-validation.json').write_text(json.dumps(r,indent=2))
 print(output[-5000:] if p.returncode else '\n'.join(l for l in output.splitlines() if 'test result:' in l),flush=True)
 if p.returncode:raise SystemExit(p.returncode)
 if cmd[1]=='test':
  import re
  counts=re.findall(r'test result: ok\. (\d+) passed;',output);assert counts and all(int(c)>0 for c in counts)
  if '--lib' in cmd:
   for name in ['membership_resolves_unsorted_ids_without_reordering_inputs','rejection_keeps_original_argument_order_and_value_identity','sparse_retries_reuse_peak_storage_without_stale_membership']:
    assert f'test executor::input_presence::tests::{name} ... ok' in output,name
