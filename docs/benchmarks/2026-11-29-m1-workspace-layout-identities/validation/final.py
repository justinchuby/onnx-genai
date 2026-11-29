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

commands=[['cargo','fmt','--all','--','--check'],['python3','scripts/ort_ab/test_gate_conformance.py'],['cargo','test','--locked','--offline','-p','onnx-runtime-ep-api','--lib','--','--test-threads=1'],['cargo','clippy','--locked','--offline','-p','onnx-runtime-ep-api','--all-targets','--','-D','warnings'],['cargo','clippy','--locked','--offline','-p','onnx-runtime-session','--bench','workspace_loan','--','-D','warnings']]
r=[]
for cmd in commands:
 p=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,pass_fds=(int(os.environ['NXRT_VALIDATION_LOCK_FD']),))
 r.append({'command':cmd,'exit_code':p.returncode,'output':p.stdout});Path('/tmp/nxrt-layout-final.json').write_text(json.dumps(r,indent=2))
 print(p.stdout[-5000:] if p.returncode else '\n'.join(l for l in p.stdout.splitlines() if 'test result:' in l or 'Ran ' in l or l=='OK'),flush=True)
 if p.returncode:raise SystemExit(p.returncode)
 if cmd[1]=='test':
  assert 'test workspace::tests::constructor_matches_standard_extend_for_empty_padding_and_alignment ... ok' in p.stdout
  assert 'test workspace::tests::constructor_preserves_capacity_boundary_and_first_overflow_region ... ok' in p.stdout
  assert '143 passed; 0 failed; 0 ignored' in p.stdout
