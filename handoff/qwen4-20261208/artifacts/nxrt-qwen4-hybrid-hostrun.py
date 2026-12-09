import os,fcntl,stat,subprocess,sys
p='/private/tmp/onnx-genai-hostlock-darwin.flock'
with open(p,'r+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 s=os.fstat(lock.fileno());assert(s.st_dev,s.st_ino,s.st_nlink,s.st_uid,stat.S_IMODE(s.st_mode))==(16777232,366497966,1,501,0o600)
 env=os.environ.copy();sdk=subprocess.check_output(['xcrun','--show-sdk-path'],text=True).strip()
 env.update(SDKROOT=sdk,BINDGEN_EXTRA_CLANG_ARGS='-isysroot '+sdk,CARGO_TARGET_DIR='/private/tmp/nxrt-qwen4-hybrid-target',CARGO_INCREMENTAL='0',CARGO_PROFILE_DEV_DEBUG='0',CARGO_PROFILE_TEST_DEBUG='0',NXRT_ORT_LIB_DIR='/nxrt-deliberately-missing-ort',ONNX_GENAI_ORT_LIB='/nxrt-deliberately-missing-ort/libonnxruntime.dylib',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',RAYON_NUM_THREADS='1',ONNX_GENAI_CPU_DECODE_THREADS='1')
 sys.exit(subprocess.call(sys.argv[1:],env=env))
