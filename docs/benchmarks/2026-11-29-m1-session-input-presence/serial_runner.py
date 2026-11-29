import os,fcntl,subprocess,sys,json
p='/tmp/onnx-genai-hostlock-darwin.flock'
with open(p,'r+') as f:
 assert os.fstat(f.fileno()).st_ino==344052582
 print(json.dumps({'status':'queued','pid':os.getpid()}),flush=True)
 fcntl.flock(f,fcntl.LOCK_EX)
 assert os.fstat(f.fileno()).st_ino==os.stat(p).st_ino
 print(json.dumps({'status':'acquired','pid':os.getpid(),'command':sys.argv[1:]}),flush=True)
 env=os.environ.copy();env['NXRT_VALIDATION_LOCK_FD']=str(f.fileno())
 raise SystemExit(subprocess.run(sys.argv[1:],env=env,pass_fds=(f.fileno(),)).returncode)
