import os,fcntl,subprocess,sys,json
p='/tmp/onnx-genai-hostlock-darwin.flock'
expected=json.load(open('/tmp/onnx-genai-hostlock-darwin.generation.json'))['inode']
with open(p,'r+') as f:
 assert os.fstat(f.fileno()).st_ino==expected==os.stat(p).st_ino
 print(json.dumps({'status':'queued','pid':os.getpid(),'inode':expected}),flush=True)
 fcntl.flock(f,fcntl.LOCK_EX)
 assert os.fstat(f.fileno()).st_ino==expected==os.stat(p).st_ino
 os.utime(p,None)
 print(json.dumps({'status':'acquired','pid':os.getpid(),'inode':expected,'command':sys.argv[1:]}),flush=True)
 env=os.environ.copy();env['NXRT_VALIDATION_LOCK_FD']=str(f.fileno())
 raise SystemExit(subprocess.run(sys.argv[1:],env=env,pass_fds=(f.fileno(),)).returncode)
