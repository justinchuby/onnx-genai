import fcntl, os, subprocess, sys
with open('/tmp/onnx-genai-hostlock-darwin.flock', 'r+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print('shared_darwin_lock_inode='+str(os.fstat(lock.fileno()).st_ino), flush=True)
    raise SystemExit(subprocess.call(sys.argv[1:], pass_fds=(lock.fileno(),)))
