exec(open('/tmp/nxrt-input-presence-validation.py').read().split('\ncommands=[')[0])
import hashlib
root=Path('/tmp/nxrt-control-flow-weight-sharing');os.chdir(root);fd=int(os.environ['NXRT_VALIDATION_LOCK_FD'])
p=Path('crates/onnx-runtime-ep-cpu/src/kernels/softmax_neon_bounded_tests.rs');assert p.read_bytes().startswith(Path('/tmp/nxrt-softmax-row-numerical-source.rs').read_bytes()),'numerical core changed while adding diagnostic'
frozen=hashlib.sha256(p.read_bytes()).hexdigest();rows=[]
commands=[['cargo','fmt','--all','--','--check'],['cargo','clippy','--locked','--offline','-p','onnx-runtime-ep-cpu','--lib','--tests','--','-D','warnings']]
for i,cmd in enumerate(commands):
 assert hashlib.sha256(p.read_bytes()).hexdigest()==frozen;log=Path(f'/tmp/nxrt-softmax-process-validation-{i}.log');print(cmd,flush=True)
 with log.open('w') as stream:out=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,pass_fds=(fd,))
 rows.append(dict(command=cmd,exit_code=out.returncode,log=str(log),source_sha256=frozen));Path('/tmp/nxrt-softmax-process-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
 if out.returncode:print(log.read_text()[-5000:],flush=True);raise SystemExit(out.returncode)
assert hashlib.sha256(p.read_bytes()).hexdigest()==frozen
raise SystemExit(subprocess.run(['python3','/tmp/nxrt-softmax-bounded-study.py'],pass_fds=(fd,)).returncode)
