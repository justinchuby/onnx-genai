exec(open('/tmp/nxrt-input-presence-validation.py').read().split('\ncommands=[')[0])
import hashlib
root=Path('/tmp/nxrt-control-flow-weight-sharing');os.chdir(root);fd=int(os.environ['NXRT_VALIDATION_LOCK_FD']);inputs=json.loads(Path('/tmp/nxrt-occurrence-coarse-inputs.json').read_text());assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==inputs['refs']['candidate'];assert not subprocess.check_output(['git','status','--porcelain'],text=True)
paths=subprocess.check_output(['git','diff','--name-only',inputs['refs']['baseline'],inputs['refs']['candidate'],'--','crates'],text=True).splitlines();assert len(paths)==7;frozen={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths};rows=[]
for i,cmd in enumerate([['cargo','fmt','--all','--','--check'],['cargo','clippy','--locked','--offline','-p','onnx-runtime-ep-cpu','--all-targets','--','-D','warnings']]):
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in frozen.items());print(cmd,flush=True);log=Path(f'/tmp/nxrt-occurrence-coarse-preflight-{i}.log')
 with log.open('w') as out:p=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,pass_fds=(fd,))
 rows.append(dict(command=cmd,exit_code=p.returncode,log=str(log),source_sha256=frozen));Path('/tmp/nxrt-occurrence-coarse-preflight.json').write_text(json.dumps(rows,indent=2)+'\n')
 if p.returncode:print(log.read_text()[-5000:],flush=True);raise SystemExit(p.returncode)
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in frozen.items())
raise SystemExit(subprocess.run(['python3','/tmp/nxrt-occurrence-coarse-study.py'],pass_fds=(fd,)).returncode)
