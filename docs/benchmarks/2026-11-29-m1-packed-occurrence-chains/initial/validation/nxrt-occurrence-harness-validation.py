exec(open('/tmp/nxrt-input-presence-validation.py').read().split('\ncommands=[')[0])
import hashlib
root=Path('/tmp/nxrt-control-flow-weight-sharing');os.chdir(root);fd=int(os.environ['NXRT_VALIDATION_LOCK_FD'])
paths=subprocess.check_output(['git','diff','--name-only'],text=True).splitlines()+subprocess.check_output(['git','ls-files','--others','--exclude-standard'],text=True).splitlines();assert len(paths)==7,paths
frozen={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths};rows=[]
commands=[['cargo','fmt','--all','--','--check'],['cargo','clippy','--locked','--offline','-p','onnx-runtime-ep-cpu','--all-targets','--','-D','warnings'],['cargo','test','--locked','--offline','-p','onnx-runtime-ep-cpu','--lib','--no-run','--message-format=json']]
for i,cmd in enumerate(commands):
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in frozen.items());print(cmd,flush=True);log=Path(f'/tmp/nxrt-occurrence-harness-{i}.log')
 with log.open('w') as out:p=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,pass_fds=(fd,))
 text=log.read_text();rows.append(dict(command=cmd,exit_code=p.returncode,log=str(log),source_sha256=frozen));Path('/tmp/nxrt-occurrence-harness-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
 if p.returncode:print(text[-6000:],flush=True);raise SystemExit(p.returncode)
 if cmd[1]=='test':
  artifacts=[json.loads(l) for l in text.splitlines() if l.startswith('{')];matches=[a for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')=='onnx_runtime_ep_cpu' and a.get('executable')];assert len(matches)==1 and matches[0]['fresh'] is False;assert Path(matches[0]['manifest_path']).resolve()==(root/'crates/onnx-runtime-ep-cpu/Cargo.toml').resolve();binary=matches[0]['executable']
for endpoint,name in [('grouped','kernels::grouped_matmul::packed::tests::packed_occurrence_whole_process'),('routed','kernels::routed_moe::packed_tests::packed_occurrence_whole_process')]:
 p=subprocess.run([binary,'--exact',name,'--ignored','--list'],capture_output=True,text=True,pass_fds=(fd,));assert p.returncode==0 and name+': test' in p.stdout
 for case in range(8):
  assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in frozen.items());env=os.environ.copy();env.update(NXRT_OCC_CASE=str(case),NXRT_OCC_FORMAT='0',NXRT_OCC_LAYOUT='0',NXRT_OCC_LOAN='1',NXRT_OCC_CALLS='0');log=Path(f'/tmp/nxrt-occurrence-harness-{endpoint}-{case}.log');print({'endpoint':endpoint,'case':case},flush=True)
  with log.open('w') as out:p=subprocess.run([binary,'--exact',name,'--ignored','--nocapture'],stdout=out,stderr=subprocess.STDOUT,env=env,pass_fds=(fd,))
  text=log.read_text();rows.append(dict(endpoint=endpoint,case=case,exit_code=p.returncode,log=str(log),source_sha256=frozen));Path('/tmp/nxrt-occurrence-harness-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
  if p.returncode:print(text[-6000:],flush=True);raise SystemExit(p.returncode)
  assert f'OCCURRENCE_PROCESS,{endpoint},{case},' in text and 'test result: ok. 1 passed; 0 failed; 0 ignored' in text
print({'stage':'complete','actual_smoke_processes':16},flush=True)
