exec(open('/tmp/nxrt-input-presence-validation.py').read().split('\ncommands=[')[0])
import hashlib
root=Path('/tmp/nxrt-control-flow-weight-sharing');os.chdir(root)
paths=['crates/onnx-runtime-ep-cpu/src/kernels/softmax_neon.rs','crates/onnx-runtime-ep-cpu/src/kernels/softmax_neon_bounded_tests.rs'];frozen={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
fd=int(os.environ['NXRT_VALIDATION_LOCK_FD']);name='kernels::softmax::softmax_neon::bounded_tests::'
base=['--locked','--offline','-p','onnx-runtime-ep-cpu']
commands=[['cargo','fmt','--all','--','--check'],['cargo','test',*base,'--lib',name,'--','--list'],['cargo','test',*base,'--lib',name,'--','--test-threads=1'],['cargo','clippy',*base,'--lib','--tests','--','-D','warnings']]
rows=[]
for i,cmd in enumerate(commands):
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in frozen.items())
 log=Path(f'/tmp/nxrt-softmax-row-{i}.log');print(cmd,flush=True)
 with log.open('w') as out:p=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,pass_fds=(fd,))
 output=log.read_text();rows.append(dict(command=cmd,exit_code=p.returncode,log=str(log),source_sha256=frozen));Path('/tmp/nxrt-softmax-row-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
 print(output[-5000:] if p.returncode else '\n'.join(l for l in output.splitlines() if l.startswith(('running ','test result:'))),flush=True)
 if p.returncode:raise SystemExit(p.returncode)
 if cmd[1]=='test':
  if '--list' in cmd:
   for suffix in ['bounded_exp_domain_rejects_repairs_and_preserves_general_bits','bounded_row_candidate_preserves_bits_tails_and_repair_rows']:assert name+suffix+': test' in output
  else:
   assert 'test result: ok. 2 passed; 0 failed; 0 ignored' in output
   for suffix in ['bounded_exp_domain_rejects_repairs_and_preserves_general_bits','bounded_row_candidate_preserves_bits_tails_and_repair_rows']:assert 'test '+name+suffix+' ... ok' in output
