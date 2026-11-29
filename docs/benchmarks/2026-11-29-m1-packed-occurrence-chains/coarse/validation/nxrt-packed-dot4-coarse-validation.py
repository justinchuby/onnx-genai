exec(open('/tmp/nxrt-input-presence-validation.py').read().split('\ncommands=[')[0])
import hashlib,re
root=Path('/tmp/nxrt-control-flow-weight-sharing');os.chdir(root);fd=int(os.environ['NXRT_VALIDATION_LOCK_FD'])
paths=subprocess.check_output(['git','diff','--name-only','f7071d982d7193725066d5002474dd2d790e14e5','a0e9e1835f23a35047aedc72d5a740dbb9bef474','--','crates'],text=True).splitlines();assert len(paths)==7,paths
frozen={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
base=['--locked','--offline','-p','onnx-runtime-ep-cpu'];groups=[('kernels::ordered_dot::tests::',['four_rows_preserve_each_scalar_chain_across_blocks_and_read_aliases','four_rows_keep_separate_multiply_add_and_nonfinite_contract']),('kernels::grouped_matmul::packed::',['repeated_occurrence_tiles_and_tails_preserve_scalar_bits_for_every_format','one_retained_packed_workspace_has_no_warm_issuer_callbacks_and_trims_exactly']),('kernels::routed_moe::',['repeated_packed_rank_uses_four_chains_and_scalar_tail_for_every_format','retained_tile_lane_has_no_warm_issuer_callbacks_and_trims_exactly'])]
commands=[(['cargo','fmt','--all','--','--check'],None)]
for group,names in groups:
 commands.extend([(['cargo','test',*base,'--lib',group,'--','--list'],names),(['cargo','test',*base,'--lib',group,'--','--test-threads=1'],names)])
commands.append((['cargo','clippy',*base,'--all-targets','--','-D','warnings'],None));rows=[]
for i,(cmd,names) in enumerate(commands):
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in frozen.items())
 log=Path(f'/tmp/nxrt-packed-dot4-coarse-{i}.log');print(cmd,flush=True)
 with log.open('w') as stream:out=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,pass_fds=(fd,))
 text=log.read_text();rows.append(dict(command=cmd,exit_code=out.returncode,log=str(log),source_sha256=frozen));Path('/tmp/nxrt-packed-dot4-coarse-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
 print(text[-5000:] if out.returncode else '\n'.join(line for line in text.splitlines() if line.startswith(('running ','test result:'))),flush=True)
 if out.returncode:raise SystemExit(out.returncode)
 if names:
  for name in names:
   if '--list' in cmd:assert any(line.endswith('::'+name+': test') for line in text.splitlines()),name
   else:assert any(line.startswith('test ') and line.endswith('::'+name+' ... ok') for line in text.splitlines()),name
  if '--list' not in cmd:
   matches=re.findall(r'test result: ok\. (\d+) passed; 0 failed; (\d+) ignored',text);assert len(matches)==1 and int(matches[0][0])>0
