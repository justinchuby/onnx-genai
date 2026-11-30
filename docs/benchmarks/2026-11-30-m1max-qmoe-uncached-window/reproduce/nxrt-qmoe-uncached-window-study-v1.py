import os,json,hashlib,subprocess,shutil,sys
from pathlib import Path
fd=int(os.environ['NXRT_VALIDATION_LOCK_FD']);generation=json.load(open('/tmp/onnx-genai-hostlock-darwin.generation.json'));assert os.fstat(fd).st_ino==generation['inode']==os.stat(generation['path']).st_ino
for key in list(os.environ):
 if (key.startswith(('ONNX_GENAI_','NXRT_')) and key != 'NXRT_VALIDATION_LOCK_FD') or key in ['RUSTFLAGS','RUSTDOCFLAGS','CARGO_ENCODED_RUSTFLAGS','CARGO_BUILD_TARGET']:os.environ.pop(key)
sdk=Path('/Users/justinc/Documents/GitHub/onnx-genai/target/debug/build/onnx-genai-ort-sys-14a8134a15d047e2/out/ort-prebuilt/lib')
os.environ.update(CARGO_TARGET_DIR='/tmp/nxrt-ci-triage-target',CARGO_PROFILE_RELEASE_DEBUG='0',CARGO_PROFILE_BENCH_DEBUG='0',CARGO_INCREMENTAL='0',CARGO_NET_OFFLINE='true',NXRT_ORT_LIB_DIR=str(sdk),ONNX_GENAI_ORT_LIB=str(sdk/'libonnxruntime.1.32.0.dylib'),RAYON_NUM_THREADS='1',ONNX_GENAI_CPU_DECODE_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',ONNX_GENAI_WEIGHT_OFFLOAD='0',ONNX_GENAI_WEIGHT_OFFLOAD_PREFETCH='0',ONNX_GENAI_WEIGHT_OFFLOAD_HOST_BYTES='0')
os.environ['PATH']='/opt/homebrew/Caskroom/miniconda/base/bin:'+os.environ['PATH']
roots={'baseline':Path('/tmp/nxrt-qmoe-uncached-parent'),'candidate':Path('/tmp/nxrt-control-flow-weight-sharing')}
refs={'baseline':'ebc118453b8dff536e7402c3e8972c505ff48056','candidate':'274f39478ae79152994f16337db5a5e0772e8b3d'}
harness=['crates/onnx-runtime-session/benches/'+p for p in ['workspace_loan.rs','workspace_loan/qmoe_transient.rs','README.md']]
runtime='crates/onnx-runtime-ep-cpu/src/kernels/qmoe.rs'
fixtures=['crates/onnx-runtime-ep-cpu/tests/fixtures/qmoe_weight_offload/'+p for p in ['model.onnx.textproto','weights.bin','generate.py']]
report=Path('/tmp/nxrt-qmoe-uncached-window-study-v1');report.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command(cmd,root):return subprocess.run(cmd,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,pass_fds=(fd,))
def checked(cmd,root):
 p=command(cmd,root);assert p.returncode==0,(cmd,p.stderr);return p.stdout
frozen={}
for arm,root in roots.items():
 assert checked(['git','rev-parse','HEAD'],root).strip()==refs[arm]
 changes=set(checked(['git','diff','--name-only'],root).splitlines());untracked=set(checked(['git','ls-files','--others','--exclude-standard'],root).splitlines())
 assert not changes and not untracked,(arm,changes,untracked)
 assert (root/runtime).read_bytes()==subprocess.check_output(['git','show',refs[arm]+':'+runtime],cwd=root)
 paths=[*harness,runtime,'Cargo.lock',*fixtures]
 if arm=='candidate':paths.append('crates/onnx-runtime-ep-cpu/tests/qmoe_transient_allocations.rs')
 frozen[arm]={'patch':checked(['git','diff','--binary'],root),'source_sha256':{p:sha(root/p) for p in paths}}
 for path in paths:
  dest=report/arm/'source'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/path,dest)
 (report/arm/'reconstruct.patch').write_text(frozen[arm]['patch'])
for path in [*harness,'Cargo.lock',*fixtures]:assert frozen['baseline']['source_sha256'][path]==frozen['candidate']['source_sha256'][path],path
assert set(checked(['git','diff','--name-only',refs['baseline'],refs['candidate']],roots['candidate']).splitlines())=={runtime,'docs/memory/MEMORY_ARCHITECTURE.md','crates/onnx-runtime-session/src/executor/workspace_context_tests.rs'}
configs=[__file__,'/tmp/nxrt-transient-expert-window-timing-plan.txt','/tmp/nxrt-analyze-qmoe-uncached-window.py','/tmp/nxrt-serial-runner.py','/tmp/nxrt-qmoe-analyzer-controls.py','/tmp/nxrt-qmoe-uncached-analyzer-controls/controls.json']
r={'kind':'paired-study-summary','host_lock_generation':generation,'runtime_refs':{'baseline':'da9fbb42a20e608d2c8dad7056e320773b1c03a1','candidate':'9eaab5782a0f84da1ae9c301a70a361c59bb1840'},'refs':refs,'protocol':Path(configs[1]).read_text(),'configuration_sha256':{p:sha(Path(p)) for p in configs},'sources':frozen,'builds':{},'runs':[],'comparison_valid':False,'rustc':checked(['rustc','-Vv'],roots['candidate']),'host':checked(['uname','-a'],roots['candidate']),'sdk_sha256':sha(sdk/'libonnxruntime.1.32.0.dylib'),'environment':{key:os.environ[key] for key in ['CARGO_TARGET_DIR','CARGO_PROFILE_RELEASE_DEBUG','CARGO_PROFILE_BENCH_DEBUG','CARGO_INCREMENTAL','CARGO_NET_OFFLINE','NXRT_ORT_LIB_DIR','ONNX_GENAI_ORT_LIB','RAYON_NUM_THREADS','ONNX_GENAI_CPU_DECODE_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','ONNX_GENAI_WEIGHT_OFFLOAD','ONNX_GENAI_WEIGHT_OFFLOAD_PREFETCH','ONNX_GENAI_WEIGHT_OFFLOAD_HOST_BYTES']}}
for arm,root in roots.items(): assert (root/runtime).read_bytes()==subprocess.check_output(['git','show',r['runtime_refs'][arm]+':'+runtime],cwd=root)
r['cpu_hardware']=checked(['/usr/sbin/sysctl','-n','machdep.cpu.brand_string','hw.physicalcpu','hw.logicalcpu','hw.memsize'],roots['candidate'])
def save():(report/'receipt.json').write_text(json.dumps(r,indent=2)+'\n')
def stable():
 assert all(sha(Path(p))==h for p,h in r['configuration_sha256'].items())
 for arm,root in roots.items():
  assert checked(['git','rev-parse','HEAD'],root).strip()==refs[arm]
  assert checked(['git','diff','--binary'],root)==frozen[arm]['patch']
  assert all(sha(root/p)==h for p,h in frozen[arm]['source_sha256'].items())
def snapshot():
 lines=checked(['/bin/ps','-axo','pid,ppid,time,comm'],roots['candidate']).splitlines();out=[lines[0]]
 for line in lines[1:]:
  parts=line.split(None,3)
  if len(parts)!=4:continue
  pid,ppid,cpu,name=parts
  known=any(s in name.lower() for s in ['cargo','rustc','/target/','/nxrt-','/onnx','llama','probe-bin'])
  out.append('\t'.join([pid,ppid,cpu,Path(name).name if known else '<other>']))
 return '\n'.join(out)+'\n'
packages=['onnx-runtime-ep-api','onnx-runtime-ep-cpu','onnx-runtime-session','onnx-runtime-memory-api','onnx-runtime-memory-governor','onnx-runtime-memory','onnx-runtime-ir','onnx-runtime-loader','onnx-runtime-optimizer','onnx-runtime-shape-inference','onnx-genai-runtime-config','onnx-runtime-tracer','onnx-runtime-hostmon','onnx-genai-ort-sys','onnx-runtime-virtual-memory','onnx-runtime-cuda-memory','onnx-runtime-quantization','onnx-runtime-ort-testkit']
save();oracles={};case_contracts={}
for arm,root in roots.items():
 stable();assert shutil.disk_usage('/tmp').free>=2*1024**3;out=report/arm;invalidated=[]
 for package in packages:
  for directory in Path('/tmp/nxrt-ci-triage-target/release/.fingerprint').glob(package+'-*'):
   checksum=directory/('lib-'+package.replace('-','_'))
   if checksum.is_file():checksum.unlink();invalidated.append(str(checksum))
 for directory in Path('/tmp/nxrt-ci-triage-target/release/.fingerprint').glob('onnx-runtime-session-*'):
  checksum=directory/'test-bench-workspace_loan'
  if checksum.is_file():checksum.unlink();invalidated.append(str(checksum))
 cmd=['cargo','build','--locked','--offline','--release','-p','onnx-runtime-session','--bench','workspace_loan','--message-format=json']
 print({'stage':'build','arm':arm},flush=True);p=command(cmd,root);(out/'build.jsonl').write_text(p.stdout);(out/'build.stderr').write_text(p.stderr)
 r['builds'][arm]={'command':cmd,'exit_code':p.returncode,'invalidated_checksums':invalidated};save()
 if p.returncode:print(p.stderr[-6000:],flush=True);raise SystemExit(p.returncode)
 artifacts=[json.loads(line) for line in p.stdout.splitlines() if line.startswith('{')]
 for name in ['onnx_runtime_ep_api','onnx_runtime_ep_cpu','onnx_runtime_session','onnx_runtime_memory_governor']:
  matches=[a for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')==name];assert len(matches)==1 and matches[0]['fresh'] is False,(name,matches)
  crate=root/'crates'/name.replace('_','-');assert Path(matches[0]['manifest_path']).resolve()==(crate/'Cargo.toml').resolve();assert Path(matches[0]['target']['src_path']).resolve()==(crate/'src/lib.rs').resolve()
 bench=[a for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')=='workspace_loan' and a.get('executable')];assert len(bench)==1 and bench[0]['fresh'] is False
 assert Path(bench[0]['manifest_path']).resolve()==(root/'crates/onnx-runtime-session/Cargo.toml').resolve();assert Path(bench[0]['target']['src_path']).resolve()==(root/harness[0]).resolve()
 binary=out/'probe-bin';shutil.copy2(bench[0]['executable'],binary);r['builds'][arm]['binary_sha256']=sha(binary);save()
 if arm=='candidate':assert r['builds'][arm]['binary_sha256']!=r['builds']['baseline']['binary_sha256']
 for experts in [1,4]:
  p=command([str(binary),'--smoke',f'--qmoe-transient={experts}','--qmoe-source=inline'],root);(out/f'smoke-e{experts}.tsv').write_text(p.stdout);(out/f'smoke-e{experts}.stderr').write_text(p.stderr)
  r['builds'][arm][f'smoke_e{experts}_exit_code']=p.returncode;save()
  if p.returncode:print(p.stderr[-5000:]+p.stdout[-3000:],flush=True);raise SystemExit(p.returncode)
  assert sum(line.startswith('sample\t') for line in p.stdout.splitlines())==4
  oracle=[line for line in p.stdout.splitlines() if line.startswith('oracle\t')];assert len(oracle)==1
  contract=[line.split('\t')[4:6] for line in p.stdout.splitlines() if line.startswith('case\t')];assert len(contract)==1
  if experts in oracles:assert oracles[experts]==oracle[0] and case_contracts[experts]==contract[0]
  oracles[experts]=oracle[0];case_contracts[experts]=contract[0]
 stable()
cohorts={}
for kind,mapping in [('null',{'baseline':'baseline','candidate':'baseline'}),('comparison',{'baseline':'baseline','candidate':'candidate'})]:
 cohort=report/kind;cohort.mkdir()
 cr={'kind':kind,'arm_binary_build':mapping,'binary_sha256':{label:r['builds'][build]['binary_sha256'] for label,build in mapping.items()},'runs':[],'comparison_valid':False}
 if kind=='null': assert len(set(cr['binary_sha256'].values()))==1
 for index,(arm,rotation) in enumerate(zip(['baseline','candidate','candidate','baseline','candidate','baseline','baseline','candidate'],[0,0,1,1,0,0,1,1])):
  for experts in ([1,4] if rotation==0 else [4,1]):
   stable();build=mapping[arm];binary=report/build/'probe-bin';assert sha(binary)==cr['binary_sha256'][arm]
   stem=f'{index}-{arm}-e{experts}';print({'stage':'measure','kind':kind,'index':index,'arm':arm,'experts':experts},flush=True)
   (cohort/f'{stem}-before.txt').write_text(snapshot());p=command([str(binary),f'--qmoe-transient={experts}','--qmoe-source=inline'],roots[build]);(cohort/f'{stem}.tsv').write_text(p.stdout);(cohort/f'{stem}.stderr').write_text(p.stderr);(cohort/f'{stem}-after.txt').write_text(snapshot())
   cr['runs'].append({'index':index,'arm':arm,'experts':experts,'stem':stem,'exit_code':p.returncode});r['runs'].append({'cohort':kind,'index':index,'arm':arm,'experts':experts,'stem':kind+'/'+stem,'exit_code':p.returncode});save();(cohort/'receipt.json').write_text(json.dumps(cr,indent=2)+'\n')
   if p.returncode: print(p.stderr[-5000:]+p.stdout[-3000:],flush=True);raise SystemExit(p.returncode)
   assert sum(line.startswith('sample\t') for line in p.stdout.splitlines())==20
   assert [line for line in p.stdout.splitlines() if line.startswith('oracle\t')]==[oracles[experts]]
   assert [line.split('\t')[4:6] for line in p.stdout.splitlines() if line.startswith('case\t')]==[case_contracts[experts]]
 stable();assert len(cr['runs'])==16;cr.update(completed=True,comparison_valid=True);(cohort/'receipt.json').write_text(json.dumps(cr,indent=2)+'\n')
 analysis=checked([sys.executable,configs[2],str(cohort)],roots['candidate']);(cohort/'analysis.stdout').write_text(analysis);cohorts[kind]=json.loads((cohort/'analysis.json').read_text())
stable();assert sha(sdk/'libonnxruntime.1.32.0.dylib')==r['sdk_sha256']
summary=[]
for row in cohorts['comparison']['intervals']:
 null=next(n for n in cohorts['null']['intervals'] if (n['experts'],n['clock'])==(row['experts'],row['clock']))
 null_ok=null['controls_qualified'] and null['result']=='unresolved'
 summary.append({'experts':row['experts'],'clock':row['clock'],'null_qualified':null_ok,'null_result':null['result'],'raw_comparison':row['result'],'interpretation':row['result'] if null_ok else 'unqualified-null','candidate_minus_baseline_ns':row['candidate_minus_baseline_ns'],'baseline_median_ns':row['baseline_median_ns'],'candidate_median_ns':row['candidate_median_ns'],'repeat_spread_ns':row['same_arm_repeat_spread_ns'],'contrast_range_ns':row['paired_contrast_range_ns']})
r.update(completed=True,comparison_valid=True,cohorts=['null','comparison'],summary=summary);save();print({'stage':'complete','directory':str(report),'summary':summary},flush=True)
