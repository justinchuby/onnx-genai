import os,json,subprocess,hashlib,shutil,time,gzip,re
from pathlib import Path
fd=int(os.environ['NXRT_VALIDATION_LOCK_FD']);assert os.fstat(fd).st_ino==344052582
for key in list(os.environ):
 if (key.startswith(('NXRT_','ONNX_GENAI_')) and key!='NXRT_VALIDATION_LOCK_FD') or key in ['RUSTFLAGS','RUSTDOCFLAGS','CARGO_ENCODED_RUSTFLAGS','CARGO_BUILD_TARGET'] or (key.startswith('CARGO_') and key.endswith('_RUSTFLAGS')):os.environ.pop(key)
sdk=Path('/Users/justinc/Documents/GitHub/onnx-genai/target/debug/build/onnx-genai-ort-sys-14a8134a15d047e2/out/ort-prebuilt/lib')
env=dict(CARGO_TARGET_DIR='/tmp/nxrt-ci-triage-target',CARGO_PROFILE_RELEASE_DEBUG='0',CARGO_PROFILE_RELEASE_OPT_LEVEL='3',CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS='false',CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS='false',CARGO_PROFILE_TEST_DEBUG='0',CARGO_INCREMENTAL='0',CARGO_NET_OFFLINE='true',NXRT_ORT_LIB_DIR=str(sdk),ONNX_GENAI_ORT_LIB=str(sdk/'libonnxruntime.1.32.0.dylib'),RAYON_NUM_THREADS='1',ONNX_GENAI_CPU_DECODE_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1');os.environ.update(env);os.environ['PATH']='/opt/homebrew/Caskroom/miniconda/base/bin:'+os.environ['PATH']
input_path=Path('/tmp/nxrt-occurrence-coarse-inputs.json');inputs=json.loads(input_path.read_text());refs=inputs['refs'];assert refs['baseline']=='f7071d982d7193725066d5002474dd2d790e14e5'
roots={a:Path(p) for a,p in inputs['roots'].items()};report=Path('/tmp/nxrt-occurrence-coarse-study');report.mkdir(exist_ok=False)
prefix='crates/onnx-runtime-ep-cpu/src/kernels/'
common=[prefix+p for p in ['packed_occurrence_process.rs','grouped_matmul/packed/tests.rs','routed_moe/packed_tests.rs']];mod=prefix+'mod.rs';runtime=[prefix+'grouped_matmul/packed.rs',prefix+'routed_moe/banks.rs'];helper=prefix+'ordered_dot.rs'
names={'grouped':'kernels::grouped_matmul::packed::tests::packed_occurrence_whole_process','routed':'kernels::routed_moe::packed_tests::packed_occurrence_whole_process'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command(cmd,root):return subprocess.run(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,pass_fds=(fd,))
def checked(cmd,root):
 p=command(cmd,root);assert p.returncode==0,(cmd,p.stderr);return p.stdout
frozen={}
for arm,root in roots.items():
 assert checked(['git','rev-parse','HEAD'],root).strip()==refs[arm]
 changes=set(checked(['git','diff','--name-only'],root).splitlines());untracked=set(checked(['git','ls-files','--others','--exclude-standard'],root).splitlines())
 if arm=='baseline':
  assert changes|untracked==set(common+[mod]),(changes,untracked)
  expected=checked(['git','show',refs[arm]+':'+mod],root).replace('mod packed_bank;','mod packed_bank;\n#[cfg(test)]\nmod packed_occurrence_process;')
  assert (root/mod).read_text()==expected,'baseline mod must add only the common test process module'
 else:assert not changes and not untracked
 for path in runtime:assert (root/path).read_bytes()==subprocess.check_output(['git','show',refs[arm]+':'+path],cwd=root)
 paths=[*runtime,*common,mod,'Cargo.lock','Cargo.toml','crates/onnx-runtime-ep-cpu/Cargo.toml','crates/onnx-runtime-ep-cpu/src/lib.rs','crates/onnx-runtime-ep-api/src/lib.rs','crates/onnx-runtime-memory-governor/src/lib.rs','crates/onnx-runtime-memory-api/src/lib.rs']
 if arm=='candidate':paths.append(helper)
 for extra in ['.cargo/config.toml','.cargo/config','rust-toolchain.toml','rust-toolchain']:
  if (root/extra).is_file():paths.append(extra)
 frozen[arm]={'source_sha256':{p:sha(root/p) for p in paths},'patch':checked(['git','diff','--binary'],root)}
 for path in paths:
  dest=report/arm/'source'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/path,dest)
 (report/arm/'reconstruct.patch').write_text(frozen[arm]['patch'])
for path in common+['Cargo.lock','Cargo.toml']:assert frozen['baseline']['source_sha256'][path]==frozen['candidate']['source_sha256'][path]
changed=set(checked(['git','diff','--name-only',refs['baseline'],refs['candidate']],roots['candidate']).splitlines())
expected=set(runtime+common+[mod,helper]);assert {p for p in changed if p.startswith('crates/')}==expected
assert all(p in expected or p=='.gitattributes' or p.startswith('docs/benchmarks/2026-11-29-m1-packed-occurrence-chains/') for p in changed),changed-expected
configs=[__file__,str(input_path),'/tmp/nxrt-occurrence-coarse-protocol.txt','/tmp/nxrt-analyze-occurrence-stage1.py','/tmp/nxrt-serial-runner.py','/tmp/nxrt-dot4-codegen-probe.rs']
r=dict(refs=refs,roots={a:str(p) for a,p in roots.items()},sources=frozen,configuration_sha256={p:sha(Path(p)) for p in configs},protocol=Path(configs[2]).read_text(),environment=env,rustc=checked(['rustc','-Vv'],roots['candidate']),host=checked(['uname','-a'],roots['candidate']),hardware=checked(['/usr/sbin/sysctl','-n','machdep.cpu.brand_string','hw.logicalcpu','hw.memsize','kern.osrelease'],roots['candidate']),sdk_sha256=sha(sdk/'libonnxruntime.1.32.0.dylib'),host_lock={'path':'/tmp/onnx-genai-hostlock-darwin.flock','inode':os.fstat(fd).st_ino,'scope':'shared cooperating flock'},builds={},smokes=[],runs=[],comparison_valid=False)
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
  v=line.split(None,3)
  if len(v)!=4:continue
  pid,ppid,cpu,name=v;known=any(s in name.lower() for s in ['cargo','rustc','/target/','/nxrt-','/onnx','llama','probe-bin'])
  out.append('\t'.join([pid,ppid,cpu,Path(name).name if known else '<other>']))
 return ('\n'.join(out)+'\n').encode()
save();stable()
# A small standalone probe establishes possible code generation, not the
# actual endpoint's instruction mix or a substitute for endpoint measurements.
cmd=['rustc','--edition=2024','--crate-type=lib','-C','opt-level=3','-C','debug-assertions=no','--emit=asm','/tmp/nxrt-dot4-codegen-probe.rs','-o',str(report/'dot4-probe.s')];p=command(cmd,roots['candidate']);(report/'codegen.stdout').write_text(p.stdout);(report/'codegen.stderr').write_text(p.stderr);r['codegen']={'command':cmd,'exit_code':p.returncode};save();assert p.returncode==0,p.stderr
text=(report/'dot4-probe.s').read_text();r['codegen'].update(asm_sha256=sha(report/'dot4-probe.s'),vector_fmul_lines=[l for l in text.splitlines() if 'fmul' in l and ('4s' in l or '.4s' in l)],vector_fadd_lines=[l for l in text.splitlines() if 'fadd' in l and ('4s' in l or '.4s' in l)],fused_instructions=re.findall(r'^\s*(?:fmla|fmadd|fmls|fmsub)\b.*',text,re.M));save()
packages=[('onnx-runtime-ep-api','onnx_runtime_ep_api'),('onnx-runtime-ep-cpu','onnx_runtime_ep_cpu'),('onnx-runtime-memory-api','onnx_runtime_memory_api'),('onnx-runtime-memory-governor','onnx_runtime_memory_governor')]
for arm,root in roots.items():
 stable();out=report/arm;invalidated=[]
 for package,stem in packages:
  for directory in Path('/tmp/nxrt-ci-triage-target/release/.fingerprint').glob(package+'-*'):
   for filename in ['lib-'+stem,'test-lib-'+stem]:
    p=directory/filename
    if p.is_file():p.unlink();invalidated.append(str(p))
 cmd=['cargo','test','--locked','--offline','--release','-p','onnx-runtime-ep-cpu','--lib','--no-run','--message-format=json'];print({'stage':'build','arm':arm},flush=True);p=command(cmd,root);(out/'build.jsonl').write_text(p.stdout);(out/'build.stderr').write_text(p.stderr);r['builds'][arm]={'command':cmd,'exit_code':p.returncode,'invalidated_checksums':invalidated};save()
 if p.returncode:print(p.stderr[-6000:],flush=True);raise SystemExit(p.returncode)
 artifacts=[json.loads(l) for l in p.stdout.splitlines() if l.startswith('{')]
 for package,stem in packages:
  matches=[a for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')==stem and (stem!='onnx_runtime_ep_cpu' or a.get('executable'))];assert len(matches)==1 and matches[0]['fresh'] is False,(stem,matches)
  crate=root/'crates'/package;assert Path(matches[0]['manifest_path']).resolve()==(crate/'Cargo.toml').resolve();assert Path(matches[0]['target']['src_path']).resolve()==(crate/'src/lib.rs').resolve()
  if stem=='onnx_runtime_ep_cpu':
   executable=matches[0]['executable'];assert 'mlas' not in matches[0]['features'] and matches[0]['profile']['opt_level']=='3' and matches[0]['profile']['debug_assertions'] is False
 binary=out/'probe-bin';shutil.copy2(executable,binary);r['builds'][arm]['binary_sha256']=sha(binary);save()
 if arm=='candidate':assert r['builds'][arm]['binary_sha256']!=r['builds']['baseline']['binary_sha256']
 for name in names.values():assert name+': test' in checked([str(binary),'--exact',name,'--ignored','--list'],root)
 if arm=='candidate':
  cmd=[str(binary),'kernels::ordered_dot::tests::','--test-threads=1'];p=command(cmd,root);(out/'optimized-helper.stdout').write_text(p.stdout);(out/'optimized-helper.stderr').write_text(p.stderr);assert p.returncode==0 and 'test result: ok. 2 passed; 0 failed; 0 ignored' in p.stdout
  r['builds'][arm]['optimized_helper_exit_code']=p.returncode;save()
 stable()
oracles={}
def child(arm,endpoint,case,calls,stem):
 stable();binary=report/arm/'probe-bin';assert sha(binary)==r['builds'][arm]['binary_sha256']
 childenv=os.environ.copy();childenv.update(NXRT_OCC_CASE=str(case),NXRT_OCC_FORMAT='0',NXRT_OCC_LAYOUT='0',NXRT_OCC_LOAN='1',NXRT_OCC_CALLS=str(calls))
 (report/(stem+'-before.txt.gz')).write_bytes(gzip.compress(snapshot(),mtime=0))
 with (report/(stem+'.stdout')).open('w') as out,(report/(stem+'.stderr')).open('w') as err:
  start=time.monotonic();p=subprocess.Popen([str(binary),'--exact',names[endpoint],'--ignored','--nocapture'],cwd=roots[arm],env=childenv,stdout=out,stderr=err,pass_fds=(fd,));pid,status,usage=os.wait4(p.pid,0);p.returncode=os.waitstatus_to_exitcode(status);wall=time.monotonic()-start
 (report/(stem+'-after.txt.gz')).write_bytes(gzip.compress(snapshot(),mtime=0))
 output=(report/(stem+'.stdout')).read_text();error=(report/(stem+'.stderr')).read_text();assert p.returncode==0,(stem,output[-3000:],error[-3000:]);assert 'test result: ok. 1 passed; 0 failed; 0 ignored' in output
 markers=re.findall(r'OCCURRENCE_PROCESS,[^\r\n]+',output);assert len(markers)==1;v=markers[0].split(',');assert v[1]==endpoint and list(map(int,v[2:6]))==[case,0,0,1] and int(v[6])==calls
 contract=v[7:];key=(endpoint,case)
 if key in oracles:assert contract==oracles[key],(key,contract,oracles[key])
 else:oracles[key]=contract
 return dict(variant=arm,endpoint=endpoint,case=case,calls=calls,stem=stem,exit_code=p.returncode,cpu_seconds=usage.ru_utime+usage.ru_stime,wall_seconds=wall,peak_rss_bytes=usage.ru_maxrss,marker=markers[0])
for arm in roots:
 for endpoint in names:
  for case in range(8):r['smokes'].append(child(arm,endpoint,case,0,f'smoke-{arm}-{endpoint}-c{case}'));save()
print({'stage':'formal','processes':576},flush=True)
tokens=[1,2,3,4,7,8,9,3];orders=[[0,1,2,3],[1,0,3,2],[3,2,1,0]];dose_orders=[['setup','normal','double'],['double','normal','setup'],['normal','setup','double']]
for sample in range(3):
 for step in range(8):
  case=(step+sample)%8
  for endpoint in (['grouped','routed'] if sample%2==0 else ['routed','grouped']):
   products=tokens[case]*(64*128 if endpoint=='grouped' else 3*128*128);normal=134217728//products
   for dose in dose_orders[sample]:
    calls={'setup':0,'normal':normal,'double':2*normal}[dose]
    for arm in orders[sample]:
     variant='baseline' if arm in [0,3] else 'candidate';stem=f's{sample}-{endpoint}-c{case}-{dose}-a{arm}';row=child(variant,endpoint,case,calls,stem);row.update(sample=sample,dose=dose,arm=arm);r['runs'].append(row);save()
   print({'sample':sample,'endpoint':endpoint,'case':case,'completed':len(r['runs'])},flush=True)
stable();assert sha(sdk/'libonnxruntime.1.32.0.dylib')==r['sdk_sha256'];assert len(r['runs'])==576;r.update(comparison_valid=True,completed=True);save();print({'stage':'complete'},flush=True)
