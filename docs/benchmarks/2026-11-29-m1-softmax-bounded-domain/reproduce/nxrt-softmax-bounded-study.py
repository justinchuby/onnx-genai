import os,json,hashlib,subprocess,shutil,time,gzip,re
from pathlib import Path
fd=int(os.environ['NXRT_VALIDATION_LOCK_FD']);assert os.fstat(fd).st_ino==344052582
for key in list(os.environ):
 if (key.startswith(('NXRT_','ONNX_GENAI_')) and key!='NXRT_VALIDATION_LOCK_FD') or key in ['RUSTFLAGS','RUSTDOCFLAGS','CARGO_ENCODED_RUSTFLAGS','CARGO_BUILD_TARGET']:os.environ.pop(key)
root=Path('/tmp/nxrt-control-flow-weight-sharing');sdk=Path('/Users/justinc/Documents/GitHub/onnx-genai/target/debug/build/onnx-genai-ort-sys-14a8134a15d047e2/out/ort-prebuilt/lib')
env=dict(CARGO_TARGET_DIR='/tmp/nxrt-ci-triage-target',CARGO_PROFILE_RELEASE_DEBUG='0',CARGO_PROFILE_TEST_DEBUG='0',CARGO_INCREMENTAL='0',CARGO_NET_OFFLINE='true',NXRT_ORT_LIB_DIR=str(sdk),ONNX_GENAI_ORT_LIB=str(sdk/'libonnxruntime.1.32.0.dylib'),RAYON_NUM_THREADS='1',ONNX_GENAI_CPU_DECODE_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1');os.environ.update(env);os.environ['PATH']='/opt/homebrew/Caskroom/miniconda/base/bin:'+os.environ['PATH']
report=Path('/tmp/nxrt-softmax-bounded-study');report.mkdir(exist_ok=False)
name='kernels::softmax::softmax_neon::bounded_tests::bounded_softmax_whole_process'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(cmd):return subprocess.run(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,pass_fds=(fd,))
def checked(cmd):
 p=run(cmd);assert p.returncode==0,(cmd,p.stderr);return p.stdout
assert checked(['git','rev-parse','HEAD']).strip()=='625243265014d50a1cfa9a151aafa0bd5429353a'
main='crates/onnx-runtime-ep-cpu/src/kernels/softmax_neon.rs';candidate='crates/onnx-runtime-ep-cpu/src/kernels/softmax_neon_bounded_tests.rs'
assert set(checked(['git','diff','--name-only']).splitlines())=={main}
assert set(checked(['git','ls-files','--others','--exclude-standard']).splitlines())=={candidate}
assert (root/main).read_text()==checked(['git','show','HEAD:'+main])+'\n#[cfg(test)]\n#[path = "softmax_neon_bounded_tests.rs"]\nmod bounded_tests;\n'
paths=[main,candidate,'crates/onnx-runtime-ep-cpu/src/kernels/softmax.rs','crates/onnx-runtime-ep-cpu/src/kernels/softmax_neon_unroll_tests.rs','crates/onnx-runtime-ep-cpu/Cargo.toml','Cargo.toml','Cargo.lock']
frozen={p:sha(root/p) for p in paths};patch=checked(['git','diff','--binary'])
for p in paths:
 dest=report/'source'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/p,dest)
(report/'reconstruct.patch').write_text(patch)
configs=[__file__,'/tmp/nxrt-softmax-bounded-protocol.txt','/tmp/nxrt-analyze-softmax-bounded.py','/tmp/nxrt-serial-runner.py'];config={p:sha(Path(p)) for p in configs}
r=dict(base='625243265014d50a1cfa9a151aafa0bd5429353a',source_sha256=frozen,configuration_sha256=config,environment=env,protocol=Path(configs[1]).read_text(),rustc=checked(['rustc','-Vv']),host=checked(['uname','-a']),hardware=checked(['/usr/sbin/sysctl','-n','machdep.cpu.brand_string','hw.logicalcpu','hw.memsize','kern.osrelease']),host_lock={'path':'/tmp/onnx-genai-hostlock-darwin.flock','inode':os.fstat(fd).st_ino,'scope':'shared cooperating Darwin flock'},sdk_sha256=sha(sdk/'libonnxruntime.1.32.0.dylib'),runs=[],smokes=[],comparison_valid=False)
def save():(report/'receipt.json').write_text(json.dumps(r,indent=2)+'\n')
def stable():
 assert all(sha(root/p)==h for p,h in frozen.items())
 assert all(sha(Path(p))==h for p,h in config.items())
 assert checked(['git','diff','--binary'])==patch
 assert checked(['git','rev-parse','HEAD']).strip()==r['base']
def snapshot():
 lines=checked(['/bin/ps','-axo','pid,ppid,time,comm']).splitlines();out=[lines[0]]
 for line in lines[1:]:
  p=line.split(None,3)
  if len(p)!=4:continue
  pid,ppid,cpu,comm=p;known=any(s in comm.lower() for s in ['cargo','rustc','/target/','/nxrt-','/onnx','llama','probe-bin'])
  out.append('\t'.join([pid,ppid,cpu,Path(comm).name if known else '<other>']))
 return ('\n'.join(out)+'\n').encode()
save();invalidated=[]
for package,stem in [('onnx-runtime-ep-api','onnx_runtime_ep_api'),('onnx-runtime-ep-cpu','onnx_runtime_ep_cpu')]:
 for directory in Path('/tmp/nxrt-ci-triage-target/release/.fingerprint').glob(package+'-*'):
  for filename in ['lib-'+stem,'test-lib-'+stem]:
   p=directory/filename
   if p.is_file():p.unlink();invalidated.append(str(p))
cmd=['cargo','test','--locked','--offline','--release','-p','onnx-runtime-ep-cpu','--lib','--no-run','--message-format=json'];print({'stage':'build'},flush=True);p=run(cmd);(report/'build.jsonl').write_text(p.stdout);(report/'build.stderr').write_text(p.stderr);r['build']={'command':cmd,'exit_code':p.returncode,'invalidated_checksums':invalidated};save()
if p.returncode:print(p.stderr[-6000:],flush=True);raise SystemExit(p.returncode)
artifacts=[json.loads(l) for l in p.stdout.splitlines() if l.startswith('{')]
for target in ['onnx_runtime_ep_api','onnx_runtime_ep_cpu']:
 matches=[a for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')==target and (target!='onnx_runtime_ep_cpu' or a.get('executable'))];assert len(matches)==1 and matches[0]['fresh'] is False
 crate=root/'crates'/target.replace('_','-');assert Path(matches[0]['manifest_path']).resolve()==(crate/'Cargo.toml').resolve();assert Path(matches[0]['target']['src_path']).resolve()==(crate/'src/lib.rs').resolve()
 if target=='onnx_runtime_ep_cpu':executable=matches[0]['executable'];assert 'mlas' not in matches[0]['features']
binary=report/'probe-bin';shutil.copy2(executable,binary);r['build']['binary_sha256']=sha(binary);assert name+': test' in checked([str(binary),'--exact',name,'--ignored','--list']);save()
oracles={}
def child(case,domain,arm,calls,stem):
 stable();assert sha(binary)==r['build']['binary_sha256']
 childenv=os.environ.copy();childenv.update(NXRT_BOUNDED_CASE=str(case),NXRT_BOUNDED_DOMAIN=str(domain),NXRT_BOUNDED_ARM=str(arm),NXRT_BOUNDED_CALLS=str(calls))
 (report/(stem+'-before.txt.gz')).write_bytes(gzip.compress(snapshot(),mtime=0))
 with (report/(stem+'.stdout')).open('w') as out,(report/(stem+'.stderr')).open('w') as err:
  start=time.monotonic();p=subprocess.Popen([str(binary),'--exact',name,'--ignored','--nocapture'],cwd=root,env=childenv,stdout=out,stderr=err,pass_fds=(fd,));pid,status,usage=os.wait4(p.pid,0);p.returncode=os.waitstatus_to_exitcode(status);wall=time.monotonic()-start
 (report/(stem+'-after.txt.gz')).write_bytes(gzip.compress(snapshot(),mtime=0))
 output=(report/(stem+'.stdout')).read_text();error=(report/(stem+'.stderr')).read_text();assert p.returncode==0,(stem,output[-3000:],error[-3000:]);assert 'test result: ok. 1 passed; 0 failed; 0 ignored' in output
 markers=re.findall(r'BOUNDED_PROCESS,[^\r\n]+',output);assert len(markers)==1
 row=markers[0].split(',');assert list(map(int,row[1:3]))==[case,domain] and int(row[5])==arm and int(row[6])==calls
 key=(case,domain);contract=row[3:5]+[row[7],row[11]]
 if key in oracles:assert contract==oracles[key]
 else:oracles[key]=contract
 return dict(stem=stem,case=case,domain=domain,arm=arm,calls=calls,exit_code=p.returncode,cpu_seconds=usage.ru_utime+usage.ru_stime,wall_seconds=wall,peak_rss_bytes=usage.ru_maxrss,marker=markers[0])
for case in range(6):
 for domain in range(2):
  for arm in range(3):
   r['smokes'].append(child(case,domain,arm,0,f'smoke-c{case}-d{domain}-a{arm}'));save()
print({'stage':'formal','processes':324},flush=True)
shapes=[(1,4),(1,8),(1,16),(1,257),(32,1024),(128,4099)]
for sample,order in enumerate([[0,1,2],[2,1,0],[1,0,2]]):
 for step in range(6):
  case=(step+sample)%6;n,d=shapes[case];normal=67108864//(n*d)
  for domain in ([0,1] if sample%2==0 else [1,0]):
   for dose,calls in [('setup',0),('normal',normal),('double',2*normal)]:
    for arm in order:
     stem=f's{sample}-c{case}-d{domain}-{dose}-a{arm}';row=child(case,domain,arm,calls,stem);row.update(sample=sample,dose=dose);r['runs'].append(row);save()
   print({'sample':sample,'case':case,'domain':domain,'completed':len(r['runs'])},flush=True)
stable();assert sha(sdk/'libonnxruntime.1.32.0.dylib')==r['sdk_sha256'];assert len(r['runs'])==324;r.update(comparison_valid=True,completed=True);save();print({'stage':'complete'},flush=True)
