from pathlib import Path
import os,subprocess,shutil,json,hashlib,time,re,signal,array,math,statistics,sys
sys.path.insert(0,"/private/tmp")
from qwen4_proc_rusage import sample_process,add_delta
w=Path('/private/tmp/nxrt-qwen4-hybrid-20261207');out=Path('/private/tmp/nxrt-qwen4-q4k-full-r2');out.mkdir(exist_ok=False);images=out/'images';images.mkdir()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 return h.hexdigest()
framework_source=Path('/private/tmp/nxrt-qwen4-retained-state-r3')
manifest=json.loads((framework_source/'source-manifest.json').read_text())
(out/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
shutil.copy2(framework_source/'source.patch',out/'source.patch')
assets={}
for src,name in [('/private/tmp/nxrt-qwen4-retained-state-r3/images/probe','probe'),('/private/tmp/qwen4-q4k-hoist-candidate/plugin.dylib','plugin.dylib')]+[(f'/private/tmp/nxrt-qwen4-hybrid-mlx-prefix/lib/{name}',name) for name in ['libmlx.dylib','libmlxc.dylib','mlx.metallib']]:
 p=images/name;shutil.copy2(src,p);assets[name]={'source':src,'sha256':sha(p)}
shutil.copy2('/private/tmp/nxrt-qwen4-hybrid-benchmark-r2/images/probe',images/'baseline-probe')
assets['baseline-probe']={'source':'previous merged baseline pinned binary','sha256':sha(images/'baseline-probe')}
(images/'manifest.json').write_text(json.dumps(assets,indent=2)+'\n')
r={'status':'running','base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=w,text=True).strip(),'source_manifest':manifest,'assets':assets,'arms':[],'samples':[]}
def save():(out/'receipt.json').write_text(json.dumps(r,indent=2)+'\n')
env=os.environ.copy();env.update(DYLD_LIBRARY_PATH=str(images),ONNX_GENAI_EP='cpu',RAYON_NUM_THREADS='4',ONNX_GENAI_CPU_DECODE_THREADS='4',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4',ONNX_GENAI_PROFILE_OPS='0')
for key in ['ONNXRUNTIME_EP_MLX_TRACE','ONNX_GENAI_TRACE','NXRT_EXEC_PHASE_PROFILE','ONNXRUNTIME_EP_MLX_NO_PACKED_FUSION','ONNXRUNTIME_EP_MLX_NO_COMPILE','ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE','ONNXRUNTIME_EP_MLX_NO_PREFILL_COMPILE','MLX_MAX_MB_PER_BUFFER','MLX_MAX_OPS_PER_BUFFER']:
 env.pop(key,None)
model='/private/tmp/nxrt-qwen4-hybrid-model/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf'
base=[model,None,str(48*1024**3),'32','100','200','300']
hybrid=['--hybrid-graph','--hybrid-experts',str(images/'plugin.dylib'),'mlx','mlx',str(2<<20),'0.5','8',str(8<<30),str(128<<20),str(128<<20)]
def run(name,options,trace=False):
 arm=out/name;arm.mkdir();prefix=arm/'checkpoint';args=base.copy();args[1]=str(prefix);cmd=[str(images/('baseline-probe' if name=='baseline-cpu' else 'probe'))]+options+args;e=env.copy()
 if trace:e['ONNXRUNTIME_EP_MLX_TRACE']=str(arm/'mlx-trace.json')
 start=time.monotonic();peak=0;previous_usage=None;warning_since=None;print('START',name,flush=True)
 with (arm/'stdout.jsonl').open('w') as stdout,(arm/'stderr.log').open('w') as stderr:
  p=subprocess.Popen(cmd,cwd=w,env=e,stdout=stdout,stderr=stderr,start_new_session=True)
  try:
   while p.poll() is None:
    q=subprocess.run(['/usr/bin/memory_pressure','-Q'],capture_output=True,text=True);m=re.search(r'System-wide memory free percentage:\s*(\d+)%',q.stdout);assert q.returncode==0 and m,'cannot observe memory pressure'
    rss=subprocess.run(['ps','-p',str(p.pid),'-o','rss='],capture_output=True,text=True).stdout.strip();rss=int(rss)*1024 if rss.isdigit() else 0;peak=max(peak,rss)
    sample={'arm':name,'elapsed_s':time.monotonic()-start,'system_free_percent':int(m[1]),'rss_bytes':rss,'load_average':os.getloadavg()};usage=sample_process(p.pid)
    if usage is not None:
     sample['process_usage']=add_delta(usage,previous_usage);previous_usage=usage
    r['samples'].append(sample);save()
    pressure=int(subprocess.check_output(['/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level'],text=True).strip());sample['os_pressure_level']=pressure;save()
    warning_since=(warning_since or time.monotonic()) if pressure==2 else None
    sample['warning_duration_s']=0 if warning_since is None else time.monotonic()-warning_since;save()
    assert pressure in (1,2) and int(m[1])>=8,'critical OS pressure or minimum headroom guard stopped benchmark'
    assert sample['warning_duration_s']<60,'sustained OS warning stopped benchmark'
    assert shutil.disk_usage(out).free>=5*1024**3,'insufficient disk headroom'
    assert time.monotonic()-start<1800,'arm exceeded 30 minute limit'
    time.sleep(3)
  finally:
   if p.poll() is None:
    os.killpg(p.pid,signal.SIGTERM)
    try:p.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
 arm_result={'name':name,'argv':cmd,'exit':p.returncode,'elapsed_s':time.monotonic()-start,'peak_rss_bytes':peak,'trace_enabled':trace};r['arms'].append(arm_result);save();assert p.returncode==0,(name,p.returncode,str(arm/'stderr.log'))
 return prefix

def compare(a,b,label):
 def read(p):
  x=array.array('f');x.frombytes(Path(p).read_bytes());return x
 x=read(a);y=read(b);assert len(x)==len(y)>0
 worst=0.;bad=0
 for u,v in zip(x,y):
  assert math.isfinite(u) and math.isfinite(v)
  d=abs(u-v);worst=max(worst,d);bad+=d>0.0002*(1+abs(u))
 c={'label':label,'width':len(x),'max_abs_error':worst,'outside_tolerance':bad,'atol':0.0002,'rtol':0.0002};r.setdefault('comparisons',[]).append(c);save();assert bad==0,c


shutil.copy2('/private/tmp/nxrt-qwen4-perf-benchmark-r6/mlx-source.patch',out/'upstream-r6-base.patch')
shutil.copy2('/private/tmp/qwen4-q4k-hoist-production.patch',out/'q4k-production.patch')
shutil.copy2('/private/tmp/qwen4-q4k-hoist-candidate/receipt.json',out/'q4k-build-receipt.json')
plugin=['--plugin',str(images/'plugin.dylib'),'mlx',str(1536<<20),str(128<<20),str(512<<20)]
env.pop('ONNXRUNTIME_EP_MLX_IMMUTABLE_IMPORT_DIAGNOSTICS',None)
r['build_profile']='release; R3 frozen framework; R6-based isolated Q4K block-kernel candidate'
r['pressure_policy']={'os_pressure_levels_allowed':[1,2],'max_continuous_warning_s':60,'minimum_free_percent':8}
try:
 prefix=run('q4k-pilot',plugin+['--benchmark','1','1','1'],trace=True)
 for ri in range(2):
  for step in range(2):compare(f'/private/tmp/nxrt-qwen4-perf-benchmark-r5/cpu-12/checkpoint.run{ri}.step{step}.f32',f'{prefix}.run{ri}.step{step}.f32',f'q4k pilot {ri}/{step}')
 tr=json.loads((out/'q4k-pilot'/'mlx-trace.json').read_text());events=tr['traceEvents'] if isinstance(tr,dict) else tr
 fast=[e for e in events if e.get('cat')=='op.fast'];q4=[e for e in fast if e.get('args',{}).get('kernel_variant')=='mlx_packed_q4k_matvec']
 r['actual_q4k_kernel_execution']={'events':len(q4),'expected_120_banks_times_4_forwards':480};save();assert len(q4)>=480,'not all actual Qwen4 bank matvecs used the certified Q4K kernel'
 prefix=run('q4k-12',plugin+['--benchmark','1','3','12'])
 for ri in range(4):
  for step in range(13):compare(f'/private/tmp/nxrt-qwen4-perf-benchmark-r5/cpu-12/checkpoint.run{ri}.step{step}.f32',f'{prefix}.run{ri}.step{step}.f32',f'q4k matched {ri}/{step}')
 r['status']='passed all-bank specialized Q4K execution plus 56 full vocabulary rows';save()
except BaseException as e:
 r['status']='failed';r['error']=repr(e);save();raise
