#!/usr/bin/env python3
"""DRAFT: one inherited-lock cohort per invocation. No builds/restores/qual reruns.
Config pins an approved manifest template, qualifier receipt/helper and build pair.
Run only via original serial runner; use fresh output per cohort. NOT EXECUTED.
"""
import argparse,hashlib,importlib.util,json,os,re,shutil,subprocess,time
from pathlib import Path

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pin(p):return {'path':str(Path(p).absolute()),'sha256':sha(p)}
def check(ref):
 assert set(ref)=={'path','sha256'} and Path(ref['path']).is_absolute()
 assert sha(ref['path'])==ref['sha256'];return Path(ref['path'])
def load_module(name,ref):
 p=check(ref);spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);a.add_argument('--cohort',type=int,choices=[1,2,3],required=True);a.add_argument('--output',type=Path,required=True);args=a.parse_args()
 config=json.loads(args.config.read_text());assert config['draft_approved_for_execution'] is True,'draft must be explicitly reviewed/pinned before execution'
 analyzer=load_module('frozen_analyzer',config['analyzer']);q=load_module('frozen_qualifier',config['qualification_helper']);helper=load_module('frozen_tree_helper',config['tree_helper'])
 template=json.loads(check(config['manifest_template']).read_text());plan=template['plan'];assert (plan['rows'],plan['hidden'],plan['intermediate'],plan['iterations'],plan['warmup_rounds'],plan['arena_bytes'])==(64,1024,16,100,100,64<<20)
 qualification_receipt=json.loads(check(config['qualification_receipt']).read_text());assert qualification_receipt['status']=='passed' and qualification_receipt['cleanup_exit_code']==0 and qualification_receipt['source_unchanged'] is True
 assert len(qualification_receipt['qualifications'])==8 and qualification_receipt['qualifications']==template['qualifications']
 pair=json.loads(check(config['source_pair']).read_text());images={};trees={};pins={str(args.config):sha(args.config),str(Path(__file__)):sha(__file__)}
 def collect(ref):
  p=check(ref);pins[str(p)]=ref['sha256'];return p
 for name in ['analyzer','qualification_helper','tree_helper','manifest_template','qualification_receipt','source_pair']:collect(config[name])
 for ref in config['additional_prerequisite_pins']:collect(ref)
 for side in ['baseline','candidate']:
  prov=template['provenance'][side];exe=collect(prov['executable']);build=json.loads(collect(prov['build_receipt']).read_text());source=json.loads(collect(prov['source_proof']).read_text());image=build['release_executable'];artifact=build['actual_bench_artifact']
  assert build['status']=='passed' and build['cleanup_exit_code']==0 and build['source_unchanged'] and build['bench_harness_false'] is True
  assert build['source_proof']==source and build['pair_proof_sha256']==sha(config['source_pair']['path'])
  assert artifact['fresh'] is False and artifact['profile']['opt_level']=='3' and artifact['target']['kind']==['bench'] and artifact['target']['name']=='expert_cost_calibration'
  assert image['build_origin']==artifact['executable'] and image['relocation']=='same-device atomic rename; no copy fallback' and exe.stat().st_mode&0o777==0o555 and not exe.is_symlink()
  assert sha(exe)==image['sha256'] and exe.resolve()==Path(image['path']).resolve()
  root=Path(pair[side]['worktree']);assert sha(pair[side]['source_proof'])==pair[side]['source_proof_sha256'] and json.loads(Path(pair[side]['source_proof']).read_text())==source
  trees[side]=(root,source,helper.verify_tree(root,source,True));images[side]=image
 assert images['baseline']['sha256']!=images['candidate']['sha256']
 # Validate all eight qualification artifacts and raw Full/native evidence now,
 # without any new execution. Same sources/settings are linked by hashes.
 qualplan={'rows':64,'iterations':100,'warmup_rounds':100,'environment':plan['environment']}
 for qual in template['qualifications']:
  result=json.loads(collect(qual['result']).read_text());root=collect(qual['root_qualification_trace']);native=collect(qual['native_trace']);arm,route,prime=analyzer.CELLS[qual['cell']]
  checks=q.qualify_result(result,q.events(root),q.events(native),qualplan,{'arm':arm,'route':route,'prime_rows':prime},qual['implementation'],qual['pid']);assert checks['settings_sha256']==qual['settings_sha256']
 library=collect(template['provenance']['mlx_library']);assert sha(library)==q.PRIVATE_SHA
 private=json.loads(collect(template['provenance']['mlx_provenance']).read_text());private_root=Path(private['source']);relation=helper.verify_private_commit(private_root,private['source_proof'])
 for category in ['sdk','resource_headers','ort_headers']:
  for path,digest in private['source_proof'][category].items():assert sha(path)==digest;pins[path]=digest
 for key in ['hardware','common_harness','protocol','protocol_addendum','source_contract','functional_witness','functional_native_trace']:collect(template['provenance'][key])
 for ref in template['provenance']['sdk']+template['provenance']['root_headers']:collect(ref)
 fd=int(os.environ['NXRT_VALIDATION_LOCK_FD']);generation=json.loads(Path('/tmp/onnx-genai-hostlock-darwin.generation.json').read_text());initial=shutil.disk_usage('/tmp').free;floor=3758096384;growth=536870912;limit=67108864
 assert initial>=floor+growth
 lock={'path':generation['path'],'inode':generation['inode'],'generation':sha('/tmp/onnx-genai-hostlock-darwin.generation.json')}
 def guard(full=True):
  f=os.fstat(fd);s=os.stat(lock['path']);assert f.st_ino==s.st_ino==lock['inode']==350964014 and f.st_dev==s.st_dev
  assert sha('/tmp/onnx-genai-hostlock-darwin.generation.json')==lock['generation']
  free=shutil.disk_usage('/tmp').free;assert free>=floor and initial-free<=growth
  if full:
   for path,digest in pins.items():assert sha(path)==digest,path
   for root,source,expected in trees.values():assert helper.verify_tree(root,source,True)==expected
   assert helper.verify_private_commit(private_root,private['source_proof'])==relation
  return free
 guard();args.output.mkdir(exist_ok=False);receipt={'schema':'nxrt.funded-window.timing-cohort.v1','status':'starting','cohort_id':args.cohort,'hardware_sha256':template['provenance']['hardware']['sha256'],'lock_start':lock,'steps':[],'pins':pins,'initial_free_bytes':initial,'scope':'synchronous wholeSession wall/processCPU only; macOS ps is contextual load snapshot, not idle/device utilization proof'}
 def save():(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 def activity(path):
  # No command arguments or private environment; process names/load only.
  path.write_text(subprocess.check_output(['ps','-axo','pid,ppid,etime,%cpu,%mem,comm'],text=True))
 save()
 try:
  for ordinal,(cell,implementation) in enumerate(analyzer.schedule(args.cohort-1)):
   guard();directory=args.output/f'{ordinal:02d}-{cell}-{implementation}';directory.mkdir();result_path=directory/'result.json';log=directory/'process.log';arm,route,prime=analyzer.CELLS[cell]
   env={k:os.environ[k] for k in ['HOME','PATH','TMPDIR','USER','LOGNAME','SHELL','LANG','LC_ALL'] if k in os.environ};missing=directory/'deliberately-missing-core-ort';assert not missing.exists()
   env.update(plan['environment']);env.update(OPENBLAS_NUM_THREADS='1',DYLD_LIBRARY_PATH=str(q.PREFIX/'lib'),DYLD_PRINT_LIBRARIES='1',TOOLCHAINS='/tmp/nxrt-metal-toolchain-mount/Metal.xctoolchain',NXRT_ORT_LIB_DIR=str(missing),ONNX_GENAI_ORT_LIB_DIR=str(missing),ONNX_GENAI_ORT_LIB=str(missing/'libonnxruntime.dylib'),ORT_DYLIB_PATH=str(missing/'libonnxruntime.dylib'),NXRT_VALIDATION_LOCK_FD=str(fd))
   assert 'ONNXRUNTIME_EP_MLX_TRACE' not in env
   command=[images[implementation]['path'],'--scenario','funded-window','--rows','64','--hidden','1024','--intermediate','16','--iterations','100','--warmup','100','--arena-mib','64','--owner','same','--arm',arm,'--route',route,'--prime-rows',str(prime),'--plugin',str(library),'--output',str(result_path)]
   row={'cell':cell,'implementation':implementation,'ordinal':ordinal,'run_id':f'cohort{args.cohort}-{ordinal}-{cell}-{implementation}','fresh_process':True,'terminal':False,'command':command,'environment':env};receipt['steps'].append(row);activity(directory/'load-before.txt');save();child=None;started=time.monotonic_ns()
   try:
    with log.open('x') as out:
     child=subprocess.Popen(command,executable=images[implementation]['path'],cwd=trees[implementation][0],env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(fd,));row['pid']=child.pid;save()
     while child.poll() is None:
      guard(full=False);assert all(not p.exists() or p.stat().st_size<=limit for p in directory.iterdir()),'64MiB output bound'
      if time.monotonic_ns()-started>60_000_000_000:raise TimeoutError('timing child exceeded60s; preserve incomplete cohort')
      time.sleep(.5)
   finally:
    if child:q.process_terminal(child);row.update(terminal=True,exit_code=child.returncode,elapsed_wall_ns=time.monotonic_ns()-started)
    save();guard()
   assert all(not p.exists() or p.stat().st_size<=limit for p in directory.iterdir()),'final64MiB output bound'
   activity(directory/'load-after.txt');assert row['exit_code']==0,log.read_text()[-6000:]
   loaded=[]
   for line in log.read_text().splitlines():
    marker=re.search(r'\bdyld(?:\[\d+\])?:',line)
    if marker:loaded+=re.findall(r'(/[^\n]*?\.dylib)(?=\s|$)',line[marker.end():])
   assert any(Path(p).resolve()==library.resolve() for p in loaded)
   for name in ['libmlx.dylib','libmlxc.dylib']:assert any(Path(p).resolve()==(q.PREFIX/'lib'/name).resolve() for p in loaded)
   assert not any(re.fullmatch(r'libonnxruntime(?:\.[0-9]+)*\.dylib',Path(p).name) for p in loaded)
   result=json.loads(result_path.read_text());assert result['status']=='passed' and result['pid']==row['pid'] and result['execution_role']=='measurement' and result['qualification_runs']==[] and result['qualification_trace'] is None
   assert len(result['samples'])==300 and result['iterations']==100 and result['warmup_rounds']==100
   settings={k:result[k] for k in ['rows','hidden','intermediate','arm','route','prime_rows','iterations','warmup_rounds','arena_bytes_per_class','owner_mode','environment']};settings_sha=hashlib.sha256(json.dumps(settings,sort_keys=True,separators=(',',':')).encode()).hexdigest();qual=next(x for x in template['qualifications'] if (x['cell'],x['implementation'])==(cell,implementation));assert settings_sha==qual['settings_sha256']
   row.update(result=pin(result_path),log=pin(log),settings_sha256=settings_sha,runtime_evidence={'loaded_executable_sha256':images[implementation]['sha256'],'executable_identity_scope':'explicit Popen executable path and argv plus immutable SHA before/after; dyld paths attest loaded libraries only','loaded_mlx_sha256':q.PRIVATE_SHA,'loaded_dylibs':sorted(set(loaded)),'core_ort_loaded':False,'timing_root_trace':'Noop','timing_mlx_trace_enabled':False,'experimental_or_cpu_override_flags':[],'native_compute':{'scope':'not_observed_during_timing'}});save();guard()
  end_generation=json.loads(Path('/tmp/onnx-genai-hostlock-darwin.generation.json').read_text());end_lock={'path':end_generation['path'],'inode':end_generation['inode'],'generation':sha('/tmp/onnx-genai-hostlock-darwin.generation.json')};assert end_lock==lock
  receipt.update(status='passed',cleanup_exit_code=0,source_unchanged=True,lock_end=end_lock,final_free_bytes=guard());save()
 except BaseException as e:
  receipt.update(status='failed',error=repr(e),cleanup_exit_code=0 if all(s['terminal'] for s in receipt['steps']) else None);save();raise
if __name__=='__main__':main()
