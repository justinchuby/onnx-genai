#!/usr/bin/env python3
"""Prepared functional-only eight-cell qualification. No build/restore/private lock.
Invoke only after Root approves both release artifacts, under the inherited
original serial lock held across all eight children. Never infer performance.
"""
import argparse,collections,hashlib,importlib.util,json,os,re,shutil,signal,struct,subprocess,time,tomllib
from pathlib import Path
PLAN=Path('/tmp/nxrt-funded-window-long-qualification-plan-20261204-r1.json')
PAIR=Path('/tmp/nxrt-funded-window-release-source-pair-20261204-r1.json')
PROTOCOL=Path('/tmp/nxrt-funded-window-long-protocol-20261204-r1.md')
ADDENDUM=Path('/tmp/nxrt-funded-window-release-protocol-addendum-20261204-r1.md')
LIB=Path('/tmp/nxrt-mlx-initializer-context-sources-production-20261204-r7/candidate.dylib')
PREFIX=Path('/tmp/nxrt-mlx-storage-owner-prefix-v1')
PRIVATE_SHA='eb0063ca15dd6952b3eb962815d11f4188af9ea6f18fd964f8a4985c409cbc51'
HELPER=Path('/tmp/nxrt-dynamic-expert-selection-gpu-replay-20261204-r1.py')
HELPER_SHA='6f17879f734691ee6a13311f111909a1276032d8bd06f95e180abaf0c908f68d'

def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def pinned(path):return {'path':str(Path(path).absolute()),'sha256':sha(path)}
def events(path):
 value=json.loads(Path(path).read_text());return value if isinstance(value,list) else value['traceEvents']
def process_terminal(child):
 if child.poll() is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
 else:child.wait()
 # A benchmark must not leave children in its fresh process group.
 try:os.killpg(child.pid,0)
 except ProcessLookupError:return
 os.killpg(child.pid,signal.SIGTERM)
 end=time.monotonic()+5
 while time.monotonic()<end:
  try:os.killpg(child.pid,0)
  except ProcessLookupError:return
  time.sleep(.05)
 raise AssertionError('qualification child process group survived termination')
def expected_sequence(plan,cell):
 route=cell['route'];prime=cell['prime_rows'];n=plan['rows']
 seq=[('first_current_session_run',0,0,n,route)]+[('ordinary_body_warmup',0,v,n,'clustered') for v in [0,1,0]]+[('preprime_route_warmup',0,v,n,route) for v in [0,1,0]]
 if prime:seq.append(('prime_current_session',0,0,prime,route))
 return seq+[('first_postprime_run',0,0,n,route)]+[('postprime_warmup_aba',i,v,n,route) for i in range(plan['warmup_rounds']) for v in [0,1,0]]+[('warm_aba',i,v,n,route) for i in range(plan['iterations']) for v in [0,1,0]]
def qualify_result(result,root_events,native_events,plan,cell,implementation,pid):
 assert result['status']=='passed' and result['pid']==pid and result['execution_role']=='qualification_only'
 assert result['samples']==result['transition_samples']==[] and result['resource_snapshots']==[]
 for key,value in {'scenario':'funded-window','model_form':'serialized_dynamic_routed_node_from_production_fusion','rows':64,'hidden':1024,'intermediate':16,'owner_mode':'same','iterations':100,'warmup_rounds':100,'warmup_unit':'complete ABA round','arena_bytes_per_class':64<<20,'arm':cell['arm'],'route':cell['route'],'prime_rows':cell['prime_rows'],'eligible_expert':1,'absolute_tolerance':struct.unpack('<f',struct.pack('<f',1e-8))[0],'relative_tolerance':struct.unpack('<f',struct.pack('<f',2e-5))[0],'variant_routes':[cell['route']]*2,'variant_changes':'X only; router fixed within each runtime route','environment':plan['environment']}.items():assert result[key]==value,(key,result.get(key),value)
 assert len(result['setup'])==1 and result['setup'][0]['owner']==2 and result['setup'][0]['execution_role']=='qualification'
 setup=result['setup'][0];banks=sorted(setup['bank_manifest'],key=lambda b:b['name']);assert {b['name'] for b in banks}=={'w1','s1','z1','w2','s2','z2'} and len(banks)==6
 for b in banks:
  assert b['view_offset']>0 and b['view_bytes']>0 and b['file_bytes']>=b['view_offset']+b['view_bytes']
  assert all(re.fullmatch('[0-9a-f]{64}',b[k]) for k in ['file_sha256','view_sha256'])
 assert re.fullmatch('[0-9a-f]{64}',setup['serialized_model_sha256'])
 seq=expected_sequence(plan,cell);runs=result['qualification_runs'];assert len(runs)==len(seq)
 markers=[e for e in root_events if e['name'].startswith('calibration.run.')];assert len(markers)==len(seq)
 def resource(snapshot):
  owners=snapshot['workspace_allocations'];assert len(owners)==1;o=owners[0]
  assert o['state']=='Live' and o['physical_bytes']>0 and o['charged_bytes']>0 and o['allocation_identity'] and o['binding_identity']
  assert snapshot['issuer_calls']==len(snapshot['issuer_requests_and_grants'])
  return o
 first=anchor=None;histograms=[]
 for index,(run,item) in enumerate(zip(runs,seq)):
  phase,iteration,variant,rows,route=item
  assert (run['run_index'],run['phase'],run['iteration'],run['variant'],run['rows'],run['route'])==(index,*item)
  marker=[e for e in markers if e['name']==f'calibration.run.{index}.{phase}.variant.{variant}'];assert len(marker)==1;marker=marker[0]
  inside=[e for e in root_events if e['ts']>=marker['ts'] and e['ts']+e.get('dur',0)<=marker['ts']+marker['dur']+1]
  decisions=[e['args'] for e in inside if e['name']=='cpu.expert.selection'];fragments=[e['args'] for e in inside if e['name']=='cpu.expert.fragment']
  assert decisions==run['group_decisions']
  ids={0,1} if route=='dense' else {0,1,2};assert {d['expert'] for d in decisions}==ids and len(decisions)==len(ids)
  histogram=dict(collections.Counter(f"expert={a['expert']};rows={a['rows']};target={str(a['target']).lower()}" for a in fragments));assert histogram==run['fragment_histogram']
  for d in decisions:
   own=[f for f in fragments if f['expert']==d['expert']];count=rows if d['expert']==0 or route=='dense' else rows//4 if d['expert']==1 else rows*3//4
   assert d['rows']==count==sum(f['rows'] for f in own) and d['fragments']==len(own)
   assert d['target']==(d['expert']==1 and cell['arm']=='mlx')
  assert all(f['outcome']=='ok' and f['target']==(f['expert']==1 and cell['arm']=='mlx') for f in fragments)
  actual=[f['rows'] for f in fragments if f['expert']==1]
  if route=='dense':expected=[16]*(rows//16)
  elif route=='clustered':expected=[16]*(rows//64)
  elif rows==512:
   assert sum(actual)==128 and all(0<b<=16 for b in actual),'actual prime fragments must conserve128 rows within audited body bound';expected=actual
  elif implementation=='candidate' and cell['prime_rows'] and phase in ['first_postprime_run','postprime_warmup_aba','warm_aba']:expected=[16]
  else:expected=[4]*4
  assert actual==expected,(implementation,phase,route,actual,expected)
  snapshot=run['resources_after_run'];owner=resource(snapshot)
  if phase=='first_current_session_run':first=anchor=snapshot
  if phase=='prime_current_session':
   old=resource(first);assert owner['allocation_identity']!=old['allocation_identity'] and owner['physical_bytes']>old['physical_bytes'] and snapshot['issuer_calls']>first['issuer_calls'];anchor=snapshot
  if phase in ['first_postprime_run','postprime_warmup_aba','warm_aba']:assert snapshot['issuer_calls']==anchor['issuer_calls'] and snapshot['workspace_allocations']==anchor['workspace_allocations']
  histograms.append({'run_index':index,'phase':phase,'eligible_batches':actual,'histogram':histogram})
 native_counts=collections.Counter(e['name'] for e in native_events)
 assert all(e.get('pid',pid)==pid for e in native_events)
 compute=sum(v for k,v in native_counts.items() if k.startswith('mlx.compute['))
 assert compute==0 if cell['arm']=='cpu' else compute>0 and native_counts['mlx.eval']>0
 settings={k:result[k] for k in ['rows','hidden','intermediate','arm','route','prime_rows','iterations','warmup_rounds','arena_bytes_per_class','owner_mode','environment']}
 return {'banks':banks,'model_sha256':setup['serialized_model_sha256'],'settings_sha256':hashlib.sha256(json.dumps(settings,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'actual_histograms':histograms,'native_counts':dict(native_counts),'native_compute_count':compute,'native_eval_count':native_counts['mlx.eval']}

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--baseline-build',type=Path,required=True);parser.add_argument('--candidate-build',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
 plan=json.loads(PLAN.read_text());assert plan['iterations']==100 and plan['warmup_rounds']==100
 prior=plan['prior_inconclusive_analysis'];assert sha(prior['path'])==prior['sha256'] and json.loads(Path(prior['path']).read_text())['measured_scoped_effect']=='inconclusive'
 assert sha(PROTOCOL)==plan['protocol_sha256'] and sha(ADDENDUM)==plan['addendum_sha256']
 assert sha(HELPER)==HELPER_SHA
 spec=importlib.util.spec_from_file_location('frozen_proof_helper',HELPER);helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
 fd=int(os.environ['NXRT_VALIDATION_LOCK_FD']);generation_path=Path('/tmp/onnx-genai-hostlock-darwin.generation.json');generation=json.loads(generation_path.read_text());generation_sha=sha(generation_path)
 initial=shutil.disk_usage('/tmp').free;assert initial>=plan['disk_floor_bytes']+plan['whole_qualification_growth_bytes']
 pair=json.loads(PAIR.read_text());pins={str(p):sha(p) for p in [PLAN,PAIR,PROTOCOL,ADDENDUM,HELPER,Path(__file__)]};pins[prior['path']]=prior['sha256'];images={};trees={}
 for arm,buildpath in [('baseline',args.baseline_build),('candidate',args.candidate_build)]:
  build=json.loads(buildpath.read_text());assert build['status']=='passed' and build['cleanup_exit_code']==0 and build['source_unchanged']
  assert build['arm']==arm and build['pair_proof_sha256']==sha(PAIR) and build['bench_harness_false'] is True
  source_path=Path(pair[arm]['source_proof']);source=json.loads(source_path.read_text());assert build['source_proof']==source and build['freeze_proof_sha256']==sha(source_path)==pair[arm]['source_proof_sha256']
  root=Path(pair[arm]['worktree']);trees[arm]=(root,source,helper.verify_tree(root,source,True))
  image=build['release_executable'];artifact=build['actual_bench_artifact'];exe=Path(image['path'])
  assert image['build_origin']==artifact['executable']
  step_images=[step for step in build['steps'] if step['kind']=='release-bench-build'];assert len(step_images)==1 and step_images[0]['exit_code']==0 and step_images[0]['executables']==[image]
  assert artifact['fresh'] is False and artifact['profile']['opt_level']=='3' and artifact['target']['name']=='expert_cost_calibration' and 'bench' in artifact['target']['kind']
  assert Path(artifact['manifest_path']).resolve()==(root/'crates/onnx-runtime-session/Cargo.toml').resolve() and Path(artifact['target']['src_path']).resolve()==(root/'crates/onnx-runtime-session/benches/expert_cost_calibration.rs').resolve()
  descriptors=[b for b in tomllib.loads((root/'crates/onnx-runtime-session/Cargo.toml').read_text())['bench'] if b['name']=='expert_cost_calibration'];assert len(descriptors)==1 and descriptors[0]['harness'] is False
  assert exe.is_file() and not exe.is_symlink() and exe.stat().st_mode&0o777==0o555 and sha(exe)==image['sha256']
  for row in build['release_libraries'].values():assert row['fresh'] is False and row['profile']['opt_level']=='3' and Path(row['manifest_path']).resolve().is_relative_to(root.resolve())
  assert set(build['release_libraries'])=={'onnx_runtime_ep_cpu','onnx_runtime_session'}
  for name,digest in pair['harness_allowlist'].items():assert sha(root/name)==digest
  pins.update({str(buildpath):sha(buildpath),str(source_path):sha(source_path),str(exe):image['sha256']});images[arm]=image
 assert images['baseline']['sha256']!=images['candidate']['sha256']
 provenance=LIB.with_name('provenance.json');private=json.loads(provenance.read_text());assert sha(LIB)==private['sha256']==PRIVATE_SHA and private['resource_enabled'] and not private['completion_test_probe']
 assert not LIB.stat().st_mode&0o222 and not LIB.is_symlink()
 private_root=Path(private['source']);relation=helper.verify_private_commit(private_root,private['source_proof'])
 pins[str(LIB)]=PRIVATE_SHA;pins[str(provenance)]=sha(provenance)
 for category in ['sdk','resource_headers','ort_headers']:pins.update(private['source_proof'][category])
 def guard():
  current_generation=json.loads(generation_path.read_text());assert current_generation==generation and sha(generation_path)==generation_sha,'lock generation changed during whole qualification cohort'
  f=os.fstat(fd);s=os.stat(current_generation['path']);assert f.st_ino==s.st_ino==generation['inode']==350964014 and f.st_dev==s.st_dev
  free=shutil.disk_usage('/tmp').free;assert free>=plan['disk_floor_bytes'] and initial-free<=plan['whole_qualification_growth_bytes']
  for name,digest in pins.items():assert sha(name)==digest,name
  for root,source,expected in trees.values():assert helper.verify_tree(root,source,True)==expected
  assert helper.verify_private_commit(private_root,private['source_proof'])==relation
  return free
 guard();args.output.mkdir(exist_ok=False)
 receipt={'schema':'nxrt.funded-window.qualifications.v1','status':'starting','scope':'functional qualification only; no timing evidence','prior_completed_study':plan['prior_inconclusive_analysis'],'followup_count':1,'metadata_tolerance_contract':'exact canonical IEEEf32 serialization of unchanged source1e-8/2e-5, no approximate or widened acceptance','plan':pinned(PLAN),'source_pair':pinned(PAIR),'proof_hashes':pins,'lock_start':generation,'lock_generation_file':pinned(generation_path),'initial_free_bytes':initial,'qualifications':[],'originals_preserved':True}
 def save():(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 save();bank_reference=model_reference=None
 try:
  for implementation in plan['implementations']:
   for cellname,cell in plan['cells'].items():
    guard();runid=f'{implementation}-{cellname}';directory=args.output/runid;directory.mkdir(exist_ok=False)
    log=directory/'process.log';result_path=directory/'result.json';root_trace=directory/'root-full.json';native_trace=directory/'native-mlx.json'
    # Deliberately constructed minimal environment; exact child environment is
    # recorded without leaking unrelated inherited credentials.
    env={k:os.environ[k] for k in ['HOME','PATH','TMPDIR','USER','LOGNAME','SHELL','LANG','LC_ALL'] if k in os.environ}
    missing=directory/'deliberately-missing-core-ort';assert not missing.exists()
    env.update(plan['environment']);env.update(OPENBLAS_NUM_THREADS='1',DYLD_LIBRARY_PATH=str(PREFIX/'lib'),DYLD_PRINT_LIBRARIES='1',TOOLCHAINS='/tmp/nxrt-metal-toolchain-mount/Metal.xctoolchain',NXRT_ORT_LIB_DIR=str(missing),ONNX_GENAI_ORT_LIB_DIR=str(missing),ONNX_GENAI_ORT_LIB=str(missing/'libonnxruntime.dylib'),ORT_DYLIB_PATH=str(missing/'libonnxruntime.dylib'),ONNXRUNTIME_EP_MLX_TRACE=str(native_trace),NXRT_VALIDATION_LOCK_FD=str(fd))
    command=[images[implementation]['path'],'--qualification-only','--scenario','funded-window','--rows','64','--hidden','1024','--intermediate','16','--iterations','100','--warmup','100','--arena-mib','64','--owner','same','--arm',cell['arm'],'--route',cell['route'],'--prime-rows',str(cell['prime_rows']),'--plugin',str(LIB),'--output',str(result_path),'--trace',str(root_trace)]
    (directory/'activity-before.txt').write_text(subprocess.check_output(['ps','-axo','pid,ppid,etime,%cpu,%mem,comm'],text=True))
    row={'run_id':runid,'cell':cellname,'implementation':implementation,'command':command,'environment':env,'popen_executable':images[implementation]['path'],'terminal':False,'fresh_process':True,'log':str(log),'source_proof':pinned(pair[implementation]['source_proof']),'executable':images[implementation]};receipt['qualifications'].append(row);save();child=None
    try:
     started=time.monotonic()
     with log.open('x') as stream:
      child=subprocess.Popen(command,executable=images[implementation]['path'],cwd=trees[implementation][0],env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(fd,));row['pid']=child.pid;save()
      while child.poll() is None:
       guard()
       for file in [log,result_path,root_trace,native_trace]:assert not file.exists() or file.stat().st_size<=plan['per_file_limit_bytes'],'64MiB raw output bound'
       if time.monotonic()-started>plan['per_child_timeout_seconds']:raise TimeoutError('qualification child timeout; incomplete cell preserved')
       time.sleep(.5)
      row['exit_code']=child.wait()
    finally:
     if child:process_terminal(child);row['terminal']=True;row['exit_code']=child.returncode
     save();guard()
    assert row['exit_code']==0,log.read_text()[-6000:]
    for file in [log,result_path,root_trace,native_trace]:assert file.is_file() and file.stat().st_size<=plan['per_file_limit_bytes'],'64MiB final raw output bound'
    text=log.read_text();loaded=[];executable_dyld_paths=[]
    for line in text.splitlines():
     marker=re.search(r'\bdyld(?:\[\d+\])?:',line)
     if marker:
      image_match=re.search(r'<[0-9A-Fa-f-]+> (/[^\n]+)$',line[marker.end():])
      if image_match and Path(image_match.group(1)).resolve()==Path(images[implementation]['path']).resolve():executable_dyld_paths.append(image_match.group(1))
      loaded+=re.findall(r'(/[^\n]*?\.dylib)(?=\s|$)',line[marker.end():])
    assert any(Path(x).resolve()==LIB.resolve() for x in loaded),'canonical production MLX not actually loaded'
    for name in ['libmlx.dylib','libmlxc.dylib']:assert any(Path(x).resolve()==(PREFIX/'lib'/name).resolve() for x in loaded),'actual canonical SDK load missing'
    assert not [x for x in loaded if re.fullmatch(r'libonnxruntime(?:\.[0-9]+)*\.dylib',Path(x).name)],'core ORT loaded during native qualification'
    result=json.loads(result_path.read_text());checks=qualify_result(result,events(root_trace),events(native_trace),plan,cell,implementation,row['pid'])
    if bank_reference is None:bank_reference=checks['banks'];model_reference=checks['model_sha256']
    assert checks['banks']==bank_reference and checks['model_sha256']==model_reference,'banks/model differ across implementations/cells'
    row.update(result=pinned(result_path),root_qualification_trace=pinned(root_trace),native_trace=pinned(native_trace),log_sha256=sha(log),settings_sha256=checks['settings_sha256'],qualification_checks=checks,runtime_evidence={'loaded_executable_sha256':images[implementation]['sha256'],'executable_identity_scope':'actual argv and explicit Popen executable path; immutable frozen file SHA checked before and after child, plus dyld main-image path when emitted; no claim that dyld measures executable bytes','observed_executable_dyld_paths':executable_dyld_paths,'harness_sha256':pair['harness_allowlist']['crates/onnx-runtime-session/benches/expert_cost_calibration.rs'],'loaded_mlx_sha256':PRIVATE_SHA,'loaded_dylibs':sorted(set(loaded)),'core_ort_loaded':False,'experimental_or_cpu_override_flags':[],'native_compute':{'scope':'observed_in_separate_qualification'},'root_trace':'Full'})
    save();guard()
  assert len(receipt['qualifications'])==8 and len({r['pid'] for r in receipt['qualifications']})==8
  final_free=guard();actual_end=json.loads(generation_path.read_text());assert actual_end==generation and sha(generation_path)==generation_sha
  receipt.update(status='passed',cleanup_exit_code=0,source_unchanged=True,lock_end=actual_end,final_free_bytes=final_free,bank_manifest=bank_reference,serialized_model_sha256=model_reference);save()
 except BaseException as error:
  receipt.update(status='failed',error=repr(error),cleanup_exit_code=0 if all(r['terminal'] for r in receipt['qualifications']) else None);save();raise
if __name__=='__main__':main()
