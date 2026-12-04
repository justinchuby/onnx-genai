"""Synthetic evidence only: no build, inference, GPU, repository writes or real timing."""
import copy,hashlib,importlib.util,json,statistics,tempfile,unittest
from pathlib import Path
SPEC=importlib.util.spec_from_file_location('analyzer',str(Path(__file__).resolve().with_name('analyzer.py')));a=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(a)
class Synthetic:
 def __init__(self,root,gain=.025):
  self.root=Path(root);self.serial=0;self.gain=gain
  self.plan={'cohorts':3,'rows':64,'hidden':1024,'intermediate':16,'iterations':100,'warmup_rounds':100,'arena_bytes':64<<20,'minimum_effect':.02,'drift_limit':.05,'regression_limit':.05,'approved_production_diff_sha256':'a'*64,'environment':{'RAYON_NUM_THREADS':'1','ONNX_GENAI_CPU_DECODE_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','OMP_NUM_THREADS':'1'}}
  self.banks=[{'name':name,'dtype':1 if name[0]=='s' else 2,'shape':[3,32,64] if name=='s1' else [3,16,1],'location':name+'.bin','view_offset':65536,'view_bytes':1024,'file_bytes':131072,'file_sha256':hashlib.sha256((name+'full').encode()).hexdigest(),'view_sha256':hashlib.sha256(name.encode()).hexdigest()} for name in ['w1','s1','z1','w2','s2','z2']]
  self.model=hashlib.sha256(b'same serialized dynamic model').hexdigest();self.harness=self.pin(b'same common benchmark source');self.library=self.pin(b'MLX177');self.exe={arm:self.pin(arm.encode()+b'release exe') for arm in ['baseline','candidate']}
  sides={}
  for arm in self.exe:
   sp={'head':('b' if arm=='baseline' else 'c')*40,'untracked':{}}
   source=self.pin(sp);artifact={'fresh':False,'profile':{'test':True,'opt_level':'3'},'target':{'kind':['bench'],'name':'expert_cost_calibration'},'executable':'/tmp/synthetic-origin-'+arm}
   image={'path':self.exe[arm]['path'],'sha256':self.exe[arm]['sha256'],'build_origin':artifact['executable'],'mode':'0o555','relocation':'same-device atomic rename; no copy fallback'}
   build=self.pin({'status':'passed','cleanup_exit_code':0,'source_unchanged':True,'source_proof':sp,'steps':[{'executables':[image]}],'release_executable':image,'actual_bench_artifact':artifact,'bench_harness_false':True})
   sides[arm]={'executable':self.exe[arm],'source_proof':source,'build_receipt':build}
  contract={'status':'passed','baseline_production_diff_sha256':a.EMPTY,'candidate_production_diff_sha256':'a'*64,'common_harness_sha256':self.harness['sha256'],'timed_noop_source_verified':True}
  for arm in sides:contract[arm+'_executable_sha256']=self.exe[arm]['sha256'];contract[arm+'_source_proof_sha256']=sides[arm]['source_proof']['sha256']
  witness=self.pin({'status':'passed','process_groups_terminal':True,'static_build_or_restore_performed':False,'cleanup_scope':'not_applicable_no_static_build_or_restore','source_integrity_verified':True,'checks':{k:True for k in ['actual_metal','unfused_oracle','owner_grew_then_reused','native_scope_identity']}})
  self.m={'schema':'nxrt.funded-window.cohorts.v1','status':'passed','units':{'wall_ns':'ns','process_cpu_ns':'ns'},'plan':self.plan,'provenance':{'hardware':self.pin({'model':'synthetic M1 Max descriptor for analyzer unit tests only','os':'synthetic macOS','arch':'aarch64'}),'common_harness':self.harness,'protocol':self.pin((Path(__file__).resolve().parents[1]/'protocol.md').read_bytes()),'protocol_addendum':self.pin((Path(__file__).resolve().parents[2]/'2026-12-04-funded-window-inconclusive/protocol-addendum.md').read_bytes()),'source_contract':self.pin(contract),'mlx_library':self.library,'mlx_provenance':self.pin(b'actual SDK/build source provenance'),'sdk':[self.pin(b'mlxSDK')],'root_headers':[self.pin(b'rootABI')],'functional_witness':witness,'functional_native_trace':self.pin([{'name':'mlx.compute[general]'},{'name':'mlx.eval'}]),**sides},'qualifications':[],'cohorts':[]}
  for cell in a.CELLS:
   for arm in self.exe:self.m['qualifications'].append(self.qual(cell,arm))
  for cohort in range(3):
   steps=[]
   for ordinal,(cell,arm) in enumerate(a.schedule(cohort)):
    result=self.result(cell,'measurement');mult=1-self.gain if cell=='sparse_retained' and arm=='candidate' else 1
    # Balanced tiny AA/BB variation is retained, never counted as independent n.
    mult*=1+(ordinal%2)*.0005 if cell=='sparse_retained' else 1
    for sample in result['samples']:
     wall=int((1_000_000 if sample['variant']==0 else 1_200_000)*(1+cohort*.001)*mult);sample['wall_ns']=str(wall);sample['process_cpu_ns']=200_000
    result['pid']=1000+cohort*10+ordinal
    step={'cell':cell,'implementation':arm,'ordinal':ordinal,'terminal':True,'exit_code':0,'fresh_process':True,'pid':1000+cohort*10+ordinal,'run_id':f'cohort{cohort}-{ordinal}','elapsed_wall_ns':10_000_000_000,'settings_sha256':self.settings(result),'runtime_evidence':self.runtime(arm),'result':self.pin(result)};steps.append(step)
   lock={'inode':350964014,'generation':'original-lock-generation','path':'/tmp/original-hostlock'}
   self.m['cohorts'].append({'cohort_id':cohort+1,'hardware_sha256':self.m['provenance']['hardware']['sha256'],'status':'passed','lock_start':lock,'lock_end':copy.deepcopy(lock),'steps':steps})
  self.path=self.root/'manifest.json';self.save()
 def pin(self,obj):
  self.serial+=1;p=self.root/f'evidence-{self.serial}';p.write_bytes(obj if isinstance(obj,bytes) else json.dumps(obj).encode());return {'path':str(p),'sha256':a.digest(p)}
 def read(self,ref):return json.loads(Path(ref['path']).read_text())
 def rewrite(self,ref,obj):Path(ref['path']).write_text(json.dumps(obj));ref['sha256']=a.digest(ref['path'])
 def save(self):self.path.write_text(json.dumps(self.m));return self.path
 def settings(self,r):return hashlib.sha256(json.dumps({k:r[k] for k in ['rows','hidden','intermediate','arm','route','prime_rows','iterations','warmup_rounds','arena_bytes_per_class','owner_mode','environment']},sort_keys=True,separators=(',',':')).encode()).hexdigest()
 def runtime(self,arm):return {'loaded_executable_sha256':self.exe[arm]['sha256'],'loaded_mlx_sha256':self.library['sha256'],'core_ort_loaded':False,'timing_root_trace':'Noop','timing_mlx_trace_enabled':False,'experimental_or_cpu_override_flags':[],'native_compute':{'scope':'not_observed_during_timing'}}
 def snapshot(self,large=False,cold=False):
  records=[{'minimum_bytes':64<<20,'preferred_bytes':64<<20,'granted_bytes':64<<20}]*2
  if not cold:records+=[{'minimum_bytes':300000,'preferred_bytes':700000,'granted_bytes':700000}]
  if large:records+=[{'minimum_bytes':2000000,'preferred_bytes':3000000,'granted_bytes':3000000}]
  owners=[] if cold else [{'allocation_identity':'AllocationIdentity(large)' if large else 'AllocationIdentity(small)','binding_identity':'BindingIdentity(large)' if large else 'BindingIdentity(small)','state':'Live','physical_bytes':3000000 if large else 700000,'charged_bytes':3000000 if large else 700000,'authority':'governed','role':'Workspace'}]
  return {'workspace_allocations':owners,'issuer_calls':len(records),'issuer_requests_and_grants':records}
 def sequence(self,cell):
  _,route,prime=a.CELLS[cell];seq=[('first_current_session_run',0,0,64,route)]+[('ordinary_body_warmup',0,v,64,'clustered') for v in [0,1,0]]+[('preprime_route_warmup',0,v,64,route) for v in [0,1,0]]
  if prime:seq+=[('prime_current_session',0,0,512,route)]
  return seq+[('first_postprime_run',0,0,64,route)]+[('postprime_warmup_aba',i,v,64,route) for i in range(100) for v in [0,1,0]]+[('warm_aba',i,v,64,route) for i in range(100) for v in [0,1,0]]
 def result(self,cell,role):
  arm,route,prime=a.CELLS[cell];snapshots=[{'owner':0,'phase':'after_cold_setup','resources':self.snapshot(cold=True)},{'owner':0,'phase':'first_current_session_run','resources':self.snapshot()}]
  if prime:snapshots+=[{'owner':0,'phase':'prime_current_session','resources':self.snapshot(True)}]
  snapshots += [{'owner':0,'phase':phase,'resources':self.snapshot(bool(prime))} for phase in ['first_postprime_run','after_warm_samples']]
  samples=[{'owner':0,'phase':'warm_aba','iteration':i,'variant':v,'rows':64,'route':route,'wall_ns':'1000000','process_cpu_ns':200000} for i in range(100) for v in [0,1,0]] if role=='measurement' else []
  return {'status':'passed','scenario':'funded-window','execution_role':role,'model_form':a.MODEL,'owner_mode':'same','rows':64,'hidden':1024,'intermediate':16,'arm':arm,'route':route,'prime_rows':prime,'eligible_expert':1,'iterations':100,'warmup_rounds':100,'warmup_unit':'complete ABA round','arena_bytes_per_class':64<<20,'absolute_tolerance':a.F32_ABS,'relative_tolerance':a.F32_REL,'variant_routes':[route,route],'variant_changes':'X only; router fixed within each runtime route','environment':self.plan['environment'],'setup':[{'owner':0 if role=='measurement' else 2,'execution_role':'measurement' if role=='measurement' else 'qualification','bank_manifest':self.banks,'serialized_model_sha256':self.model}],'resource_snapshots':snapshots if role=='measurement' else [],'samples':samples,'transition_samples':[{'phase':'first_current_session_run','wall_ns':'9999999999999'}] if role=='measurement' else [],'qualification_runs':[],'qualification_trace':None}
 def qual(self,cell,implementation):
  arm,route,prime=a.CELLS[cell];r=self.result(cell,'qualification_only');events=[];q=[]
  for index,(phase,iteration,variant,rows,run_route) in enumerate(self.sequence(cell)):
   widened=implementation=='candidate' and prime and rows==64 and run_route!='clustered' and phase in ['first_postprime_run','postprime_warmup_aba','warm_aba'] and run_route!='dense'
   if run_route=='dense':lengths={0:[16]*(rows//16),1:[16]*(rows//16)}
   elif run_route=='clustered':lengths={0:[16]*4,1:[16],2:[16]*3}
   elif widened:lengths={0:[64],1:[16],2:[48]}
   else:lengths={0:[16]*(rows//16),1:[4]*(rows//16),2:[12]*(rows//16)}
   ts=index*10000;decisions=[];fragments=[]
   for expert,batches in lengths.items():
    target=expert==1 and arm=='mlx';decision={'expert':expert,'rows':sum(batches),'fragments':len(batches),'target':target,'tile_rows':64 if widened else 16,'policy':'estimated_costs'};decisions.append(decision);events.append({'name':'cpu.expert.selection','ph':'i','ts':ts+1,'args':decision})
    for batch in batches:
     args={'expert':expert,'rows':batch,'target':target,'outcome':'ok'};fragments.append(args);events.append({'name':'cpu.expert.fragment','ph':'X','ts':ts+10+len(fragments)*20,'dur':10,'args':args})
   events.append({'name':f'calibration.run.{index}.{phase}.variant.{variant}','ph':'X','ts':ts,'dur':9000})
   histogram=dict(__import__('collections').Counter(f"expert={x['expert']};rows={x['rows']};target={str(x['target']).lower()}" for x in fragments))
   large=bool(prime) and (rows==512 or phase in ['first_postprime_run','postprime_warmup_aba','warm_aba'])
   q.append({'run_index':index,'phase':phase,'iteration':iteration,'variant':variant,'rows':rows,'route':run_route,'group_decisions':decisions,'fragment_histogram':histogram,'resources_after_run':self.snapshot(large)})
  r['pid']=2000+len(self.m['qualifications'])
  r['qualification_runs']=q;roottrace=self.pin(events);r['qualification_trace']=roottrace['path'];native=self.pin([{'name':'mlx.eval'}] if arm=='cpu' else [{'name':'mlx.compute[general]'},{'name':'mlx.eval'}]);runtime=self.runtime(implementation);runtime.update(harness_sha256=self.harness['sha256'],root_trace='Full',native_compute={'scope':'observed_in_separate_qualification'})
  return {'cell':cell,'implementation':implementation,'terminal':True,'exit_code':0,'fresh_process':True,'pid':2000+len(self.m['qualifications']),'run_id':f'qual-{cell}-{implementation}','settings_sha256':self.settings(r),'result':self.pin(r),'root_qualification_trace':roottrace,'native_trace':native,'runtime_evidence':runtime}

class AnalyzerGuards(unittest.TestCase):
 def setUp(self):self.temp=tempfile.TemporaryDirectory(prefix='nxrt-analyzer-synthetic-');self.addCleanup(self.temp.cleanup);self.f=Synthetic(self.temp.name)
 def analyze(self):return a.analyze(self.f.save())
 def invalid(self):
  with self.assertRaises((a.Invalid,KeyError,TypeError,ValueError)):self.analyze()
 def test_known_two_point_five_percent_win_uses_three_cohorts(self):
  r=self.analyze();self.assertEqual(r['measured_scoped_effect'],'measured_improvement');self.assertTrue(r['default_acceptance']);self.assertEqual(len(r['cohort_points']),3);self.assertEqual(len(r['processes']),30)
 def test_null_has_no_measured_effect(self):
  other=Path(self.temp.name)/'null';other.mkdir();f=Synthetic(other,0);r=a.analyze(f.save());self.assertEqual(r['measured_scoped_effect'],'not_established');self.assertFalse(r['default_acceptance'])
 def test_wrong_histogram_is_rejected(self):
  q=self.f.m['qualifications'][0];r=self.f.read(q['result']);r['qualification_runs'][-1]['fragment_histogram']={'expert=1;rows=8;target=true':2};self.f.rewrite(q['result'],r);self.invalid()
 def test_prime_rows_mismatch_is_rejected(self):
  q=next(q for q in self.f.m['qualifications'] if q['cell']=='sparse_retained');r=self.f.read(q['result']);run=next(x for x in r['qualification_runs'] if x['phase']=='prime_current_session');run['group_decisions'][1]['rows']+=1
  trace=self.f.read(q['root_qualification_trace']);marker=next(x for x in trace if x['name'].startswith(f"calibration.run.{run['run_index']}."));decision=next(x for x in trace if x['name']=='cpu.expert.selection' and marker['ts']<=x['ts']<marker['ts']+marker['dur'] and x['args']['expert']==1);decision['args']['rows']+=1
  self.f.rewrite(q['result'],r);self.f.rewrite(q['root_qualification_trace'],trace);self.invalid()
 def test_incomplete_cohort_not_spliced(self):self.f.m['cohorts'][1]['status']='guard_stopped';self.invalid()
 def test_mismatched_full_bank_hash_is_rejected(self):
  step=self.f.m['cohorts'][1]['steps'][0];r=self.f.read(step['result']);r['setup'][0]['bank_manifest'][0]['file_sha256']='f'*64;self.f.rewrite(step['result'],r);self.invalid()
 def test_missing_functional_replay_integrity_is_rejected(self):
  p=self.f.m['provenance']['functional_witness'];r=self.f.read(p);r['source_integrity_verified']=False;self.f.rewrite(p,r);self.invalid()
 def test_changed_numerical_tolerance_is_rejected(self):
  step=self.f.m['cohorts'][0]['steps'][0];r=self.f.read(step['result']);r['relative_tolerance']=a.F32_REL*1.000001;self.f.rewrite(step['result'],r);self.invalid()
 def test_wrong_metadata_is_rejected(self):
  step=self.f.m['cohorts'][0]['steps'][0];r=self.f.read(step['result']);r['model_form']='standard';self.f.rewrite(step['result'],r);self.invalid()
 def test_same_binary_is_rejected_after_consistent_build_metadata(self):
  p=self.f.m['provenance'];p['candidate']['executable']=copy.deepcopy(p['baseline']['executable']);b=self.f.read(p['candidate']['build_receipt']);b['steps'][0]['executables'][0]['sha256']=p['baseline']['executable']['sha256'];self.f.rewrite(p['candidate']['build_receipt'],b);c=self.f.read(p['source_contract']);c['candidate_executable_sha256']=p['baseline']['executable']['sha256'];self.f.rewrite(p['source_contract'],c);self.invalid()
 def test_raw_units_and_float_ns_are_rejected(self):
  self.f.m['units']['wall_ns']='ms';self.invalid();self.f.m['units']['wall_ns']='ns';s=self.f.m['cohorts'][0]['steps'][0];r=self.f.read(s['result']);r['samples'][0]['wall_ns']=1.2;self.f.rewrite(s['result'],r);self.invalid()
 def test_no_fake_zero_native_count_in_timing(self):self.f.m['cohorts'][0]['steps'][0]['runtime_evidence']['native_compute']['count']=0;self.invalid()
 def test_missing_separate_qualification_is_rejected(self):self.f.m['qualifications'].pop();self.invalid()
 def test_cpu_qualification_real_compute_is_rejected_but_cold_eval_allowed(self):
  q=next(q for q in self.f.m['qualifications'] if q['cell']=='cpu_retained');self.f.rewrite(q['native_trace'],[{'name':'mlx.compute[general]'}]);self.invalid()
 def test_warm_owner_change_is_rejected(self):
  s=self.f.m['cohorts'][0]['steps'][0];r=self.f.read(s['result']);r['resource_snapshots'][-1]['resources']['workspace_allocations'][0]['allocation_identity']='new-owner';self.f.rewrite(s['result'],r);self.invalid()
 def test_dense_regression_rejects_default_but_keeps_scoped_effect(self):
  for c in self.f.m['cohorts']:
   s=next(s for s in c['steps'] if s['cell']=='dense_retained' and s['implementation']=='candidate');r=self.f.read(s['result'])
   for sample in r['samples']:sample['wall_ns']=str(int(int(sample['wall_ns'])*1.06))
   self.f.rewrite(s['result'],r)
  r=self.analyze();self.assertEqual(r['measured_scoped_effect'],'measured_improvement');self.assertFalse(r['default_acceptance'])
 def test_fresh_comparable_movement_is_inconclusive(self):
  s=next(s for s in self.f.m['cohorts'][0]['steps'] if s['cell']=='fresh' and s['implementation']=='candidate');r=self.f.read(s['result'])
  for sample in r['samples']:sample['wall_ns']=str(int(int(sample['wall_ns'])*1.02))
  self.f.rewrite(s['result'],r);self.assertEqual(self.analyze()['measured_scoped_effect'],'inconclusive')
 def test_AA_drift_is_inconclusive(self):
  s=self.f.m['cohorts'][0]['steps'][0];r=self.f.read(s['result'])
  for sample in r['samples']:sample['wall_ns']=str(int(int(sample['wall_ns'])*1.1))
  self.f.rewrite(s['result'],r);self.assertEqual(self.analyze()['measured_scoped_effect'],'inconclusive')
 def test_exact_two_percent_is_not_above_the_strict_engineering_floor(self):
  for cohort in self.f.m['cohorts']:
   for step in cohort['steps']:
    if step['cell']!='sparse_retained':continue
    result=self.f.read(step['result'])
    for sample in result['samples']:
     base=1_000_000 if sample['variant']==0 else 1_200_000
     sample['wall_ns']=str(base if step['implementation']=='baseline' else base*98//100)
    self.f.rewrite(step['result'],result)
  result=self.analyze();self.assertEqual(result['median_primary_gain'],.02);self.assertEqual(result['measured_scoped_effect'],'not_established')
 def test_transition_times_do_not_enter_primary(self):
  before=self.analyze()['median_primary_gain'];s=self.f.m['cohorts'][0]['steps'][0];r=self.f.read(s['result']);r['transition_samples']=[{'phase':'prime_current_session','wall_ns':'999999999999999999999'}];self.f.rewrite(s['result'],r);self.assertEqual(self.analyze()['median_primary_gain'],before)

class CountContract(unittest.TestCase):
 def test_long_analyzer_refuses_old_short_count_contract_before_loading_data(self):
  with tempfile.TemporaryDirectory(prefix='nxrt-long-count-negative-',dir='/tmp') as root:
   p=Path(root)/'old-counts.json';p.write_text(json.dumps({'schema':'nxrt.funded-window.cohorts.v1','status':'passed','units':{'wall_ns':'ns','process_cpu_ns':'ns'},'plan':{'cohorts':3,'rows':64,'hidden':1024,'intermediate':16,'iterations':10,'warmup_rounds':3}}))
   with self.assertRaisesRegex(a.Invalid,'one hundred'):a.analyze(p)

if __name__=='__main__':unittest.main()
