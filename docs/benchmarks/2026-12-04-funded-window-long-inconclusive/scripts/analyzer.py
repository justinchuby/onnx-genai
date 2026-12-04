"""Frozen engineering acceptance for one H1024/I16/N64 experiment, not a statistical test."""
import argparse,collections,hashlib,json,re,statistics,struct
from pathlib import Path
from fractions import Fraction

PROTOCOL_SHA256='33874aa06b00572eec059546b5e3c837b9a8240bc204b566784878c3499baaf2'
ADDENDUM_SHA256='11e940afcba596fb085c98de1138d183d71f1e5a0c20c9d4a04bd9cb019f9c1a'
MIN_EFFECT=.02
DRIFT_LIMIT=.05
REGRESSION_LIMIT=.05
CELLS={'fresh':('mlx','sparse',0),'sparse_retained':('mlx','sparse',512),'dense_retained':('mlx','dense',512),'cpu_retained':('cpu','sparse',512)}
MODEL='serialized_dynamic_routed_node_from_production_fusion'
F32_ABS=struct.unpack('<f',struct.pack('<f',1e-8))[0]
F32_REL=struct.unpack('<f',struct.pack('<f',2e-5))[0]
EMPTY=hashlib.sha256(b'').hexdigest()
class Invalid(ValueError):pass
def require(value,message):
 if not value:raise Invalid(message)
def digest(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def ns(value,positive=False):
 require(type(value) is int or isinstance(value,str) and re.fullmatch(r'[0-9]+',value) is not None,'raw timing must be integer nanoseconds, never float/ms/us')
 n=int(value);require(n>0 if positive else n>=0,'negative/zero raw timing');return n

def schedule(cohort):
 primary=['baseline','candidate','candidate','baseline'] if cohort%2==0 else ['candidate','baseline','baseline','candidate']
 pair=['baseline','candidate'] if cohort%2==0 else ['candidate','baseline']
 return [('sparse_retained',arm) for arm in primary]+[(cell,arm) for cell in ['fresh','dense_retained','cpu_retained'] for arm in pair]

def analyze(path):
 manifest=json.loads(Path(path).read_text());pins={}
 def pin(ref,json_value=False):
  require(isinstance(ref,dict) and set(ref)=={'path','sha256'},'pin must contain only absolute path and sha256')
  p=Path(ref['path']);require(p.is_absolute() and re.fullmatch('[0-9a-f]{64}',ref['sha256']) is not None,'invalid pinned path/hash')
  actual=digest(p);require(actual==ref['sha256'],f'pinned content changed: {p}');pins[str(p)]=actual
  return json.loads(p.read_text()) if json_value else actual
 require(manifest.get('schema')=='nxrt.funded-window.cohorts.v1','unsupported analysis schema')
 require(manifest.get('status')=='passed','incomplete/guard-stopped cohort cannot be spliced or called passed')
 require(manifest.get('units')=={'wall_ns':'ns','process_cpu_ns':'ns'},'raw units must explicitly be ns')
 plan=manifest['plan'];require(plan['cohorts']==3 and plan['rows']==64 and plan['hidden']==1024 and plan['intermediate']==16,'this predeclared experiment is only 3 cohorts, N64/H1024/I16')
 require(plan['iterations']==100 and plan['warmup_rounds']==100,'predeclared followup counts are one hundred iterations and one hundred complete ABA warm rounds')
 require(plan['minimum_effect']==MIN_EFFECT and plan['drift_limit']==DRIFT_LIMIT and plan['regression_limit']==REGRESSION_LIMIT,'engineering thresholds changed from the predeclared 2%/5%/5%')
 require(plan['arena_bytes']>0,'explicit common arena budget required')
 p=manifest['provenance'];hardware=pin(p['hardware'],True);require(all(hardware.get(k) for k in ['model','os','arch']),'actual hardware descriptor incomplete');hardware_sha=p['hardware']['sha256'];harness=pin(p['common_harness']);require(pin(p['protocol'])==PROTOCOL_SHA256,'protocol differs from pre-measurement frozen protocol');require(pin(p['protocol_addendum'])==ADDENDUM_SHA256,'pre-measurement protocol addendum changed');contract=pin(p['source_contract'],True)
 require(contract['status']=='passed' and contract['baseline_production_diff_sha256']==EMPTY and contract['candidate_production_diff_sha256']!=EMPTY,'baseline must be exact base outside common harness; candidate must have the approved production difference')
 require(contract['candidate_production_diff_sha256']==plan['approved_production_diff_sha256'],'unapproved candidate production diff')
 require(contract['common_harness_sha256']==harness and contract['timed_noop_source_verified'] is True,'common harness/explicit Noop source proof missing')
 sides={};source_hashes={}
 for arm in ['baseline','candidate']:
  side=p[arm];exe=pin(side['executable']);source=pin(side['source_proof']);source_hashes[arm]=source;source_object=pin(side['source_proof'],True);build=pin(side['build_receipt'],True)
  require(build['source_proof']==source_object,'build source snapshot differs from pinned source proof')
  require(build['status']=='passed' and build['cleanup_exit_code']==0 and build['source_unchanged'] is True,'build prerequisite not passed/terminal/cleaned')
  require(contract[arm+'_executable_sha256']==exe and contract[arm+'_source_proof_sha256']==source,'source/build/executable comparison identity mismatch')
  artifact=build['actual_bench_artifact'];image=build['release_executable']
  require(image['sha256']==exe and Path(image['path']).resolve()==Path(side['executable']['path']).resolve(),'release executable does not match pinned image')
  require(artifact['fresh'] is False and artifact['profile']['opt_level']=='3' and artifact['target']['kind']==['bench'] and artifact['target']['name']=='expert_cost_calibration','wrong/stale release artifact')
  require(image['build_origin']==artifact['executable'] and image['relocation']=='same-device atomic rename; no copy fallback' and image['mode']=='0o555','immutable release image origin/rename proof missing')
  images=[i for step in build['steps'] for i in step.get('executables',[]) if i==image]
  require(len(images)==1 and build['bench_harness_false'] is True,'actual executable row or frozen harness=false proof missing; profile.test may legitimately be true')
  sides[arm]=exe
 require(source_hashes['baseline']!=source_hashes['candidate'],'baseline/candidate source proof must differ')
 require(sides['baseline']!=sides['candidate'],'same binary cannot establish implementation A/B')
 library=pin(p['mlx_library']);pin(p['mlx_provenance']);require(p['sdk'] and p['root_headers'],'SDK and Root header pins required')
 for ref in p['sdk']+p['root_headers']:pin(ref)
 witness=pin(p['functional_witness'],True);require(witness['status']=='passed' and witness['process_groups_terminal'] is True and witness['static_build_or_restore_performed'] is False and witness['cleanup_scope']=='not_applicable_no_static_build_or_restore' and witness['source_integrity_verified'] is True,'real functional ownership/Metal prerequisite or faithful replay scope missing')
 require(all(witness['checks'].get(key) is True for key in ['actual_metal','unfused_oracle','owner_grew_then_reused','native_scope_identity']),'functional witness scope incomplete')
 witness_trace=pin(p['functional_native_trace'],True);we=witness_trace if isinstance(witness_trace,list) else witness_trace['traceEvents'];wc=collections.Counter(e['name'] for e in we)
 require(sum(v for k,v in wc.items() if k.startswith('mlx.compute['))>0 and wc['mlx.eval']>0,'functional native trace lacks actual Metal compute/eval')
 require(len(manifest['cohorts'])==3,'missing or extra cohorts; no favorable-only subset')
 require(len(manifest['qualifications'])==8,'all four cells by two implementations require separate native/Root qualifications')
 qualification_index={}
 qualification_pids=set()
 for qualification in manifest['qualifications']:
  key=(qualification['cell'],qualification['implementation']);require(key not in qualification_index and key[0] in CELLS and key[1] in sides,'duplicate/unrecognized qualification cell')
  require(qualification['terminal'] is True and qualification['exit_code']==0 and qualification['fresh_process'] is True,'qualification not completed in an independent process')
  require(qualification['pid'] not in qualification_pids,'qualification process reused');qualification_pids.add(qualification['pid']);qualification_index[key]=qualification
 require(set(qualification_index)=={(cell,arm) for cell in CELLS for arm in sides},'missing qualification cell')
 bank_reference=None;model_reference=None;processes=[];used_pids=set(qualification_pids);used_run_ids={q['run_id'] for q in manifest['qualifications']};cohort_points=[];aa=[];fresh_changes=[];regressions=[]
 for cohort_index,cohort in enumerate(manifest['cohorts']):
  require(cohort['status']=='passed' and cohort['cohort_id']==cohort_index+1,'cohort incomplete or reordered')
  require(cohort['hardware_sha256']==hardware_sha,'cohort hardware provenance changed')
  start,end=cohort['lock_start'],cohort['lock_end'];require(start==end and start['inode']==350964014 and start.get('generation'),'whole cohort must hold same original lock generation/inode')
  require(len(cohort['steps'])==10,'cohort must include all ten predeclared children')
  grouped=collections.defaultdict(list)
  for ordinal,(step,expected_order) in enumerate(zip(cohort['steps'],schedule(cohort_index))):
   require((step['cell'],step['implementation'])==expected_order and step['ordinal']==ordinal,'ABBA/BAAB or control order changed')
   cell,implementation=expected_order;arm,route,prime=CELLS[cell]
   require(step['terminal'] is True and step['exit_code']==0 and step['fresh_process'] is True,'child incomplete or not fresh')
   require(step['pid'] not in used_pids and step['run_id'] not in used_run_ids,'child process/run reused across independent samples');used_pids.add(step['pid']);used_run_ids.add(step['run_id'])
   runtime=step['runtime_evidence'];require(runtime['loaded_executable_sha256']==sides[implementation] and runtime['loaded_mlx_sha256']==library,'actual loaded executable/library mismatch')
   require(runtime['core_ort_loaded'] is False and runtime['timing_root_trace']=='Noop' and runtime['timing_mlx_trace_enabled'] is False and runtime['experimental_or_cpu_override_flags']==[],'timing observer/ORT/override contamination')
   require(runtime['native_compute']=={'scope':'not_observed_during_timing'},'never fabricate native compute counts, including zero, in an unobserved timing role')
   r=pin(step['result'],True);require(r['pid']==step['pid'],'measurement result came from another process');require(r['status']=='passed','common benchmark failed')
   for key,value in {'scenario':'funded-window','model_form':MODEL,'owner_mode':'same','rows':64,'hidden':1024,'intermediate':16,'arm':arm,'route':route,'prime_rows':prime,'eligible_expert':1,'iterations':plan['iterations'],'warmup_rounds':plan['warmup_rounds'],'warmup_unit':'complete ABA round','arena_bytes_per_class':plan['arena_bytes']}.items():require(r.get(key)==value,f'result metadata mismatch: {key}')
   require(r.get('execution_role')=='measurement' and r['qualification_runs']==[] and r['qualification_trace'] is None,'timing process must be measurement-only Noop, without native/Root qualification observers')
   require(r['absolute_tolerance']==F32_ABS and r['relative_tolerance']==F32_REL,'numerical tolerance widened')
   require(r['variant_routes']==[route,route] and r['variant_changes']=='X only; router fixed within each runtime route','fixed-route ABA was replaced by a routing change')
   require(r['environment']==plan['environment'],'thread/runtime settings differ')
   require(len(r['setup'])==1 and r['setup'][0]['owner']==0,'one current Session/owner required')
   banks=r['setup'][0]['bank_manifest'];require(len(banks)==6 and {b['name'] for b in banks}=={'w1','s1','z1','w2','s2','z2'},'six real external banks required')
   for bank in banks:
    require(bank['view_offset']>0 and bank['view_bytes']>0 and bank['file_bytes']>=bank['view_offset']+bank['view_bytes'],'invalid external bank extent')
    require(all(re.fullmatch('[0-9a-f]{64}',bank[key]) for key in ['file_sha256','view_sha256']),'full-file and exact-view hashes both required')
   model=r['setup'][0]['serialized_model_sha256'];require(re.fullmatch('[0-9a-f]{64}',model) is not None,'serialized model hash missing')
   if model_reference is None:model_reference=model
   require(model==model_reference,'serialized model changed across implementations/cells')
   canonical=sorted(banks,key=lambda b:b['name'])
   if bank_reference is None:bank_reference=canonical
   require(canonical==bank_reference,'bank bytes/dtype/shape/location/offset/length changed across arms/cells/cohorts')
   def resource(snapshot):
    owners=snapshot['workspace_allocations'];require(len(owners)==1,'expected one actual retained Host workspace owner')
    o=owners[0];require(o['state']=='Live' and o['physical_bytes']>0 and o['charged_bytes']>0 and o.get('allocation_identity') and o.get('binding_identity'),'quota bytes or raw address alone are not physical owner evidence')
    require(snapshot['issuer_calls']==len(snapshot['issuer_requests_and_grants']),'issuer snapshot count mismatch')
    return o
   snapshots={s['phase']:s['resources'] for s in r['resource_snapshots']};require(len(snapshots)==len(r['resource_snapshots']),'duplicate timing resource snapshot')
   first=snapshots['first_current_session_run'];fo=resource(first);cold=snapshots['after_cold_setup'];require(first['issuer_calls']>cold['issuer_calls'],'first pool admission must be real, not vacuous counter')
   added=first['issuer_requests_and_grants'][cold['issuer_calls']:];require(any(x['granted_bytes']==x['preferred_bytes'] and x['granted_bytes']>=x['minimum_bytes'] for x in added),'Fresh admission did not grant its actual bounded preference')
   anchor=first
   if prime:
    anchor=snapshots['prime_current_session'];po=resource(anchor);require(po['allocation_identity']!=fo['allocation_identity'] and po['physical_bytes']>fo['physical_bytes'] and anchor['issuer_calls']>first['issuer_calls'],'prime did not grow genuine funded owner')
   for key in ['first_postprime_run','after_warm_samples']:
    current=snapshots[key];resource(current);require(current['issuer_calls']==anchor['issuer_calls'] and current['workspace_allocations']==anchor['workspace_allocations'],'warm shrink changed actual owner or issued new workspace funding')
   samples=r['samples'];require(len(samples)==plan['iterations']*3,'warm sample count incomplete')
   for i,sample in enumerate(samples):
    require(sample['phase']=='warm_aba' and sample['owner']==0 and sample['rows']==64 and sample['route']==route and sample['iteration']==i//3 and sample['variant']==[0,1,0][i%3],'only ordered warm ABA Session.run samples may enter primary data')
    require(ns(sample['wall_ns'],True)<=ns(step['elapsed_wall_ns'],True),'sample exceeds actual child wall extent');ns(sample['process_cpu_ns'])
   summary={}
   for variant in [0,1]:
    selected=[s for s in samples if s['variant']==variant];summary[str(variant)]={metric:statistics.median(ns(s[metric]) for s in selected) for metric in ['wall_ns','process_cpu_ns']}
   # Exact qualification sequence, including the independently checked prime shape.
   sequence=[('first_current_session_run',0,0,64,route)]+[('ordinary_body_warmup',0,v,64,'clustered') for v in [0,1,0]]+[('preprime_route_warmup',0,v,64,route) for v in [0,1,0]]
   if prime:sequence+=[('prime_current_session',0,0,512,route)]
   sequence+=[('first_postprime_run',0,0,64,route)]+[('postprime_warmup_aba',i,v,64,route) for i in range(plan['warmup_rounds']) for v in [0,1,0]]+[('warm_aba',i,v,64,route) for i in range(plan['iterations']) for v in [0,1,0]]
   qualification=qualification_index[(cell,implementation)];qr=pin(qualification['result'],True);require(qr['pid']==qualification['pid'],'qualification result came from another process')
   require(qr['status']=='passed' and qr['execution_role']=='qualification_only' and qr['samples']==[] and qr['transition_samples']==[],'qualification-only result must contain no performance samples')
   for key in ['scenario','model_form','owner_mode','rows','hidden','intermediate','arm','route','prime_rows','eligible_expert','iterations','warmup_rounds','warmup_unit','arena_bytes_per_class','absolute_tolerance','relative_tolerance','variant_routes','variant_changes','environment']:require(qr[key]==r[key],f'qualification settings do not match measured cell: {key}')
   settings={key:r[key] for key in ['rows','hidden','intermediate','arm','route','prime_rows','iterations','warmup_rounds','arena_bytes_per_class','owner_mode','environment']}
   settings_sha=hashlib.sha256(json.dumps(settings,sort_keys=True,separators=(',',':')).encode()).hexdigest()
   require(step['settings_sha256']==settings_sha==qualification['settings_sha256'],'explicit qualifier/timing settings link differs')
   require(len(qr['setup'])==1 and qr['setup'][0]['owner']==2 and qr['setup'][0]['execution_role']=='qualification','qualification must own a fresh separate Session')
   require(sorted(qr['setup'][0]['bank_manifest'],key=lambda b:b['name'])==canonical and qr['setup'][0]['serialized_model_sha256']==model,'qualification changed actual model or six external bank bytes/metadata')
   qe=qualification['runtime_evidence'];require(qe['loaded_executable_sha256']==sides[implementation] and qe['harness_sha256']==harness and qe['loaded_mlx_sha256']==library and qe['core_ort_loaded'] is False and qe['experimental_or_cpu_override_flags']==[],'qualification executable/harness/library/override identity differs')
   require(qe['native_compute']=={'scope':'observed_in_separate_qualification'} and qe['root_trace']=='Full','native observation scope must be separate untimed qualification')
   native=pin(qualification['native_trace'],True);ne=native if isinstance(native,list) else native['traceEvents'];require(all(e.get('pid',qualification['pid'])==qualification['pid'] for e in ne),'native trace process does not match its qualification receipt');native_counts=collections.Counter(e['name'] for e in ne);compute_count=sum(v for k,v in native_counts.items() if k.startswith('mlx.compute['))
   require(compute_count==0 if arm=='cpu' else compute_count>0 and native_counts['mlx.eval']>0,'actual native qualification contradicts placement; CPU cold compile may eval but must not Compute')
   q=qr['qualification_runs'];require(len(q)==len(sequence),'qualification sequence missing or contaminated')
   trace=pin(qualification['root_qualification_trace'],True);events=trace if isinstance(trace,list) else trace['traceEvents'];markers=[e for e in events if e['name'].startswith('calibration.run.')];require(len(markers)==len(sequence),'Root qualification marker count mismatch')
   qanchor=None;qfirst=None
   for index,(run,expected_run) in enumerate(zip(q,sequence)):
    phase,iteration,variant,rows,run_route=expected_run
    require((run['run_index'],run['phase'],run['iteration'],run['variant'],run['rows'],run['route'])==(index,phase,iteration,variant,rows,run_route),'qualification metadata/route/phase mismatch')
    marker=[e for e in markers if e['name']==f'calibration.run.{index}.{phase}.variant.{variant}'];require(len(marker)==1,'Root marker identity mismatch');marker=marker[0]
    inside=[e for e in events if e['ts']>=marker['ts'] and e['ts']+e.get('dur',0)<=marker['ts']+marker['dur']+1]
    decisions=[e['args'] for e in inside if e['name']=='cpu.expert.selection'];fragments=[e['args'] for e in inside if e['name']=='cpu.expert.fragment']
    require(decisions==run['group_decisions'],'summary group decisions do not match actual Root trace')
    expected_ids={0,1} if run_route=='dense' else {0,1,2};require({d['expert'] for d in decisions}==expected_ids and len(decisions)==len(expected_ids),'complete-group decision coverage wrong')
    histogram=dict(collections.Counter(f"expert={a['expert']};rows={a['rows']};target={str(a['target']).lower()}" for a in fragments));require(histogram==run['fragment_histogram'],'summary fragment histogram differs from actual Root events')
    for d in decisions:
     own=[a for a in fragments if a['expert']==d['expert']];expected_rows=rows if d['expert']==0 or run_route=='dense' else rows//4 if d['expert']==1 else rows*3//4
     require(d['rows']==expected_rows==sum(a['rows'] for a in own) and d['fragments']==len(own),'actual per-expert rows/fragments inconsistent')
     require(d['target']==(d['expert']==1 and arm=='mlx'),'ineligible/forcedCPU group selected target')
    require(all(a['outcome']=='ok' and a['target']==(a['expert']==1 and arm=='mlx') for a in fragments),'foreign work/outcome differs from declared arm')
    eligible=[a['rows'] for a in fragments if a['expert']==1]
    if run_route=='dense':expected_batches=[16]*(rows//16)
    elif run_route=='clustered':expected_batches=[16]*(rows//64)
    elif rows==512:
     require(sum(eligible)==128 and all(0<b<=16 for b in eligible),'prime actual fragments exceed audited body batch bound');expected_batches=eligible
    elif implementation=='candidate' and prime and phase in ['first_postprime_run','postprime_warmup_aba','warm_aba']:expected_batches=[16]
    else:expected_batches=[4]*4
    require(eligible==expected_batches,'wrong actual eligible fragment histogram for implementation/cell/phase; reject calibration rather than infer from rows')
    qs=run['resources_after_run'];qo=resource(qs)
    if phase=='first_current_session_run':qfirst=qs;qanchor=qs
    if phase=='prime_current_session':
     first_owner=resource(qfirst);require(qo['allocation_identity']!=first_owner['allocation_identity'] and qo['physical_bytes']>first_owner['physical_bytes'] and qs['issuer_calls']>qfirst['issuer_calls'],'qualification prime did not grow actual owner')
     qanchor=qs
    if phase in ['first_postprime_run','postprime_warmup_aba','warm_aba']:require(qs['issuer_calls']==qanchor['issuer_calls'] and qs['workspace_allocations']==qanchor['workspace_allocations'],'qualification warm owner/funding changed')
   row={'cohort':cohort_index+1,'cell':cell,'implementation':implementation,'run_id':step['run_id'],'process_medians':summary,'raw_warm_samples':samples,'native_compute_scope':'not observed during timing','separate_native_qualification':True,'qualification_run_id':qualification['run_id'],'qualification_native_compute_count':compute_count};processes.append(row);grouped[(cell,implementation)].append(row)
  points={'cohort':cohort_index+1,'cells':{}}
  for cell in CELLS:
   variants={}
   for variant in ['0','1']:
    values={side:{metric:[r['process_medians'][variant][metric] for r in grouped[(cell,side)]] for metric in ['wall_ns','process_cpu_ns']} for side in sides}
    ratio=Fraction(statistics.median(values['candidate']['wall_ns']))/Fraction(statistics.median(values['baseline']['wall_ns']));variants[variant]={'candidate_over_baseline':ratio,'gain':1-ratio,'process_vectors':values}
    if cell=='sparse_retained':
     for side in sides:
      a,b=values[side]['wall_ns'];aa.append({'cohort':cohort_index+1,'variant':variant,'implementation':side,'relative_drift':abs(Fraction(a)-Fraction(b))/Fraction(max(a,b))})
    elif cell=='fresh':fresh_changes.append(abs(ratio-1))
    elif ratio>1+Fraction(str(REGRESSION_LIMIT)):regressions.append({'cohort':cohort_index+1,'cell':cell,'variant':variant,'relative_regression':ratio-1})
   points['cells'][cell]=variants
  cohort_points.append(points)
 gains=[statistics.median(point['cells']['sparse_retained'][v]['gain'] for v in ['0','1']) for point in cohort_points];effect=statistics.median(gains);max_drift=max(x['relative_drift'] for x in aa);fresh=max(fresh_changes)
 confounding=[]
 if max_drift>Fraction(str(DRIFT_LIMIT)):confounding.append('AA/BB drift exceeds predeclared 5%')
 if fresh>Fraction(str(DRIFT_LIMIT)):confounding.append('Fresh movement exceeds predeclared 5%')
 if effect>0 and fresh>=effect/2:confounding.append('Fresh movement is at least half the primary effect')
 directional=all(point['cells']['sparse_retained'][v]['gain']>0 for point in cohort_points for v in ['0','1'])
 measured=not confounding and directional and effect>max(Fraction(str(MIN_EFFECT)),2*max_drift)
 for name,expected_hash in pins.items():require(digest(name)==expected_hash,'evidence mutated during analysis')
 def output_numbers(value):
  if isinstance(value,Fraction):return float(value)
  if isinstance(value,dict):return {k:output_numbers(v) for k,v in value.items()}
  if isinstance(value,list):return [output_numbers(v) for v in value]
  return value
 return output_numbers({'status':'valid','scope':'one predeclared N64/H1024/I16 three-cohort synchronous Session experiment; engineering acceptance, not statistical significance/general coefficients','measured_scoped_effect':'inconclusive' if confounding else 'measured_improvement' if measured else 'not_established','default_acceptance':bool(measured and not regressions),'default_rejection_reasons':regressions,'confounding':confounding,'primary_cohort_gains':gains,'median_primary_gain':effect,'all_variants_improved':directional,'max_AA_BB_relative_drift':max_drift,'max_Fresh_relative_movement':fresh,'thresholds':{'minimum_effect':MIN_EFFECT,'drift_limit':DRIFT_LIMIT,'regression_limit':REGRESSION_LIMIT},'sampling_unit':'independent cohort; inner ABA samples and variants are correlated repeated measurements','AA_BB':aa,'cohort_points':cohort_points,'processes':processes,'native_timing_counts':'not observed; actual Metal functional witness is separate, eight mandatory independent per-cell native qualifications never enter latency','hardware':hardware,'evidence_pins':pins})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('--output',required=True);a=p.parse_args()
 try:r=analyze(a.manifest)
 except (Invalid,KeyError,TypeError,ValueError) as error:r={'status':'invalid','error':str(error)}
 with Path(a.output).open('x') as out:json.dump(r,out,indent=2)
 raise SystemExit(0 if r['status']=='valid' else 1)
