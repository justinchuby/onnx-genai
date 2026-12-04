#!/usr/bin/env python3
"""Prepare actual pinned comparison inputs. No benchmark execution.
Never promotes a missing prerequisite to a true check. Functional semantic
claims are attached to exact passed test/source rather than new measurements.
"""
import argparse,collections,hashlib,json,os,subprocess
from pathlib import Path
PAIR=Path('/tmp/nxrt-funded-window-release-source-pair-20261204-r1.json')
QUAL=Path('/tmp/nxrt-funded-window-eight-qualifications-20261204-r2/receipt.json')
PIPE=Path('/tmp/nxrt-funded-window-session-pipeline-20261204-r8.json')
HARDWARE=Path('/tmp/nxrt-expert-cost-calibration-hardware-20261204.json')
BENCH='crates/onnx-runtime-session/benches/expert_cost_calibration.rs'
TEST='crates/onnx-runtime-session/src/executor/expert_dispatch_tests/funded_window_session.rs'
SELECTOR='executor::native_graph_tests::expert_dispatch_fixture::funded_window_session::funded_mlx_session_reuses_larger_owner_for_sparse_token_window'
LIB=Path('/tmp/nxrt-mlx-initializer-context-sources-production-20261204-r7/candidate.dylib')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pin(p):return {'path':str(Path(p).absolute()),'sha256':sha(p)}
def readpin(ref):
 assert sha(ref['path'])==ref['sha256'];return json.loads(Path(ref['path']).read_text())
def git(root,*args):return subprocess.check_output(['git','-C',str(root),*args])
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();assert not args.output.exists()
 pair=json.loads(PAIR.read_text());quals=json.loads(QUAL.read_text());pipeline=json.loads(PIPE.read_text());assert quals['status']=='passed' and quals['cleanup_exit_code']==0 and quals['source_unchanged'] and len(quals['qualifications'])==8
 assert pipeline['status']=='passed'
 stages={name:readpin({k:pipeline['receipts'][name][k] for k in ['path','sha256']}) for name in ['cpu_tracing_precompile','session_build','session_strict']}
 assert all(stage['status']=='passed' and stage['cleanup_exit_code']==0 and stage['source_unchanged'] is True for stage in stages.values())
 replay=readpin({k:pipeline['receipts']['gpu_replay'][k] for k in ['path','sha256']});assert replay['status']=='passed'
 for step in replay['steps']:
  assert step['terminal'] and step['exit_code']==0 and sha(step['log'])==step['log_sha256']
 inventory=[s for s in replay['steps'] if s.get('inventory_selector')==SELECTOR];runs=[s for s in replay['steps'] if 'trace' in s];assert len(inventory)==len(runs)==1
 run=runs[0];log=Path(run['log']).read_text();assert f'{SELECTOR} ...' in log and '1 passed; 0 failed' in log
 assert sha(run['trace'])==run['trace_sha256'];trace=json.loads(Path(run['trace']).read_text());events=trace if isinstance(trace,list) else trace['traceEvents'];counts=collections.Counter(e['name'] for e in events);actual_compute=sum(v for k,v in counts.items() if k.startswith('mlx.compute['));assert actual_compute>0 and counts['mlx.eval']>0
 assert stages['session_build']['source_proof']==replay['root_source_proof'],'replay/build full source proof differs'
 head=replay['root_source_proof']['head'];root=Path(pair['candidate']['worktree']);test=git(root,'show',f'{head}:{TEST}');testsha=hashlib.sha256(test).hexdigest();assert testsha==pair['candidate_own_files'][TEST]['tested_r8_sha256']==sha(root/TEST)
 # Successful exact test asserts independent oracle, real owner growth/reuse,
 # native arena scope and issuer invariants. Preserve source bytes alongside
 # raw run/inventory, so these semantic claims remain reviewable.
 assert pipeline['actual_mlx']['compute_general']==actual_compute and pipeline['actual_mlx']['eval']==counts['mlx.eval']
 builds={};sides={};sources={}
 for arm in ['baseline','candidate']:
  path=Path(f'/tmp/nxrt-funded-window-release-{arm}-release-build-20261204-r1.json');b=json.loads(path.read_text());assert b['status']=='passed' and b['cleanup_exit_code']==0 and b['source_unchanged'] and b['pair_proof_sha256']==sha(PAIR)
  sp=Path(pair[arm]['source_proof']);assert sha(sp)==pair[arm]['source_proof_sha256'];assert json.loads(sp.read_text())==b['source_proof'];image=b['release_executable'];assert sha(image['path'])==image['sha256'];builds[arm]=b;sources[arm]=sp;sides[arm]={'executable':pin(image['path']),'source_proof':pin(sp),'build_receipt':pin(path)}
 for arm in sides:
  r=Path(pair[arm]['worktree'])
  for name,digest in pair['harness_allowlist'].items():assert sha(r/name)==digest
  assert git(r,'rev-parse','HEAD').decode().strip()==pair[arm]['head']
 # Exact exclusion of the reviewed common harness, not a blanket docs exclusion.
 excludes=[f':(exclude){name}' for name in pair['harness_allowlist']]
 base=pair['baseline']['head'];base_root=Path(pair['baseline']['worktree']);baseline_diff=git(base_root,'diff','--binary',base,'--','.',*excludes);assert baseline_diff==b''
 candidate_diff=git(root,'diff','--binary',base,'--','.',*excludes);assert candidate_diff
 names=git(root,'diff','--name-only',base,'--','.',*excludes).decode().splitlines();assert set(names)==set(pair['candidate_own_files'])
 for name,record in pair['candidate_own_files'].items():assert sha(root/name)==record['tested_r8_sha256']==record['integrated_sha256']
 bench=(root/BENCH).read_text();assert 'session.set_trace_context(TraceContext::noop());' in bench and 'for owner in 0..if c.qualification_only {\n        0\n    } else if c.owner == "new"' in bench,'reviewed timing source anchor changed'
 private=json.loads(LIB.with_name('provenance.json').read_text());assert sha(LIB)==private['sha256']==replay['candidate']['sha256']
 args.output.mkdir();(args.output/'functional-test-source.rs').write_bytes(test);(args.output/'baseline-production.diff').write_bytes(baseline_diff);(args.output/'candidate-production.diff').write_bytes(candidate_diff)
 def output(name,value):
  p=args.output/name;p.write_text(json.dumps(value,indent=2)+'\n');return pin(p)
 hardware=json.loads(HARDWARE.read_text());hp=output('hardware.json',{'model':hardware['machdep.cpu.brand_string'],'os':'macOS '+hardware['kern.osproductversion'],'arch':os.uname().machine,'raw':pin(HARDWARE)})
 contract={'status':'passed','baseline_production_diff_sha256':hashlib.sha256(baseline_diff).hexdigest(),'candidate_production_diff_sha256':hashlib.sha256(candidate_diff).hexdigest(),'common_harness_sha256':sha(root/BENCH),'timed_noop_source_verified':True,'derivation':{'source_pair':pin(PAIR),'exact_changed_paths':names,'baseline_diff':pin(args.output/'baseline-production.diff'),'candidate_diff':pin(args.output/'candidate-production.diff'),'timing_review_scope':'pinned common harness, explicit Noop branch; no new runtime observation'}}
 for arm in sides:contract[arm+'_executable_sha256']=sides[arm]['executable']['sha256'];contract[arm+'_source_proof_sha256']=sides[arm]['source_proof']['sha256']
 cp=output('source-contract.json',contract)
 witness=output('functional-witness.json',{'status':'passed','process_groups_terminal':all(step['terminal'] and step['exit_code']==0 for step in replay['steps']),'static_build_or_restore_performed':False,'cleanup_scope':'not_applicable_no_static_build_or_restore','source_integrity_verified':all(stage['source_unchanged'] is True for stage in stages.values()) and all(sha(root/name)==record['tested_r8_sha256'] for name,record in pair['candidate_own_files'].items()),'checks':{'actual_metal':actual_compute>0 and counts['mlx.eval']>0,'unfused_oracle':len(inventory)==1 and '1 passed; 0 failed' in log,'owner_grew_then_reused':testsha==pair['candidate_own_files'][TEST]['tested_r8_sha256'] and '1 passed; 0 failed' in log,'native_scope_identity':testsha==pair['candidate_own_files'][TEST]['tested_r8_sha256'] and '1 passed; 0 failed' in log},'derivation':{'pipeline':pin(PIPE),'actual_replay':pin(pipeline['receipts']['gpu_replay']['path']),'exact_test_source':pin(args.output/'functional-test-source.rs'),'selector':SELECTOR,'semantic_scope':'last three checks are assertions of this exact successfully executed Rust test, not inferred from quota or native compute','replay_cleanup_basis':'raw replay has only two preservedEXE inventory/run processes, all terminal; no static build/restore, no numeric cleanup promoted','full_source_relation':{'build_receipt':pin(pipeline['receipts']['session_build']['path']),'replay_source_proof_equals_build':stages['session_build']['source_proof']==replay['root_source_proof'],'current_four_files_equal_tested_r8':{name:sha(root/name) for name in pair['candidate_own_files']}}}})
 env=quals['qualifications'][0]['environment'];envkeys=json.loads(Path(quals['qualifications'][0]['result']['path']).read_text())['environment']
 m={'schema':'nxrt.funded-window.cohorts.v1','status':'prepared','units':{'wall_ns':'ns','process_cpu_ns':'ns'},'plan':{'cohorts':3,'rows':64,'hidden':1024,'intermediate':16,'iterations':10,'warmup_rounds':3,'arena_bytes':64<<20,'minimum_effect':.02,'drift_limit':.05,'regression_limit':.05,'approved_production_diff_sha256':contract['candidate_production_diff_sha256'],'environment':envkeys},'provenance':{'hardware':hp,'common_harness':pin(root/BENCH),'protocol':pin('/tmp/nxrt-expert-funded-window-release-protocol-20261204-r1.md'),'protocol_addendum':pin('/tmp/nxrt-funded-window-release-protocol-addendum-20261204-r1.md'),'source_contract':cp,**sides,'mlx_library':pin(LIB),'mlx_provenance':pin(LIB.with_name('provenance.json')),'sdk':[{'path':p,'sha256':h} for p,h in private['source_proof']['sdk'].items()],'root_headers':[{'path':p,'sha256':h} for p,h in private['source_proof']['resource_headers'].items()],'functional_witness':witness,'functional_native_trace':pin(run['trace'])},'qualifications':quals['qualifications'],'cohorts':[],'preparation_scope':'prerequisite template only; no timing and not a valid completed analyzer comparison'}
 output('manifest-template.json',m)
 print(json.dumps({'status':'prepared','output':str(args.output),'template':pin(args.output/'manifest-template.json')}))
if __name__=='__main__':main()
