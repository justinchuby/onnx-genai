import gzip, hashlib, json, os, pathlib, plistlib, re, subprocess, time
root=pathlib.Path('docs/benchmarks/2026-12-08-coarse-expert-staging').resolve()
executables={
 'baseline':pathlib.Path('/tmp/nxrt-complete-experts-20261208/expert_cost_calibration'),
 'candidate':pathlib.Path('/tmp/nxrt-coarse-staging-candidate-20261208/expert_cost_calibration')}
plugin=pathlib.Path('/private/tmp/nxrt-qwen4-regional-mlx-target/release/libonnxruntime_mlx_ep.dylib')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
binary_shas={'baseline':'3766619907ddf50222e4a2b48eb16cf51911935046a3abb29f89eaee54927467','candidate':'57a6b165af586e38a899140c5fddfd77453ab7e0b2a88a90d7f4ee238d513866'}
plugin_sha='db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a'
assert all(sha(p)==binary_shas[name] for name,p in executables.items()) and sha(plugin)==plugin_sha
assert not (root/'receipt.json').exists()
env=os.environ.copy()
for key in ['RAYON_NUM_THREADS','ONNX_GENAI_CPU_DECODE_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS']:env[key]='1'
for key in ['ONNXRUNTIME_EP_MLX_TRACE','ONNX_GENAI_PROFILE_OPS','ONNXRUNTIME_EP_MLX_EXPERIMENTAL_BLOCK16_GEMV','ONNXRUNTIME_EP_MLX_NO_COMPILE','ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE','ONNXRUNTIME_EP_MLX_NO_EXACT_QGEMV']:env.pop(key,None)
env['ONNX_GENAI_ORT_LIB']='/tmp/nxrt-intentionally-missing-ort/libonnxruntime.dylib'
env['NXRT_CPU_GEMM_BACKEND']='auto'
meta={'binary_sha256':binary_shas,'plugin_sha256':plugin_sha,'protocol_sha256':sha(root/'PROTOCOL.md'),'runner_sha256':sha(pathlib.Path(__file__)),'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'lock_inode':os.stat('/tmp/onnx-genai-hostlock-darwin.flock').st_ino,'environment':{k:env.get(k) for k in ['RAYON_NUM_THREADS','ONNX_GENAI_CPU_DECODE_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','NXRT_CPU_GEMM_BACKEND','ONNX_GENAI_ORT_LIB','ONNX_GENAI_WEIGHT_OFFLOAD','ONNX_GENAI_WEIGHT_OFFLOAD_PREFETCH']},'runs':[]}

def snapshot():
    rows=[]
    ps=subprocess.check_output(['ps','-axo','pid=,ppid=,time=,comm='],text=True)
    for line in ps.splitlines():
        cols=line.split(None,3)
        if len(cols)!=4:continue
        pid,ppid,cpu,command=cols
        seconds=0.
        for part in cpu.split(':'):seconds=seconds*60+float(part)
        rows.append({'pid':int(pid),'ppid':int(ppid),'cpu_seconds':seconds,'command_sha256':hashlib.sha256(command.encode()).hexdigest(),'known_build_or_inference':bool(re.search(r'cargo|rustc|llama|profile_native|expert_cost_calibration',command,re.I))})
    result={'timestamp_ns':time.time_ns(),'processes':rows,'agx_device_utilization_pct':None}
    raw=subprocess.run(['ioreg','-a','-r','-c','AGXAccelerator','-d','1'],capture_output=True)
    if raw.returncode==0:
        devices=plistlib.loads(raw.stdout)
        gauges=[d.get('PerformanceStatistics',{}).get('Device Utilization %') for d in devices]
        gauges=[g for g in gauges if isinstance(g,(int,float))]
        if gauges:result['agx_device_utilization_pct']=max(gauges)
    return result

def child(build,rows,arm,cached,label,qualification):
    exe=executables[build]
    assert sha(exe)==binary_shas[build] and sha(plugin)==plugin_sha
    command=[str(exe),'--arm',arm,'--rows',str(rows),'--hidden','512','--intermediate','512','--eligible-experts','0,1,2','--scenario','funded-window','--warmup',('3' if qualification else ('100' if arm=='mlx' else '8')),'--iterations',('2' if qualification else '20'),'--plugin',str(plugin),'--output',str(root/(label+'.json'))]
    local=env.copy()
    if cached:command+=['--cache-mib','8']
    if qualification:
        command+=['--qualification-only','--trace',str(root/(label+'.trace.json'))]
        local['ONNXRUNTIME_EP_MLX_TRACE']=str(root/(label+'.native.trace.json'))
    before=snapshot()
    with (root/(label+'.stdout')).open('w') as out,(root/(label+'.stderr')).open('w') as err:
        completed=subprocess.run(command,env=local,stdout=out,stderr=err)
    after=snapshot()
    with gzip.GzipFile(filename=str(root/(label+'.host.json.gz')),mode='wb',mtime=0) as f:f.write(json.dumps({'before':before,'after':after},separators=(',',':')).encode())
    meta['runs'].append({'label':label,'build':build,'qualification':qualification,'rows':rows,'arm':arm,'cached':cached,'command':command,'returncode':completed.returncode})
    (root/'receipt.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(label,'exit',completed.returncode,flush=True)
    if completed.returncode:raise SystemExit(completed.returncode)
    value=json.loads((root/(label+'.json')).read_text())
    assert value['status']=='passed'
    assert value['eligible_experts']==[0,1,2] and value['eligible_rows']==2*rows
    assert value['variant_changes']=='X only; router fixed within each runtime route'
    if qualification:assert value['samples']==[] and value['qualification_runs']
    else:assert len(value['samples'])==60 and value['qualification_runs']==[]

arms=[('cpu',False),('cpu',True),('mlx',False),('mlx',True)]
for build in ['baseline','candidate']:
    for rows in [8,64]:
        for arm,cached in arms:child(build,rows,arm,cached,f'q-{build}-r{rows}-{arm}-'+('cached' if cached else 'cost'),True)
positions=['baseline','candidate','candidate','baseline','candidate','baseline','baseline','candidate']
rotations=[0,0,1,1,0,0,1,1]
for position,(build,offset) in enumerate(zip(positions,rotations)):
    for rows in [8,64]:
        for arm,cached in arms[offset:]+arms[:offset]:
            child(build,rows,arm,cached,f'p{position}-{build}-r{rows}-{arm}-'+('cached' if cached else 'cost'),False)
print('Completed 16 Full qualifications and all 64 two-build timed processes',flush=True)
