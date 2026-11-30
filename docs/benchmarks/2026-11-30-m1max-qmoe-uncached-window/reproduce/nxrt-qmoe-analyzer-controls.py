from pathlib import Path
import json,subprocess,sys
root=Path('/tmp/nxrt-qmoe-uncached-analyzer-controls');root.mkdir(exist_ok=False)
results=[]
cases=[('null',1,1,False,True,'unresolved'),('reduction',.8,1,False,True,'reduction'),('increase',1.2,1,False,True,'increase'),('repeat_noise',1,1,True,True,'unqualified'),('efficiency',1,.5,False,True,'unqualified'),('bad_provenance',1,1,False,False,None)]
for name,factor,efficiency,noise,valid,expected in cases:
 folder=root/name;folder.mkdir();runs=[]
 for index,arm in enumerate(['baseline','candidate','candidate','baseline','candidate','baseline','baseline','candidate']):
  for experts in [1,4]:
   stem=f'{index}-{arm}-e{experts}';lines=[]
   for sample in range(5):
    for case,repeat in [('qmoe_scalar_control',0),('qmoe_inline_run_and_output_drop',0),('qmoe_inline_run_and_output_drop',1),('qmoe_scalar_control',1)]:
     value=1000.
     if case!='qmoe_scalar_control':
      if arm=='candidate':value*=factor
      if noise and repeat:value*=1.2
     cpu=value*efficiency if case!='qmoe_scalar_control' else value
     lines.append(f'sample\t{case}\t{experts}\t4\t{sample}\t100\t{value}\t{cpu}')
   (folder/(stem+'.tsv')).write_text('\n'.join(lines)+'\n');runs.append({'index':index,'arm':arm,'experts':experts,'stem':stem})
 (folder/'receipt.json').write_text(json.dumps({'synthetic':True,'kind':'null' if name=='null' else 'comparison','comparison_valid':valid,'runs':runs}))
 p=subprocess.run([sys.executable,'/tmp/nxrt-analyze-qmoe-uncached-window.py',str(folder)],capture_output=True,text=True)
 if expected is None:assert p.returncode!=0 and 'invalid comparison' in p.stderr+p.stdout
 else:
  assert p.returncode==0,p.stderr
  rows=json.loads((folder/'analysis.json').read_text())['intervals'];assert len(rows)==4 and all(row['result']==expected for row in rows),(name,rows)
 results.append({'synthetic_case':name,'expected':expected,'exit_code':p.returncode,'passed':True})
(root/'controls.json').write_text(json.dumps(results,indent=2)+'\n');print({'synthetic_controls_passed':len(results),'receipt':str(root/'controls.json')})
