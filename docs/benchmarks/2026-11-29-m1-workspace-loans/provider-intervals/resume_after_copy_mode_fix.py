import os,sys,json,hashlib,subprocess,shutil
from pathlib import Path
root=Path('/tmp/nxrt-control-flow-weight-sharing')
report=Path('/tmp/nxrt-workspace-loan-probe')
fd=int(os.environ['NXRT_VALIDATION_LOCK_FD']);assert os.fstat(fd).st_ino==344052582
os.environ.update(RAYON_NUM_THREADS='1',ONNX_GENAI_CPU_DECODE_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
def command(cmd):return subprocess.run(cmd,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,pass_fds=(fd,))
def save():(report/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
receipt=json.loads((report/'receipt.json').read_text());assert receipt['build']['exit_code']==0 and not receipt['runs']
binary=report/'probe-bin';assert hashlib.sha256(binary.read_bytes()).hexdigest()==receipt['binary_sha256']
for path,h in receipt['source_sha256'].items():assert hashlib.sha256((root/path).read_bytes()).hexdigest()==h,path
binary.chmod(0o755);receipt['resumed_after_executable_copy_mode_fix']=True;save()
p=command([str(binary),'--smoke']);(report/'smoke.tsv').write_text(p.stdout);(report/'smoke.stderr').write_text(p.stderr)
receipt['smoke_exit_code']=p.returncode;save()
if p.returncode:print(p.stderr[-6000:]+p.stdout[-4000:],flush=True);sys.exit(p.returncode)
assert sum(line.startswith('sample\t') for line in p.stdout.splitlines())==27
for index,rotation in enumerate([0,1,1,0,1,0,0,1]):
 print({'stage':'measure','process':index,'rotation':rotation},flush=True)
 before=command(['/bin/ps','-axo','pid,ppid,time,comm']);assert before.returncode==0,before.stderr
 (report/f'{index}-host-before.txt').write_text(before.stdout)
 p=command([str(binary),f'--rotation={rotation}'])
 (report/f'{index}.tsv').write_text(p.stdout);(report/f'{index}.stderr').write_text(p.stderr)
 after=command(['/bin/ps','-axo','pid,ppid,time,comm']);assert after.returncode==0,after.stderr
 (report/f'{index}-host-after.txt').write_text(after.stdout)
 receipt['runs'].append({'index':index,'rotation':rotation,'exit_code':p.returncode});save()
 if p.returncode:print(p.stderr[-6000:]+p.stdout[-4000:],flush=True);sys.exit(p.returncode)
 assert sum(line.startswith('sample\t') for line in p.stdout.splitlines())==135
 assert sum(line.startswith('issuer\t') for line in p.stdout.splitlines())==85
for path,h in receipt['source_sha256'].items():assert hashlib.sha256((root/path).read_bytes()).hexdigest()==h,path
receipt['completed']=True;save();print({'stage':'complete','directory':str(report)},flush=True)
