import hashlib,importlib.util,json,os,re,shutil,signal,subprocess,time,unittest
from pathlib import Path
SCRIPT=Path('/tmp/test_nxrt_funded_window_long_analyzer_20261204_r1.py');ANALYZER=Path('/tmp/nxrt-funded-window-long-analyze-20261204-r1.py');PROTOCOL=Path('/tmp/nxrt-funded-window-long-protocol-20261204-r1.md');REPORT=Path('/tmp/nxrt-funded-window-long-preparation-20261204-r1.json');OUT=Path('/tmp/nxrt-funded-window-long-synthetic-20261204-r1.json');LOG=OUT.with_suffix('.log');FLOOR=3758096384;GROWTH=536870912
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not OUT.exists() and not LOG.exists();report=json.loads(REPORT.read_text())
for ref in report['files']:assert sha(ref['path'])==ref['sha256'],ref['path']
fd=int(os.environ['NXRT_VALIDATION_LOCK_FD']);generation_path=Path('/tmp/onnx-genai-hostlock-darwin.generation.json');generation=json.loads(generation_path.read_text());generation_sha=sha(generation_path)
initial=shutil.disk_usage('/tmp').free;assert initial>=FLOOR+GROWTH
pins={str(p):sha(p) for p in [SCRIPT,ANALYZER,PROTOCOL,REPORT,Path(__file__)]}
def guard():
 assert json.loads(generation_path.read_text())==generation and sha(generation_path)==generation_sha
 assert os.fstat(fd).st_ino==os.stat(generation['path']).st_ino==generation['inode']==350964014
 free=shutil.disk_usage('/tmp').free;assert free>=FLOOR and initial-free<=GROWTH
 for p,digest in pins.items():assert sha(p)==digest
 assert not LOG.exists() or LOG.stat().st_size<=67108864
spec=importlib.util.spec_from_file_location('inventory',SCRIPT);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);suite=unittest.defaultTestLoader.loadTestsFromModule(module)
def identities(s):
 result=[]
 for t in s:
  if isinstance(t,unittest.TestSuite):result+=identities(t)
  else:result.append('.'.join(t.id().split('.')[-2:]))
 return result
names=identities(suite);assert len(names)==len(set(names))==21
receipt={'status':'starting','scope':'synthetic only; no inference/build/source edits','inventory':names,'pins':pins,'lock':generation,'initial_free_bytes':initial}
def save():OUT.write_text(json.dumps(receipt,indent=2)+'\n')
save();child=None
try:
 guard();started=time.monotonic()
 with LOG.open('x') as stream:
  child=subprocess.Popen(['python3',str(SCRIPT),'-v'],stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
  receipt['pid']=child.pid;save()
  while child.poll() is None:
   guard()
   if time.monotonic()-started>180:raise TimeoutError('synthetic guard180s; do not retry automatically')
   time.sleep(.25)
  receipt['exit_code']=child.wait()
 text=LOG.read_text();assert receipt['exit_code']==0,text[-6000:]
 assert re.search(r'Ran 21 tests in [0-9.]+s',text) and re.search(r'(?m)^OK$',text)
 actual=re.findall(r'(?m)^\w+ \(__main__\.(\w+\.\w+)\) .*? \.\.\. ok$',text)
 # Python3.14 verbose names may omit the duplicated method prefix description.
 if len(actual)!=21:actual=re.findall(r'(?m)^\w+ \(__main__\.(\w+\.\w+)\) \.\.\. ok$',text)
 assert len(actual)==21 and set(actual)==set(names),(len(actual),text[-4000:])
 receipt.update(status='passed',tests=21,inventory_matched=True,source_unchanged=True,cleanup_exit_code=0,log={'path':str(LOG),'sha256':sha(LOG)});guard();save()
except BaseException as e:receipt.update(status='failed',error=repr(e));save();raise
finally:
 if child and child.poll() is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=5)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 receipt['process_terminal']=child is None or child.poll() is not None;save()
