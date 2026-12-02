from pathlib import Path
import os,sys,stat,json,hashlib,tarfile,gzip,importlib.util,subprocess,time
D=Path('/private/tmp');target=D/'nxrt-mp4-multiedit-target';dest=D/'nxrt-workflow-squeeze-tokenizer-r7-executable-preservation';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();s=importlib.util.spec_from_file_location('locking',D/'nxrt-regex-hostlock-20261130.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def probe():
 lines=subprocess.check_output(['ps','eww','-axo','pid=,command='],text=True).splitlines();found=[]
 for line in lines:
  pid,_,cmd=line.strip().partition(' ')
  if pid.isdigit()and int(pid)!=os.getpid()and str(target)in cmd:found.append(int(pid))
 ls=subprocess.run(['lsof','-t','+D',str(target)],capture_output=True,text=True);assert ls.returncode in(0,1),ls.stderr;ids=[int(x)for x in ls.stdout.split()if x.isdigit()];assert not found and not ids,(found,ids);return {'ps':found,'lsof':ids,'at':time.time()}
def fact(p):
 st=p.stat();return {'device':st.st_dev,'inode':st.st_ino,'mode':st.st_mode,'nlink':st.st_nlink,'bytes':st.st_size,'sha256':sha(p)}
with m.HostLock():
 probes=[probe(),probe()];assert not dest.exists();dest.mkdir();r7=json.load(open(D/'nxrt-workflow-squeeze-tokenizer-r7-receipt.json'));r6=json.load(open(D/'nxrt-squeeze-symbolic-final-r6-receipt.json'));assert r7['status']=='passed'and r6['status']=='passed';rows=[];lost=[]
 for run,r in [('r7',r7),('r6',r6)]:
  for cohort,v in r['binary_admissions'].items():
   p=Path(v['path']);f=fact(p)
   if f['sha256']!=v['sha256']:
    assert run=='r6';lost.append({'run':run,'cohort':cohort,'path':str(p),'execution_time_sha256':v['sha256'],'current_sha256':f['sha256']});continue
   rows.append({'run':run,'cohort':cohort,'original_path':str(p),'member':run+'-'+cohort,'facts':f})
 assert len(rows)==14 and len(lost)==4
 archive=dest/'actual-executables.tar.gz'
 with archive.open('wb')as raw:
  with gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=1,mtime=0)as gz:
   with tarfile.open(fileobj=gz,mode='w')as t:
    for row in rows:
     p=Path(row['original_path']);assert fact(p)==row['facts'];t.add(p,arcname=row['member'],recursive=False);assert fact(p)==row['facts']
 verified=[]
 with tarfile.open(archive,'r:gz')as t:
  members=t.getmembers();assert [x.name for x in members]==[x['member']for x in rows]
  for item,row in zip(members,rows):
   assert item.isfile()and item.size==row['facts']['bytes'];h=hashlib.sha256();f=t.extractfile(item)
   while chunk:=f.read(1024*1024):h.update(chunk)
   assert h.hexdigest()==row['facts']['sha256'];verified.append(item.name)
 for row in rows:assert fact(Path(row['original_path']))==row['facts']
 result={'status':'naturally-completed-14-exact-members','probes':probes,'archive':str(archive),'archive_bytes':archive.stat().st_size,'archive_sha256':sha(archive),'files':rows,'verified_members':verified,'four_missing_r6_original_bytes':lost,'scope':'Actual new R7 and surviving R6 bytes preserved. Four overwritten old R6 binaries are not reconstructed or inferred from current binaries. No target copy/new target/retirement.','closed':time.time()};(dest/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');print({'status':result['status'],'archive_bytes':result['archive_bytes'],'members':len(rows),'missing_old':len(lost)},flush=True)
