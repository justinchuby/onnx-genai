"""Bounded retained-source evidence IO; mathematics lives separately."""
import os,stat,hashlib
from pathlib import Path
LIMIT=64*1024**2
def digest(raw):return hashlib.sha256(raw).hexdigest()
def tiny(path):
    with Path(path).open('rb') as stream:
        before=os.fstat(stream.fileno());assert stat.S_ISREG(before.st_mode) and 0<before.st_size<=LIMIT, ('tiny source/observations require regular positive bounded file',str(path),before.st_mode,before.st_size,LIMIT)
        raw=stream.read(LIMIT+1);after=os.fstat(stream.fileno())
        stamp=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        assert stamp(before)==stamp(after) and len(raw)==before.st_size and len(raw)<=LIMIT, ('tiny file changed or extent differs',str(path),stamp(before),stamp(after),len(raw),LIMIT)
        return raw

def source_bytes(reader,path):
    with reader.open_source_descriptor() as fd:
        before=os.fstat(fd);assert stat.S_ISREG(before.st_mode) and 0<before.st_size<=LIMIT, ('retained source requires regular positive bounded file',str(path),before.st_mode,before.st_size,LIMIT)
        raw=os.pread(fd,LIMIT+1,0);after=os.fstat(fd)
        stamp=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        matches=reader.source_matches_path()
        assert stamp(before)==stamp(after)==reader.source_identity and len(raw)==before.st_size and matches, ('retained source identity/extent/path differs',str(path),stamp(before),stamp(after),reader.source_identity,len(raw),matches)
        return raw
