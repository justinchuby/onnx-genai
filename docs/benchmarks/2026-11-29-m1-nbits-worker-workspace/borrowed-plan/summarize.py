from pathlib import Path
from statistics import median
import collections,json
import sys
root=Path(sys.argv[1] if len(sys.argv)>1 else '/tmp/nxrt-nbits-worker-probe')
r=json.loads((root/'receipt.json').read_text())
assert r.get('completed') and len(r['runs'])==16
processes=collections.defaultdict(list)
wall=collections.defaultdict(list)
for run in r['runs']:
 m,index,arm=(run[k] for k in ['rows','index','arm'])
 samples=collections.defaultdict(list)
 for line in (root/f'm{m}-{index}-{arm}.tsv').read_text().splitlines():
  row=line.split('\t')
  if row[0]=='sample': samples[tuple(row[1:4])].append((float(row[8]),float(row[7])))
 for key,values in samples.items():
  processes[(m,*key,arm)].append(median(v[0] for v in values))
  wall[(m,*key,arm)].append(median(v[1] for v in values))
print('| M | Case | K×N | Parent CPU ns | Head CPU ns | Ratio | Parent CPU range | Head CPU range | Parent/head wall ns |')
print('|---:|---|---:|---:|---:|---:|---:|---:|---:|')
for key in dict.fromkeys(key[:-1] for key in processes):
 a,b=(processes[(*key,arm)] for arm in ['parent','head'])
 assert len(a)==len(b)==4
 wa,wb=(median(wall[(*key,arm)]) for arm in ['parent','head'])
 m,case,k,n=key
 print(f'| {m} | {case} | {k}×{n} | {median(a):.1f} | {median(b):.1f} | {median(b)/median(a):.3f} | {min(a):.1f}–{max(a):.1f} | {min(b):.1f}–{max(b):.1f} | {wa:.1f}/{wb:.1f} |')
