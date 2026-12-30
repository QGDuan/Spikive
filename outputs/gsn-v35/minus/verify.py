"""Receipt and event checks, including bit order. This check uses no SAM reference files."""
from common import *
import csv
lock=js(P/'locked.json');proof=js(P/'release.json');assert proof['lock']==sha_file(P/'locked.json')
assert all(sha_file(H/'code'/p)==h for p,h in lock['upstream'].items())
assert all(sha_file(P/p)==h for p,h in lock['code'].items())
assert lock['worker']==sha_file(O/'gsn-v34/ray/worker29.js')and proof['predictor']==sha_file(P/'decode.cjs')
seeds=O/'gsn-v33/judge/legacy/seeds.json';assert sha_file(seeds)==proof['seeds']
records=[];seen=0;observed=0
for r in proof['models']:
 s=r['scene'];p=P/f'weights/{s}.json';assert sha_file(p)==lock['models'][s]
 meta=js(p);x,f,g=graph(s);n=len(x);seen+=n;observed+=meta['n_valid']
 for k,q in [('codes',R/f'synapse/{s}.idx'),('W',R/f'synapse/{s}.aff'),('time',P/f'time12/{s}_sam2.json'),('end',P/f'end14/{s}_sam2.json')]:assert meta[k]==sha_file(q)
 assert sha(x)==meta['xyz_sha']and sha(f)==meta['feature_sha']and sha(g)==meta['adj_sha']
 d=P/f'predictions/{s}.npz';assert r['sha']==sha_file(d)
 codes=np.fromfile(R/f'synapse/{s}.idx','<u2');assert np.array_equal(codes>0,np.einsum('ij,ij->i',f,f)>.5)
 with np.load(d,allow_pickle=False)as z:
  assert z.files==['Cut14'];a=z['Cut14']
 assert sha(a)==r['packed_sha']and a.dtype==np.uint8 and a.shape==(r['points'],(n+7)//8)
 e=js(P/f'events/{s}.json')['events'];assert len(e)==len(a)
 for point,row,bits in zip(js(seeds)[s],e,a):
  seed=row['seed'];q=row['q'];assert q==point['q']and seed==point['seed']
  b=np.unpackbits(bits);assert not b[n:].any()and int(b.sum())==row['count']and sha(bits)==row['member_sha']and b[seed]
  v=row['events'];assert v['terminal']==v['terminalStop']+v['terminalWait']and row['count']==1+v['terminal']+v['same']+v['cross']
  assert row['waves'][-1]==row['count']and (codes[seed]>0)==row['valid']
  records.append(dict(scene=s,q=q,seed=seed,valid=row['valid'],members=row['count'],anchor_ms=row['anchor'],pulse_ms=row['propagation'],total_ms=row['ms'],**v))
assert len(records)==71
with (P/'events.csv').open('w')as stream:
 w=csv.DictWriter(stream,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
sums={k:sum(r[k]for r in records)for k in ['valid','members','same','cross','terminal','terminalStop','terminalWait','stop','wait','events','touched','invalid']}
q_ms={k:np.percentile([r[k]for r in records],[50,95,99,100]).tolist()for k in ['anchor_ms','pulse_ms','total_ms']}
report=dict(n=seen,valid=observed,points=len(records),hash_csv=sha_file(P/'events.csv'),aggregate=sums,quantile_ms=q_ms)
save(P/'diagnostics.json',report);print(report)
