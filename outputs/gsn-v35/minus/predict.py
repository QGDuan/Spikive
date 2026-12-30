"""Locked single-click inference. No adjudication image or target prompt is read here."""
from common import *
import base64,subprocess
from concurrent.futures import ThreadPoolExecutor
dest=P/'predictions';dest.mkdir(exist_ok=True)
def decode(item):
 s,rows=item;rows=sorted(rows,key=lambda r:r['q'])
 assert all(i==r['q']and r['geometry']=='V14'and r['teacher']=='sam2'and r['scene']==s for i,r in enumerate(rows))
 seeds=[r['seed']for r in rows]
 z=json.loads(subprocess.check_output(['node',P/'decode.cjs'],input=json.dumps(dict(scene=s,seeds=seeds)).encode()))
 n=z['n'];events=z['events'];assert len(events)==len(seeds)
 ans=[]
 for q,r in enumerate(events):
  r['q']=q;b=np.frombuffer(base64.b64decode(r.pop('packed')),dtype='u1')
  x=np.unpackbits(b);assert not x[n:].any()and sha(b)==r['member_sha']and int(x.sum())==r['count']and r['seed']==seeds[q]and x[r['seed']]
  ans.append(np.packbits(x[:n]))
 a=np.stack(ans);assert a.shape==(len(rows),(n+7)//8)
 p=dest/(s+'.npz');temp=dest/(s+'.partial')
 if p.exists():assert np.array_equal(np.load(p)['Cut14'],a)
 with temp.open('wb')as f:np.savez_compressed(f,Cut14=a)
 temp.replace(p)
 z.update(packed_sha=sha(a),file_sha=sha_file(p),shape=list(a.shape),version='Cut14');save(P/f'events/{s}.json',z)
 print(s,n,[r['count']for r in events],flush=True)
 return dict(scene=s,points=len(seeds),n=n,valid=sum(r['valid']for r in events),sha=sha_file(p),packed_sha=sha(a))
if __name__=='__main__':
 k=js(P/'locked.json')
 assert all(sha_file(P/p)==h for p,h in k['code'].items())
 path=O/'gsn-v33/judge/legacy/seeds.json';seeds=js(path);assert set(seeds)==set(SCENES)
 with ThreadPoolExecutor(2)as pool:out=list(pool.map(decode,seeds.items()))
 assert sum(r['points']for r in out)==71
 save(P/'release.json',dict(branch='Cut14',lock=sha_file(P/'locked.json'),predictor=sha_file(P/'decode.cjs'),seeds=sha_file(path),models=out))
