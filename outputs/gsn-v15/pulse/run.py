"""Run inference from independently rendered seeds. No GT is available here."""
import hashlib, json, os, subprocess, sys, time, tempfile, zlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
Z=Path(__file__).resolve().parent
V=Z.parents[1]/'gsn-v14'
R=Path(os.environ.get('PULSE','/dev/shm/gsn15/pulse'))
SEED=Path(os.environ.get('SEED_ROOT',R.parent/'history/in'))
OUT=R/'out';OUT.mkdir(exist_ok=True,parents=True)
FIXED=Path(os.environ.get('FIXED_PLY',R.parent/'root/fixed'))
os.environ['FIXED_PLY']=str(FIXED)
def sha(b):return hashlib.sha256(b).hexdigest()
def graph(sc,t):
 p=Z.parent/'ply'/sc
 meta=json.loads((p/(t+'.json')).read_text())
 n=meta['n']
 d=np.memmap(p/(t+'.ply'),dtype='<f4',mode='r',offset=meta['header'],shape=(n,110))
 x=d[:,:3].copy()
 assert np.isfinite(x).all()
 rows=cKDTree(x).query(x,k=13,workers=1)[1].astype('<u4')
 take=rows!=np.arange(n)[:,None]
 take[:,-1]=take[:,:-1].sum(1)<12
 g=rows[take].reshape(n,12)
 assert np.all(g!=np.arange(n)[:,None])
 return g
def run(job):
 sc,t,mode=job
 key=sc+'_'+t
 base=mode if mode in ('U14','X15')else 'U15'
 seeds=SEED/(key+'_'+base+'.json')
 while not seeds.exists():time.sleep(.5)
 items=json.loads(seeds.read_text())
 stem=key+'_'+mode
 if (Z/'checks'/(stem+'.json')).exists() and (OUT/(stem+'.npz')).exists():return
 with tempfile.TemporaryDirectory(dir=R)as folder:
  folder=Path(folder)
  if mode in ('I15','F15','U15'):
   graph(sc,t).tofile(folder/'adj')
   if mode=='U15':
    with np.load(Z/'models'/(key+'.npz'))as z:
     z['codes'].tofile(folder/'codes');z['gain'].tofile(folder/'gain')
     (folder/'link.json').write_text(str(z['link']))
   else:
    pa=np.load(Z.parent/'ply'/sc/(t+'.parent.npy'))
    assert pa.ndim==1 and len(pa)==items['n'] and np.issubdtype(pa.dtype,np.integer)
    pa.astype('<i4').tofile(folder/'parent')
  subprocess.run(['node',Z/'decode.cjs',sc,t,mode,folder,seeds],check=True)
  proof={'input':sha(seeds.read_bytes()),'decoder':sha((Z/'decode.cjs').read_bytes()),'run':sha(Path(__file__).read_bytes()),'variants':{}}
  for suffix in (['','b','c','m','r'] if mode in ('U14','U15')else ['']):
   label=mode+suffix
   o=json.loads((folder/(label+'.json')).read_text())
   ids=np.fromfile(folder/(label+'.bin'),'<i4')
   rec=o['rec'];N=len(rec)
   assert len(rec)==len(items['rows']) and (not len(ids) or (ids.min()>=0 and ids.max()<items['n']))
   a={k:np.array([row.get(k,0)for row in rec],dtype='f8' if k in ('ms','cpu_ms')else 'i4')for k in 'seed N ms cpu_ms waves blocked same cross stop wait terminal terminalStop terminalWait invalid touched events'.split()}
   a['seeds']=a.pop('seed');a['ids']=ids
   a['offsets']=np.r_[0,a.pop('N')].cumsum(dtype='<i4')
   assert a['offsets'][-1]==len(ids)
   assert np.array_equal(a['seeds'],[q['seed']for q in items['rows']])
   if suffix=='b':
    assert np.array_equal(a['offsets'][1:]-a['offsets'][:-1]+core['terminal'],np.diff(core['offsets']))
    for i,start in enumerate(a['offsets'][:-1]):
     j=core['offsets'][i]
     assert np.array_equal(ids[start:a['offsets'][i+1]],core['ids'][j:j+a['offsets'][i+1]-start])
   if suffix=='':core=a
   if label=='U14':
    ref=V/'metrics/p11_ids'/(key+'_U14.npz')
    old=np.load(ref);prior={s:old['ids'][x:y]for s,x,y in zip(old['seeds'],old['offsets'],old['offsets'][1:])}
    hits=0
    for s,x,y in zip(a['seeds'],a['offsets'],a['offsets'][1:]):
      if s in prior:
       assert np.array_equal(prior[s],ids[x:y]),(s,x,y)
       hits+=1
    proof['archive_match']=hits
   tmp=OUT/(key+'_'+label+'.part')
   with tmp.open('wb')as f:np.savez(f,**a)
   if not suffix:proof['proof']=o['proof']
   proof['variants'][suffix]={'file':sha(tmp.read_bytes()),'ids':sha(ids),'stats':o['stats'],'n':N,'sum':{k:int(v.sum())for k,v in a.items() if k not in ('seeds','ids','offsets','ms','cpu_ms')}}
   tmp.replace(tmp.with_suffix('.npz'))
  (Z/'checks'/(stem+'.json')).write_text(json.dumps(proof,indent=1))
if __name__=='__main__':
 args=sys.argv[1:]
 jobs=[(sc,t,m)for sc in os.getenv('SC','scan97 scan24 room bonsai lounge horse garden truck').split() for t in os.getenv('T','sam1 sam2 dinov3 radio').split() for m in args]
 with ThreadPoolExecutor(max_workers=int(os.getenv('JOBS','3')))as p:list(p.map(run,jobs))
