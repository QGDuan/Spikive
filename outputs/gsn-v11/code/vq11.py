"""Refine frozen RVQ fields after stripping 2D proposals. Keep the first 11 levels unchanged."""
from pack11 import *
from w10vq import quantize
temp=Path(os.environ.get('RVQ11_HOME','/dev/shm/gsn11/root/vq'))
temp.mkdir(parents=True,exist_ok=True)
def checkcos(samples,f,live):
 x=samples[live]
 c=np.sum(x*f[live],axis=1)/np.maximum(np.linalg.norm(x,axis=1),1.e-8)
 return round(float(c.mean()),8),round(float(np.percentile(c,5)),8)
def upgrade(tag):
 start=time.time()
 sc,t=tag.split('-');m=packs[tag];n=m['n']
 ply=OLD/'ply'/sc/(t+'.ply')
 desc=json.loads(ply.with_suffix('.json').read_text())
 assert m['plySha']==desc['ply_sha']
 a=np.memmap(ply,dtype='<f4',mode='r',offset=desc['header'],shape=(n,110))
 f=np.ascontiguousarray(a[:,61:93])
 assert sha(f)==m['featureSha']
 order=packs[sc+'-gs'];p=unpack(read(order),order,'order')
 raw=read(m);book=unpack(raw,m,'books').view('f2').reshape(-1,256,32)
 code=unpack(raw,m,'codes').reshape(-1,n)
 assert len(book)==len(code)==11
 f=f[p];f/=np.maximum(1.e-8,np.linalg.norm(f,axis=1,keepdims=True));live=np.any(f!=0,1)
 estimate=np.zeros_like(f)
 for x,c in zip(book,code):estimate+=x[c]
 b0,b5=checkcos(estimate,f,live)
 assert np.all(estimate[~live]==0)
 extra,idx,res=quantize(f-estimate,levels=6,train=16384,rounds=8,refine=1)
 assert np.isfinite(extra).all()
 for x,c in zip(extra,idx):estimate+=x[c]
 c0,c5=checkcos(estimate,f,live)
 assert c0>=b0 and c5>=b5 and np.all(estimate[~live]==0)
 pub=Pack();pub.add('books',np.concatenate((book,extra)));pub.add('codes',np.concatenate((code,idx)))
 packed=pub.save(n,temp,tag)
 row=dict(tag=tag,n=n,nonzero=int(live.sum()),cos11=b0,cos17=c0,p05_11=b5,p05_17=c5,packed=packed,seconds=round(time.time()-start,2))
 print(row,flush=True);return row
def install():
 d=json.loads((Z/'models/base11.json').read_text())
 for s in SCENES:
  for t in TEACHERS:
   tag=s+'-'+t;prev=d[tag]
   m=json.loads((temp/(tag+'.json')).read_text())
   for k in ['teacher','plySha','featureSha','geometrySha']:m[k]=prev[k]
   for name in m['parts']:shutil.copy2(temp/name,dst/name)
   for name in prev['parts']:(dst/name).unlink(missing_ok=True)
   m['levels']=17;d[tag]=m
 (dst/'manifest.json').write_text(json.dumps(d,separators=(',',':')))
 print('ready',len(d),sum(p.stat().st_size for p in site.rglob('*')if p.is_file()))
if __name__=='__main__':
 if 'install'not in sys.argv:
  tags=[s+'-'+t for s in SCENES for t in TEACHERS]
  with ProcessPoolExecutor(max_workers=5)as pool:
   rows=list(pool.map(upgrade,tags))
  with open(Z/'metrics/rvq11.csv','w')as o:
   w=csv.DictWriter(o,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 install()
