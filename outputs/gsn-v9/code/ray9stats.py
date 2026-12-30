"""Check read-back of the on-site geometry, FP16 vector books, labels and auxiliary ray delta."""
from ray9bundle import unpack2
from ray9data import ROOT,D,SCENES,TEACHERS,unpack
import export8,hashlib,csv,json,zlib,gzip,numpy as np
from concurrent.futures import ProcessPoolExecutor
SITE=ROOT/'ray'
P=SITE/'data9'
def inspect(sc):
 n,d=unpack2(P,sc)
 a=d['order'];assert np.array_equal(np.arange(n),np.sort(a))
 xyz=d['xyz0'].reshape(-1,3)[np.arange(n)>>7]+d['xyz'].reshape(-1,3)*d['xyz1'].reshape(-1,3)[np.arange(n)>>7]
 _,ref=export8.restore(sc,'rgb')
 delta=np.linalg.norm(xyz-ref[a,:3],axis=1)
 del ref,xyz
 top=np.concatenate([d['pick'+str(c['view'])]for c in json.loads((SITE/'cameras9.json').read_text())[sc]])
 src=zlib.decompress((D.parent/'rays'/(sc+'.bin')).read_bytes())
 aux=zlib.decompress((SITE/'rays'/(sc+'.bin')).read_bytes())
 assert np.array_equal(np.frombuffer(src,'u1').reshape(4,-1).T.copy().view('i4').ravel(),top^np.frombuffer(aux,'u1').reshape(4,-1).T.copy().view('i4').ravel())
 base=sum(json.loads((P/(sc+k+'.json')).read_text())['packed']for k in ('','-shape','-pick'))
 del d
 out=[]
 for t in TEACHERS:
  tag=f'{sc}-{t}'
  m,v=unpack2(P,tag);assert n==m
  codes=v['codes'].reshape(-1,n);book=v['books'].view('<f2').astype('f4').reshape(len(codes),256,32)
  _,src=export8.restore(sc,t);f=np.ascontiguousarray(src[a,61:93])
  del src
  g=np.zeros_like(f)
  for b,c in zip(book,codes):g+=b[c]
  norm=np.linalg.norm(f,axis=1)
  valid=norm>0
  assert np.all(g[~valid]==0)
  sims=np.sum(f*g,axis=1)[valid]/(norm[valid]*np.linalg.norm(g,axis=1)[valid])
  assert np.isfinite(sims).all()
  k=json.loads((P/(tag+'.json')).read_text())
  lb=(SITE/'labels'/(tag+'.bin')).read_bytes()
  y=np.frombuffer(gzip.decompress(lb),'u1')
  assert len(y)==n and y.max()<=159
  out.append(dict(scene=sc,teacher=t,n=n,packed_bytes=k['packed'],first_bytes=base+k['packed']+len(lb),labeled=int(np.count_nonzero(y)),classes=int(np.count_nonzero(np.unique(y))),feature_cosine=float(sims.mean()),p05_cosine=float(np.percentile(sims,5)),xyz_median_error=float(np.median(delta)),xyz_p99_error=float(np.percentile(delta,99)),aux_rays_verified=len(top),labels_sha256=hashlib.sha256(lb).hexdigest()))
  del f,g
 return out
if __name__=='__main__':
 parts=set()
 for path in P.glob('*.json'):
  k=json.loads(path.read_text())
  data=b''.join((P/p).read_bytes()for p in k['parts'])
  assert len(data)==k['packed'] and hashlib.sha256(data).hexdigest()==k['sha']
  parts.update(k['parts'])
 assert {p.name for p in P.glob('*.bin')}==parts
 with ProcessPoolExecutor(max_workers=2)as pool:
  rows=[r for items in pool.map(inspect,SCENES)for r in items]
 with open(ROOT/'metrics/ray9bundle.csv','w')as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 nbytes=sum(p.stat().st_size for p in SITE.rglob('*')if p.is_file());assert nbytes<=2**28
 print('pack',nbytes,'bytes; initial scene bytes excluding JS and photos',min(r['first_bytes']for r in rows),max(r['first_bytes']for r in rows))
 print('nonzero vector cosine',min(r['feature_cosine']for r in rows),max(r['feature_cosine']for r in rows))
