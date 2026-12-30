"""Encode each safe_teacher PLY directly on the same quantization lattice.
Color SH and unchanged block parameters are sent once. All teacher-dependent
quantized cells and every changed camera hit are stored as sparse patches.
"""
from w10geometry import *
import r10_pack as R
import dtu_scene
delta=T/'delta'
delta.mkdir(exist_ok=True)
def sparse(e,name,u,v,absolute=False):
 a=u.ravel();b=v.ravel()
 assert a.shape==b.shape
 nonzero=np.flatnonzero(a!=b)
 diff=np.diff(nonzero,prepend=-1).astype('u4')
 e.add(name+'Run',diff)
 if absolute:e.add(name+'Val',b[nonzero].astype('<i4'))
 else:
  d=(b[nonzero].astype('i4')-a[nonzero].astype('i4')).astype('i1'if a.dtype.itemsize==1 else'i2')
  e.add(name+'Val',d)
 return len(nonzero)
class Table:
 def __init__(self):self.fields={}
 def add(self,name,x):self.fields[name]=np.ascontiguousarray(x).ravel()
def one(job):
 sc,t=job;tag=sc+'-'+t;start=time.monotonic()
 header,x=R.restore(sc,'safe_'+t)
 n,g=unpack(T/'safe',sc+'-gs');perm=g['order']
 assert n==len(x)
 same=np.memmap(T/'safe'/f'{sc}-full-books','<f4','r',shape=(n,45))
 assert np.array_equal(same,x[:,9:54])
 rot,tang,alpha=primitive(x);b=Table()
 geometric_fields(b,x,rot,alpha,perm,g)
 lo,w=g['dcrange'];dc=.5+.28209479177387814*x[:,6:9]
 b.add('dc',np.rint((dc[perm]-lo)/w).clip(0,255).astype('u1').T)
 e=Pack()
 count={k:sparse(e,k,g[k],b.fields[k])for k in ('shape','xyz','dc')}
 d0=len(zlib.compress(e.buf))
 views,rays=unpack(T/'safe',sc+'-rays')
 with tempfile.TemporaryDirectory()as tmp:func=dtu_scene.build(Path(tmp))
 geo=np.ascontiguousarray(x[:,:3]),tang,alpha
 pix=changed=0
 for c in cams[sc]:
  view=(c['view'],*c['size'],np.array(c['K']),np.array(c['R']).reshape(3,3),np.array(c['T']))
  ids=dtu_scene.render(func,geo,view,1,False)[0];name='pick'+str(c['view'])
  changed+=sparse(e,name,rays[name],ids,True)
  pix+=ids.size
 size=e.save(n,delta,tag)
 row=dict(scene=sc,teacher=t,n=n,plySha=R.base.file_digest(header,x),featureSha=sha(x[:,61:93]),geometrySha=sha(x[:,:61]),**count,changed=changed,pixels=pix,geo_bytes=d0,ray_bytes=size-d0,total=size,seconds=round(time.monotonic()-start,3))
 p=delta/(tag+'.proof.json');m=p.with_suffix('.partial')
 m.write_text(json.dumps(row));m.replace(p)
 print(sc,t,n,count,changed,pix,d0,size-d0,flush=True);return row
def complete(sc,t):
 p=delta/f'{sc}-{t}.proof.json'
 return p.is_file()
def release(sc,t):
 folder=V/'render'/'models'/sc
 return (folder/f'{t}.json').is_file()and(folder/'reliability.json').is_file()
if __name__=='__main__':
 choices=sys.argv[1:]or SCENES
 jobs=[(s,t)for s in choices for t in TEACHERS]
 from concurrent.futures import wait,FIRST_COMPLETED
 limit=int(os.environ.get('W10_JOBS','2'))
 active={}
 with ProcessPoolExecutor(limit)as pool:
  while True:
   for done in [job for job,f in active.items()if f.done()]:active.pop(done).result()
   pending=[j for j in jobs if j not in active and not complete(*j)]
   if not pending and not active:break
   for j in [j for j in pending if release(*j)][:limit-len(active)]:active[j]=pool.submit(one,j)
   if active:wait(list(active.values()),timeout=3,return_when=FIRST_COMPLETED)
   else:time.sleep(3)
 rows=[json.loads((delta/f'{s}-{t}.proof.json').read_text())for s,t in jobs]
 write('w10delta',rows)
 print('total bytes',sum(r['total']for r in rows))
