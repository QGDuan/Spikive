"""Optionally fit the additive codebooks by fixed-assignment coordinate descent.
The training loss is reconstruction of the teacher field. No clicks are read."""
from w10vq import *
import r10_pack as R
def refine(sc,t,depth,passes):
 start=time.monotonic()
 n,z=unpack(T/'local',sc+'-'+t)
 a=order(sc);f=R.field(sc,t,n)[a].copy()
 b=z['books'].view('f2').reshape(-1,256,32).astype('f4')[:depth]
 ids=z['codes'].reshape(-1,n)[:depth].copy()
 residual=f.copy()
 for i in range(depth):residual-=b[i][ids[i]]
 alive=np.any(f!=0,1);measure=[]
 for rep in range(passes+1):
  if rep:
   for i in range(depth):
    residual+=b[i][ids[i]]
    u=ids[i]
    # Fixed-assignment least squares, with codeword zero reserved.
    count=np.maximum(np.bincount(u,minlength=256),1)
    total=np.stack([np.bincount(u,weights=col,minlength=256)for col in residual.T.copy()],axis=1)
    b[i]=(total/count[:,None]).astype('f2');b[i,0]=0
    ids[i]=assign(residual,b[i]);residual-=b[i][ids[i]]
  x=f-residual
  x/=np.maximum(1.e-8,np.linalg.norm(x,axis=1,keepdims=True))
  sim=(f*x).sum(1)[alive]
  measure.append((float(sim.mean()),float(np.quantile(sim,.05)),float(np.sqrt(np.mean(residual**2)))))
  assert not np.any(x[~alive])
 p=Pack();p.add('stats',z['stats']);p.add('books',b.astype('f2'));p.add('codes',ids)
 size=p.save(n,T/('refined'+str(depth)),sc+'-'+t)
 row=dict(scene=sc,teacher=t,n=n,depth=depth,passes=passes,cos0=measure[0][0],cos=measure[-1][0],p05_base=measure[0][1],p05=measure[-1][1],rms0=measure[0][2],rms=measure[-1][2],bytes=size,seconds=round(time.monotonic()-start,2))
 print(row,flush=True);return row
def one(job):return refine(*job)
if __name__=='__main__':
 scenes=sys.argv[3:]or SCENES
 depth,passes=map(int,sys.argv[1:3])
 jobs=[(sc,t,depth,passes)for sc in scenes for t in TEACHERS]
 with ProcessPoolExecutor(int(os.getenv('W10_JOBS','2')))as pool:
  rows=list(pool.map(one,jobs))
 write('w10refine'+str(depth)+('_subset'if len(scenes)<8 else''),rows)
