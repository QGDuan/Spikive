"""Fixed cross-camera training diagnostic; no fit and no evaluation reference masks."""
from common import *
from concurrent.futures import ProcessPoolExecutor
plan=read('plan.json')['scenes']
def measure(s):
 with np.load(L.parent/f'prefix/{s}.npz') as z:row,dst=z['source_index'],z['idx']
 with np.load(L/f'{s}.npz')as z:
  src=z['seeds'][row];den=z['den'][row,dst];num=z['yes'][row,3,dst]
 with np.load(address(s))as z:xy=z['xy'][:,dst].astype('i8');peak=z['peak']
 pa=peak[:,src].astype('f8');pb=peak[:,dst].astype('f8')
 full=np.zeros_like(pa);geom=(pa>0)&(pb>0);hit=pa*0.;strength=pa*0.
 with open(f'{s}.csv',encoding='utf-8-sig')as f:lookup={(int(a['slot']),int(a['source_index'])):a for a in csv.DictReader(f)}
 for t,c in enumerate(plan[s]):
  if not c['allow']:geom[t]=False;continue
  v=c['view'];w,h=c['size'];pix=(xy[t,:,1]*w+xy[t,:,0])
  with np.load(L/f'obs/{s}/{v}.npz')as z:rs,pack=z['rows'],z['masks']
  for j,r in enumerate(rs):
   valid=(row==r)&geom[t];pr=lookup[t,r]
   b=np.unpackbits(pack[j,int(pr['token'])],count=w*h)
   full[t,valid]=b[pix[valid]]
   hit[t,valid]=int(pr['hit_3'])
   strength[t,valid]=max(0,float(pr['score_3']))
 assert np.array_equal(full.sum(0),num) and np.array_equal(geom.sum(0),den)
 rec=dict(scene=s)
 for key,wt in [('equal',np.ones_like(pa)),('source',pa),('target',pb),('geometric',np.sqrt(pa*pb)),('product',pa*pb),('teacher_hit',hit),('quality',strength)]:
  err=0;count=0;fallback=0
  for i in range(2):
   split=np.arange(15)[:,None]%2==i
   ref=geom&~split;train=geom&split
   a=train.sum(0);b=ref.sum(0);both=(a>0)&(b>0)
   w=train*wt;score=w.sum(0)
   target=(ref*full).sum(0)/np.maximum(b,1)
   uniform=(train*full).sum(0)/np.maximum(a,1)
   pred=np.divide((w*full).sum(0),score,out=uniform,where=score>0)
   err+=((pred[both]-target[both])**2).sum();count+=int(both.sum());fallback+=int(((score==0)&both).sum())
  rec[key]=float(err);rec[key+'_fallback']=fallback
 rec['n']=count
 return rec
if __name__=='__main__':
 with ProcessPoolExecutor(3)as pool:rows=list(pool.map(measure,plan))
 keys=['equal','source','target','geometric','product','teacher_hit','quality'];n=sum(a['n']for a in rows)
 out={k:dict(mse=sum(a[k]for a in rows)/n,wins=sum(a[k]<a['equal']for a in rows),fallback=sum(a[k+'_fallback']for a in rows)) for k in keys}
 out['n']=n
 writecsv('reliability.csv',rows);write('reliability.json',out);print(out)
