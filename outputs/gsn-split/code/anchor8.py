"""Query-conditioned propagation with a trained score as a prior on locally supported masks.
Independent stop supervision uses cross-view conditional foreground (not raw largest region).
"""
from select8 import *
class Anchor(Selector):
 def __init__(self,z,dest,standard=False):
  super().__init__(z,dest)
  self.standard=standard
 def __call__(self,seeds):
  if len(seeds)>64:
   a=[self(b) for b in np.array_split(seeds,(len(seeds)+63)//64)]
   return tuple(np.concatenate(h)for h in zip(*a))
  seeds=np.maximum(0,np.asarray(seeds));s=self.z.f
  x,i,v,labels,col=candidate(self.z,seeds)
  valid=(x[:,14]>0)&(s.mass[col]>x[:,0]*(s.c[:,seeds].T[i,v]/255.))
  x,i,v,labels,col=[h[valid]for h in (x,i,v,labels,col)]
  pred=np.maximum(((x-self.m)/self.std)@self.w+self.b,0)@self.out+self.bias
  logp=-np.logaddexp(0.,-pred.astype('f8'))
  # Trace-based effective rank; the standardized variant uses the variance
  # of a chi-square log likelihood, avoiding concentration at large rank.
  k=np.sqrt(2.*s.rank) if self.standard else s.rank
  var=x[:,12].astype('f8')
  score=-.5*k*(var+x[:,11]*np.exp(-var))+logp
  joint=score+np.log(s.quality[col]*np.expm1(x[:,14].astype('f8')))
  g=i*15+v;unique=np.full(len(seeds)*15,-np.inf)
  np.maximum.at(unique,g,joint)
  ix=np.flatnonzero(joint==unique[g])
  keep=ix[np.r_[True,np.diff(g[ix])!=0]]if len(ix)else ix
  winner=np.ascontiguousarray(s.winner[:,seeds].T,'u4')
  r=(i[keep],v[keep]);winner[r]=labels[keep]
  ll=np.full(winner.shape,-np.inf);ll[r]=score[keep]
  # Equal prior odds in the absence of disambiguating evidence.
  null=-.5*k*(np.log(s.variance)+np.square(s.f[seeds]-s.background).sum(1)/s.variance)+np.log(.5)
  alpha=np.exp(ll-np.logaddexp(ll.max(1),null)[:,None])
  alpha*=(s.c[:,seeds].T/255.)*s.quality[s.offset[None,:]+winner]
  return winner,np.ascontiguousarray(alpha,'f4')
def infer(name):
 dest=MODELS/name
 for sc in plan:
  z=open_scene(sc,name)
  original=z.params['joint']
  fitted=np.fromfile(data.ROOT/f'models/{name}_full_fit/joint.bin','<f4')if name!='live'else original
  assert len(fitted)==417
  for standard in (False,True):
   z.prompts=Anchor(z,dest,standard)
   z.params['joint']=fitted
   run(z,name+('_balanced' if standard else '_anchor'))
   if not standard:
    z.params['joint']=np.fromfile(dest/'stop.bin','<f4')
    run(z,name+'_rawstop')
  del z;gc.collect()
if __name__=='__main__':infer(sys.argv[1])
