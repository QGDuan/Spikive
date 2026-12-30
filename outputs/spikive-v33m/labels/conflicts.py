"""Isotonic BCE floor for V33M's ordered voltage. Uses training prefixes only."""
from common import *
def entropy(x):
 # H(0) = H(1) = 0.
 return -x*np.log(x.clip(min=1e-14))-(1-x)*np.log((1-x).clip(min=1e-14))
def floor(truth):
 a,b,c=truth.T
 y=np.empty_like(truth)
 # Equal-weight PAVA for exactly three components, via the min-max identity.
 m=(a+b+c)/3
 y[:,0]=np.minimum(np.minimum(a,(a+b)/2),m)
 y[:,2]=np.maximum(np.maximum(c,(b+c)/2),m)
 y[:,1]=np.maximum(np.minimum((a+b)/2,m),np.minimum(b,(b+c)/2))
 assert np.all(y[:,1:]>=y[:,:-1]-1e-12) and np.allclose(y.sum(1),truth.sum(1))
 return y
def scene(s):
 with np.load(L.parent/f'prefix/{s}.npz') as z:row,idx=z['source_index'],z['idx']
 with np.load(L/f'{s}.npz') as z:
  den=z['den'][row,idx];num=z['yes'][row,:,idx]
  assert not (idx==z['seeds'][row]).any()
 valid=den>0
 truth=num[valid].astype('f8')/den[valid,None]
 target=truth[:,[0,3,2]]
 projected=floor(target)
 bad=np.any(target[:,1:]<target[:,:-1],axis=1)
 assert np.allclose(target[~bad],projected[~bad])
 gap=float(entropy(projected).sum()-entropy(target).sum())/3
 assert gap>=-1e-6
 return dict(scene=s,prefixes=len(row),valid=int(valid.sum()),repeat=int((den>=2).sum()),top_disagreement=int(np.count_nonzero((num[:,3]>0)&(num[:,3]<den))),top_positive=int((num[:,3]>0).sum()),not_ordered=int(bad.sum()),positive_reversed=int(np.any((target[:,:-1]>=.5)&(target[:,1:]<.5),axis=1).sum()),unconstrained_total_nats=float(entropy(target).sum()/3),excess_total_nats=gap)
if __name__=='__main__':
 scenes=read('plan.json')['scenes']
 table=[scene(s)for s in scenes]
 writecsv('conflicts.csv',table)
 summary={k:sum(r[k]for r in table)for k in table[0]if k!='scene'}
 write('conflicts.json',summary)
 print(summary)
