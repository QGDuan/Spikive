from predict6 import *
variants=dict(observed=1,positive=2,integrate=3,prior=4,uncertain=5)
def main(sc):
 dst=TMP/'methods';dst.mkdir(exist_ok=True)
 d=Decoder(sc)
 q=eval6.tasks(sc);seeds=[r['seed']for r in q]
 packed={};trace=[]
 for m,mode in variants.items():
  v=d.clicks(seeds,'joint',mode=mode)
  packed[m+'__offsets']=np.r_[0,np.cumsum([len(x)for x in v])]
  packed[m+'__ids']=np.concatenate(v)
  print(sc,m,sum(map(len,v)),[len(x)for x,z in zip(v,q)if z['click']==0 and z['direction']=='A'],flush=True)
  for z,t,arr in zip(q,d.trace,v):
   assert 1+sum(t[:,0])==len(arr)
   for i,(a,b)in enumerate([[1,0],*t]):trace.append(dict(**z,method=m,wave=i,accepted=a,rejected=b))
 save(dst/f'trace_{sc}.csv',trace)
 np.savez(dst/f'{sc}.npz',**packed)
if __name__=='__main__':
 for sc in sys.argv[1:]:main(sc)
