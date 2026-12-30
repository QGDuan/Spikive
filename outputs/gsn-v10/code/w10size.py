"""Compare entropy of sparse and dense reversible delta layouts without changing values."""
from w10base import *
from w10source import apply_patch
def one(sc):
 n,gs=unpack(T/'safe',sc+'-gs')
 out=[]
 for t in TEACHERS:
  tag=f'{sc}-{t}'
  if not(T/'delta'/(tag+'.proof.json')).exists():continue
  n,p=unpack(T/'delta',tag)
  primary=dict(scene=sc,teacher=t,n=n)
  for field in ['shape','dc','xyz']:
   base=gs[field]
   r=apply_patch(base,field,p).astype('i4')-base.astype('i4')
   actual=Pack()
   actual.add('a',p[field+'Run']);actual.add('b',p[field+'Val'])
   raw=Pack()
   raw.add('z',r.astype('i1'if field!='xyz'else'i2'))
   zzp=Pack();zzp.add('z',zz(r).astype('u1'if field!='xyz'else'u2'))
   dense=Pack();dense.add('z',zz(r).clip(0,255).astype('u1'))
   large=np.flatnonzero(zz(r)>254)
   dense.add('large',zz(r[large]).astype('u4'))
   primary[field+'_frac']=round((r!=0).mean(),4)
   for key,obj in [('sparse',actual),('raw',raw),('zigzag',zzp),('compact',dense)]:
    primary[field+'_'+key]=len(zlib.compress(obj.buf))
  print(sc,t,*[primary['xyz_'+k]for k in ('sparse','raw','zigzag','compact')],flush=True)
  out.append(primary)
 return out
with ProcessPoolExecutor(2)as pool:
 rows=[x for group in pool.map(one,SCENES)for x in group]
write('w10size',rows)
for f in ('shape','dc','xyz'):
 print(f,[sum(r[f+'_'+k]for r in rows)for k in ('sparse','raw','zigzag','compact')])
