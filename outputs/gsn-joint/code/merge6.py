from table6 import *
from joint6 import TMP,SCENES,ARMS
def main():
 trace=[];checks=[]
 for sc in SCENES:
  one=ROOT/'experiment/first';two=ROOT/'experiment/reliability'
  out=ROOT/'eval';rows=read(one/f'{sc}.csv')
  extra=[r for r in read(two/f'{sc}.csv') if r['method']=='observed']
  assert len(rows)==5*len(extra)
  write(out/f'{sc}.csv',rows+extra)
  for file in (one/'masks').glob(sc+'_*.npz'):
   with np.load(file)as a,np.load(two/'masks'/file.name)as b:
    assert np.array_equal(a['gt'],b['gt'])
    np.savez_compressed(out/'masks'/file.name,**a,observed=b['observed'])
  trace+=read(TMP/f'pred/trace_{sc}.csv')+[r for r in read(TMP/f'methods/trace_{sc}.csv')if r['method']=='observed']
  checks+=read(TMP/f'pred/ids_{sc}.csv')
  with np.load(TMP/f'methods/{sc}.npz')as z:
   seeds=[r for r in read(TMP/f'pred/ids_{sc}.csv')if r['method']=='v5']
   for i,q in enumerate(seeds):
    start,end=z['observed__offsets'][i:i+2];ids=z['observed__ids'][start:end]
    from hashlib import sha256
    checks.append(dict(q,method='observed',n=len(ids),sha256=sha256(ids.tobytes()).hexdigest()))
 write(ROOT/'metrics/trace6.csv',trace);write(ROOT/'metrics/ids6.csv',checks)
 assert len(checks)==402*6
 summary(ROOT/'eval',True)
 write(ROOT/'metrics/reliability6.csv',summary(ROOT/'experiment/reliability'))
if __name__=='__main__':main()
