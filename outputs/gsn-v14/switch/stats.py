from pathlib import Path
import sys,json,statistics
def get(name):return json.loads((Path('metrics')/(name+'.json')).read_text())
a,b=map(get,sys.argv[1:3])
assert len(a)==len(b)
for j,(x,y)in enumerate(zip(a,b)):
 for key in ['trial','teacher','scene','hash','keep']:
  assert x[key]==y[key],(j,key,x[key],y[key])
print('paired complete',len(a))
pairs=list(zip(a,b))
for hit in [False,True]:
 for keep in [False,True]:
  p=[xy for xy in pairs if xy[0]['load']['hit']==hit and xy[0]['keep']==keep]
  if not p:continue
  print('cached'if hit else 'first','retained'if keep else 'idle',len(p))
  for i in (0,1):
   vals=[q[i] for q in p];med=lambda f:round(statistics.median(f(q)for q in vals),1)
   print(vals[0]['mode'],*(k+' '+str(med(lambda q:q[k]))for k in ('done','gap','full')),'long',sum(len(q['long'])for q in vals),*[k+' '+str(med(lambda q:q['load'].get(k,0)))for k in ('appearance','field','initialize')])
