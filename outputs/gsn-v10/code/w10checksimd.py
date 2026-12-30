"""Ensure batched features, masks, queue order and all wave boundaries match exactly."""
from w10base import *
def compare(key,reference):
 rows=[]
 for sc in SCENES:
  for t in TEACHERS:
   p=T/f'ids/{sc}_{t}_{key}.json'
   q=T/f'ids/{sc}_{t}_{reference}.json'
   if not p.is_file():continue
   x,y=[np.asarray(json.loads(f.read_text())['timing'])for f in (p,q)]
   a,b=np.fromfile(p.with_suffix('.bin'),'i4'),np.fromfile(q.with_suffix('.bin'),'i4')
   keep=np.array_equal(a,b)and np.array_equal(x[:,[0,1,4,5]],y[:,[0,1,4,5]])
   print(sc,t,len(x),int(keep),round(x[:,2].sum()),round(y[:,2].sum()))
   assert keep
   for j,(rx,ry)in enumerate(zip(x,y)):
    rows.append(dict(scene=sc,teacher=t,index=j,points=int(rx[1]),steps=int(rx[4]),blocked=int(rx[5]),cold=int(j==0),equal=int(keep),simd=rx[2],js=ry[2],cpu_simd=rx[3],cpu_js=ry[3]))
 print('observations',len(rows))
 if len(rows)==1608:write('w10engine',rows)
 for kind in ['all','first','large']:
  a=[r for r in rows if kind=='all'or kind=='first'and r['cold']or kind=='large'and r['points']>=10000]
  if not a:continue
  print(kind,len(a),*(np.round(np.percentile([r[k]for r in a],[50,95]),3)for k in ['simd','js','cpu_simd','cpu_js']))
if __name__=='__main__':compare(*sys.argv[1:3])
