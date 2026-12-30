"""Second implementation. No bitwise combination across prompts and no repeated-edge compression."""
from common import *
from concurrent.futures import ProcessPoolExecutor
plan=read('plan.json')['scenes']
def check(s):
 source=L.parent/f'edges/{s}.npz';target=L/f'edge/{s}.npz'
 record=read(M/f'edge/{s}.json')
 assert hd(source)==record['input'] and hd(target)==record['labels'] and record['implementation']==hd('edge.py')
 with np.load(source)as z:pre,dst=z['pre'],z['dst']
 with np.load(target)as z:inter,union=z['inter'],z['union']
 with np.load(address(s))as z:xy,ok=z['xy'],z['peak']>0
 count=pre.size
 assert inter.shape==union.shape==dst.shape==(count,16)
 n=np.zeros_like(inter);d=n.copy()
 with open(f'{s}.csv',encoding='utf-8-sig')as f:by_ver={(int(a['view']),int(a['source_index'])):int(a['token']) for a in csv.DictReader(f)}
 for i,c in enumerate(plan[s]):
  if not c['allow']:continue
  v=c['view'];w,h=c['size']
  with np.load(L/f'obs/{s}/{v}.npz')as z:
   rows=z['rows'];pack=z['masks']
  pos=xy[i].astype('i4');pixels=pos[:,0]+w*pos[:,1];vis=ok[i];pixels[~vis]=0
  both=vis[pre,None]&vis[dst]
  for j,r in enumerate(rows):
   observed=np.unpackbits(pack[j,by_ver[v,int(r)]],count=w*h)
   label=observed[pixels]
   a,b=label[pre,None],label[dst]
   n+=(a&b)*both;d+=(a|b)*both
 assert np.array_equal(n,inter) and np.array_equal(d,union),s
 score=inter[union>0]/union[union>0]
 out=dict(scene=s,total=inter.size,known=len(score),sum=float(score.sum()),one=int((score==1).sum()),zero=int((score==0).sum()),weak=int((score<.5).sum()),single=int((union==1).sum()))
 print('PASS',s,out['total'],flush=True)
 return out
if __name__=='__main__':
 with ProcessPoolExecutor(3)as pool:rows=list(pool.map(check,plan))
 total={k:sum(r[k]for r in rows)for k in rows[0]if k!='scene'}
 writecsv('edge_checks.csv',rows);write('edge_checks.json',total);print(total)
