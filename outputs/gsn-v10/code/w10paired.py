"""Paired JS and SIMD wall and CPU time on the exact same active web packs."""
from w10base import *
def run(tag):
 rows=[];proof=[]
 for sc in SCENES:
  for t in TEACHERS:
   x=json.loads((T/f'ids/{sc}_{t}_{tag}.json').read_text())
   assert x['proof']['engine']=='simd'
   assert len(x['paired'])==len(x['timing'])
   proof.append(x['proof'])
   for i,(r,p)in enumerate(zip(x['timing'],x['paired'])):
    rows.append(dict(scene=sc,teacher=t,index=i,seed=r[0],count=r[1],beats=r[4],blocked=r[5],anchor_ms=r[6],pulse_ms=r[7],simd_ms=p[0],js_ms=p[1],simd_cpu_ms=p[2],js_cpu_ms=p[3],order_and_waves_equal=1))
 assert len(rows)==1608
 write('w10paired',rows);write('w10paired_setup',proof)
 out=[]
 for key in ['all','first','after_first','over_10000_points',*TEACHERS]:
  group=[x for x in rows if key=='all'or key=='first' and x['index']==0 or key=='after_first'and x['index']!=0 or key=='over_10000_points'and x['count']>=10000 or key==x['teacher']]
  z=dict(group=key,n=len(group))
  for k in ('simd_ms','js_ms','simd_cpu_ms','js_cpu_ms','anchor_ms','pulse_ms'):
   v=np.percentile([q[k]for q in group],[50,95])
   z[k+'_p50']=float(v[0]);z[k+'_p95']=float(v[1])
  print(key,len(group),*(round(z[k],3)for k in ['simd_ms_p50','simd_ms_p95','js_ms_p50','js_ms_p95']))
  out.append(z)
 write('w10paired_summary',out)
if __name__=='__main__':run(sys.argv[1])
