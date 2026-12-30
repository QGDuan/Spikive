"""Post-selection replays on the sealed IDs. Verify reference and both anchors byte for byte."""
import sys,os,time
from pathlib import Path
V=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V/'judge'))
import common,extra_common
from optics import *
Z=V/"work/isolate"
outcomes=[]
refs={}
for t,r in [('main',V/'judge'),('extra',V/'judge/extra')]:
 refs[t]=[a for a in rows(r/'views.csv') if a['arm']=='W14'and int(a['source'])==0 and a['cluster']=='extended']
 refmap={(a['scene'],a['i'],a['view']):a for a in rows(r/'views.csv') if a['arm']=='Dense45'}
 for a in refs[t]:
    c=refmap[(a['scene'],a['i'],a['view'])];a['stable']=c['mask'];a['stable_member']=c['member']
@torch.inference_mode()
def calc(s):
 for _ in range(300):
    if (Z/f'{s}.npz').exists():break
    time.sleep(1)
 meta=read(Z/f'{s}.json');order=common.seeds[s]+extra_common.seeds.get(s,[])
 assert order==meta['seeds']
 with np.load(Z/f'{s}.npz')as f:raw=dict(f)
 assert all(sha(u)==meta['methods'][k]['sha']for k,u in raw.items())
 net,cols=geometry(s)
 for t,m,offset in [('main',common,0),('extra',extra_common,len(common.seeds[s]))]:
    r=V/'judge'if t=='main'else V/'judge/extra'
    ix=defaultdict(list)
    for a in refs[t]:
        if a['scene']==s:ix[int(a['view'])].append(a)
    for v,batch in ix.items():
        c=m.C[s,v];w,h=c['size']
        orders={(k,int(a['i'])):u[offset+int(a['i'])]for k,u in raw.items()for a in batch}
        out=projection(net,cols,c,orders)
        with np.load(r/f'references/{s}_{v}.npz')as rf:
            for a in batch:
                i=int(a['i']);x=int(a['x']);y=int(a['y']);ref=rf[f'{x}_{y}'][int(a['k'])];assert sha(ref)==a['ref']
                for k in raw:
                    mask=out[k,i]
                    if k in ('W14','Dense45'):
                        assert sha(mask)==a['mask'if k=='W14'else'stable']
                        assert sha(orders[k,i])==a['member'if k=='W14'else'stable_member']
                    x3=measure(mask,ref,out['coverage'],w*h)
                    outcomes.append(dict(panel=t,scene=s,q=i,name=a['name'],view=v,size=a['size'],method=k,**x3))
 print(s,len(outcomes),flush=True)
for s in sorted(read(V/'metrics/freeze.json')['items']):calc(s)
assert len(outcomes)==(292+27)*9
table(V/'metrics/isolate_details.csv',outcomes)
def macro(rr,k):
 g=defaultdict(lambda:defaultdict(list))
 for a in rr:g[a['scene']][a['q']].append(a[k])
 return np.mean([np.mean([np.mean(z)for z in u.values()])for u in g.values()])
report=[]
for t in ['main','extra']:
 for k in dict.fromkeys(a['method']for a in outcomes):
    rr=[a for a in outcomes if a['panel']==t and a['method']==k]
    w=dict(panel=t,method=k,views=len(rr),**{j:macro(rr,j)for j in ('iou','precision','recall')})
    for size in ('small','large'):
        batch=[r for r in rr if r['size']==size]
        w[size]=macro(batch,'iou') if batch else ''
    report.append(w);print(t,k,*(round(v*100,2)if v!=''else 'NA' for v in list(w.values())[3:]))
table(V/'metrics/isolate.csv',report)
