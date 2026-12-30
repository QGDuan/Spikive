"""Recalculate V14's preregistered measures from newly rasterized masks, without picking successful examples."""
from pathlib import Path
import sys,json,numpy as np,cv2,pandas as pd
R=Path(__file__).resolve().parents[1];H=R.parent;V=H.parent/'gsn-v14/fresh/metrics'
sys.path.insert(0,str(H/'code'))
import gold14_score as g
g.Q=Path(sys.argv[1]) if len(sys.argv)>1 else R/'full'
ply=Path(sys.argv[2]) if len(sys.argv)>2 else H/'current'
plan=json.loads((V/'fresh14_plan.json').read_text());sample=plan['preregistered_examples']
official=np.load(V/'example_masks_V14.npz')
examples={};rows=[]
def band(mask):
    k=max(1,round(np.hypot(*mask.shape)*.02))
    return mask&(cv2.erode(mask.astype('u1'),np.ones((3,3),'u1'),iterations=k,borderType=cv2.BORDER_CONSTANT,borderValue=0)==0)
def measure(s,e,p,y):
    a=band(p);b=band(y)
    hits=np.count_nonzero(a&b);either=np.count_nonzero(a|b)
    assert hits==e['boundary_intersection'] and either==e['boundary_union']
    tp=(p&y).sum()
    scores=dict(iou=tp/(p|y).sum(),precision=tp/max(1,p.sum()),recall=tp/y.sum(),boundary_iou=hits/either)
    assert all(abs(v-e[k])<1e-12 for k,v in scores.items())
    row={k:e[k] for k in ('scene','idx','src','x','y','draw','source','view','target','size')}
    rows.append(dict(**row,**scores,**{'prior_'+k:e[k]for k in scores}))
    if e['idx']==sample[s] and e['draw']==plan['example_draw']:
        key=s+'_'+str(e['view'])
        examples[key+'_mask']=p.copy();examples[key+'_gt']=y.copy()
        if e['source']:
            assert np.array_equal(official[s+'_sam2'],np.packbits(p))
g.settings();g.torch.cuda.set_per_process_memory_fraction(.15)
g.evaluate(ply,measure)
q=g.Q;df=pd.DataFrame(rows);df.to_csv(q/'measured.csv',index=False)
np.savez_compressed(q/'examples.npz',**examples)
gather=[]
for split,f in [('all',df),('regular',df[~df.scene.isin(['scan24','scan97'])]),('dtu',df[df.scene.isin(['scan24','scan97'])])]:
    for kind,m in [('source',1),('transfer',0)]:
        d=f[f.source==m]
        for size,b in [('all',d),*d.groupby('size')]:
            item=dict(split=split,view=kind,size=size,targets=len(b[['scene','idx']].drop_duplicates()),n=len(b))
            for k in ['iou','boundary_iou','precision','recall']:
                for t in (k,'prior_'+k):item[t]=b[t].mean()
            gather.append(item)
            if size=='all':print(item,flush=True)
pd.DataFrame(gather).to_csv(q/'panels.csv',index=False)
primary=next(x for x in gather if (x["split"],x["view"],x["size"])==("regular","source","all"))
assert len(df)==1130 and primary["n"]==430 and abs(primary["iou"]-.639466)<1.e-6 and abs(primary["boundary_iou"]-.579992)<1e-6
print("PASS 430 primary, 600 source, 530 transfer")
