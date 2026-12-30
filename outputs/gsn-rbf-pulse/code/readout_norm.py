"""Exactly the same 3D selection. Measure what changes if mask mass is normalized.
No click threshold is inferred from the labels. Never mix methods or denominators."""
from score_rbf import *
from projection_check import paint
from compare_rbf import groups
from collections import defaultdict
METHODS=['near','pulse','pulse_gate','rbf','focus','relay']
@torch.no_grad()
def run():
    driver=setup_device();cv=[]
    path=RUN/'rbf/evaluation/norm';path.mkdir(exist_ok=True)
    orig={k:{key(v):v for v in read(METRICS/f'scores_{k}.csv')} for k in METHODS}
    for sc in SCENES:
        r=RUN/'scenes'/sc;R=Renderer(r)
        labels=list(ground_truth(r,R))
        suite=Suite(r,METHODS,native())
        for z in cases(True):
            if z['scene']!=sc:continue
            preds=suite.decode(z['seed'])
            name,size,_,maps=labels[z['idx']]
            for t,(gt,neg) in maps.items():
                if z['click']!=0 and t!=z['src']:continue
                buf={}
                for k in METHODS:
                    ids=preds[k][0]
                    mass,a,delta=paint(R,t,ids)
                    h=mass>=.5;norm=(a>.05)&(mass>=.5*a)
                    old=orig[k][key(dict(**z,view=t,method=k))]
                    assert int(old['n'])==len(ids) and score(h,gt)['iou']==float(old['iou'])
                    if z['click']==0:buf[k]=norm
                    cv.append(dict(**z,method=k,name=name,size=size,view=t,source=t==z['src'],alpha=float(a[gt].mean()),a_ceiling=float((a[gt]>=.5).mean()),iou=float(old['iou']),normalized=score(norm,gt)['iou'],bleed=old['bleed'],norm_bleed=int((norm&neg).sum()) if neg is not None else '',fp=old['fp'],norm_fp=int((norm&~gt).sum())))
                if buf:np.savez_compressed(path/f"{sc}_{z['idx']}_{t}.npz",alpha=np.rint(255*a).clip(0,255).astype('u1'),**buf)
        print(sc,len(cv),flush=True)
    save(METRICS/'normalized.csv',cv)
    buckets=defaultdict(list)
    for r in cv:
        if r['size']=='dtu':gs=[r['scene']]
        elif r['click']!=0:gs=['five']
        elif r['source']:gs=['all','five',r['size'],r['scene']]
        else:gs=['B']
        for g in gs:buckets[g,r['method']].append(r)
    rows=[]
    for (g,k),rr in buckets.items():
        avg=lambda v:np.mean([a[v] for a in rr])
        total=lambda v:sum(int(a[v]) for a in rr if a[v]!='')
        rows.append(dict(group=g,method=k,n=len(rr),iou=avg('iou'),normalized=avg('normalized'),coverage=avg('a_ceiling'),fp=total('fp'),norm_fp=total('norm_fp'),bleed=total('bleed'),norm_bleed=total('norm_bleed')))
    save(METRICS/'normalized_summary.csv',rows)
if __name__=='__main__':run()
