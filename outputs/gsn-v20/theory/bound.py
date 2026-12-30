"""Feasibility of one positive Gaussian set against all single-click references.
No classification, training, mask synthesis, threshold fitting or label feedback.
The tables bound micro-IoU across all cameras within each independent click.
"""
from pathlib import Path
import json,sys,os
from types import SimpleNamespace
import torch, numpy as np, pandas as pd
W=Path(__file__).resolve().parent
S=W.parent
D=Path('/dev/shm/gsn20/dominant')
sys.path[:0]=[str(D),str(S/'eval')]
import non_diff_mechanism
assert D in Path(non_diff_mechanism._C.__file__).parents
from protocol import PLY,CORE,E,cameras,sha,digest,read,js,MAIN
EXTRA='--extra'in sys.argv
if EXTRA:
    E=S/'large/eval'
    W=S/'large/theory'
    W.mkdir(exist_ok=True)
    def cameras():
        return {(s,c['view']):c for s,cs in js(S/'large/objects/cameras.json').items()for c in cs}
sys.path.insert(0,str(CORE))
from cuda_check import from_ply,mkcam
from core.renderer import render
from blocking_wait import setup

def ceiling(pos,neg,foreground,free):
    # Relax all other pixels independently, then use the fractional-knapsack
    # ordering of contributions for every remaining binary Gaussian decision.
    idx=np.flatnonzero(pos)
    order=idx[np.argsort(neg[idx]/pos[idx],kind='stable')]
    tp=free+np.cumsum(pos[order])
    fp=np.cumsum(neg[order])
    return float(max(free/max(foreground,1),np.max(tp/(foreground+fp),initial=0.)))

@torch.no_grad()
def physical(s,t,group,cameras,refs):
    name=f'{s}_{t}'
    cloud=PLY/f'{s}/{t}.ply'
    meta=js(cloud.with_suffix('.json')); n=meta['n']
    fields=from_ply(cloud,3)
    assert n==len(fields._xyz)<2**24 and digest(cloud)==meta['ply_sha']
    bkg=torch.zeros(3,device='cuda')
    pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    masks=np.load(E/f'fields/{name}.npz')
    with np.load(E/f'fields/{name}_3d.npz')as package:
        chosen={k:np.unpackbits(package[f'{k}_selected'],axis=1,count=n)for k in MAIN}
    frames={};proof=[]
    for a in read(E/f'fields/{name}_alpha.csv'):
        v=int(a['view']);c=cameras[s,v];w,h=c['size']
        cam=mkcam(None,(f"{v:04d}.png",w,h,np.r_[c['K']],np.array(c['R']).reshape(3,3),np.r_[c['T']]))
        q=int(group[group.view==v].q.iloc[0])
        color=torch.zeros((n,3),device='cuda')
        color[:,2]=torch.as_tensor(chosen['U20'][q],device='cuda')
        r=render(cam,fields,pipe,bkg,override_color=color)
        alpha=r['rend_alpha'][0].cpu().numpy()
        assert sha(alpha)==a['alpha_sha']
        peaks,weights,out=r['render'].cpu().numpy()
        assert np.array_equal(np.packbits(out>=.5),masks[f'U20_{q}_{v}'])
        inside=weights.ravel()>.50001
        ix=np.flatnonzero(inside)
        ids=peaks.ravel()[ix].astype(np.int32)-1
        assert np.all((ids>=0)&(ids<n))
        count=np.bincount(ids,minlength=n)
        frames[v]=(ix,ids,count,w*h)
        proof.append(dict(scene=s,teacher=t,view=v,alpha=sha(alpha),control=sha(np.packbits(out>=.5)),
                          pixels=w*h,strong=len(ix),ids=sha(np.ascontiguousarray(ids)),index=sha(ix)))
        del r,cam
    rows=[]
    for q,b in group.groupby('q'):
        assert len(b)>=2 and b.source.sum()==1
        # Positive and negative counts for each ID in each view.
        pos=[];neg=[];fg=0;hole=0
        for row in b.itertuples(index=False):
            v=row.view;ix,ids,count,area=frames[v]
            y=np.unpackbits(refs[s,v,int(row.tx),int(row.ty)],count=area)
            assert y.sum()==row.ref_area
            p=np.bincount(ids[y[ix].astype(bool)],minlength=n)
            pos.append(p);neg.append(count-p)
            fg+=int(row.ref_area);hole+=int(row.raw_uncovered)
            for arm in MAIN:
                old=np.unpackbits(masks[f'{arm}_{q}_{v}'],count=area)
                assert np.array_equal(old[ix],chosen[arm][q,ids])
        pos=np.array(pos);neg=np.array(neg)
        p=pos.sum(0);r=neg.sum(0)
        per=np.minimum(pos,neg).sum()
        together=np.minimum(p,r).sum()
        free=fg-p.sum()-hole
        assert free>=0 and together>=per
        coupled=ceiling(p,r,fg,free)
        single=ceiling(pos.ravel(),neg.ravel(),fg,free)
        actual=b.intersection.sum()/max(1,b.union.sum())
        assert actual<=coupled+1.e-12 and coupled<=single+1.e-12
        x=b.iloc[0]
        data=dict(scene=s,teacher=t,idx=x.idx,name=x['name'],size=x['size'],kind=x.kind,q=q,views=len(b),
                  fg=fg,dominant_fg=p.sum(),strong_fraction=p.sum()/max(1,fg),uncovered=hole,
                  fixed_conflicts=together,individual_conflicts=per,additional_conflicts=together-per,
                  fixed_fraction=together/max(1,fg),additional_fraction=(together-per)/max(1,fg),
                  conflicting_ids=((p>0)&(r>0)).sum(),oracle_free=free,
                  pooled_weak_bound=single,pooled_fixed_bound=coupled,bound_gap=single-coupled,
                  pooled_U20=actual)
        for k in MAIN:
            err=np.where(chosen[k][q],r,p).sum()
            assert err>=together
            data[k+'_excess']=(err-together)/max(1,fg)
        rows.append(data)
    masks.close()
    print(name,len(frames),len(rows),sum(r['additional_conflicts']>0 for r in rows),flush=True)
    return rows,proof

def run():
    setup()
    stats=pd.read_csv(E/'clicks.csv.gz').query("inside==1 and method=='U20'")
    refs={}
    for (s,v),g in pd.read_csv(E/'reference.csv').groupby(['scene','view']):
        with np.load(E/f'references/{s}_{v}.npz')as z:
            for row in g.itertuples():
                mask=z[f'{row.x}_{row.y}'][row.k];assert sha(mask)==row.sha
                refs[s,v,row.x,row.y]=mask
    cams=cameras();rows=[];proof=[]
    for (s,t),group in stats.groupby(['scene','teacher']):
        values,checks=physical(s,t,group,cams,refs)
        rows+=values;proof+=checks
    a=pd.DataFrame(rows)
    assert len(a)==(192 if EXTRA else 492)
    a.to_csv(W/'consistency.csv',index=False)
    pd.DataFrame(proof).to_csv(W/'camera.csv',index=False)
    a['any_extra']=a.additional_conflicts>0
    summary=[]
    for key in ['all','large','small','object','component']:
        f=a if key=='all'else a[(a['size']==key)|(a.kind==key)]
        if f.empty:continue
        m=f.groupby(['scene','idx','teacher']).mean(numeric_only=True).groupby(level=[0,1]).mean()
        fields='strong_fraction fixed_fraction additional_fraction pooled_weak_bound pooled_fixed_bound bound_gap pooled_U20 U18_excess U19_excess U20_excess'.split()
        summary.append(dict(subset=key,targets=len(m),queries=len(f),queries_conflict=f.any_extra.sum(),
                            **m[fields].mean().to_dict()))
    print(pd.DataFrame(summary).round(6).to_string(index=False))
    pd.DataFrame(summary).to_csv(W/'bound.csv',index=False)
if __name__=='__main__':run()

