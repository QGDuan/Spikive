"""Renderer-only transfer checks. All weights are frozen before scoring.
Compare global damping, random reassignment and learned locations. Interventions
which replace only one parameter block are counterfactuals, not novel training.
"""
from pathlib import Path
from statistics import mean
import gc,json,tempfile,time
import numpy as np
import torch
from r10_train import device,boot,get_params,gt,loadp,TMP
from r10_pack import ROOT,STORE,base,SCENES,restore
from r10_cold import setup
from r10_coldpack import restore as cold_restore,ARCHIVE
from r10_eval import scores
from r10_metrics import KEYS
MEASURES=('anchor','direct','protected','pooled','equal_mean','shuffled','geometry_only','opacity_only','radiance_only','dc_only','higher_only')
both=MEASURES[:3]
def path(sc,protocol):
    return ROOT/f'render/{sc}/ablate_{protocol}.csv'
def variant(name,x,y,factor,pooled):
    if name=='anchor':return x
    if name=='direct':return y
    subset={'geometry_only':[(0,3),(55,61)],'opacity_only':[(54,55)],'radiance_only':[(6,54)],'dc_only':[(6,9)],'higher_only':[(9,54)]}
    if name=='pooled':factor=np.full_like(factor,pooled)
    if name=='equal_mean':factor=np.full_like(factor,factor.mean())
    if name=='shuffled':factor=np.random.default_rng(24).permutation(factor)
    z=x.copy()
    for i,j in subset.get(name,[(0,3),(6,61)]):
        z[:,i:j]=x[:,i:j]+factor[:,None]*(y[:,i:j]-x[:,i:j])
    assert np.array_equal(z[:,61:],x[:,61:])
    return z
@torch.no_grad()
def run(sc,S,td,protocol):
    if path(sc,protocol).exists():return
    refs={}
    if protocol=='continuation':
        h,x=base.restore(sc,'rgb')
        t,R,train,held=boot(sc,S,td,h,x)
        folder=STORE/sc
        h2,y=restore(sc,'rgb')
        for key,k in zip(both,['v8','rgb','safe_rgb']):
            for row in base.read_csv(ROOT/f'render/{sc}/{k}_views.csv'):refs[key,int(row['view'])]=row
    else:
        for _ in range(2600):
            if (ARCHIVE/f'guide/{sc}/reliability.json').exists():break
            time.sleep(1.)
        h,unused,R,train,held=setup(sc,S,td)
        del unused
        h,x=cold_restore(sc,'anchor_repeat')
        h2,y=cold_restore(sc,'8140')
        folder=ARCHIVE/'guide'/sc
        src=ROOT/f'render/cold/{sc}'
        conv=dict(zip(['anchor_repeat','8140','protected'],both))
        for row in base.read_csv(src/'views.csv')+base.read_csv(src/'protected.csv'):
            if row['step'] in conv:refs[conv[row['step']],int(row['view'])]=row
    assert h==h2 and np.array_equal(x[:,61:],y[:,61:])
    meta=json.loads((folder/'reliability.json').read_text())
    w=np.load(folder/'reliability.npy')
    assert base.sha(w)==meta['sha'] and base.file_digest(h,x)==meta['base']
    assert set(train).isdisjoint(held)
    photos={v:gt(R,v)for v in train+held}
    zeros={s:torch.zeros((32,*s),device='cuda')for s in set(tuple(t.shape[1:])for t in photos.values())}
    rows=[]
    for name in MEASURES:
        z=variant(name,x,y,w,meta['pooled'])
        digest=base.file_digest(h,z)
        loadp(z,get_params(R.m));del z
        if name in both:assert digest==refs[name,held[0]]['ply_sha']
        for v in (train+held if name in both else held):
            target=photos[v];c=R.camera(v)
            c._semantic_cuda_cache=zeros[tuple(target.shape[1:])]
            try:out=R.render(c,R.m,R.pipe,R.bg)
            finally:c._semantic_cuda_cache=None
            q=scores(out,target)
            if v in held and name in both:
                row=refs[name,v]
                assert row['alpha_sha']==q['alpha_sha']and abs(float(row['psnr'])-q['psnr'])<2.e-5
            rows.append(dict(protocol=protocol,scene=sc,variant=name,split='train'if v in train else 'held',view=v,ply_sha=digest,**q))
            del out
    base.write_csv(path(sc,protocol),rows)
    print(protocol,sc,len(rows),flush=True)
def aggregate():
    rows=[];scenes=[];summary=[]
    for protocol in ['continuation','cold']:
        available=[sc for sc in SCENES if path(sc,protocol).exists()]
        for sc in available:
            data=base.read_csv(path(sc,protocol));rows+=data
            for split in ['train','held']:
                for key in (both if split=='train'else MEASURES):
                    items=[q for q in data if q['split']==split and q['variant']==key]
                    scenes.append(dict(protocol=protocol,scene=sc,split=split,variant=key,n=len(items),
                          **{k:mean(float(q[k])for q in items)for k in KEYS}))
        if len(available)==8:
            for split in ['train','held']:
                for key in (both if split=='train'else MEASURES):
                    cases=[q for q in scenes if q['protocol']==protocol and q['split']==split and q['variant']==key]
                    assert len(cases)==8
                    summary.append(dict(protocol=protocol,split=split,variant=key,n=sum(q['n']for q in cases),**{k:mean(q[k]for q in cases)for k in KEYS}))
    for k,data in [('views',rows),('scenes',scenes),('summary',summary)]:
        if data:base.write_csv(ROOT/f'metrics/r10_ablate_{k}.csv',data)
if __name__=='__main__':
    S,driver=device()
    for protocol in ['continuation','cold']:
        for sc in SCENES:
            with tempfile.TemporaryDirectory(dir=TMP)as td:run(sc,S,Path(td),protocol)
            gc.collect();torch.cuda.empty_cache();aggregate()
