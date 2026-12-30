"""Paired V4 and V5 on the same scene. Re-pick fixed camera rays per geometry.
Do not condition prediction on names, annotations, or evaluation pixels.
"""
import json, time
import numpy as np,torch
import score_rbf as S
from stage5 import path_for,post,net,OUT,TMP,pref
from train_extended import RUN,STEPS
from pulse5 import Pulse5
from temporal import Temporal
from eval_extended import pick,all_masks,paint,fnv
from fit import Evidence
from ablate import sparse,adapt
from native import Fast
from scale5 import Scale5

def near_model(path):
    ev=Evidence(path/'data','knn')
    p=ev.score('votes');th=adapt(ev,p)
    w=np.where(p>=.75,p+.14,np.where(p>=.55,.375+.625*(p-.55),0.))
    return Fast(sparse(ev,w,th,0.))

class Trial:
    def __init__(self,arm,sc):
        self.path=path=path_for(arm,sc)
        self.d=d=Temporal(sc,path/'net',post(arm,sc))
        self.p=p=Pulse5(arm,sc,d)
        self.near=near_model(path)
        self.scale=Scale5(sc,d,path,policy=p.model)
    def choices(self,seed):
        d=self.d;p=self.p
        choices={};extra={}
        for key in ['same','adaptive','guarded']:
            choices[key]=(*d.click(seed,key),d.trace())
        checks=p.click(seed,'unchanged')
        for j in range(2):assert np.array_equal(checks[j],choices['same'][j]),(j,seed)
        for key in ('lag','veto','localstop','online','local','relay','route','joint_lag','joint_stop','joint'):
            choices[key]=(*p.click(seed,key),p.trace())
        scale=self.scale.click(seed,base=choices['joint'][0])
        extra=self.scale.trace()
        for key in ['scale','proposal']:
            ids=scale[key]
            choices[key]=(ids,[],0,{})
        choices['near']=(*self.near.click(seed),{}) if seed>=0 else (np.empty(0,'i4'),[],0,{})
        return choices,extra

@torch.no_grad()
def evaluate(arm,sc):
    device=S.setup_device()
    trial=Trial(arm,sc)
    path=trial.path
    R=S.Renderer(path)
    import non_diff_mechanism
    assert str(RUN/'corrected') in non_diff_mechanism._C.__file__
    n=trial.d.n
    assert n==len(R.rgb)
    marks=[z for z in S.cases(False) if z['scene']==sc]
    labels=list(S.ground_truth(RUN/'scenes'/sc,R))
    seeds={t:pick(path,t) for t in set(z['src'] for z in marks)}
    scores=[];calls=[];scale=[]
    snap=TMP/'masks'/arm;snap.mkdir(parents=True,exist_ok=True)
    quality={}
    for v in labels:
        for t in v[-1]:
            if t in quality:continue
            img=R.photo(t)
            gt=S.getimage(RUN/'scenes'/sc,t).astype('f4')/255.
            quality[t]=float(-10*np.log10(np.mean((img-gt)**2)))
    for z in marks:
        idx=z['idx'];name,size,env,views=labels[idx]
        seed=int(seeds[z['src']][z['y'],z['x']])
        choice,details=trial.choices(seed)
        row=dict(**z,name=name,size=size,env=env,arm=arm,step=int(trial.path.name),n_gs=n)
        row['seed']=seed
        diag={}
        if details:scale.append({**row,**details})
        for k,(ids,ends,num,trace) in choice.items():
            if seed==-1:assert len(ids)==0
            elif len(ids)==0:assert k=='proposal'
            else:
                assert k=='proposal' or ids[0]==seed
                assert ids.max()<n and ids.min()>=0 and len(np.unique(ids))==len(ids)
            diag[k]=dict(method=k,n=len(ids),hash=fnv(ids),waves=len(ends),reads=num)
            if trace and seed>=0:calls.append({**row,**diag[k], 'different_relay':0,**trace})
        for t,(gt,neg) in views.items():
            A,pix=all_masks(R,t,choice)
            if z['click']==0 and z['direction']=='A':
                raw,alpha,_=paint(R,t,choice['joint'][0])
                assert np.array_equal(raw>=.5,pix['joint']>=.5) and np.max(np.abs(alpha-A))<1.e-5
                np.savez_compressed(snap/f'{sc}_{idx}_{t}.npz',alpha=np.rint(255*A).clip(0,255).astype('u1'),
                       **{k:v>=.5 for k,v in pix.items()},
                       joint_normal=(A>.05)&(pix['joint']>=.5*A),scale_normal=(A>.05)&(pix['scale']>=.5*A),gt=gt)
            extra=dict(view=t,source=t==z['src'],gt_px=int(gt.sum()),coverage=(A[gt]>=.5).mean(),a_gt=A[gt].mean(),psnr=quality[t])
            for k,raw in pix.items():
                pred=raw>=.5
                metrics=S.score(pred,gt)
                scores.append({**row,**extra,**diag[k],**metrics,
                               'norm_iou':S.score((A>.05)&(raw>=.5*A),gt)['iou'],
                               'bleed':int((pred&neg).sum()) if neg is not None else ''})
    assert len(marks)>0 and len(scores)>0
    print(sc,arm,'queries',len(marks),'projections x methods',len(scores),flush=True)
    M=OUT/'metrics'
    S.save(M/f'trace_{arm}_{sc}.csv',calls)
    if scale:S.save(M/f'scale_{arm}_{sc}.csv',scale)
    S.save(M/f'eval_{arm}_{sc}.csv',scores)
    for k in choice:
        z=[r for r in scores if r['method']==k and r['direction']=='A' and int(r['click'])==0 and (r['source'] or r['size']=='dtu')]
        print(k,len(z),np.round(100*np.mean([r['iou'] for r in z]),2))
