"""Re-pick every pixel on each reconstruction; never transfer Gaussian IDs between models.
Use three color channels for three independent selections sharing the exact same visibility.
"""
import json, csv, sys, hashlib, time
from pathlib import Path
import torch, numpy as np
from stage import RUN, W, STEPS, OUT, source, workdir
import score_rbf as S
from temporal import Temporal
import relay_engine as re
from native import Fast
from fit import Evidence
from ablate import sparse, adapt
from common import engine
from rbf_engine import Packed
from bench import fnv
from projection_check import paint
M=OUT/'metrics'
PRIOR=OUT.parent/'gsn-rbf-pulse'
SCHEDULE=['same','window','stop','adaptive','short','three','carry','guarded']
def dataset(sc,arm):
    if arm=='old':
        return RUN/'scenes'/sc,None,None
    path=source(sc,arm)
    return path,path/'net',OUT/'models'/f'{sc}_{arm}_temporal.bin'
def networks(sc,arm,with_controls=True):
    path,net,model=dataset(sc,arm)
    d=Temporal(sc,net,model)
    re.OUT=net or PRIOR
    re.LAB=net or PRIOR.parent/'gsn-lab'
    old=re.Relay(sc)
    assert old.n==d.n
    refs=dict(relay=old)
    if with_controls:
        if net is None:
            for name,tag in [('near','near'),('pulse','ray')]:
                refs[name]=engine(path/f'extended/{tag}_instant_snn.npz')
        else:
            for name,tag in [('near','knn'),('pulse','ray')]:
                ev=Evidence(path/'data',tag)
                p=ev.score('votes');th=adapt(ev,p)
                w=np.where(p>=.75,p+.14,np.where(p>=.55,.375+.625*(p-.55),0.))
                refs[name]=Fast(sparse(ev,w,th,0.))
        refs['rbf']=old.core
    return d,refs

def predictions(seed,d,refs):
    choices={}
    for k in SCHEDULE:
        ids,ends,reads=d.click(seed,k)
        trace=d.trace()
        choices[k]=ids,ends,reads,trace
    for k,obj in refs.items():
        ids,ends,reads=obj.click(seed) if seed>=0 else (np.zeros(0,'i4'),np.zeros(0,'i4'),0)
        if k=='relay':
            assert np.array_equal(ids,choices['same'][0]) and np.array_equal(ends,choices['same'][1]),(k,seed)
            continue
        choices[k]=ids,ends,reads,{}
    return choices

def all_masks(R,t,choices):
    # Treat the three RGB channels as three separate scalar reads of this ray.
    keys=list(choices)
    pix={}
    for start in range(0,len(keys),3):
        group=keys[start:start+3]
        R.rgb.zero_()
        for j,k in enumerate(group):R.rgb[torch.as_tensor(choices[k][0],device='cuda',dtype=torch.long),j]=1.
        im=R.render(R.camera(t),R.m,R.pipe,R.bg,override_color=R.rgb)
        if start==0:
            A=im['rend_alpha'][0].cpu().numpy()
            if not np.isfinite(A).all():raise ValueError('invalid alpha')
        masks=im['render'].cpu().numpy()
        for j,k in enumerate(group):pix[k]=masks[j]
    return A,pix

def read_score(sc,arm):
    if arm=='old':
        tags=['relay','near','pulse','rbf']
        return {(r['direction'],int(r['idx']),int(r['click']),int(r['view']),('same' if k=='relay' else k)):r
          for k in tags for r in S.read(PRIOR/f'metrics/scores_{k}.csv') if r['scene']==sc}
    if arm=='control' and sc in ['room','truck','scan97']:
        ver='repeat' if sc=='truck' else 'fixed'
        return {('A',int(r['idx']),int(r['click']),int(r['view']),('same' if r['method']=='relay' else r['method'])):r
          for r in S.read(PRIOR/f"metrics/long_{ver}_{sc}_{STEPS[sc]}.csv") if r['method'] in ['relay','near','pulse','rbf']}
    return {}

def pick(path,t):
    p=path/f'obs/pick{t}.npz'
    if not p.exists():p=path/f'pick{t}.npz'
    return np.load(p)['ids']

@torch.no_grad()
def evaluate(sc,arm):
    path,net,model=dataset(sc,arm)
    device=S.setup_device()
    R=S.Renderer(path)
    import non_diff_mechanism
    if net is not None:assert str(RUN/'corrected') in non_diff_mechanism._C.__file__
    d,refs=networks(sc,arm)
    assert d.n==len(R.rgb)
    marks=[z for z in S.cases(False) if z['scene']==sc]
    source_view=marks[0]['src']
    labels=list(S.ground_truth(RUN/'scenes'/sc,R))
    seeds={t:pick(path,t) for t in set(z['src'] for z in marks)}
    based=read_score(sc,arm);matches=0
    snapshots=W/'masks'/arm;snapshots.mkdir(parents=True,exist_ok=True)
    scores=[];calls=[]
    step=(30000 if sc=='scan24' else 1500) if arm=='old' else STEPS[sc]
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
        if arm=='old':assert seed==z['seed']
        choice=predictions(seed,d,refs)
        row=dict(**z,name=name,size=size,env=env,arm=arm,step=step,n_gs=d.n)
        row['seed']=seed
        diag={}
        for k,(ids,ends,num,trace) in choice.items():
            assert not len(ids) if seed<0 else (ids[0]==seed and ids.max()<d.n and ids.min()>=0 and len(np.unique(ids))==len(ids))
            diag[k]=dict(method=k,n=len(ids),hash=fnv(ids),waves=len(ends),reads=num)
            if trace:calls.append({**row,**diag[k],**trace})
        for t,(gt,neg) in views.items():
            A,pix=all_masks(R,t,choice)
            center=z['click']==0 and z['direction']=='A'
            if center:
                # Independent single-selection reference.
                raw,alpha,_=paint(R,t,choice['adaptive'][0])
                assert np.array_equal(raw>=.5,pix['adaptive']>=.5) and np.max(np.abs(alpha-A))<1.e-5
                np.savez_compressed(snapshots/f'{sc}_{idx}_{t}.npz',
                       alpha=np.rint(255*A).clip(0,255).astype('u1'),**{k:v>=.5 for k,v in pix.items()})
            extra=dict(view=t,source=t==z['src'],gt_px=int(gt.sum()),coverage=(A[gt]>=.5).mean(),a_gt=A[gt].mean(),psnr=quality[t])
            for k,raw in pix.items():
                pred=raw>=.5
                metrics=S.score(pred,gt)
                q=(z['direction'],idx,z['click'],t,k)
                if q in based:
                    b=based[q]
                    assert (int(b['seed'])==seed and int(b['n'])==diag[k]['n'] and
                             abs(float(b['iou'])-metrics['iou'])<=1.e-12),(q,seed,diag[k],metrics,b)
                    matches+=1
                scores.append({**row,**extra,**diag[k],**metrics,
                               'norm_iou':S.score((A>.05)&(raw>=.5*A),gt)['iou'],
                               'bleed':int((pred&neg).sum()) if neg is not None else ''})
    assert matches==len(based)
    print(sc,arm,'old checks',matches,'queries',len(marks),'projected masks',len(scores),flush=True)
    S.save(M/f'trace_{arm}_{sc}.csv',calls)
    S.save(M/f'results_{arm}_{sc}.csv',scores)
if __name__=='__main__':evaluate(*sys.argv[1:])

