"""Separate scoring process. Import the exact frozen panel and require reproduction of prior metrics."""
from pathlib import Path
import sys,os,hashlib,json
import numpy as np
import pandas as pd
C=Path(__file__).resolve().parent; T=C.parent
def digest(fp):return hashlib.sha256(fp.read_bytes()).hexdigest()
def load(fp):return json.loads(fp.read_text())
def guard(event,args):
    if event!='open':return
    p,mode,flags=args
    if not isinstance(p,str):return
    path=Path(p).absolute()
    if flags&(os.O_WRONLY|os.O_RDWR) and '/outputs/' in str(path) and not path.is_relative_to(C):raise PermissionError(str(path))
sys.addaudithook(guard)
post=load(C/'predicted.json')
assert post['freeze']==digest(C/'freeze.json')
assert len(post['outputs'])==52
for f,sha in post['outputs'].items():assert digest(C/f)==sha
for s,h in load(C/'freeze.json')['models'].items():assert digest(C/'models'/f'{s}.json')==h
sys.path.insert(0,str(T/'code'))
import study_score as score
score.M=C/'paired'
score.modes=['SpectrumCompress','Conditional','Receiver']
base=load(T/'calibration/predicted.json')
groups=[('new',score.common,'',304),('new-extra',score.extra_common,'extra',80),('new-reserve',score.reserve_common,'reserve',14)]
for name,mod,sub,n in groups:
    path=score.M/name
    path.mkdir(exist_ok=True,parents=True)
    ordered=load(T/'judge'/((sub+'-' if sub else '')+'new-seeds.json'))
    q=load(T/f'free/qa/{name}.json')
    assert q['seedsha']==post['seed_hash'][name]
    for s in mod.seeds:
        out=path/f'{s}.npz'
        a=C/name/f'{s}.npz'
        b=T/f'free/{name}/{s}.npz'
        c=T/f'calibration/{name}/{s}.npz'
        assert digest(b)==q['sha256'][s] and digest(c)==base['outputs'][name+'/'+s+'.npz'] and base['seed_hash'][name]==q['seedsha']
        ours=load(a.with_suffix('.json'))['records']
        assert [r['id'] for r in ours]==[r['id']for r in load(c.with_suffix('.json'))['records']]==ordered[s]
        with np.load(a)as x,np.load(b)as y,np.load(c)as z:
            assert set(x.files)=={'Receiver'} and set(z.files)=={'Conditional'}
            arrays=dict(SpectrumCompress=y['V31'],Conditional=z['Conditional'],Receiver=x['Receiver'])
            assert len({v.shape for v in arrays.values()})==1
            if not out.is_file():np.savez_compressed(out,**arrays)
            with np.load(out)as ready:
                for k,v in arrays.items():assert np.array_equal(ready[k],v)
    score.panel(name,mod,sub,'current')
    assert len(pd.read_csv(path/'views.csv'))==len(score.modes)*n
baseline=pd.read_csv(T/'calibration/summary.csv')
report=[];tests=[];scenes=[]
for name,mod,sub,n in groups:
    d=pd.read_csv(score.M/name/'views.csv')
    for subset in ('all','N','small','medium','large'):
        a=d if subset=='all'else d[d['size'].eq(subset)|d.group.eq(subset)]
        if a.empty:continue
        fields=['iou','precision','recall']
        z=a.groupby(['arm','scene','i'])[fields].mean().groupby(['arm','scene']).mean()
        for k,b in z.groupby(level=0):
            p=a[a.arm==k]
            dif=b.loc[k].iou-z.loc[score.modes[0]].iou
            ci=np.percentile(np.random.default_rng(3109).choice(dif.values,size=(10000,len(dif))).mean(1),[2.5,97.5])
            r=dict(panel=name,subset=subset,arm=k,scenes=len(b),points=p.groupby(['scene','i']).ngroups,views=len(p),
                **b.mean().to_dict(),delta=dif.mean(),lo=ci[0],hi=ci[1])
            report.append(r)
            for (_,scene),stats in b.iterrows():scenes.append(dict(panel=name,subset=subset,arm=k,scene=scene,**stats.to_dict()))
            if k in score.modes[:2]:
                prev=baseline[(baseline.arm==k)&(baseline.panel==name)&(baseline.subset==subset)].iloc[0]
                for metric in fields+['delta','lo','hi','points','views','scenes']:
                    assert abs(prev[metric]-r[metric])<1.e-10,(name,subset,k,metric,prev[metric],r[metric])
            if k!='Conditional':continue
            for measure in fields:
                dif=z.loc['Receiver'][measure]-b.loc[k][measure]
                ci=np.percentile(np.random.default_rng(3109).choice(dif.values,size=(10000,len(dif))).mean(1),[2.5,97.5])
                tests.append(dict(panel=name,subset=subset,versus=k,metric=measure,scenes=len(dif),
                    delta=dif.mean(),lo=ci[0],hi=ci[1],won=(dif>0).sum(),tied=(dif==0).sum(),lost=(dif<0).sum()))
df=pd.DataFrame(report)
df.to_csv(C/'summary.csv',index=False)
pd.DataFrame(scenes).to_csv(C/'scenes.csv',index=False)
pd.DataFrame(tests).to_csv(C/'changes.csv',index=False)
print(df[(df.arm=='Receiver')|(df.panel.eq('new')&df.subset.isin(['all','small','large']))].round(4).to_string(index=False))
print('Reserved MiB',score.torch.cuda.max_memory_reserved()//2**20)

x=pd.DataFrame(tests)
row=x[x.panel=='new'].set_index(['subset','metric'])
decision=dict(small_precision=bool(row.loc[('small','precision'),'delta']>0),
              small_iou=bool(row.loc[('small','iou'),'delta']>0),
              large_recall=bool(row.loc[('large','recall'),'delta']>=0))
decision['passed']=all(decision.values())
(C/'decision.json').write_text(json.dumps(decision,indent=2))
print(decision)
