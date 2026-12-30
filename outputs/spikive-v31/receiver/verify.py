"""CPU audit of the sealed run, training split repeatability, passed physical samples and final FP/FN counts."""
from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
C=Path(__file__).resolve().parent
def load(p):return json.loads((C/p).read_text())
def sha(p):return hashlib.sha256((C/p).read_bytes()).hexdigest()
freeze=load('freeze.json')
post=load('predicted.json')
assert sha('freeze.json')==post['freeze']
for name,h in {**freeze['source'],**post['outputs']}.items():assert sha(name)==h
training=[];pulses=[]
rep=pd.read_csv(C/'diagnostic.csv').set_index('scene')
assert len(rep)==28
for s,h in freeze['models'].items():
    f=f'models/{s}.json'
    assert sha(f)==h
    a=load(f);p=a['models']['Receiver'];trace=a['trace']
    assert trace['proposal']['context']==0 and len(trace['seeds'])==32 and trace['mismatch']==0
    assert all(i['rows']<=320 for i in trace['seeds'])
    old=load(f'../calibration/models/{s}.json')
    assert a['source']==old['source']
    assert {k:v for k,v in trace.items() if k!='policy'}=={k:v for k,v in old['trace'].items() if k!='policy'}
    assert abs(a['contrast_std']-old['contrast_std'])<1.e-7 and abs(a['offset']-old['offset'])<1.e-7
    r=dict(scene=s,**p['parameters'],contrast_std=a['contrast_std'],offset=a['offset'],rows=p['rows'],steps=p['steps'],
        grad_error=p['grad_error'],edges=p['edges'],ms=a['ms'],MiB=a['MiB'],seeds=len(trace['seeds']),
        history=trace['history'],first=trace['first'],mismatch=trace['mismatch'])
    for k,val in old['models']['Conditional']['parameters'].items():
        r['delta_'+k]=r[k]-val
    assert abs(a['agreement']-rep.loc[s].drop_corr)<1.e-7
    r.update(dict(drop_corr=a['agreement'],grad_lambda=rep.loc[s].grad,err_lambda=abs(rep.loc[s].grad-rep.loc[s].finite_difference)))
    training.append(r)
    for panel in ('new','new-extra','new-reserve'):
        q=C/panel/f'{s}.npz'
        if not q.exists():continue
        inputs=load(q.with_suffix('.json'))
        assert inputs['model']==h
        with np.load(q)as z, np.load(C/'..'/'calibration'/panel/q.name)as y:
            b=z['Receiver'];b0=y['Conditional']
            n=load(f'../free/metrics/new/{s}.json')['n']
            assert b.dtype==np.uint8 and b.shape==b0.shape==(len(inputs['records']),(n+7)//8)
            for i,k in enumerate(inputs['records']):
                x=np.unpackbits(b[i]);x0=np.unpackbits(b0[i])
                assert x[k['id']] and x0[k['id']] and not x[n:].any() and x.sum()==k['n']
                pulses.append(dict(panel=panel,scene=s,i=i,**k,context_term=k['contrast']*p['parameters']['context'],
                       old_n=int(x0.sum()),lost=int((x0>x).sum()),gained=int((x>x0).sum())))
x=pd.DataFrame(training).sort_values('scene')
assert len(x)==28 and (x.grad_error<1.e-6).all() and (x.err_lambda<1.e-7).all()
x.to_csv(C/'training.csv',index=False)
print('Total',x[['ms','seeds','rows','edges','first','history','mismatch']].sum().to_dict())
print(x[['drop_corr','grad_lambda','err_lambda','delta_b','delta_pair','delta_context','delta_rho','delta_G']].agg(['min','mean','median','max']).T.to_string())
print('Zero inhibition',sum(x.inhibit.eq(0)))
pulses=pd.DataFrame(pulses)
assert len(pulses)==220
print('ID query ms',pulses[pulses.panel=='new'].query_ms.quantile([.5,.95]).tolist())
print('propagation ms',pulses[pulses.panel=='new'].propagate_ms.quantile([.5,.95]).tolist())
allpts=[]
for panel,n in [('new',304),('new-extra',80),('new-reserve',14)]:
    z=pd.read_csv(C/'paired'/panel/'views.csv')
    assert len(z)==3*n
    z['norm_fp']=z.fp/(z.tp+z.fn).clip(lower=1)
    z['norm_fn']=z.fn/(z.tp+z.fn).clip(lower=1)
    rows=pulses[pulses.panel==panel]
    for arm,prefix in [('Receiver','new'),('Conditional','old')]:
        m=z[z.arm==arm].groupby(['scene','i','size','name'])[['iou','precision','recall','norm_fp','norm_fn']].mean().add_prefix(prefix+'_').reset_index()
        rows=rows.merge(m,on=['scene','i']if prefix=='new'else['scene','i','size','name'],validate='one_to_one')
    rows['larger']=rows.n>rows.old_n
    rows['ratio']=rows.n/rows.old_n
    rows['delta_fp']=rows.new_norm_fp-rows.old_norm_fp
    allpts.append(rows)
u=pd.concat(allpts)
assert len(u)==220
u.to_csv(C/'pulse_audit.csv',index=False)
w=u[u.panel=='new']
for name,part in w.groupby('size'):
    print(name,len(part),'larger',part.larger.sum(),'unchanged',sum(part.n==part.old_n),'higher fp',sum(part.delta_fp>0))
    print('medians',part[['ratio','contrast','context_term','new_norm_fp','old_norm_fp']].median().to_dict())
absent=u[~u.observed]
if len(absent):
    print('no observation',absent[['panel','scene','name','id','n','old_n','new_iou','old_iou']].to_string(index=False))
    assert (absent.n==1).all() and (absent.old_n==1).all()
print('All 28 training source hashes, prefix IDs and 220 replay rows validated.')
