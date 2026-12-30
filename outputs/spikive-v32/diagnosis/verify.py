"""CPU-only verifier of the historical sensitivity experiment. No fresh V32 data are consumed."""
from pathlib import Path
from hashlib import sha256
import json, argparse
import numpy as np
import pandas as pd
from scipy.special import expit

T=Path(__file__).resolve().parent
V=T.parents[1]/'spikive-v31'
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    return pd.read_csv(T/p)

def recover():
    for d in (V/'receiver',V/'calibration'):
        for h,name in (line.split(maxsplit=1)for line in (d/'evidence.sha256').read_text().splitlines()):
            assert digest(d/name)==h,name
    for h,name in (line.split()for line in (T/'locked.sha256').read_text().splitlines()):
        assert digest(T/name)==h
    for name,h in read(T/'sealed.json').items():
        assert digest(T/name)==h
    summaries=rows('loss-profile.csv').set_index('scene')
    assert len(summaries)==28 and summaries.n.sum()==286076
    old=pd.read_csv(V/'receiver/diagnostic.csv').set_index('scene')
    phases=rows('phase-by-scene.csv')
    for s,row in summaries.iterrows():
        f=read(V/f'receiver/models/{s}.json')
        c=read(V/f'calibration/models/{s}.json')
        assert f['trace']['seeds']==c['trace']['seeds'] and f['source']==c['source']
        assert len(f['trace']['seeds'])==32 and f['models']['Receiver']['parameters']['inhibit']==0
        with np.load(T/f'work/events/{s}.npz')as z:
            n=len(z['x'])
            assert n==row.n and len(np.unique(z['seed']))==32
            assert {int(v)for v in z['side']}=={0x5555,0x2aaa}
            assert (z['count']>0).all() and (z['count'][z['tick']==1]==1).all()
            q=expit(z['y']+z['offset']+z['latent']-.5-z['alt_h']/z['alt_sigma'])
            assert np.allclose(q,z['q'],atol=1.e-13)
            u=z['u'];h=z['h']
            g=((q-expit(u))*h).mean()
            assert abs(g-row.grad)<1.e-12 and abs(g-old.loc[s,'grad'])<1.e-9
            assert np.allclose(h,z['signed']+z['spread'],rtol=0,atol=1.e-6)
            assert abs(g-row.g_signed-row.g_spread)<1.e-8
            assert h.min()>=0 and g>0
            root=row.signed_opt
            assert root<0 and abs(((q-expit(u-root*h))*h).mean()+root/n)<1.e-10
            gs=phases[(phases.scene==s)&phases.group.isin(['launch','later'])]
            assert gs.n.sum()==n and abs(gs.contribution.sum()-g)<1.e-11
    assert (summaries.fd_error<1.e-10).all()
    assert (summaries.partial_current_neighbour_phase<0).sum()==24
    return summaries
def angular():
    a=rows('angular.csv')
    assert len(a)==224 and a.mismatch.max()<1.e-5 and a.fd_error.max()<1.e-8
    out=[]
    for (role,norm),f in a.groupby(['role','normalize']):
        assert f.synapses.sum()==833973 and f.rows.sum()==286076
        assert f.support.sum()==830904 and f.both_common.sum()==830067
        for c,w in zip(['grad','early','late'],[f.rows,f.early_n,f.rows-f.early_n]):
            v=(f[c]*w).groupby(f.scene).sum()/w.groupby(f.scene).sum()
            assert len(v)==28
            out.append(dict(model=role,conserve=norm,phase=c,mean=v.mean(),negatives=int((v<0).sum()),
                         minimum=v.min(),maximum=v.max(),kitchen=v['d_kitchen'],horse=v['d_Horse']))
    return pd.DataFrame(out)
def replay():
    raw=rows('event-public.csv')
    assert len(raw)==162*7 and raw.scene.nunique()==28
    seeds=read(V/'judge/new-seeds.json')
    events=raw.set_index(['scene','arm','i']).sort_index()
    out=[]
    counts=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1).astype('int64')
    for s in raw.scene.unique():
        with np.load(T/f'work/public/{s}.npz')as r:
            ref=r['Receiver'];prior=events.loc[s,'Receiver']
            assert np.array_equal(prior.id,seeds[s])
            for label in r.files:
                b=r[label]
                now=events.loc[s,label]
                assert np.array_equal(counts[b].sum(1),now.n)
                assert np.array_equal(now.id,prior.id)
                inc=counts[b&~ref].sum(1);dec=counts[ref&~b].sum(1)
                for i in now.index:
                    out.append(dict(scene=s,i=i,arm=label,gained=inc[i],lost=dec[i],membership=int(inc[i]+dec[i]>0),
                        order=int(now.loc[i,'hash']!=prior.loc[i,'hash']),first=int(now.loc[i,'first']!=prior.loc[i,'first']),
                        neurons=now.loc[i,'n']))
    changes=pd.DataFrame(out)
    items=changes.groupby('arm').sum(numeric_only=True).drop(columns='i').reset_index()
    pivot=items.set_index('arm')
    assert pivot.loc['First',['first','membership','gained','lost']].to_list()==[35,9,12,14]
    assert pivot.loc['Late',['first','gained','lost']].to_list()==[0,735009,0]
    assert pivot.loc['Signed',['gained','lost']].to_list()==[89547,98]
    assert (pivot.neurons-pivot.loc['Receiver','neurons']==pivot.gained-pivot.lost).all()
    views=rows('work/paired/new/views.csv')
    assert len(views)==304*8
    prior=pd.read_csv(V/'receiver/paired/new/views.csv')
    assert len(views.merge(prior,on=['scene','arm','view','i','tp','fp','fn'],validate='1:1'))==3*304
    assert np.allclose(views.tp/(views.tp+views.fp+views.fn),views.iou)
    results=views.groupby(['arm','scene','i','name','size'],as_index=False)[['iou','precision','recall']].mean()
    results=results.merge(raw,on=['arm','scene','i'],validate='1:1')
    groups=rows('interventions.csv').set_index(['group','arm'])
    for group in ['all','small','medium','large']:
        f=results if group=='all'else results[results['size']==group]
        pooled=f.groupby(['arm','scene'])[['iou','precision','recall']].mean().groupby('arm').mean()
        for label,v in pooled.iterrows():
            assert np.allclose(v,groups.loc[(group,label),v.index])
    return items
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true',help='Create derived summaries on the first run only')
    args=parser.parse_args()
    table=recover()
    for k,v in [('angular-summary',angular()),('sets',replay())]:
        path=T/(k+'.csv')
        if args.export:v.to_csv(path,index=False,mode='x')
        pd.testing.assert_frame_equal(pd.read_csv(path),v)
        print(k,v.to_string(index=False),sep='\n')
    print('PASS | frozen model + trace, 286076 prefixes, 833973 synapses, 162 clicks, 304 transfers, 7 interventions including two controls')
