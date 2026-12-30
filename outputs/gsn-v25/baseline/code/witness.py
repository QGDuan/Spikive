"""Produce one actually observed non-self trigger per legacy or native target.
A failed first-choice anchor remains failed in all paired comparisons.
"""
from summarize import records
from replay import *
def evidence(native):
    rows=[];detail=[];pairs,metrics=layout(native)
    for r in records('F25',native):
        for x in r['anchored']:
            j=x['j'];seed=x['seed'];mech=x['mechanism'];tick=x['fired'];attempt='fixed'
            if not tick:
                sweep=read(metrics/'F25'/('witness_'+r['tag']+'_'+str(j)+'.json'))
                hits=[v for v in sweep if v['response']['active']]
                assert hits
                for v in sweep:
                    assert v['response']['target']==j and v['seed']!=j
                    if v['seed'] not in (x['seed'],hits[0]['seed']):continue
                    a=v['response'];u=a['pulses'][0];w=r['w']
                    base=w[0]+w[1]*(2*u['p']-1)+w[2]*u['seed_similarity']
                    m=u['amp'];need=-base/(base+w[3]);potential=base+w[3]*m/(1+m)
                    assert len(a['pulses'])==1 and a['active']==(potential>=0)
                    detail.append(dict(scene=r['scene'],teacher=r['teacher'],target=j,seed=v['seed'],sender=u['i'],
                      tick=u['t'],support=u['p'],cosine=u['seed_similarity'],bias=w[0],effective_B=base,current=m,
                      need=need,voltage=potential,spike=a['active'],terminal=a['terminal'],tested=len(sweep),successful=len(hits)))
                witness=hits[0]
                seed=witness['seed'];z=next(p for p in witness['response']['pulses'] if p['state']>0)
                tick,mech=z['t'],z['state'];attempt='supplement'
            assert seed!=j and tick>0 and mech in [1,2]
            rows.append(dict(scene=r['scene'],teacher=r['teacher'],target=j,group=x['group'],initial_seed=x['seed'],
                        initial_fired=x['fired'],initial_terminal=x['terminal'],source=attempt,observed_seed=seed,tick=tick,mode=mech))
    table(metrics/'F25'/'threshold.csv',detail)
    with gzip.open(metrics/'F25'/'witness.csv.gz','wt',encoding='utf-8',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    assert len(rows)==(32371 if native else 32304)
    assert sum(x['group']==2 for x in rows)==(30285 if native else 30160)
    print(native,len(rows),len(detail))

def scenes():
    out=[]
    for arm in ('F24','Own25','F25'):
        for s in S:
            for t in T:
                tag=s+'_'+t
                ids=np.asarray([x[0] for x in read(D/'pairs'/(tag+'.json')) if x[1]==2],dtype='i4')
                path=X/'predictions'/(tag+'_'+arm+'.npz')
                assert sha(path.read_bytes())==read(X/'metrics/events'/(tag+'_'+arm+'.json'))['prediction_sha']
                with np.load(path) as z:
                    seeds=z['seeds'];data=z['ids'];offsets=z['offsets']
                    touched=np.unpackbits(z['touched_bits'],axis=1)[:,ids].astype(bool)
                    fired=np.unpackbits(z['fired_bits'],axis=1)[:,ids].astype(bool)
                selected=np.array([np.isin(ids,data[a:b]) for a,b in zip(offsets,offsets[1:])])
                forced=seeds[:,None]==ids[None,:]
                assert (touched>=selected).all() and (selected>=fired).all() and (fired>=forced).all()
                out.append(dict(method=arm,scene=s,teacher=t,queries=len(seeds),n=len(ids),
                    seed_inside=int(forced.sum()),queries_touching=int((touched&~forced).any(1).sum()),
                    touches=int((touched&~forced).sum()),firings=int((fired&~forced).sum()),
                    unique_touched=int((touched&~forced).any(0).sum()),unique_fired=int((fired&~forced).any(0).sum()),
                    unique_selected=int((selected&~forced).any(0).sum())))
    combined=[]
    for arm in ('F24','Own25','F25'):
        for s in ('all',*S):
            parts=[q for q in out if q['method']==arm and (s=='all' or q['scene']==s)]
            combined.append(dict(method=arm,scene=s,teacher='all',**{k:sum(p[k] for p in parts) for k in parts[0] if type(parts[0][k]) is int}))
    table(D/'metrics/forward/observed.csv',combined+out)
if __name__=='__main__':
    evidence(False);evidence(True);scenes()
