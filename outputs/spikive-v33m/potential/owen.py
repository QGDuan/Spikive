"""Exact nested permutation attribution on the shared middle threshold.
Keep launch, local inhibition and population history separate from the scalar intercept.
"""
import math
from recompute import *
from itertools import product
def masks(n):
    return np.array([[int((k>>j)&1) for j in range(n)]for k in range(2**n)])
def inner(values,n):
    out=[]
    for j in range(n):
        i=1<<j
        out.append(sum((values[k+i]-values[k])/(n*math.comb(n-1,k.bit_count())) for k in range(2**n) if not k&i))
    return np.array(out)
def bparts(model,r,v):
    single=v['context']+v['scale']-model['pair']*r['c']
    pair=v['repeat']+v['surface']+v['neighbour']+model['pair']*r['x']
    return np.array([v['const'],single,pair,v['launch'],v['local'],v['history']])
def all_rates(matrix,y):
    pos=y.sum();neg=len(y)-pos
    return np.stack([(matrix<0)@y/pos,(matrix>=0)@(1-y)/neg,
        (np.logaddexp(0,matrix)-matrix*y).mean(1)],axis=1)
def run(s,side):
    with np.load(D/f'prefix/{s}.npz',allow_pickle=False)as z:r=dict(z)
    with np.load(D/f'labels/{s}.npz',allow_pickle=False)as z:
        den=z['den'][r['source_index'],r['idx']];ok=den>0
        y=z['yes'][r['source_index'],3,r['idx']][ok]/den[ok]
    params=read(M/f'runtime/{s}.json')['models']
    records={k:currents(params[k],r)['middle'] for k in arms}
    votes=y!=.5
    assert np.any(votes)
    factors=[1/3,1/6,1/6,1/3]
    out=[];strict=[]
    for k in arms:
        m=params[k];u=params[arms[0]]
        parts=bparts(m,r,records[k])[:,ok]
        z=records[k]['voltage'][ok];tt=records[k]['threshold'][ok]
        assert np.allclose(parts.sum(0),tt)
        source=r['source_index'][ok]
        for q in np.unique(source):
            assert np.ptp(parts[1,source==q])<1e-12
        within=tt.copy();group=parts[0]+parts[1]
        for q in np.unique(source):
            members=source==q
            within[members]-=np.mean(tt[members])
        y0=(y[votes]>.5).astype(float)
        err=rates(z[votes],y0)
        strict.append(dict(scene=s,model=k,fn=err[0],fp=err[1],bce=err[2],auc_hard=auc(y0,z[votes]),auc_prompt_offset=auc(y,group),
                          auc_no_offset=auc(y,tt-group),auc_prompt_demeaned=auc(y,within)))
        if k==arms[0]:continue
        old=bparts(u,r,records[arms[0]])[:,ok]
        # Outer factors are the effective bias, mass and G. Inner permutations cover each group's terms.
        qset=masks(len(parts))@(parts-old)+old.sum(0)
        masses=[]
        for a,release,decay in masks(3):
            mix=dict(u)
            if a:mix.update({j:m[j]for j in ('edge','crossW')})
            if release:mix['emit']=m['emit']
            if decay:mix['rho']=m['rho']
            masses.append(component(mix,r)[ok])
        masses=np.stack(masses);gain=[u['G'],m['G']]
        edges=[[a,b] for a,b in product((0,1),repeat=2)]
        groups={}
        for h,(a,b) in enumerate(edges):
            charge=gain[b]*masses[7*a]/(1+masses[7*a])
            frac=inner(all_rates(qset+charge,y),len(parts))*factors[h]
            for value,name in zip(frac,('intercept','prompt','receiver','launch','local','history')):
                groups[name]=groups.get(name,0)+value
            frac=inner(all_rates(qset[-a]+gain[b]*masses/(1+masses),y),3)*factors[h]
            for value,name in zip(frac,('direction','release','retention')):
                groups[name]=groups.get(name,0)+value
        match={r['swap']:np.array([float(r[f]) for f in ('fn','fp','bce')]) for r in side if r['scene']==s and r['model']==k and r['level']=='middle'}
        groups['gain']=match['gain']
        assert np.allclose(sum(groups.values()),match['delta'],rtol=0,atol=1e-11)
        assert np.allclose(sum(groups[r]for r in ('direction','release','retention')),match['mass'],atol=1e-11,rtol=0)
        for name,item in groups.items():out.append(dict(scene=s,model=k,term=name,fn=item[0],fp=item[1],bce=item[2]))
    return out,strict
if __name__=='__main__':
    main_rows=[];tests=[]
    with (dest/'sensitivity.csv').open()as f:reference=list(csv.DictReader(f))
    for loc in sorted((M/'runtime').glob('*.json')):
        combined,strict=run(loc.stem,reference)
        main_rows.extend(combined);tests.extend(strict)
        print(loc.stem,flush=True)
    for arr,key,cols in [(main_rows,'owen',('model','term')),(tests,'majority',('model',))]:
        save(key+'.csv',arr)
        save(key+'-macro.csv',avg(arr,cols))

