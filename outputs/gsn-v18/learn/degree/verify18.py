"""Persistence-only audit. Reconstruction of A and full replay use inspect18.py, replay18.py."""
from pathlib import Path
import json,csv,hashlib,itertools
from collections import Counter,defaultdict
import numpy as np
D=Path(__file__).resolve().parent
V16=D.parents[2]/'gsn-v16'
V17=D.parents[2]/'gsn-v17'
def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def read(name):
    with (D/(name+'.csv')).open()as f:
        return list(csv.DictReader(f))
def group(rows,keys=('scene','teacher')):
    d=defaultdict(list)
    for r in rows:d[tuple(r[k]for k in keys)].append(r)
    return d
def score(rows,cols):
    return [sum(int(x[k])for x in rows)for k in cols.split()]
def verify():
    if not __debug__:raise RuntimeError('Assertions required')
    cases=read('cases')
    strata=read('strata')
    hist=group(read('histogram'))
    slices=group(strata)
    obs=read('events')
    trace=group(obs,('scene','teacher','tag','q'))
    assert len(cases)==32 and len(strata)==128 and len(hist)==len(slices)==32 and len(trace)==2400
    totals=Counter()
    for item in cases:
        key=(item['scene'],item['teacher'])
        tag='_'.join(key)
        m=json.loads((V17/f'bias/models/{tag}.json').read_text())
        with np.load(V16/f'compact/spread/{tag}.npz')as f:
            z=f['codes'];w=f['gain']
        with np.load(V17/f'bias/models/{tag}.npz')as f:b=f['bias17']
        with np.load(V17/f'models/{tag}.npz')as f:confirm=f['confirm']
        assert z.dtype==np.uint16 and b.dtype==np.int8 and confirm.dtype==np.int8
        assert item['sha']==m['delta']==sha(b) and sha(w)==m['source']['W'] and sha(z)==m['source']['idx']
        assert sha(confirm)==json.loads((V17/f'train/agree/{tag}.json').read_text())['confirm']
        assert not np.count_nonzero(confirm[w==0])
        assert float(item['post_zero_limit'])<0 and float(item['terminal_bound'])<0
        mass=np.bincount(z,minlength=2048);mass[0]=0
        active=mass>0
        valid=active[None,:]&active[:,None];np.fill_diagonal(valid,False)
        zero=(w==0)&valid
        assert (w==0)[~active,:].all() and (w==0)[:,~active].all()
        assert int(item['soft_pairs'])==m['entries']
        expected=dict(table=b.size,active_addresses=int(active.sum()),valid_mothers=int(mass.sum()),
            address_pairs=int(valid.sum()),positive=int((b>0).sum()),negative=int((b<0).sum()),
            W_zero=int(zero.sum()),W_zero_b=int((zero&(b!=0)).sum()),
            W_zero_bpos=int((zero&(b>0)).sum()),Wpos_no_soft=0,zero_soft_b=0,
            inactive_or_self_material=int((b[~valid]!=0).sum()),
            active_mass_pairs=mass.sum()**2-mass@mass,saturated_low=int((b==-128).sum()),saturated_high=int((b==127).sum()))
        for col,num in expected.items():assert int(item[col])==num
        assert int(item['W_zero_observed'])==m['entries']-int((valid&(w!=0)).sum())
        assert int(item['actually_clipped'])<=expected['saturated_high']+expected['saturated_low']
        h=np.bincount(b.ravel().astype('i')+128,minlength=256)
        h[128]-=b.size-m['entries']
        assert {int(r['code']):int(r['n'])for r in hist[key]}=={i-128:int(n)for i,n in enumerate(h)if n}
        s=slices[key]
        assert sorted(int(r['quartile'])for r in s)==[1,2,3,4]
        assert score(s,'count positive negative zero targets mothers')==score([item],'soft_pairs positive negative quantized_zero active_addresses valid_mothers')
        assert sum(float(x['bias_sum'])for x in s)==float(b.sum())/32
        assert sum(float(x['mother_bias_sum'])for x in s)==float(mass@(b@mass))/32
        for name in ['B17','U17']:
            proof=json.loads((V17/f'metrics/proof/{tag}_{name}.json').read_text())
            assert proof['trace']['method']==('groupspread+bias'if name=='B17'else 'groupspread+bias+confirm')
            for q,p in enumerate(proof['trace']['rec']):
                part=trace[key+(name,str(q))]
                assert score(part,'first same cross terminal hard')==[p['touched'],p['same'],p['cross'],p['terminal'],p['stop']+p['terminalStop']]
                for r in part:
                    first,same,cross,terminal,hard,last=score([r],'first same cross terminal hard spikeViaZero')
                    assert 0<=last<=same+cross<=first and same+cross+terminal<=first and same+cross+hard<=first
                    if int(r['zeroA']):assert int(r['zeroW']) and not int(r['nonzeroB']) and hard==first
                    if int(r['zeroW']):
                        assert not terminal
                        if same+cross:assert int(r['nonzeroB'])
                    if int(r['zeroPost']):assert int(r['zeroW'])
            totals[name]+=len(proof['trace']['rec'])
    assert totals=={'B17':1200,'U17':1200}
    cols='table active_addresses address_pairs active_mass_pairs soft_pairs positive negative quantized_zero W_zero W_zero_observed W_zero_b W_zero_bpos saturated_low saturated_high actually_clipped'
    print(dict(zip(cols.split(),score(cases,cols))))
    print('Exposures',min(int(r['exposed_low'])for r in cases),max(int(r['exposed_high'])for r in cases))
    for key in ['post_zero_limit','terminal_bound']:
        print(key,min(float(r[key])for r in cases),max(float(r[key])for r in cases))
    print('Quartile | targets | mothers | contacts | positive % | negative % | mean bias | mass-weighted mean bias')
    for q in range(1,5):
        s=[x for x in strata if int(x['quartile'])==q]
        count,positive,negative,pairs,target,mothers=score(s,'count positive negative pairs targets mothers')
        print(q,target,mothers,count,round(100*positive/count,4),round(100*negative/count,4),
              round(sum(float(x['bias_sum'])for x in s)/count,6),
              round(sum(float(x['mother_bias_sum'])for x in s)/pairs,6))
    print('Mode | slice | first | same | cross | terminal | initial hard | firing via zero local W')
    for name in ['B17','U17']:
        for ck in 'all','zeroW','zeroW nonzeroB','zeroA','zeroPost','zeroPost nonzeroB','zeroLocal':
            rows=[r for r in obs if r['tag']==name and (ck=='all' or all(int(r[c])for c in ck.split()))]
            print(name,ck,*score(rows,'first same cross terminal hard spikeViaZero'))
    print('Verified 32 native branches and 2400 historical V17 prediction ledgers.')
if __name__=='__main__':verify()
