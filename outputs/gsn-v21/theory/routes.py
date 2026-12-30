"""Disjoint projection strata from archived direct and reverse address support.
Diagnostics only. No training, parameter selection or segmentation calls."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib
D=Path(__file__).resolve().parent
def bits(x):return int.from_bytes(x.tobytes(),'little')
def joined(s,e):
    refs={}
    for (sc,v),a in pd.read_csv(e/'reference.csv').groupby(['scene','view']):
        with np.load(e/f'references/{sc}_{v}.npz')as f:
            for row in a.itertuples():
                data=f[f'{row.x}_{row.y}'][row.k]
                assert hashlib.sha256(data).hexdigest()==row.sha
                refs[sc,v,row.x,row.y]=bits(data)
    points=pd.read_csv(e/'clicks.csv.gz')
    out=[]
    for (scene,t),a in points.query('source==0 and method=="U21"').groupby(['scene','teacher']):
        with np.load(e/f'fields/{scene}_{t}.npz')as f:
            for r in a.itertuples():
                g=refs[scene,r.view,r.tx,r.ty]
                assert g.bit_count()==r.ref_area>0
                def read(k):return bits(f[k+f'_{r.q}_{r.view}'])
                A=bits(f[f'coverage_{r.view}'])
                V=bits(f[f'valid_{r.view}'])
                R,D0,H=map(read,['either','direct','fixed'])
                C0,C,P0,P=map(read,['contact_U20','contact_U21','U20','U21'])
                assert not (V&~A or R&~V or D0&~R or H&~D0)
                assert not(C0&~C or P0&~P or P0&~C0 or P&~C)
                assert (g&P).bit_count()==r.intersection and (g&A&~C).bit_count()==r.zero+r.weak
                masks={'no_field':~A,'no_feature':A&~V,'no_one_step':V&~R,
                       'needs_reverse':R&~D0,'weak_forward':D0&~H,'strong_forward':H}
                assert sum((g&m).bit_count()for m in masks.values())==r.ref_area
                for name,m in masks.items():
                    z=g&m
                    def avg(x):return (z&x).bit_count()/r.ref_area
                    out.append(dict(split=s,scene=scene,idx=r.idx,teacher=t,size=r.size,q=r.q,view=r.view,strict=r.strict,
                      stratum=name,share=z.bit_count()/r.ref_area,oldmiss=avg(A&~C0),newmiss=avg(A&~C),
                      newly=avg(C&~C0),newhit=avg(P&~C0),retry=avg(P&~P0&C0),reject=avg(C&~P),hit=avg(P)))
    return pd.DataFrame(out)
def compare():
    raw=pd.concat([joined(split,e)for split,e in [('main',D.parent/'eval'),('confirm',D.parent/'confirm/eval')]],ignore_index=True)
    assert len(raw)==(1164+504)*6
    vals=['share','oldmiss','newmiss','newly','newhit','retry','reject','hit']
    rows=[]
    for split,b in raw.groupby('split'):
        for region,z in [('all',b),*b.groupby('size')]:
            for t,g in [('all',z),*z.groupby('teacher')]:
                stat=g.groupby(['scene','idx','teacher','q','stratum'])[vals].mean()
                for keys in [['scene','idx','teacher','stratum'],['scene','idx','stratum'],['stratum']]:
                    stat=stat.groupby(level=keys).mean()
                total=stat.sum()
                assert np.isclose(total['oldmiss']-total['newmiss'],total['newly'])
                assert np.isclose(total['share'],1.)
                assert np.isclose(total['newmiss']+total['reject']+total['hit']+stat.loc['no_field','share'],1.)
                stat['miss_fraction']=stat.newmiss/total.newmiss
                rows.append(stat.reset_index().assign(split=split,group=region,teacher=t))
    return raw,pd.concat(rows,ignore_index=True)
if __name__=='__main__':
    a,b=compare()
    for x,f in [(a,'route_views.csv.gz'),(b,'routes.csv')]:
        p=D/f
        if p.exists():pd.testing.assert_frame_equal(x,pd.read_csv(p),check_dtype=False)
        else:x.to_csv(p,index=False)
    for keys,z in b.query("teacher=='all' and group!='small'").groupby(['split','group']):
        print(keys);print((z.set_index('stratum')[['share','oldmiss','newmiss','newly','newhit','retry','reject','miss_fraction']]*100).round(3).to_string())

