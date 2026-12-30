"""CPU-only audit with sealed identifiers. Does not import any view, label or scoring file."""
import pandas as pd
import numpy as np
from space19 import D,N,O,SCENES,TEACHERS,obj,sha
import json,sys
def run():
    def read(k):return pd.read_csv(D/f'{k}.csv',float_precision='round_trip')
    q=read('queries');c=read('current');a=read('optics');r=read('reobserved')
    assert len(c)==len(a)==len(r)==32 and len(q)==2400
    for f in (c,a,r):
        assert set(zip(f.scene,f.teacher))=={(s,t) for s in SCENES for t in TEACHERS}
    assert c.pairs.eq(c.moved).all() and c.changed_features.sum()==c.coincident.sum()==q.partial.sum()==0
    assert q.parents_valid.gt(0).all() and q.ids.eq(q.parents+q.aliases).all()
    assert q.inverse_count_max_abs.max()<2.e-12
    assert (q.overweight-(q.n_valid/q.parents_valid-1)).abs().max()<1.e-12
    assert np.max(abs(a.a+a.b-a['sum']))<1.e-12
    assert np.max(abs(a.a+(1-a.a)*a.b-a.combined))<1.e-12
    assert np.max(abs(a.a*a.b-a.max_error))<1.e-12
    assert set(q.method)=={'U18','U19'}
    for (s,t,m),df in q.groupby(['scene','teacher','method']):
        p=obj(N/f'metrics/proof/{s}_{t}_{m}.json')
        assert [x['sha']for x in p['trace']['rec']]==df.id_sha.tolist()
        for key,col in [('N','ids'),('seed','seed'),('aliases','aliases')]:
            assert [x[key] for x in p['trace']['rec']]==df[col].tolist(),(s,t,m,key)
        info=c[(c.scene==s)&(c.teacher==t)].iloc[0]
        assert p['model']['parent']==info.parent and p['model']['ply']==info.ply and p['model']['feature']==info.raw
        before=obj(O/f'gsn-v14/ply/{s}/{t}.json')
        lift=obj(O/f'gsn-v15/metrics/{s}_{t}_lift.json')
        after=r[(r.scene==s)&(r.teacher==t)].iloc[0]
        assert lift['frozen']==after.feature and before['feature_sha']==after.original==info.raw
        assert lift['siblings']==2*after.pairs and len(lift['views'])==15
    report=dict(base=int(c.n0.sum()),points=int(c.total.sum()),families_split=int(c.pairs.sum()),
        median_of_normalized_medians=float(c.dist_normalized_median.median()),
        resample=dict(pairs=int(r.pairs.sum()),different=int(r.different_pairs.sum()),mean_changed=int(r.split_mean_changed.sum()),
            average_l2=float(r.split_l2_sum.sum()/r.pairs.sum()),valid=int(r.valid_pairs.sum()),gt5=int(r.angle_gt5.sum()),gt15=int(r.angle_gt15.sum())),
        optics=dict(valid=int(a.valid.sum()),mean_gap=float(a.sum_error.sum()/a.valid.sum()),max_gap=float(a.max_error.max())),
        pools={})
    for (m,t),y in [((m,'all'),d)for m,d in q.groupby('method')]+list(q.groupby(['method','teacher'])):
        report['pools'][m+'_'+t]=dict(n=len(y),ids=int(y.ids.sum()),parents=int(y.parents.sum()),extra=int(y.aliases.sum()),
            mean_overcount=float(y.overweight.mean()),l2_changed=int((y.l2>1e-10).sum()),
            angle_p50=float(y.angle_deg.median()),angle_p95=float(y.angle_deg.quantile(.95)),angle_max=float(y.angle_deg.max()),
            corrected_max_abs=float(y.inverse_count_max_abs.max()))
    # Constructive counterexamples: conservation before and after the threshold need different hypotheses.
    f=np.eye(2)
    assert np.allclose((f[[0,0,1]].T@[.5,.5,1])/2,f.mean(0))
    assert not np.allclose(f[[0,0,1]].mean(0),f.mean(0))
    assert 1.*.6<1<=2.*.6
    assert .6+.6>=1 and .6*.5+.6<1
    a0=.64
    assert np.isclose(1-(1-(1-np.sqrt(1-a0)))**2,a0)
    assert not np.isclose(1-(1-a0/2)**2,a0)
    out=json.dumps(report,indent=2)+'\n'
    if '--save' in sys.argv:
        with (D/'summary.json').open('x')as f:f.write(out)
    assert (D/'summary.json').read_text()==out
    print('Checked all 32 fields, 2400 complete family selections and optical identities.')
if __name__=='__main__':run()
