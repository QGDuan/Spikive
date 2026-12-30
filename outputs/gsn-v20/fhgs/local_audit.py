"""Post-fit decomposition on the same 32 physical fields."""
from native_audit import exact
from audit20 import D,read,js,digest,write,JOBS,METRICS
import numpy as np
import pandas as pd
import sys

def main(save):
    d=D/'local'
    exact(d)
    plan=js(d/'plan.json')
    for p,h in plan['hashes'].items():assert digest(D/p)==h
    g=read(d/'fields.csv')
    f=read(d/'frames.csv')
    assert len(f)==2144 and len(g)==256
    assert set(g.scene+'_'+g.teacher)==JOBS
    assert set(g.kept)==set(plan['retained']) and set(g.stage)==set(plan['branch'])
    for keys,c in g.groupby(['scene','teacher','stage']):
        assert len(c)==4 and c.family.nunique()==c.other.nunique()==c.feature.nunique()==1
        x=c.set_index('kept')
        for p in ('dc','opacity'):
            has='Color'if p=='dc'else'Opacity'
            off='Opacity'if p=='dc'else'Color'
            assert x.at['Both',p]==x.at[has,p]!=x.at[off,p]==x.at['Neither',p]
    metrics=[p for p in METRICS if p!='cosine']
    assert np.isfinite(f[metrics]).all().all()
    ix=['scene','teacher','view','stage','split']
    assert not f.duplicated(ix+['kept']).any()
    known=read(D/'geo_frames.csv')
    known=known[known.stage.isin(plan['branch'])]
    both=known.merge(f[f.kept=='Both'],on=ix)
    assert len(both)==536
    assert np.array_equal(both.rgb8_x,both.rgb8_y)
    for k in metrics:
        assert np.allclose(both[k+'_x'],both[k+'_y'],atol=2.e-7)
    for k in ('alpha','coverage','zero'):
        h=f.pivot(index=ix,columns='kept',values=k)
        assert np.array_equal(h.Color,h.Neither) and np.array_equal(h.Both,h.Opacity)
    local=f.groupby(['scene','teacher','stage','split','kept'])[metrics].mean().reset_index()
    scene=local.groupby(['scene','stage','split','kept'])[metrics].mean().reset_index()
    summary=scene.groupby(['split','stage','kept'])[metrics].mean().reset_index()
    write('local/by_scene.csv',scene,save)
    write('local/summary.csv',summary,save)
    old=read(D/'by_scene.csv')
    rows=[]
    for (split,stage),a in scene.groupby(['split','stage']):
        for key in ('psnr','ssim','edge_f1','coverage'):
            m=a.pivot(index='scene',columns='kept',values=key)
            d19=old[(old.stage=='D19')&(old.split==split)].set_index('scene')[key]
            cx=m.Color-m.Neither
            op=m.Opacity-m.Neither
            interaction=m.Both-m.Color-m.Opacity+m.Neither
            delta=m.Both-m.Neither
            effects={'families_only':m.Neither-d19,'color_alone':cx,'opacity_alone':op,'interaction':interaction,
                   'external_total':delta,'color_order_average':cx+.5*interaction,'opacity_order_average':op+.5*interaction}
            assert np.allclose(cx+op+interaction,delta)
            for term,arr in effects.items():
                assert len(arr)==8 and np.isfinite(arr).all()
                rng=np.random.default_rng(2640)
                lo,hi=np.quantile(rng.choice(arr.to_numpy(),(20000,8)).mean(1),[.025,.975])
                rows.append(dict(split=split,stage=stage,metric=key,term=term,mean=arr.mean(),lo=lo,hi=hi,
                           positive=int((arr>0).sum()),min=arr.min(),max=arr.max()))
    terms=pd.DataFrame(rows)
    write('local/effects.csv',terms,save)
    print('Both',len(both),'RGB8 frame hashes identical')
    print(summary[summary.split=='held'][['stage','kept','psnr','ssim','edge_f1','coverage']].to_string(index=False))
    print(terms[(terms.split=='held')&(terms.metric=='psnr')].to_string(index=False))
if __name__=='__main__':main('--save'in sys.argv)

