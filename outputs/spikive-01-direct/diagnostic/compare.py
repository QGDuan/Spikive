"""Paired inference-only interventions on immutable weight packets."""
from pack import *
import sys
sys.path.insert(0,str(C/'judge'))
from analysis import grouped,subgroups,hd,kitchen,save
ARMS=['first','rho0','full']
PAIRS=[('full','first'),('rho0','first'),('full','rho0')]
METRICS=['iou','precision','recall','selected','spill','zero']
def compare():
    trace=read(J/'trial/receipt.json')
    assert trace['program']==hd(J/'project.py') and trace['views']==hd(J/'trial/views.csv')
    assert trace['count']==3*1246 and trace['camera_batches']==260
    for f,h in trace['cache'].items():assert hd(M/'trial'/f)==h
    x=pd.read_csv(J/'trial/views.csv',keep_default_na=False)
    v=pd.read_csv(C/'judge/trial/views.csv',keep_default_na=False)
    keys=['batch','scene','i','view']
    full=x[x.arm=='full'].copy()
    full['arm']='V0.1-M'
    pd.testing.assert_frame_equal(full.set_index(keys).sort_index(),v.set_index(keys).sort_index(),check_exact=True)
    assert not x.duplicated(keys+['arm']).any() and x.groupby(keys).size().eq(3).all()
    assert x.groupby(keys)[['ref','seed','used_seed','visible','source','x','y','area','width','height','ply_sha','size','name','physical']].nunique().eq(1).all().all()
    assert x.groupby(keys[:-1]+['arm'])[['member','seed','selected']].nunique().eq(1).all().all()
    assert (x.seed==x.used_seed).all()
    print('Full replay matches all 1246 rows including projected mask hashes',flush=True)
    x['spill']=x.fp/x.pred_area.clip(lower=1);x['zero']=x.tp.eq(0).astype(int)
    x['mode']=np.where(x.source,'source','cross')
    g=x.groupby(keys[:-1]+['physical','mode','arm','size','name','cluster'])
    a=g[METRICS].mean()
    a['views']=g.size()
    a=a.reset_index().rename(columns={'cluster':'panel'})
    a['part']=a['name'].map(kitchen)
    assert len(a)==465*2*3
    save(a,J,'points.csv')
    rows=[];dif=[]
    masks=pd.read_csv(C/'judge/grid.csv')
    n=a.merge(masks,on=keys[:-1],validate='many_to_one')
    assert len(n)==len(a)
    for md,p in n.groupby('mode'):
        for tag,cut in [('all',p),('large',p[p['size']=='large']),('medium',p[p['size']=='medium']),('small',p[p['size']=='small']),('cap',p[p.part=='cap']),('body',p[p.part=='body']),('original',p[p.panel=='original']),('extended',p[p.panel=='extended']),('disjoint',p[p.train_grid_seed==0])]:
            agg=cut.groupby(['arm','scene','physical'])[METRICS].mean()
            scenes=agg.loc['full']
            names=tuple(scenes.index.get_level_values('physical'))
            num=len(set(names))
            meta=dict(mode=md,subset=tag,clicks=len(cut)//3,views=int(cut.views.sum())//3,scenes=len(scenes),sources=num)
            for arm in ARMS:
                m=agg.loc[arm]
                assert m.index.equals(scenes.index)
                rows.append(dict(**meta,arm=arm,**m.mean().to_dict()))
            for hi,lo in PAIRS:
                metrics=METRICS[:3]
                d=100*(agg.loc[hi,metrics]-agg.loc[lo,metrics])
                pts=100*(cut[cut.arm==hi].set_index(keys[:-1])[metrics]-cut[cut.arm==lo].set_index(keys[:-1])[metrics])
                ci=np.percentile(grouped(names)@d.values,[2.5,97.5],axis=0) if num>1 else np.full((2,3),np.nan)
                for j,k in enumerate(metrics):
                    t=d[k];z=pts[k]
                    dif.append(dict(**meta,arm=hi,baseline=lo,metric=k,delta_pp=t.mean(),lo_pp=ci[0,j],hi_pp=ci[1,j],up=int((t>1.e-9).sum()),down=int((t< -1.e-9).sum()),ties=int((t.abs()<=1.e-9).sum()),points_up=int((z>1.e-9).sum()),points_down=int((z< -1.e-9).sum()),points_tied=int((z.abs()<=1.e-9).sum())))
    sums=pd.DataFrame(rows);delta=pd.DataFrame(dif)
    prev=pd.read_csv(C/'judge/summary.csv')
    for r in sums[(sums.arm=='full')&(sums.subset!='disjoint')].itertuples(index=False):
        q=prev[(prev['mode']==r.mode)&(prev.arm=='V0.1-M')&(prev.batch=='pooled')&(prev.subset==r.subset)]
        assert len(q)==1
        for key in METRICS:assert np.isclose(q.iloc[0][key],getattr(r,key),atol=1e-7,rtol=0)
    save(sums,J,'summary.csv');save(delta,J,'effects.csv')
    print(sums.query("mode=='cross' and subset=='all'").to_string(index=False),flush=True)
    print(delta.query("mode=='cross' and subset=='all' and metric=='iou'").to_string(index=False))
if __name__=='__main__':compare()
