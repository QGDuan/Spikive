"""End-of-run invariants and diagnostics on immutable exports only."""
from analyze15 import *
import hashlib,math
def addresses(tags):
    af=cat([Z/f'address/{tag}.csv'for tag in tags])
    assert len(af)==2400 and set(af.variant)=={'F15','U15'}
    af['source']=True
    rows=[]
    for tag in tags:
        x=af[af.scene+'_'+af.teacher==tag]
        g=x[x.variant=='U15'].sort_values('q')
        f=x[x.variant=='F15'].sort_values('q')
        assert np.array_equal(g[['idx','q','seed','id_limit']],f[['idx','q','seed','id_limit']])
        nv=pd.read_csv(Z/f'history/views/{tag}_U15.csv.gz')
        static=nv[(nv['method']=='U15r')&nv.source&nv.split.eq('fresh')].sort_values('q')
        assert np.array_equal(g.id_sha,static.id_sha)
    for variant,x in af.groupby('variant'):
        assert (x.code_limit<=x.id_limit+1e-8).all() and (x.code_rank_limit<=x.code_limit+1e-8).all()
        assert (x.point_rank_limit<=x.id_limit+1e-8).all()
        for r,b in groups(x):
            rows.append(dict(r,method=variant,**{k:b[k].mean()for k in ('id_limit','code_limit','code_rank_limit','point_rank_limit',
                              'static_forced','seed_code_precision','seed_code_recall','support','seed_score')},
                       loss_compression=(b.id_limit-b.code_limit).mean(),
                       loss_ranking=(b.code_limit-b.code_rank_limit).mean()))
    save(pd.DataFrame(rows),'address')
    # Document two sense changes of one common geometry, without using this data for training.
    trouble=af[(af.scene=='scan24')&af.teacher.isin(['sam1','sam2'])&(af.x==675)&(af.y==474)]
    assert len(trouble)==4
    save(trouble,'window_address')
def validate(tags):
    checks=[]
    verify=pd.read_csv(Z/'feature/metrics/verified15.csv')
    assert len(verify)==480 and verify[['rgb','encoder','count','signal']].all().all()
    plan=json.loads((Z/'history/plan15.json').read_text())
    for key,f in [('exclude','exclude15.csv'),('fresh','fresh15_rays.csv'),('query','query15.csv')]:
        assert plan[key+'_sha']==sha((Z/f'history/{f}').read_bytes())
    inp=pd.read_csv(Z/'metrics/native_checks.csv')
    assert len(inp)==32
    manifest=pd.read_csv(Z/'ply/index.csv')
    assert len(manifest)==32 and not manifest.duplicated(A).any()
    for tag in tags:
        sc,t=tag.split('_');m=meta(Z/f'ply/{sc}/{t}.ply')
        o=meta(V/f'ply/{sc}/{t}.ply')
        assert o['ply_sha']==m['source']
        assert (manifest.ply_sha==m['ply_sha']).sum()==1
        cuts=json.loads((M/(tag+'_train.json')).read_text())
        dense=json.loads((M/(tag+'_lift.json')).read_text())
        fixed=json.loads((Z/f'archive/fixed/{tag}.json').read_text())
        sem=json.loads((Z/f'semantic/{tag}.json').read_text())
        assert sem['frozen']==m['feature_sha'] and sem['exposures']==120 and set(sem['views'])==set(cuts['teacher_views'])
        assert cuts['schedule']==[120,420,1200] and cuts['source']['ply_sha']==o['ply_sha']
        assert not(set(cuts['train'])&set(cuts['held'])) and len(cuts['teacher_views'])==15
        assert fixed['feature_sha']==o['feature_sha'] and fixed['n']==o['n']
        assert m['n']==o['n']+2*(o['n']//12)
        n=pd.read_csv(M/f'{tag}_progress.csv')
        assert n.groupby('arm').iteration.max().to_dict()==dict(X15=1200,D15=1200,both=120)
        assert n.groupby('arm').iteration.min().to_dict()==dict(X15=121,D15=121,both=1)
        for method,base,feat,geo in [('U15','pulse',dense['frozen'],m),('Xfit','refit/X',o['feature_sha'],fixed),('Ifit','refit/I',dense['old'],m)]:
            w=Z/f'{base}/models/{tag}.npz';log=json.loads(w.with_suffix('.json').read_text())
            assert log['feature']==feat and log['geometry']==geo['geometry_sha'] and log['packed']==sha(w.read_bytes())
            if method!='Xfit':assert log['xy']==dense['sha']['xy']and log['peak']==dense['sha']['peak']
            with np.load(w)as packed:
                assert sha(packed['codes'])==log['weights']['idx'] and sha(packed['gain'])==log['weights']['W']
                net=json.loads(str(packed['link']))
                assert len(net['weights'])==5 and len(net['read14'])==4 and len(packed['codes'])==geo['n']
                assert net['feature_sha']==feat and len(packed['gain'])==2048**2 and (packed['codes']<2048).all()
            checks.append(dict(scene=sc,teacher=t,method=method,n=geo['n'],model=log['packed'],geometry=geo['geometry_sha'],
                              feature=feat,adjacency=net['adj_sha'],W=log['weights']['W'],codes=log['weights']['idx'],
                              images=len(cuts['train']),held=len(cuts['held']),order=cuts['order_sha']))
    test=pd.DataFrame(checks)
    assert test.groupby('scene').order.nunique().eq(1).all()
    assert test.groupby(['method','scene']).feature.nunique().eq(4).all()
    assert test.groupby(['method','scene']).W.nunique().eq(4).all()
    assert test[test.method=='U15'].held.sum()==172
    save(test,'locks')
    print('checked',len(test),'model outputs,',len(tags),'native selections,',len(verify),'views, 43 held cameras')
def integrity():
    r=pd.read_csv(D/'refit.csv');ef=pd.read_csv(D/'effects.csv');b=pd.read_csv(D/'frontier.csv')
    for x in (r,ef,b):
        assert len(x) and not x.duplicated([*list(x.columns)[:4],('metric' if 'metric'in x else 'method')]).any()
    q=pd.read_csv(D/'causal_pairs.csv')
    assert len(q)==5304 and not q.duplicated(I).any()
    assert np.allclose(r.U15-r.U14,r.continuation_with_refit+r.densify_with_refit+r.observe_with_refit,atol=1e-8)
    assert (b.replay_max<1.e-12).all()
    assert (pd.read_csv(D/'optics.csv').l2_fit<=pd.read_csv(D/'optics.csv').l2_mass+1e-7).all()
    rgb=cat([D/'rgb'/f'{sc}.csv' for sc in SCENES])
    assert len(rgb)==96 and not rgb.duplicated(A+['stage']).any()
    assert len(pd.read_csv(D/'cpu_check.csv'))==2*len(q)
    print('closed',len(q),'projections per condition;',len(r),'refit tests;',len(ef),'path checks;',len(b),'frontier groups')
if __name__=='__main__':
    tags=[job(sc,t)for sc in SCENES for t in FIELDS]
    validate(tags);addresses(tags);integrity()
