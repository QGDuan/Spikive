"""Closed, matched comparisons of the re-densification experiment.
All means are over fixed prompts unless explicitly named pixel-weighted. Values on disk use [0,1].
"""
from data15 import *
import pandas as pd,gzip,statistics as st
M=Z/'metrics';D=Z/'results';D.mkdir(exist_ok=True)
I=['scene','teacher','q','view'];A=['scene','teacher'];K=['iou','biou','f2','precision','recall']
FRESH='fresh'
def save(df,name):
    path=D/(name+'.csv');temp=path.with_suffix('.tmp')
    df.to_csv(temp,index=False,encoding='utf-8-sig',float_format='%.10g');temp.replace(path)
def cat(paths):
    return pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
def groups(x):
    for split in ('fresh','historical'):
        b=x[(x.split==split)&(x.direction=='A')]
        for src in (True,False):
            a=b[b.source==src]
            for name,mask in [('all60',a['size'].notna()),('main43',a['size']!='dtu'),('large17',a['size']=='large'),('small26',a['size']=='small'),
                    ('dtu',a['size']=='dtu')]+[(sc,a.scene==sc)for sc in SCENES]:
                j=a[mask]
                if len(j)==0:continue
                for t,part in [('all',j),*j.groupby('teacher')]:
                    yield dict(split=split,camera='source'if src else 'other',group=name,teacher=t,n=len(part)),part
def render_stats(tags):
    # Equal scene/teacher weight irrespective of how many views were held out.
    frames=cat([M/(tag+'_rgb.csv')for tag in tags])
    assert not frames.duplicated(A+['view','stage']).any()
    assert frames.groupby(A+['view']).stage.nunique().eq(3).all()
    packed=[]
    for tag in tags:
        train=json.loads((M/(tag+'_train.json')).read_text());lift=json.loads((M/(tag+'_lift.json')).read_text())
        assert train['steps']==1200 and len(train['splits'])==2
        assert len(set(train['train'])&set(train['held']))==0
        assert lift['n']-lift['n0']==sum(x['splits']for x in train['splits'])
        assert set(lift['views'])<=set(train['train'])
        assert lift['siblings']==2*(lift['n']-lift['n0']) and lift['siblings']==lift['observed']+lift['inherited']
        assert lift['frozen']==meta(Z/'ply'/lift['scene']/(lift['teacher']+'.ply'))['feature_sha']
        packed.append(dict(**{key:lift[key]for key in ('scene','teacher','n0','n','siblings','observed','inherited','matched','mean_cos','median_cos')},
                           split1=train['splits'][0]['splits'],split2=train['splits'][1]['splits'],elapsed=train['seconds'],steps=train['steps'],peak_reserved_mib=train['peak_reserved_mib']))
    save(pd.DataFrame(packed),'training')
    keys=['psnr','ssim','mae','edge_mae','alpha','coverage']
    scen=frames.groupby(A+['stage','split'])[keys].mean().reset_index()
    save(scen,'render_pairs')
    save(scen.groupby(['stage','split'])[keys].mean().reset_index(),'render')
    holo=scen[scen.split=='hold'].pivot(index=A,columns='stage',values='psnr')
    opt=cat([Z/f'impulse/{tag}_optical.csv' for tag in tags])
    imp=cat([Z/f'impulse/{tag}.csv' for tag in tags])
    merge=imp.merge(frames[(frames.stage=='X15')&(frames.split=='hold')][A+['view','psnr']],on=A+['view'],validate='one_to_one')
    assert len(merge)==len(imp) and np.max(np.abs(merge.before-merge.psnr))<1e-4
    assert np.max(np.abs(10**(-imp.after/10)-10**(-imp.before/10)-(imp.energy+imp.alignment)))<1e-7
    iso=imp.groupby(A).mean(numeric_only=True).drop(columns=['view']).join(opt.set_index(A)).join(holo)
    assert len(iso)==len(tags)
    fit=cat([Z/f'optical_fit/{tag}.csv' for tag in tags])
    chk=cat([Z/f'optical_fit/{tag}_optical.csv' for tag in tags]).set_index(A)
    assert np.array_equal(chk.axis0.reindex(iso.index),iso.axis0)
    r=fit.groupby(A).mean(numeric_only=True)
    assert np.max(np.abs(r.before-iso.before))<1e-4
    iso=iso.join(r[['diff','after','flip','alpha_l1','energy','alignment']].add_suffix('_fit')).join(chk[['l2_mass','l2_fit','center','cross_alpha_half']].rename(columns={'center':'center_fit','cross_alpha_half':'cross_alpha_half_fit'}))
    save(iso.reset_index(),'optics')
    print('hold',holo.mean().round(5).to_dict(),'paired D-X',round((holo.D15-holo.X15).mean(),4),sum(holo.D15>holo.X15))
def analyze(tags):
    main=cat([Z/'history/views'/f'{tag}_{ver}.csv.gz' for tag in tags for ver in ('U14','X15','U15','U15gt','U14pn','U15pn')])
    assert not main.duplicated(I+['method']).any()
    for _,g in main.groupby('method'):
        assert len(g)==len(main[main.method=='U14'])
    inherited=cat([Z/'carry'/f'{tag}_{ver}.csv.gz'for tag in tags for ver in ['X15','U15']])
    inherited['method']=inherited.geometry.map({'X15':'Xcarry','U15':'Dcarry'})
    assert not inherited.duplicated(I+['method']).any()
    unique=main[main.method=='U14'].copy().set_index(I)
    for _,g in inherited.groupby('method'):
        ids=g.set_index(I).parent_selection.reindex(unique.index)
        assert (ids==unique.id_sha).all()
    seed=cat([Z/'carry'/f'{tag}_ancestor.csv.gz' for tag in tags])
    seed['method']='Scarry'
    assert len(seed)==len(unique)
    old=inherited[inherited.method=='Dcarry'].set_index(I)
    sn=seed.set_index(I).reindex(old.index)
    assert np.array_equal(sn.ancestor,old.ancestor)
    eq=sn.same_seed==1
    assert (sn.parent_selection[eq]==old.parent_selection[eq]).all()
    assert np.allclose(sn.iou[eq],old.iou[eq],atol=1e-7)
    alt=[]
    for arm,ver in [('X','X15'),('I','U15')]:
        folder=Z/f'refit/{arm}'
        scores=cat([folder/f'scored/{tag}_{ver}.csv.gz' for tag in tags])
        ledger=['scene','teacher','geometry','N','view','alpha_sha','w','h']
        proj=cat([folder/f'proof/{tag}_{ver}_alpha.csv' for tag in tags])[ledger]
        orig=cat([Z/f'history/proof/{tag}_{ver}_alpha.csv' for tag in tags])[ledger]
        assert proj.equals(orig)
        assert scores.method.eq(arm+'fit').all()
        x=main[main.method==ver].set_index(I)
        assert (scores.set_index(I).seed.reindex(x.index)==x.seed).all()
        alt.append(scores)
    both=pd.concat([main,inherited,seed,*alt],ignore_index=True)
    panel=unique.reset_index()[I+['split','source','direction','click','idx','size','name','src','x','y']].set_index(I)
    for k in K:
        z=both.pivot(index=I,columns='method',values=k).reindex(panel.index)
        assert not z.isna().any().any()
        z.columns=[k+'_'+v for v in z.columns]
        panel=panel.join(z)
    for v in ['Xcarry','Dcarry']:
        a=inherited[inherited.method==v].set_index(I)
        for k in ['same_seed','ancestor_selected']:panel[v+'_'+k]=a[k]
    panel=panel.reset_index()
    save(panel[['scene','teacher','idx','name','q','view','split','source','src','x','y','size','direction']+['iou_'+k for k in ['W14','U14','Xcarry','Dcarry','Scarry','X15','Xfit','I15','Ifit','F15','U15g','U15t','U15']]+['Dcarry_same_seed','Dcarry_ancestor_selected']],'causal_pairs')
    direct=[];effects=[];repeats=[];tests=[];refit=[]
    for row,g in groups(panel):
        direct.append(dict(row,**{k:g[k].mean()for k in g if k.startswith(('iou_','biou_','f2_','recall_','precision_','Xcarry_','Dcarry_'))}))
        for metric in K:
            def a(k):return g[metric+'_'+k]
            # Exact within-query decomposition along a declared, order-dependent path.
            gain=a('U15')-a('U14')
            full={'continuation_with_refit':a('Xfit')-a('U14'),'densify_with_refit':a('Ifit')-a('Xfit'),'observe_with_refit':a('U15')-a('Ifit')}
            assert np.max(np.abs(sum(full.values())-gain))<1e-8
            refit.append(dict(row,metric=metric,**{v:a(v).mean() for v in ['U14','X15','Xfit','I15','Ifit','F15','U15']},
                **{k:v.mean()for k,v in full.items()},**{'abs_'+k:v.abs().mean()for k,v in full.items()},
                observation_X_address=((a('U15')-a('Ifit'))-(a('F15')-a('I15'))).mean()))
            diff=dict(continue_same_ids=a('Xcarry')-a('U14'),split_same_ids=a('Dcarry')-a('Xcarry'),
                seed_parent=a('Scarry')-a('Dcarry'),new_graph=a('I15')-a('Scarry'),newborn_observation=a('F15')-a('I15'),
                address_and_synapse=.5*(a('U15g')-a('F15')+a('U15')-a('U15t')),
                gate_and_readout=.5*(a('U15t')-a('F15')+a('U15')-a('U15g')))
            assert np.max(np.abs(sum(diff.values())-gain))<1e-8
            effects.append(dict(row,metric=metric,start=a('U14').mean(),end=a('U15').mean(),net=gain.mean(),**{k:v.mean()for k,v in diff.items()},
                 **{'abs_'+k:v.abs().mean() for k,v in diff.items()},
                 **{'large_'+k:(v.abs()>.05).mean() for k,v in diff.items()},
                 gate_W_interaction=(a('U15')-a('U15t')-a('U15g')+a('F15')).mean(),
                 fixed_reclick=(a('X15')-a('Xcarry')).mean(),change_geometric=(a('Dcarry')-a('U14')).mean(),
                 gains_gt_5pp=(gain>.05).mean(),losses_gt_5pp=(gain<-.05).mean(),mae=gain.abs().mean()))
            if metric=='iou'and row['teacher']=='all'and row['camera']=='source'and row['split']=='fresh'and row['group']in('main43','large17','small26','all60'):
                env=g.scene.replace({'lounge':'room'});stats=gain.groupby(env).agg(['sum','count'])
                w=np.random.default_rng(15).multinomial(len(stats),[1/len(stats)]*len(stats),size=25000)
                boot=(w@stats['sum'].to_numpy())/(w@stats['count'].to_numpy())
                tests.append(dict(row,environments=len(stats),paired=gain.mean(),median=gain.median(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),
                          nbetter=(gain>1e-9).sum(),ntie=(gain.abs()<=1e-9).sum(),nworse=(gain< -1e-9).sum()))
        for same,j in g.groupby('Dcarry_same_seed'):
            repeats.append(dict(row,repick='same_parent'if same else'different_parent',count=len(j),
                   **{k:j['iou_'+k].mean()for k in ('U14','Dcarry','Scarry','I15','F15','U15')}))
    save(pd.DataFrame(refit),'refit');save(pd.DataFrame(direct),'means');save(pd.DataFrame(effects),'effects');save(pd.DataFrame(tests),'robustness');save(pd.DataFrame(repeats),'repick')
    f=panel[panel.split.eq('fresh')&panel.source]
    if len(tags)==32:assert len(f)==1200 and len(panel)==5304 and len(f[f['size']=='large'])==340
    print('fresh',len(f),'baseline/full',f[['iou_U14','iou_U15']].mean().round(4).to_dict())
    return main
def frontier(tags,main):
    data=cat([Z/'frontier_cuda'/f'{tag}_{v}.csv.gz' for tag in tags for v in ['U14','U15']])
    old=cat([Z/'frontier'/f'{tag}_{v}.csv.gz' for tag in tags for v in ['U14','U15']])
    # The original CPU visibility approximation is audited separately. All headline
    # metrics, including per-step statistics, use the same CUDA composition path.
    check=data.merge(old,on=I+['method'],validate='one_to_one',suffixes=('','_cpu'))
    assert len(check)==len(data)==len(old)
    assert np.array_equal(check[['selected','seed','veto','waiting','layers']].to_numpy(),check[['selected_cpu','seed_cpu','veto_cpu','waiting_cpu','layers_cpu']].to_numpy())
    check['abs_error']=(check.iou_cpu-check.iou).abs()
    check['abs_best']=(check.best_iou_cpu-check.best_iou).abs()
    cols=I+['method','name','split','source','direction','iou','iou_cpu','abs_error','best_iou','best_iou_cpu','abs_best','fp','fp_cpu','fn','fn_cpu']
    save(check[cols].sort_values('abs_error',ascending=False),'cpu_check')
    ref=main[main.method.isin(('U14','U15'))]
    data=data.merge(ref[I+['method','iou','seed','n']],how='inner',on=I+['method'],suffixes=('','_native'),validate='one_to_one')
    assert len(ref)==len(data)and (data.seed==data.seed_native).all()and (data.selected==data.n).all()
    tests=[]
    # Transfer the source-image prefix selected with GT to other views, to separate view fit from temporal variation.
    transfer=[]
    for tag in tags:
        for v in ['U14','U15']:
            tr=json.loads(gzip.decompress((Z/f'frontier_cuda/{tag}_{v}_trace.json.gz').read_bytes()))
            key=tag.split('_')
            batch=data[(data.scene==key[0])&(data.teacher==key[1])&(data.method==v)]
            byrow={(r['q'],r['view']):r for r in tr}
            for q in batch.itertuples():
                b=byrow[q.q,q.src];r=byrow[q.q,q.view]
                best=np.argmax(np.array(b['tp'])/(b['area']+np.array(b['fp'])))
                assert r['selected']==b['selected']
                transfer.append((q.Index,r['tp'][best]/(r['area']+r['fp'][best])))
    data['source_best_iou']=pd.Series(dict(transfer))
    assert np.isfinite(data.source_best_iou).all()
    assert (data.best_iou>=data.iou-1e-9).all()
    cols=['low_alpha','unreachable','veto_only','wait_only','either','joint_only']
    for name,d in data.groupby('method'):
        err=(d.iou-d.iou_native).abs()
        print('CUDA trace vs native',name,len(d),err.mean(),err.max())
        assert (err<1e-12).all()
        for row,g in groups(d):
            fn=g.fn.sum()
            part=dict(row,method=name,fn=int(fn),**{c:g[c].sum()/fn if fn else np.nan for c in cols},
                **{s:g[s].mean()for s in ['iou_native','iou','best_iou','source_best_iou','stop_iou','wait_iou','all_iou','layers']},
                prefix_headroom=(g.best_iou-g.iou).mean(),gain_over_5=((g.best_iou-g.iou)>.05).mean(),touched_gain=(g.all_more_tp/g.area).mean(),
                fn_no_single_step=(g.unreachable.sum()+g.low_alpha.sum())/fn if fn else np.nan,
                replay_mae=(g.iou-g.iou_native).abs().mean(),replay_max=(g.iou-g.iou_native).abs().max())
            if fn:assert abs(sum(part[c]for c in cols)-1)<1e-8
            tests.append(part)
    save(pd.DataFrame(tests),'frontier')
def semantic(tags,main):
    keys=['psnr','ssim','mae','edge_mae','alpha','coverage','Lgt','Lcf']
    x=cat([Z/f'semantic/{tag}_paired.csv' for tag in tags])
    means=x.groupby(A+['stage','split'])[keys].mean().reset_index()
    save(means,'fhgs_pairs')
    save(means.groupby(['stage','split'])[keys].mean().reset_index(),'fhgs')
    ctrl=x[(x.stage=='start')&(x.split=='held')].set_index(A+['view'])
    source=cat([M/f'{tag}_rgb.csv' for tag in tags]);source=source[(source.stage=='D15')&(source.split=='hold')].set_index(A+['view'])
    assert np.max(np.abs(ctrl.psnr-source.psnr))<1e-4
    g=cat([Z/f'semantic/{tag}_grads.csv'for tag in tags])
    v=[]
    for t,subset in [('all',g),*g.groupby('teacher')]:
        for k,q in subset.groupby('parameter'):
            s=q.sum(numeric_only=True)
            v.append(dict(teacher=t,parameter=k,n=len(q),opposing=s.opposing/s.active,gradient_cos=s['dot']/np.sqrt(s.rgb2*s.sem2),
                          norm_ratio=np.sqrt(s.sem2/s.rgb2),opposing_energy=s.opposing_sem2/s.sem2,positive=s.positive/(s.positive+s.negative)))
    save(pd.DataFrame(v),'fhgs_gradients')
    a=cat([Z/f'semantic/{tag}_projection.csv.gz'for tag in tags])
    ref=main[main.method=='U15'].set_index(I)
    tests=[]
    for method,b in a.groupby('treatment'):
        assert (b.set_index(I).id_sha.reindex(ref.index)==ref.id_sha).all()
        for row,k in groups(b):
            tests.append(dict(row,method=method,**{v:k[v].mean()for v in K}))
    save(pd.DataFrame(tests),'fhgs_masks')
if __name__=='__main__':
    tags=[job(sc,t)for sc in SCENES for t in FIELDS]
    if '--partial'in sys.argv:
        tags=[x for x in tags if all((Z/p).exists()for p in [f'history/views/{x}_U15gt.csv.gz',f'history/views/{x}_U15pn.csv.gz',f'history/views/{x}_U14pn.csv.gz',
           f'history/views/{x}_U15.csv.gz',f'frontier_cuda/{x}_U15.csv.gz',f'frontier_cuda/{x}_U14.csv.gz',f'carry/{x}_U15.csv.gz',f'carry/{x}_ancestor.csv.gz',f'impulse/{x}_optical.csv',f'optical_fit/{x}_optical.csv',f'refit/X/scored/{x}_X15.csv.gz',f'refit/I/scored/{x}_U15.csv.gz',f'semantic/{x}_projection.csv.gz',f'metrics/{x}_train.json'])]
        print('development only',tags);D=R/'partial';D.mkdir(exist_ok=True)
    assert tags
    render_stats(tags);a=analyze(tags);frontier(tags,a);semantic(tags,a)
