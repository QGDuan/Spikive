"""Recheck computation and publish concise three-column score tables. Read only after seal."""
from base import *
import pandas as pd,subprocess
arms=['V0.0','V0.1','V0.1-M']
j=N/'judge';dest=N/'results'
def csv(t,fn):
 p=dest/fn
 out=t.to_csv(index=False,float_format='%.9g',encoding='utf-8-sig')
 if p.exists():assert p.read_text('utf-8-sig')==out
 else:
    assert not (N/'evidence.sha256').exists()
    p.write_text(out,encoding='utf-8-sig')
def review():
 for wd,files in [(N,['qa/decoders.sha256','qa/predictions.sha256']),(N/'training',['evidence.sha256','clean.sha256','supervised.sha256']),(j,['evidence.sha256'])]:
    subprocess.run(['sha256sum','--quiet','-c',*files],cwd=wd,check=True)
 ui=read(N/'ui/preview/confirmed.json')
 assert ui['exact']['orderedIDs']==ui['exact']['membership']==87 and not ui['requestsToLegacy']
 assert ui['workerSha']==hs(S/'worker29.js')
 for port in (8793,18701):
    http=read(N/f'qa/http-{port}.json')
    assert http['manifest']==hs(S.parent/'release.json') and http['count']==1024 and http['all']
 d=pd.read_csv(j/'summary.csv')
 subset=d[(d['batch']=='pooled')&d.arm.isin(arms)]
 def table(a,rows,keys):
    cols=[]
    for k in keys:
        q=a.pivot(index=rows,columns='arm',values=k)[arms]*100
        q.columns=[k+'_pct_'+c for c in q.columns]
        cols.append(q)
    return pd.concat(cols,axis=1).reset_index()
 csv(table(subset,['mode','subset','clicks','views','scenes','sources'],['iou','precision','recall']),'scores.csv')
 a=pd.read_csv(j/'scene.csv')
 b=a[(a.batch=='pooled')&(a['mode']=='cross')&(a.subset=='all')&a.arm.isin(arms)]
 t=table(b,['scene','physical','clicks','views'],['iou','precision','recall'])
 assert len(t)==28 and t.physical.nunique()==19 and t.clicks.sum()==465 and t.views.sum()==781
 for arm in arms:
    value=t['iou_pct_'+arm].mean()/100
    assert abs(value-float(subset.query('mode=="cross" and subset=="all" and arm==@arm').iou.iloc[0]))<1e-9
 for k in arms[1:]:t['delta_pp_'+k]=t['iou_pct_'+k]-t['iou_pct_V0.0']
 csv(t,'scenes.csv')
 train=[]
 for s in scenes:
    fit={k:read(N/f'fit/{k}/{s}.json') for k in 'UMC'}
    controls=fit['C']
    assert controls['history']==fit['U']['history'] and controls['W0']==fit['U']['W0'] and controls['codes']==fit['U']['codes']
    assert controls['labels']==fit['M']['labels'] and fit['U']['labels'] is None
    assert fit['U']['codes']!=fit['M']['codes']
    for k,q in fit.items():
        d=read(raw(s)/'base.json');m=read(E/('with-mask' if k=='M'else'init')/s/'meta.json')
        assert q['ref']==d['weights'] and q['wfeature_sha']==d['f'] and q['read14']==d['read14']
        assert q['n_sources']==32 and q['W0']==m['W'] and q['codes']==m['codes']
        assert q['W']==hs(E/f'fit/{k}/{s}/W.u8') and q['W']!=q['W0']
        assert q['loss']<q['start'] and q['gradW']>0 and q['gradB']!=0 and q['gradbeta']>0
        assert q['verification']['fire']==0 and q['grad_error']<5e-5
        assert len(q['beta01'])==96
        for n,h in q['history'].items():assert hs(E/f'trace/{q["prior"]}/{s}/{n}')==h
        train.append(dict(scene=s,branch=k,**{name:q[name]for name in ('n','n_sources','n_prefix','n_events','steps','ms','MiB','grad_error','gradW','gradB','gradbeta','mean_start','mean_end','changed','start','loss')},**q['verification'],
          b_init=q['ref'][0],b=q['weights'][0],prior=q['weights'][1],cos=q['weights'][2],gain=q['weights'][3],rho=q['weights'][4],beta_norm=np.linalg.norm(q['beta01'][:32])/np.sqrt(32)))
 train=pd.DataFrame(train);csv(train,'fits.csv')
 print(train.groupby('branch').agg({'n_prefix':'sum','n_events':'sum','fire':'sum','grad_error':'max','steps':'median','ms':'median','MiB':'max','start':'mean','loss':'mean'}).to_string())
 z=pd.read_csv(dest/'speed.csv')
 assert len(z)==465*9 and not z.duplicated(['arm','batch','scene','i','round']).any()
 sums=[]
 for trial,df in [('first',z[z['round']==0]),('repeat',z[z['round']>0].groupby(['arm','batch','scene','i'],as_index=False).mean(numeric_only=True))]:
    for arm in arms:
        y=df[df.arm==arm]
        assert len(y)==465
        sums.append(dict(trial=trial,arm=arm,clicks=len(y),over100=int((y.ms>100).sum()),**{f'{k}_p{p}':np.percentile(y[k],p) for k in ('ms','propagate_ms','query_ms','cpu_ms') for p in (50,95,99)}))
 csv(pd.DataFrame(sums),'latency.csv')
 part=pd.read_csv(dest/'part.csv')
 assert len(part)==28 and len(pd.read_csv(N/'qa/part-views.csv'))==420
 for row in part[part.intervention=='joint'].itertuples():
    public='V0.1-M' if row.branch=='M' else 'V0.1'
    assert abs(subset.query('mode=="cross" and subset==@row.part and arm==@public').iou.item()-row.iou)<1e-9
 print('PASS',len(t),'reconstructions',len(train),'fits',len(z),'timed queries',ui['exact']['number'],'web replays')
if __name__=='__main__':review()
