"""V0.0 optical frame and row order, identical prompts, unchanged SAM2 teacher selections."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import hashlib,sys,json,os,tempfile
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import numpy as np,pandas as pd
if not __debug__:raise RuntimeError('Run with assertions')
J=Path(__file__).resolve().parent
T=J.parents[1]/'spikive-v33'
M=Path(os.getenv('M',(_sp_data + '/spikive-01-direct/judge')))
sys.path.insert(0,str(T/'judge'))
from panel import kitchen
BATCHES={'main':(260,446),'confirm':(116,190),'clock':(89,145)}
B=T.parent/'spikive-0/judge'
R=M.parents[1]/'spikive-0/judge'
ARMS=('V0.0','V0.1','V0.0-WB','V0.1-M')
PAIRS=[(1,0),(2,0),(3,0),(3,1),(3,2),(2,1)]
RENAME={'V0.0':'V0.0','V0.1':'V0.1','V0.1-M':'V0.0-WB'}
CACHE={ARMS[0]:R/'baseline',ARMS[1]:R/'trial',ARMS[2]:R/'trial',ARMS[3]:M/'trial'}
def members(batch,scene,arms):
    x={'V0.0':np.load(B/'frozen'/batch/f'{scene}.npz')['V0.0']}
    with np.load(B.parent/'predictions'/batch/f'{scene}.npz')as z:
        for a in ('V0.1','V0.1-M'):x[RENAME[a]]=z[a]
    if len(arms)==4:
        with np.load(J.parent/'predictions'/batch/f'{scene}.npz')as z:
            assert z.files==['V0.1-M']
            x['V0.1-M']=z['V0.1-M']
    assert set(x)==set(arms)
    return x
METRICS=['iou','precision','recall','fp_ratio','fp_frame','spill','zero','overrun','selected','coverage','hit','pred_hit']
def hd(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as stream:
        for chunk in iter(lambda:stream.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
def save(df,d,f):df.to_csv(d/f,encoding='utf-8-sig',index=False,float_format='%.12g')
def verify(tag):
    if tag=='new':
        d=J/'trial';prog=J/'project.py';data=M/'trial'
    else:
        d=B/tag;prog=B/('project.py'if tag=='baseline'else'project_trial.py');data=R/tag
    rec=read(d/'receipt.json')
    assert rec['views']==hd(d/'views.csv') and rec['inputs']==hd(d/'inputs.json')
    assert rec['program']==hd(prog)
    for p,hx in read(d/'inputs.json')['inputs'].items():assert hd(p)==hx,p
    for p,hx in rec['cache'].items():assert hd(data/p)==hx,p
    df=pd.read_csv(d/'views.csv',encoding='utf-8-sig',keep_default_na=False)
    assert len(df)==rec['count']==len(rec['arms'])*1246
    assert set(rec['arms'])==set(df.arm)
    assert (df.seed==df.used_seed).all()
    return df
def collect(arms):
    old=pd.concat([verify('baseline'),verify('trial')],ignore_index=True)
    old=old[old.arm.isin(RENAME)].copy()
    old['arm']=old['arm'].map(RENAME)
    data=[old]
    if len(arms)==4:data.append(verify('new'))
    v=pd.concat(data,ignore_index=True)
    k=['batch','scene','i','view']
    assert set(v.arm)==set(arms)
    assert not v.duplicated(k+['arm']).any()
    assert v.groupby(k).size().eq(len(arms)).all()
    assert v.groupby(k)[['x','y','ref','k','src','source','size','name','hit','physical','seed','used_seed','visible','ply_sha','area','width','height']].nunique(dropna=False).eq(1).all().all()
    assert v.groupby(k[:3]+['arm'])[['member','selected','used_seed','size','name','ply_sha']].nunique(dropna=False).eq(1).all().all()
    assert np.allclose(v.iou,v.tp/(v.tp+v.fp+v.fn).clip(lower=1),rtol=0,atol=1.e-12)
    assert (v.tp+v.fn==v.area).all() and (v.tp+v.fp==v.pred_area).all()
    for (b,a),df in v.groupby(['batch','arm']):
        n,t=BATCHES[b]
        assert len(df)==n+t and df.source.sum()==n and df.scene.nunique()==28
    rays=pd.read_csv(B/'rays.csv').rename(columns={'main_seed':'new_optical_seed'})
    v=v.merge(rays,on=k+['seed','x','y','source'],how='left',validate='many_to_one')
    assert not v.matched_x.isnull().any() and not v.legacy.isnull().any()
    assert (v.loc[v.source==1,'seed']==v.loc[v.source==1,'legacy']).all()
    v=v.rename(columns={'matched_x':'ref_matched','matched_y':'same_row'})
    v['fp_ratio']=v.fp/v.area.clip(lower=1)
    v['fp_frame']=v.fp/(v.width*v.height)
    v['spill']=v.fp/v.pred_area.clip(lower=1)
    v['zero']=(v.tp==0).astype(int)
    v['overrun']=(v.fp>=v.area.clip(lower=1)).astype(int)
    v['mode']=np.where(v.source,'source','cross')
    return v
def points(v):
    keys=['batch','scene','i','arm']
    info=['physical','name','size','group','src','x','y','used_seed','member','browser','page_match','new_optical_seed']
    src=v.query("mode=='source'")[keys+info]
    assert len(src)==465*v.arm.nunique()
    g=v.groupby(keys+['mode'],sort=True)
    stats=g[METRICS].mean()
    stats['views']=g.size()
    stats['worst_iou']=g.iou.min()
    stats['strict_views']=g.strict.sum()
    stats['matched_views']=g.same_row.sum()
    p=src.merge(stats.reset_index(),on=keys,validate='one_to_many')
    p['part']=[kitchen(x)for x in p.name]
    p['panel']=np.where(p.scene.str.startswith('d_'),'extended','original')
    assert p.physical.nunique()==19 and p.scene.nunique()==28
    assert len(p)==930*v.arm.nunique()
    ref=pd.read_csv(T.parent/'spikive-v33m/judge/final/points.csv').query("arm=='W14'")
    x=p.query("batch=='main' and arm=='V0.0'").merge(ref,on=['batch','scene','i','mode'],suffixes=['','_ref'],validate='one_to_one')
    assert len(x)==520
    for col in ['member','name','size','used_seed','views','physical']:
        assert x[col].eq(x[col+'_ref']).all(),col
    for col in METRICS+['worst_iou']:assert np.allclose(x[col],x[col+'_ref'],rtol=0,atol=1.e-12),col
    return p
def subgroups(x):
    yield 'all',x
    for s,subset in x.groupby('panel'):yield s,subset
    for s,subset in x.groupby('size'):yield s,subset
    for s,subset in x.groupby('part'):
        if s:yield s,subset
    b=x[x.page_match==1]
    if len(b)>0:yield 'web_exact',b
    for s,t in [('original', 'original'),('extended','extended')]:
        for size in ('small','large'):
            y=x[(x.panel==s)&(x['size']==size)]
            if len(y)>0:yield s+'_'+size,y
@lru_cache(None)
def grouped(names):
    cols,keys=pd.factorize(np.asarray(names))
    n=len(keys)
    w=np.random.default_rng(3228).multinomial(n,np.ones(n)/n,size=10000)[:,cols].astype('f8')
    return w/w.sum(1)[:,None]
def summary(p,arms):
    stats=METRICS+['worst_iou']
    sums=[];scenes=[];diff=[]
    for b in [*BATCHES,'pooled']:
        y=p if b=='pooled' else p[p.batch==b]
        for mode,row in y.groupby('mode'):
            for tag,arr in subgroups(row):
                g=arr.groupby(['arm','scene','physical'])
                m=g[stats].mean()
                m['clicks']=g.size()
                m['views']=g.views.sum()
                m=m.reset_index()
                common=dict(batch=b,mode=mode,subset=tag)
                scenes.append(m.assign(**common))
                tables={}
                for a in arms:
                    q=m[m.arm==a].set_index('scene').sort_index()
                    tables[a]=q
                    meta=dict(**common,arm=a,clicks=int(q.clicks.sum()),views=int(q.views.sum()),scenes=len(q),sources=q.physical.nunique())
                    sums.append(dict(**meta,**q[stats].mean().to_dict()))
                if len(arms)<4:continue
                for ja,jh in PAIRS:
                    a,h=arms[ja],arms[jh]
                    q=tables[a];f=tables[h]
                    assert q.index.equals(f.index) and q[['physical','views','clicks']].equals(f[['physical','views','clicks']])
                    names=tuple(q.physical);nn=len(set(names))
                    fields=['iou','precision','recall','spill','zero','overrun']
                    delta=(q[fields]-f[fields])*100
                    if nn>1:ci=np.percentile(grouped(names)@delta.values,[2.5,97.5],axis=0)
                    else:ci=np.full((2,len(fields)),np.nan)
                    for i,metric in enumerate(fields):
                        val=delta[metric]
                        diff.append(dict(**common,arm=a,baseline=h,metric=metric,delta_pp=val.mean(),lo_pp=ci[0,i],hi_pp=ci[1,i],up=int((val>1.e-9).sum()),down=int((val< -1.e-9).sum()),ties=int((np.abs(val)<=1.e-9).sum()),scenes=len(q),sources=nn))
    return pd.DataFrame(sums),pd.concat(scenes,ignore_index=True),pd.DataFrame(diff)
def compare_old(dest):
    for name,keys in [('views',['batch','scene','i','arm','view']),('points',['batch','scene','i','arm','mode']),('summary',['batch','mode','arm','subset']),('scene',['batch','mode','arm','subset','scene'])]:
        u=pd.read_csv(B/f'{name}.csv',keep_default_na=False)
        u=u[u.arm.isin(RENAME)].copy()
        u['arm']=u.arm.map(RENAME)
        v=pd.read_csv(dest/f'{name}.csv',keep_default_na=False)
        v=v[v.arm.isin(RENAME.values())]
        pd.testing.assert_frame_equal(u.set_index(keys).sort_index(),v.set_index(keys).sort_index(),check_exact=True,check_dtype=False)
        print('Exact old table',name,len(u),flush=True)
def main():
    partial='--baseline' in sys.argv
    dest=J/'baseline'if partial else J
    if '--out'in sys.argv:dest=Path(sys.argv[sys.argv.index('--out')+1])
    dest.mkdir(exist_ok=True)
    arms=ARMS[:3]if partial else ARMS
    views=collect(arms);pts=points(views)
    sums,scene,delta=summary(pts,arms)
    for df,name in [(pts,'points.csv'),(sums,'summary.csv'),(scene,'scene.csv')]:
        save(df,dest,name)
    save(views,dest,'views.csv')
    compare_old(dest)
    if not partial:
        save(delta,dest,'effects.csv')
    print(sums.query("mode=='cross' and subset=='all'")[['batch','arm','scenes','sources','clicks','views','iou','precision','recall']].to_string(index=False))
    print(sums.query("batch=='pooled' and mode=='cross' and subset in ('original','extended','small','large','cap','body','web_exact')")[['subset','arm','scenes','sources','clicks','iou','precision','recall']].to_string(index=False))
if __name__=='__main__':main()
