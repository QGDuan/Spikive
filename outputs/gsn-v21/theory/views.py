"""Post-lock decomposition of the visible payoff of an appended pulse.
No measured result is an input to any model. No threshold is fitted.
All signs computed from integer pixel counts, even for a one-pixel change."""
from pathlib import Path
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
J=D.parent
key=['scene','teacher','idx','name','size','q']
def records(b,arm):
    pos=key+['view','source','strict','ref_sha','x','y','src','seed','ref_area']
    u=b[b.method=='U20'].set_index(pos).sort_index()
    v=b[b.method==arm].set_index(pos).sort_index()
    assert u.index.is_unique and v.index.equals(u.index)
    assert (u['union']>0).all() and (v['union']>0).all()
    delta_tp=v.intersection-u.intersection
    delta_fp=v.fp-u.fp
    assert (delta_tp>=0).all() and (delta_fp>=0).all()
    assert (v['union']==u['union']+delta_fp).all()
    u['tp_gain']=delta_tp/v['union']
    u['fp_cost']=delta_fp/v['union']*u.intersection/u['union']
    u['delta']=u.tp_gain-u.fp_cost
    assert np.allclose(v.iou-u.iou,u.delta,rtol=0,atol=2e-14)
    num=delta_tp*u['union']-u.intersection*delta_fp
    u['sign']=np.sign(num).astype(int);u['fp']=delta_fp;u['tp']=delta_tp
    return u.reset_index()
def stats(split,arm,b,strict):
    rows=[]
    for g,x in b.groupby(key):
        a=x[x.source.eq(0)]
        if strict:a=a[a.strict.eq(1)]
        if len(a)==0:continue
        src=x[x.source.eq(1)]
        assert len(src)==1 and x.ids.nunique()==1
        sign=src.sign.iloc[0]
        npos=(a.sign==1).sum();nneg=(a.sign==-1).sum()
        rows.append(dict(zip(key,g),split=split,method=arm,strict=strict,source_sign=sign,
            views=len(a),gain_views=npos,loss_views=nneg,mixed=int(npos*nneg>0),
            contradict=int(sign!=0 and (a.sign==-sign).any()),improved=int(npos>0 and nneg==0),
            declined=int(nneg>0 and npos==0),flat=int(npos+nneg==0),
            tp=a.tp.sum(),fp=a.fp.sum(),gain=a.tp_gain.mean(),cost=a.fp_cost.mean(),
            mean_delta=a.delta.mean(),spread=a.delta.max()-a.delta.min(),src_delta=src.delta.iloc[0]))
    return pd.DataFrame(rows)
def decompose():
    results=[]
    for split,path,methods in [('main',J,['U21','Visited21','NewOnly21','NoMoment21']),
                               ('confirm',J/'confirm',['U21','NoMoment21'])]:
        b=pd.read_csv(path/'eval/clicks.csv.gz',encoding='utf-8-sig')
        assert b.groupby(key+['method']).ids.nunique().eq(1).all()
        for arm in methods:
            info=records(b,arm)
            for strict in (0,1):
                results.append(stats(split,arm,info,strict))
    z=pd.concat(results,ignore_index=True);summary=[]
    for (split,method,strict),d in z.groupby(['split','method','strict']):
        for mode,y in [('all',d),*d.groupby('size'),*d.groupby('teacher')]:
            values=y.groupby(['scene','idx','teacher'])[['mean_delta','gain','cost']].mean()
            macro=values.groupby(level=[0,1]).mean().mean()
            s=y[y.views>=2]
            assert (y[['mixed','improved','declined','flat']].sum(1)==1).all()
            summary.append(dict(split=split,method=method,strict=strict,group=mode,
                   clicks=len(y),views=y.views.sum(),multi=len(s),mixed=s.mixed.sum(),
                   consistent_gain=y.improved.sum(),consistent_loss=y.declined.sum(),tie=y.flat.sum(),
                   src_nonzero=int(y.source_sign.ne(0).sum()),src_reversal=y.contradict.sum(),**macro.to_dict()))
    q=pd.DataFrame(summary)
    return z,q
if __name__=='__main__':
    z,q=decompose()
    for table,name in [(z,'view_changes'),(q,'view_signs')]:
        path=D/(name+'.csv')
        if path.exists():pd.testing.assert_frame_equal(table,pd.read_csv(path),check_dtype=False,rtol=1e-11,atol=1e-12)
        else:table.to_csv(path,index=False)
    print(q[(q.group=='all')|(q.group.eq('large')&q.method.eq('U21'))].round(5).to_string(index=False))

