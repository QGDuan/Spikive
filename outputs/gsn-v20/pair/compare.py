"""Offline, paired macro comparison. Verify the counting path against every U20 score."""
from pathlib import Path
import numpy as np, pandas as pd, json, hashlib
P=Path(__file__).resolve().parent
sha=lambda x:hashlib.sha256(x).hexdigest()
def load(which,S):
    E=S/'eval'
    raw=pd.read_csv(E/'clicks.csv.gz').query("inside==1 and method in ['U19','U20']")
    fields=['scene','teacher','method','idx','name','size','q','source','view','strict','iou','precision','recall']
    rows=[]
    for (s,t),f in raw[raw.method=='U20'].groupby(['scene','teacher']):
        ref=pd.read_csv(E/'reference.csv')
        with np.load(P/f'proof/{s}_{t}.npz')as z:
            meta=json.loads((P/f'proof/{s}_{t}.json').read_bytes())
            assert all(sha(z[k])==v for k,v in meta['sha'].items())
            shift=0 if which=='main'else meta['split']['main']
            seeds=z['seeds'][shift:shift+meta['split'][which]]
        with np.load(E/f'fields/{s}_{t}.npz')as base,np.load(P/f'views/{which}_{s}_{t}.npz')as new:
            for v,g in f.groupby('view'):
                with np.load(E/f'references/{s}_{v}.npz')as u:
                    for r in g.itertuples():
                        a=ref[(ref.scene==s)&(ref.view==v)&(ref.x==r.tx)&(ref.y==r.ty)].iloc[0]
                        assert seeds[r.q]==r.seed
                        assert a.k==np.argmax([a.quality_0,a.quality_1,a.quality_2])
                        y=u[f'{int(r.tx)}_{int(r.ty)}'][a.k]
                        assert sha(y)==r.ref_sha
                        for model,binary in [('U20',base[f'U20_{r.q}_{v}']),('Pair20',new[f'{r.q}_{v}'])]:
                            tp=int(np.unpackbits(y&binary).sum())
                            n=int(np.unpackbits(binary).sum()); union=int(a.area)+n-tp
                            if model=='U20':
                                assert (tp,n,union)==(int(r.intersection),int(r.px),int(r.union))
                            else:
                                row={k:getattr(r,k)for k in fields}
                                row.update(method=model,iou=tp/max(1,union),precision=tp/max(1,n),recall=tp/max(1,a.area))
                                rows.append(row)
    tab=pd.concat([raw[fields],pd.DataFrame(rows)],ignore_index=True)
    assert len(rows)*3==len(tab)
    key=['scene','idx','name','size','teacher','method','q']
    src=tab[tab.source==1][key+['iou']].rename(columns={'iou':'first'})
    rest=tab[tab.source==0].merge(src,on=key,validate='many_to_one')
    rest['gap']=(rest.iou-rest['first']).abs()
    rest['minimum']=np.minimum(rest.iou,rest['first'])
    cols=['iou','recall','precision','gap','minimum']
    ans=[]
    for cut in ['all','large','small','strict']:
        g=rest if cut=='all'else rest[rest.strict==1]if cut=='strict'else rest[rest['size']==cut]
        if g.empty:continue
        m=g.groupby(key).agg({c:('min' if c=='minimum'else'mean')for c in cols})
        ob=m.groupby(level=key[:-1]).mean().groupby(level=key[:4]+['method']).mean()
        for method in ['U19','U20','Pair20']:
            tmp=ob.xs(method,level='method')
            r=dict(set=which,cut=cut,method=method,objects=len(tmp),**tmp.mean().to_dict())
            for old in ['U19','U20']:
                d=tmp-ob.xs(old,level='method')
                boot=np.random.default_rng(2020).integers(len(tmp),size=(10000,len(tmp)))
                r[old+'_win']=int((d.iou>0).sum())
                for col in cols:
                    lo,hi=np.quantile(d[col].to_numpy()[boot].mean(1),[.025,.975])
                    r[f'{old}_{col}_lo']=lo;r[f'{old}_{col}_hi']=hi
            ans.append(r)
    return ans,tab
if __name__=='__main__':
    rows=[]
    for which,S in [('main',P.parent),('extra',P.parent/'large')]:
        result,table=load(which,S)
        rows.extend(result)
        table.to_csv(P/f'{which}.csv',index=False,float_format='%.12g')
    out=pd.DataFrame(rows)
    print(out.iloc[:,:9].round(6).to_string(index=False))
    out.to_csv(P/'results.csv',index=False)

