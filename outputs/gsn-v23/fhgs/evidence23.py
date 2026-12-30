"""Measure marginal self/other alignment and conditional KKT residuals. Reuse stored train-only Gram matrices."""
from pathlib import Path
import io,hashlib,json
import numpy as np,pandas as pd
J=Path(__file__).resolve().parent
COMPONENTS=('low_achromatic','low_chroma','high_achromatic','high_chroma')
def rows(p):
    info=json.loads(p.read_text())
    buf=p.with_suffix('.npz').read_bytes()
    assert info['normal_sha']==hashlib.sha256(buf).hexdigest()
    with np.load(io.BytesIO(buf),allow_pickle=False)as file:
        primary=file['group']
        for arm in ('Self23','Mean23','Native23'):
            gram=file['full'if arm=='Self23'else'loo']
            fit=info['arms'][arm]['solution']
            q=fit['mix'];w=np.asarray(fit['w'])
            scaled=gram.mean(0)
            A=gram[primary].mean(0)
            B=gram[~primary].mean(0) if (~primary).any()else A
            system=q*A+(1.-q)*B
            ridge=np.diag(np.maximum(np.diag(scaled),1.e-12))/len(gram)
            g=system+ridge
            d=(g[:-1,-1]-g[:-1,:-1]@w)/np.sqrt(np.diag(g)[:-1])
            for j,label in enumerate(COMPONENTS,start=6):
                marginal=gram[:,j,10]/np.maximum(np.sqrt(gram[:,j,j]),1.e-12)
                assert np.max(np.abs(marginal))<=1.00001
                assert d[j]<1.e-8 and abs(w[j]*d[j])<1.e-8
                yield dict(mode=info['mode'],scene=info['scene'],teacher=info['teacher'],arm=arm,basis=label,
                    coefficient=w[j],exact_zero=int(w[j]==0),stationary_slack=-d[j],marginal_mean=marginal.mean(),
                    marginal_min=marginal.min(),marginal_max=marginal.max(),views=len(marginal),
                    marginal_negative=int((marginal<0).sum()),group_mix=q,
                    fraction_clipped=info['arms'][arm]['capped']/info['n_uid'])
def run():
    table=pd.DataFrame([r for p in sorted((J/'color').glob('*/*.json')) for r in rows(p)])
    print(table.groupby(['arm','basis']).agg(N=('coefficient','size'),zero=('exact_zero','sum'),
        marginal=('marginal_mean','mean'),slack=('stationary_slack','mean'),negative=('marginal_negative','sum'),views=('views','sum')).to_string())
    if len(table)==432:
        path=J/'tables/evidence.csv';path.parent.mkdir(exist_ok=True)
        table.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.13g')
if __name__=='__main__':run()

