"""Independently recompute primal and dual residuals, including the inequality faces."""
from pathlib import Path
import json,io,argparse,csv
import numpy as np
import hashlib
J=Path(__file__).resolve().parent
def check(p):
    i=json.loads(p.read_text())
    packed=p.with_suffix('.npz').read_bytes()
    assert hashlib.sha256(packed).hexdigest()==i['normal_sha']
    with np.load(io.BytesIO(packed),allow_pickle=False)as m:
        g=m['group'];n=len(g)
        assert g.sum()==15
        for arm,b in i['arms'].items():
            mtx=m['full' if arm=='Self23'else 'loo']
            assert mtx.dtype==np.float64 and np.max(np.abs(mtx-mtx.transpose(0,2,1)))<1.e-6
            v=b['solution'];q=v['mix']
            weights=np.array(v['w'])
            assert 0<=q<=1 and np.min(weights[6:])>=0
            ref=np.r_[weights,-1.]
            raw=mtx.mean(0)
            diag=np.diag(np.maximum(np.diag(raw),1.e-12))/n
            data=[mtx[g].mean(0),mtx[~g].mean(0)]if (~g).any()and arm!='Mean23'else [raw,raw]
            costs=[float(ref@z@ref-1.)for z in data]
            form=q*data[0]+(1.-q)*data[1]+diag
            eig=np.linalg.eigvalsh(form[:-1,:-1])
            grad=((form@ref)[:-1])/np.sqrt(np.diag(form)[:-1])
            residual=weights*grad
            error=max(float(np.max(np.abs(grad[:6]))),float(-np.min(grad[6:])),float(np.max(np.abs(residual[6:]))))
            gap=max(costs)-q*costs[0]-(1.-q)*costs[1]
            assert eig[0]>0 and abs(gap)<1.e-8 and max(costs)<1.e-8 and error<1.e-7
            assert abs(max(costs)-v['dual'])<1.e-8
            base=np.array(i['base'])
            rel=np.array(b['training'])/base-1
            worst=max([rel[f].mean()for f in(g,~g)if f.any()])
            assert worst<=0 and i['checks'][0]<2.e-5 and i['checks'][1]<1.e-4 and i['checks'][2]<1.e-4 and i['checks'][3]<2.e-5
            yield dict(scene=i['scene'],teacher=i['teacher'],mode=i['mode'],arm=arm,
               views=n,opt=int(g.sum()),mix=q,worst_pred=max(costs),worst_train=worst,
               gap=gap,kkt_residual=error,min_eigenvalue=eig[0],condition=eig[-1]/eig[0],
               raster_error=max(i['checks'][0],i['checks'][3]),forward_relative=i['checks'][1],adjoint_relative=i['checks'][2],
               step=b['guard'][-1]['step'],rms_rgb=b['rms_rgb'],fraction_clipped=b['capped']/i['n_uid'],
               **dict(zip('local_dc local_chroma smooth_dc smooth_chroma ray_dc ray_chroma residual_low_dc residual_low_chroma residual_high_dc residual_high_chroma'.split(),weights)))
if __name__=='__main__':
    rows=[r for p in sorted((J/'color').glob('*/*.json'))for r in check(p)]
    print('certified',len(rows),flush=True)
    for k in ('gap','kkt_residual','condition','step','worst_train','raster_error','forward_relative','adjoint_relative'):
        print(k,min(r[k]for r in rows),max(r[k]for r in rows))
    if len(rows)==108:
        out=J/'tables/calibration.csv';out.parent.mkdir(exist_ok=True)
        with out.open('w',encoding='utf-8-sig')as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

