"""Post hoc diagnostics for scale growth and kernel cut-off. No training writes."""
import os,json,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from native_archive import S,T,load as baseline,R,TAG
from export21 import original,J
from budget_archive import load,OUT
from audit21 import output

def describe(arm,src):
    if arm=='D19':
        x,ids=src,np.arange(len(src))
    elif arm.startswith('Budget'):
        _,x,ids=load(arm)
    else:
        _,x,ids=baseline(arm)
    a=1/(1+np.exp(-x[:,54].astype('f8')))
    a0=1/(1+np.exp(-src[ids,54].astype('f8')))
    area=np.exp(x[:,55:57].sum(axis=1,dtype='f8'))
    reference=np.exp(src[ids,55:57].sum(axis=1,dtype='f8'))
    ratio=area/reference
    peak_by_uid=np.zeros(len(src))
    np.maximum.at(peak_by_uid,ids,a)
    # power <= 0 in the renderer, so alpha <= the center opacity.
    invisible=a<1/255.
    dark=peak_by_uid<1/255.
    median,p90,p99,largest=np.quantile(ratio,[.5,.9,.99,1.])
    weighted=float(np.average(ratio,weights=a/a0))
    return dict(arm=arm,n=len(ids),rows_below_cutoff=int(invisible.sum()),uids_below_cutoff=int(dark.sum()),
        area_sum=float(area.sum()),area_max=float(area.max()),weighted_area_sum=float((a*area).sum()),
        area_ratio_median=median,area_ratio_p90=p90,area_ratio_p99=p99,area_ratio_max=largest,
        relative_peak_weighted_area=weighted,below_cutoff_area=float(area[invisible].sum()/area.sum()))

def analyze(prefix,save):
    file=Path(os.environ['PROJECT'])/'libs/non_diff_mechanism/cuda_rasterizer/forward.cu'
    text=file.read_text()
    assert 'if (alpha < 1.0f / 255.0f)' in text and 'if (power > 0.0f)' in text
    _,x,_=original(S,T)
    names=['D19','Protected15','Budget15']+([]if prefix else ['Protected30','Budget30'])
    rows=[describe(a,x)for a in names]
    df=pd.DataFrame(rows)
    tag='interim' if prefix else 'paired'
    output(OUT/f'{tag}_areas.csv',df,save)
    print(df.to_string(index=False))
    trial='Budget15' if prefix else 'Budget30'
    history=pd.read_csv(OUT/trial/'trajectory.csv')
    for arm in ('Budget15',) if prefix else ('Budget15','Budget30'):
        k=15000 if arm=='Budget15' else 30000
        q=history[history.step==k].iloc[0]
        endpoint=df[df.arm==arm].iloc[0]
        assert abs(q.mass_fraction/q.peak_fraction-endpoint.relative_peak_weighted_area)<2.e-5
    selected=history.copy()
    selected['relative_peak_weighted_area']=selected.mass_fraction/selected.peak_fraction
    # First log record is step 1. The first complete 100-step duration starts at time zero.
    selected=selected[selected.step>=100].copy()
    selected['last_100_steps_seconds']=selected.seconds.diff().fillna(selected.seconds)
    selected=selected[selected.step.isin([100,500,600,3100,6100,9100,12100])|(selected.step%1000==0)]
    cols=['step','n_out','mass_fraction','peak_fraction','relative_peak_weighted_area','low','peak_reserved_mib','seconds','last_100_steps_seconds']
    output(OUT/f'{tag}_trend.csv',selected[cols],save)

def progress():
    p=R/'budget'/(TAG+'.csv')
    d=pd.read_csv(p)
    q=d.iloc[-1]
    assert np.isfinite(d).all().all()
    recent=d.tail(6)
    print('step',int(q.step),'mean ratio',round(q.mass_fraction/q.peak_fraction,4),'low alpha',int(q.low),
          'last MiB',int(q.peak_reserved_mib),'recent 100-step seconds',recent.seconds.diff().dropna().round(2).tolist())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    p.add_argument('--prefix',action='store_true')
    p.add_argument('--progress',action='store_true')
    a=p.parse_args()
    if a.progress:
        progress()
    else:
        # Rebuild in an isolated directory even when a warm U16 happens to exist.
        import tempfile
        from unittest.mock import patch
        from cold21 import restore
        import export21 as branch
        import native_archive as case
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            restore(S,T,root)
            with patch.object(branch,'U16',root),patch.object(case,'U16',root):
                analyze(a.prefix,a.save)
