"""Compare full and compact views directly through the unchanged native rasterizer.

Counts are Gaussian/tile assignments, not a wall-clock speedup. The optional
three logical bit channels are a functional index test, not instance predictions.
"""
import argparse,json,gc
from unittest.mock import patch
from pathlib import Path
from fit20 import _C,setup,live_render,load_views,dump,sha,torch,np,NATIVE
from frames21 import model
from native_archive import S,T,load as control
from budget_archive import load as intervention,OUT
from export21 import original
from optical_view import optical_view
import pandas as pd

def provenance():
    d=NATIVE/'libs/non_diff_mechanism/cuda_rasterizer'
    assert '#define TIGHTBBOX 0' in (d/'auxiliary.h').read_text()
    forward=(d/'forward.cu').read_text()
    for token in ('if (alpha < 1.0f / 255.0f)','normal.z, opacities[idx]',
                  'if (power > 0.0f)','min(0.99f, opa * exp(power))'):
        assert token in forward
    return {str(p):sha(p.read_bytes()) for p in
            (d/'auxiliary.h',d/'forward.cu',d/'rasterizer_impl.cu',d.parent/'rasterize_points.cu',
             Path(_C.__file__),Path(__file__),Path(__file__).with_name('optical_view.py'))}

def render(m,d,v):
    function=_C.rasterize_gaussians
    raw={}
    def intercept(*args):
        out=function(*args)
        raw.update(tiles=int(out[0]),feature=out[2],binning=out[6].numel()*out[6].element_size())
        return out
    with patch.object(_C,'rasterize_gaussians',intercept):
        out=live_render(d.cam[v],m,d.pipe,d.bg)
    return raw,dict(rgb=out['render'],alpha=out['rend_alpha'],depth=out['surf_depth'],feature=raw['feature'])

@torch.no_grad()
def field(arm,d):
    if arm=='D19':
        _,x,_=original(S,T)
        ix=np.arange(len(x))
    else:
        _,x,ix=(intervention if arm.startswith('Budget') else control)(arm)
    main=model(x)
    ix=torch.tensor(ix,device='cuda').long()
    snap=optical_view(main,ix)
    assert torch.equal(snap.field._semantic,main._semantic[snap.rows])
    nums=torch.arange(189704,device='cuda')
    stripes=torch.stack([(nums&1),((nums>>7)&1),((nums>>15)&1)],dim=1).float()
    whole=stripes[ix]
    compact=snap.gather(stripes)
    assert torch.equal(whole[snap.rows],compact)
    records=[]
    for v in d.held:
        a,y=render(main,d,v)
        b,z=render(snap.field,d,v)
        y['bits']=live_render(d.cam[v],main,d.pipe,d.bg,override_color=whole)['render']
        z['bits']=live_render(d.cam[v],snap.field,d.pipe,d.bg,override_color=compact)['render']
        err={f'{k}_max':float((y[k]-z[k]).abs().max())for k in y}
        assert np.isfinite(list(err.values())).all()
        rec=dict(arm=arm,view=v,full_rows=main.num_points,compact_rows=snap.field.num_points,
                 full_tiles=a['tiles'],compact_tiles=b['tiles'],full_buffer=a['binning'],compact_buffer=b['binning'],
                 **err)
        records.append(rec)
        del a,b,y,z
    assert main.num_points==len(ix)
    return records

def main(arms):
    driver=setup()
    source=provenance()
    d=load_views(S,True)
    for arm in arms:
        results=field(arm,d)
        dump(OUT/f'{arm}_optical.csv',results)
        df=pd.DataFrame(results)
        counts=df.compact_tiles.sum()/df.full_tiles.sum()
        print(arm,len(df),'cameras, remaining tile fraction',counts,
              df[[k for k in df.columns if k.endswith('_max')]].max().to_dict(),flush=True)
        gc.collect()
    p=OUT/'optical_sources.json'
    if p.exists():
        assert json.loads(p.read_text())==source
    else:
        p.write_text(json.dumps(source,indent=1))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',nargs='+',choices=('D19','Protected15','Protected30','Budget15','Budget30'))
    main(p.parse_args().arm)
