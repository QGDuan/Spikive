"""Secondary optical-constraint evaluation. Fit is sealed before any reads of held images."""
import json,argparse
import numpy as np
import pandas as pd
import torch
from frames21 import model,score,visible
from fit20 import setup,load_views,cameras,live_render,dump,sha
from native_frames import displacement,u8
from native_archive import S,T,NEW,R
from export21 import original
from budget import FamilyBudget
from budget_archive import load,OUT,LOOPS

def quantiles(x,name):
    a=torch.quantile(x,x.new_tensor([0.,.1,.5,.9,1.])).tolist()
    return {name+'_'+key:val for key,val in zip(('min','p10','p50','p90','max'),a)}

def evaluate(arm):
    driver=setup()
    stage=OUT/arm
    info=json.loads((stage/'run.json').read_text())
    assert info['train']==cameras(S)[4]
    _,x,_=original(S,T)
    n=len(x)
    src=model(x)
    _,y,ix=load(arm)
    m=model(y)
    uid=torch.tensor(ix,device='cuda').long()
    assert torch.equal(m._semantic,src._semantic[uid])
    assert not m._semantic.requires_grad
    meta=displacement(arm,m,src,uid,n)
    budget=FamilyBudget(src)
    a,b=budget.grouped(m,uid,m.get_opacity[:,0])
    mass,peak=b/budget.alpha,a/budget.alpha
    assert float(torch.maximum(mass,peak).max())<1.0001
    meta.update(peak_fraction=float(peak.mean()),mass_fraction=float(mass.mean()),
                **quantiles(peak,'peak'),**quantiles(mass,'area'))
    expected=pd.read_csv(NEW/'all_frames.csv')
    expected=expected[expected.arm=='D19']
    frames=[]
    occupied=np.zeros(n,'f8')
    check=info['separate_measurements'][str(LOOPS[arm])]
    for held in [True,False]:
        d=load_views(S,held)
        for v in d.held if held else d.train:
            phase='held' if held else ('optimized' if v in info['train'] else 'other_train')
            initial,ref=score(src,d,v,torch.arange(n,device='cuda'),n)
            row=expected[expected.view==v].iloc[0]
            assert row.split==phase
            assert max(abs(initial[k]-row[k])for k in ('psnr','ssim','alpha','coverage'))<1.e-5
            z,_=score(m,d,v,uid,n,ref)
            if held:
                assert max(abs(z[k]-check[str(v)][k])for k in ('psnr','ssim','alpha','coverage'))<1.e-5
                occupied+=visible(m,d,v,uid,n).cpu().numpy().astype('f8')
            frames.append(dict(arm=arm,view=v,split=phase,**z))
            del ref
        del d
    assert len(frames)==49
    occupied/=occupied.sum()
    counts=np.bincount(ix,minlength=n)
    meta.update(active_uid=int((occupied>0).sum()),peak_rows=int(counts.max()),
                peak_row_share=float(counts.max()/len(ix)),peak_row_optical=float(occupied[counts.argmax()]),
                peak_optical=float(occupied.max()),optical_top10=float(np.sort(occupied)[-10:].sum()),
                effective_rows=float(1/((counts/counts.sum())**2).sum()),effective_optical=float(1/(occupied**2).sum()))
    (stage/'support.json').write_text(json.dumps(meta,indent=1))
    dump(stage/'frames.csv',frames)
    df=pd.DataFrame(frames)
    g=df.groupby(['split','arm']).mean(numeric_only=True).drop(columns=['view']).reset_index()
    g.to_csv(stage/'summary.csv',index=False,encoding='utf-8-sig')
    print(meta)
    print(g[['arm','split','psnr','ssim','alpha','coverage','relative_feature_error','visible_recall','shared_mass']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=LOOPS)
    a=p.parse_args()
    evaluate(a.arm)
