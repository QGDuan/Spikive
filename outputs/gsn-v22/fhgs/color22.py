"""Counterfactual change in MSE at fixed geometry, camera by camera."""
from fit20 import setup,load_views,live_render,cameras,torch,np,sha,MIB,dump
from measure22 import original,J,model
import archive22 as arc
import argparse,pandas as pd
from unittest.mock import patch
from pathlib import Path
from contextlib import nullcontext

@torch.no_grad()
def run(s):
    t='sam1'
    folder=J if s=='scan97' else J/'horse'
    prior=original(s,t)
    anchor=prior[1]
    old=arc.paths
    redirect=patch.object(arc,'paths',lambda sc,t,arm:folder/old(sc,t,arm).relative_to(J)) if s=='horse' else nullcontext()
    with redirect:
        _,x,ix,_,m=arc.load(s,t,'Bound30',prior)
    expected=pd.read_csv(folder/'measure/Bound30'/(s+'_'+t+'.csv')).set_index('view')
    terms=pd.read_csv(folder/'measure/decomposition/frames.csv')
    observed=terms[terms.arm=='Geo'].set_index('view')
    a=model(x)
    learned=a._features_dc.detach().clone()
    initial=torch.tensor(anchor[:,6:9][ix],device='cuda')[:,None,:]
    chosen=cameras(s)[4]
    records=[]
    for hold in [True,False]:
        d=load_views(s,hold)
        for v in (d.held if hold else d.train):
            group='held' if hold else ('optimized' if v in chosen else 'other_train')
            def render(dc):
                a._features_dc.copy_(dc)
                p=live_render(d.cam[v],a,d.pipe,d.bg)
                y=p['render'].clamp(0,1)
                psnr=float(-10*((y-d.gt[v])**2).mean().log10())
                return y.double(),psnr,p['rend_alpha']
            c,p,al=render(initial)
            out,q,al2=render(learned)
            assert torch.equal(al,al2)
            assert expected.loc[v,'split']==group
            assert abs(expected.loc[v,'psnr']-q)<1.e-5
            if hold:assert abs(observed.loc[v,'psnr']-p)<1.e-5
            r=d.gt[v].double()-c
            delta=out-c
            energy=float(delta.square().mean())
            gain=float(2*(r*delta).mean())
            mse0=float(r.square().mean())
            mse1=float((r-delta).square().mean())
            err=abs(mse1-mse0-energy+gain)
            assert err<1.e-12
            records.append(dict(scene=s,teacher=t,view=v,split=group,psnr_initial=p,psnr_learned=q,change=q-p,
                mse_initial=mse0,mse_learned=mse1,power=energy,alignment=gain,
                mse_change=mse1-mse0,identity_residual=err,alpha=sha(al.cpu().numpy()),field=m['ply_sha']))
            del c,out,r,delta,al,al2
        del d
    path=folder/'measure/decomposition'/('dc.csv')
    dump(path,records)
    df=pd.DataFrame(records)
    print(df.groupby('split')[['psnr_initial','psnr_learned','change','power','alignment','mse_change']].mean().to_string())
    print(df.groupby('split').change.apply(lambda z:int((z>0).sum())))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scene',choices=('scan97','horse'))
    a=p.parse_args()
    driver=setup()
    torch.cuda.set_per_process_memory_fraction(1920*MIB/torch.cuda.get_device_properties(0).total_memory)
    run(a.scene)
