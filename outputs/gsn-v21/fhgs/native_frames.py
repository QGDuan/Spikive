"""Compare actual optical support under each archived physical lineage."""
import argparse,json
import numpy as np
import pandas as pd
import torch
from frames21 import model,score
from fit20 import setup,load_views,cameras,live_render,sha
from native_archive import S,T,NEW,OLD,R,load
from export21 import original
from data15 import dump

ARMS=('D19','Native30','Protected15','Protected30','Projected30')
def displacement(arm,m,src,uid,n):
    # Unit is the individual parent's larger tangent standard deviation.
    radius=src.get_scaling.amax(dim=1).clamp_min(torch.finfo(torch.float32).tiny)
    d=(m._xyz-src._xyz[uid]).norm(dim=1)/radius[uid]
    nearest=d.new_full((n,),float('inf')).scatter_reduce_(0,uid,d,reduce='amin')
    visible=m.get_opacity[:,0].new_zeros(n).scatter_reduce_(0,uid,m.get_opacity[:,0],reduce='amax')
    copies=torch.bincount(uid,minlength=n)
    live=copies>0
    assert torch.isfinite(nearest[live]).all()
    k=d.new_tensor([.5,.90,.99])
    med,p90,p99=torch.quantile(nearest[live],k).tolist()
    return dict(arm=arm,points=m.num_points,live=int(live.sum()),lost=int((~live).sum()),
                multi=int((copies>1).sum()),low_peak=int((live&(visible<.05)).sum()),
                median_distance=med,p90_distance=p90,p99_distance=p99,
                nearest_over_radius=int((live&(nearest>1)).sum()),
                nearest_over_three_radii=int((live&(nearest>3)).sum()))

def u8(img):
    return (255.*img.clamp(0,1).permute(1,2,0)).round().cpu().numpy().astype('u1')

def evaluate(prefix):
    driver=setup()
    arms=ARMS[:3] if prefix else ARMS
    destination=R/'prefix' if prefix else NEW
    destination.mkdir(parents=True,exist_ok=True)
    _,src,_=original(S,T)
    n=len(src)
    train=cameras(S)[4]
    fields={'D19':(model(src),torch.arange(n,device='cuda'))}
    for arm in arms[1:]:
        h,x,uid=load(arm)
        fields[arm]=(model(x),torch.tensor(uid,device='cuda').long())
    if not prefix:
        assert torch.equal(fields['Protected15'][1],fields['Protected30'][1])
        for arm in ('Protected15','Protected30'):
            assert torch.equal(fields[arm][0]._semantic,fields['D19'][0]._semantic[fields[arm][1]])
    summary=[displacement(a,m,fields['D19'][0],ix,n) for a,(m,ix) in fields.items()]
    dump(destination/'uid_support.csv',summary)
    expected=pd.read_csv(OLD/'all_cameras.csv')
    frames=[]
    for held in [True,False]:
        d=load_views(S,held)
        for v in d.held if held else d.train:
            phase='held' if held else ('optimized' if v in train else 'other_train')
            ref=None
            if held: images={'photo':u8(d.gt[v])}
            for arm,(m,ids) in fields.items():
                met,ref=score(m,d,v,ids,n,ref)
                f0,mass,a0=ref
                live=torch.bincount(ids,minlength=n)>0
                met['visible_survival']=float(live[mass>0].float().mean())
                met['surviving_mass']=float(mass[live].sum()/mass.sum())
                if arm in ('D19','Native30'):
                    old=expected[(expected.arm==arm)&(expected.view==v)].iloc[0]
                    assert old.split==phase
                    assert max(abs(met[k]-old[k])for k in ('psnr','ssim','coverage','alpha'))<1.e-5
                if held:
                    with torch.no_grad():
                        out=live_render(d.cam[v],m,d.pipe,d.bg)
                        color=images[arm]=u8(out['render'])
                        images[arm+'_alpha']=u8(out['rend_alpha'].expand(3,-1,-1))
                        if arm in ('D19','Native30'):
                            assert sha(color)==old.image
                        del out
                frames.append(dict(arm=arm,view=v,split=phase,**met))
            del ref,f0,mass,a0
            if held and not prefix:
                folder=R/'examples'
                folder.mkdir(exist_ok=True)
                np.savez(folder/f'frame_{v}.npz',**images)
                del images
        del d
    assert len(frames)==49*len(arms)
    dump(destination/'all_frames.csv',frames)
    df=pd.DataFrame(frames)
    means=df.groupby(['split','arm']).mean(numeric_only=True).drop(columns=['view']).reset_index()
    means.to_csv(destination/'arm_by_split.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(summary).to_string(index=False))
    print(means[['split','arm','psnr','ssim','coverage','relative_feature_error',
                 'visible_survival','visible_recall','surviving_mass','shared_mass']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prefix',action='store_true')
    evaluate(p.parse_args().prefix)
