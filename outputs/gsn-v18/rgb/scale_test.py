"""Held-view measurement from canonical log-scale deltas on unchanged R18 colors."""
from scale_fit import *
@torch.no_grad()
def test(sc,t,d,fn):
    m,x,info=input_model(sc,t)
    tag=job(sc,t)
    report=meta(sp.ROOT/'models'/tag)
    assert not d.train and not set(report['train'])&set(d.held)
    colors=valid_colors(m)
    rows=[];den={}
    original=m._scaling.clone()
    for arm in ('R18',)+sp.INTERVENTIONS:
        if arm!='R18':
            val=sp.read_scale(sc,t,x,arm)
            m._scaling.copy_(torch.as_tensor(val,device='cuda'))
        for v in d.held:
            q=render(d.cam[v],m,d.pipe,d.bg)
            y=q['render'];al=q['rend_alpha']
            z=fn(d.cam[v],m,d.pipe,d.bg,override_color=colors)
            assert torch.equal(al,z['rend_alpha'])
            score,w=purity(z,den.get(v))
            if arm=='R18':den[v]=w.clone()
            stats=view(y,d.gt[v],d).tolist()
            rows.append(dict(scene=sc,teacher=t,stage=arm,view=v,split='hold',points=len(x),purity=1+float(score),
                alpha=float(al.mean()),coverage=float((al>=.5).float().mean()),valid_mass=float(w.mean()),
                **dict(zip(['psnr','ssim','mae','edge_mae'],stats))))
        print('test',tag,arm,round(np.mean([r['psnr']for r in rows if r['stage']==arm]),6),flush=True)
    assert sha(m._semantic.cpu().numpy())==info['feature_sha']
    m._scaling.copy_(original)
    dump(sp.ROOT/f'metrics/{tag}.csv',rows)
if __name__=='__main__':
    lock=sp.scale_lock()
    print('scale lock verified',lock['sealed'],stamp())
    drv=session();fn=overlay()
    for sc in SCENES:
        d=load_views(sc,True)
        for t in FIELDS:
            test(sc,t,d,fn);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
    assert sp.scale_lock()==lock
    print('finished',stamp())
