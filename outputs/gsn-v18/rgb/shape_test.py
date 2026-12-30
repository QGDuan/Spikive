"""Repeat held rendering with orthogonal components of the sealed semantic pressure."""
from scale_fit import *
import shape_pack as sh
@torch.no_grad()
def test(sc,t,d,fn):
    m,x,info=input_model(sc,t)
    tag=job(sc,t)
    report=meta(sp.ROOT/'models'/tag)
    assert not d.train and not set(report['train'])&set(d.held)
    colors=valid_colors(m)
    rows=[];den={}
    variants,stats=sh.components(sc,t,x)
    for arm in ('R18',)+sh.ARMS:
        if arm!='R18':
            val=variants[arm]
            stats[arm+'_sha']=sha(val)
            m._scaling.copy_(torch.as_tensor(val,device='cuda'))
        for v in d.held:
            q=render(d.cam[v],m,d.pipe,d.bg)
            y=q['render'];al=q['rend_alpha']
            z=fn(d.cam[v],m,d.pipe,d.bg,override_color=colors)
            assert torch.equal(al,z['rend_alpha'])
            score,w=purity(z,den.get(v))
            if arm=='R18':den[v]=w.clone()
            values=view(y,d.gt[v],d).tolist()
            rows.append(dict(scene=sc,teacher=t,stage=arm,view=v,split='hold',points=len(x),purity=1+float(score),
                alpha=float(al.mean()),coverage=float((al>=.5).float().mean()),valid_mass=float(w.mean()),
                **dict(zip(['psnr','ssim','mae','edge_mae'],values))))
    assert sha(m._semantic.cpu().numpy())==info['feature_sha']
    dump(sh.SHAPE/f'metrics/{tag}.csv',rows)
    print('shape',tag,len(rows),flush=True)
    return stats
if __name__=='__main__':
    sp.scale_lock()
    if not (sh.SHAPE/'lock.json').exists():
        write(sh.SHAPE/'lock.json',json.dumps(dict(config=sh.config(),sealed=stamp()),indent=1).encode())
    lock=sh.verify()
    print('shape lock verified',lock['sealed'],stamp())
    drv=session();fn=overlay();stats=[]
    for sc in SCENES:
        d=load_views(sc,True)
        for t in FIELDS:
            stats.append(test(sc,t,d,fn));gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
    assert sh.verify()==lock
    dump(sh.SHAPE/'metrics/components.csv',stats)
    print('finished',stamp())
