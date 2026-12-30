"""Evaluate the locked loss interventions on the original 43 held-out cameras."""
from continue17 import *
def main():
    driver=session()
    meta=json.loads((D/'lock.json').read_text())
    assert meta['arms']==[list(a) for a in arms]
    for file,h in meta['files'].items():
        assert kernel.digest(D/file)==h,file
    rows=[]
    for sc in SCENES:
        held=load_views(sc,True)
        assert not held.train
        for t in FIELDS:
            tag=f'{sc}_{t}'
            info=json.loads((D/'metrics'/f'{tag}.json').read_text())
            m,_=physical(sc,t)
            assert info['frozen']==sha(m._semantic.detach().cpu().numpy())
            assert info['initial']==sha(m._opacity.detach().cpu().numpy())
            base=m._opacity.detach().clone()
            results=measurements(m,held,sc,t,'R17',held.held,'hold')
            ref={int(x['view']):x for x in read(D.parent/f'rgb/activation/metrics/{tag}_outer.csv') if x['stage']=='R17'}
            assert len(ref)==len(results)
            for r in results:
                for k in ['psnr','ssim','edge_mae','mae','alpha','coverage']:
                    assert abs(r[k]-float(ref[r['view']][k]))<1e-6,(tag,r,k)
                r.update(delta_alpha=0.,mean_abs=0.)
            rows.extend(results)
            with np.load(R/f'{tag}.npz') as model:
                for name,_,_,_ in arms:
                    array=model[name]
                    assert sha(array)==info['outputs'][name]
                    with torch.no_grad():
                        m._opacity.copy_(torch.tensor(array,device='cuda'))
                        change=m.get_opacity-base.sigmoid()
                        sel=measurements(m,held,sc,t,name,held.held,'hold')
                        for r in sel:
                            r.update(delta_alpha=change.mean().item(),mean_abs=change.abs().mean().item())
                        rows.extend(sel)
            assert info['frozen']==sha(m._semantic.detach().cpu().numpy())
        print(sc,len(rows),flush=True)
    assert len(rows)==1720
    dump(D/'held.csv',rows)
if __name__=='__main__': main()
