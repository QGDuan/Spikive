"""Restore each sealed field from persistent inputs, check every PLY in memory and discard."""
from export18 import *
import scale_pack as sp
def verify():
    check_lock();n=0;ng=0
    sp.scale_lock()
    for sc in SCENES:
        for t in FIELDS:
            with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
                root=Path(tmp);restore(sc,t,root)
                src=root/sc/(t+'.ply')
                h,x=ply(src);base,q,r=read_model(sc,t,h,x)
                for arm in ARMS:
                    y=apply_delta(q,base,arm)
                    assert invariant(x,y) and only_dc(base,y)
                    assert digest(h,y)==r['results'][arm]['ply_sha']
                    assert sha(y[:,61:93])==r['feature_sha']
                    n+=1
                for arm in sp.INTERVENTIONS:
                    scales=sp.read_scale(sc,t,x,arm)
                    assert scales.shape==(len(x),2) and np.isfinite(scales).all()
                ng+=len(x)
                print(sc,t,len(x),r['results']['R18']['ply_sha'])
                del h,x,base,q,r,y
    print('Verified',n,'appearances and 128 scale variants over',ng,'Gaussians.')
if __name__=='__main__':verify()
