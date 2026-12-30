"""Restore each sealed field from persistent inputs, check every PLY in memory and discard."""
from export17 import *
def verify():
    check_lock();n=0;ng=0
    for sc in SCENES:
        for t in FIELDS:
            with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
                root=Path(tmp);restore(sc,t,root)
                src=root/sc/(t+'.ply')
                h,x=ply(src);base,q,r=read_model(sc,t,h,x)
                for arm in ARMS:
                    y=apply_delta(q,base,arm)
                    assert invariant(x,y)
                    assert digest(h,y)==r['results'][arm]['ply_sha']
                    assert sha(y[:,61:93])==r['feature_sha']
                    n+=1
                ng+=len(x)
                print(sc,t,len(x),r['results']['R17']['ply_sha'])
                del h,x,base,q,r,y
    print('Verified',n,'appearances over',ng,'Gaussians.')
if __name__=='__main__':verify()
