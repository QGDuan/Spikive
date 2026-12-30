"""Multiscale fusion, with the same model's activity history in every channel."""
from self12_combo import *
def one(arg):
    sc,t,names=arg;tag=sc+'_'+t
    c=np.fromfile(tmp/'hmid'/(tag+'.idx'),'u2')
    info,W=load(sc,t,'hmid')
    assert info['idx']==sha(c)
    read=lambda key:load(sc,t,key,info)[1]
    H=np.stack([read('hsmall'),W,read('hlarge'),read('hwide')]).mean(0)
    for name in names:
        W=(H+read({'havg':'vote','hassoc':'assoc','hcon':'contrast'}[name]))*.5
        out=tmp/name;out.mkdir(exist_ok=True)
        p=out/tag
        W=np.rint(W*255).clip(0,255).astype('u1')
        c.tofile(p.with_suffix('.idx'));W.tofile(p.with_suffix('.aff'))
        p.with_suffix('.json').write_text(json.dumps(info|dict(kind=name,idx=sha(c),W=sha(W),density=float((W>0).mean()))))
    print(tag,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4)as pool:
        list(pool.map(one,[(sc,t,sys.argv[1:])for sc in 'horse garden room truck lounge bonsai scan97 scan24'.split()for t in 'sam1 sam2 dinov3 radio'.split()]))
