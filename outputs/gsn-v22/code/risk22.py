"""Single operating point from train-only expected intersection and union."""
from fit22 import *
def risk(tag):
    path=J/f'models/{tag}.json';spec=meta(path)
    with np.load(L/f'fit/{tag}.npz')as pack:
        x,h,ax,hx,p,mass=augment(tag,pack)
        conf=pack['conf'].astype('d')
        w=pack['wt']*conf/(1+conf);w/=w.sum(1,keepdims=True).clip(1.e-12)
        code=pack['code']
    for mode,d in spec['fits'].items():
        if 'cut' in d:continue
        b=np.array(d['params']);assert d['columns']==ax+hx+FX
        v=x@b[:26];a=x[:,:,16]*mass
        signed=2*expit(v)-1.
        def send(s):return (s@p)/(1+s.sum(1,keepdims=True))
        z=v+b[-2]*send(signed.clip(0)*(mass-a).clip(0))+b[-1]*send((-signed).clip(0)*a)
        u=expit(z[:,code]+h@b[26:39]);q=(w*u).sum()
        r=.5
        for _ in range(30):
            keep=u>=r
            t=float((w[keep]@u[keep])/(q+w[keep].sum()+1e-12))
            if abs(r-t)<1e-10:break
            r=t
        d['cut']=float(logit(min(.5,max(1e-10,t))))
        d['mean']=float(q/w.sum())
    path.with_suffix('.tmp').write_text(json.dumps(spec,indent=1))
    path.with_suffix('.tmp').replace(path)
    print(tag,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(4)as pool:
        list(pool.map(risk,[job(s,t)for s in SCENES for t in FIELDS]))
