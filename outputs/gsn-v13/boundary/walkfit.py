"""Fit target-specific competition and extrapolation from measured point transport."""
from scale13 import *

def run(sc,t,names):
    tic=time.time()
    sampled=bool(set(names)-{'halfway','renew','compact'})
    inputs=['linked','assoc']+(['hlarge'] if sampled else [])
    meta,c,M=load(sc,t,inputs)
    W,B=[to(M[x].copy()).float()/255 for x in ('linked','assoc')]
    m=to(np.bincount(c,minlength=K).astype('f4'));m[0]=0
    X=cache/f'learn/gentle/{sc}_{t}.aff'
    info=json.loads(X.with_suffix('.json').read_text())
    raw=np.fromfile(X,'u1').reshape(K,K)
    assert (info['teacher'],info['scene'],info['idx'],info['reference'],info['W'])==(t,sc,sh(c),sh(M['linked']),sh(raw))
    C=to(raw).float()/255
    # Density correction: mass-biased empirical CDF of same-address collisions.
    activity=W.square()*m[None]
    volume=activity.sum(1).clamp_min(1.e-6)
    collision=activity.square().sum(1)/volume.square()
    a=cdf(collision,m)[:,None]
    aliases=(a*a.T)
    overlap=(B-W).clamp_min(0)*(1-a)
    out={
      'halfway': (C+W)*.5,
      'renew': W-(W-C)*a.square()+overlap*.5,
      'compact': W-(W-C)*aliases,
    }
    if sampled:
        H=to(M['hlarge'].copy()).float()/255
        with np.load(cache/f'surface/{sc}_{t}.npz')as z:
            assert str(z['identity'])==sh(c) and str(z['input'])==sh(M['linked'])
            curves=to(z['heat']).float()/255.
        # Distinct concentrated neighbors separate at the point scale.
        conflict=1-curves[3]
        coarse=curves[4]
        inhibit=aliases.square()*conflict.pow(3)
        boost=(torch.minimum(H,coarse)-W).clamp_min(0)*(1-a)
        out.update({
          'walk': W*(1-inhibit),
          'witness': W*(1-inhibit)+boost*.25,
          'cohort': W*(1-inhibit*aliases)+boost*.25,
          'piece': W*(1-inhibit*aliases),
          'scaleup': W-(W-C)*aliases+boost*.25,
          'alliance': torch.minimum(W*(1-inhibit),W-(W-C)*aliases)+boost*.25,
          'accord': W*(1-inhibit*aliases)+overlap*.5,
        })
    for name in names:
        r=out[name]
        assert r.isfinite().all()
        q=(255*r.clamp(0,1)).round().byte().cpu().numpy()
        save(sc,t,c,meta,name,q,operator_name=name,reference=sh(M['linked']),scale=sh(a.cpu().numpy()))
    print(sc,t,round(time.time()-tic,3),torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(1)
    for t in os.environ.get('BF_TEACHERS',' '.join(teachers)).split():
        for sc in os.environ.get('BF_SCENES',' '.join(scenes)).split():run(sc,t,sys.argv[1:])
