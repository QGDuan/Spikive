"""Joint fit of pulse/feature weights, interactions and conditional bias.
No scores or clicks outside the 90 original training stimuli are read."""
from proposal import *
import zstandard as zstd
from concurrent.futures import ThreadPoolExecutor
from scipy.special import expit
NAMES="""bias supportRank logPopulation similarity deltaCos direct reverse mutual address
         radial logRadius neighbors core delayed local positive negative agreement addressActive
         rankSimilarity rankNeighbors early late terminal incumbent neighborSimilarity
         visibleScale jointViews objectViews receiverDiversity seedDiversity dominance 
         logArea opticalNeighbors opticalResidual sharedSimilarity neighborViews
         scaleSimilarity scaleNeighbors jointDirect""".split()
assert len(NAMES)==40
def method23(arm):return BASE['U22']+':'+arm
def configure(s,t,methods,d,collect=False):
    tag=job(s,t);rec=setup22(s,t,methods,d)
    signal=meta(J/f'metrics/signals/{tag}.json')
    assert signal['feature']==rec['feature'] and signal['ply']==rec['ply'] and signal['parent']==rec['parent']
    buf=(J/f'models/{tag}.optics.zst').read_bytes()
    assert sha(buf)==signal['payload']
    area=zstd.ZstdDecompressor().decompress(buf)
    assert sha(area)==signal['visibility'] and len(area)==16*rec['n']
    (d/'optics').write_bytes(area)
    rec['optics']=signal['visibility']
    if collect:rec['collect23']=True
    else:
        path=J/f'models/{tag}.json';model=meta(path)
        assert model['feature']==rec['feature'] and model['visibility']==rec['optics'] and model['prior']==rec['model22']
        rec.update(model23=sha(path.read_bytes()),fit23=model)
    return rec
def events(s,t,d):
    tag=job(s,t)
    m=configure(s,t,dict(collect=method23('audit')),d,True)
    rec=meta(J/f'metrics/events/{tag}.json')
    with np.load(L/f'events/{tag}.npz')as r:
        assert all(sha(r[k])==v for k,v in rec['sha'].items())
        ep,recv,on,seed=(r[k]for k in ['ep','row','active','seed'])
    assert np.array_equal(seed,rec['train'])
    m['rows']=[dict(seed=int(i))for i in seed]
    (d/'meta.json').write_text(json.dumps(m))
    subprocess.run(['node','--v8-pool-size=1',J/'code/field23.cjs',d],check=True)
    assert np.array_equal(np.fromfile(d/'indices','<i4'),recv)
    x=np.memmap(d/'design',mode='r',dtype='<f4').reshape(-1,len(NAMES))
    assert np.array_equal(on,x[:,24]) and np.isfinite(x).all()
    with np.load(L/f'signals/{tag}.npz')as r:agg=r['scores']
    assert sha(agg)==meta(J/f'metrics/signals/{tag}.json')['agg']
    return x,ep,recv,on,seed,agg,m
def equations(x,ep,on,y,w,width):
    # Normalize each observed click once. A single broad foreground cannot dominate the fit.
    n=90
    wt=w/np.bincount(ep,w,minlength=n)[ep].clip(1.e-18)
    neff=wt.sum()**2/(wt@wt)
    wt*=neff/wt.sum()
    assert 0<neff<=len(wt)+1 and np.isfinite(wt).all()
    gram=np.zeros((width,width));rhs=np.zeros((width,y.shape[1]));target=np.zeros(y.shape[1])
    # Brier proper scoring rule with one common unit of L2. Do not regularize the intercept.
    for st in range(0,len(x),65536):
        sl=slice(st,st+65536)
        a=x[sl,:width].astype('d');b=y[sl].astype('d');g=wt[sl,None]
        gram+=a.T@(a*g);rhs+=a.T@(b*g);target+=(g*b*b).sum(0)
    h=gram+np.diag([0]+[1]*(width-1))
    coeff=np.linalg.solve(h,rhs)
    init=(target-rhs[0]**2/gram[0,0])/neff
    final=(target-(rhs*coeff).sum(0))/neff
    res=float(np.linalg.norm(h@coeff-rhs)/neff)
    assert np.all(init>final)and (final>0).all()and res<1.e-9
    out=dict(params=coeff.T.tolist(),initial=init.tolist(),final=final.tolist(),residual=res,columns=NAMES[:width],episodes=int(np.unique(ep[wt>0]).size),
             neff=float(neff),used=int(np.sum(wt>0)),weight=sha(wt),target=sha(y),normal=sha(h),terms=sha(rhs),condition=float(np.linalg.cond(h)))
    return out,dict(gram=gram,h=h,rhs=rhs,target=target)
def one(st):
    s,t=st;tag=job(s,t);path=J/f'models/{tag}.json'
    if path.exists():return
    while not (L/f'signals/{tag}.npz').exists():time.sleep(.4)
    tic=time.monotonic()
    with tempfile.TemporaryDirectory(dir=L/'tmp')as tmp:
        x,ep,r,on,seed,agg,m=events(s,t,Path(tmp))
        a=agg.astype('d')
        mass=a[:,0]+a[:,1];unit=a[:,7]+a[:,8]
        valid=(seed[ep]!=r)
        fits={};eq={}
        for name,base,vol,width in [('Optical',0,mass,40),('Center',7,unit,26),('CostOnly',0,mass,26)]:
            p=(a[:,base]/vol.clip(1e-18)).clip(0,1)
            second=(a[:,3 if base==0 else 9]/vol.clip(1e-18)).clip(0,1)
            spread=(second-p**2).clip(0,.25)
            # Bernoulli mean, pair agreement with incumbent tie-breaking,
            # and variation between cameras. The same W/B basis, no hand labels.
            target=np.stack([p,p*p+2*p*(1-p)*on,spread],1)
            obj,aux=equations(x,ep,on,target,vol*valid,width);fits[name]=obj
            eq.update({name+'_'+k:v for k,v in aux.items()})
        np.savez_compressed(J/f'metrics/diagnostic/{tag}.npz',**eq)
        fit=dict(scene=s,teacher=t,prior=m['model22'],feature=m['feature'],visibility=m['optics'],design=sha(x),fits=fits)
        with path.with_suffix('.tmp').open('w')as f:json.dump(fit,f,indent=1)
        path.with_suffix('.tmp').replace(path)
        print(tag,len(x),round(time.monotonic()-tic,2),[round(fits[k]['final'][0],5)for k in fits],flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(3)as pool:list(pool.map(one,[(s,t)for t in ['dinov3','radio','sam1','sam2']for s in SCENES]))
