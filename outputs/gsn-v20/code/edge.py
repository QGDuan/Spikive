"""Conservative joint refinement of contact W and voltage B.
Estimate within-address, within-prompt residuals after subtracting common
response to a broad visual group. The same axonal coefficient controls
reachability and the presynaptic impulse gain.
"""
from fit import *
from scipy.special import logit

def prepare(st):
    sc,t=st;tag=job(sc,t)
    data=sample(tag)
    z=np.load(F/f'record/{tag}.npy').astype('d')
    y=data['teacher']; r=data['x']; resting=data['pattern']==0
    n=np.load(F/f'record/{tag}.npz')['n'].astype('d')
    a=data['raw']
    # Unit Beta(.5,.5) regularization of each vote proportion, computed
    # before differencing to control saturated finite-camera estimates.
    contrast=logit((n*y+.5)/(n+1))-logit((n*z+.5)/(n+1))
    contrast[resting]=0
    data['detail']=expit(a+contrast)
    data['local_center']=(data['detail']+data['centered'])*.5
    # A shift on conditional log odds, preserving the base firing unit.
    v=data['cycle']
    ylog=logit((n*y+.5)/(n+1))
    wt=data['conf']*(data['pattern']==1)
    def weighted_mean(x):
        return (np.bincount(v,wt*x)/np.bincount(v,wt).clip(1e-8))[v]
    # Partial pooling removes common teacher bias at event level.
    d=ylog-weighted_mean(ylog)
    p=expit(a)
    data['balance']=expit(a+d);data['balance'][resting]=p[resting]
    data['stabilized']=expit(a+contrast+d)
    data['stabilized'][resting]=p[resting]
    # Silence is a negative control. Do not assign a semantic label when
    # there was no stimulus of any kind.
    return data

def model(st,confirm=False):
    tag=job(*st);p=HERE/f'models/{tag}.json'
    bank=json.loads(p.read_bytes());d=prepare(st)
    tic=time.monotonic()
    configs={k:(v,{})for k,v in [('wbLocal','detail'),('wbConditional','local_center'),('wbContrast','balance'),('wbStable','stabilized')]}
    if confirm:
        target=sys.argv[1]
        configs={'wbNoTime':(target,dict(tie='timeless')),'wbNoSource':(target,dict(tie='sourceless')),
                 'wbNatural':(target,dict(perturb=False)),'wbFixed':(target,dict(tie='flat')),
                 'wbCheck':(target,dict(development=True))}
    for k,(target,cfg) in configs.items():
        bank['params'][k],bank['stats'][k]=solve(dict(d,y=d[target]),**cfg)
    bank['contrast']=sha((F/f'record/{tag}.npy').read_bytes())
    p.with_suffix('.tmp').write_text(json.dumps(bank,separators=(',',':'),allow_nan=False));p.with_suffix('.tmp').replace(p)
    print(tag,round(time.monotonic()-tic,2),*[round(bank['stats'][k]['objective']-bank['stats'][k]['initial'],4)for k in configs],flush=True)

def route(W,codes,params):
    # Evaluate the same source-conditioned firing gain as a bounded odds
    # update of the emitter. Rank uses the original U16 distribution.
    mass=np.bincount(codes,minlength=K);mass[0]=0
    p=W.astype('d')/255
    sums=(p**2)@mass
    order=sums[1:].argsort(kind='stable')+1
    z=np.zeros(K)
    z[order]=(np.cumsum(mass[order])-.5*mass[order])/mass.sum()
    w=params['w']
    adjust=w[0]+(2*z-1)*w[6]
    if params.get('byRank'):adjust*=(1+z)/2
    updated=p/(p+(1-p)*np.exp(-adjust[:,None]))
    return np.rint(updated*255).astype('u1')

if __name__=='__main__':
    with ThreadPoolExecutor(6)as pool:
        list(pool.map(lambda st:model(st,len(sys.argv)>1),[(s,t)for s in SCENES for t in FIELDS]))

