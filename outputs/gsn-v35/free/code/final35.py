"""Frozen selection. Neither trainer includes any evaluation labels. Extra scene XYZ and image_encoder V output only."""
from bank import *
import predict
from extra_inputs import E,plan,Q
CROOT=Q/'confirmation'
class Extra(Current):
 def __init__(self,s):
    self.s=s
    geo=read(L/f'metrics/extraGeometry/{s}.json')
    with np.load(E/f'{s}.npz')as m:
        x=m['xyz'];tab=m['obs'];best=m['best']
    assert (sha(x),sha(tab),sha(best))==(geo['xyz'],geo['physicalGrid'],geo['best'])
    g=E/f'graph/{s}_sam2.npz'
    assert hd(g)==geo['graph'] and hd(E/f'graph/{s}_sam2_rivals.npy')==geo['rivals']
    with np.load(g)as z:self.q,self.ac,self.g=map(gpu,[z['q'],z['a'],z['g']])
    self.n=len(x);self.x=gpu(x)
    self.obs=gpu(tab)
    self.f=gpu(((tab>=0)@(1<<np.arange(15,dtype='i4'))).astype('i4'))
    self.best={k:gpu(tab[np.arange(len(x)),v])for k,v in zip([A,H,ALL],best)}
    raw=read(L/f'metrics/extraLayers/{s}.json')
    matrices=[]
    for v in plan[s]['train']:
        a=np.load(E/f'layers/{s}/V43_{v}.npy')
        assert sha(a)==raw['inputs'][str(v)]['V43']
        matrices.append(a.reshape(4096,576))
    self.token=gpu(np.concatenate(matrices));assert not self.token.requires_grad
    self.tap='V43';self.power=2.
    bg=[]
    for v in self.token.split(4096):
        r=t.cdist(v,v).square().mean(1)
        bg.append((r-.5*r.mean()).clamp_min(1.e-8))
    self.diag=t.cat(bg).contiguous()
    self.lock=dict(xyz=geo['xyz'],graph=geo['graph'],rivals=geo['rivals'],obs=geo['physicalGrid'],best=geo['best'],weights=raw['weight'],token=sha(cpu(self.token)),diagonal=sha(cpu(self.diag)),power=self.power)
    self.tab=t.empty((15,4096,4096),device='cuda')
    for k in range(15):
        z=rawmatch(self,4096*k)
        y=z.relu().pow(self.power);p=unit(y-y.mean(1,keepdim=True))
        self.tab[k]=p@p.T
def fit_extra(s):
    start=time.perf_counter();e=Extra(s);r=fit(trials(e),'Joint')
    save(L/f'metrics/extraFit/{s}.json',dict(source=e.lock,training=dict(Joint=r),seconds=time.perf_counter()-start))
    print(s,r['train'],r['parameters'],flush=True)
def score(s,target):
    extra=target=='extra'
    predict.D=E if extra else D
    p=(L/'extra' if extra else CROOT/'predictions' if target=='history' else L/'locked')
    p.mkdir(parents=True,exist_ok=True)
    path=p/(s+'.npz')
    start=time.perf_counter()
    if extra:
        e=Extra(s);config=read(L/f'metrics/extraFit/{s}.json')
        seeds=read(Q/'judge/nomask/seeds.json')[s]
    else:
        e=Current(s);config=read(L/f'metrics/bankfit/{s}_V43.json')
        seeds=read((CROOT if target=='history' else L)/'seeds.json')[s]
    assert config['source']==e.lock
    m=config['training']['Joint']
    v=m['parameters'];b,pp,f,g,rho,w,h=[v[k]for k in names]
    i,mean,raw,wide,dst,weight,null,sd=response(e,dict(fit=m))
    t.cuda.synchronize();build=time.perf_counter()-start
    outputs={};log=[]
    labels=['NoMask','Instant','Short']
    if target=='dev':
        labels+=['NoClip','Isotropic','NoHistoryFit','NoDriveFit','NoRank','FlatFit','FixedReference','NoSeed']
    cache={('Joint',False):weight}
    for q,seed in enumerate(seeds):
        a,ms=prompt(e,i,seed)
        for label in labels:
            key={'NoHistoryFit':'InstantFit','NoDriveFit':'BiasFit','NoRank':'NoRank','FlatFit':'FlatFit'}.get(label,'Joint')
            b,pp,f,g,rho,w,h=[config['training'][key]['parameters'][k]for k in names]
            flat=label in ('Isotropic','FlatFit')
            if (key,flat)not in cache:cache[(key,flat)]=field(e,e.sim(i,e.g,ALL),w,flat)
            tick=time.perf_counter()
            c=.5*(wide[seed]+null+sd)
            if label=='FixedReference':c=null+sd
            B=b+pp*(a-c)+f*a;amp=t.sigmoid(a*h)
            if label=='NoSeed':B.fill_(b);amp.fill_(.5)
            B[e.f==0]=-1000
            BB=cpu(B);aa=cpu(amp)
            mask,st=replay(seed,dst,12 if label=='Short'else 16,cache[(key,flat)],BB,aa,g,0. if label=='Instant'else rho,label!='NoClip')
            end=ms+1000*(time.perf_counter()-tick)
            outputs.setdefault(label,[]).append(np.packbits(mask))
            log.append(dict(scene=s,method=label,q=q,seed=seed,observed=bool(e.f[seed]),size=int(mask.sum()),prompt_ms=ms,query_ms=end,**st))
    assert sha(cpu(e.token))==e.lock['token']
    arrays={k:np.stack(v)for k,v in outputs.items()}
    if target=='dev':
        with np.load(L/f'bank/{s}.npz')as z:assert np.array_equal(arrays['NoMask'],z['V43Root'])
        assert np.array_equal(arrays['NoMask'],arrays['NoClip'])
    partial=path.with_suffix('.partial')
    with partial.open('wb')as out:np.savez_compressed(out,**arrays)
    save(L/f'metrics/locked/{target}/{s}.json',dict(scene=s,source=e.lock,build_seconds=build,weights=m,arrays={k:sha(v)for k,v in arrays.items()},events=log))
    partial.replace(path);print(s,target,len(seeds),flush=True)
if __name__=='__main__':
    t.cuda.set_per_process_memory_fraction(.28)
    k=sys.argv[1]
    if k=='train':
        for s in plan:fit_extra(s);t.cuda.empty_cache()
    else:
        with t.inference_mode():
            for s in (list(plan) if k=='extra'else SCENES):score(s,k);t.cuda.empty_cache()
