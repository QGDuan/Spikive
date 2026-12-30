"""Development diagnostics of seed-conditioned bias substitutions using separately trained V35 NoMask only."""
from io30 import *
from learn import names
def f1_cut(p):
    v=t.sort(p.flatten().clamp(0,1),descending=True).values
    return (v.cumsum(0)/(v.sum()+t.arange(1,len(v)+1,device=v.device))).max()
@t.inference_mode()
def trial(s,tag):
    tic=time.perf_counter()
    e=scene(s); m=read(V35/f'metrics/bankfit/{s}_V43.json'); assert e.lock==m['source']
    v=m['training']['Joint']['parameters']
    b,pp,f,g,rho,w,h=[v[k]for k in names]
    i,wide,null,sd,link=pair(e)
    dest=cpu(e.g);weights=field(e,link,w);direct=cpu(t.sigmoid(link*w))
    seeds=read(V35/'seeds.json')[s]
    out={};log=[]
    for seed in seeds:
        a,ms=prompt(e,i,seed)
        c=.5*(wide[seed]+null+sd)
        valid=e.obs[seed]>=0
        bank=e.tab[valid,e.obs[seed,valid]%4096,:]
        if not len(bank):bank=t.ones((1,1),device='cuda')
        cut=f1_cut(bank); sq=f1_cut(bank.relu().square()).sqrt()
        gcut=f1_cut(a)
        u=bank.mean()+bank.std(unbiased=False)
        stats=dict(seed=seed,base=float(c),null=float(null+sd),wide=float(wide[seed]),sd=float(sd),cut=float(cut),sq=float(sq),gcut=float(gcut),u=float(u))
        for label,r in {'Base':c,'Cut':cut,'CutNull':.5*(cut+null+sd),'CutSeed':.5*(cut+c),
           'GlobalCut':gcut,'Uncertainty':u,'Squared':sq,'Spread':c+.25*(wide-wide[seed]),'High':c+sd/2,'Low':c-sd/2,
           'Contrast':c+.5*(wide-wide[seed]).relu(),'Direct':c,'Emitter':c,'Voltage':c,'Consistent':c,'Mutual':c}.items():
            bias=b+pp*(a-r)+f*a
            bias[e.f==0]=-1000
            amp=t.sigmoid(h*(a-(r if label=='Emitter'else 0)))
            gain=g
            if label=='Voltage':gain*=1.25
            if label=='Consistent':
                zz=e.obs[seed].long()%4096
                common=(e.obs[seed]>=0)&(e.obs>=0)
                raw=e.tab[t.arange(15,device='cuda'),zz,e.obs%4096]
                sdv=(((raw-a[:,None]).square()*common).sum(1)/common.sum(1).clamp_min(1)).sqrt()
                bias-=.5*pp*sdv
            k=direct if label=='Direct' else (weights*direct if label=='Mutual' else weights)
            bits,st=replay(seed,dest,16,k,cpu(bias),cpu(amp),gain,rho)
            out.setdefault(label,[]).append(np.packbits(bits));stats[label]=int(bits.sum())
        log.append(stats)
    with np.load(V35/f'locked/{s}.npz') as z:assert np.array_equal(z['NoMask'],np.stack(out['Base']))
    path=U/'dev'/tag;path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/f'{s}.npz',**{k:np.stack(v)for k,v in out.items()});save(path/f'{s}.json',log)
    print(s,len(log),time.perf_counter()-tic,t.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
    gpu_setup()
    for s in SCENES:trial(s,'probe');t.cuda.empty_cache()
