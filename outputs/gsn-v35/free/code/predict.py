"""No evaluation data except a scene-local Gaussian seed index. Every firing order uses synchronous ticks."""
from learn import *
pulse=C.CDLL(str(L/'code/event.so')).pulse
pulse.argtypes=4*[ii]+4*[p]+2*[C.c_float]+2*[ii]+2*[p];pulse.restype=None
def ptr(a):
    assert a.flags.c_contiguous
    return a.ctypes.data
def replay(seed,dst,k,weights,b,amp,gain,rho,upper=True,readout=False):
    n=len(dst);fire=np.zeros(n,'u1');stat=np.zeros(6,'i4')
    tic=time.perf_counter()
    pulse(n,dst.shape[1],k,seed,*map(ptr,(dst,weights,b,amp)),gain,rho,int(upper),int(readout),ptr(fire),ptr(stat))
    return fire,dict(ms=1000*(time.perf_counter()-tic),**dict(zip(('ticks','blocked','history','seen','terminal','sent'),stat.tolist())))
def field(e,sim,w,flat=False):
    support=t.sigmoid(sim*w)
    if flat:return cpu(support.mean(1,keepdim=True).expand(-1,16).contiguous())
    weight=t.empty_like(sim)
    for idx in t.arange(e.n,device='cuda').split(32768):
        weight[idx]=t.bmm(projection(e.x,e.g,idx),support[idx,:,None]).squeeze(-1)
    return cpu(weight)
def common(e):
    i=t.arange(e.n,device='cuda',dtype=t.int32)
    rival=gpu(np.load(D/f'graph/{e.s}_sam2_rivals.npy'))
    mat=e.sim(i,rival,ALL)
    mean=t.where(mat>-2,mat,0).sum(1)/(mat>-2).sum(1).clamp_min(1)
    return i,mean,mat,e.sim(i,e.g,ALL)
def prompt(e,i,seed):
    t.cuda.synchronize();tic=time.perf_counter()
    a=e.sim(i,i.new_full(i.shape,seed),ALL)
    t.cuda.synchronize()
    return a,1000*(time.perf_counter()-tic)
def run(s):
    tic=time.perf_counter()
    e=Input(s);m=read(L/f'metrics/fit/{s}.json')
    assert m['source']==e.lock
    dst=cpu(e.g);i,mean,mat,link=common(e)
    pars=m['training']
    # Provisional engineering comparisons. No access to masks, verification cameras, or object sizes.
    seeds=read(L/'seeds.json')[s];outputs={};measures=[]
    memo={}
    for q,seed in enumerate(seeds):
        a,ms=prompt(e,i,seed)
        for arm in ['Joint','NoRank','BiasFit','FlatFit','InstantFit','Instant','Local12','MeanBoth','Wide','Spatial','Peak','RawVote','NoClip','NoSeed']:
            v=pars[arm if arm in pars else 'Joint']['parameters']
            b,pp,f,g,rho,w,h=[v[key]for key in names]
            if arm=='Instant':rho=0.
            if arm=='NoSeed':pp=f=0.
            if arm=='MeanBoth':c=.5*(mean+mean[seed])
            elif arm=='Peak':c=mean[seed]
            elif arm=='Wide':c=mat[:,2:].mean(1)
            elif arm=='Spatial':c=mat[:,1:].mean(1)
            else:c=mean
            u=a-c
            if arm=='RawVote':u=t.tanh(.5*pp*u)
            B=b+pp*u+f*a
            B[e.f==0]=-1.e3
            tok=arm if arm in pars else 'Joint'
            if tok not in memo:memo[tok]=field(e,link,w,arm=='FlatFit')
            amp=cpu(t.sigmoid(a*h));BB=cpu(B)
            out,stat=replay(seed,dst,12 if arm=='Local12' else 16,memo[tok],BB,amp,g,rho,arm!='NoClip')
            assert out[seed] and stat['seen']>=int(out.sum())
            outputs.setdefault(arm,[]).append(np.packbits(out))
            measures.append(dict(q=q,scene=s,method=arm,seed=int(seed),size=int(out.sum()),ms_prompt=ms,possible=int((B+g>=0).sum()),**stat))
    arrays={a:np.stack(v)for a,v in outputs.items()}
    assert np.array_equal(arrays['Joint'],arrays['NoClip'])
    np.savez_compressed(L/f'predictions/{s}.npz',**arrays)
    save(L/f'metrics/spikes/{s}.json',measures)
    print(s,len(seeds),'time',round(time.perf_counter()-tic,2),'joint',[(r['size'],r['history'])for r in measures if r['method']=='Joint'],flush=True)
if __name__=='__main__':
    t.cuda.set_per_process_memory_fraction(.20)
    with t.inference_mode():
        for s in sys.argv[1:]or SCENES:run(s);t.cuda.empty_cache()
