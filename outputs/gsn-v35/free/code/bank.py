"""Joint training with calibrated, continuous response to physical encoder stimuli.
Never run SAM2's prompt stack. Temporarily materialize only scalar synapse values."""
from response import *
rb=C.CDLL(str(L/'code/contact_bank.so')).rawbank
rb.argtypes=[p,p,ii,p,p,ii,ii,p,p,p];rb.restype=ii
class Current(Contrast):
 def __init__(self,s,tap='V43',power=2.):
    super().__init__(s,tap)
    self.power=power
    self.tab=t.empty((15,4096,4096),device='cuda')
    for k in range(15):
        z=rawmatch(self,4096*k)
        y=z.relu().pow(power) if power>0 else z.pow(3)
        p=unit(y-y.mean(1,keepdim=True))
        self.tab[k]=p@p.T
    self.lock.update(power=power)
 def sim(self,i,j,split):
    i=i.contiguous().int();j=j.contiguous().int()
    # Native comparison when not simultaneously visible. No imputation for completely unobserved rows.
    ans=super().sim(i,j,split)
    err=rb(self.obs.data_ptr(),self.f.data_ptr(),split,i.data_ptr(),j.data_ptr(),j.numel()//i.numel(),j.numel(),self.tab.data_ptr(),ans.data_ptr(),t.cuda.current_stream().cuda_stream)
    assert not err
    return ans
def one(s,tap):
    e=Current(s,tap)
    start=time.perf_counter()
    d=trials(e);ans={}
    for name in ['Joint','NoRank','InstantFit','BiasFit','FlatFit']:
        ans[name]=fit(d,name)
    save(L/f'metrics/bankfit/{s}_{tap}.json',dict(source=e.lock,seconds=time.perf_counter()-start,training=ans))
    print(s,tap,np.round(list(ans['Joint']['parameters'].values()),3),flush=True)
def test(s,taps):
    outputs={};rows=[]
    for tap in taps:
        e=Current(s,tap);cfg=read(L/f'metrics/bankfit/{s}_{tap}.json')
        assert cfg['source']==e.lock
        full=cfg['training'];v=full['Joint']['parameters']
        i,mean,raw,wide,dst,weight,null,sd=response(e,dict(fit=full['Joint']))
        cache={}
        seeds=read(L/'seeds.json')[s]
        for q,seed in enumerate(seeds):
            a,ms=prompt(e,i,seed)
            r=.5*(wide+wide[seed])
            for label in (['Reg','Root','Mean','Std','Wide','Local','Coarse','FlatFit','Instant','InstantFit','BiasFit','NoRank','NoClip','NoSeed','NoSH'] if tap=='V43'else ['Reg','Root','Wide','Std']):
                tag=tap+label;model=label if label in full else 'Joint'
                b,pp,f,g,rho,w,h=[full[model]['parameters'][k]for k in names]
                c={'Mean':mean,'Root':(wide[seed]+null+sd)*.5,'Std':null+sd,'Wide':r,'Coarse':(r+null)*.5}.get(label,(r+null+sd)*.5)
                B=b+pp*(a-c)+f*a
                if label=='NoSeed':B=t.full_like(B,b)
                B[e.f==0]=-1000.
                if label=='Instant':rho=0
                key=(w,label in ('NoSH','FlatFit'))
                if key not in cache:cache[key]=field(e,e.sim(i,e.g,ALL),*key)
                amp=t.sigmoid(a*h)
                if label=='NoSeed':amp.fill_(.5)
                out,st=replay(seed,dst,12 if label=='Local'else 16,cache[key],cpu(B),cpu(amp),g,rho,label!='NoClip')
                rows.append(dict(scene=s,q=q,seed=seed,method=tag,ms_prompt=ms,size=int(out.sum()),**st))
                outputs.setdefault(tag,[]).append(np.packbits(out))
        assert sha(cpu(e.token))==e.lock['token']
        del e
    ans={k:np.stack(v)for k,v in outputs.items()}
    assert np.array_equal(ans['V43Reg'],ans['V43NoClip'])
    (L/'bank').mkdir(exist_ok=True)
    np.savez_compressed(L/f'bank/{s}.npz',**ans);save(L/f'metrics/bankspikes/{s}.json',rows)
    print(s,len(rows),flush=True)
if __name__=='__main__':
    t.cuda.set_per_process_memory_fraction(.33)
    taps=['V43','Fpn','N43','V33']
    if sys.argv[1]=='train':
        for s in SCENES:
            for tap in taps:one(s,tap)
            t.cuda.empty_cache()
    else:
        with t.inference_mode():
            for s in SCENES:test(s,taps);t.cuda.empty_cache()
