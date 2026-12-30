"""Raw squared distances with a same-camera null current at the synapse.
Each reference is a uniformly sampled encoder location in its own training photograph.
Thresholds change by input, never by scene name or target category.
"""
from sensor import *
t.backends.cuda.matmul.allow_tf32=False
op=C.CDLL(str(L/'code/current.so')).contacts35
op.argtypes=[p,p,ii,p,p,p,ii,p,p,ii,ii,p,p];op.restype=ii
class Contrast(Input):
 def __init__(self,s,tap):
    super().__init__(s)
    self.tap=tap
    if tap!='Fpn':self.lock['raw']=switch(self,tap)
    # Compute E[d²(a,X)] − E[d²(X,Y)]/2 via distances. No feature arrays overwritten or fitted.
    bg=[]
    for v in self.token.split(4096):
        r=t.cdist(v,v).square().mean(1)
        bg.append((r-.5*r.mean()).clamp_min(1e-8))
    self.diag=t.cat(bg).contiguous()
    self.lock.update(sensor=tap,diagonal=sha(cpu(self.diag)),token=sha(cpu(self.token)))
 def sim(self,i,j,split):
    i=i.contiguous().int();j=j.contiguous().int()
    dst=t.empty(j.shape,device='cuda',dtype=t.float32)
    err=op(self.token.data_ptr(),self.diag.data_ptr(),self.token.shape[1],self.obs.data_ptr(),self.f.data_ptr(),self.best[split].data_ptr(),split,i.data_ptr(),j.data_ptr(),j.numel()//i.numel(),j.numel(),dst.data_ptr(),t.cuda.current_stream().cuda_stream)
    assert not err
    return dst
def solve(e):
    d=trials(e);m=fit(d,'Joint')
    print(e.s,e.tap,round(m['accuracy'],3),np.round(list(m['parameters'].values()),3),flush=True)
    return m
def part(s,path,tap):
    start=time.perf_counter()
    e=Contrast(s,tap)
    info=solve(e)
    save(path,dict(scene=s,source=e.lock,tap=tap,fit=info,seconds=time.perf_counter()-start))
def candidate(e,info,outputs,rows,seeds):
    v=info['fit']['parameters']
    b,pp,f,g,rho,w,h=[v[key]for key in names]
    i,mean,mat,link=common(e)
    # Integrate independent physical rivals across successive spatial densities.
    raw=mat.clamp(-1,1)
    wide=raw[:,2:].mean(1)
    dst=cpu(e.g);weight=field(e,link,w)
    tap=e.tap
    for q,seed in enumerate(seeds):
        a,ms=prompt(e,i,seed)
        for title,c in [('All',mean),('Wide',wide),('Both',.5*(wide+wide[seed])),('Root',wide[seed]),('Span',raw[:,1:].mean(1)),('Dense',.5*(mean+mean[seed]))]:
            arm=tap+title
            B=b+pp*(a-c)+f*a;B[e.f==0]=-1000
            out,stat=replay(seed,dst,16,weight,cpu(B),cpu(t.sigmoid(a*h)),g,rho)
            outputs.setdefault(arm,[]).append(np.packbits(out))
            rows.append(dict(scene=e.s,method=arm,q=q,seed=seed,size=int(out.sum()),ms_prompt=ms,**stat))
def test(s,layers):
    seeds=read(L/'seeds.json')[s];outputs={};rows=[]
    for tap in layers:
        e=Contrast(s,tap)
        info=read(L/f'metrics/covfit/{s}_{tap}.json')
        assert e.lock==info['source']
        candidate(e,info,outputs,rows,seeds)
        assert sha(cpu(e.token))==e.lock['token']
    (L/'covariance').mkdir(exist_ok=True)
    np.savez_compressed(L/f'covariance/{s}.npz',**{k:np.stack(v)for k,v in outputs.items()})
    save(L/f'metrics/covspikes/{s}.json',rows)
    print(s,len(rows),flush=True)
if __name__=='__main__':
    t.cuda.set_per_process_memory_fraction(.28)
    taps=['Fpn','N43','V43','V33']
    if sys.argv[1]=='train':
        for s in SCENES:
            for x in taps:part(s,L/f'metrics/covfit/{s}_{x}.json',x)
            t.cuda.empty_cache()
    else:
        with t.inference_mode():
            for s in SCENES:test(s,taps);t.cuda.empty_cache()
