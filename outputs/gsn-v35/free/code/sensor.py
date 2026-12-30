"""Ablate native encoder taps. Each tap refits W, B, gain and rho from scratch on disjoint train cameras."""
from predict import *
from learn import fit,trials
layers=[a+str(k)for k in (23,33,43)for a in 'NQKV']
def switch(e,layer):
    with np.load(D/f'optics/map/{e.s}_sam2.npz')as m:vs=m['views']
    table=[];hashes={}
    for v in vs:
        a=np.load(Y/f'layers/{e.s}/{layer}_{v}.npy',allow_pickle=False)
        info=read(L/f'metrics/layers/{e.s}_{v}.json')
        assert info['fpn']==e.lock['tokens'][str(v)] and info['sha'][layer]==sha(a)
        hashes[str(v)]=sha(a);table.append(a.reshape(4096,576))
    e.token=gpu(np.concatenate(table))
    assert not e.token.requires_grad
    rng=np.random.default_rng(3500)
    for k in [A,H,ALL]:
        z=e.dist(e.q,e.q[gpu(rng.permutation(len(e.q)))],k)
        e.null[k]=float(z[z>0].double().square().mean())
    return hashes
def one(s):
    e=Input(s)
    for layer in layers:
        path=L/f'metrics/sensor/{s}_{layer}.json'
        if path.exists():continue
        frozen=switch(e,layer);start=time.perf_counter()
        d=trials(e);v=fit(d,'Joint')
        save(path,dict(scene=s,sensor=layer,weights=v,source=e.lock,raw=frozen,seconds=time.perf_counter()-start))
        print(s,layer,v['train'],round(v['accuracy'],3),np.round(list(v['parameters'].values()),2),flush=True)
def test(s):
    rows=[];e=Input(s);dst=cpu(e.g)
    seeds=read(L/'seeds.json')[s];outputs={}
    for layer in layers:
        inp=read(L/f'metrics/sensor/{s}_{layer}.json')
        hashes=switch(e,layer)
        assert inp['raw']==hashes and inp['source']==e.lock
        v=inp['weights']['parameters']
        b,pp,f,g,rho,w,h=[v[key]for key in names]
        i,mean,mat,link=common(e)
        weights=field(e,link,w)
        for q,seed in enumerate(seeds):
            a,ms=prompt(e,i,seed)
            for suffix,c in [('Five',mean),('Three',mat[:,2:].mean(1))]:
                arm=layer+suffix
                B=b+pp*(a-c)+f*a;B[e.f==0]=-1000
                out,stat=replay(seed,dst,16,weights,cpu(B),cpu(t.sigmoid(a*h)),g,rho)
                outputs.setdefault(arm,[]).append(np.packbits(out))
                rows.append(dict(scene=s,method=arm,q=q,seed=seed,size=int(out.sum()),ms_prompt=ms,**stat))
    (L/'taps').mkdir(exist_ok=True)
    np.savez_compressed(L/f'taps/{s}.npz',**{k:np.stack(v)for k,v in outputs.items()})
    save(L/f'metrics/tapspikes/{s}.json',rows)
    print(s,len(outputs),flush=True)
if __name__=='__main__':
    t.cuda.set_per_process_memory_fraction(.27)
    if sys.argv[1]=='train':
        for s in SCENES:one(s);t.cuda.empty_cache()
    else:
        with t.inference_mode():
            for s in SCENES:test(s);t.cuda.empty_cache()
