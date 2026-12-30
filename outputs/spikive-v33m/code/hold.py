"""Frozen readout counterfactuals. No optimization, reference images, inference masks or test scores."""
from chan_infer import *
@t.inference_mode()
def process(s):
 tic=now();t.cuda.reset_peak_memory_stats()
 f=Model(s);f.ctx.__class__=Tuned
 keys,F=banks(f,s)
 for name in keys:f.prepare(name)
 tok=f.e.token.view(15,4096,576)
 stats=tok,tok.mean(1),tok.square().mean(1)
 t.cuda.synchronize();init=now()-tic
 for b,link in panels.items():
    path=M/f'locklevel/{b}/{s}.npz'
    if path.exists():continue
    path.parent.mkdir(exist_ok=True,parents=True)
    seeds=verify(SRC/link/'new-seeds.json',read(M/'lock.json')['panels'][b])[s]
    original={(v['method'],v['q']):v for v in read(M/f'predictions/{b}/{s}.json')['events']}
    previous={(v['method'],v['q']):v for v in read(M/f'chpred/{b}/{s}.json')['events']}
    ev=[];arrays=defaultdict(list)
    for q,i in enumerate(seeds):
        start=now();d=f.ctx.query(i);t.cuda.synchronize();query=now()-start
        t0=now();extra=linear(f.e,i,F,stats);t.cuda.synchronize();elapsed=now()-t0
        if q==0:check=proof(f,F,i,extra)
        for j,k in enumerate(keys):
            if k not in ('UC576','TC576'):continue
            start=now();d['term']=extra[:,j]
            heads,_=f.branches(i,k,d)
            if len(heads[0]['ids'])>len(heads[2]['ids']):raise RuntimeError
            state=heads,d,describe(f.ctx,i,d,heads)
            ref=original[('V33Mid' if k.startswith('U')else 'V33Top',q)]
            pv=previous[k,q]
            assert ref['seed']==i==pv['seed']
            auto=f.decide(i,k,state)
            assert sha(auto['ids'])==pv['sha'] and auto['hierarchy']==pv['hierarchy']
            prior=ref['hierarchy']['automatic']
            for add,level in [('Mid','middle'),('Hold',prior)]:
                o=f.decide(i,k,state,level=level)
                assert o['hierarchy']['selected']==level
                ms=now()-start+query+elapsed;ids=o['ids'];bits=packed(ids,f.n);arrays[k+add].append(bits)
                ev.append(dict(method=k+add,q=q,seed=i,n=len(ids),sha=sha(ids),member=sha(bits),ms=ms,propagate_ms=o['propagate_ms'],depth=int(o['ticks'][-1]),touch=int(o['seen'].sum()),events=o['events'],blocked=int(o['block'].sum()),cross=int(o['needs'].sum()),hierarchy=o['hierarchy'],all12_ms=elapsed))
    assert sha(cpu(f.e.token))==f.e.lock['token']
    assert len(arrays)==4 and len(ev)==4*len(seeds)
    dump(path.with_suffix('.json'),dict(scene=s,n=f.n,events=ev,methods=list(arrays),proof=check,source=f.e.lock,init_ms=init,MiB=t.cuda.max_memory_reserved()//2**20))
    with path.with_suffix('.npztmp').open('wb')as z:np.savez_compressed(z,**{k:np.stack(v) for k,v in arrays.items()})
    path.with_suffix('.npztmp').replace(path)
 print(s,round(now()-tic),check,t.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
 setup()
 for s in SC[int(sys.argv[1])::int(sys.argv[2])]:process(s);gc.collect();t.cuda.empty_cache()
