"""Same SW/B field and S decision, with a separate trained, prefix-only time policy."""
from stop import *
import importlib.util
spec=importlib.util.spec_from_file_location("pre33",T33/"code/predict.py")
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
def check():
    d=T33/'clock'
    meta=dict(head='V33T',parent=hd(T33/'supplement/lock.json'),wb=hd(T33/'lock.json'),panel=hd(T33/'timejudge/lock.json'),
        files={k:hd(T33/k)for k in ['clock/rates.py','clock/stop.py','clock/stop.json','clock/cv.json','clock/blind.py','code/predict.py','code/ranked.py']},
        data={p.stem:hd(p)for p in sorted((d/'data').glob('*.npz'))})
    path=d/'lock.json'
    if path.exists():assert read(path)==meta
    else:save(path,meta)
    print(hd(path),flush=True)
@t.inference_mode()
def run():
    policy=Policy(read(T33/'clock/stop.json'))
    seeds=read(T33/'timejudge/new-seeds.json')
    for s,ii in seeds.items():
        z=T33/f'clock/blind/{s}.npz'
        if z.exists():continue
        cfg=read(T33/f'runtime/{s}.json')
        model=Ranked(s,cfg);n=model.n
        rows=[];data=defaultdict(list);reach=defaultdict(list)
        for q,i in enumerate(ii):
            tic=now();state=model.respond3(i,'V33');h,d,x=state
            pri=now()-tic
            a=now();orig=model.choose(i,'V33',state,report=False)
            helper.store(orig,'V33',q,i,n,rows,data,reach,now()-a+pri)
            a=now();k,scores=model.score33.choose(x,gains(model.ctx,d,h,i))
            out=model.choose(i,'V33',state,names[k],'if',False)
            hi=out['hierarchy'];hi.update(requested='score',automatic=names[k],margin=float(scores[2]-max(scores[:2])),scores=scores)
            for key in ['gain','inner','intermediate','outer','breadth']:hi.pop(key)
            elapsed=now()-a+pri
            helper.store(out,'V33S',q,i,n,rows,data,reach,elapsed)
            a=now();obs=situation(model.ctx,d,i)
            trace=series(k,out,obs,d,sensory(d,i))
            stop_at,potential=policy.decision(trace)
            assert policy.decision(trace[:stop_at+1])[0]==stop_at
            dt=now()-a+elapsed
            end=int(np.searchsorted(out['ticks'],stop_at,side='right'))
            # Per-source positive support only. A newly emitted last tick does not send until t+1.
            pre=out['ids'][out['ticks']<stop_at]
            w=model.weights['V33'][pre];g=model.dst[pre]
            seen=np.zeros(n,'u1');seen[i]=1
            amp=cpu(t.sigmoid(model.models['V33']['emit']*d['x'][gpu(pre)]))
            seen[g[(w>0)&(amp[:,None]>0)]]=1
            assert not (seen&~out['seen']).any()
            zt=dict(out,seen=seen,**{name:out[name][:end]for name in ('ids','ticks','needs')})
            zt['hierarchy']=dict(hi,cutoff=int(stop_at),original_last=int(out['ticks'][-1]),original_n=len(out['ids']),halt_margin=potential)
            helper.store(zt,'V33T',q,i,n,rows,data,reach,dt)
        assert sha(cpu(model.e.token))==cfg['source']['token']
        save(z.with_suffix('.json'),dict(scene=s,n=n,source=cfg['source'],methods=list(data),events=rows))
        for path,values in [(z.with_suffix('.reach.npz'),reach),(z,data)]:
            with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**{k:np.stack(v)for k,v in values.items()})
            path.with_suffix('.tmp').replace(path)
        print(s,len(ii),flush=True)
        del model;helper.drop()
if __name__=='__main__':
    sys.addaudithook(helper.guard);check();setup()
    if 'seal'not in sys.argv:run()

