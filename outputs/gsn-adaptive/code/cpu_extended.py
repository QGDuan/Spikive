"""Single logical CPU, randomized order. No rasterization, allocation of returned IDs included."""
import os,sys,time,random,json
from temporal_benchmark import timed,fnv,read,write
from temporal import ROOT,SCENES
import numpy as np
from eval_extended import networks
import gc
M=ROOT/'metrics'
def one(a,s,rows):
    net,refs=networks(s,a,False); relay=refs['relay']
    keys=('scene','direction','idx','click','src','x','y','seed','name','size','env','step','n_gs')
    valid=[z for z in rows if int(z['seed'])>=0]
    samples=timed(net,relay,valid,13,random.Random(78))
    cfg=json.loads((ROOT/'models'/(s+('' if a=='old' else '_'+a)+'_temporal.json')).read_text())
    probes=set(np.random.default_rng(cfg['probe_seed']).choice(net.n,cfg['probes']+cfg['validation_probes'],replace=False)[:cfg['probes']].tolist())
    out=[]
    for z,res in zip(valid,samples):
        seed=int(z['seed'])
        for k,stats in sorted(res.items()):
            ids,ends,edges=net.click(seed,k if k!='relay' else 'same')
            if k=='relay':ids,ends,edges=relay.click(seed)
            if k in ['same','relay']:assert int(z['hash'])==fnv(ids) and int(z['n'])==len(ids)
            cpu_ms,ms=np.median(stats,axis=0)
            out.append(dict(**{f:z[f] for f in keys},arm=a,method=k,n=len(ids),reads=edges,hash=fnv(ids),ms=ms,cpu_ms=cpu_ms,cpu_pct=cpu_ms/ms*100,train_emitter=int(seed in probes),reps=13,**net.trace()))
    write('cpu_'+a+'_'+s+'.csv',out)
    print(a,s,len(rows),len(valid),'ok',flush=True)
if __name__=='__main__':
    cpu=14 if 14 in os.sched_getaffinity(0) else min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu})
    pending=[(a,s) for a in ['old','control','guided'] for s in SCENES]
    while pending:
        for a,s in list(pending):
            f=M/f'results_{a}_{s}.csv'
            if not f.exists() or time.time()-f.stat().st_mtime<1:continue
            dt=read(f)
            rows=[z for z in dt if z['method']=='same' and z['source']=='True']
            if len({z["method"]for z in dt})<11:continue
            if not (M/f'cpu_{a}_{s}.csv').exists():one(a,s,rows);gc.collect()
            pending.remove((a,s))
        if pending:time.sleep(3)
