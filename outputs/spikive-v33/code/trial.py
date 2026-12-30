"""Historical development only. Pulse cascades and activations separated from evaluation."""
from brain import *
from collections import defaultdict
import gc
U=T.parent/'spikive-v32'
def evidence(c,seed,d,a,p):
    rows=a['ids'];r=gpu(rows);fine=gpu(p['ids'])
    notin=t.ones(c.e.n,dtype=t.bool,device='cuda');notin[fine]=False
    outside=r[notin[r]]
    tail=gpu(rows[a['ticks']>p['ticks'][-1]])
    trace={'whole':len(rows),'part':len(fine),'tp':int(p['ticks'][-1]),'tw':int(a['ticks'][-1]),'n':c.e.n}
    keys=['c','z','span','alt']
    for name in keys:trace[name]=float(d[name])
    trace.update(dict(zip(LAWS,cpu(d['angles']/c.sd).astype(float))))
    for k,idx in [('out',outside),('all',r),('part',fine),('tail',tail)]:
        idx=idx[d['known'][idx]]
        if not len(idx):continue
        x=d['x'][idx]
        names=['margin','raw','paired','debt','local','stable']
        stats=t.stack([(x-d['alt'])/c.sd,(x-d['c'])/c.sd,d['cross'][idx],d['debt'][idx],d['near'][idx],(x+d['near'][idx]-d['alt'])/c.sd],1)
        for nm,val in zip(names,cpu(stats.mean(0))):trace[k+'_'+nm]=float(val)
    return trace
@t.inference_mode()
def run(tag,scenes):
 dest=T/tag/'old';dest.mkdir(exist_ok=True)
 for s in scenes:
    f=dest/f'{s}.npz'
    if f.exists():continue
    q=T/tag/'models'/f'{s}.json';deadline=time.monotonic()+240
    while not q.exists()and time.monotonic()<deadline:time.sleep(.7)
    cfg=read(q);net=Dual(s,cfg)
    seedlist=read(V/'judge/new-seeds.json')[s]
    if s=='d_kitchen':seedlist+=[39630,174137,199687]
    pred=defaultdict(list);measure=[]
    for i,seed in enumerate(seedlist):
        d=net.ctx.query(seed)
        for name in net.models:
            whole,part,_=net.pair(seed,name,d)
            pred[name+'_part'].append(pack(part['ids'],net.n))
            pred[name+'_whole'].append(pack(whole['ids'],net.n))
            measure.append(dict(scene=s,i=i,seed=seed,mode=name,**evidence(net.ctx,seed,d,whole,part)))
    with np.load(U/f'reserveC/old/{s}.npz')as nc:
        pred['V32C']=nc['radius_radius'];pred['V31C']=nc['V31C']
    data={k:np.stack(x)for k,x in pred.items()}
    save(f.with_suffix('.json'),measure)
    tmp=f.with_suffix('.partial')
    with tmp.open('wb')as z:np.savez_compressed(z,**data)
    tmp.replace(f)
    print(s,len(measure),flush=True)
    del net;gc.collect();t.cuda.empty_cache()
if __name__=='__main__':setup();run(sys.argv[1],sys.argv[2:]or all_scenes)

