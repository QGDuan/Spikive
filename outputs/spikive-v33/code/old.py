"""Previous prompts only. Predictions are serialized before images or evaluation references are opened."""
from sense import *
import gc
U=T.parent/'spikive-v32'
@t.inference_mode()
def run(tag,scenes):
 dest=T/tag/'old';dest.mkdir(exist_ok=True)
 for s in scenes:
    f=dest/f'{s}.npz'
    if f.exists():continue
    q=T/tag/'models'/f'{s}.json';deadline=time.monotonic()+420
    while not q.exists()and time.monotonic()<deadline:time.sleep(.7)
    cfg=read(q);net=Three(s,cfg)
    seedlist=read(V/'judge/new-seeds.json')[s]
    if s=='d_kitchen':seedlist+=[39630,174137,199687]
    pred=defaultdict(list);measure=[]
    for i,seed in enumerate(seedlist):
        d=net.ctx.query(seed);bank=rowbank(net.ctx,d,seed);situ=situation(net.ctx,d,seed)
        for name in net.models:
            heads,_=net.branches(seed,name,d)
            for k,o in zip(names,heads):pred[name+'_'+k].append(pack(o['ids'],net.n))
            measure.append(dict(scene=s,i=i,seed=seed,mode=name,**describe(net.ctx,seed,d,heads,bank,situ)))
    with np.load(U/f'reserveC/old/{s}.npz')as nc:
        pred['V32C']=nc['radius_radius'];pred['V31C']=nc['V31C']
    data={k:np.stack(x)for k,x in pred.items()}
    save(f.with_suffix('.json'),measure)
    tmp=f.with_suffix('.partial')
    with tmp.open('wb')as z:np.savez_compressed(z,**data)
    tmp.replace(f);print(s,len(measure),flush=True)
    del net;gc.collect();t.cuda.empty_cache()
if __name__=='__main__':setup();run(sys.argv[1],sys.argv[2:]or all_scenes)

