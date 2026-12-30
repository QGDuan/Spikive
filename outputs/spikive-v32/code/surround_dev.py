"""Report old single clicks separately from the untouched V32 panel. Predictions before projection."""
from surround import *
import gc
@t.inference_mode()
def run(stage,scenes):
 out=T/stage/'old';out.mkdir(exist_ok=True)
 for s in scenes:
    f=out/f'{s}.npz'
    if f.exists():continue
    path=T/stage/f'models/{s}.json'
    deadline=time.monotonic()+180.
    while not path.exists():
        if time.monotonic()>deadline:raise RuntimeError(s)
        time.sleep(.7)
    cfg=read(path)
    models=cfg['models']
    cfg['models']={'V32':next(iter(models.values())),**models}
    field=RModel(s,cfg)
    ss=read(V/'judge/new-seeds.json')[s]
    rows=[];data={}
    for mode,m in models.items():
        preds=[]
        for i,seed in enumerate(ss):
            a=field.one(seed,mode,False)
            preds.append(pack(a['ids'],field.n))
            rows.append(dict(scene=s,i=i,mode=mode,n=len(a['ids']),touch=int(a['seen'].sum()),first=int((a['ticks']==1).sum()),
                  sha=sha(a['ids']),total=int(a['events']),mean_tick=float(a['ticks'].mean())))
        data[mode]=np.stack(preds)
    with np.load(V/f'calibration/new/{s}.npz')as v:data['V31C']=v['Conditional']
    save(f.with_suffix('.json'),rows)
    temp=f.with_suffix('.part')
    with temp.open('wb')as g:np.savez_compressed(g,**data)
    temp.replace(f);print(s,len(ss),{k:int(np.unpackbits(v[1 if len(v)>1 else 0]).sum())for k,v in data.items()},flush=True)
    del field;gc.collect();t.cuda.empty_cache()
if __name__=='__main__':
 setup();run(sys.argv[1],sys.argv[2:]or all_scenes)

