"""Address, scale-bank and alternative-candidate W14 training, using only the one scene's own SAM2."""
from pathlib import Path
import sys,os,time,json,hashlib,concurrent.futures
U=Path(__file__).resolve().parents[1];B=U/'w14'
sys.path.insert(0,str(B/'recipe'))
from spatial12 import plan
def rgb(s):
    import reconstruct as r
    root=B/'rgb'/s/'images_undistorted';root.mkdir(parents=True,exist_ok=True)
    p,c=r.read_plan(s[2:]);a=r.calibrated(s[2:],c,p,plan[s]['train'])
    for i,(img,_,_)in a.items():
        path=root/f'{i}.png'
        if not path.exists():r.Image.fromarray(img).save(path,compress_level=1)
    print('RGB',s,len(a),flush=True)
def partitions(s):
    from spatial12 import work
    from groups12 import run
    work((s,['sam2']))
    run((s,'sam2','spatial'))
    if all((B/f'stim/sam2/{s}/{v}.npz').exists()for v in plan[s]['train']):run((s,'sam2','native'))
def gpu(mode):
    import torch
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.18)
    import ensembles12 as e,fit12 as f,syn12 as n,groups12 as g,fusion12 as h,release_fit12 as l
    for s in plan:
        t='sam2';tag=s+'_sam2'
        def ready(k):return (B/f'learn/{k}/{tag}.json').exists()
        if mode=='base':
            while not all((B/f'stim3/{t}/{s}/{v}.npz').exists()for v in plan[s]['train']):time.sleep(1.)
            e.multi=False;e.compress(s,t)
            if not ready('contrast'):n.train(s,t,['assoc','contrast'])
            e.multi=True;e.compress(s,t)
        elif mode=='linked':
            while not ready('hlarge')or not ready('link24')or not ready('contrast')or not(B/f'spatial/{tag}.npz').exists():time.sleep(1.)
            g.run((s,t,'native'))
            f.training(s,t,'spatial');f.training(s,t,'native')
            if not ready('vote'):h.calc(s,t,['vote'])
            if not ready('linked'):l.fit_one(s,t,'linked')
            assert ready('linked')
        print(mode,s,flush=True)
        torch.cuda.empty_cache()
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='rgb':
        for s in plan:rgb(s)
    elif mode=='spatial':
        with concurrent.futures.ProcessPoolExecutor(3)as x:list(x.map(partitions,plan))
    else:gpu(mode)
