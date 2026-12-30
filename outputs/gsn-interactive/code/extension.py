"""Follow-up threshold/synaptic/current ablation, separate from the locked run."""
from common import *
from ablate import adapt,sparse,prune,build
from test_scene import timer,save_mask,setup_device
import random
def extra(r,fn,folder):
    folder.mkdir(exist_ok=True)
    o=dict(np.load(r/'data/observations.npz'))
    labels=np.ascontiguousarray(o['labels'].T,'i4')
    conf=np.ascontiguousarray(o['conf'].T,'f4')
    stats={}
    for kind,name in [('ray','ray'),('knn','near')]:
        ev=Evidence(r/'data',kind);score=ev.score('votes')
        for cut in (.55,.65,.85):
            Graph.compile(gates(ev.net,score>=cut)).save(folder/f'{name}{round(cut*100)}.npz')
        net,ct=prune(fn,ev,labels,conf,score,.65)
        Graph.compile(net).save(folder/f'{name}_check65.npz')
        theta=adapt(ev,score)
        # A single reliable input can always fire. A single weak input cannot.
        # Weak currents receive between 0.375 and 0.50. Multiple independent predecessors required.
        for variant,decay,th in [('pulse',.85,theta),('instant',0.,theta),('persist',1.,theta),('common',.85,np.full_like(theta,.79))]:
            w=np.where(score>=.75,score+.14,np.where(score>=.55,.375+.625*(score-.55),0))
            model=sparse(ev,w,th,decay)
            model.save(folder/f'{name}_{variant}_snn.npz')
        stats[kind]=dict(check65=ct,strong=int((score>=.75).sum()),weak=int(((score>=.55)&(score<.75)).sum()))
    return stats
@torch.no_grad()
def run(base):
    driver=setup_device();fn=build()
    rows=[];meta={};rng=random.Random(72)
    for key,(src,tgt) in PAIRS.items():
        r=base/'scenes'/key;d=r/'extended'
        meta[key]=extra(r,fn,d)
        out=ROOT/'figures'/key
        nets={p.stem:engine(p) for p in sorted(d.glob('*.npz'))}
        ren=Renderer(r)
        pick=np.load(r/'obs'/f'pick{src}.npz')['ids']
        refs=second(r)
        methods=list(nets)
        for info,v,points in entries(r):
            idx=info['idx']
            for j,(x,y) in enumerate(points):
                result={k:[] for k in nets}
                def segment(k):
                    s=int(pick[y,x])
                    ids,t,reads=nets[k].click(s) if s>=0 else (np.empty(0,'i4'),[],0)
                    return ren.mask(src,ids),ids,t,reads,s
                for it in range(8 if j==0 else 1):
                    rng.shuffle(methods)
                    for k in methods:
                        (z,ids,t,reads,s),timing=timer(lambda:segment(k))
                        result[k].append(timing)
                for k in methods:
                    (z,ids,t,reads,s)=segment(k)
                    ms,cpu,pc=np.median(result[k][-7:],0)
                    alt=ren.mask(tgt,ids) if idx in refs or j==0 else None
                    if j==0:
                        save_mask(out/f'{idx}_{k}.png',z);save_mask(out/f'b{idx}_{k}.png',alt)
                    rows.append(dict(**info,click=j,method=k,x=x,y=y,seed=s,selected=len(ids),waves=len(t),reads=reads,ms=ms,cpu_ms=cpu,cpu_pct=pc,**score(z,v),cross=iou(alt,refs[idx]) if idx in refs else ''))
        print(key,{k:round(float(np.mean([a['iou'] for a in rows if a['method']==k and a['click']==0])),4) for k in methods})
        csvsave('extra.csv',rows)
        (ROOT/'metrics/extra.json').write_text(json.dumps(meta,indent=2))
        del nets,ren
if __name__=='__main__':run(Path(sys.argv[1]))
