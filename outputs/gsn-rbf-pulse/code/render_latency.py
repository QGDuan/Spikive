"""Warm pick -> CPU decode -> full CUDA alpha-composited mask back in main memory."""
from score_rbf import *
from test_scene import timer
from bench import FastReadout, native
from collections import defaultdict
import random
@torch.no_grad()
def run(reps=7):
    driver=setup_device(); rng=random.Random(872)
    test=[z for z in cases(True) if z['click']==0]
    results=[]
    keys=['pulse','pulse_gate','rbf','focus','relay']
    fn=native()
    archive={k:{key(r):r for r in read(METRICS/f'scores_{k}.csv')} for k in keys}
    for sc in SCENES:
        p=RUN/'scenes'/sc;ren=Renderer(p);net=Suite(p,keys,fn)
        jobs=[z for z in test if z['scene']==sc]
        t=jobs[0]['src'];px=np.load(p/'obs'/f'pick{t}.npz')['ids']
        cases_gt=list(ground_truth(p,ren))
        for z in jobs:
            x,y=z['x'],z['y']
            def query(method):
                s=int(px[y,x]);basic=method if method!='pulse_gate' else 'pulse'
                ids=net.graphs[basic].click(s)[0]
                if method=='pulse_gate':ids=pick(ids,net.table.predict(s),net.pars['pulse'])[0]
                return ren.mask(t,ids)
            times=defaultdict(list);order=keys.copy()
            for repeat in range(-1,reps):
                rng.shuffle(order)
                for method in order:
                    out,timing=timer(lambda:query(method))
                    if repeat>=0:times[method].append(timing)
                    if repeat==-1:
                        ref=archive[method][key(dict(**z,method=method,view=t))]
                        assert score(out,cases_gt[z['idx']][-1][t][0])['iou']==float(ref['iou'])
            for method,v in times.items():
                wall,cpu,pc=np.median(v,0)
                results.append(dict(**z,method=method,wall_ms=wall,cpu_ms=cpu,cpu_pct=pc))
        print(sc,len(results),flush=True)
    save(METRICS/'render.csv',results);summary=[]
    for group in ['all','regular','scan24','scan97']:
        for k in keys:
            a=[z for z in results if z['method']==k and (group=='all' or (group=='regular' and z['scene'] in PAIRS) or z['scene']==group)]
            t=np.array([z['wall_ms'] for z in a])
            summary.append(dict(group=group,method=k,n=len(a),median=np.median(t),p95=np.percentile(t,95),mean=t.mean(),cpu_pct=np.median([z['cpu_pct'] for z in a]),cpu_ms=np.median([z['cpu_ms'] for z in a])))
    save(METRICS/'render_summary.csv',summary)
if __name__=='__main__':run()
