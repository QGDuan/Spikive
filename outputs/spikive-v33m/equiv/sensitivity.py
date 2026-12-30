"""Local differential on fixed, permitted V33 prefixes. No training or masks, no change to routes."""
import numpy as np,json
from unroll import root,inputs,layer,meta,table
def stats():
    points=[];rows=[]
    for case in meta['cases']:
        parent=None;seed=case['seed']
        for level,args in inputs(seed):
            held=[]
            def check(M,b,truth,G):
                h=1e-5
                def f(shift):return b+G*(M+shift)/(1+M+shift)
                numerical=(f(h)-f(-h))/(2*h)
                ratio=G/(1+M)**2
                held.append(np.stack([M,ratio,np.abs(ratio-numerical)],1))
            state=layer(*args,parent,'layer64',check);parent=state[0]
            a=np.concatenate(held)
            assert len(a)==state[-1]['tested'] and a[:,2].max()<1e-8
            points.append(a)
            rows.append(dict(seed=seed,level=level,n=len(a),median_charge=float(np.median(a[:,0])),
              median_slope=float(np.median(a[:,1])),fraction_below_tenth=float(np.mean(a[:,1]<.1)),error=float(a[:,2].max())))
    a=np.concatenate(points)
    d=dict(scope='V33 permitted arrivals on all six training anchors and three levels. No classification targets.',
        n=len(a),median_charge=float(np.median(a[:,0])),median_slope=float(np.median(a[:,1])),
        slope_percentiles=[float(np.percentile(a[:,1],k))for k in (10,50,90)],
        below_tenth=int(np.sum(a[:,1]<.1)),fraction_below_tenth=float(np.mean(a[:,1]<.1)),error=float(a[:,2].max()))
    table(rows,'slope.csv')
    print(d)
    (root/'slope.json').write_text(json.dumps(d,indent=1)+'\n')
if __name__=='__main__': stats()

