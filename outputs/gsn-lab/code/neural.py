"""Small supervised gate. Fixed hand gate remains available as an ablation.
Logistic loss weighted by absolute IoU delta. Scene-group holdout. Each gate
combines evidence from the same two candidates; no manual area input."""
from learn_gate import load,x,N,fit,ROOT
from context import choose
from scipy.special import expit
from pathlib import Path
import json,numpy as np
def train():
    src=load('benchmark.csv')
    key=lambda r:(r['scene'],r['idx'],r['click'])
    paired={key(r):r for r in src if r['method']=='global' and r['direction']=='A'}
    results={}
    for topo in ['pulse','near']:
        rows=[r for r in src if r['method']==topo and r['direction']=='A']
        X=np.array([x(r) for r in rows]);L=np.array([float(r['iou']) for r in rows]);G=np.array([float(paired[key(r)]['iou']) for r in rows])
        groups=np.array(['room' if r['scene']=='lounge' else r['scene'] for r in rows])
        results[topo]={}
        for group in [*np.unique(groups),'full']:
            m=groups!=group
            w,b=fit(X[m],G[m]-L[m])
            results[topo][group]=dict(W=w.tolist(),B=b,train=int(m.sum()))
    (ROOT/'metrics/gates.json').write_text(json.dumps(results,indent=2))
    return results
def weights(models,topo,name):
    z=models[topo].get('room' if name=='lounge' else name,models[topo]['full'])
    return np.array(z['W']),z['B']
def pick(local,gg,p):
    rule,stats=choose(local,*gg)
    a,b,c,v,u=[stats[key] for key in ['local','global_n','inside','views','mean']]
    n=len(gg[0])
    W,B=p
    inputs=[np.log((a+1)/n),np.log((b+1)/n),float(a==1),c/max(1,a),c/max(1,b),v/15,u,abs(np.log((b+1)/(a+1)))]
    z=float(expit(np.dot(W,inputs)+B))
    tag=stats['gate']
    if v<3 or (b>3*a and 16*b>n) or (a==1 and u<.75):
        if z>=.5 and v>=3:tag='guard'
    elif z>=.5 and tag=='local':
        tag='learn';rule=np.flatnonzero(gg[0]).astype('i4')
    stats.update(gate=tag,prob=z)
    return rule,stats
if __name__=='__main__':train()
