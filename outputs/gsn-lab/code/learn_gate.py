"""A single learned neuron. Group both Room clips together. Never read
the click, label, identity or scene name as model inputs."""
from pathlib import Path
import csv, numpy as np,json
from scipy.optimize import minimize
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[1]
N={k:v['n'] for k,v in json.loads((ROOT/'tokens/manifest.json').read_text()).items()}
def load(path):
    with open(ROOT/'metrics'/path,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def x(r):
    l,g,c,v,u=map(float,[r[k] for k in ['local','global_n','inside','views','mean']])
    n=N[r['scene']]
    return [np.log((l+1)/n),np.log((g+1)/n),float(l==1),c/max(1,l),c/max(1,g),v/15,u,abs(np.log((g+1)/(l+1)))]
def fit(X,delta):
    mu=X.mean(0);std=X.std(0).clip(.001);z=(X-mu)/std
    z=np.column_stack((z,np.ones(len(z))))
    def loss(w):
        margin=z@w;cost=np.abs(delta);sign=np.sign(delta)
        return (cost@np.logaddexp(0,-margin*sign)+.125*(w@w),z.T@(-delta*expit(-margin*sign))+.25*w)
    res=minimize(loss,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B');assert res.success
    w=res.x[:-1]/std;b=res.x[-1]-mu@w
    return w,b
def run():
    src=load('benchmark_v1.csv')
    key=lambda r:(r['scene'],r['idx'],r['click'])
    paired={key(r):r for r in src if r['method']=='global' and r['direction']=='A'}
    rows=[r for r in src if r['method']=='pulse' and r['direction']=='A']
    X=np.array([x(r) for r in rows]);L=np.array([float(r['iou']) for r in rows]);G=np.array([float(paired[key(r)]['iou']) for r in rows])
    groups=np.array(['room' if r['scene']=='lounge' else r['scene'] for r in rows])
    values=np.zeros(len(X))
    for group in np.unique(groups):
        m=groups==group;w,b=fit(X[~m],G[~m]-L[~m])
        values[m]=expit(X[m]@w+b)
    pred=np.where(values>=.5,G,L)
    w,b=fit(X,G-L)
    model=dict(W=w.tolist(),B=b)
    (ROOT/'metrics/neuron.json').write_text(json.dumps(model,indent=2))
    out=[]
    for r,s,p in zip(rows,values,pred):
        t=paired[key(r)] if s>=.5 else r
        out.append(dict(scene=r['scene'],idx=r['idx'],click=r['click'],size=r['size'],prob=s,iou=p,cross=t['cross']))
    with open(ROOT/'metrics/learned.csv','w',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,list(out[0]));wr.writeheader();wr.writerows(out)
    print('5 folds',np.mean(pred),np.mean(values>=.5))
    for size in ['all','small','large']:
        m=np.array([r['click']=='0' and (size=='all' or r['size']==size) for r in rows])
        print(size,np.mean(pred[m]),np.mean(values[m]>=.5))
if __name__=='__main__':run()
