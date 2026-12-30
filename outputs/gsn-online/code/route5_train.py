"""Build and evaluate a scene-held-out router on V4 paired local/remote candidates.
The scene, object, pixel, direction, click number, camera and reconstruction IDs
are never model features. Each query is charged the mean of its projection losses.
"""
import csv,json,hashlib,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from route5 import Evidence,ROOT,METRICS,FEATURES,MODEL,physical
from compare_rbf import groups,COUNTS,PAIR_KEYS

V4=ROOT.parent/'gsn-adaptive/metrics'
RBF=ROOT.parent/'gsn-rbf-pulse'
SCENES=('scan97','scan24','room','truck','garden','horse','lounge','bonsai')
ARMS=('old','control','guided')
DATA=METRICS/'route5_features.csv'
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def key(z):return tuple(z[k] for k in PAIR_KEYS)
def load(sc,arm):
    import relay_engine as re
    from stage import source
    if arm=='old':
        re.OUT=RBF
        re.LAB=ROOT.parent/'gsn-lab'
    else:re.OUT=re.LAB=source(sc,arm)/'net'
    net=re.Relay(sc,opts=1)
    return net
def rows(sc,arm):
    r=read(V4/f'results_{arm}_{sc}.csv')
    forced={key(z):z for z in read(RBF/'metrics/scores_forceRoute.csv' if arm=='old'
                                  else METRICS/f'route5_forced_{arm}_{sc}.csv') if z['scene']==sc}
    local={key(z):z for z in r if z['method']=='rbf'}
    same={key(z):z for z in r if z['method']=='same'}
    guarded={key(z):z for z in r if z['method']=='guarded'}
    assert set(local)==set(same)==set(guarded)==set(forced)
    for q,z in local.items():
        other=forced[q]
        assert z['seed']==other['seed']==same[q]['seed']==guarded[q]['seed']
        assert same[q]['hash'] in (z['hash'],other['hash'])
        yield z,other,same[q],guarded[q]
def build():
    from bench import fnv
    queries=[]
    for arm in ARMS:
        for sc in SCENES:
            net=load(sc,arm);gate=Evidence(net)
            cases=defaultdict(list)
            for z,r,s,g in rows(sc,arm):cases[key(z)[:-1]].append((z,r,s,g))
            for q,items in cases.items():
                z,r,_,_=items[0];s=int(z['seed'])
                row=dict(arm=arm,**dict(zip(PAIR_KEYS[:-1],q)),seed=s,
                         paired_delta=float(np.mean([float(r['iou'])-float(z['iou'])for z,r,_,_ in items])))
                if s>=0:
                    left=net.core.click(s)[0];right=net.click(s)[0]
                    assert int(z['hash'])==fnv(left) and int(r['hash'])==fnv(right)
                    x=gate.features(s,left,right)
                else:
                    assert not row['paired_delta']
                    x=np.zeros(len(FEATURES))
                queries.append({**row,**dict(zip(FEATURES,x))})
            print('paired',arm,sc,len(cases),flush=True)
    assert len(queries)==3*402
    save(DATA,queries)

def solve(x,d):
    # Cost-sensitive logistic loss. Ties have zero weight.
    mu=x.mean(0);sd=x.std(0).clip(1e-6)
    z=np.column_stack([(x-mu)/sd,np.ones(len(x))])
    def fun(w):
        zw=-np.sign(d)*(z@w)
        return float(abs(d)@np.logaddexp(0,zw)+.5*w@w),z.T@(-d*expit(zw))+w
    solution=minimize(fun,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12})
    if not solution.success:raise ValueError(solution.message)
    w=solution.x[:-1]/sd;b=solution.x[-1]-w@mu
    return w,b

def train():
    rows_=[z for z in read(DATA) if int(z['seed'])>=0]
    X=np.array([[float(z[k]) for k in FEATURES] for z in rows_]);D=np.array([float(z['paired_delta']) for z in rows_])
    env=np.array([physical(z['scene']) for z in rows_])
    out={'features':list(FEATURES),'folds':{}}
    for e in sorted(set(env)):
        mask=env!=e
        Xtrain=X[mask];Dtrain=D[mask]
        w,b=solve(Xtrain,Dtrain)
        out['folds'][e]={'W':w.tolist(),'B':float(b),'trained_on':sorted(set(env[mask])),
                         'pairs':int(mask.sum()),'sha256':hashlib.sha256(Xtrain.tobytes()+Dtrain.tobytes()).hexdigest()}
    MODEL.write_text(json.dumps(out,indent=2)+'\n')
    return out
def evaluate(out):
    pairs=[];summary=[]
    data={(z['arm'],tuple(z[k]for k in PAIR_KEYS[:-1])):z for z in read(DATA)}
    for arm in ARMS:
        group=defaultdict(list)
        for sc in SCENES:
            model=out['folds'][physical(sc)]
            assert physical(sc) not in model['trained_on']
            for z,r,s,g in rows(sc,arm):
                q=key(z)
                a=data[arm,q[:-1]]
                y=np.array([float(a[k])for k in FEATURES])@model['W']+model['B']
                picked=bool(y>0 and int(z['seed'])>=0)
                pair=dict(arm=arm,**dict(zip(PAIR_KEYS,q)),name=z['name'],size=z['size'],source=z['source'],seed=z['seed'],
                      margin=y if int(z['seed'])>=0 else '',second=int(picked),local=float(z['iou']),relay=float(r['iou']),
                      same=float(s['iou']),guarded=float(g['iou']),learned=float((r if picked else z)['iou']),
                      oracle=max(float(z['iou']),float(r['iou'])))
                pairs.append(pair)
                for k in groups({**z,'local_view':str(sc=='scan97' and z['view']=='14')}):group[k].append(pair)
                if z['source']=='True':group['all_sources'].append(pair)
        for k,n in COUNTS.items():assert len(group[k])==n
        for k,values in group.items():
            row=dict(arm=arm,group=k,n=len(values),**{tag:float(np.mean([z[tag]for z in values]))for tag in ['local','relay','same','guarded','learned','oracle']})
            diff=np.array([z['learned']-z['same'] for z in values])
            row.update(gain=diff.mean(),up10=int((diff>.1).sum()),down10=int((diff<-.1).sum()))
            if k in ['all_sources','all','small','large','five','B','B_five','scan24','scan97','garden','horse']:
                print(arm,k,len(values),' '.join(f'{row[t]*100:6.2f}'for t in ['local','relay','same','guarded','learned','oracle','gain']),row['up10'],row['down10'])
            summary.append(row)
    save(METRICS/'route5_v4_pairs.csv',pairs)
    save(METRICS/'route5_v4_summary.csv',summary)
if __name__=='__main__':
    if '--build' in sys.argv:build()
    out=train()
    print('arm group n local relay same guarded learned oracle gain up10 down10')
    evaluate(out)
