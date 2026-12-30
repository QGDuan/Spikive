"""Fit a local, bounded leaky integrate-and-fire policy from one frozen PLY.

Only xyz, semantic_0..31 and a plain 12-neighbor geometric graph are read.
No click coordinates, archived network response, mask or external teacher.
The synthetic competitions are unlabeled surrogate training tasks.
"""
from pathlib import Path
import argparse, csv, json, hashlib, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parents[1]
PLY=ROOT.parent/'gsn-v11/ply'
ADJ=Path(os.environ.get('TIME12_ADJ','/dev/shm/gsn12/root/eval'))
DEST=ROOT/'models/time12'
SCENES=['scan97','scan24','horse','garden','truck','room','bonsai','lounge']
TEACHERS=['sam1','sam2','dinov3','radio']
SIZES=(1,4,16,64,256,1024,4096)
SEED=120121
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def dot(x,y):
    return np.einsum('...k,...k->...',x,y)
def pairs(xyz,q,valid,rng):
    # Two rival anchors at the same random spatial scale. Use the original
    # order only to resolve exact coordinate ties. No semantic label involved.
    anchor=np.empty((len(q),2),np.int32)
    for ids,sub in zip(np.array_split(np.arange(len(q)),len(SIZES)),SIZES):
        ref=rng.choice(valid,max(8,len(valid)//sub),replace=False)
        tree=cKDTree(xyz[ref])
        neighbors=ref[tree.query(xyz[q[ids]],k=5,workers=1)[1]]
        key=np.where(neighbors==q[ids,None],2.,rng.random(neighbors.shape))
        anchor[ids]=np.take_along_axis(neighbors,key.argsort(1)[:,:2],1)
    return anchor.T

def trials(xyz,f,adj,count,rng):
    valid=np.flatnonzero(dot(f,f)>.5)
    q=rng.choice(valid,count,replace=False)
    a,b=pairs(xyz,q,valid,rng)
    j=adj[q]
    ft=f[q];fa=f[a];fb=f[b];fu=f[j]
    # Determine the hidden local partition from both competing source
    # prototypes. Receiver labels never use the timing of incoming events.
    delta=fa-fb
    vote=dot(delta,ft)
    target=vote>0
    sa=dot(ft,fa)
    # Surrogate evidence is the fraction of random, reduced-dimensional
    # source projections that choose a. Mix soft votes and discrete votes.
    votes=[]
    for i in range(8):
        axis=np.linalg.qr(rng.normal(size=(32,8)))[0].astype('f4')
        votes.append(dot(unit(ft@axis),unit(fa@axis)-unit(fb@axis)))
    m=np.array(votes).T
    # Randomize projection count independently of the example.
    mask=(np.arange(m.shape[1]) < rng.integers(1,m.shape[1]+1,(count,1)))
    p=((m>0)&mask).sum(1)/mask.sum(1)
    temp=np.median(np.abs(m))
    soft=(expit(m/max(temp,1.e-8))*mask).sum(1)/mask.sum(1)
    p=np.where(rng.integers(2,size=count)>0,soft,p)
    # Causal wavefronts propagate from a towards neighboring receivers.
    # A pulse on j can precede the one on q only if it was closer to a.
    dx=xyz[j]-xyz[q,None];dr=np.linalg.norm(dx,axis=2)
    length=np.maximum(np.sort(dr,axis=1)[:,3],1.e-8)
    advance=np.linalg.norm(xyz[q]-xyz[a],axis=1)[:,None]-np.linalg.norm(xyz[j]-xyz[a,None],axis=2)
    ahead=(advance>0)
    age=np.floor(np.clip(advance/length[:,None]+rng.random((count,1)),0,6)).astype('i4')
    live=(dot(fu,delta[:,None,:])>0)&ahead
    # Drop random edges and draw a prefix of the arrival stream, retaining
    # at least one current pulse. Age here is known from the relative order.
    live &= rng.random(live.shape)>rng.random((count,1))
    priority=np.where(live,age+rng.random(live.shape),-1)
    chosen=np.where(live,rng.random(live.shape),-1).argmax(1)
    ii=np.arange(count)
    live &= priority >= priority[ii,chosen,None]
    lag=np.maximum(0,age-age[ii,chosen,None])
    # Approximate first-order SH amplitude with its local kernel average.
    sim=(1+np.clip(dot(ft[:,None],fu),-1,1))/2
    u=unit(dx)
    numer=sim.sum(1)[:,None]+dot(u,(u*sim[:,:,None]).sum(1)[:,None,:])
    denom=u.shape[1]+dot(u,u.sum(1)[:,None,:])
    strength=np.where(np.arange(12)<4,1.,np.clip(numer/np.maximum(denom,1.e-8),0,1))
    mass=np.zeros((count,7))
    np.add.at(mass,(ii[:,None],lag),live*strength*sim)
    good=(mass[:,0]>0)&(vote!=0.)
    # Held-out receivers only. Geometry and feature field are shared.
    fold=rng.permutation(count)%5
    return np.c_[np.ones(count),2*p-1,sa][good],mass[good],target[good].astype('f8'),fold[good],q[good]

def compute(w,X,M):
    b,u,v,g,rho=w
    mm=M@np.power(rho,np.arange(M.shape[1]))
    return X@w[:3]+g*mm/(1+mm)

def train(X,M,y):
    powers=np.arange(M.shape[1])
    weights=np.where(y>0,.5/y.mean(),.5/(1.-y.mean()))
    def obj(w):
        rho=w[4]
        mm=M@(rho**powers)
        grad=M@(powers*rho**np.maximum(0,powers-1))
        z=mm/(1+mm)
        pred=X@w[:3]+w[3]*z
        resid=(expit(pred)-y)*weights
        g=np.r_[X.T@resid,resid@z,w[3]*(resid@(grad/(1+mm)**2))]
        prior=w.copy();prior[0]=prior[-1]=0
        return np.logaddexp(0,(1-2*y)*pred)@weights+.5*prior@prior,g+prior
    fit=minimize(obj,[-1,2,.5,2,.5],jac=True,method='L-BFGS-B',
                 bounds=[(None,None)]+[(0,None)]*3+[(0,1)],
                 options={'maxiter':200,'gtol':1e-7,'ftol':1e-11})
    assert fit.success and np.isfinite(fit.x).all(),fit.message
    return fit.x

def run(job):
    scene,teacher,count,save=job
    start=time.perf_counter()
    info=json.loads((PLY/scene/(teacher+'.json')).read_text())
    n=info['n']
    data=np.memmap(PLY/scene/(teacher+'.ply'),dtype='<f4',mode='r',offset=info['header'],shape=(n,110))
    xyz=data[:,:3].copy();f=data[:,61:93].copy()
    assert digest(f)==info['feature_sha']
    xyz.setflags(write=False);f=unit(f);f.setflags(write=False)
    adj=np.fromfile(ADJ/(scene+'.adj'),'<u4').reshape(n,12)
    assert adj.max()<n and (adj!=np.arange(n)[:,None]).all()
    rng=np.random.default_rng(SEED)
    X,M,y,k,q=trials(xyz,f,adj,count,rng)
    fit=(k!=0);test=(~fit)
    w=train(X[fit],M[fit],y[fit])
    X,M,y=X[test],M[test],y[test]
    fwd=compute(w,X,M);cur=compute(w,X,M[:,:1])
    block=X@w[:3]+w[3]<=0
    loss=lambda z:np.mean(np.logaddexp(0,(1-2*y)*z)*np.where(y>0,.5/y.mean(),.5/(1.-y.mean())))
    assert digest(data[:,61:93])==info['feature_sha']
    assert not len(np.intersect1d(q[fit],q[test]))
    out={'scene':scene,'teacher':teacher,'n':n,'feature_sha':info['feature_sha'],'xyz_sha':digest(xyz),'adj_sha':digest(adj),
         'receivers':count,'scales':list(SIZES),'rng':SEED,'held_task_sha':digest(np.c_[X,M,y]),'q_train_sha':digest(q[fit]),'q_hold_sha':digest(q[test]),'w':w.tolist(),
         'train':int(fit.sum()),'valid':len(y),'bce':loss(fwd),'bce_same':loss(cur),'bce_flat':loss(compute(np.r_[w[:4],1.],X,M)),'bce_static':loss(X@w[:3]),
         'correct':(y==(fwd>=0)).mean(),'same':int((cur>=0).sum()),'cross':int(((cur<0)&(fwd>=0)).sum()),
         'stop':int(block.sum()),'wait':int(((~block)&(fwd<0)).sum()),
         'time':time.perf_counter()-start}
    assert sum(out[c]for c in ('same','cross','stop','wait'))==out['valid']
    if save:
        DEST.mkdir(parents=True,exist_ok=True)
        (DEST/(scene+'_'+teacher+'.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(scene,teacher,np.round(w,4),'acc',round(out['correct'],4),'same',out['same'],'cross',out['cross'],'stop',out['stop'],'wait',out['wait'],'n',out['valid'],'loss',round(out['bce'],4),round(out['bce_same'],4),'s',round(out['time'],2),flush=True)
    return {k:v for k,v in out.items() if k not in ('w','scales')}|dict(zip(('bias','prior','cos','gain','decay'),w))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scene',nargs='+',choices=SCENES,default=SCENES)
    parser.add_argument('--teacher',nargs='+',choices=TEACHERS,default=TEACHERS)
    parser.add_argument('--count',type=int,default=65536)
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--save',action='store_true')
    arg=parser.parse_args()
    jobs=[(s,t,arg.count,arg.save)for s in arg.scene for t in arg.teacher]
    with ProcessPoolExecutor(max_workers=arg.jobs) as pool:
        rows=list(pool.map(run,jobs))
    if arg.save and len(rows)==32:
        with (ROOT/'metrics/time12.csv').open('w',newline='') as out:
            wr=csv.DictWriter(out,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
