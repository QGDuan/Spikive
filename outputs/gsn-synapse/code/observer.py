"""Learn angular synaptic weight per directed co-ray pair. Every fifth view
is hidden in rotation. Score only visible held-out observations, without GT."""
from harmonic import *
from context import Context
from common import config,inputs
import csv,json,sys
def data(run,name):
    C=Context(name)
    r=run/'scenes'/name
    c=config(r/'config.json')
    xyz,_,frames=inputs(c);xyz=xyz[0]
    cams={int(Path(im).stem):(-R.T@T).reshape(3) for im,_,_,_,R,T in frames}
    vs=json.loads((LAB/'tokens/manifest.json').read_text())[name]['views']
    p=np.load(r/'data/ray_base.npz')
    # Uniform samples from the fixed ray graph before any mask threshold
    e=np.random.default_rng(97).choice(len(p['dst']),32768,replace=False)
    src=np.searchsorted(p['row'],e,side='right')-1;dst=p['dst'][e]
    dirs=[];signals=[];weight=[]
    for v,(q,code,bits,loc,cf) in zip(vs,C.tables):
        k=code[loc[src]].astype(int)
        hit=(bits[loc[dst],(k-1)//8]>>(7-(k-1)%8))&1
        vis=np.minimum(cf[src],cf[dst]).astype(float)*q[k]/51000.
        dirs.append(xyz[src]-cams[v])
        signals.append(hit);weight.append(vis)
    return tuple(torch.tensor(np.stack(t,1),device='cuda',dtype=torch.float32) for t in [dirs,signals,weight])
def test(run):
    rows=[]
    for k in json.loads((LAB/'tokens/manifest.json').read_text()):
        d,y,w=data(run,k)
        X=sh(unit(d))
        tt=torch.arange(len(w[0]),device='cuda')%5
        for L in range(4):
            h=(L+1)**2
            R=torch.tensor([.000001]+[.025]*3+[.075]*5+[.15]*7,device='cuda')[:h]
            a=X[:,:,:h].contiguous();err=mass=hard=0
            for i in range(5):
                train=w*(tt!=i)
                wt=w*(tt==i)*((train>.05).sum(1,keepdim=True)>=3)
                A=a.transpose(1,2)*train[:,None,:]
                W=torch.linalg.solve_ex(A@a+torch.diag(R),A@y[:,:,None])[0]
                pred=(a@W).squeeze(-1).clip(0,1)
                err+=(wt*(pred-y).square()).sum().item()
                hard+=(wt*((pred>.5)!=y)).sum().item();mass+=wt.sum().item()
            rows.append(dict(scene=k,degree=L,mse=err/mass,error=hard/mass,mass=mass))
        print(k,[round(z['mse'],5) for z in rows[-4:]])
    with (ROOT/'metrics/incoming.csv').open('w',encoding='utf-8-sig') as f:
        z=csv.DictWriter(f,list(rows[0]));z.writeheader();z.writerows(rows)
    print('scene macro mse',np.array([a['mse'] for a in rows]).reshape(-1,4).mean(0))
if __name__=='__main__':test(Path(sys.argv[1]))
