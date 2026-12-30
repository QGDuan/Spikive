"""Marginalise the frozen prompt decoder's multiple hypotheses conditional
on the same neuron's coactivity in the common visible portion of each view.
Only the teacher that owns a prompt decoder uses this additional update."""
from source13 import *
import shutil
bank=Path(os.getenv('SCALE14','/dev/shm/gsn14/scale/learn'))/'srisk'
def mm(a,b):return (a.half()@b.half()).float()
def fit(sc,t,keys):
    model=Field(sc,t)
    name=model.key
    meta=json.loads((bank/(name+'.json')).read_text())
    assert meta['feature']==model.meta['feature_sha']and meta['idx']==hashbytes(model.ib)and meta['teacher']==t and meta['scene']==sc
    raw=(bank/(name+'.aff')).read_bytes();assert hashbytes(raw)==meta['W']
    model.sources['srisk']=meta['W']
    X=device(np.frombuffer(raw,'u1').copy().reshape(2048,2048)).float()/255
    if not t.startswith('sam'):
        for k in keys:save(k,model,X)
        return
    path=R/'triple'/(name+'.npz');model.sources['multiscale']=hashbytes(path.read_bytes())
    with np.load(path)as z:
        assert hashbytes(z['idx'])==meta['idx']
        views=[(device(z[str(i)]).float()/255,device(z['v'+str(i)]),device(z['q'+str(i)])) for i in range(15)]
    # Conditional expectation over alternative region proposals. Do not
    # penalise invisibility. Share one observation per view irrespective of
    # region count, and compute a posterior mean and an inter-view variance.
    U=model.mass
    pos=torch.zeros_like(X);den=torch.zeros_like(X);sq=torch.zeros_like(X);whole=torch.zeros_like(X)
    for M,v,info in views:
        mass=U*v
        intersection=mm(X*mass,M)
        over=2*intersection/((X@mass)[:,None]+(mass@M)[None]).clamp_min(1.e-5)
        conf,area,freq=info[:,:3].T
        plaus=M.square()*over.square()*conf.square()*freq.sqrt()
        def cond(h):
            weight=h/h.sum(1,keepdim=True).clamp_min(1.e-7)
            q=(weight*over*conf).sum(1)
            return mm(weight,M.T),q
        A,q=cond(plaus)
        B,_=cond(plaus*area.sqrt())
        w=(q*v)[:,None]*v
        pos.addcmul_(A,w);sq.addcmul_(A.square(),w);den+=w;whole.addcmul_(B,w)
    valid=den>1.e-7
    Q=torch.where(valid,pos/den,X)
    T=torch.where(valid,whole/den,X)
    var=torch.where(valid,sq/den-Q.square(),0).clamp_min(0)
    certainty=(1-4*var).clamp(0,1)
    rel=den/(den+1)*certainty
    # Each near-threshold contact can change in both directions, vanishing
    # at hard zero and one. Strong evidence is not overwritten.
    slope=4*X*(1-X)
    for k in keys:
        if k=='self':y=X+rel*slope*(Q-X)
        elif k=='uncertain':y=X+(Q-X)*slope*rel/(1+rel)
        elif k=='region':y=X+(T-X)*slope*rel/(1+rel)
        elif k=='bayes':y=X+rel*slope*(Q-.5)
        elif k=='recover':y=X+rel*slope*(T-X).relu()
        elif k=='repeat':y=X+rel*slope*(Q-X).relu()*Q.T
        elif k=='stability':y=X+rel*slope*(Q-X)*Q.T
        elif k=='paired':y=X+rel*slope*((Q*Q.T).sqrt()-X)
        else:raise ValueError(k)
        save(k,model,y,notes=dict(mode=k,views=15,teacher=t))
    print(name,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.20)
    for sc in scenes:
        for t in teachers:fit(sc,t,sys.argv[1:])
