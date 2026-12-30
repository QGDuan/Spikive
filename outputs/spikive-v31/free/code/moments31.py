"""Continuous response statistics; no segmentation, components, clustering or prompt decoding."""
from core31 import *
def moments(e):
    rows=[]
    for t0 in e.tab:
        u=t0.relu()
        energy=u.square().mean(1)
        fourth=u.square().square().mean(1)
        m=t0.mean(1);d=t0.std(1)
        pr=(energy.square()/fourth.clamp_min(1.e-12)).log()
        cov=(t0-m[:,None]).relu().square()
        ce=cov.mean(1)
        cp=(ce.square()/cov.square().mean(1).clamp_min(1.e-12)).clamp_min(1.e-12).log()
        rows.append(t.stack([energy.log(),fourth.log(),pr,ce.clamp_min(1.e-12).log(),cp,m,d,(d+1.e-8).log()],1))
    return t.cat(rows)
def normalize(rows,sub):
    V=rows.view(15,4096,-1)[[v for v in range(15)if(1<<v)&sub]].reshape(-1,rows.shape[-1])
    return V.mean(0),V.std(0).clamp_min(1.e-6)
@t.inference_mode()
def describe(s):
    e=scene(s);R=spectrum(e);M=moments(e)
    c=Context(e,R,ALL)
    ids=read(OLD.parent/'judge/seeds.json')[s]
    vals=[]
    for i in ids:
        v=gpu([i]);a,ctr,z=c.inputs(i)
        vm=(samples(e,M,v,ALL)[0]-normalize(M,ALL)[0])/normalize(M,ALL)[1]
        vr=(samples(e,R,v,ALL)[0]-c.mu)/c.sig
        valid=a[c.visible].relu()
        e2=valid.square().mean()
        npr=e2.square()/valid.square().square().mean()
        row=dict(scene=s,seed=i,sv=int((e.obs[i]>=0).sum()),ctr=float(ctr),scale=float(z/c.sd),
                 global2=float(e2.log()),global4=float(npr.log()),**{f'R{k}':float(x)for k,x in enumerate(vr)},**{f'M{k}':float(x)for k,x in enumerate(vm)})
        vals.append(row)
    return vals
if __name__=='__main__':
    setup();L=[]
    for s in (sys.argv[1:]or all_scenes):
        L+=describe(s);t.cuda.empty_cache();print(s,len(L),flush=True)
    save(U/'work/descriptors.json',L)
