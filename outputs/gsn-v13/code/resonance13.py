"""Self-conditioned multi-scale gain by robustness of a channel under re-stimulation.
Compare small/large responses against physical contacts and independent stimulus rows."""
from source13 import *
def run(m,keys):
    W=m.B
    D=m.mass
    C=normalize(m.pool(m.F,m.opacity.sqrt()))
    sim=C@C.T
    A=m.contact()
    deg=A.sum(1)
    # Row-normalized transition excluding unreliable isolated contacts.
    contact=A/deg[:,None].clamp_min(1.e-7)
    s=m.get('hsmall');l=m.get('hlarge');h=m.get('link24')
    def dot(a,b):
        return (a.half()@b.half()).float()
    def cosine(x,y):
        return dot(normalize(x*D.sqrt()),normalize(y*D.sqrt()).T)
    def dice(x,y):
        return (2*(x*y)@D)/((x*x+y*y)@D).clamp_min(1.e-6)
    # Baseline itself votes for reachable areas. Narrow/middle/wide come from three diffusion times.
    E=cosine(W,W).clamp(0,1)
    match=(W*E).sqrt()
    diff=torch.stack([s,h,l])
    # Relational compatibility of a complete field across three intrinsic scales.
    def fit(x):
        st=dice(x,W)
        # likelihood of support reaching at least one other receptive field.
        outside=(dot(x,contact.T)*(1-x)*deg).sum(1)
        cut=outside/(x@deg).clamp_min(1.e-7)
        return st.clamp_min(1.e-6),cut
    st,cuts=[torch.stack(o)for o in zip(*(fit(v)for v in diff))]
    # Consistency-optimal scale. Mass adaptive, no labels.
    best=(st/(1+cuts)).argmax(0)
    X=diff[best,torch.arange(2048,device='cuda')]
    rel=dice(W,X).clamp(0,1)[:,None]
    # Receiver should reciprocate when it is otherwise over-responsive.
    reciprocal=(W*W.T).sqrt()
    center=normalize(m.pool(m.C))
    near=(A*(1-sim).clamp_min(0)).sum(1)/deg.clamp_min(1.e-8)
    p=near[deg>0].median()
    near=near.clamp(p/16,p*4)
    # Re-estimate per-sender activation bandwidth on the most repeatable, local support.
    intrinsic=(1-sim).clamp_min(0)
    mass=D*W.square()*X
    v=(mass*intrinsic).sum(1)/mass.sum(1).clamp_min(1.e-7)
    v=(near+v).clamp_min(.0001)
    contrast=torch.exp(-intrinsic/v[:,None])
    for key in keys:
        if key=='agreement':Y=match
        elif key=='core':Y=(W*X).sqrt()
        elif key=='rscale':Y=(W*2+X)/3
        elif key=='contrast13':Y=(W*2+contrast)/3
        elif key=='echo':Y=(2*W+E+X)/4
        elif key=='consist':Y=rel*W+(1-rel)*(match+X)*.5
        elif key=='twoway':Y=(2*W+reciprocal+X)/4
        else:raise ValueError(key)
        save(key,m,Y,dict(diffusion=torch.bincount(best,minlength=3).tolist()))
if __name__=='__main__': main(run,sys.argv[1:])
