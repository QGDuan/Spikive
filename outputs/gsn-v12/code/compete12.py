"""Compete local and wide supports using angular ambiguity in a *single*
frozen representation. No labels or per-scene hyperparameters."""
from calibrate12 import *
def calc(sc,t,names):
    tag=sc+'_'+t
    f,d=readcloud(sc,t)
    meta=json.loads((Z/f'ply/{sc}/{t}.json').read_text())
    c=np.fromfile(R/'learn'/'contrast'/(tag+'.idx'),'<u2')
    ix=gpu(c.astype('i8'))
    n=torch.bincount(ix,minlength=2048).float()
    n[0]=0
    def read(kind):
        folder=(heat if kind.startswith(('h','link','regain')) else R/'learn')/kind
        j=json.loads((folder/(tag+'.json')).read_text())
        assert j['feature']==meta['feature_sha'] and j['idx']==sha(c) and (j['teacher'],j['scene'])==(t,sc)
        a=np.fromfile(folder/(tag+'.aff'),'u1').reshape(2048,2048)
        assert sha(a)==j['W']
        return gpu(a).float()/255
    L,H,P,A,S,V,Q=map(read,('link24','hlarge','contrast','assoc','local','vote','fresh'))
    F=normalize(torch.zeros((2048,32),device='cuda').index_add_(0,ix,gpu(f)))
    C=F@F.T
    # Compare the mean direction supported by the spatially local response with
    # the most confusable external component at the same or a larger scale.
    local=(S+L)*.5
    compact=(L+P+S+V)/4
    def moment(w):return (w@(n[:,None]*F))/(w@n)[:,None].clamp_min(1.e-5)
    def sim(u,v):return (u*v).sum(1,keepdim=True)
    center=moment(local)
    ext=(Q-local).clamp_min(0)
    delta=sim(center,F)-sim(moment(ext),F)
    spread=1.-sim(center,F)
    # A proposed extension whose variation exceeds the learned intra-assembly
    # variability constitutes evidence for an independent competing instance.
    p=delta.clamp_min(0)/(spread+delta.clamp_min(0)).clamp_min(1.e-5)
    def agree(x,y):return 2*((x*y)@n)/(((x*x+y*y)@n).clamp_min(1.e-6))
    w=agree(S,L)[:,None];a=agree(Q,H)[:,None]
    trust=w*w/(a*a+w*w).clamp_min(1.e-5)
    # Excess local agreement and wide angular discontinuity are independent
    # sources of inhibition. Soft competition alone does not impose a hard mask.
    for name in names:
        if name=='onset':m=p*trust
        elif name=='rival':m=trust
        elif name=='angular':m=p
        elif name=='current':
            Y=(Q+compact)*.5
        elif name=='connect':
            Y=Q*(1.-p*trust)+local*p*trust
        elif name=='nearby':
            Y=Q*(1.-trust)+local*trust
        else:raise ValueError(name)
        if name in ('onset','rival','angular'):Y=Q*(1.-m)+compact*m
        assert Y.isfinite().all()
        save(name,tag,c,Y,meta,sc,t)
if __name__=='__main__':
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.12)
    for t in ('dinov3','radio','sam1','sam2'):
        for sc in plan:calc(sc,t,sys.argv[1:])
