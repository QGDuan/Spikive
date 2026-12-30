"""Scale competition on one point field. Estimate expected boundary
contrast from within- and between-assembly connections, avoiding decisions
based on any scene name, class, test pixel or inherited prediction."""
from calibrate12 import *
def train(sc,t,variants):
    st=time.time()
    tag=sc+'_'+t
    meta=json.loads((Z/f'ply/{sc}/{t}.json').read_text())
    c=np.fromfile(R/'learn'/'contrast'/(tag+'.idx'),'<u2')
    n=torch.bincount(gpu(c.astype('i8')),minlength=2048).float()
    def read(kind):
        d=(heat if kind.startswith(('h','link','regain')) else R/'learn')/kind
        stamp=json.loads((d/(tag+'.json')).read_text())
        assert stamp['feature']==meta['feature_sha'] and stamp['idx']==sha(c) and (stamp['teacher'],stamp['scene'])==(t,sc)
        a=np.fromfile(d/(tag+'.aff'),'u1').reshape(2048,2048)
        assert sha(a)==stamp['W']
        return gpu(a).float()/255
    Y,H,A,P,U,V,B=map(read,['link24','hlarge','assoc','contrast','agreement','vote','plural'])
    k=gpu(np.fromfile(R/f'eval/{sc}.adj','u4').astype('i8').reshape(-1,12))
    with np.load(R/f'eval/rays/{sc}.npz')as z:
        peak=gpu(z['peak'])
    vis=peak.mean(0).sqrt()
    w=(vis[:,None]*vis[k]).sqrt()
    # Conductance of a proposed field over true 3D contacts and unlabeled surface visibility.
    a=gpu(c.astype('i8'))
    f,d=readcloud(sc,t)
    F=gpu(f);C=gpu(d[:,6:9].copy())
    def sim(f):
        return torch.cat([torch.square(f[b,None]-f[k[b]]).sum(-1)for b in torch.arange(len(k),device='cuda').split(16384)])
    da=sim(F);dc=sim(C)
    # Distances normalized by the model's own neighborhood median.
    m=da/da.median().clamp_min(1.e-6)+dc/dc.median().clamp_min(1.e-6)
    addr=(2048*a[:,None]+a[k]).ravel()
    def graph(v):
        o=torch.zeros((2048*2048,),device='cuda')
        o.index_add_(0,addr,v.ravel())
        o=o.view(2048,2048);o=o+o.T;o[0]=0;o[:,0]=0
        return o
    physical=graph(w);match=graph(w/(1+m))
    def cost(x,edges):
        # Soft proposals close to their operating point. Compute the graph cut of each.
        mx=x@edges.sum(1)
        inner=((x@edges)*x).sum(1)
        return (mx-inner).clamp_min(1.)
    G=torch.stack([Y,(Y+P)*.5,U,V,B,A,(A+H)*.5])
    def metric(x):
        a=(x>.5).float()
        w=(a@n).clamp_min(1.)
        e=cost(a,physical);f=cost(a,match)
        valid=(a@n)>1
        return torch.stack([f/e,f/w.sqrt(),f/w,e/w.sqrt(),w],0).clamp_min(.00001).log()
    obj=torch.stack([metric(x)for x in G])
    bd,cc,cond,scat,size=obj.unbind(1)
    def attend(score):
        return (torch.softmax(-score,dim=0)[:,:,None]*G).sum(0)
    def rank(x):
        return x.argsort().argsort().float()/max(len(x)-1,1)
    for name in variants:
        if name=='cut':p=attend(2*(cc+bd))
        elif name=='area':p=attend(2*(cond+bd))
        elif name=='balance':p=attend(cc+cond+2*bd)
        elif name=='surprise':
            beta=rank((cond[1]+bd[1])-(cond[-1]+bd[-1]))
            p=(1-beta[:,None])*G[1]+beta[:,None]*G[-1]
        elif name=='isolate':
            beta=rank((cc[1]+bd[1])-(cc[-1]+bd[-1]))
            p=(1-beta[:,None])*U+beta[:,None]*G[-1]
        elif name=='margin':
            p=attend(2*bd)
        else:raise ValueError(name)
        assert p.isfinite().all()
        save(name,tag,c,p,meta,sc,t)
    print(tag,round(time.time()-st,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.17)
    for t in ('dinov3','radio','sam1','sam2'):
        for sc in plan:train(sc,t,sys.argv[1:])
