"""Two scene statistics projected from existing training and calibration anchors.
Store expected number of supported targets and their mean vote. No test images."""
from field_rbf import *
@torch.no_grad()
def stats(sc):
    start=time.perf_counter()
    C=Context(sc);n=C.n
    j=np.sort(np.random.default_rng(97).choice(n,8192,replace=False))
    j2=np.sort(np.random.default_rng(79).choice(np.setdiff1d(np.arange(n),j),8192,replace=False))
    x=np.r_[j,j2];m=len(x)
    tables=list(index(C,x));a=[]
    for s in torch.arange(n,device='cuda').split(384):
        total=torch.zeros((len(s),m),dtype=torch.int32,device=s.device)
        pos=torch.zeros_like(total)
        for row,q,c,recv,member in tables:
            w=torch.minimum(c[s,None],recv[None])*q[s,None]
            total+=w;pos+=w*torch.index_select(member,0,row[s])
        g=(pos>=13770)&(100*pos>=53*total)
        count=g.sum(1)
        avg=((pos/total.clamp_min(1))*g).sum(1)/count.clamp_min(1)
        a.append(torch.stack([(count*n/m).round().clamp(1,n),avg],1).cpu().numpy())
    data=np.concatenate(a)
    data.astype('<f4').tofile(OUT/'models'/f'{sc}_stats.bin')
    print(sc,time.perf_counter()-start,flush=True)
if __name__=='__main__':
    for sc in sys.argv[1:] or SCENES:stats(sc)
