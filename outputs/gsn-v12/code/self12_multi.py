"""Cross-scale propagation prior. Use one fixed diffusion schedule for all fields and compare independently to each own-model assembly."""
from self12_fit import *
def multiscale(g,c,profile):
    qscale,sigma,color=profile
    W0=affinity(g,0,1,.75,0)
    W=affinity(g,sigma,1,.75,color)
    F=gpu(g['F']);n=len(F)
    def matrix(W):
        x=gpu(W.astype('f4').toarray());x/=x.sum(1,keepdim=True).clamp_min_(1.e-8)
        x.diagonal().add_(1);x.mul_(.5)
        return x.half()
    p0=matrix(W0);p=matrix(W)
    d=1.-F@F.T;d.clamp_min_(0.)
    curves,spreads=[],[]
    for step in range(1,10):
        p=p@p
        if step<3 or step%2==0:continue
        # measure angular field spread on the matching physical graph. Physical bandwidth grows more slowly.
        if step==3:p0=p0@p0
        p0=p0@p0
        q=(p0@F.half()).float()
        spread=(1.-(q*F).sum(1)).clamp(min=.01*(1-float(g['T'])),max=5.*(1-float(g['T'])))
        hx=p.T.float();peak=hx.amax(1,keepdim=True)
        hx.div_(peak.clamp_min_(1.e-8)).clamp_(min=1.e-9).log_().mul_(qscale)
        hx.addcdiv_(d,spread[:,None],value=-1)
        heat=hx.add_(2.).mul_(2).sigmoid_()
        heat[0,:]=0;heat[:,0]=0;heat.fill_diagonal_(1.);heat[0,0]=0
        curves.append(project(heat,g,c));spreads.append(spread)
        del heat,hx
    return torch.stack(curves,0)
def run(sc,t,profile,key):
    tag=f'{sc}_{t}';src=tmp/f'{tag}_A_64.npz'
    tic=time.perf_counter()
    meta=json.loads((pub/sc/(t+'.json')).read_text())
    with np.load(src)as z:g={k:z[k]for k in z.files}
    n=int(g['N']);assert n==meta['n']
    ref=base/'contrast'/tag
    label=json.loads(ref.with_suffix('.json').read_text())
    assert label['teacher']==t and label['scene']==sc and label['feature']==meta['feature_sha']
    c=np.fromfile(ref.with_suffix('.idx'),'u2')
    assert sha(c)==label['idx'] and len(c)==n and c.max()<2048
    curves=multiscale(g,c,profile)
    info=dict(scene=sc,teacher=t,n=n,feature=meta['feature_sha'],geometry=meta['geometry_sha'],pool=sha(src.read_bytes()),profile=profile,steps=[8,32,128,512],probe=[4,8,16,32])
    for name,y in zip(('small','mid','large','wide'),curves):
        output(key+name,tag,c,y,info)
    print(tag,key,round(time.perf_counter()-tic,2),torch.cuda.max_memory_allocated()//2**20,torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(3400*2**20/torch.cuda.get_device_properties(0).total_memory)
    with torch.no_grad():
        for t in ('sam1','dinov3','radio','sam2'):
            for sc in 'horse garden room truck lounge bonsai scan97 scan24'.split():
                run(sc,t,tuple(map(float,sys.argv[2:])),sys.argv[1]);torch.cuda.empty_cache()
