"""Cross-fitted, same-field synapse confidence. No class, test point, target mask,
or other model signal is an input. Condition each scale on how well it explains
other observations of the same 3D locations. Score affinities independently
in the 2,048 channels of the corresponding point field."""
from fit12 import *
heat=Path('/dev/shm/gsn12/self12')
def estimate(sc,t,variants):
    tag=sc+'_'+t
    meta=json.loads((Z/f'ply/{sc}/{t}.json').read_text())
    c=np.fromfile(R/'learn'/'contrast'/(tag+'.idx'),'<u2')
    n=torch.bincount(gpu(c.astype('i8')),minlength=2048).float()
    def load(kind):
        folder=heat/kind if kind.startswith(('link','h')) else R/'learn'/kind
        data=json.loads((folder/(tag+'.json')).read_text())
        assert data['teacher']==t and data['scene']==sc and data['idx']==sha(c) and data['feature']==meta['feature_sha']
        a=np.fromfile(folder/(tag+'.aff'),'u1').reshape(2048,2048)
        assert sha(a)==data['W']
        return gpu(a).float()/255
    P,A,V,H=map(load,('contrast','assoc','vote','link24'))
    wide=load('hwide')
    # Keep uncertainty symmetrically for an observed pair. A large, visually
    # diverse component does not have to vote for every smaller component.
    def overlap(a,b):
        return ((a*b)@n)*2/((a.square()+b.square())@n).clamp_min(1.e-5)
    def align(xs,reference):
        w=torch.stack([overlap(x,reference)for x in xs])
        w=(w/w.sum(0,keepdim=True).clamp_min(1e-5))[:,:,None]
        return (torch.stack(xs)*w).sum(0)
    def size(a):return a@n
    def contrast(X):
        # Contrast the affinity to a receiver against its marginal
        # incoming coactivation rate, limiting overflows into common nuclei.
        degree=(n@X).clamp_min(1.)
        return (X*(degree[:,None]/degree[None,:]).sqrt()).clamp_max(1)
    def reciprocal(X):
        return torch.sqrt(X*X.T)
    # two scales of repeated measurements from the same model
    B=(A+P)*.5
    for name in variants:
        if name=='reliable':
            Y=(V+B+align([H,wide],B))/3
        elif name=='shrink':
            Y=(reciprocal(V)+B+H)/3
        elif name=='debias':
            Y=contrast((V+B+H)/3)
        elif name=='root':
            # A diffusion-assisted broad object query. Median consensus
            # limits cross-object capture without requiring all views.
            Y=torch.stack([B,V,wide]).median(0).values
        elif name=='coherence':
            # Favor the same-model stimulus supported by attention from both ends.
            T=(B+V+H)/3
            Y=(T+contrast(T)+reciprocal(T))/3
        elif name=='transfer':
            # Bidirectional address scores. Keep large aggregates if both
            # endpoints agree, blend conflicts according to cross-scale support.
            Y=(A+P+H+wide)/4
        else:raise ValueError(name)
        save(name,tag,c,Y,meta,sc,t)
def save(name,tag,c,Y,meta,sc,t):
    out=R/'learn'/name;out.mkdir(exist_ok=True,parents=True)
    Y=Y.clamp(0,1);Y.fill_diagonal_(1);Y[0,:]=Y[:,0]=0
    W=np.rint(Y.cpu().numpy()*255).astype('u1')
    c.tofile(out/f'{tag}.idx');W.tofile(out/f'{tag}.aff')
    (out/f'{tag}.json').write_text(json.dumps(dict(feature=meta['feature_sha'],teacher=t,scene=sc,views=plan[sc]['train'],idx=sha(c),W=sha(W),density=(W>0).mean())))
if __name__=='__main__':
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.12)
    for t in ('dinov3','radio','sam1','sam2'):
        for sc in plan:estimate(sc,t,sys.argv[1:])
