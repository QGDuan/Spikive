"""Assembly-local adaptation of synaptic support and spike gain. Match the
geometry of input-space coactivations to 3D diffusion in a single frozen
representation. Prompt-free encoders require learned region selection."""
from calibrate12 import *
def train(sc,t,names):
    tag=sc+'_'+t
    meta=json.loads((Z/f'ply/{sc}/{t}.json').read_text())
    c=np.fromfile(R/'learn'/'contrast'/(tag+'.idx'),'<u2')
    n=torch.bincount(gpu(c.astype('i8')),minlength=2048).float()
    n[0]=0
    def read(kind):
        d=(heat if kind.startswith(('h','link','regain')) else R/'learn')/kind
        stamp=json.loads((d/(tag+'.json')).read_text())
        assert stamp['feature']==meta['feature_sha'] and stamp['idx']==sha(c) and (stamp['teacher'],stamp['scene'])==(t,sc)
        a=np.fromfile(d/(tag+'.aff'),'u1').reshape(2048,2048)
        assert sha(a)==stamp['W']
        return gpu(a).float()/255
    small,large,L,P,A,V,Q,H,E=map(read,('hsmall','hlarge','link24','contrast','assoc','vote','agreement','response','explain'))
    def rank(v):
        idx=torch.argsort(v,stable=True);out=torch.empty_like(v)
        out[idx]=n[idx].cumsum(0)/n.sum()
        return out[:,None]
    def agree(x,y):
        return 2*((x*y)@n)/(((x*x+y*y)@n).clamp_min(1.e-6))
    # Angular pair / coactivity concentration. Local and broad evidence have identical weight.
    def fuse(x,y):
        beta=rank(agree(y,large)-agree(x,small))
        return (x+L)*(1-beta)*.5+(y+large)*beta*.5
    # For prompt-capable models, discriminate region hypotheses using the
    # encoder's own decoder. Otherwise use its frozen Ward component hierarchy.
    S=(P+L)*.5
    U=fuse(P,A)
    F=U if t.startswith('sam') else E
    FA=S if t.startswith('sam') else Q
    for name in names:
        if name=='scale':Y=F
        elif name=='symmetric':
            Y=(F+torch.sqrt(F*F.T))*.5
        elif name=='narrow':Y=FA
        elif name=='fresh':
            Y=(S+H+U)/3 if t.startswith('sam') else (A+Q+E)/3
        elif name=='refined':
            Y=fuse((P+Q)*.5,(A+E)*.5)
        elif name=='linked':
            Y=(U+V+S)/3 if t.startswith('sam') else (E+Q)*.5
        elif name=='direct':
            Y=F+(F*F-F)
        else:raise ValueError(name)
        assert Y.isfinite().all()
        save(name,tag,c,Y,meta,sc,t)
if __name__=='__main__':
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.12)
    for t in ('dinov3','radio','sam1','sam2'):
        for sc in plan:train(sc,t,sys.argv[1:])
