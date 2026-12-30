"""Read-only field reconstruction for separately replaying physical 3D IDs.

Use the environment of env.sh, import this module before any historical
core.* modules, and call setup() once. Input is teacher-local. The index
returned by field() maps updated physical IDs to the original U16 physical
ID, *not* the root-family ID. See parent20() for the latter mapping.
"""
from live20 import *
from train15 import matrix,ply,save

VARIANTS=['D19','Static20','Fixed20','Dense20','GeoFixed20','GeoDense20','Prune20']
U16=Path('/dev/shm/gsn18/ply')
def parent20(s,t,orig):
    parent=np.load(U16/s/(t+'.parent.npy'))
    return torch.tensor(parent,device=orig.device).long()[orig]

@torch.no_grad()
def field(s,t,variant='Dense20',src=None):
    assert variant in VARIANTS
    if variant=='D19':
        m,_=base(s,t)
        return m,arange(len(m._xyz))
    if src is None:src=initial(s,t)
    merged,pack,ids,n,old=src
    if variant=='Static20':
        m=copy.deepcopy(merged)
        keep=compact(n,ids,1)
        subset(m,keep)
        return m,old[keep]
    i=int(variant not in ('Fixed20','GeoFixed20'))
    m,active,origin=branch(src,i)
    if variant.startswith('Geo') or variant=='Prune20':
        load_live(s,t,m,active,i)
    if variant=='Prune20':
        m._opacity[m.get_opacity<.05]=-100.0
    assert torch.equal(m._semantic,merged._semantic[origin])
    return m,origin

def export(s,t,variant,out):
    assert variant!='Prune20'
    out=Path(out)
    if any((out/s).glob(t+'.*')):
        raise FileExistsError(out/s/(t+'.ply'))
    m,orig=field(s,t,variant)
    root=parent20(s,t,orig).cpu().numpy().astype('i4')
    ix=orig.cpu().numpy().astype('i4')
    h,x=ply(U16/s/(t+'.ply'))
    y=matrix(x[ix],m)
    assert sha(y[:,61:93])==sha(x[ix,61:93])
    info=save(out,s,t,h,y,root,dict(arm=variant,u16_index=sha(ix)))
    np.save(out/s/(t+'.u16.npy'),ix)
    return info

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--scene',choices=SCENES,required=True)
    p.add_argument('--teacher',choices=FIELDS,required=True)
    p.add_argument('--variant',choices=VARIANTS[:-1],required=True)
    p.add_argument('--dest',required=True)
    args=p.parse_args()
    driver=setup()
    print(export(args.scene,args.teacher,args.variant,args.dest))
