"""Compile the bidirectional scale stencil with the same learned weights as local edges."""
from pathlib import Path
import sys

from design import *
R=Z
def build(s,arm):
    tag,raw,tab,flags,best,g0,hashes,loadms=load(s)
    src_base=Z/f'local/models/{tag}_{arm}'
    meta=read(src_base.with_suffix('.json'))
    assert meta['tokens']==hashes and meta['graph']==sha(g0) and meta['lookup']==sha(tab)
    t0=time.perf_counter()
    with np.load(src_base.with_suffix('.npz'))as data:old={k:data[k] for k in data.files}
    disk=R/f'work/contacts/{tag}_{arm}.npz'
    for wait in range(900):
        if disk.with_suffix('.json').exists():break
        time.sleep(1.)
    with np.load(disk)as table:src,dest,mode=table['src'],table['dest'],table['extension']
    diag=read(disk.with_suffix('.json'))
    assert hd(src_base.with_suffix('.json'))==diag['local'] and sha(mode)==diag['sha_type']
    assert sha(src)==diag['sha_src'] and sha(dest)==diag['sha_dst']
    x,g,kernels=map(cuda,(old['field'][:,:3],g0,old['kernel']))
    i,j,raw,obs,bits,choice=map(cuda,(src,dest,raw,tab,flags,best(ALL)))
    d=t.empty(j.shape,device='cuda',dtype=t.float32)
    ok=lib.calculate(raw.data_ptr(),256,obs.data_ptr(),bits.data_ptr(),choice.data_ptr(),ALL,i.data_ptr(),j.data_ptr(),1,j.numel(),d.data_ptr(),t.cuda.current_stream().cuda_stream)
    assert ok==0
    w=2*t.sigmoid(-d*meta['weights']['w'])*(d>=0)
    distance=t.empty_like(w)
    for a in t.arange(len(i),device='cuda').split(131072):
        w[a]*=(zonal(x,g,i[a],j[a])*kernels[i[a]]).sum(1)
        distance[a]=t.linalg.vector_norm(x[i[a]]-x[j[a]],dim=-1).clamp_min(1e-12).log()
    w=w.cpu().numpy();distance=distance.cpu().numpy();ok=w>0
    n=len(x)
    keys=np.r_[np.repeat(np.arange(n,dtype='i8'),np.diff(old['start']))*n+old['indices'],src[ok].astype('i8')*n+dest[ok]]
    order=keys.argsort(kind='stable')
    assert (np.diff(keys[order])>0).all()
    new=dict(field=old['field'],kernel=old['kernel'],start=np.r_[0,np.cumsum(np.bincount(keys//n,minlength=n))].astype('i4'))
    for k,extra in (('indices',dest),('mode',mode),('W',w),('distance',distance)):
        new[k]=np.concatenate([old[k],extra[ok]])[order]
    path=R/f'models/{tag}_{arm}'
    assert not path.with_suffix('.json').exists()
    np.savez(path.with_suffix('.npz'),**new)
    meta.update(fields={k:sha(a)for k,a in new.items()},sha=hd(path.with_suffix('.npz')),extension='paired',direct=int((mode[ok]==0).sum()),backward=int((mode[ok]==3).sum()),added=int(ok.sum()),
                from_checkpoint=hd(src_base.with_suffix('.json')),extra_s=time.perf_counter()-t0)
    save(path.with_suffix('.json'),meta)
    print(s,n,old['start'][-1],int(ok.sum()),round(meta['extra_s'],2),flush=True)
if __name__=='__main__':
    for s in SCENES:
        for field in ['Adaptive','Static','Fixed']:
            if not (Z/f'models/{s}_sam2_{field}.json').exists():build(s,field)
