"""Official frozen v4-H summary adaptor applied once to each fused 3D descriptor."""
import os
import torch.nn.functional as F
from r4_lift import SC,D,R,sha,torch,np,json,time,write,ray
from r4_extract import checkpoint
from r4_fetch import BUILD,fetch
def load_head(key='v4h'):
    ck,_=checkpoint(key)
    from radio.adaptor_generic import GenericAdaptor
    spec=ck['args'].teachers[0]
    assert spec['name']=='siglip2-g' and spec['model']=='siglip2-g-384'
    ada={}
    for k,v in ck['state_dict'].items():
        for old,new in [('_heads.','summary.'),('_feature_projections.','feature.')]:
            for slot in ('0',spec['name']):
                prefix=old+slot+'.'
                if k.startswith(prefix):ada[new+k[len(prefix):]]=v.float()
    assert ada
    net=GenericAdaptor(ck['args'],spec,ada).head_mlp.eval().requires_grad_(False)
    print('summary',str(net),flush=True)
    cfg=dict(adaptor=spec,sha=fetch.weights[key][-1],head=str(net),model=ck['args'].model)
    if key=='v4h':
        (BUILD/'metrics/r4_alignment.json').write_text(json.dumps(cfg,indent=2))
    return net.cuda()

norm=lambda x:F.normalize(x,dim=-1)
@torch.inference_mode()
def latent(sc,head):
    # Use fixed train rays only. Pixel origin at a corner; grid_sample sees [-1,1].
    views,xy,peak=ray(sc)
    n=peak.shape[1]
    valid=peak.max(0)>0
    coeff=peak/np.maximum(peak.sum(0),1.e-15)
    a=torch.zeros((n,1280),device='cuda')
    norms=[]
    for j,v in enumerate(views):
        with np.load(D/f'grids/{sc}/{v}.npz')as g:
            grid=torch.from_numpy(g['native']).cuda().float()[None]
            h,w,_=g['rgb']
        norms.append(grid[0].flatten(1).norm(dim=0).median())
        p=torch.from_numpy((xy[j]/[w,h]*2-1).astype('f4')).cuda()
        weight=torch.from_numpy(coeff[j]).cuda()
        for start in range(0,n,32768):
            sl=slice(start,start+32768)
            x=F.grid_sample(grid,p[sl].view(1,1,-1,2),padding_mode='border',align_corners=False)[0,:,0].T
            a[sl].add_(x*weight[sl,None])
    idx=torch.from_numpy(np.flatnonzero(valid)).cuda()
    # Restore the native token scale after pooling before the nonlinear summary head.
    rms=torch.stack(norms).median()
    z=torch.cat([norm(head(norm(a[i])*rms)).half() for i in idx.split(8192)])
    del a
    assert z.shape==(len(idx),1536) and torch.isfinite(z).all()
    return n,idx,z
@torch.inference_mode()
def bank(sc,head):
    start=time.perf_counter()
    n,idx,z=latent(sc,head)
    # 1536 class-free spherical centers. This codebook is only a training cache.
    torch.manual_seed(11)
    k=1536
    centers=z[torch.randperm(len(idx),device='cuda')[:k]].float()
    for step in range(11):
        centers=norm(centers)
        inner=centers.T.half()
        code=torch.cat([(v@inner).argmax(-1) for v in z.split(8192)])
        if step==10:break
        sums=torch.zeros_like(centers)
        for i in range(0,len(z),32768):
            sums.index_add_(0,code[i:i+32768],z[i:i+32768].float())
        centers=torch.where(sums.norm(dim=-1,keepdim=True)>0,sums,centers)
    cos=torch.cat([(z[i:i+16384].float()*centers[code[i:i+16384]]).sum(1) for i in range(0,len(z),16384)])
    ids=np.zeros(n,'<u2')
    ids[idx.cpu().numpy()]=code.cpu().numpy()+1
    cent=np.zeros((k+1,z.size(1)),dtype='<f4')
    cent[1:]=centers.cpu().numpy()
    assert np.isfinite(cent).all()
    p=D/'banks'/f'{sc}.npz'
    np.savez(p.with_suffix('.partial.npz'),centers=cent,ids=ids)
    p.with_suffix('.partial.npz').replace(p)
    row=dict(scene=sc,n=n,seen=len(idx),mean_cos=float(cos.mean()),p10=float(cos.quantile(.10)),centroids=sha(cent),codes=sha(ids),seconds=time.perf_counter()-start,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    print(sc,row['mean_cos'],row['seconds'],row['peak_reserved_MiB'],flush=True)
    return row
if __name__=='__main__':
    import sys
    torch.cuda.set_per_process_memory_fraction(.4)
    if '--test'in sys.argv:
        print(load_head('v4')(torch.randn(1,1152,device='cuda')).shape)
    else:
        (D/'banks').mkdir(exist_ok=True)
        head=load_head()
        rows=[]
        for sc in SC:
            rows.append(bank(sc,head))
            write(BUILD/'metrics/r4_banks.csv',rows)
