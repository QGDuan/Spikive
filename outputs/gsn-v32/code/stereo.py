"""Photometric plane sweep + symmetric depth consistency using only registered training RGB."""
from surface import *
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

def load(s):
    p,c=read_plan(s);v=CONFIG['d_'+s]
    frames=calibrated(s,c,p,v['train'])
    addframes(s,c,frames,'_safe')
    assert not set(v['held']+v['unused'])&frames.keys()
    return p,{i:c[i] for i in frames},frames

def pairs(C,R,extent,n):
    d=np.linalg.norm(C[:,None]-C[None],axis=2)/extent
    a=np.arccos(np.clip(R[:,2]@R[:,2].T,-1,1))
    # Cover camera origins and look directions without over-sampling video bursts.
    q=d+.45*a
    selected=[np.argmin((q*q).mean(axis=1))]
    best=q[selected[0]].copy()
    while len(selected)<min(len(C),n):
        best[selected]=-1;idx=np.argmax(best)
        selected.append(idx);best=np.minimum(best,q[idx])
    sel=np.ix_(selected,selected)
    score=np.abs(np.log(.001+d[sel]/.097)) + 3.5*a[sel]+d[sel]
    np.fill_diagonal(score,1e6)
    return selected,score.argsort(axis=1)[:,:4]

def normgray(x):
    g=x.mean(1,keepdim=True)
    avg=F.avg_pool2d(g,7,1,3,count_include_pad=False)
    diff=g-avg
    std=F.avg_pool2d(diff**2,7,1,3,count_include_pad=False).clamp_min(0.).sqrt()
    return torch.cat((g,diff/(.025+std)*.09),1),std[:,0]

def plan(s,c,frames,extent,n,width):
    ids=list(frames)
    R=np.array([np.array(c[k]['R']).reshape(3,3) for k in ids]);T=np.array([c[k]['T'] for k in ids]);C=-(R.transpose(0,2,1)@T[:,:,None])[:,:,0]
    sel,idx=pairs(C,R,extent,n)
    ids=[ids[i]for i in sel];R=R[sel];C=C[sel]
    w=width;h=round(width*np.median([c[k]['size'][1]/c[k]['size'][0] for k in ids]))
    fx,fy=np.array([[c[k]['K'][j]*[w,h][j]/c[k]['size'][j] for j in range(2)]for k in ids]).T
    rgb=tensor(np.stack([cv2.resize(frames[k][1],(w,h),interpolation=cv2.INTER_AREA)for k in ids])).permute(0,3,1,2).contiguous()/255.
    # Frustum in grid_sample coordinates. x_cam=R(x_world-C), p=(x/z,y/z)
    A=R.copy();A[:,0]*=(2*fx/w)[:,None];A[:,1]*=(2*fy/h)[:,None]
    x,y=np.meshgrid((np.arange(w)+.5)*2/w-1,(np.arange(h)+.5)*2/h-1)
    pix=tensor(np.stack([x,y,np.ones_like(x)],axis=2)).reshape(-1,3)
    return ids,idx,rgb,tensor(C),tensor(A),tensor(np.linalg.inv(A)),pix,tensor(fx),R

def sweep(geo,centers,img,tex,idx,A,inv,pix,depths=112):
    n,_,h,w=img.shape;zmaps=[];costs=[]
    # Estimate the foreground depth interval using the old 3D field visible to each train camera.
    xyz=geo[::max(len(geo)//12000,1)]
    uvz=(xyz[None]-centers[:,None])@A.transpose(1,2)
    depth=uvz[:,:,2]
    valid=(depth>.22)&(uvz[:,:,:2].abs()<depth[:,:,None]).all(2)
    limits=torch.nanquantile(depth.masked_fill(~valid,float('nan')),tensor([.025,.975]),dim=1)
    near=(limits[0]*.65).clamp(.25,7.).nan_to_num(1.5)
    far=torch.maximum(limits[1]*2.,near*4.).clamp_max(160.).nan_to_num(50.)
    iv0=far.reciprocal()
    step=(near.reciprocal()-iv0)/(depths-1)
    planes=torch.arange(depths,device='cuda').float()[:,None,None]
    for i,j in enumerate(idx):
        m=len(j);aj=A[j]
        dirs=(pix@inv[i].T).expand(m,-1,-1)@aj.transpose(1,2)
        b=(aj@(centers[i]-centers[j])[:,:,None]).transpose(1,2)
        # Homographies H(1/d)=A_j A_i^-1 + A_j(C_i-C_j)e_3^t/d
        im=img[j]
        costslices=[]
        for slab in planes.split(28):
            uv=dirs[:,None]+(iv0[i]+slab*step[i])[None]*b[:,None]
            grid=uv[...,:2]/uv[...,2:].clamp_min(.00001)
            invalid=(grid.abs()>1.).any(dim=3)|(uv[...,2]<=0)
            warped=F.grid_sample(im,grid.reshape(m,-1,w,2),mode='bilinear',align_corners=False)
            d=(warped-img[i].repeat(1,len(slab),1)).abs().sum(1).view(m,len(slab),h,w)
            d=d.masked_fill(invalid.view_as(d),1.)
            d=F.avg_pool2d(d,5,1,2,count_include_pad=False)
            # robust middle pair: one source may occlude, one may be ambiguous
            v=d.min(0).values
            d=(d.sum(0)-d.max(0).values-v*.5)/(m-1.5)
            costslices.append(d)
        cost=torch.cat(costslices)
        best,k=cost.min(dim=0)
        alt=cost.masked_fill((planes-k[None]).abs()<3.,5.).amin(0)
        center=k.clamp(1,depths-2).unsqueeze(0)
        lo=cost.gather(0,center-1)[0];hi=cost.gather(0,center+1)[0]
        off=(.5*(lo-hi)/(lo+hi-2*best).clamp_min(.00001)).clamp(-.5,.5)
        z=(iv0[i]+(k+off)*step[i]).reciprocal()
        conf=((alt-best)/alt.clamp_min(.0001)).clamp(0,1)*(.5+tex[i]*10).clamp_max(1.)
        conf=conf.masked_fill((k==0)|(k==depths-1)|(best>.13)|(tex[i]<.007),0.)
        zmaps.append(z);costs.append(conf)
    return torch.stack(zmaps),torch.stack(costs),limits

def fuse(geo,p,seed,ids,idx,rgb,C,A,inv,pix,fx,R):
    img,tex=normgray(rgb)
    z,conf,limits=sweep(geo,C,img,tex,idx,A,inv,pix)
    n,h,w=z.shape;buf=[];stats=[]
    for i,j in enumerate(idx):
        world=(pix@inv[i].T)*z[i].view(-1,1)+C[i]
        uvz=(world[None]-C[j,None])@A[j].transpose(1,2)
        uv=uvz[:,:,:2]/uvz[:,:,2:].clamp_min(.00001)
        other=F.grid_sample(torch.stack([z[j],conf[j]],dim=1),uv[:,:,None],align_corners=False,mode='nearest')[:,:,:,0]
        pt=(torch.cat([uv,torch.ones_like(uv[:,:,:1])],2)@inv[j].transpose(1,2))*other[:,0,:,None]+C[j,None]
        back=(pt-C[i])@A[i].T
        err=(back[:,:,:2]/back[:,:,2:].clamp_min(.00001)-pix[None,:,:2])*(w/2)
        ok=(err.norm(dim=2)<1.15)&((other[:,0]-uvz[:,:,2]).abs()<.04*uvz[:,:,2])&(other[:,1]>.018)
        hits=ok.sum(0)
        good=(hits>=1)&(conf[i].flatten()>.045)
        score=conf[i].flatten()*(1.+hits.float()*.5)
        good&=(hits>=2)|(score>.17)
        stats.append(good.sum())
        # retain original camera-facing tangent basis. Later all rotations are learnable.
        buf.append(torch.cat([world,rgb[i].permute(1,2,0).reshape(-1,3),z[i].reshape(-1,1)/fx[i],
                              score[:,None],torch.full_like(score[:,None],i)],1)[good])
    data=from_tensor(torch.cat(buf))
    return data,from_tensor(torch.stack(stats)),from_tensor(limits)
def generate(s,args,output='seeds_safe'):
    dest=N/output/s
    if (dest/'info.json').exists():return
    dest.mkdir(exist_ok=True,parents=True);start=time.monotonic()
    p,c,frames=load(s)
    src=U/'long'/s/'sam2.ply';base=Scene(src)
    opts=plan(s,c,frames,p['extent'],args.count,args.width)
    ids=opts[0];R=opts[-1];del frames
    print(s,'train',len(c),'refs',len(ids),'setup',round(time.monotonic()-start,1),flush=True)
    data,stats,limits=fuse(base.xyz,p,src,*opts)
    print(s,'consistent',len(data),'elapsed',round(time.monotonic()-start,1),flush=True)
    # Area sampling, suppress redundant observations in the same small voxel.
    rng=np.random.default_rng(3206)
    if len(data):
        ix=rng.permutation(len(data))
        loc=np.floor(data[ix,:3]/(.00085*p['extent'])).astype(np.int64)
        _,take=np.unique(loc@np.array([73856093,19349663,83492791],np.int64),return_index=True)
        data=data[ix[take]]
    vox=len(data)
    if len(data)>args.max: data=data[rng.choice(len(data),args.max,replace=False)]
    q=Rotation.from_matrix(R.transpose(0,2,1)).as_quat()[:,[3,0,1,2]]
    a=dict(xyz=data[:,:3],rgb=data[:,3:6],pitch=data[:,6],score=data[:,7],
           quat=q[data[:,8].astype(int)].astype('f'),view=np.asarray(ids)[data[:,8].astype(int)])
    path=dest/'rgb.npz';np.savez(path,**a)
    write(dest/'info.json',dict(scene=s,train=list(c),views=ids,buddies=opts[1].tolist(),limit=limits.tolist(),matches=stats.tolist(),unique=vox,seeds=len(data),
         elapsed=time.monotonic()-start,hash=sha(path.read_bytes()),args=vars(args)))
    print(s,'export',vox,len(data),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--scenes',nargs='+',default=SCENES,choices=SCENES)
    a.add_argument('--width',type=int,default=320)
    a.add_argument('--count',type=int,default=74)
    a.add_argument('--max',type=int,default=290000)
    args=a.parse_args();cv2.setNumThreads(1);torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.18)
    with torch.no_grad():
        for s in args.scenes:generate(s,args);torch.cuda.empty_cache()

