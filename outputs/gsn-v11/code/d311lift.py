"""Regenerate frozen ViT-L/16 point features from training cameras and pre-existing geometric rays only."""
from pathlib import Path
import os,sys,time,hashlib,json,gc,importlib.util
import numpy as np
import torch,timm
from PIL import Image
from safetensors.torch import load_file
from d311fetch import variants,D,cached
from model7 import PROJECT
from grid7 import plan,sample
from table6 import read,write
from input5_geometry import workspace
from u11lift import fit,proj,pull,u,b
spec=importlib.util.spec_from_file_location('frozen_rgb_gsn',PROJECT/'core/gsn_features/image_family.py')
adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
here=Path(__file__).resolve().parents[1]
v10=here.parent/'gsn-v10'
rays=Path(os.environ['D311_RAYS'])
out=D/'features';out.mkdir(exist_ok=True,parents=True)
run_m=here/'metrics'
variant='L'
repo,name,sz,digest=variants[variant]
arch=repo[0].removeprefix('timm/')
path=cached(variant)if cached(variant).exists()else D/variant/name
old={(r['scene'],int(r['view'])):r for r in read(v10/'metrics/r10_extract_dinov3.csv')}
meta={r['scene']:r for r in read(v10/'metrics/g10_rays.csv')}
def sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def load_teacher():
    assert path.stat().st_size==sz
    adapter._file(path,digest)
    m=timm.create_model(arch,pretrained=False,num_classes=0,dynamic_img_size=True)
    m.load_state_dict(load_file(path),strict=True)
    m=m.eval().requires_grad_(False)
    assert m.num_prefix_tokens==5 and tuple(m.patch_embed.patch_size)==(16,16)
    assert m.num_features==1024 and all(not p.requires_grad for p in m.parameters())
    free,total=torch.cuda.mem_get_info(0)
    if free<8*1024**3:raise RuntimeError(f'GPU free memory too low: {free}')
    torch.cuda.set_per_process_memory_fraction(2.6*1024**3/total,0)
    print('loaded',arch,'parameters',sum(p.numel()for p in m.parameters()),'free GiB',round(free/1024**3,3),flush=True)
    teacher=adapter.FrozenPatches('dinov3',m,'cuda')
    teacher.channels=m.num_features
    assert teacher.image_scale==1.
    return teacher
def ray_data(sc):
    with np.load(rays/(sc+'.npz'))as z:
        peak=z['peak'];xy=z['xy'];views=z['views'].tolist()
    m=meta[sc];assert (sha(peak),sha(xy))==(m['peak_sha'],m['xy_sha'])
    assert len(views)==15 and views==plan[sc]['train'] and set(views).isdisjoint(plan[sc]['test'])
    assert set(views)=={v for s,v in old if s==sc}
    with np.load(b.j.HERE/f'models/surface_{sc}.npz')as z:surface=z['surface']
    s_rec=json.loads((b.j.HERE/f'models/surface_{sc}.json').read_text())
    assert s_rec['views']==views and sha(surface)==s_rec['surface']
    ref=json.loads((v10/f'ply/{sc}/dinov3.json').read_text())
    n=ref['n'];assert peak.shape==(15,n) and surface.shape==(n,15) and xy.shape==(15,n,2)
    refdata=np.memmap(v10/'ply'/ref['path'],'<f4',mode='r',offset=ref['header'],shape=(n,110))
    assert sha(refdata[:,:61])==ref['geometry_sha'] and sha(refdata[:,61:93])==ref['feature_sha']
    assert np.array_equal(np.any(refdata[:,61:93]!=0,1),peak.max(0)>0)
    return views,peak,xy,surface.T,ref
def source(sc,v):
    with Image.open(workspace(sc)/'images_undistorted'/plan[sc]['files'][str(v)])as im:rgb=np.array(im.convert('RGB'))
    rec=old[sc,v];assert sha(rgb)==rec['source']
    ph,pw=adapter.patch_grid(*rgb.shape[:2],1.)
    assert (ph,pw)==(int(rec['H']),int(rec['W']))
    return rgb
def check_pixel_map(size,shape,xy):
    h,w=shape
    # A linear ramp has an analytic bilinear interpolation target, including border clamping.
    sample_xy=np.concatenate((xy[::max(1,len(xy)//2048)],np.array([[0.,0.],[size[1]-1.,size[0]-1.]])),0).astype('f4')
    assert np.all(xy<np.array([size[1],size[0]]))
    a=torch.stack([torch.arange(w,dtype=torch.float32)[None,:].expand(h,w),torch.arange(h,dtype=torch.float32)[:,None].expand(h,w)])
    got=sample(a,size,sample_xy).numpy()
    target=np.clip((sample_xy.astype('f8')+.5)*np.array([w/size[1],h/size[0]])-.5,0,[w-1,h-1])
    error=float(np.abs(got-target).max())
    assert error<2.e-5
    return error
def scene(sc,teacher,frames):
    start=time.monotonic()
    views,peak,xy,surface,ref=ray_data(sc)
    grids=[];sizes=[]
    for q,v in enumerate(views):
        rgb=source(sc,v);sz0=list(rgb.shape[:2]);ph,pw=adapter.patch_grid(*sz0,1.)
        err=check_pixel_map(sz0,(ph,pw),xy[q,peak[q]>0])
        if teacher is None:continue
        t=time.monotonic()
        grid=teacher.extract(rgb)['native'].cpu()
        dt=time.monotonic()-t
        assert tuple(grid.shape)==(1024,ph,pw) and grid.dtype==torch.float32
        # V10's immutable intermediate was float16 storage, then float32 read.
        compact=grid.half()
        assert torch.isfinite(compact).all()
        sizes.append(sz0);grids.append(compact.float())
        frames.append(dict(scene=sc,view=v,h=sz0[0],w=sz0[1],H=ph,W=pw,rgb=sha(rgb),feature_fp32=sha(grid.numpy()),feature_fp16=sha(compact.numpy()),channels=len(grid),alignment_px=err,seconds=dt,allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        del grid,compact
    if teacher is None:
        print('source and rays verified',sc,len(views),flush=True)
        return
    mu,W=fit(grids)
    assert mu.shape==(1024,) and W.shape==(32,1024)
    proj_grid=[u(proj(g,mu,W)) for g in grids]
    basis=run_m/f'd311_pca_{sc}.npz'
    np.savez_compressed(basis,mean=mu.numpy(),W=W.contiguous().numpy(),views=np.array(views))
    del grids
    a=pull(proj_grid,sizes,peak,surface,xy)
    assert a.dtype==np.dtype('<f4') and a.flags.c_contiguous and a.shape==(ref['n'],32)
    valid=peak.max(0)>0
    assert np.isfinite(a).all() and np.allclose(np.linalg.norm(a,axis=1),valid,atol=2.e-6)
    dest=out/f'{sc}_L.bin'
    tmp=dest.with_suffix('.part')
    a.tofile(tmp)
    assert sha(np.memmap(tmp,dtype='<f4',mode='r'))==sha(a)
    r=dict(scene=sc,mode='L',n=len(a),dimension=32,nonzero=int(valid.sum()),frames=len(views),sha=sha(a),geometry_sha=ref['geometry_sha'],previous_feature=ref['feature_sha'],peak_sha=sha(peak),xy_sha=sha(xy),surface_sha=sha(surface.T),mean_sha=sha(mu.numpy()),W_sha=sha(W.numpy()),model=repo[0],revision=repo[1],weight_sha=digest,weight_bytes=sz,source_sha=hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest(),torch=torch.__version__,timm=timm.__version__,device=torch.cuda.get_device_name(),elapsed=time.monotonic()-start)
    write(run_m/f'd311_sources_{sc}.csv',[r])
    tmp.replace(dest)
    print('ready',sc,len(a),r['nonzero'],r['sha'],round(r['elapsed'],2),'seconds',flush=True)
    return r
@torch.inference_mode()
def main(verify):
    torch.set_num_threads(3)
    teacher=None if verify else load_teacher()
    frames=[];records=[]
    for sc in ('scan97','scan24','room','garden','horse','truck','bonsai','lounge'):
        record=scene(sc,teacher,frames)
        if not verify:
            records.append(record)
            write(run_m/'d311_frames.csv',frames)
            write(run_m/'d311_sources.csv',records)
        gc.collect()
    if not verify:
        assert len(frames)==120 and len(records)==8
        assert set((r['scene'],r['view'])for r in frames)==set(old)
        assert torch.cuda.max_memory_reserved()<6*1024**3
        print('GPU peak MiB',torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20,flush=True)
if __name__=='__main__':main('--check' in sys.argv)
