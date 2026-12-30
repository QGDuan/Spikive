"""Photometric refinement at the existing calibrated world anchors. Each Gaussian keeps its true ID."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import math,sys,time,hashlib,json,os,random,cv2
import numpy as np
from PIL import Image
import torch,torch.nn.functional as F
U=Path(__file__).resolve().parents[1];Z=U.parent
X=Path((_sp_data + '/gsn-v26/sam2'))
G=Z.parents[1]/'work/interactive/corrected'
sys.path[:0]=[str(G/'libs/non_diff_mechanism'),str(G),str(G/'libs')]
import non_diff_mechanism as lib
from core.camera import Camera
from utils.training import ssim
from libs.colmap import colmap
assert str(G) in lib._C.__file__
def read(p):return json.loads(p.read_bytes())
def write(p,obj):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else np.ascontiguousarray(x)).hexdigest()
def tensor(x):return torch.as_tensor(np.array(x,copy=True,order="C"),device='cuda',dtype=torch.float32)
def from_tensor(t):return t.detach().cpu().numpy()
def image(t):return tensor(t).permute(2,0,1).contiguous()/255.
def read_plan(scene):
    p=read(X/scene/'camera.json');raw=read(Z/'frontier/objects/unused.json')['d_'+scene]
    cams={int(v):r for v,r in {**p['cameras'],**raw}.items()};assert len(cams)==p['registered']
    return p,cams
def calibrated(scene,cams,p,train):
    base=Path(p['base']);sp=base.parent
    if not (sp/'cameras.bin').is_file():sp=sp/'sparse'
    cs=colmap.read_cameras_binary(sp/'cameras.bin')
    pos={v.name:v for v in colmap.read_images_binary(sp/'images.bin').values()}
    out={}
    for idx in train:
        c=cams[idx];path=base/c['name'];m=cs[pos[c['name']].camera_id]
        assert m.model=='PINHOLE' and sha(path.read_bytes())==c['file_sha']
        w,h=m.width,m.height;fx,fy,cx,cy=m.params
        x0,y0=round(max(0,2*cx-w)),round(max(0,2*cy-h))
        rw,rh=round(2*min(cx,w-cx)),round(2*min(cy,h-cy))
        full=np.ascontiguousarray(np.asarray(Image.open(path).convert('RGB'))[y0:y0+rh,x0:x0+rw])
        small=cv2.resize(full,tuple(c['size']),interpolation=cv2.INTER_AREA)
        assert sha(small)==c['rgb_sha'] and full.shape[:2]==(rh,rw)
        out[idx]=[small,full,dict(c,size=[rw,rh],K=[float(fx),float(fy),rw/2,rh/2])]
    return out
def setting(c,degree):
    w,h=c['size'];fx,fy,cx,cy=c['K']
    cam=Camera(0,np.array(c['R']).reshape(3,3).T,np.array(c['T']),2*math.atan(w/(2*fx)),2*math.atan(h/(2*fy)),width=w,height=h,device=torch.device('cuda'))
    return lib.GaussianRasterizationSettings(image_width=w,image_height=h,tanfovx=w/(2*fx),tanfovy=h/(2*fy),
        viewmatrix=cam.world_view_transform,projmatrix=cam.full_proj_transform,campos=cam.camera_center,
        bg=torch.zeros(3,device='cuda'),sh_degree=degree,prefiltered=False,debug=False,scale_modifier=1.)
class Scene:
    def __init__(self,path):
        meta=read(path.with_suffix('.json'));n=meta['n'];off=meta['header']
        assert sha(path.read_bytes())==meta['ply_sha'] and off+n*440==path.stat().st_size
        with path.open('rb')as f:self.header=f.read(off)
        self.base=np.memmap(path,dtype='<f4',mode='r',offset=off,shape=(n,110))
        self.n=n;self.xyz=tensor(self.base[:,:3]);self.dummy=torch.zeros((n,3),device='cuda')
        self.dc=torch.nn.Parameter(tensor(self.base[:,6:9])[:,None,:])
        self.rest=torch.nn.Parameter(tensor(self.base[:,9:54].reshape(-1,3,15).transpose(0,2,1)))
        self.op=torch.nn.Parameter(tensor(self.base[:,54:55]))
        self.radius=torch.nn.Parameter(tensor(self.base[:,55:57]))
        self.quat=torch.nn.Parameter(tensor(self.base[:,57:61]))
        self.empty=torch.zeros((n,49),device='cuda')
        self.zeros={}
    def render(self,settings):
        s=(settings.image_height,settings.image_width)
        if s not in self.zeros:self.zeros[s]=torch.zeros((32,*s),device='cuda')
        r=lib.GaussianRasterizer(raster_settings=settings,feature_map_gt=self.zeros[s])
        y,_,aux=r(means3D=self.xyz,means2D=self.dummy,shs=torch.cat((self.dc,self.rest),dim=1),
                opacities=self.op.sigmoid(),scales=self.radius.exp(),rotations=F.normalize(self.quat,dim=1),
                semantic_feature=self.empty[:,:32].contiguous(),snn_sh_weights=self.empty[:,32:48].contiguous(),
                snn_thresholds=self.empty[:,48:].contiguous())
        return y,aux[1]
    def export(self,path):
        data=self.base.copy()
        data[:,6:9]=from_tensor(self.dc[:,0])
        data[:,9:54]=from_tensor(self.rest.transpose(1,2).flatten(1))
        data[:,54:55]=from_tensor(self.op);data[:,55:57]=from_tensor(self.radius)
        data[:,57:61]=from_tensor(self.quat)
        assert np.isfinite(data).all()
        assert np.array_equal(self.base[:,:6],data[:,:6]) and np.array_equal(self.base[:,61:],data[:,61:])
        path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.part')
        with tmp.open('wb')as fd:
            fd.write(self.header);fd.write(data.tobytes())
        tmp.replace(path)
        meta=dict(scene=path.parent.name,teacher='sam2',n=len(data),header=len(self.header),feature_sha=sha(data[:,61:93]),
                  ply_sha=sha(path.read_bytes()),xyz_sha=sha(data[:,:3]),frozen=True,sh_degree=3)
        write(path.with_suffix('.json'),meta)
        return meta
def metrics(im,gt,alpha):
    out=im.clamp(0,1)
    return dict(psnr=float(-10.*torch.log10(F.mse_loss(out,gt))),ssim=float(ssim(out,gt)),
          coverage=float((alpha>=.5).float().mean()),mae=float((out-gt).abs().mean()))
def pic(im):return np.uint8(from_tensor(im.permute(1,2,0).clamp(0,1))*255.+.5)
def train(s,split,smoke=False):
    cfg=split['d_'+s];p,cams=read_plan(s)
    views=cfg['train'];held=p['held'];source=X/s/'sam2.ply'
    dest=U/('work/smoke' if smoke else 'fields')/s
    if (dest/'metrics.json').is_file():return
    dest.mkdir(exist_ok=True,parents=True)
    assert set(views).isdisjoint(set(held)|set(cfg['unused'])) and set(p['train']).issubset(set(views))
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    m=Scene(source);frames=calibrated(s,cams,p,views)
    rates=[(m.dc,.003),(m.rest,.00025),(m.op,.014),(m.radius,.0025),(m.quat,.0007)]
    opt=torch.optim.Adam([dict(params=[v],lr=lr) for v,lr in rates],eps=1e-15,fused=True)
    rng=np.random.default_rng(29129)
    seq=[];log=[];tick=0
    steps=[6,6]if smoke else [512,1024]
    t0=time.monotonic()
    for stage,rounds in enumerate(steps):
        tensors={v:image(frames[v][stage]) for v in views}
        settings={v:setting(cams[v] if stage==0 else frames[v][2],3) for v in views}
        schedule=np.concatenate([rng.permutation(views)for _ in range(rounds//len(views)+1)])[:rounds]
        for i in schedule.tolist():
            seq.append(i);gt=tensors[i];tick+=1
            for group,(_,lr) in zip(opt.param_groups,rates):group['lr']=lr*(.1+.9*.5*(1+math.cos(math.pi*tick/sum(steps))))
            opt.zero_grad(set_to_none=True)
            pred,alpha=m.render(settings[i])
            # L1 + structural error. High-resolution fine pass retains a coarse image constraint.
            l=(pred-gt).abs().mean()
            a=pred if stage==0 else F.avg_pool2d(pred,2)
            b=gt if stage==0 else F.avg_pool2d(gt,2)
            loss=.8*l+.2*(1-ssim(a,b))
            loss.backward()
            opt.step()
            if tick%256==0 or tick==sum(steps):
                row=dict(step=tick,high=bool(stage),l1=float(l.detach()),loss=float(loss.detach()),sec=time.monotonic()-t0)
                assert math.isfinite(row['loss'])
                log.append(row)
        del tensors,settings
    assert not set(seq)&set(held)
    meta=m.export(dest/'sam2.ply')
    # All weights now fixed. Read independent test images only for reporting.
    old=Scene(source)
    records=[]
    with torch.no_grad():
        for i in held:
            rgb=np.asarray(Image.open(X/s/f'{i}.png').convert('RGB'))
            assert sha(rgb)==cams[i]['rgb_sha']
            gt=image(rgb.copy());view=setting(cams[i],3)
            y0,a0=old.render(view);y1,a1=m.render(view)
            r0=metrics(y0,gt,a0);r1=metrics(y1,gt,a1)
            records.append(dict(view=i,base=r0,refined=r1))
            panel=np.concatenate([rgb,pic(y0),pic(y1)],axis=1)
            Image.fromarray(panel).save(dest/f'{i}.png')
    stats=dict(scene=s,steps=steps,logs=log,source=sha(source.read_bytes()),cloud=meta['ply_sha'],ids=meta['xyz_sha'],
        frozen=meta['feature_sha'],n=m.n,timer_s=time.monotonic()-start,train_s=log[-1]['sec'],train=views,exclude=cfg['unused'],
        order=sha(np.asarray(seq,'i4')),held=records,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(dest/'metrics.json',stats)
    print(s,m.n,len(views),round(stats['timer_s'],2),round(stats['peak_mib']),[round(np.mean([r[x]['psnr']for r in records]),3)for x in ['base','refined']],flush=True)
if __name__=='__main__':
    smoke='--smoke' in sys.argv
    cv2.setNumThreads(1);torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.40)
    split=read(U/'metrics/train.json') if not smoke else {'d_Barn':dict(train=read_plan('Barn')[0]['train'],unused=[])}
    for t in split:
        train(t[2:],split,smoke)
        torch.cuda.empty_cache()

