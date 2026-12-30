"""Load every actual exported PLY into the original CUDA FHGS renderer.
Reproduce all multi8 held-view alpha hashes, RGB scores and available PNGs.
This verification command needs the original renderer, photographs and poses.
Export itself needs none of these.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gc,json,sys,time,tempfile
import numpy as np
import torch
from PIL import Image
from export8 import ROOT,STORE,TEMP,SCENES,ARMS,read_csv,write_csv,receipt,views,export,check,sha
from teacher6 import Teacher6

def setup():
    c=Teacher6('horse').cfg
    project=Path(c['project']);sys.path[:0]=[str(project),str(project/'libs')]
    import score_rbf as S
    driver=S.setup_device()
    torch.cuda.set_per_process_memory_fraction(1024*2**20/torch.cuda.get_device_properties(0).total_memory)
    return S,driver

def prepare(pair,tmp):
    sc,arm=pair;out=tmp/f'{sc}_{arm}.ply'
    for _ in range(600):
        if (STORE/sc/f'{arm}.json').is_file():break
        time.sleep(1)
    digest=export(sc,arm,out)
    return out,digest

@torch.no_grad()
def validate(S,sc,arm,td,p,digest):
    from multi8 import edge_f1
    from utils.training import ssim
    t=Teacher6(sc)
    record=receipt(sc,arm);rows=read_csv(views(sc,arm))
    check(digest==record['ply_sha256']and record['n']==t.n,'PLY provenance')
    check(record['held']==[int(x['view'])for x in rows],'hold-out set changed')
    torch.cuda.reset_peak_memory_stats()
    (td/'config.json').write_text(json.dumps(dict(t.cfg,model=str(p))))
    # dtu_scene.inputs assumes positive feature norm everywhere. A refined
    # field legitimately has a zero vector on receivers with no observed ray.
    # Read calibration separately and load the PLY using the exact same
    # GaussianModel loader as S.Renderer. Never replace missing features.
    from types import SimpleNamespace
    from dtu_scene import config
    from libs.colmap.colmap import read_cameras_binary,read_images_binary
    from cuda_check import from_ply,mkcam
    from core.renderer import render
    c=config(td/'config.json');workspace=c['workspace']
    cameras=read_cameras_binary(workspace/'cameras.bin')
    images=read_images_binary(workspace/'images.bin')
    cameras_by_id={}
    for im in images.values():
        a=cameras[im.camera_id]
        check(a.model=='PINHOLE','pose model')
        cameras_by_id[int(Path(im.name).stem)]=(im.name,int(a.width),int(a.height),a.params,im.qvec2rotmat(),im.tvec)
    m=from_ply(p,3)
    pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    bg=torch.zeros(3,device='cuda')
    check(m.active_sh_degree==3 and len(m._xyz)==t.n and m._xyz.is_cuda,'unexpected CUDA model')
    def cpu(x):return x.detach().cpu().numpy()
    check(sha(cpu(m._semantic))==record['feature_sha256'],'semantic bank changed during load')
    unobserved=int(np.sum(~cpu(m._semantic).any(1)))
    channels={
        'x':cpu(m._xyz)[:,0],'y':cpu(m._xyz)[:,1],'z':cpu(m._xyz)[:,2],
        'opacity':cpu(m._opacity).ravel()}
    for k,a in [('scale',m._scaling),('rot',m._rotation),('f_dc',m._features_dc[:,0]),
                ('f_rest',m._features_rest.transpose(1,2).flatten(1))]:
        array=cpu(a)
        for i in range(array.shape[1]):channels[f'{k}_{i}']=array[:,i]
    for k,a in channels.items():
        check(sha(a)==record['fields'][k],f'{sc}/{arm}: loaded {k} changed')
    result=[]
    for ref in rows:
        v=int(ref['view'])
        with Image.open(workspace/'images_undistorted'/cameras_by_id[v][0])as im:
            img=torch.from_numpy(np.array(im.convert('RGB'),dtype='u1')).permute(2,0,1).contiguous().cuda().float().div_(255.)
        cam=mkcam(workspace,cameras_by_id[v])
        cam._semantic_cuda_cache=torch.zeros((32,*img.shape[1:]),device='cuda')
        try:out=render(cam,m,pipe,bg)
        finally:cam._semantic_cuda_cache=None
        y=out['render'].clamp(0,1);alpha=out['rend_alpha']
        mask=(alpha>=.5).float().squeeze();low,high=mask.chunk(2,dim=0)
        data=dict(psnr=float(-10*torch.log10((y-img).square().mean())),ssim=float(ssim(y,img)),
                  mae=float((y-img).abs().mean()),coverage=float(mask.mean()),upper=float(low.mean()),
                  lower=float(high.mean()),edge_f1=float(edge_f1(y,img)))
        errors={'abs_'+k:abs(a-float(ref[k]))for k,a in data.items()}
        key=sha(cpu(alpha))
        check(key==ref['alpha_sha'],f'alpha drift {sc}/{arm}/{v}')
        check(max(errors.values())<2.e-5,f'RGB score drift {sc}/{arm}/{v}: {errors}')
        rgb=(cpu(y.permute(1,2,0))*255).round().astype('u1')
        image_sha=sha(rgb)
        if ref['click']=='1':
            with Image.open(views(sc,arm).parent/f'{arm}_{v}.png')as f:
                check(np.array_equal(rgb,np.asarray(f.convert('RGB'))),f'preview pixel mismatch {sc}/{arm}/{v}')
        result.append(dict(scene=sc,method=arm,view=v,click=int(ref['click']),n=t.n,
          zero_feature=unobserved,ply_sha256=digest,feature_sha256=record['feature_sha256'],alpha_sha256=key,
          rgb_sha256=image_sha,alpha_equal=1,png_checked=int(ref['click']),**data,**errors,
          cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20,
          cuda_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        del cam,out,mask,low,high,y,img,alpha
    return result

def run():
    S,driver=setup()
    pairs=[(sc,a)for sc in SCENES for a in ARMS]
    rows=[];t0=time.monotonic()
    with tempfile.TemporaryDirectory(dir=TEMP)as tmp,ThreadPoolExecutor(max_workers=1)as worker:
        td=Path(tmp);future=worker.submit(prepare,pairs[0],td)
        for j,(sc,a)in enumerate(pairs):
            p,signature=future.result()
            if j+1<len(pairs):future=worker.submit(prepare,pairs[j+1],td)
            data=validate(S,sc,a,td,p,signature)
            rows+=data
            print(sc,a,len(data),'max_score_drift',max(v for r in data for k,v in r.items()if k.startswith('abs_')),
                  'peak MiB',round(data[-1]['cuda_peak_mib']),'elapsed',round(time.monotonic()-t0,2),flush=True)
            write_csv(ROOT/'metrics/export8_reload.csv',rows)
            # p is an ephemeral file owned by this job. No stored or source
            # checkpoint is ever removed or changed by verification.
            p.unlink()
            gc.collect();torch.cuda.empty_cache()
    check(len(rows)==215 and sum(r['png_checked']for r in rows)==90,'incomplete coverage')
    print('complete',len(rows),flush=True)
if __name__=='__main__':run()
