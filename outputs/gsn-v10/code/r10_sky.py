"""Optional physically separate residual radiance beyond all visible splats.
Online geometry, labels, and Gaussian PLY values remain untouched.
"""
import torch,math,json,time,sys,tempfile,gc
import numpy as np
from pathlib import Path
from r10_train import ROOT,TMP,SCENES,base,device,boot,gt,loadp,get_params
from r10_eval import scores,unpack,save
from grid7 import plan
SKY=ROOT/'render/environment'
def design(R,v,trans):
    # SH2 on the *world* ray. Same basis and ordering as renderer times sqrt(4 pi).
    _,w,h,K,rotation,_=R.v[v]
    yy,xx=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    u=(xx+.5-w*.5)/float(K[0]);v=(yy+.5-h*.5)/float(K[1])
    cam=torch.stack((u,v,torch.ones_like(u)),2)
    world=torch.nn.functional.normalize(cam@torch.tensor(rotation,dtype=torch.float32,device='cuda'),dim=-1)
    x,y,z=world.unbind(2)
    a=math.sqrt(3.);b=math.sqrt(15.)
    return torch.stack((torch.ones_like(x),-a*y,a*z,-a*x,b*x*y,-b*y*z,math.sqrt(5.)*.5*(3*z.square()-1),-b*x*z,b*.5*(x.square()-y.square())),2).flatten(0,1)
def solve(stats):
    G=np.sum([a for a,b in stats],axis=0);H=np.sum([b for a,b in stats],axis=0)
    # Isotropic penalty equal to the information in one average camera.
    ridge=np.trace(G)/(9*len(stats))
    return np.linalg.solve(G+max(1.e-20,ridge)*np.eye(9),H)
def forward(R,v):
    img=gt(R,v);c=R.camera(v);c._semantic_cuda_cache=torch.zeros((32,*img.shape[1:]),device='cuda')
    try:out=R.render(c,R.m,R.pipe,R.bg)
    finally:c._semantic_cuda_cache=None
    trans=1.-out['rend_alpha'].reshape(-1,1)
    A=design(R,v,trans)
    target=(img-out['render']).flatten(1).T
    return out,img,A,target,trans
@torch.no_grad()
def run(sc,S,td):
    folder=SKY/sc;folder.mkdir(exist_ok=True,parents=True)
    if (folder/'views.csv').exists():return
    gate=ROOT/f'render/models/{sc}/reliability.json'
    for _ in range(1200):
        if gate.exists():break
        time.sleep(1)
    h,x=base.restore(sc,'rgb')
    t,R,train,held=boot(sc,S,td,h,x)
    rows=[];del x
    for method in ('v9_rgb','safe_rgb'):
        h,x=unpack(sc,method)
        loadp(x,get_params(R.m))
        info={}
        # No semantic route or labels. Lock geometry before the fit.
        for v in train:
            out,img,A,target,T=forward(R,v)
            D=A*T
            info[v]=((D.T@D/D.shape[0]).double().cpu().numpy(),(D.T@target/D.shape[0]).double().cpu().numpy())
            del out,img,A,target,T,D
        folds=[train[::2],train[1::2]]
        factor=[]
        for j in range(2):
            coeff=torch.tensor(solve([info[v]for v in folds[j]]),dtype=torch.float32,device='cuda')
            for v in folds[1-j]:
                out,img,A,target,T=forward(R,v)
                correction=T*(A@coeff).clamp(0.,1.)
                factor.append([float((target*correction).mean()),float(correction.square().mean())])
                del out,img,A,target,T,correction
        a,b=np.sum(factor,axis=0)
        strength=float(np.clip(a/max(b,1.e-20),0,1))
        B=solve([info[v]for v in train])
        record=dict(scene=sc,method=method,train=train,held=held,folds=folds,coefficients=B.tolist(),strength=strength,
                    basis='sqrt(4*pi) * 3DGS real SH l<=2, row vector from camera into world; rgb=strength*clip(Y@coefficients,0,1)',
                    parent=base.file_digest(h,x))
        base.write_file(folder/f'{method}.json',json.dumps(record,indent=2).encode())
        expected={int(row['view']):row for row in base.read_csv(ROOT/f'render/{sc}/{method}_views.csv')}
        coeff=torch.tensor(B,dtype=torch.float32,device='cuda')
        for v in held:
            out,img,A,target,T=forward(R,v)
            assert base.sha(out['rend_alpha'].cpu().numpy())==expected[v]['alpha_sha']
            correction=strength*T*(A@coeff).clamp(0.,1.)
            out['render']=out['render']+correction.T.reshape_as(img)
            q=scores(out,img)
            if v==held[0]:save(out['render'],folder/f'{method}_{v}.png')
            rows.append(dict(scene=sc,method=method,view=v,strength=strength,**q,
                **{f'd_{k}':q[k]-float(expected[v][k])for k in ['psnr','ssim','edge_f1','mae','coverage']}))
            del img,A,target,T,out,correction
        print(sc,method,round(strength,3),'delta',round(np.mean([z['d_psnr']for z in rows if z['method']==method]),5),flush=True)
    base.write_csv(folder/'views.csv',rows)
def summarize():
    rows=[];stats=[]
    for sc in SCENES:
        src=SKY/sc/'views.csv'
        if src.exists():rows.extend(base.read_csv(src))
    if not rows:return
    base.write_csv(ROOT/'metrics/r10_environment_views.csv',rows)
    for method in ('v9_rgb','safe_rgb'):
        subset=[r for r in rows if r['method']==method]
        for sc in SCENES:
            records=[r for r in subset if r['scene']==sc]
            if records:stats.append(dict(scene=sc,method=method,n=len(records),**{k:float(np.mean([float(x[k])for x in records]))for k in ('strength','psnr','ssim','mae','edge_f1','d_psnr','d_ssim','d_edge_f1','d_mae')}))
        per=[x for x in stats if x['method']==method]
        if len(per)==8:stats.append(dict(scene='eight',method=method,n=len(subset),**{k:float(np.mean([x[k]for x in per]))for k in list(per[0])[3:]}))
    base.write_csv(ROOT/'metrics/r10_environment.csv',stats)
if __name__=='__main__':
    S,driver=device()
    for sc in sys.argv[1:]or list(SCENES):
        with tempfile.TemporaryDirectory(dir=TMP)as d:run(sc,S,Path(d))
        summarize()
        gc.collect();torch.cuda.empty_cache()
