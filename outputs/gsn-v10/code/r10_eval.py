"""Re-render archived and new models with the original CUDA renderer, fixed poses.
Only this program opens the 43 continuation holdouts.
"""
import time,tempfile,gc,sys,zipfile,argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from r10_pack import ROOT,STORE,V9,base,restore,SCENES,ARMS
from r10_train import device,boot,gt,loadp,matrix,get_params,TMP
from render9_pack import restore as old9
from render9_direction import restore as old9d
from archive5 import rebuild
from grid7 import plan
from multi8 import edge_f1
V5=ROOT.parent/'gsn-online'
V8=ROOT.parent/'gsn-split'
OLD=('raw','aligned','consensus','v8',*('v9_'+t for t in ARMS),'warm')
def unpack(sc,key):
    if key in ('raw','aligned'):
        with zipfile.ZipFile(V5/f'checkpoints/relief/{sc}.zip')as z:
            buf=rebuild(z);h=z.read('header');meta=json.loads(z.read('success.json'))
        assert base.sha(buf)==meta['model_sha256']
        x=np.frombuffer(buf,dtype='<f4',offset=len(h)).reshape(-1,110).copy()
        if key=='aligned':
            with np.load(V5/f'models/aligned_dc_relief_{sc}.npz')as z:x[:,6:9]=z['dc'].reshape(-1,3)
        return h,x
    if key=='consensus':
        h,x,*_=base.source(sc)
        with np.load(ROOT.parent/f'gsn-joint/render/consensus/{sc}.npz')as z:x[:,6:9]+=z['delta'][:,0]
        return h,x
    if key=='v8':return base.restore(sc,'rgb')
    if key.startswith('v9d_'):return old9d(sc,key[4:])[:2]
    if key.startswith('v9_'):return old9(sc,'trust_'+key[3:])[:2]
    return restore(sc,key)
def save(x,path):
    v=x.detach().clamp(0.,1.).permute(1,2,0).cpu().numpy()
    b=np.rint(v*255.).astype('u1')
    if path is not None:
        path.parent.mkdir(exist_ok=True,parents=True)
        Image.fromarray(b).save(path,compress_level=2)
    return base.sha(b)
def scores(out,img):
    from utils.training import ssim
    y=out['render'].clamp(0,1);a=out['rend_alpha']
    err=y-img
    edge=.5*(torch.diff(err,dim=1).abs().mean()+torch.diff(err,dim=2).abs().mean())
    return dict(psnr=float(-10*torch.log10(err.square().mean())),ssim=float(ssim(y,img)),mae=float(err.abs().mean()),
            edge_f1=float(edge_f1(y,img)),edge_mae=float(edge),alpha=float(a.mean()),coverage=float((a>=.5).float().mean()),alpha_sha=base.sha(a.cpu().numpy()))
@torch.no_grad()
def one(sc,S,td,methods):
    folder=ROOT/'render'/sc
    want=[k for k in methods if not (folder/f'{k}_views.csv').exists()]
    if not want:return
    h,x=base.restore(sc,'rgb')
    t,R,train,held=boot(sc,S,td,h,x)
    m=R.m;pp=get_params(m);del x
    refs={(r['method'],int(r['view'])):r for r in base.read_csv(V8/'metrics/multi8_views.csv')if r['scene']==sc}
    for key in ARMS:
        for r in base.read_csv(V9/f'render/{sc}/trust_{key}.csv'):refs['v9_'+key,int(r['view'])]=r
    for key in ARMS[1:]:
        for r in base.read_csv(V9/f'render/{sc}/direction_{key}.csv'):refs['v9d_'+key,int(r['view'])]=r
    photos={v:gt(R,v)for v in held}
    visited={int(r['view']):int(r['v5_visits'])for r in base.read_csv(ROOT/'metrics/r10_provenance.csv')if r['scene']==sc}
    for v,img in photos.items():
        if v in plan[sc]['test']and not (folder/f'reference_{v}.png').exists():save(img,folder/f'reference_{v}.png')
    for key in want:
        bare=key[5:]if key.startswith('safe_')else key
        if key in ('warm',*ARMS)or key.startswith('safe_'):
            if bare!=key:
                for _ in range(3600):
                    if (STORE/sc/'reliability.json').exists():break
                    time.sleep(1)
            p=STORE/sc/f'{bare}.json'
            for _ in range(3600):
                if p.exists():break
                time.sleep(1)
            rec=json.loads(p.read_text())
            assert rec['train']==train and rec['held']==held and not set(rec['semantic'])&set(held)
        hh,xx=unpack(sc,key);assert h==hh
        loadp(xx,pp);m._semantic=torch.from_numpy(xx[:,61:93].copy()).cuda()
        assert base.sha(matrix(xx,m))==base.sha(xx)
        ply_sha=base.file_digest(h,xx);feature_sha=base.sha(xx[:,61:93])
        assert not m._semantic.requires_grad
        del xx
        rows=[]
        for v in held:
            c=R.camera(v);img=photos[v]
            c._semantic_cuda_cache=torch.zeros((32,*img.shape[1:]),device='cuda')
            try:out=R.render(c,m,R.pipe,R.bg)
            finally:c._semantic_cuda_cache=None
            q=scores(out,img)
            lookup=dict(aligned='v5',consensus='consensus',v8='rgb').get(key,key)
            ref=refs.get((lookup,v))if key in ('aligned','consensus','v8')or key.startswith(('v9_','v9d_'))else None
            diff=-1.
            if ref:
                diff=max(abs(float(ref[a])-q[a])for a in ('psnr','ssim','mae','edge_f1','coverage'))
                assert ref['alpha_sha']==q['alpha_sha']and diff<2.e-5,(sc,key,v,diff)
            keep=v in plan[sc]['test']and not key.startswith('v9d_')and key not in ARMS[1:]and key not in ('aligned','consensus','v9_sam1','v9_sam2','v9_dinov3','v9_radio')
            rgb_sha=save(out['render'],folder/f'{key}_{v}.png'if keep else None)
            rows.append(dict(scene=sc,method=key,view=v,click=int(v in plan[sc]['test']),v5_visits=visited[v],pixels=img.shape[-1]*img.shape[-2],**q,
                rgb_sha=rgb_sha,ply_sha=ply_sha,feature_sha=feature_sha,prior_diff=diff,preview=int(keep)))
            del out
        base.write_csv(folder/f'{key}_views.csv',rows)
        print(sc,key,len(rows),'dB %.6f'%np.mean([r['psnr']for r in rows]),'SSIM %.7f'%np.mean([r['ssim']for r in rows]),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--methods',default=','.join(OLD))
    parser.add_argument('--scenes',default=','.join(SCENES))
    args=parser.parse_args()
    S,driver=device()
    for sc in args.scenes.split(','):
        with tempfile.TemporaryDirectory(dir=TMP)as td:one(sc,S,Path(td),args.methods.split(','))
        gc.collect();torch.cuda.empty_cache()
