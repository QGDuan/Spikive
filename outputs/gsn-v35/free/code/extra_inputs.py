"""Only optical point coordinates, photos and calibrated addresses — no mask fields or past graph."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import json,sys,numpy as np,hashlib
from concurrent.futures import ProcessPoolExecutor
L=Path(__file__).resolve().parents[1];Q=L.parent;O=Q.parent;H=O/'gsn-v34'
J=Path((_sp_data + '/gsn-v35'));E=J/'free/extra';P=J/'fit'
D=O/'gsn-v26/raw'
sys.path.insert(0,str(D/'code'))
import graph,rivals
from base import sha,read,hd,save
plan=read(Q/'metrics/plan.json')
def xyz(s,t='sam2'):
    assert t=='sam2'
    x=H/'current'/s
    m=read(x/'sam2.json')
    v=np.memmap(x/'sam2.ply',mode='r',dtype='<f4',offset=m['header'],shape=(m['n'],110))[:,:3].copy()
    assert m['xyz_sha']==sha(v)
    return v
def address(s):
    x=xyz(s);n=len(x)
    a=H/'current'/s;cam=read(a/'input.json')
    path=P/f'eval/rays/{s}.npz'
    with np.load(path)as m:
        assert set(m.files)=={'views','peak','xy'}
        xy=m['xy'];z=m['peak'];vs=m['views'].tolist()
    assert len(vs)==15 and vs==plan[s]['train'] and not set(vs)&set(cam['held']+cam['unused'])
    assert z.shape==(15,n)
    tab=np.full((n,15),-1,dtype='i4')
    for k,v in enumerate(vs):
        w,h=cam['cameras'][str(v)]['size'];ok=z[k]>0
        i,j=np.floor((xy[k,ok].astype('f8')+.5)*np.array([64./w,64./h])).astype('i4').T
        assert min(i.min(),j.min())>=0 and max(i.max(),j.max())<=63
        tab[ok,k]=k*4096+j*64+i
    best=np.stack([(np.where((1<<np.arange(15))[:,None]&p,z,-1)).argmax(0)for p in [0x5555,0x2aaa,0x7fff]]).astype('i4')
    np.savez(E/f'{s}.npz',xyz=x,obs=tab,best=best)
    graph.D=rivals.D=E;graph.xyz_of=rivals.xyz_of=xyz
    metrics=graph.run((s,'sam2'));rivals.build((s,'sam2'))
    save(L/f'metrics/extraGeometry/{s}.json',dict(xyz=sha(x),physicalGrid=sha(tab),physicalSource=hd(path),best=sha(best),valid=int((tab>=0).any(1).sum()),network=metrics,graph=hd(E/f'graph/{s}_sam2.npz'),rivals=hd(E/f'graph/{s}_sam2_rivals.npy')))
def encode():
    from PIL import Image
    import torch as t
    sys.path.insert(0,str(D/'extract'))
    import extract,inspect
    t.cuda.set_per_process_memory_fraction(.22)
    t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False;t.set_float32_matmul_precision('highest')
    assert hd(extract.MODELS['sam2'][1])==extract.MODELS['sam2'][2]
    f=extract.load('sam2','cuda');enc=inspect.getclosurevars(f).nonlocals['net'].image_encoder
    assert not enc.training and not any(v.requires_grad for v in enc.parameters())
    vals=[]
    def hook(mod,inp,out):
        assert out.shape==(1,64,64,1728);vals.append(out[0,:,:,1152:].contiguous())
    enc.trunk.blocks[43].attn.qkv.register_forward_hook(hook)
    with t.inference_mode():
        for s in plan:
            a=H/'current'/s;cam=read(a/'input.json');imgs={}
            folder=E/'layers'/s;folder.mkdir(exist_ok=True,parents=True)
            for v in plan[s]['train']:
                meta=cam['cameras'][str(v)]
                with Image.open(P/f'rgb/{s}/images_undistorted/{v}.png')as im:x=np.asarray(im.convert('RGB'))
                assert meta['rgb_sha']==sha(x) and v in cam['train']
                final=f(x,{});V=vals.pop().cpu().numpy()
                assert V.dtype==np.float32 and np.isfinite(V).all()
                np.save(folder/f'V43_{v}.npy',V)
                imgs[v]=dict(input=sha(x),V43=sha(V))
            save(L/f'metrics/extraLayers/{s}.json',dict(weight=extract.MODELS['sam2'][2],inputs=imgs))
            print(s,len(imgs),flush=True)
if __name__=='__main__':
    (E/'graph').mkdir(exist_ok=True,parents=True)
    if sys.argv[1]=='encode':encode()
    else:
        with ProcessPoolExecutor(6)as pool:list(pool.map(address,plan))

