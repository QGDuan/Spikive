"""Frozen native spatial outputs only. No mask, decoder, fit, projection or feature resampling."""
from __future__ import annotations
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[5]))
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RAW = HERE.parent
OUT = HERE.parents[2]
G = Path(_sp_project)
CACHE = Path.home() / ".cache/GaussianNeurons"
IMG = CACHE / "image_family"
PLAN = OUT / "gsn-features/plan.json"
CAM = OUT / "gsn-v23/objects/cameras.json"
RGB_HASH = OUT / "gsn-features/metrics/grids_sam1.csv"
MODELS = {
    'sam1': ('SAM ViT-H', G/'libs/segment_anything/sam_vit_h_4b8939.pth',
             'a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e',
             256, 'image_encoder(rgb_preprocessed)'),
    'sam2': ('SAM2.1 Hiera Large', CACHE/'sam/sam2.1_hiera_large.pt',
             '2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318',
             256, 'image_encoder(rgb_preprocessed)[vision_features]'),
    'dinov3': ('vit_large_patch16_dinov3.lvd1689m', IMG/'vit_large_patch16_dinov3.lvd1689m/model.safetensors',
               '45172f209c9583c40538afc26b60a07033e6fcc2e8c30228338e6b2e932e7941',
               1024, 'forward_features(rgb_preprocessed)[:,num_prefix_tokens:]'),
    'radio': ('c-radio_v4-h', IMG/'C-RADIOv4-H/c-radio_v4-h_half.pth.tar',
              'bace44df72e750bc8555ea6979cc19d1a87e12ade89582edfe090513d5d6aab9',
              1280, 'radio_model(rgb)[1] spatial tokens; feature_normalizer is Identity'),
}


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def records():
    plan = json.loads(PLAN.read_text())
    cams = json.loads(CAM.read_text())
    assert set(plan) == set(cams) and len(cams) == 8
    # Only historical source-RGB digests, no feature, label or mask records.
    with RGB_HASH.open(encoding='utf-8-sig') as f:
        rgbs = {(r['scene'],int(r['view'])): r['source'] for r in csv.DictReader(f) if r['train']=='1'}
    cam_sha = digest(CAM)
    plan_sha = digest(PLAN)
    rows = []
    for s, d in plan.items():
        trained = {int(c['view']): c for c in cams[s] if c['trained']}
        assert len(trained) == len(d['train']) == 15 and set(trained) == set(d['train'])
        assert not set(trained).intersection(d['test'])
        for v in d['train']:
            c = trained[v]
            p = Path(c['source'])
            assert p.name == d['files'][str(v)] and digest(p) == c['sha256'], p
            w,h = c['size']
            rows.append(dict(scene=s,view=v,width=w,height=h,source=str(p),source_sha256=c['sha256'],
                             source_rgb_sha256=rgbs[s,v],source_hw=[h,w],train=True,
                             cameras_sha256=cam_sha,plan_sha256=plan_sha))
    assert len(rows) == len(rgbs) == 120
    return rows


def rgb_of(r):
    with Image.open(r['source']) as im:
        rgb = np.array(im.convert('RGB'))
    assert rgb.shape == (*r['source_hw'],3) and rgb.dtype == np.uint8
    assert hashlib.sha256(rgb).hexdigest() == r['source_rgb_sha256'], r['source']
    return rgb


def metadata(t,r):
    name,path,sha,c,tap = MODELS[t]
    h,w = r['source_hw']
    if t == 'sam1':
        scale = 1024 / max(h,w)
        rh,rw = int(h*scale+.5), int(w*scale+.5)
        ih,iw = 1024,1024
    elif t == 'sam2':
        rh,rw = ih,iw = 1024,1024
    else:
        rh,rw = ih,iw = [16*max(1,int(n/16+.5)) for n in (h,w)]
    return dict(**r, teacher=t,model=name,checkpoint=str(path),weight_sha256=sha,checkpoint_sha256=sha,
                extraction_sha256=digest(__file__),tap=tap,shape=[ih//16,iw//16,c],dtype='float32',layout='HWD',
                input_hw=[ih,iw],resized_hw=[rh,rw],padding_ltrb=[0,0,iw-rw,ih-rh],valid_hw=[rh/16,rw/16],
                valid_uv=[0,0,rw/iw,rh/ih],stride=16,feature_postprocess='none',
                map_xy='x_index=floor((x+0.5)*valid_hw[1]/width), y_index=floor((y+0.5)*valid_hw[0]/height)')


def destination(m):
    return RAW/'tokens'/m['teacher']/f"{m['scene']}_{m['view']}.npy"


def good(m):
    p = destination(m)
    try:
        meta = json.loads(p.with_suffix('.json').read_text())
        if any(meta[k]!=v for k,v in m.items()) or meta['sha256'] != digest(p):
            return False
        a = np.load(p,mmap_mode='r',allow_pickle=False)
        return (list(a.shape) == m['shape'] and str(a.dtype)==m['dtype'] and a.flags.c_contiguous
                and np.isfinite(a).all() and hashlib.sha256(a).hexdigest()==meta['data_sha256'])
    except (OSError, KeyError, TypeError, ValueError, EOFError):
        return False


def save(m,z):
    assert z.flags.c_contiguous and list(z.shape)==m['shape'] and str(z.dtype)==m['dtype']
    assert np.isfinite(z).all()
    p = destination(m)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp = p.with_suffix('.npy.part')
    with tmp.open('wb') as f:
        np.save(f,z,allow_pickle=False)
    sha = digest(tmp)
    meta = dict(**m,sha256=sha,file_sha256=sha,data_sha256=hashlib.sha256(z).hexdigest())
    js = p.with_suffix('.json.part')
    js.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    os.replace(tmp,p)
    os.replace(js,p.with_suffix('.json'))


def load(t,device):
    import torch
    import torch.nn.functional as F
    name,path,_,channels,_ = MODELS[t]
    if t=='sam1':
        sys.path[:0]=[str(G/'libs'),str(G)]
        from segment_anything import sam_model_registry
        from segment_anything.utils.transforms import ResizeLongestSide
        net=sam_model_registry['vit_h'](checkpoint=str(path))
        prep=ResizeLongestSide(net.image_encoder.img_size)
        def encode(rgb,m):
            a=prep.apply_image(rgb)
            assert list(a.shape[:2]) == m['resized_hw']
            x=torch.as_tensor(a,device=device).permute(2,0,1).contiguous()[None]
            return net.image_encoder(net.preprocess(x))[0].permute(1,2,0)
    elif t=='sam2':
        sys.path[:0]=[str(CACHE/'sam/official'),str(CACHE/'sam/pkgs')]
        from sam2.build_sam import build_sam2
        from sam2.utils.transforms import SAM2Transforms
        net=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml',str(path),device='cpu',mode='eval',apply_postprocessing=False)
        prep=SAM2Transforms(resolution=net.image_size,mask_threshold=0.)
        def encode(rgb,m):
            x=prep(rgb)[None].to(device)
            return net.image_encoder(x)['vision_features'][0].permute(1,2,0)
    else:
        if t=='dinov3':
            import timm
            from safetensors.torch import load_file
            net=timm.create_model(name,pretrained=False,num_classes=0,dynamic_img_size=True)
            net.load_state_dict(load_file(path),strict=True)
            assert net.num_prefix_tokens==5 and tuple(net.patch_embed.patch_size)==(16,16)
        else:
            from unittest.mock import patch
            pkg=IMG/'RADIO-main'
            assert digest(pkg/'hubconf.py')=='99677a6302857b1d1e745a72f0a9840101910dc7f3865e8ebf2ac48c9aaeb4a9'
            sys.path.insert(0,str(pkg))
            import hubconf as hub
            assert Path(hub.__file__).resolve()==(pkg/'hubconf.py').resolve()
            with torch.serialization.safe_globals([argparse.Namespace]):
                ck=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
            assert not ck['args'].pretrained
            state=ck['state_dict']
            for k in ['norm_mean','norm_std']:
                # Duplicate visualization buffers, not backbone parameters.
                extra='base_model.patch_generator._vis_cond.'+k
                if extra in state:
                    assert torch.equal(state[extra].flatten(),state['input_conditioner.'+k].to(state[extra]).flatten())
                    del state[extra]
            with warnings.catch_warnings(),patch.object(hub,'load_state_dict_from_url',return_value=ck):
                warnings.filterwarnings('error',message='(Missing|Unexpected) keys in state dict.*')
                net=hub.radio_model(version=name)
            assert isinstance(net.feature_normalizer,torch.nn.Identity)
        def encode(rgb,m):
            # Only RGB is resized to a complete input patch grid.
            x=torch.as_tensor(rgb,device=device,dtype=torch.float32).permute(2,0,1)[None].div_(255.)
            x=F.interpolate(x,m['input_hw'],mode='bicubic',align_corners=False,antialias=True).clamp_(0,1).contiguous()
            if t=='dinov3':
                x.sub_(x.new_tensor([.485,.456,.406])[:,None,None])
                x.div_(x.new_tensor([.229,.224,.225])[:,None,None])
                z=net.forward_features(x)[:,net.num_prefix_tokens:]
            else:
                _,z=net(x)
            h,w,_=m['shape']
            assert z.shape==(1,h*w,channels)
            return z[0].reshape(h,w,channels)
    net.eval().requires_grad_(False).to(device)
    assert not any(p.requires_grad for p in net.parameters())
    return encode


def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('teacher',choices=MODELS)
    ap.add_argument('--audit',action='store_true',help='CPU source and checkpoint verification only')
    ap.add_argument('--verify',action='store_true',help='CPU verification of all written native tokens')
    ap.add_argument('--cpu-smoke',action='store_true',help='CPU-only load plus one true RGB forward, no outputs')
    args=ap.parse_args()
    t=args.teacher
    _,path,expected,_,_=MODELS[t]
    if digest(path)!=expected:
        raise RuntimeError(f'Incorrect checkpoint: {path}')
    rows=records()
    todo=[metadata(t,r) for r in rows]
    if args.audit or args.verify:
        for r in rows: rgb_of(r)
        if args.verify:
            missing=[str(destination(m)) for m in todo if not good(m)]
            if missing: raise RuntimeError(f'Bad or missing files ({len(missing)}): {missing[:4]}')
        print(t,'verified',len(rows),'train RGBs, pinned checkpoint',expected,
              'and tokens' if args.verify else '',flush=True)
        return
    if not args.cpu_smoke:
        todo=[m for m in todo if not good(m)]
        print(t,'resume:',len(rows)-len(todo),'valid,',len(todo),'pending',flush=True)
        if not todo:return
    import torch
    device='cpu' if args.cpu_smoke else 'cuda'
    if device=='cuda':
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    encode=load(t,device)
    with torch.inference_mode():
        for i,m in enumerate(todo,1):
            tic=time.monotonic()
            z=encode(rgb_of(m),m).detach().cpu().contiguous().numpy()
            assert list(z.shape)==m['shape'] and z.dtype==np.float32 and np.isfinite(z).all(),(z.shape,z.dtype)
            if args.cpu_smoke:
                print(t,'CPU smoke',z.shape,z.dtype,hashlib.sha256(z).hexdigest(),flush=True)
                return
            save(m,z)
            print(t,f'{i}/{len(todo)}',m['scene'],m['view'],z.shape,z.dtype,
                  f'{time.monotonic()-tic:.3f}s',flush=True)
    print(t,'complete; peak allocated MiB',round(torch.cuda.max_memory_allocated()/2**20,1),flush=True)


if __name__=='__main__':
    run()
