"""Extract C-RADIOv4-H only on the 120 cameras of the fixed GSN train split."""
import argparse,importlib,sys,os,warnings,hashlib,time,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from r4_fetch import BUILD,D,fetch,resolve
from grid7 import plan
from table6 import read,write
from input5_geometry import workspace

R=Path(__file__).resolve().parents[1]
SC=('scan97','horse','garden','room','lounge','truck','bonsai','scan24')
CFG={'v4h':('c-radio_v4-h',1280),'v4':('c-radio_v4-so400m',1152)}
sha=lambda x:hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()
def checkpoint(key='v4h'):
    pkg=(Path(os.environ['GSN7_IMAGE_ROOT'])/'RADIO-main').resolve()
    h=hashlib.sha256()
    for f in sorted((pkg/'radio').rglob('*.py')):
        h.update(f.relative_to(pkg).as_posix().encode()+b'\0'+f.read_bytes()+b'\0')
    assert h.hexdigest()=='25649cc898c2b361a0684e77df4783a9a798c09123e8391adb93433ea0486228'
    assert fetch.digest(pkg/'hubconf.py')=='99677a6302857b1d1e745a72f0a9840101910dc7f3865e8ebf2ac48c9aaeb4a9'
    sys.path.insert(0,str(pkg))
    hub=importlib.import_module('hubconf')
    assert Path(hub.__file__).resolve()==pkg/'hubconf.py'
    repo,name,n,check=fetch.weights[key]
    p=resolve(key)
    assert p.stat().st_size==n and fetch.digest(p)==check
    with torch.serialization.safe_globals([argparse.Namespace]):
        ck=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
    assert not ck['args'].pretrained and ck['args'].teachers[0]['model']=='siglip2-g-384'
    # Some v4 training archives include the same visualization conditioner twice.
    # Accept only exact fp16 copies of the conditioner used for actual inference.
    state=ck['state_dict']
    for k in ['norm_mean','norm_std']:
        extra='base_model.patch_generator._vis_cond.'+k
        if extra in state:
            assert torch.equal(state[extra].flatten(),state['input_conditioner.'+k].to(state[extra]).flatten())
            del state[extra]
    return ck,hub
def load(key):
    ck,hub=checkpoint(key)
    from unittest.mock import patch
    version,channels=CFG[key]
    assert fetch.weights[key][1] in hub.RESOURCE_MAP[version].url
    with warnings.catch_warnings(),patch.object(hub,'load_state_dict_from_url',return_value=ck):
        warnings.filterwarnings('error',message='(Missing|Unexpected) keys in state dict.*')
        net=hub.radio_model(version=version)
    print('loaded',version,ck['args'].model,ck['args'].teachers,flush=True)
    return net.eval().requires_grad_(False).cuda()
@torch.inference_mode()
def feature(net,rgb,channels):
    ph,pw=(max(1,int(np.floor(v/16+.5))) for v in rgb.shape[:2])
    assert max(ph,pw)<=128
    x=torch.as_tensor(rgb,device='cuda',dtype=torch.float32).permute(2,0,1)[None].div_(255.)
    x=F.interpolate(x,(16*ph,16*pw),mode='bicubic',align_corners=False,antialias=True).clamp_(0,1).contiguous()
    # The model's registered input conditioner handles the native RGB domain.
    _,tokens=net(x)
    assert tokens.shape==(1,ph*pw,channels),tuple(tokens.shape)
    z=tokens[0].T.reshape(channels,ph,pw).contiguous().cpu().numpy().astype('<f2')
    assert np.isfinite(z).all()
    return z
def run(key='v4h',test=False):
    assert key=='v4h' or test
    torch.cuda.set_per_process_memory_fraction(.40)
    torch.set_num_threads(4)
    net=load(key)
    version,c=CFG[key]
    old={(x['scene'],int(x['view'])):x for x in read(R.parent/'gsn-features/metrics/grids_radio.csv') if x['train']=='1' and x['layer']=='native'}
    assert len(old)==120 and set(SC)==set(plan)
    rows=[]
    for sc in SC:
        d=plan[sc]
        assert len(d['train'])==15 and not set(d['train'])&set(d['test'])
        path=D/'grids'/sc
        if not test:path.mkdir(exist_ok=True,parents=True)
        for v in d['train']:
            src=workspace(sc)/'images_undistorted'/d['files'][str(v)]
            with Image.open(src) as im:rgb=np.array(im.convert('RGB'))
            source=sha(rgb);assert source==old[sc,v]['source']
            t=time.perf_counter()
            z=feature(net,rgb,c)
            dt=time.perf_counter()-t
            check=sha(z)
            mb=torch.cuda.max_memory_reserved()/2**20
            if test:
                print(sc,v,z.shape,source,check,dt,mb)
                return
            np.savez(path/f'{v}.npz',rgb=np.array(rgb.shape),native=z,source=source)
            rows.append(dict(scene=sc,view=v,model=version,checkpoint=fetch.weights[key][-1],source=source,channels=len(z),height=z.shape[1],width=z.shape[2],checksum=check,seconds=dt,peak_reserved_MiB=mb))
        write(BUILD/'metrics/r4_extract.csv',rows)
        (path/'READY').write_text(version)
        print(sc,len(rows),sum(r['seconds'] for r in rows),mb,flush=True)
    assert len(rows)==120
if __name__=='__main__':
    if '--test' in sys.argv:run(sys.argv[1],True)
    else:run()
