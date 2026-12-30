"""Recover train-only teacher grids, or isolated assessment grids in a separate run."""
import hashlib, json, sys, time, os
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from model7 import ROOT as V7, load, TMP
from grid7 import plan
from table6 import read,write
from input5_geometry import workspace

ROOT=Path(__file__).resolve().parents[1]
assert TMP.resolve()==Path('/dev/shm/gsn9/render')
def sha(x): return hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()

@torch.inference_mode()
def extract(name,only=None):
    evaluation=os.getenv('RENDER9_ASSESSMENT')=='1'
    subset='test'if evaluation else 'train'
    root=TMP/('assessment'if evaluation else 'grids')
    prefix='eval'if evaluation else 'extract'
    device='cpu' if name in ('dinov3','radio') else 'cuda'
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.45 if name=='sam1' else .21)
    model=load(name,device)
    print('loaded',name,device,'threads',torch.get_num_threads(),flush=True)
    old={(x['scene'],int(x['view']),x['layer']):x for x in read(V7/f'metrics/grids_{name}.csv') if x['train']==str(int(not evaluation))}
    rows=[]
    for sc,info in plan.items():
        if only and sc!=only: continue
        assert len(info['train'])==15 and not set(info['train'])&set(info['test'])
        folder=root/name/sc
        folder.mkdir(exist_ok=True,parents=True)
        for v in info[subset]:
            dest=folder/f'{v}.npz'
            if not dest.exists():
                src=workspace(sc)/'images_undistorted'/info['files'][str(v)]
                with Image.open(src)as im: rgb=np.array(im.convert('RGB'))
                assert sha(rgb)==old[sc,v,'native']['source']
                start=time.monotonic()
                # Replay V7 full-head jobs (>4 GiB recorded) and otherwise use
                # head chunks. The split changes only peak device memory.
                full=[]
                if name=='sam1' and float(old[sc,v,'native']['peak'])>4096.:
                    for block in model.engine.model.image_encoder.blocks:
                        if block.window_size==0:
                            full.append((block.attn,block.attn.forward))
                            del block.attn.forward
                try:
                    out=model.extract(rgb)
                finally:
                    for attention,method in full:
                        attention.forward=method
                packed={k:z.detach().cpu().float().numpy().astype('<f2') for k,z in out.items()}
                dt=time.monotonic()-start
                peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0.
                tmp=dest.with_suffix('.prefetch' if only else '.tmp')
                with tmp.open('wb')as f:
                    np.savez(f,**packed,rgb=np.array(rgb.shape),seconds=dt,peak=peak,sha=sha(rgb))
                tmp.replace(dest)
                del out,packed
            with np.load(dest,allow_pickle=False) as z:
                for k in ('native',) if name in ('dinov3','radio') else ('native','encoder'):
                    a=z[k];o=old[sc,v,k]
                    assert a.shape==tuple(int(o[key])for key in ['C','H','W']) and np.isfinite(a).all()
                    assert z['sha'].item()==o['source'] and a.dtype==np.float16
                    check=sha(a)
                    row=dict(model=name,scene=sc,view=v,layer=k,C=len(a),H=a.shape[1],W=a.shape[2],
                             source=z['sha'].item(),checksum=check,v7=o['checksum'],match=int(check==o['checksum']),
                             seconds=float(z['seconds']),peak_mib=float(z['peak']))
                    rows.append(row)
                    if not row['match']:print('MISMATCH',sc,v,k,check,o['checksum'],flush=True)
                print(name,sc,v,round(float(z['seconds']),3),int(z['peak']),flush=True)
        if not only:write(ROOT/f'metrics/render9_{prefix}_{name}.csv',rows)
        if all(r['match'] for r in rows if r['scene']==sc):
            (folder/'READY').write_text(str(len(info[subset]))+'\n')
    if only:
        assert len(rows)==sum(k[0]==only for k in old) and all(x['match']for x in rows)
        return
    assert len(rows)==len(old) and all(x['match'] for x in rows)
    (root/name/'READY').write_text(str(sum(len(x[subset]) for x in plan.values()))+'\n')
    print('verified',name,len(rows),flush=True)

if __name__=='__main__':extract(*sys.argv[1:])
