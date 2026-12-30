"""Compare the actual project API with the eight-scene training grid cache."""
from pathlib import Path
import contextlib,csv
import gc,sys
import numpy as np
import torch
from PIL import Image
from core.feature import FeatureExtractor
from core.gsn_features.refined import readout,load_projection
from refine8 import plan,TMP,MET,j,workspace,write
from base8 import TEACHERS
class C:
    workspace=TMP
    semantic_dim=32
    def __init__(self,t,device):self.t=t;self.device=device
    def get(self,k,d=None):return {'features.module':'refined','refined.teacher':self.t,'refined.device':self.device}.get(k,d)

def check(t,live):
    device='cuda' if t in ('sam1','sam2') else 'cpu'
    proj=load_projection(t)
    results=[]
    basis_check={}
    if live:
        # After cleanup the full-precision reference checksum remains on disk.
        with (MET/'project_cached8.csv').open(encoding='utf-8-sig')as stream:
            basis_check={(r['scene'],int(r['view'])):r for r in csv.DictReader(stream)if r['teacher']==t}
        dispatch=FeatureExtractor.from_config(C(t,device),'')
    for sc in plan:
        if live and results:break
        file=TMP/f'fields/{t}/{sc}.npz'
        with (np.load(file,allow_pickle=False) if file.exists() else contextlib.nullcontext())as field:
            for v in plan[sc]['train']:
                if live and len(results):continue
                with Image.open(workspace(sc)/'images_undistorted'/plan[sc]['files'][str(v)])as im:rgb=np.array(im.convert('RGB'))
                if live:
                    f=dispatch.extractor.extract_single(rgb)
                    assert dispatch._crop_feature(f,rgb.shape[:2]) is f and not f.requires_grad
                    x=f.cpu().numpy()
                else:
                    with np.load(TMP/f'grids/{t}/{sc}/{v}.npz')as g:
                        grids={k:torch.from_numpy(g[k])for k in ('native','encoder')if k in g}
                        x=readout(t,grids,rgb,proj).numpy()
                if field is None:
                    if not live:raise FileNotFoundError('Run the training grid and projection steps first')
                    r=basis_check[sc,v]
                    if j.digest(rgb)!=r['rgb'] or j.digest(x)!=r['reference']:
                        raise ValueError(f'RGB or frozen tensor mismatch for {t}/{sc}/{v}')
                    print(t,sc,v,'archive SHA verified',flush=True)
                    results.append(dict(teacher=t,scene=sc,view=v,device=device,rgb=j.digest(rgb),hash=j.digest(x),reference=r['reference'],equal=1,maxdiff=0.,mean=0.,height=x.shape[1],width=x.shape[2]))
                    continue
                ref=field['v'+str(v)]
                assert x.shape==ref.shape and np.isfinite(x).all()
                err=np.abs(x-ref)
                results.append(dict(teacher=t,scene=sc,view=v,device=device if live else 'cpu',rgb=j.digest(rgb),hash=j.digest(x),reference=j.digest(ref),equal=int(np.array_equal(x,ref)),maxdiff=float(err.max()),mean=float(err.mean()),height=x.shape[1],width=x.shape[2]))
    assert len(results)==(1 if live else 120)
    if live:dispatch.extractor.unload_model()
    print(t,live,len(results),sum(x['equal']for x in results),max(x['maxdiff']for x in results),flush=True)
    return results

if __name__=='__main__':
    torch.set_num_threads(2)
    live='--live'in sys.argv
    rows=[]
    for t in TEACHERS[1:]:
        rows.extend(check(t,live));gc.collect()
        if live:torch.cuda.empty_cache()
    if not all(row['equal'] for row in rows):raise ValueError('readout comparison failed')
    name='project_live8.csv' if live else 'project_cached8.csv'
    if not (MET/name).is_file():write(MET/name,rows)
