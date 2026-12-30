"""Physical SAM2 inputs. Model coefficients and all predictions live in the new directory."""
from pathlib import Path
import sys,os,json,hashlib,time,csv
import numpy as np
Z=Path(__file__).resolve().parents[1];O=Z.parents[1];U=Z;D=U/'raw'
sys.path.insert(1,str(D/'code'))
from direct import rows, xyz_of, sha, hd, read, save, SCENES, PLAN
TEACHER='sam2'
def check_inputs(s):
    assert s in SCENES and D.samefile(U/'raw')
    tag=s+'_sam2'
    inputs=[D/'code/direct.py',D/'code/base.py',D/f'graph/{tag}.npz',D/f'graph/{tag}.json',D/f'optics/map/{tag}.npz',D/'code/extract.py',D/'code/frozen.py',D/'optics/code/generate.py',D/'optics/code/peak.cc']
    for v in PLAN[s]['train']:
        k=D/f'tokens/sam2/{s}_{v}.json'
        row=read(k)
        assert row['feature_postprocess']=='none' and row['teacher']=='sam2'
        assert row['shape']==[64,64,256] and row['train'] and hd(row['source'])==row['source_sha256']
        inputs+=[k,k.with_suffix('.npy')]
    hashes={str(p.relative_to(U)):hd(p)for p in inputs}
    assert [len(PLAN[s]['train']),len(PLAN[s]['held'])]==[len(set(PLAN[s]['train'])),4]
    x=xyz_of(s,'sam2')
    assert sha(x)==read(D/f'graph/{tag}.json')['xyz']
    return hashes
def load(s):
    assert s in SCENES
    t=time.perf_counter();tag=s+'_sam2'
    raw,obs,flags,best,hashes=rows(s,'sam2')
    assert raw.shape==(len(PLAN[s]['train'])*4096,256) and raw.flags.c_contiguous
    with np.load(D/f'graph/{tag}.npz')as f:g=f['g']
    assert g.shape==(len(flags),16) and g.dtype==np.int32 and g.flags.c_contiguous
    assert g.min()>=0 and g.max()<len(g)
    return tag,raw,obs,flags,best,g,hashes,1000*(time.perf_counter()-t)
if __name__=='__main__':
    info={}
    for s in SCENES:
        inputs=check_inputs(s);tag,raw,obs,flags,best,g,h,t=load(s)
        info[s]=dict(files=inputs,n=len(g),positive=int((flags>0).sum()),observations=int((obs>=0).sum()),tokens=h,grid=sha(obs),camera=sha(flags),graph=sha(g),xyz=sha(xyz_of(s,'sam2')))
        print(s,len(g),info[s]['positive'],flush=True)
    save(Z/'metrics/inputs.json',info)
