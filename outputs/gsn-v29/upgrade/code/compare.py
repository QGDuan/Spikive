"""Compare old map, fixed IDs projected on the new surface, and the new source ray.
Reuse the same independently evaluated target-image SAM2 masks, never replace hard trials.
"""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[4]))
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
import json,csv,sys,hashlib,os
from pathlib import Path
import numpy as np
from collections import defaultdict
U=Path(__file__).resolve().parents[1];Z=U.parent;O=Z.parent
os.environ['O']=str(O)
sys.path[:0]=[str(Z/'extended/judge'),str(O/'gsn-interactive/code/frozen'),str(Path(_sp_project))]
from health import torch,SimpleNamespace,from_ply,camera,render,configure
stage=os.getenv('GSN_CHECKPOINT','')
assert stage in ('','long','at5500','long8')
def load(p):return json.loads(p.read_bytes())
def hd(b):return hashlib.sha256(b).hexdigest()
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def write(p,rows):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(p)
@torch.inference_mode()
def score(path, output=None):
    if output is None:output=U/'metrics/paired'/stage/path.with_suffix('.csv').name
    if output.exists():return
    cfg=load(path);s=cfg['scene'];method=cfg['method'];n=cfg['n']
    extra=s.startswith('d_')
    sg=s[2:]if extra else s
    R=Z/'extended'if extra else Z
    X=Z/'replay14' if extra and method=='W14' else R
    if not (X/'eval/views.csv').exists():return
    cams={c['view']:c for c in load(Z/('extended/judge/cameras.json' if extra else '../gsn-v23/objects/cameras.json'))[s]}
    pq=U/(stage or ('fields'if extra else'core8'))/sg/'sam2.ply'
    assert hd(pq.read_bytes())==cfg['cloud']
    views=defaultdict(list)
    for r in read(X/'eval/views.csv'):
        if r['scene']==s and r['method']==method and int(r['inside']) and not int(r['source']):
            views[int(r['view'])].append(r)
    assert views
    m=from_ply(pq,3);pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    cols=torch.zeros((n,3),device='cuda');bg=torch.zeros(3,device='cuda')
    out=[]
    with np.load(path.with_suffix('.npz'))as pk:
        assert hd(pk['original'])==cfg['membership']and hd(pk['picked'])==cfg['repicked']
        for v,rs in views.items():
            cam=camera(cams[v]);w,h=cams[v]['size']
            responses={}
            with np.load(R/f'eval/references/{s}_{v}.npz')as refs:
                for r in rs:
                    q,x,y=map(int,[r['q'],r['tx'],r['ty']])
                    assert int(r['seed'])==pk['y'][q]
                    mask=[a for a in refs[f'{x}_{y}']if hd(a)==r['ref_sha']][0]
                    responses[q]=np.unpackbits(mask,count=w*h).astype(bool)
                    assert responses[q].sum()==int(r['ref_area'])
            for k,kind in [('original','fixed'),('picked','repick')]:
                for i in range(0,len(rs),3):
                    batch=rs[i:i+3];cols.zero_()
                    for j,r in enumerate(batch):
                        mem=np.unpackbits(pk[k][int(r['q'])],count=n)
                        cols[:,j]=torch.as_tensor(mem,device='cuda')
                    frame=render(cam,m,pipe,bg,override_color=cols)
                    arr=(frame['render']>=.5).flatten(1).cpu().numpy()
                    assert arr.shape==(3,w*h)
                    for j,r in enumerate(batch):
                        q=int(r['q']);a=responses[q];b=arr[j]
                        tp=int((a&b).sum());fp=int(b.sum())-tp;fn=int(a.sum())-tp
                        rec=dict(scene=s,method=method,q=q,src=int(r['src']),view=v,group='extra20'if extra else'core8',
                            scale='large'if float(r['source_ref_fraction'])>=.05 else 'small'if float(r['source_ref_fraction'])<.01 else'medium',
                            before=int(pk['y'][q]),after=int(pk['x'][q]),changed=int(pk['y'][q]!=pk['x'][q]),
                            ref=r['ref_sha'],old_iou=float(r['iou']),old_recall=float(r['recall']),old_fp=int(r['fp']),
                            mode=kind,iou=tp/max(1,tp+fp+fn),recall=tp/max(1,tp+fn),fp=fp,tp=tp,fn=fn,pred=hd(np.packbits(b)))
                        out.append(rec)
    assert len(out)==2*sum(map(len,views.values()))
    write(output,out);print(path.stem,len(out)//2,flush=True)
if __name__=='__main__':
    (U/'metrics/paired'/stage).mkdir(exist_ok=True,parents=True);configure()
    for path in sorted((U/'matched'/stage).glob('*.json')):score(path)
