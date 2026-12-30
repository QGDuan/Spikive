"""Independent, frozen 32D point fields → 1536D V4/SigLIP2-g alignment.

The vocabulary and class identities are never loaded in this step. The single
common offline target contains only latent vectors from training rays. Serving
uses only the chosen model's point field, one local readout and the text matrix.
"""
import json,time,csv
import torch,numpy as np
from r4_fetch import BUILD,D
import s11_mlp as m
from s11_data import R,SC,sha,read,split,table

H=128
DIM=1536
SZ=33*H*4+(H+33)*(4+DIM)
assert SZ==264836
m.H=H
device=m.D
out=BUILD/'models/r4sem'
def pack(U,W):
    assert U.shape==(33,H) and W.shape==(33+H,DIM) and np.isfinite(W).all() and np.isfinite(U).all()
    scale=np.maximum(np.max(np.abs(W),1)/127,1e-18).astype('<f4')
    q=np.rint(W/scale[:,None]).clip(-127,127).astype('i1')
    return U.astype('<f4').tobytes()+scale.tobytes()+q.tobytes()
def unpack(b):
    assert len(b)==SZ
    U=np.frombuffer(b,'<f4',33*H).reshape(33,H)
    scale=np.frombuffer(b,'<f4',33+H,4*33*H)
    W=np.frombuffer(b,'i1',(33+H)*DIM,4*(33*H+33+H)).reshape(33+H,DIM)*scale[:,None]
    return U,W
def load_bank(sc):
    with np.load(D/f'banks/{sc}.npz')as d:
        codes,V=d['ids'],d['centers']
    r=next(z for z in table(BUILD/'metrics/r4_banks.csv')if z['scene']==sc)
    assert sha(V)==r['centroids'] and sha(codes)==r['codes']
    return codes,V
def field(sc,t):
    p=R/f'ply/{sc}/{t}.json'
    cfg=read(p)
    assert cfg['teacher']==t and cfg['scene']==sc
    if t=='radio':assert cfg['backbone']=='C-RADIOv4-H'
    x=np.memmap(p.with_suffix('.ply'),'<f4','r',offset=cfg['header'],shape=(cfg['n'],110))[:,61:93].copy()
    assert sha(x)==cfg['feature_sha'] and np.isfinite(x).all()
    return cfg,x
def dump(path,b):
    path.parent.mkdir(exist_ok=True,parents=True)
    q=path.with_suffix('.partial')
    q.write_bytes(b);q.replace(path)
def run(sc,t,index,rows):
    start=time.perf_counter()
    key=f'{sc}-{t}'
    codes,bank=load_bank(sc)
    cfg,x=field(sc,t)
    ok=np.any(x,1)&(codes>0)
    assert len(x)==len(codes) and ok.sum()>0
    hold=ok&split(sc)
    X=torch.tensor(x,device=device)
    I=torch.tensor(codes.astype('i8'),device=device)
    V=torch.tensor(bank,device=device)
    ix=torch.tensor(hold,device=device)
    for mode,mask in [('spatial',ok&~hold),('local',ok)]:
        U,W,c,kept=m.fit(X,I,V,torch.tensor(mask,device=device))
        Q=W-np.outer(W@c,c)
        raw=pack(U,W)
        tangent=pack(U,Q)
        assert len(tangent)==SZ
        if mode=='spatial':
            for name,b in [('raw',raw),('tangent',tangent)]:
                y=m.val(X,I,V,ix,*unpack(b),c,name)
                rows.append(dict(scene=sc,teacher=t,variant=name,rank128_energy=kept,**y))
        else:
            dump(out/'raw'/(key+'.bin'),raw)
            dump(out/(key+'.bin'),tangent)
            index[key]=dict(n=cfg['n'],plySha=cfg['ply_sha'],featureSha=cfg['feature_sha'],sha=sha(tangent),bytes=SZ,fit='local',
                align='radio_v4_h_3d_siglip2_g',projection='mlp_128_skip_tangent',hidden=H,dimension=DIM)
    print(key,round(rows[-1]['tangent_cos'],4),round(time.perf_counter()-start,2),torch.cuda.max_memory_reserved()/2**20,flush=True)
def main():
    torch.cuda.set_per_process_memory_fraction(.4)
    torch.set_num_threads(3)
    index={}
    rows=[]
    for t in ('radio','dinov3','sam2','sam1'):
        for sc in SC:
            run(sc,t,index,rows)
            with (BUILD/'metrics/r4_spatial.csv').open('w',encoding='utf-8-sig',newline='')as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader();w.writerows(rows)
    assert len(index)==32 and len(rows)==64
    dump(out/'index.json',(json.dumps(index,indent=2)+'\n').encode())
if __name__=='__main__':main()
