"""Load independent cold-start controls offline using the archived V6 train-only input.
The cold-start IDs do not match the online workbench. This loader needs no CUDA.
"""
from pathlib import Path
import json,sys,time,argparse,shutil
import numpy as np
from r10_pack import ROOT,SCENES,base,SMALL,decode
sys.path.insert(0,str(ROOT.parent/'gsn-joint/code'))
import coldpack6 as cold
ARCHIVE=ROOT/'render/cold/models'
SCRATCH=Path('/dev/shm/gsn10/render/cold')
def restore(sc,key='protected',where=ARCHIVE):
    base.check(sc in SCENES and key in ('5500','anchor_repeat','8140','protected'),'unknown control')
    records=json.loads((cold.STORE/'manifest.json').read_text())
    info,raw,seed=cold.decode(cold.read_data(sc,'input',records),sc,'input')
    offset=raw.index(b'end_header\n')+11
    h=raw[:offset]
    x=np.frombuffer(raw,dtype='<f4',offset=offset).reshape(-1,110).copy()
    del seed,raw
    meta=json.loads((where/f'{sc}.json').read_text())
    base.check(base.file_digest(h,x)==meta['start']==info['ply_sha256'],'source geometry changed')
    if key=='5500':return h,x
    folder=where/'guide'/sc
    rec=json.loads((folder/'final.json').read_text())
    base.check(not set(rec['train'])&set(rec['held']),'overlapping cameras')
    if key in ('anchor_repeat','protected'):
        blob=(folder/'anchor.zst').read_bytes()
        base.check(base.sha(blob)==rec['delta'],'anchor payload')
        anchor=x.copy();anchor[:,SMALL]=decode(x[:,SMALL],blob)
        base.check(base.file_digest(h,anchor)==rec['anchor'],'unpacked anchor')
        if key=='anchor_repeat':return h,anchor
    data=(where/f'{sc}.zst').read_bytes()
    base.check(base.sha(data)==meta['zstd'],'proposal payload')
    x[:,:61]=decode(x[:,:61],data)
    base.check(base.file_digest(h,x)==meta['ply_sha']==rec['proposal'],'proposal')
    if key=='protected':
        w=np.load(folder/'reliability.npy')
        base.check(base.sha(w)==rec['weight'],'wrong weights')
        for i,j in [(0,3),(6,61)]:x[:,i:j]=anchor[:,i:j]+w[:,None]*(x[:,i:j]-anchor[:,i:j])
        base.check(base.file_digest(h,x)==rec['protected'],'corrected PLY')
    base.check(base.sha(x[:,61:93])==meta['feature_sha'],'semantic drift')
    return h,x
def stage(sc):
    folder=ARCHIVE/'guide'/sc
    folder.mkdir(exist_ok=True,parents=True)
    for name in [f'{sc}.json',f'{sc}.zst',*(f'guide/{sc}/{k}'for k in ['anchor.zst','final.json','reliability.npy','reliability.json'])]:
        src=SCRATCH/name
        dst=ARCHIVE/name
        if not dst.exists():base.write_file(dst,src.read_bytes())
        base.check(base.sha(src.read_bytes())==base.sha(dst.read_bytes()),'copy differs')
def verify(sc):
    rows=base.read_csv(ROOT/f'render/cold/{sc}/views.csv')+base.read_csv(ROOT/f'render/cold/{sc}/protected.csv')
    proofs=[]
    for key in ['8140','protected']:
        h,x=restore(sc,key)
        sha=base.file_digest(h,x)
        targets={r['ply_sha']for r in rows if r['step']==key}
        base.check(targets=={sha},'evaluation mismatch')
        proofs.append(dict(scene=sc,stage=key,n=len(x),features=base.sha(x[:,61:93]),ply_sha=sha))
    return proofs
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['verify','export','stage'])
    p.add_argument('args',nargs='*')
    a=p.parse_args()
    if a.cmd=='export':
        sc,key,file=a.args;h,x=restore(sc,key)
        with Path(file).open('xb')as f:f.write(h);x.tofile(f)
        base.check(base.sha(Path(file).read_bytes())==base.file_digest(h,x),'export error')
        print(file,base.file_digest(h,x))
    else:
        proof=[]
        for sc in SCENES:
            if a.cmd=='stage':
                for _ in range(3200):
                    if (ROOT/f'render/cold/{sc}/protected.csv').exists():break
                    time.sleep(1.)
                stage(sc)
            proof+=verify(sc)
            base.write_csv(ROOT/'metrics/r10_cold_readback.csv',proof)
            print('verified',sc,len(proof),flush=True)
