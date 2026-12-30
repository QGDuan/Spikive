"""Optional affine 4-bit vectors. Per-dimension ranges fit unlabeled 3D prototypes only."""
from pathlib import Path
import json,numpy as np,struct,zlib,hashlib,os,sys,shutil
root=Path(__file__).resolve().parents[1]
web=root/'ray';models=root/'models'
def unit(x):return x/np.maximum(1e-12,np.linalg.norm(x,axis=1,keepdims=True))
def repack(path,write):
    m=json.loads(path.read_text());sc=path.stem.removeprefix('radio3d_')
    if not m.get('plySha')or m.get('bits')==4:return
    file=web/m['parts'][0]
    packed=file.read_bytes()
    assert hashlib.sha256(packed).hexdigest()==m['sha']
    raw=zlib.decompress(packed)
    n,k,d=struct.unpack_from('<III',raw)
    v=unit(np.frombuffer(raw,'i1',k*d,12+4*d).reshape(k,d)*np.frombuffer(raw,'<f4',d,12))
    assert len(raw)==12+4*d+k*d+2*n
    low=v.min(0)
    step=np.maximum(np.ptp(v,axis=0)/15,1.e-9)
    q=np.rint((v-low)/step).clip(0,15).astype('u1')
    dec=unit(low+q*step);cs=(v*dec).sum(1)
    code=q[:,::2]|(q[:,1::2]<<4)
    out=(raw[:12]+np.vstack([low,step]).astype('<f4').tobytes()+code.tobytes()+raw[-2*n:])
    data=zlib.compress(out,7);sha=hashlib.sha256(data).hexdigest()
    stats=dict(scene=sc,old_bytes=len(packed),new_bytes=len(data),cos_avg=float(cs.mean()),cos_min=float(cs.min()),cos_p10=float(np.quantile(cs,.1)),sha=sha)
    print(stats,flush=True)
    if not write:return
    saved=models/'latent8';saved.mkdir(exist_ok=True)
    shutil.copy2(file,saved/file.name);shutil.copy2(path,saved/path.name)
    target=file.with_name(path.stem+'-'+sha[:16]+'.bin')
    target.write_bytes(data)
    m.update(bits=4,sha=sha,parts=['latent/'+target.name],raw=len(out),packed=len(data))
    path.write_text(json.dumps(m))
    (root/f'metrics/codec10_{sc}.json').write_text(json.dumps(stats))
    file.unlink()
if __name__=='__main__':
 for f in sorted(models.glob('radio3d_*.json')):repack(f,'--apply'in sys.argv)
