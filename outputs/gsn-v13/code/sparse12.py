"""Hard-saturating weak links. Floor derived from the actual membrane model,
not an object metric. No point IDs, class names or annotations are read."""
from pathlib import Path
import math,json,os,sys,numpy as np,hashlib
Z=Path(__file__).resolve().parents[1];R=Path(os.environ['R12'])/'learn'
def sparse(name):
    out=R/(name+'8');out.mkdir(exist_ok=True)
    for src in sorted((R/name).glob('*.json')):
        info=json.loads(src.read_text());tag=src.stem
        q=json.loads((Z/'models/time12'/(tag+'.json')).read_text())
        assert q['feature_sha']==info['feature']
        b,u,c,g,rho=q['w']
        gain=np.arange(256)/255.
        odds=gain**2/(gain**2+(1-gain)**2)
        upper=b+u*(2*(.75*odds+.25)-1)+c+g
        stop=(upper < -1e-5)&(gain<.5)
        w=np.fromfile(src.with_suffix('.aff'),'u1')
        assert hashlib.sha256(w).hexdigest()==info['W']
        w[stop[w]]=0
        idx=src.with_suffix('.idx').read_bytes()
        assert hashlib.sha256(idx).hexdigest()==info['idx']
        (out/src.with_suffix('.idx').name).write_bytes(idx);w.tofile(out/src.with_suffix('.aff').name)
        (out/src.name).write_text(json.dumps(info|dict(method=name+'8',original=info['W'],W=hashlib.sha256(w).hexdigest(),density=(w>0).mean(),disabled=int(stop.sum()))))
if __name__=='__main__':sparse(sys.argv[1])
