"""Export immutable model-local W14 inputs only. No synaptic/readout output data, mask labels, or learned addresses."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import os,json,sys,hashlib,numpy as np
here=Path(__file__).resolve().parent;O=here.parents[1];D=Path((_sp_data));out=D/'spikive-0/training';ex=D/'gsn-v35/fit';W=O/'gsn-v14';Q=O/'gsn-v35/current'
def read(p):return json.loads(p.read_bytes())
def sha(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def put(p,x):
 if p.exists():assert p.read_bytes()==x,p;return
 t=p.with_suffix('.tmp_'+p.suffix[1:]);t.write_bytes(x);t.replace(p)
def save(p,x):put(p,json.dumps(x,ensure_ascii=False,indent=2).encode())
def one(s):
 kind=s.startswith('d_')
 b=out/s;b.mkdir(parents=True,exist_ok=True)
 root=ex if kind else W
 meta=read(Q/s/'sam2.json')
 n=meta['n'];c=np.memmap(Q/s/'sam2.ply',mode='r',dtype='<f4',offset=meta['header'],shape=(n,110));xyz=c[:,:3].copy();f=c[:,61:93].copy()
 assert sha(f)==meta['feature_sha']
 gate=read(root/f'models/time12/{s}_sam2.json');end=read(root/f'models/end14/{s}_sam2.json')
 assert gate['feature_sha']==end['feature']==sha(f) and gate['xyz_sha']==sha(xyz)
 if kind:
  adj=np.fromfile(root/f'eval/{s}.adj','<u4').reshape(n,12)
  for k,t in [('xyz.f32',xyz),('adj.u32',adj),('f.f32',f)]:put(b/k,t.tobytes())
 else:
  m=read(b/'expand.json')
  adj=np.fromfile(b/'adj.u32','<u4').reshape(n,12)
  xf=np.fromfile(b/'xyz.f32','<f4').reshape(n,3)
  ff=np.fromfile(b/'f.f32','<f4').reshape(n,32)
  assert m['n']==n and sha(ff)==m['feature'] and sha(xf)==m['xyz'] and sha(f)==m['meta_feature'] and sha(adj)==m['adj']
 assert len(gate['w'])==5 and len(end['sphere'])==4
 assert sha(adj)==gate['adj_sha']==end['adj'],(s,sha(adj),gate['adj_sha'],end['adj'])
 assert np.isfinite(xyz).all() and np.isfinite(f).all() and adj.max()<n
 doc=dict(scene=s,n=n,xyz=sha(xyz if kind else xf),f=sha(f if kind else ff),adj=sha(adj),weights=gate['w'],read14=end['sphere'])
 save(b/'base.json',doc)
 print(s,n,'OK',flush=True)
if __name__=='__main__':
 for s in sys.argv[1:] or sorted(p.name for p in Q.iterdir() if (p/'sam2.json').is_file()):one(s)
