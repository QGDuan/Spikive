"""Re-evaluate the direct third-order field at measured support directions on CPU."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import hashlib,json,zlib,numpy as np
base=Path(__file__).resolve().parent
root=base.parents[1]/'gsn-v01-direct-release/ray'
source=Path((_sp_data + '/spikive-0/training'))
models=json.loads((root/'joint01.js').read_text().strip().split('=',1)[1][:-1])['v0.1-m']
sha=lambda a:hashlib.sha256(a).hexdigest()
popup=json.loads((base/'live/support.json').read_text())
assert popup['pass']
ui={(r['scene'],r['seed']):r['edges'] for r in popup['tests']}
tests=json.loads((base/'preview/audit.json').read_text())['tests']
seeds=set((r['scene'],r['seed'])for r in tests if r['key']=='v0.1-m')|set(ui)
def run(scene,m):
 desc=json.loads((base.parent/'fit'/f'{scene}.json').read_text())['data']
 z=b''.join((root/'joint01'/p).read_bytes() for p in m['parts'])
 assert sha(z)==m['sha']
 raw=zlib.decompress(z)
 def field(k,dim):
  start,dtype,size,split=m['map'][k];w=np.dtype(dtype).itemsize
  assert split
  a=np.frombuffer(raw,'u1',size*w,start).reshape(w,size).T.copy().view(dtype).reshape(-1,dim)
  assert sha(a)==m['fields'][k]
  return a
 def src(k,suffix,columns):
  v=np.memmap(source/scene/(k+'.'+suffix),mode='r',dtype=suffix[0]+'4').reshape(-1,columns)
  assert sha(v)==desc[k]
  return v
 q=field('query',16);k=field('key',16);b=field('bias',3);w=field('w12',12)
 scale,inv,*_=field('params',6).ravel()
 xyz=src('xyz','f32',3);adj=src('adj','u32',12);f=src('f','f32',32)
 rec=[]
 for sc,i in sorted(seeds):
  if sc!=scene:continue
  j=adj[i]
  d=xyz[j].astype('f8')-xyz[i];distance=(d*d).sum(1)
  unit=d/np.where(distance>0,np.sqrt(distance),1.)[:,None]
  current=scale*(k[j].astype('f8') @ q[i])+b[i,2]*np.log(distance*inv+1e-8)
  support=np.maximum(0,np.tanh(current))
  # Direct kernel formula, independent of the browser's Y_lm expansion.
  a=np.maximum(0,1+unit@unit.T)**3
  alpha=(a@support)/a.sum(axis=1)
  W=w[i]/4095.
  effective=W*(1+np.clip(f[j].astype('f8')@f[i],-1.,1.))/2
  err=float(abs(W-alpha).max())
  popup=ui.get((sc,i))
  if popup:
   assert [r['id']for r in popup]==j.tolist()
   for label,calc,tol in [('direction',unit,1e-11),('raw',support,1e-10),('alpha',alpha,0.0005001),('weight',W,1e-12),('effective',effective,1e-12)]:
    observed=np.array([r[label] for r in popup],dtype='f8')
    assert np.allclose(calc,observed,rtol=0,atol=tol),(sc,i,label,float(abs(calc-observed).max()))
  rec.append(dict(scene=sc,seed=i,support=support.tolist(),alpha=alpha.tolist(),weights=W.tolist(),current=effective.tolist(),absMax=err,browser=bool(popup)))
 return rec
observations=[r for s,m in models.items() for r in run(s,m)]
summary={'rows':len(observations),'browserEdges':sum(r['browser']for r in observations)*12,'kernelEdges':len(observations)*12,'maxWeightMinusAlpha':max(r['absMax']for r in observations)}
assert summary['browserEdges']==48
(base/'support.json').write_text(json.dumps({**summary,'data':observations},indent=1)+'\n')
print(summary)
