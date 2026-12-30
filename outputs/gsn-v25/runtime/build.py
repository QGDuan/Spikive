"""Build a single-field F25 inference module. Only three packed arrays and one PLY geometry + feature field."""
from pathlib import Path
import numpy as np,hashlib,json,zlib,struct
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent;R=D.parent;M=R/'models'
def read(p):return json.loads(p.read_text())
def sha(b):return hashlib.sha256(b if isinstance(b,bytes)else np.ascontiguousarray(b)).hexdigest()
def pack(m):
 v=read(m);s=v['scene'];t=v['teacher'];k=f'{s}_{t}'
 graph=(M/f'native/adj/{t}/{s}.adj').read_bytes()
 rec=read(M/f'own/{k}.json')
 with np.load(M/f'own/{k}.npz')as z:c,W=z['codes'],z['F25']
 terminal=read(M/f'native/end14/{k}.json')
 plymeta=read(R.parent/f'gsn-v14/ply/{s}/{t}.json')
 assert sha(graph)==rec['adj']==terminal['adj'] and v['feature']==terminal['feature']==plymeta['feature_sha']
 assert v['codes']==sha(c) and v['W']==sha(W)
 cfg=dict(scene=s,teacher=t,n=len(c),header=plymeta['header'],stride=110,feature=v['feature'],xyz=rec['xyz'],
          adj=sha(graph),codes=sha(c),W=sha(W),weights=v['w'],read14=terminal['sphere'])
 b=json.dumps(cfg,separators=(',',':')).encode()
 blob=struct.pack('<I',len(b))+b+zlib.compress(graph+c.tobytes()+W.tobytes(),1)
 dst=D/'fields'/(k+'.gsn');dst.write_bytes(blob)
 return k,sha(blob)
if __name__=='__main__':
 (D/'fields').mkdir(exist_ok=True)
 js=(R/'ref24/code/core.cjs').read_text()
 assert sha(js.encode())==read(R/'metrics/plan.json')['sha']['ref24/code/core.cjs']
 # Per-field capacity in a closure, no historical worker, runtime evaluation or other weight source.
 js=js.replace("function makeTime12(weights, n, memory14, mode='learned')","function makeTime12(weights, n, memory14, mode='learned', capacity=null)")
 js=js.replace("const gate=makeTime12(weights,n,memory14,mode==='fixed'?'learned':mode);","const capacity=new Float64Array(n);const gate=makeTime12(weights,n,memory14,mode==='fixed'?'learned':mode,capacity);")
 js=js.replace('need[j]=required(p,cs);','need[j]=required(p,cs);if (capacity && need[j]>capacity[j]+1e-8) need[j]=-1;')
 at=' return {n,hydrate18,d:'
 assert js.count(at)==1
 js=js.replace(at,''' for(let i=0;i<n;i++)compile(i);
 for(let i=0;i<n;i++)for(let k=row[i];k<row[i+1];k++){
  const p=local[k],j=p>>>12,q=p&4095;
  if(q&&i!==j)capacity[j]+=q/4095*(1+dot(i,j))*.5;
 }
'''+at)
 (D/'core.cjs').write_text(js)
 with ProcessPoolExecutor(4)as p:r=dict(p.map(pack,sorted((M/'receiver').glob('*.json'))))
 assert len(r)==32
 (D/'fields/index.json').write_text(json.dumps(r,indent=2)+'\n')
