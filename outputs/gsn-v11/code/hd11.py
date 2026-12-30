import numpy as np,json,sys
from pathlib import Path
base=Path('/dev/shm/gsn11');keys=json.loads((base/'root/up/keys.json').read_text())
for k in sys.argv[1:]:
 s=np.array(keys[k]['seeds']);A=np.load(base/('learn/'+k+'.npz'));c=np.diff(A['row'])
 I=np.repeat(np.arange(len(c)),c);f=np.fromfile(base/('root/hb/'+k+'.idx'),'u2')
 p=np.fromfile(base/('root/hb/'+k+'.co'),'u1').reshape(1024,1024)
 for ix in np.unique(s[:min(12,len(s))]):
    r=I[A['ids']==ix]
    def q(x):return np.round(np.quantile(x,[0,.1,.5,.9,1])).astype(int)if len(x)else []
    print(k,ix,'hits',len(r),q(c[r]),'area',(p[f[ix],f]>127).sum(),q(c[f[A['seeds']]==f[ix]]))
