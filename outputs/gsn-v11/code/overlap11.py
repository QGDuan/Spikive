from pathlib import Path
import numpy as np,json,sys
b=Path('/dev/shm/gsn11/root/up/raw')
for tag in sys.argv[1:]:
 r=[]
 for f in sorted(b.glob('*_sam1_'+tag+'.json')):
    k=f.name.rsplit('_',1)[0]
    d=json.loads(f.read_text())
    q=np.fromfile(f.with_suffix('.bin'),'i4')
    ptr=np.r_[0,np.cumsum([u[1]for u in d['rows']])]
    with np.load(Path('../gsn-v10/general10/ids')/(k+'_WZ.npz'))as z:
        ids=z['ids'];off=z['offsets']
        ret=[]
        step=1 if k.startswith('scan') else 5
        for i in range(0,len(ptr)-1,step):
            u=q[ptr[i]:ptr[i+1]];v=ids[off[i]:off[i+1]]
            h=len(np.intersect1d(u,v,assume_unique=True))
            ret.append(h/(len(u)+len(v)-h+1.e-8))
        r.append(np.mean(ret))
 print(tag,np.round(r,2),np.mean(r))
