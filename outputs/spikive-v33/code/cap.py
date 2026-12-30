"""Historical d_kitchen audit on the fixed geometry. Never imported by fit or decode."""
from pathlib import Path
import sys,os
T=Path(__file__).resolve().parents[1]
u=T.parent/'spikive-v32/judge';os.chdir(u);sys.path.insert(0,str(u))
from judge32 import *
import pandas as pd
@torch.inference_mode()
def main():
 s='d_kitchen';m=pd.read_csv('probe/views.csv')
 m=m[(m.scene==s)&(m.arm=='V32C')&m.i.isin([4,5])]
 cam=read('cameras.json')[s]
 p=T/'triple/old/d_kitchen.npz';cloud,cols,h=optical(s,'current')
 with np.load(p)as z:
    y={(i,k):z[k][j] for k in z.files if k.startswith(('Nested','Sustain','Replay')) for i,j in [(4,7),(5,6)]}
 with np.load(u.parent/"probe/d_kitchen.npz") as z:
    for k in ("V31C","V32C"):
        for i in (4,5):y[i,k]=z[k][i]
 out=[]
 for view,group in m.groupby('view'):
    c=next(g for g in cam if g['view']==view);size=int(np.prod(c['size']))
    pred=projection(cloud,cols,c,y)
    ref={}
    with np.load(f'probe/references/{s}_{view}.npz')as z:
        for _,r in group.iterrows():
            ref[r.i]=z[f'{r.x}_{r.y}'][int(r.k)]
            assert h==r.ply_sha and sha(ref[r.i])==r.ref
    for _,r in group.iterrows():
        for i,k in y:
            if i!=r.i:continue
            b=pred[i,k]
            assert k!='V32C'or sha(b)==r['mask']
            q=measure(b,ref[i],pred['coverage'],size)
            leak=int((bits(b,size)&bits(ref[4],size)&~bits(ref[5],size)).sum()) if i==5 and 4 in ref else None
            out.append(dict(i=i,view=view,source=r.source,arm=k,leak=leak,**q))
 a=pd.DataFrame(out);a.to_csv(T/'metrics/kitchen-dev.csv',index=False)
 print(a[a.source==0].groupby(['i','arm'])[['iou','precision','recall','leak']].mean().round(3))
if __name__=='__main__':main()

