"""Diagnostic only. A second, negative point is never counted as a one-click prediction."""
from pathlib import Path
import sys,os
T=Path(__file__).resolve().parents[1];j=T/'judge';M=T/'metrics'
os.chdir(j);sys.path.insert(0,str(j))
import pandas as pd,numpy as np
from judge33a import optical, read, projection, measure, sha, torch
@torch.inference_mode()
def test(tag):
    s='d_kitchen'
    group=j if tag=='main'else T.parent/'spikive-v32/judge/probe'
    cams=read((group if tag=='main'else group.parent)/'cameras.json')[s]
    meta=pd.read_csv(group/'views.csv')
    meta=meta[(meta.scene==s)&(meta.arm=='V32C')&meta.i.isin([0,2,9]if tag=='main'else[5])]
    net,cols,h1=optical(s,'current');rows=[]
    with np.load(M/f'multi-{tag}.npz')as z:bank=dict(z)
    for view,part in meta.groupby('view'):
        c=next(r for r in cams if r['view']==view)
        n=int(np.prod(c['size']));pred=projection(net,cols,c,bank)
        with np.load(group/f'references/{s}_{view}.npz')as z:
            for _,r in part.iterrows():
                target=z[f'{r.x}_{r.y}'][int(r.k)]
                assert sha(target)==r.ref and h1==r.ply_sha
                for key in ('lid','correct','fine','fine_correct'):
                    mask=pred[str(r.i)+'_'+key]
                    m=measure(mask,target,pred['coverage'],n)
                    rows.append(dict(tag=tag,i=r.i,source=r.source,view=view,version=key,**m))
    return rows
if __name__=='__main__':
 a=pd.DataFrame(test('main')+test('old'))
 a.to_csv(M/'correction.csv',index=False)
 print(a.query('source==0').groupby(['tag','i','version'])[['iou','precision','recall']].mean().round(3))

