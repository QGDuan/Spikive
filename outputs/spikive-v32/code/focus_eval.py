"""Post hoc onset analysis, using only frozen emitted prefixes and no label feedback."""
from pathlib import Path
import os,sys,csv
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'judge'));os.chdir(root/'judge')
from judge32 import *
import pandas as pd
s='d_kitchen';folder=root/'metrics/cap'
paths=Path('probe')
meta=pd.read_csv(paths/'views.csv')
cams=read('cameras.json')[s]
@torch.inference_mode()
def analyze():
 a=[]
 for k in ('V32C','V32B','V32','V31C','V30'):
    method='V30Observed' if k=='V30'else k
    v=meta[(meta.scene==s)&(meta.arm==method)&(meta.i==5)]
    data=read(folder/(k+'.json'));m=data['cap']['answer']
    n=m['n'];query={}
    def mask(ids):
        x=np.zeros(n,'u1');x[ids]=1
        return np.packbits(x)
    for index,z in enumerate(m['waves']):query[index]=mask(m['ids'][:z])
    query['two']=mask(data['corrected']['answer']['ids']);query['body']=mask(data['body']['answer']['ids'])
    cloud1,cols,h1=optical(s,'legacy' if k=='V30'else'current')
    for _,r in v.iterrows():
        view=int(r['view']);c=next(g for g in cams if g['view']==view)
        h,w=r.height,r.width;size=w*h
        assert h1==r.ply_sha
        with np.load(paths/f'references/{s}_{view}.npz')as z:teacher=z[f'{r.x}_{r.y}'][int(r.k)]
        assert sha(teacher)==r.ref
        full=meta[(meta.scene==s)&(meta.arm==method)&(meta['view']==view)&(meta.i==4)]
        other=None
        if len(full):
            b=full.iloc[0]
            with np.load(paths/f'references/{s}_{view}.npz')as z:other=bits(z[f'{b.x}_{b.y}'][int(b.k)],size)
        pred=projection(cloud1,cols,c,query)
        assert sha(pred[len(m['waves'])-1])==r['mask']
        for tick,p in query.items():
            out=pred[tick];tgt=bits(teacher,size);fp=bits(out,size)&~tgt
            f=measure(out,teacher,pred['coverage'],size)
            a.append(dict(arm=k,view=view,source=r.source,tick=tick,final=tick==len(m['waves'])-1,emitted=int(bits(p,n).sum()),inside_can=int((other&fp).sum())if other is not None else None,
                       elsewhere=int((~other&fp).sum())if other is not None else None,**f))
    del cloud1,cols
 pd.DataFrame(a).to_csv(folder/'waves.csv',index=False)
 t=pd.DataFrame(a);x=t[(t.source==0)&((t.final)|(t.tick=='two'))].copy();x['type']=np.where(x.final,'single','negative')
 print(x.groupby(['arm','type'])[['iou','precision','recall']].mean().round(4))
 print(t[(t['view']==1)&(t.arm=='V32C')][['tick','emitted','inside_can','elsewhere','tp','iou']].round(4))
if __name__=='__main__':analyze()

