"""Read-only independent check from *saved* predicted bitmaps. Never used to fit weights."""
import csv,numpy as np,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def read(name):
    with name.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
rows=[r for r in read(root.parent/'gsn-v9/metrics/general9_I_views.csv')if r['direction']=='A'and r['click']=='0' and (r['source']=='True'or r['size']=='dtu')]
for sc in ('horse','garden','room','scan97','truck','lounge','bonsai','scan24'):
    a=[r for r in rows if r['scene']==sc]
    gt={}
    for r in a:
        k=r['idx'],r['view']
        if k not in gt:
            path=root.parent/f'gsn-split/eval/sam1_prompt/masks/{sc}_{k[0]}_{k[1]}.npz'
            with np.load(path)as g:v=g['gt']
            if v.sum()!=int(r['gt_px']):v=np.unpackbits(v)
            assert v.sum()==int(r['gt_px'])
            gt[k]=v.ravel().astype(bool)
    print(sc,end=' ')
    for tag in sys.argv[1:]:
        vals=[]
        for t in ('sam1','sam2','dinov3','radio'):
            try:
                with np.load(root/f'general10/masks/{sc}_{t}_{tag}.npz')as z:
                    score=[]
                    for k,y in gt.items():
                        p=np.unpackbits(z[f'i{k[0]}_v{k[1]}'],count=len(y)).astype(bool)
                        score.append((y&p).sum()/(y|p).sum())
                    vals.append(100*np.mean(score))
            except FileNotFoundError:break
        if len(vals)==4:print(tag,'/'.join(f'{v:.1f}'for v in vals),end=' ')
    print()
