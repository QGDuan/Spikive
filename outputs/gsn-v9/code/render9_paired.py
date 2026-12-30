"""Paired diagnostics with scenes (not dense pixels or teacher repeats) as units.
The resampling distribution describes these eight scenes only.
"""
from itertools import product
from pathlib import Path
import numpy as np
from render9_pack import ROOT,base
M=ROOT/'metrics'
KEYS=['psnr','ssim','edge_f1','mae','coverage']
def from_views():
    views=base.read_csv(M/'render9_views.csv')
    keys={(q['method'],q['scene'],q['view']):q for q in views}
    assert len(keys)==len(views)
    answer=[]
    contrasts=[('orig','orig_rgb'),('conditional','orig'),('rawlocal','orig'),('direction','rawlocal'),('trust','direction'),('trust','orig'),('trust','trust_rgb'),('trust_rgb','orig_rgb')]
    for a,b in contrasts:
        for subset in ('all','click','additional'):
            for k in KEYS:
                per_scene=[]
                for sc in base.SCENES:
                    valid=[q['view']for q in views if q['scene']==sc and q['method']=='orig_rgb'and (subset=='all'or(q['click']=='1')==(subset=='click'))]
                    if not valid:continue
                    teachers=base.ARMS[1:]if not a.endswith('_rgb')else ['rgb']
                    def value(mode,t,v):return float(keys[(mode if mode.endswith('_rgb')else mode+'_'+t,sc,v)][k])
                    d=np.mean([value(a,t,v)-value(b,t,v)for t in teachers for v in valid])
                    per_scene.append((sc,d))
                d=np.asarray([z for _,z in per_scene])
                null=np.asarray(list(product((-1.,1.),repeat=len(d))))@d/len(d)
                p=float((np.abs(null)>=abs(d.mean())-1.e-14).mean())
                answer.append(dict(left=a,right=b,subset=subset,metric=k,scenes=len(d),delta=d.mean(),sd=d.std(ddof=1),positive=int((d>0).sum()),negative=int((d<0).sum()),sign_flip_two_sided=p,
                    **{s:dict(per_scene).get(s,'')for s in base.SCENES}))
    return answer
if __name__=='__main__':
    table=from_views()
    base.write_csv(M/'render9_paired.csv',table)
    for r in table:
        if r['metric']=='psnr' and r['subset']=='all':print(r['left'],r['right'],round(r['delta'],7),r['positive'],r['sign_flip_two_sided'])
