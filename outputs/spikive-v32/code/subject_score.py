"""Two new subjects locked separately. Score source and transfer from a single ordered set per method."""
import os,sys
from pathlib import Path
T=Path(__file__).resolve().parents[1]
J=T/'judge'
sys.path.insert(0,str(J));os.chdir(J)
from probe_score import *
import pandas as pd
F=T/'newobjects'; target=T/'subjects'
check=read(F/'reference_lock.json');lm=read(F/'lock.json')
for d in (check,lm):
 for f,u in d['files'].items():assert hd(F/f)==u,f
assert check['enrollment']==hd(F/'lock.json') and check['weights']==weights and check['predictor']==modelhash
for f in ['seeds.json','new-seeds.json','rays.json']:assert read(F/f)==read(target/f),f
assert read(D/'replay.json')['projection']==hd(score.__file__)
im={(x['scene'],int(x['view'])):x for x in rows(F/'images.csv')}
rr=rows(F/'references.csv');result=[];bank={};inputs={}
for s,plans in read(F/'objects.json')['ok'].items():
 p=target/f'predictions/{s}.npz'
 inputs[s]=hd(p)
 with np.load(p,allow_pickle=False)as arr:masks=dict(arr)
 assert set(masks)==set(OLD)|{'V30New','V31C','V32','V32B','V32C'}
 for phase in ['legacy','current']:
    net,cols,pi=optical(s,phase)
    m={k:b for k,b in masks.items()if (k in OLD)==(phase=='legacy')}
    for a in rr:
        if a['scene']!=s:continue
        v=int(a['view']);i=int(a['i']);c=C[s,v];image=im[s,v];w,h=c['size']
        assert c['sha256']==image['image_sha']==hd(c['source'])
        path=F/f'references/{s}_{v}.npz'
        assert hd(path)==image['pack']
        key=a['x']+'_'+a['y'];k=int(a['k'])
        assert k==int(np.argmax([float(a[f'quality_{j}'])for j in range(3)]))
        with np.load(path)as z:ref=z[key][k]
        assert sha(ref)==a['ref']and int(a['area'])==bits(ref,w*h).sum()
        out=projection(net,cols,c,{(key,i):b[i]for key,b in m.items()})
        idx=plans[i]['seed' if phase=='legacy'else'new_seed']
        for arm,b in m.items():
            assert bits(b[i],cols.shape[0])[idx]
            pr=out[arm,i]
            stat=measure(pr,ref,out['coverage'],w*h);bank[sha(pr)]=pr
            result.append(dict(scene=s,name=a['name'],i=i,source=int(a['source']),view=v,x=a['x'],y=a['y'],size=a['size'],strict=int(a['strict']),angle=a['angle'],arm=arm,seed=idx,ply=pi,member=sha(b[i]),ref=a['ref'],pred=sha(pr),**stat))
    del net,cols
    gc.collect();torch.cuda.empty_cache()
df=pd.DataFrame(result)
assert len(df)==len(rr)*8 and df.groupby(['scene','i','arm']).member.nunique().max()==1
assert df.groupby(['scene','i','view']).ref.nunique().max()==1
df.to_csv(target/'views.csv',index=False)
pack(target/'projections.npz',bank)
write(target/'inputs.json',dict(references=hd(F/'reference_lock.json'),data=inputs))
print(df.pivot_table(index=['scene','source','view','strict'],columns='arm',values='iou').round(4).to_string())

