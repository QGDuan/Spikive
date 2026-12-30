"""Inspect pre-threshold opacity on the locked comparisons. Never change the threshold or predictions."""
from pathlib import Path
import os,sys
T=Path(__file__).resolve().parents[1];J=T/'judge';F=T/'newobjects';S=T/'subjects'
os.chdir(J);sys.path.insert(0,str(J))
from probe_score import *
import pandas as pd
buf=[]
with torch.inference_mode():
 for s in read(S/'seeds.json'):
    net,col,f=optical(s,'current')
    n=len(col)
    with np.load(S/f'predictions/{s}.npz')as z:
        col[:,0]=torch.as_tensor(bits(z['V32C'][0],n),device='cuda')
        col[:,1]=torch.as_tensor(bits(z['V31C'][0],n),device='cuda')
    col[:,2]=1
    for r in rows(F/'references.csv'):
        if r['scene']!=s:continue
        v=int(r['view']);x=int(r['x']);y=int(r['y'])
        with np.load(F/f'references/{s}_{v}.npz')as z:mask=bits(z[f'{x}_{y}'][int(r['k'])],int(r['width'])*int(r['height']))
        camera=score.camera(C[s,v])
        out=score.render(camera,net,pipe,bg,override_color=col)['render'].cpu().numpy()
        for j,arm in enumerate(['V32C','V31C']):
            a=out[j];ref=a.ravel()[mask]
            dom=next(z for z in rows(S/'views.csv')if z['scene']==s and int(z['view'])==v and z['arm']==arm)
            assert sha(np.packbits(a>=.5))==dom['pred']
            buf.append(dict(scene=s,view=v,arm=arm,seed_pixel=float(a[y,x]),coverage=float(out[2,y,x]),peak_in_ref=ref.max(),peak_global=a.max(),reference_mean=ref.mean(),positive_at_half=int((a>=.5).sum())))
    del net,col
    gc.collect();torch.cuda.empty_cache()
p=pd.DataFrame(buf)
p.to_csv(S/'opacity.csv',index=False)
print(p.round(4).to_string(index=False))
