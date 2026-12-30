from pathlib import Path
import numpy as np,sys,os,csv
here=Path(os.environ['R12'])
t=sys.argv[1:]
for k in t:
 for s in ['sam1','sam2','dinov3','radio']:
    score=[];used=[]
    for a in sorted((here/f'learn/{k}').glob('*_'+s+'.aff')):
        C=np.fromfile(a.with_suffix('.idx'),'u2');W=np.fromfile(a,'u1').reshape(2048,2048)
        score.append(np.percentile((W>127)@np.bincount(C,minlength=2048),[25,50,75,95]).astype(int))
        used.append((W>127).mean())
    print(k,s,np.mean(score,0).astype(int),np.mean(used).round(4))
