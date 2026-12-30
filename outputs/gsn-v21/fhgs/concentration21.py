"""Post hoc concentration diagnostic on six stored-camera views, no fitting."""
import numpy as np
import torch
from fit20 import setup,load_views,dump
from frames21 import model,visible
from native_frames import ARMS
from native_archive import load,NEW,S,T
from export21 import original

def main():
    driver=setup()
    d=load_views(S,True)
    rows=[]
    _,base,_=original(S,T)
    n=len(base)
    for arm in ARMS:
        if arm=='D19':
            x,ids=base,np.arange(n)
        else:
            _,x,ids=load(arm)
        field=model(x)
        uid=torch.tensor(ids,device='cuda').long()
        counts=np.bincount(ids,minlength=n)
        heavy=int(counts.argmax())
        w=np.stack([visible(field,d,v,uid,n).cpu().numpy().astype('f8') for v in d.held]).sum(0)
        w/=w.sum()
        freq=counts/counts.sum()
        rows.append(dict(arm=arm,sites=len(x),active_uid=int((w>0).sum()),peak_rows=int(counts.max()),
                peak_row_share=float(counts.max()/len(x)),peak_row_optical=float(w[heavy]),
                peak_optical=float(w.max()),optical_top10=float(np.sort(w)[-10:].sum()),
                effective_rows=float(1/(freq**2).sum()),effective_optical=float(1/(w**2).sum())))
        print(rows[-1],flush=True)
        del field,x
    dump(NEW/'concentration.csv',rows)

if __name__=='__main__':
    main()
