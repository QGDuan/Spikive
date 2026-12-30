"""Recreate the first held camera of each case from independently archived fields only."""
from fit20 import setup,load_views,torch,MIB,R
from measure22 import CASE,restore,snapshot,original,exact
from pathlib import Path

if __name__=='__main__':
    driver=setup()
    torch.cuda.set_per_process_memory_fraction(3600*MIB/torch.cuda.get_device_properties(0).total_memory)
    s,t=CASE
    d=load_views(s,True)
    v=d.held[0]
    base=original(s,t)
    a,_,_=restore('D19',s,t,base)
    for arm in ('D19','Protected30','Budget30','Bound30'):
        b,ix,_=restore(arm,s,t,base)
        met,tv=exact(a,b,d,v,torch.tensor(ix,device='cuda').int())
        snapshot(b,d,v,R/(arm+'.npz'),tv)
        print('Replayed',arm,'view',v,'TV',met['tv_uid'])
        del b,tv
