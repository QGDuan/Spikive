"""Offline local mass checks on the reconstructed PLY, with split-axis reconciliation to V22."""
from export23 import source,load,J,MODES,SCENES,FIELDS,sha,job
from data15 import dump
import sys,gc,json
import numpy as np
K=J.parents[1]/'gsn-v22/fhgs'
sys.path.insert(0,str(K))
from structure22 import inspect,infer
import archive22
sys.path.pop(0)

def compare(s,t,mode,src):
    h,y,uid,r,info=load(s,t,mode,src)
    m=inspect(src[1],y,uid)
    ids,axis,_=infer(src[1],y,uid)
    lookup=dict(zip(ids.tolist(),axis.tolist()))
    assert m['changed_dc']==0
    assert m['max_local_mass_error']<.01 and m['max_det_error']<.01
    del y,uid,r
    archive22.J=K/'horse'if s=='horse'and mode!='FrozenShort'else K
    old=mode.replace('Frozen','Bound')
    h,c,old_uid,r,prior=archive22.load(s,t,old,src)
    assert prior['d19']==info['d19']
    ids22,axis22,_=infer(src[1],c,old_uid)
    older=dict(zip(ids22.tolist(),axis22.tolist()))
    common=set(lookup).intersection(older)
    wrong=sum(lookup[k]!=older[k] for k in common)
    ix=np.array(sorted(lookup.items()),dtype='<i4')
    jx=np.array(sorted(older.items()),dtype='<i4')
    return dict(scene=s,teacher=t,mode=mode,same_uid=len(common),axis_changed=wrong,ordered_pairs=sha(ix),
         prior_pairs=sha(jx),physical_reorder=int((ids!=ids22).sum())if len(ids)==len(ids22)else -1,**m)

def run(mode):
    rows=[]
    for s in SCENES:
        for t in FIELDS:
            if mode!='FrozenShort'and not (s in ('horse','scan97') and t=='sam1'):continue
            p=J/'geometry'/mode/(job(s,t)+'.json')
            if p.exists():r=json.loads(p.read_text())
            else:
                data=source(s,t)
                r=compare(s,t,mode,data);del data
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(json.dumps(r,indent=1))
                gc.collect()
            print(s,t,mode,r['splits'],r['same_uid'],r['axis_changed'],r['max_local_mass_error'],flush=True)
            rows.append(r)
    return rows
if __name__=='__main__':
    use=sys.argv[1:]or MODES
    records=[r for mode in use for r in run(mode)]
    if len(records)==36:dump(J/'tables/geometry.csv',records)

