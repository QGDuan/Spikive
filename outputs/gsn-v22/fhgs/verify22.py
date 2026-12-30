"""Read-only arithmetic and ledger checks. --cold replays all 38 archives on CPU."""
import argparse,time
from pathlib import Path
import pandas as pd
import numpy as np
from audit22 import J,OUT,digest,js,sha,long,short,verify_seal,CASE
from horse_audit import verify as stress
from archive22 import restore_one
from horse22 import process as pressure
import gc,json

def certificate():
    records=pd.read_csv(OUT/'certificate.csv')
    assert len(records)==12
    fields=[]
    for arm in ('Protected30','Bound15','Bound30'):
        d=pd.read_csv(J/'measure/certificate'/(arm+'.csv'))
        m=pd.read_csv(J/'measure'/arm/'scan97_sam1.csv')
        field=js(J/'measure'/arm/'scan97_sam1.json')['field']
        assert len(d)==54 and d.field.eq(field).all() and not d.duplicated(['method','view','q']).any()
        assert (d.flips+d.certified<=d.pixels).all() and d.violations.sum()==0
        assert np.array_equal(d.flips,d.lost+d.gained)
        assert (d.overlap_lower<=d.overlap_with_source).all()
        assert np.allclose(d.flip_fraction,d.flips/d.pixels,atol=1.e-12)
        assert np.allclose(d.certified_fraction,d.certified/d.pixels,atol=1.e-12)
        assert d.max_violation.max()<2.e-5
        old=m[m.split=='held'].set_index('view')
        for k,r in d[d.held==1].iterrows():
            w=old.loc[r['view']]
            assert w.dest_alpha==r.dest_alpha and w.src_alpha==r.src_alpha
            assert abs(r.tv-w.tv_uid)<1.e-9
        for method,q in d.groupby('method'):
            for scope,f in [('all',q),('held',q[q.held==1])]:
                sel=records[(records.arm==arm)&(records.method==method)&(records.scope==scope)]
                assert len(sel)==1
                s=sel.iloc[0]
                assert len(f)==s.frames and s.flips==f.flips.sum() and s.pixels==f.pixels.sum()
                for k in ('overlap_lower','overlap_with_source','flip_fraction','certified_fraction','mean_score_gap'):
                    assert abs(f[k].mean()-s[k])<1.e-10
        fields.append(d)
    allrows=pd.concat(fields,ignore_index=True)
    assert allrows.groupby(['q','view','method'])[['membership_sha','src_alpha','src_mask']].nunique().eq(1).all().all()
    return dict(rows=len(allrows),pixels=int(allrows.pixels.sum()),violations=int(allrows.violations.sum()),
        max_observed_excess=float(allrows.max_violation.max()))

def wait_for(path,seconds):
    if not seconds:return
    deadline=time.monotonic()+seconds
    while not path.exists():
        if time.monotonic()>=deadline:raise TimeoutError(str(path))
        time.sleep(2)

def archives(include_pressure,cold,wait=0):
    info=[]
    for owner,root in [('main',J),('horse',J/'horse')]:
        if owner=='horse' and not include_pressure:continue
        if owner=='horse':wait_for(root/'models/Bound30/horse_sam1.json',wait)
        files=sorted((root/'models').glob('*/*.json'))
        assert len(files)==(34 if owner=='main' else 3)
        for f in files:
            m=js(f)
            b=m['export']
            assert m['payload']==digest(f.with_suffix('.zst'))
            assert b['n']==m['uid_count']+m['splits']
            if cold:
                if owner=='main':restore_one(b['scene'],b['teacher'],b['arm'],cold=True)
                else:pressure('cold',b['arm'],None)
                gc.collect()
            info.append(m)
    if include_pressure:
        from interrupted22 import verify
        verify_seal('horse/interrupted.sha256')
        info.append(verify(cold=cold))
    return dict(archives=len(info),compressed_bytes=sum(r['bytes'] for r in info),
                represented_ply_bytes=sum(r['export']['bytes'] for r in info))

def validate(include_pressure,cold,save,wait=0):
    short(False)
    long(False)
    proof=dict(certificate=certificate(),archives=archives(include_pressure,cold,wait))
    wait_for(OUT/'dc.csv',wait)
    if include_pressure:
        from dc_audit import verify as dc
        stress(False,False)
        dc()
    print(proof,flush=True)
    if not include_pressure:return
    p=J/'verification.json'
    if save:
        assert cold
        p.write_text(json.dumps(proof,indent=1))
    else:
        assert proof==js(p)
        verify_seal('SHA256SUMS')
    print('V22 FHGS verification passed.',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--main',action='store_true')
    a.add_argument('--cold',action='store_true')
    a.add_argument('--save',action='store_true')
    a.add_argument('--wait',type=int,default=0,help='Optional seconds to await an in-progress pressure run')
    q=a.parse_args()
    if q.wait:assert q.save and q.cold and not q.main
    validate(not q.main,q.cold,q.save,q.wait)
