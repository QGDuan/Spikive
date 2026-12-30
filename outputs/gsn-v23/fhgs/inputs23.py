"""Verify that all 480 views come from the same scene/model D19 training split."""
import os,json
from pathlib import Path
from data15 import SCENES,FIELDS,read,job,sha,cameras
import numpy as np
J=Path(__file__).resolve().parent
R=Path(os.environ['R'])
D19=J.parents[1]/'gsn-v19/fhgs/metrics'
def check(grids=False):
    fingerprints={}
    for t in FIELDS:
        rows=read(J/'metrics'/(t+'_train.csv'))
        assert len(rows)==120 and len({r['weight'] for r in rows})==1
        fingerprints[t]=rows[0]['weight']
        for s in SCENES:
            record=json.loads((D19/(job(s,t)+'.json')).read_text())
            data=[r for r in rows if r['scene']==s]
            assert [int(r['view']) for r in data]==record['views']==cameras(s)[4]
            assert all(r['teacher']==t and r['subset']=='train' and r['valid_reference']=='1' for r in data)
            assert {r['view']:r['grid'] for r in data}==record['grids']
            if grids:
                for r in data:
                    p=R/'grids32'/t/s/(r['view']+'.npy')
                    x=np.load(p,allow_pickle=False)
                    assert sha(x)==r['grid'] and x.shape[0]==32
    assert len(set(fingerprints.values()))==4
    return fingerprints

if __name__=='__main__':
    print(json.dumps(check(True),indent=1))
