"""Replay the one archived 15-step snapshot of the externally interrupted trial."""
from pathlib import Path
from unittest.mock import patch
import argparse
import pandas as pd
import archive22 as a
from data15 import sha
import json
D=a.J/'horse/interrupted'
def verify(dest=None,cold=False):
    hist=pd.read_csv(D/'metrics/horse_sam1.csv')
    assert hist.step.iloc[-1]==10800 and hist.n.iloc[-1]==472719
    p=D/'models/BoundShort/horse_sam1'
    meta=json.loads(p.with_suffix('.json').read_text())
    assert sha(p.with_suffix('.zst').read_bytes())==meta['payload']
    r=json.loads((D/'measure/BoundShort/horse_sam1.json').read_text())
    assert r['field']==meta['export']['ply_sha']
    assert sha((D/'measure/BoundShort/horse_sam1.csv').read_bytes())==r['frames']
    if cold:
        with patch.object(a,'paths',lambda scene,teacher,arm:p):
            a.restore_one('horse','sam1','BoundShort',dest,cold=True)
    return meta
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dest',type=Path)
    verify(p.parse_args().dest,True)
