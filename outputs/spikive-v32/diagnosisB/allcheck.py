"""Verify replay coverage and aggregate by train seed. No scoring dataset."""
from pathlib import Path
import pandas as pd,json
D=Path(__file__).resolve().parent
T=D.parent
f=pd.read_csv(D/'all15.csv')
assert len(f)==896 and f.scene.nunique()==28
assert (f.active==f.shared+f.only_active).all()and (f.bare==f.shared+f.only_bare).all()
assert ((f.active_first<=f.bare_first)&(f.active_first<=16)&(f.bare_first<=16)).all()
for s,v in f.groupby('scene'):
    rec=json.loads((T/f'retrain/models/{s}.json').read_bytes())
    assert len(v)==32 and [j['seed']for j in rec['trace']['starts']]==v.seed.tolist()
    tab=pd.DataFrame(json.loads((D/f'work/{s}.all15.json').read_bytes()))
    pd.testing.assert_frame_equal(v.reset_index(drop=True),tab)
print('PASS | 896 training seeds x both arms, full train-camera bank')
print('Retained/bare totals',f[['active','bare','shared','only_active','only_bare','active_first','bare_first','seen','no_surface_seen','blocked','no_surface_blocked']].sum().to_dict())
print('Changed, more, fewer, some gain',int(((f.only_active+f.only_bare)>0).sum()),int((f.active>f.bare).sum()),int((f.active<f.bare).sum()),int((f.only_active>0).sum()))
print('Median active/bare',float((f.active/f.bare).median()))
print('Unweighted per-seed active/bare mean',float((f.active/f.bare).mean()))

