"""CPU validation of independent V32 mechanics, runtime inputs, and local intervention arithmetic."""
from pathlib import Path
from hashlib import sha256
import json
import pandas as pd
import numpy as np
T=Path(__file__).resolve().parent
R=T.parent
def digest(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
lock=read(R/'lock.json')
assert lock['mask']is False and lock['raw']=='SAM2 V43' and lock['release']=='V32'
for path,h in lock['files'].items():
    if path.startswith('code/')or path=='final/config.json':assert digest(R/path)==h
assert len(lock['archive'])==28
for tag in ('pilot','final'):
    d=pd.read_csv(T/f'audit32-{tag}.csv').set_index('scene')
    assert set(d.index)==set(lock['archive'])and len(d)==28 and d.seeds.sum()==896
    assert (d.mismatch==0).all() and d.checked.sum()==344064
    assert (d[['werr','berr']]<2.e-6).all().all()
    for s,row in d.iterrows():
        src=R/f'{tag}/models/{s}.json'
        assert digest(src)==row.coeff_hash
        cfg=read(src)
        assert len(cfg['trace']['starts'])==32
        if tag=='final':
            runtime=R/f'runtime/{s}.json'
            assert digest(runtime)==lock['runtime'][s]and digest(src)==lock['archive'][s]
            rt=read(runtime)
            assert rt['models']=={'V32':cfg['models']['V32']}and rt['source']==cfg['source']
            for k in ('span','crossW','crossB','surface','first_gain'):
                assert abs(rt['models']['V32']['launch'if k=='first_gain'else k]-row[k])<1.e-12
    print(tag,'prefixes',d.rows.sum(),'inputs',d.edges.sum(),'first',d.launch.sum(),
         'mismatch',d.mismatch.sum(),'ordered camera check',d.checked.sum(),'W/B max error',d.werr.max(),d.berr.max())
assert d.rows.sum()==281890 and d.edges.sum()==844516
assert (d[['crossW','crossB','surface','first_gain']]>0).all().all() and (d.span>0).sum()==6
f=pd.read_csv(T/'inhibition32.csv').set_index(['scene','drop','group']).sort_index()
sums=pd.read_csv(T/'inhibition32-total.csv').set_index(['drop','group']).sort_index()
add=list(sums.columns[:-2])
pd.testing.assert_frame_equal(f.groupby(['drop','group'])[add].sum(),sums[add])
for flag,col in [('inhibited','inhibition_scenes'),('assisted','assistance_scenes')]:
    assert (f[flag]>=f['robust_'+flag]).all()
    assert ((f[flag]>0).groupby(['drop','group']).sum()==sums[col]).all()
assert (f.lower>=f.robust_inhibited).all()and (f.higher>=f.robust_assisted).all()
assert (f.spikes>=f.assisted).all()and (f.rows-f.spikes>=f.inhibited).all()
group=lambda key:f.xs(key,level='group')[add]
for a,b in [('first','later'),('paired','unpaired'),('one_tick','delayed')]:
    pd.testing.assert_frame_equal(group('all'),group(a)+group(b))
for k in f.index.get_level_values('drop').unique():
    assert (group('all').xs(k,level='drop').rows==d.rows.sort_index()).all()
assert (sums.loc[('crossB','unpaired'),['lower','higher','inhibited','assisted']]==0).all()
assert (sums.loc[('launch','later'),['lower','higher','inhibited','assisted']]==0).all()
assert sums.loc[('crossW+crossB','all'),['inhibited','assisted']].tolist()==[10859,6207]
print('PASS | sealed coefficients, runtime source+parameters, 28 scenes, threshold-crossing partitions')
print('Fit proposal totals',lock['training'])

